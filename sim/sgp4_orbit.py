"""SGP4 / TLE orbit propagation to GSM, with regime classification.

Pipeline:  TLE --(sgp4)--> ECI (km) --GMST--> ECEF (R_E)
           --(solar ephemeris / GSM basis)--> GSM (R_E) --classify--> regime

The GSM basis is built in ECEF (not directly from ECI), as requested:
  * X_GSM: unit vector from Earth toward the Sun (solar ephemeris, in ECEF)
  * Z_GSM: unit vector of the magnetic-dipole axis perpendicular to X_GSM.
            The dipole axis is taken as the ECEF +Z (geographic / magnetic
            north) axis, matching ``models.fields`` (dipole moment along -Z).
  * Y_GSM: Z_GSM x X_GSM, so (X, Y, Z) is right-handed.

Units: positions in km for ECI, in Earth radii (R_E) for ECEF/GSM.
Velocities (when returned) are km/s in ECI.  R_E = 6378.135 km (WGS84,
the ``radiusearthkm`` used by ``sgp4``).
"""
import math
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sgp4.api import SGP4_ERRORS, Satrec, WGS84, jday
from sgp4.conveniences import jday_datetime
try:
    from sgp4.io import verify_checksum
except ImportError:  # pragma: no cover
    verify_checksum = None

from coords.gsm import classify_orbit_point
from models.fields import subsolar_magnetopause_re

RE_KM = 6378.135  # km, WGS84 Earth radius used by sgp4


def _as_utc(dt):
    """Return ``dt`` as a timezone-aware UTC datetime (naive input assumed UTC)."""
    if not isinstance(dt, datetime):
        raise TypeError(f"expected datetime, got {type(dt)!r}")
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _norm(vec):
    return math.sqrt(sum(v * v for v in vec))


def _unit(vec):
    n = _norm(vec)
    if n == 0.0:
        raise ValueError("cannot normalise a zero vector")
    return tuple(v / n for v in vec)


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


# ---------------------------------------------------------------------------
# TLE parsing
# ---------------------------------------------------------------------------

def parse_tle(tle):
    """Parse a TLE given as a 2- or 3-line string (or a sequence of lines).

    Returns the initialised ``sgp4.api.Satrec`` (WGS84).  Raises
    ``ValueError`` for malformed lines / bad checksums and ``TypeError``
    for non-string input.
    """
    if isinstance(tle, str):
        lines = [ln.strip() for ln in tle.splitlines() if ln.strip()]
    elif isinstance(tle, (list, tuple)):
        lines = [str(ln).strip() for ln in tle if str(ln).strip()]
    else:
        raise TypeError(f"TLE must be a string or sequence of lines, got {type(tle)!r}")
    if len(lines) == 3:
        # Header / name line, then the two data lines.
        if not lines[1].startswith("1") or not lines[2].startswith("2"):
            raise ValueError("3-line TLE must have line 1 starting with '1' and line 2 with '2'")
        line1, line2 = lines[1], lines[2]
    elif len(lines) == 2:
        line1, line2 = lines
    else:
        raise ValueError(f"TLE must have 2 or 3 non-empty lines, got {len(lines)}")
    if not line1.startswith("1") or not line2.startswith("2"):
        raise ValueError("TLE line 1 must start with '1' and line 2 with '2'")
    if len(line1) < 68 or len(line2) < 68:
        raise ValueError(f"TLE lines must be at least 68 characters, got {len(line1)} and {len(line2)}")
    if verify_checksum is not None:
        for line in (line1, line2):
            if len(line) == 69:  # checksum present
                try:
                    verify_checksum(line)
                except Exception as exc:
                    raise ValueError(f"bad TLE checksum: {exc}") from exc
    try:
        sat = Satrec.twoline2rv(line1, line2, WGS84)
    except Exception as exc:
        raise ValueError(f"failed to parse TLE: {exc}") from exc
    return sat


# ---------------------------------------------------------------------------
# Coordinate conversions
# ---------------------------------------------------------------------------

def gmst_deg(dt):
    """Greenwich Mean Sidereal Time (deg) at ``dt`` (UTC), Meeus/Vallado.

    GMST = 280.46061837 + 360.98564736629 * (JD - 2451545.0), modulo 360.
    """
    jd, frac = jday_datetime(_as_utc(dt))
    return (280.46061837 + 360.98564736629 * (jd + frac - 2451545.0)) % 360.0


def eci_to_ecef(pos_km, dt):
    """ECI (km) -> ECEF (km): rotate about +Z by -GMST."""
    theta = math.radians(gmst_deg(dt))
    c, s = math.cos(theta), math.sin(theta)
    x, y, z = pos_km
    return (c * x + s * y, -s * x + c * y, z)


def sun_position_eci(dt):
    """Low-precision Earth->Sun vector (ECI, AU) at ``dt`` (UTC).

    Meeus low-accuracy solar ephemeris: mean longitude / anomaly,
    equation of centre, ecliptic longitude, distance, obliquity.
    Accurate to ~0.01 deg / 0.0005 AU -- ample for the GSM X axis.
    """
    jd, frac = jday_datetime(_as_utc(dt))
    T = (jd + frac - 2451545.0) / 36525.0
    L0 = math.radians((280.46646 + 36000.76983 * T + 0.0003032 * T * T) % 360.0)
    M = math.radians((357.52911 + 35999.05029 * T - 0.0000142 * T * T) % 360.0)
    C = (math.radians(1.914602 - 0.004817 * T) * math.sin(M)
         + math.radians(0.019993 - 0.000101 * T) * math.sin(2 * M)
         + math.radians(0.000286) * math.sin(3 * M))
    lam = L0 + C
    R = 1.000001018 * (1.0 - 0.016708664 * math.cos(M)
                       - 0.00014027 * math.cos(2 * M))
    eps = math.radians(23.43928 - 0.013014 * T)
    # Ecliptic (beta = 0) -> equatorial: rotate about +X by eps.
    return (R * math.cos(lam),
            R * math.cos(eps) * math.sin(lam),
            R * math.sin(eps) * math.sin(lam))


def gsm_basis(dt):
    """GSM basis vectors (X, Y, Z) expressed in ECEF coordinates.

    X: toward the Sun (solar ephemeris rotated ECI->ECEF).
    Z: magnetic-dipole axis (ECEF +Z) projected perpendicular to X.
    Y: Z x X (right-handed).
    """
    sun_ecef = _unit(eci_to_ecef(sun_position_eci(dt), dt))
    z_raw = (0.0, 0.0, 1.0)
    z = _unit(tuple(z_raw[i] - _dot(z_raw, sun_ecef) * sun_ecef[i]
                    for i in range(3)))
    y = _cross(z, sun_ecef)
    return sun_ecef, y, z


def ecef_to_gsm(pos_re, dt):
    """ECEF (R_E) -> GSM (R_E) using the GSM basis at ``dt``."""
    X, Y, Z = gsm_basis(dt)
    return (_dot(pos_re, X), _dot(pos_re, Y), _dot(pos_re, Z))


def eci_to_gsm(pos_km, dt):
    """ECI (km) -> GSM (R_E), via ECEF (R_E)."""
    ecef_re = tuple(v / RE_KM for v in eci_to_ecef(pos_km, dt))
    return ecef_to_gsm(ecef_re, dt)


# ---------------------------------------------------------------------------
# Propagation / time series
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OrbitPoint:
    time: datetime            # aware UTC
    eci_km: tuple             # (x, y, z) km
    velocity_km_s: tuple      # (vx, vy, vz) km/s, ECI
    ecef_re: tuple           # (x, y, z) R_E
    gsm_re: tuple            # (x, y, z) R_E
    r_mp_re: float          # magnetopause standoff used for classification
    regime: str             # coords.gsm.classify_orbit_point(gsm_re, r_mp)


def propagate_point(sat, dt, r_mp_re):
    """Propagate ``sat`` to ``dt`` and return an ``OrbitPoint``."""
    dt = _as_utc(dt)
    jd, frac = jday_datetime(dt)
    err, pos, vel = sat.sgp4(jd, frac)
    if err != 0:
        raise RuntimeError(f"SGP4 error {err}: {SGP4_ERRORS.get(err, 'unknown error')}")
    if pos is None or vel is None:
        raise RuntimeError(f"SGP4 returned no state for {dt.isoformat()}")
    ecef_km = eci_to_ecef(pos, dt)
    ecef_re = tuple(v / RE_KM for v in ecef_km)
    gsm_re = ecef_to_gsm(ecef_re, dt)
    regime = classify_orbit_point(*gsm_re, r_mp_re)
    return OrbitPoint(time=dt, eci_km=tuple(pos), velocity_km_s=tuple(vel),
                     ecef_re=ecef_re, gsm_re=gsm_re, r_mp_re=r_mp_re,
                     regime=regime)


def _resolve_r_mp(r_mp_re=None, p_dyn_npa=None, bz_nt=None):
    if p_dyn_npa is not None:
        return subsolar_magnetopause_re(p_dyn_npa, bz_nt or 0.0)
    if r_mp_re is None:
        return 10.0  # nominal subsolar magnetopause, R_E
    if r_mp_re <= 0:
        raise ValueError(f"r_mp_re must be > 0, got {r_mp_re!r}")
    return float(r_mp_re)


def propagate_time_series(tle, start, end=None, step=None, times=None,
                         r_mp_re=None, p_dyn_npa=None, bz_nt=None):
    """Propagate ``tle`` over a time series; return ``list[OrbitPoint]``.

    Supply either ``times`` (iterable of datetimes) or ``start`` + ``step``
    (``end`` optional; without ``end`` the series is a single point at
    ``start``).  ``step`` must be a positive ``timedelta``; the last point
    is the last step at or before ``end`` (``end`` included if it lands
    exactly on a step).  ``r_mp_re`` (or ``p_dyn_npa``/``bz_nt``, which
    derives it via ``models.fields.subsolar_magnetopause_re``) is used to
    classify every point; defaults to 10 R_E.
    """
    sat = parse_tle(tle)
    r_mp = _resolve_r_mp(r_mp_re, p_dyn_npa, bz_nt)
    if times is not None:
        return [propagate_point(sat, t, r_mp) for t in times]
    start = _as_utc(start)
    if step is None:
        if end is not None:
            raise ValueError("end given without step: provide step or times")
        return [propagate_point(sat, start, r_mp)]
    if not isinstance(step, timedelta) or step <= timedelta(0):
        raise ValueError(f"step must be a positive timedelta, got {step!r}")
    if end is None:
        return [propagate_point(sat, start, r_mp)]
    end = _as_utc(end)
    if end < start:
        raise ValueError(f"end {end} is before start {start}")
    points = []
    t = start
    while t <= end:
        points.append(propagate_point(sat, t, r_mp))
        t += step
    return points


def run(tle, start, end=None, step=None, times=None, r_mp_re=None,
        p_dyn_npa=None, bz_nt=None):
    """Convenience wrapper: propagate and print each classified point."""
    points = propagate_time_series(tle, start, end=end, step=step,
                                  times=times, r_mp_re=r_mp_re,
                                  p_dyn_npa=p_dyn_npa, bz_nt=bz_nt)
    for p in points:
        print(f"{p.time.isoformat()}  GSM=({p.gsm_re[0]:.3f}, {p.gsm_re[1]:.3f}, "
              f"{p.gsm_re[2]:.3f}) R_E  R_mp={p.r_mp_re:.2f}  -> {p.regime}")
    return points


if __name__ == "__main__":
    # Vanguard-1 (sgp4 test TLE); epoch 2000-06-27 18:50:19.733568 UTC.
    tle = (
        "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753\n"
        "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667"
    )
    import datetime as _dt
    epoch = _dt.datetime(2000, 6, 27, 18, 50, 19, 733568, tzinfo=_dt.timezone.utc)
    run(tle, epoch, end=epoch + _dt.timedelta(hours=1),
        step=_dt.timedelta(minutes=10))
