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

from coords.gsm import RE_KM, _as_utc, classify_orbit_point, ecef_to_gsm, eci_to_ecef
from models.fields import subsolar_magnetopause_re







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
