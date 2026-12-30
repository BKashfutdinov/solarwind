"""GSM coordinate helpers: ECI<->ECEF<->GSM conversions, solar ephemeris, GSM basis, regime classification."""

__all__ = ["RE_KM", "magnitude", "classify_orbit_point", "gmst_deg",
           "eci_to_ecef", "sun_position_eci", "gsm_basis", "ecef_to_gsm",
           "eci_to_gsm"]
import math
from datetime import datetime, timezone

try:
    from sgp4.conveniences import jday_datetime
except ImportError:  # pragma: no cover - sgp4 is a required dependency
    jday_datetime = None

def magnitude(x, y, z):
    return math.sqrt(x*x + y*y + z*z)

def classify_orbit_point(x_re, y_re, z_re, r_mp):
    r = magnitude(x_re, y_re, z_re)
    if r < 1.0:
        return "inside_earth"
    rho = math.sqrt(y_re**2 + z_re**2)
    if x_re > 0 and r < r_mp:
        return "magnetosphere"
    if x_re <= 0 and rho < 1.35 * r_mp:
        return "magnetotail_or_sheath"
    return "solar_wind"


# ---------------------------------------------------------------------------
# ECI / ECEF / GSM conversions (moved from sim/sgp4_orbit.py)
# ---------------------------------------------------------------------------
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


def gmst_deg(dt):
    """Greenwich Mean Sidereal Time (deg) at ``dt`` (UTC), Meeus/Vallado.

    GMST = 280.46061837 + 360.98564736629 * (JD - 2451545.0), modulo 360.
    """
    if jday_datetime is None:
        raise ImportError("sgp4 is required for gmst_deg (jday_datetime unavailable)")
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
    if jday_datetime is None:
        raise ImportError("sgp4 is required for sun_position_eci (jday_datetime unavailable)")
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
