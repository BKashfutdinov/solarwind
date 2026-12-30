"""Time frames / ephemeris: UTC normalisation, GMST, low-precision Sun ephemeris.

Moved from ``coords.gsm`` (now ``domain/coords/gsm.py``). Kept dependency-light:
only sgp4's ``jday_datetime``.
"""
import math
from datetime import datetime, timezone

try:
    from sgp4.conveniences import jday_datetime
except ImportError:  # pragma: no cover
    jday_datetime = None

def _as_utc(dt):
    """Return ``dt`` as a timezone-aware UTC datetime (naive input assumed UTC)."""
    if not isinstance(dt, datetime):
        raise TypeError(f"expected datetime, got {type(dt)!r}")
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)



def gmst_deg(dt):
    """Greenwich Mean Sidereal Time (deg) at ``dt`` (UTC), Meeus/Vallado.

    GMST = 280.46061837 + 360.98564736629 * (JD - 2451545.0), modulo 360.
    """
    jd, frac = jday_datetime(_as_utc(dt))
    return (280.46061837 + 360.98564736629 * (jd + frac - 2451545.0)) % 360.0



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


