"""GSM coordinate helpers: ECI<->ECEF<->GSM conversions, solar ephemeris, GSM basis, regime classification."""

__all__ = ["RE_KM", "magnitude", "classify_orbit_point", "gmst_deg", "libration_point_gsm",
           "SUN_EARTH_L1_RE", "SUN_EARTH_L2_RE", "EARTH_MOON_L1_RE", "EARTH_MOON_L2_RE", "MOON_RE",
           "eci_to_ecef", "sun_position_eci", "gsm_basis", "ecef_to_gsm",
           "eci_to_gsm", "eci_velocity_to_gsm", "ecef_velocity_to_gsm", "velocity_gsm"]
import math

from solarwind.domain.coords.time_frames import gmst_deg, sun_position_eci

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


def eci_to_ecef(pos_km, dt):
    """ECI (km) -> ECEF (km): rotate about +Z by -GMST."""
    theta = math.radians(gmst_deg(dt))
    c, s = math.cos(theta), math.sin(theta)
    x, y, z = pos_km
    return (c * x + s * y, -s * x + c * y, z)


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


def ecef_velocity_to_gsm(vel_km_s, dt):
    """ECEF velocity (km/s) -> GSM velocity (km/s): dot with GSM basis at ``dt``."""
    X, Y, Z = gsm_basis(dt)
    return (_dot(vel_km_s, X), _dot(vel_km_s, Y), _dot(vel_km_s, Z))


def eci_velocity_to_gsm(vel_km_s, dt):
    """ECI velocity (km/s) -> GSM velocity (km/s).

    ECI->ECEF is a rotation about +Z by -GMST (same rotation as positions,
    ``eci_to_ecef``), then ECEF->GSM via the GSM basis at ``dt``.
    This is NOT a finite difference of GSM positions.
    """
    return ecef_velocity_to_gsm(eci_to_ecef(vel_km_s, dt), dt)


# Earth rotation rate (rad/s), sidereal day.
EARTH_OMEGA_RAD_S = 2 * math.pi / 86164.0905

def velocity_gsm(eci_pos_km, eci_vel_km_s, dt):
    """Pure GSM velocity (km/s) from ECI state.

    Rotation including omega x r: ECI velocity is inertial; ECEF
    velocity = v_ECI_rotated - omega x r (in km/s), where
    v_ECI_rotated is the GMST rotation of the ECI velocity vector
    (same rotation as positions). Then project onto GSM basis.
    """
    theta = math.radians(gmst_deg(dt))
    c, s = math.cos(theta), math.sin(theta)
    x, y, z = eci_pos_km
    rx, ry, rz = (c * x + s * y, -s * x + c * y, z)
    vx, vy, vz = eci_vel_km_s
    vrot = (c * vx + s * vy, -s * vx + c * vy, vz)
    omega = (0.0, 0.0, EARTH_OMEGA_RAD_S)
    omega_x_r = _cross(omega, (rx, ry, rz))
    ecef_vel = tuple(vrot[i] - omega_x_r[i] for i in range(3))
    return ecef_velocity_to_gsm(ecef_vel, dt)


# Libration-point geometry (pure constants; single source for domain/application/infrastructure)
SUN_EARTH_L1_RE = 235.0
SUN_EARTH_L2_RE = -235.0
EARTH_MOON_L1_RE = 51.2
EARTH_MOON_L2_RE = 69.3
MOON_RE = 60.3

def libration_point_gsm(system="sun_earth", point="L1", distance_re=None):
    """GSM (x, y, z) in R_E of a libration point (sign fixed by system/point)."""
    if system not in ("sun_earth", "earth_moon"):
        raise ValueError(f"system must be one of ('sun_earth', 'earth_moon'), got {system!r}")
    if point not in ("L1", "L2"):
        raise ValueError(f"point must be one of ('L1', 'L2'), got {point!r}")
    if system == "sun_earth":
        default = SUN_EARTH_L1_RE if point == "L1" else SUN_EARTH_L2_RE
        sign = 1.0 if point == "L1" else -1.0
    else:
        default = EARTH_MOON_L1_RE if point == "L1" else EARTH_MOON_L2_RE
        sign = 1.0
    if distance_re is None:
        return (default, 0.0, 0.0)
    if float(distance_re) <= 0:
        raise ValueError(f"distance_re must be > 0, got {distance_re!r}")
    return (sign * float(distance_re), 0.0, 0.0)
