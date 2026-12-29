"""GSM coordinate helpers (prototype: no rotation matrix — placeholder)."""
import math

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
