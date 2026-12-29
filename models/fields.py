"""Dipole (prototype IGRF stand-in) + dynamic pressure / magnetopause."""
import math

def dynamic_pressure_npa(n_cm3, v_kms):
    return 1.6726e-6 * n_cm3 * (v_kms ** 2)

def subsolar_magnetopause_re(p_dyn, bz_nt):
    bz_term = (11.4 + 0.013 * bz_nt) if bz_nt >= 0 else (11.4 + 0.14 * bz_nt)
    return max(5.0, bz_term * (p_dyn ** (-1.0 / 6.6)))

def dipole_field(x_re, y_re, z_re, m_nt=31000.0):
    r2 = x_re*x_re + y_re*y_re + z_re*z_re
    if r2 == 0:
        return (0.0, 0.0, 0.0)
    r = math.sqrt(r2)
    # Dipole along -Z (Earth magnetic north ~ -Z in GSM approx)
    bx = 3 * m_nt * x_re * z_re / r**5
    by = 3 * m_nt * y_re * z_re / r**5
    bz = m_nt * (3 * z_re*z_re / r**5 - 1.0 / r**3)
    return (bx, by, bz)
