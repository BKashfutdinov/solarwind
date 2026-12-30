"""IGRF (spherical-harmonic) internal field + dynamic pressure / magnetopause.

The former pure-dipole prototype is replaced by a truncated IGRF model:

* Gauss coefficients ``g_n^m`` / ``h_n^m`` (nT) for n = 1..4 (the dipole
  plus quadrupole/octupole/hexadecupole terms, i.e. the tilt and the
  dominant higher harmonics), at the IGRF-13 epoch 2020.0;
* secular variation: each coefficient is advanced linearly,
  ``c(year) = c(2020.0) + (year - 2020.0) * dc/dt`` (rates are the
  IGRF-13 2020-2025 secular-variation rates);
* the dipole (n = 1) terms give the ~11 degree tilt of the dipole axis
  away from the rotation (Z) axis; higher harmonics displace the field
  from a centred dipole, as in the real IGRF.

Truncation note: n = 5..13 terms are omitted.  At the surface they add
only a few percent to the field and decay as (1/r)^(n+1), so signs and
the dominant structure are preserved; do not use this model for
sub-percent surface-field accuracy.  The potential is
``V = sum_n (1/r)^(n+1) sum_m [g_n^m cos(m*phi) + h_n^m sin(m*phi)]
P_n^m(cos(theta))`` in R_E units, with theta the colatitude from +Z
and phi = atan2(y, x).  (Condon-Shortley convention, P_n^m(0) = 0 for
m > 0.)  Field components are ``B_r = -dV/dr``,
``B_theta = -(1/r) dV/dtheta``, ``B_phi = -(1/(r sin(theta))) dV/dphi``
rotated back to Cartesian (x, y, z).

``dipole_field`` is kept for API compatibility: it now returns the IGRF
field, with ``m_nt`` scaling only the degree-1 (dipole) coefficients,
relative to |g_1^0| at the epoch.  Hence the classic dipole signs are
retained (equator field points +Z, both poles point -Z), but the field is
no longer exactly ``m_nt`` at the equator / ``-2*m_nt`` at the poles.
Use ``igrf_field`` for the unscaled IGRF field.
"""
import math

# (n, m) -> (g, h, dg/dt, dh/dt) in nT, at epoch 2020.0 (IGRF-13).
# h = 0 and dh/dt = 0 for m = 0.
_COEFFS_2020 = {
    (1, 0): (-30339.4, 0.0, 7.7, 0.0),
    (1, 1): (-5876.0, -531.3, -12.5, -6.6),
    (2, 0): (-4839.9, 0.0, -5.4, 0.0),
    (2, 1): (-2536.9, 2312.7, 0.9, -11.0),
    (2, 2): (1690.1, 938.5, -4.4, -0.9),
    (3, 0): (1630.6, 0.0, 0.9, 0.0),
    (3, 1): (-2638.4, -1166.9, -1.5, 1.9),
    (3, 2): (-555.6, -172.1, -1.0, -0.6),
    (3, 3): (-191.4, 93.9, 0.9, -0.9),
    (4, 0): (-1200.7, 0.0, 0.8, 0.0),
    (4, 1): (594.7, 313.0, -0.5, 0.6),
    (4, 2): (-134.7, -174.8, -0.8, -0.5),
    (4, 3): (33.6, -26.0, -0.4, -0.2),
    (4, 4): (-41.7, -19.4, -0.2, -0.2),
}
_EPOCH = 2020.0


def dynamic_pressure_npa(n_cm3, v_kms):
    return 1.6726e-6 * n_cm3 * (v_kms ** 2)


def subsolar_magnetopause_re(p_dyn, bz_nt):
    if p_dyn <= 0:
        raise ValueError("p_dyn must be > 0, got %r" % (p_dyn,))
    bz_term = (11.4 + 0.013 * bz_nt) if bz_nt >= 0 else (11.4 + 0.14 * bz_nt)
    return max(5.0, bz_term * (p_dyn ** (-1.0 / 6.6)))


def igrf_coefficients(year=_EPOCH):
    """Gauss coefficients (n, m) -> (g, h) in nT at ``year`` (float).

    Linear secular variation from the 2020.0 epoch.  Any finite year is
    accepted (extrapolation of the secular-variation rates).
    """
    if not math.isfinite(year):
        raise ValueError("year must be finite, got %r" % (year,))
    dt = year - _EPOCH
    return {
        key: (g + dt * dg, h + dt * dh)
        for key, (g, h, dg, dh) in _COEFFS_2020.items()
    }


def dipole_tilt_deg(year=_EPOCH):
    """Tilt (deg) of the n=1 dipole axis away from the +Z axis."""
    (g10, _), (g11, h11) = igrf_coefficients(year)[(1, 0)], igrf_coefficients(year)[(1, 1)]
    return math.degrees(math.atan2(math.hypot(g11, h11), abs(g10)))


def _assoc_legendre(n, m, x):
    """Associated Legendre P_n^m(x), Condon-Shortley convention."""
    if m == 0:
        if n == 0:
            return 1.0
        p0, p1 = 1.0, x
        for k in range(2, n + 1):
            p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
        return p1
    # P_m^m(x) = (-1)^m (2m-1)!! (1-x^2)^(m/2)
    pm = 1.0
    for k in range(1, m + 1):
        pm *= -1.0 * (2 * k - 1) * math.sqrt(max(0.0, 1.0 - x * x))
    if n == m:
        return pm
    pn_m1 = x * (2 * m + 1) * pm  # P_{m+1}^m
    if n == m + 1:
        return pn_m1
    pn_m2, pn_m1 = pm, pn_m1
    for k in range(m + 2, n + 1):
        pn_m2, pn_m1 = pn_m1, ((2 * k - 1) * x * pn_m1 - (k + m - 1) * pn_m2) / (k - m)
    return pn_m1


def _igrf_field_impl(x_re, y_re, z_re, coeffs):
    r2 = x_re * x_re + y_re * y_re + z_re * z_re
    if r2 == 0:
        raise ValueError("IGRF field undefined at r == 0")
    r = math.sqrt(r2)
    theta = math.acos(max(-1.0, min(1.0, z_re / r)))
    phi = math.atan2(y_re, x_re)
    # At the poles phi is degenerate and sin(theta) = 0; evaluate at a
    # 1e-8 rad offset (error ~1e-8 relative) with phi = 0.
    if math.sin(theta) < 1e-10:
        theta_eff = 1e-8 if theta <= math.pi / 2 else math.pi - 1e-8
        phi = 0.0
    else:
        theta_eff = theta
    sin_t, cos_t = math.sin(theta_eff), math.cos(theta_eff)
    x = cos_t
    br = btheta = bphi = 0.0
    for (n, m), (g, h) in coeffs.items():
        p = _assoc_legendre(n, m, x)
        # dP/dtheta by central difference (stable, incl. poles).
        d = 1e-6
        dp_dtheta = (_assoc_legendre(n, m, math.cos(theta_eff + d))
                     - _assoc_legendre(n, m, math.cos(theta_eff - d))) / (2 * d)
        cm, sm = math.cos(m * phi), math.sin(m * phi)
        radial_factor = (1.0 / r) ** (n + 2)  # (1/r)^(n+2) for B
        br += (n + 1) * radial_factor * (g * cm + h * sm) * p
        btheta -= radial_factor * (g * cm + h * sm) * dp_dtheta
        if m:
            bphi -= radial_factor * (-g * m * sm + h * m * cm) * p / max(sin_t, 1e-12)
    # Rotate spherical components to Cartesian.
    bx = sin_t * math.cos(phi) * br + cos_t * math.cos(phi) * btheta - math.sin(phi) * bphi
    by = sin_t * math.sin(phi) * br + cos_t * math.sin(phi) * btheta + math.cos(phi) * bphi
    bz = cos_t * br - sin_t * btheta
    return (bx, by, bz)


def igrf_field(x_re, y_re, z_re, year=_EPOCH):
    """IGRF field (Bx, By, Bz) in nT at position (x_re, y_re, z_re) in R_E.

    ``year`` (float) selects the epoch via linear secular variation.
    Raises ValueError at the origin.
    """
    return _igrf_field_impl(x_re, y_re, z_re, igrf_coefficients(year))


def dipole_field(x_re, y_re, z_re, m_nt=31000.0, year=_EPOCH):
    """Backward-compatible field API, now backed by the IGRF model.

    ``m_nt`` scales only the degree-1 (dipole) coefficients, relative
    to |g_1^0| at ``year``; higher harmonics are unscaled.  The default
    ``m_nt=31000.0`` reproduces the old prototype's strength.  Signs are
    preserved: equator field points +Z, both poles point -Z.
    """
    coeffs = igrf_coefficients(year)
    g10, _ = coeffs[(1, 0)]
    scale = m_nt / abs(g10) if g10 != 0 else 1.0
    scaled = dict(coeffs)
    for key in [(1, 0), (1, 1)]:
        g, h = scaled[key]
        scaled[key] = (g * scale, h * scale)
    return _igrf_field_impl(x_re, y_re, z_re, scaled)
