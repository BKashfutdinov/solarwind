"""Empirical Tsyganenko-style external field + Shue/Fairfield boundaries.

The full Tsyganenko (1996/2004) models are fitted current systems
(ring current, tail-sheet, magnetopause / Chapman-Ferraro currents)
whose coefficients are tabulated functions of IMF, dynamic pressure
and Dst.  This module implements the same *structure* with closed-form
empirical scalings, so it is dependency-free and testable, but it is
not a digitisation of the Tsyganenko coefficient tables.  Use it for
weather / regime classification, not for sub-nT field prediction.

Coordinate system: GSM (x sunward, z roughly north), position in R_E,
fields in nT, IMF in nT, ``p_dyn`` in nPa, ``dst`` in nT.

External field = ring-current + tail-sheet + magnetopause currents:

* Ring current: a toroidal current depressing the equatorial field.
  Scaled by ``dst`` (the equatorial depression itself), with a
  dipole-like direction and a smooth radial kernel normalised to 1 at
  the equatorial surface (r = 1 R_E), decaying away from Earth.
* Tail sheet: a north-south current sheet in the tail (x < 0).
  Produces a lobe field ``Bz = -sign(z) * Bt`` across the neutral
  sheet, with ``Bt`` growing tailward and with southward IMF
  (``Bz < 0``); ``Bx`` vanishes on the sheet and ``By`` twists with
  the IMF ``By``.  Smoothly switched on tailward of ~ -8 R_E.
* Magnetopause currents: Chapman-Ferraro currents on the magnetopause
  enhancing the dayside field, ``~ sqrt(p_dyn)``, compressed by
  southward IMF and twisted by IMF ``By``.  Kernel peaks at the
  Shue/Fairfield subsolar magnetopause radius.

Boundaries (Shue & Ness 1998 shape, Fairfield 1971 subsolar scaling):

* Magnetopause: ``R(theta) = R_sub * (1 + A*(1 - cos theta))``,
  ``theta`` from the sunward (+X) direction, ``A = 0.5`` (flares
  tailward, subsolar value preserved by construction).  ``R_sub``
  is the Fairfield formula already in ``models.fields``.
* Bow shock: same flaring form with ``A = 0.7`` and subsolar distance
  ``1.35 * R_sub`` (Fairfield scaling; bow shock lies outside the
  magnetopause at every angle).

``total_field`` = IGRF (``models.fields.igrf_field``) + external.
"""
import math
from dataclasses import dataclass

from solarwind.domain.types import Contour, Slice
from solarwind.domain.models.fields import (
    igrf_field,
    dynamic_pressure_npa,
    subsolar_magnetopause_re,
)

# Empirical constants (documented above; not Tsyganenko table values).
_RING_A = 4.5          # R_E, ring-current kernel scale
_TAIL_X0 = -8.0       # R_E, tail-sheet switch centre
_TAIL_WIDTH = 3.0     # R_E, tail-sheet switch width
_TAIL_B0 = 1.5        # nT, tail-field coefficient
_MP_COEFF = 12.0      # nT at p_dyn = 1 nPa (magnetopause current)
_MP_A = 0.5           # magnetopause flaring
_BS_A = 0.7           # bow-shock flaring
_BS_RATIO = 1.35      # bow-shock / magnetopause subsolar ratio
_DST_RANGE = (-400.0, 200.0)   # nT, accepted Dst range
_IMF_MAX = 200.0      # nT, accepted IMF component magnitude


def _check_finite(name, value):
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


_NEUTRAL_WIDTH = 0.25  # R_E: Bz lobe field transitions smoothly across z=0 (no sign jump)

def _validate_inputs(p_dyn=None, dst=None, imf=None, position=None):
    if p_dyn is not None:
        _check_finite("p_dyn", p_dyn)
        if p_dyn < 0:
            raise ValueError(f"p_dyn must be >= 0, got {p_dyn!r}")
    if dst is not None:
        _check_finite("dst", dst)
        if not (_DST_RANGE[0] <= dst <= _DST_RANGE[1]):
            raise ValueError(f"dst must be in {_DST_RANGE}, got {dst!r}")
    if imf is not None:
        bx, by, bz = imf
        for name, v in (("imf Bx", bx), ("imf By", by), ("imf Bz", bz)):
            _check_finite(name, v)
            if abs(v) > _IMF_MAX:
                raise ValueError(f"{name} must be within +/-{_IMF_MAX} nT, got {v!r}")
    if position is not None:
        for name, v in zip(("x", "y", "z"), position):
            _check_finite(name, v)
        if math.sqrt(sum(v * v for v in position)) < 1e-12:
            raise ValueError("field undefined at the origin")


def _sigmoid(t):
    return 1.0 / (1.0 + math.exp(-t)) if -40.0 < t < 40.0 else (1.0 if t >= 40.0 else 0.0)


def _dipole_direction(x, y, z):
    """Unit dipole-field direction for a moment along -Z (equator: +Z)."""
    r2 = x * x + y * y + z * z
    if r2 == 0.0:
        raise ValueError("field undefined at the origin")
    return (-3.0 * z * x / r2, -3.0 * z * y / r2, 1.0 - 3.0 * z * z / r2)


def ring_current_field(x, y, z, dst_nt):
    """Ring-current field (Bx, By, Bz) in nT at (x, y, z) in R_E.

    ``dst_nt`` < 0 (storm) depresses the equatorial field: at (1, 0, 0)
    the contribution is exactly ``(0, 0, dst_nt)``.
    """
    _validate_inputs(dst=dst_nt, position=(x, y, z))
    if dst_nt == 0.0:
        return (0.0, 0.0, 0.0)
    rho2 = x * x + y * y
    r2 = rho2 + z * z
    # Kernel normalised to 1 at (rho=1, z=0); smooth decay with r.
    w = 1.0 / (1.0 + rho2 / _RING_A ** 2 + z * z / _RING_A ** 2)
    w0 = 1.0 / (1.0 + 1.0 / _RING_A ** 2)
    w /= w0
    ex, ey, ez = _dipole_direction(x, y, z)
    scale = dst_nt * w
    return (scale * ex, scale * ey, scale * ez)


def tail_sheet_field(x, y, z, imf):
    """Tail-sheet (neutral-sheet / lobe) field (Bx, By, Bz) in nT.

    ``imf`` is ``(Bx, By, Bz)`` in nT.  ``Bz`` transitions smoothly
    across the neutral sheet (``z = 0``) via ``tanh(z / _NEUTRAL_WIDTH)``
    (no discontinuous sign jump at ``z == 0``); it grows tailward
    and with southward IMF.  ``By`` follows the IMF ``By`` with a
    tailward twist factor.
    """
    _validate_inputs(imf=imf, position=(x, y, z))
    bx, by, bz = imf
    weight = _sigmoid((-x - _TAIL_X0) / _TAIL_WIDTH)  # 0 dayside, 1 tail
    if weight == 0.0:
        return (0.0, 0.0, 0.0)
    # Tailward distance beyond the switch centre, sqrt for slow growth.
    bt = _TAIL_B0 * math.sqrt(max(0.0, -x - 5.0)) * (
        1.0 + 0.2 * max(0.0, -bz) / 5.0
    )
    bt *= weight
    # Smooth neutral-sheet transition: tanh(z/width) -> 0 at z=0, -> +/-1 far.
    bz_tail = -bt * math.tanh(z / _NEUTRAL_WIDTH)
    rho = math.hypot(x, y)
    # Field lines bend tailward away from the sheet; Bx vanishes on it.
    bx_tail = -0.5 * bt * (z / math.hypot(rho, z)) if math.hypot(rho, z) else 0.0
    # Twist: By fraction of IMF By grows tailward, capped at 0.8.
    twist = min(0.8, 0.3 + 0.1 * max(0.0, -x - 5.0) / 10.0)
    by_tail = by * twist * weight
    return (bx_tail, by_tail, bz_tail)


def magnetopause_current_field(x, y, z, imf, p_dyn):
    """Magnetopause (Chapman-Ferraro) current field (Bx, By, Bz) in nT.

    Scales as ``sqrt(p_dyn)``, peaks at the subsolar magnetopause
    radius, is enhanced by southward IMF, and twists with IMF ``By``.
    """
    _validate_inputs(p_dyn=p_dyn, imf=imf, position=(x, y, z))
    if p_dyn == 0.0:
        return (0.0, 0.0, 0.0)
    bx, by, bz = imf
    r_mp = subsolar_magnetopause_re(p_dyn, bz)
    r = math.sqrt(x * x + y * y + z * z)
    # Dayside-only factor and radial kernel peaked at r_mp.
    dayside = _sigmoid(x / 3.0)
    radial = math.exp(-0.5 * ((r - r_mp) / (0.6 * r_mp)) ** 2)
    # Southward IMF compresses the dayside; capped for sanity.
    bz_factor = min(1.5, max(0.5, 1.0 - 0.05 * bz))
    amp = _MP_COEFF * math.sqrt(p_dyn) * dayside * radial * bz_factor
    ex, ey, ez = _dipole_direction(x, y, z)
    return (amp * ex, amp * ey + by * 0.3 * dayside * radial, amp * ez)


def external_field(x, y, z, imf=(0.0, 0.0, 0.0), p_dyn=0.0, dst_nt=0.0):
    """Total external (current-system) field (Bx, By, Bz) in nT.

    Sum of ring-current, tail-sheet and magnetopause currents,
    parameterised by ``imf`` (nT), ``p_dyn`` (nPa) and ``dst_nt`` (nT).
    """
    _validate_inputs(p_dyn=p_dyn, dst=dst_nt, imf=imf, position=(x, y, z))
    ring = ring_current_field(x, y, z, dst_nt)
    tail = tail_sheet_field(x, y, z, imf)
    mp = magnetopause_current_field(x, y, z, imf, p_dyn)
    return tuple(a + b + c for a, b, c in zip(ring, tail, mp))


def total_field(x, y, z, imf=(0.0, 0.0, 0.0), p_dyn=0.0, dst_nt=0.0,
                year=2020.0):
    """IGRF internal + external field (Bx, By, Bz) in nT."""
    _validate_inputs(p_dyn=p_dyn, dst=dst_nt, imf=imf, position=(x, y, z))
    internal = igrf_field(x, y, z, year=year)
    external = external_field(x, y, z, imf=imf, p_dyn=p_dyn, dst_nt=dst_nt)
    return tuple(a + b for a, b in zip(internal, external))


@dataclass(frozen=True)
class ExternalFieldParams:
    """Driver parameters for the external field (validated on creation)."""
    imf: tuple = (0.0, 0.0, 0.0)
    p_dyn: float = 0.0
    dst_nt: float = 0.0
    year: float = 2020.0

    def __post_init__(self):
        _validate_inputs(p_dyn=self.p_dyn, dst=self.dst_nt, imf=self.imf)
        _check_finite("year", self.year)

    def field_at(self, x, y, z):
        return total_field(x, y, z, imf=self.imf, p_dyn=self.p_dyn,
                          dst_nt=self.dst_nt, year=self.year)


# --- Shue / Fairfield boundaries -------------------------------------------

def _validate_boundary_inputs(p_dyn, bz_nt, theta=None):
    _check_finite("p_dyn", p_dyn)
    if p_dyn <= 0:
        raise ValueError(f"p_dyn must be > 0, got {p_dyn!r}")
    _check_finite("bz_nt", bz_nt)
    if abs(bz_nt) > _IMF_MAX:
        raise ValueError(f"bz_nt must be within +/-{_IMF_MAX} nT, got {bz_nt!r}")
    if theta is not None:
        _check_finite("theta", theta)


def shue_magnetopause_radius(theta_rad, p_dyn, bz_nt):
    """Magnetopause radial distance (R_E) at angle ``theta_rad`` from +X.

    ``theta = 0`` is the subsolar point (Fairfield subsolar radius);
    the surface flares tailward.
    """
    _validate_boundary_inputs(p_dyn, bz_nt, theta=theta_rad)
    return subsolar_magnetopause_re(p_dyn, bz_nt) * (
        1.0 + _MP_A * (1.0 - math.cos(theta_rad))
    )


def magnetopause_point(theta_rad, phi_rad, p_dyn, bz_nt):
    """Point (x, y, z) in R_E on the magnetopause.

    ``theta`` from +X, ``phi`` in the Y-Z plane (y = rho cos phi,
    z = rho sin phi).
    """
    _validate_boundary_inputs(p_dyn, bz_nt, theta=theta_rad)
    _check_finite("phi", phi_rad)
    r = shue_magnetopause_radius(theta_rad, p_dyn, bz_nt)
    rho = r * math.sin(theta_rad)
    return (r * math.cos(theta_rad), rho * math.cos(phi_rad),
            rho * math.sin(phi_rad))


def magnetopause_surface(p_dyn, bz_nt, n_theta=24, n_phi=24):
    """Grid of magnetopause points (list of (x, y, z) in R_E)."""
    if n_theta < 2 or n_phi < 1:
        raise ValueError("n_theta must be >= 2 and n_phi >= 1")
    pts = []
    for i in range(n_theta):
        theta = math.pi * i / (n_theta - 1)
        for j in range(n_phi):
            phi = 2.0 * math.pi * j / n_phi
            pts.append(magnetopause_point(theta, phi, p_dyn, bz_nt))
    return pts


def is_inside_magnetopause(x, y, z, p_dyn, bz_nt):
    """True if (x, y, z) in R_E is inside the Shue magnetopause."""
    _validate_boundary_inputs(p_dyn, bz_nt)
    _check_finite("x", x); _check_finite("y", y); _check_finite("z", z)
    r = math.sqrt(x * x + y * y + z * z)
    if r == 0.0:
        return True
    theta = math.acos(max(-1.0, min(1.0, x / r)))
    return r < shue_magnetopause_radius(theta, p_dyn, bz_nt)


def bow_shock_subsolar_re(p_dyn, bz_nt):
    """Fairfield subsolar bow-shock distance (R_E), ``1.35 * R_mp``."""
    _validate_boundary_inputs(p_dyn, bz_nt)
    return _BS_RATIO * subsolar_magnetopause_re(p_dyn, bz_nt)


def bow_shock_radius(theta_rad, p_dyn, bz_nt):
    """Bow-shock radial distance (R_E) at angle ``theta_rad`` from +X."""
    _validate_boundary_inputs(p_dyn, bz_nt, theta=theta_rad)
    return bow_shock_subsolar_re(p_dyn, bz_nt) * (
        1.0 + _BS_A * (1.0 - math.cos(theta_rad))
    )


def bow_shock_point(theta_rad, phi_rad, p_dyn, bz_nt):
    """Point (x, y, z) in R_E on the bow shock (see magnetopause_point)."""
    _validate_boundary_inputs(p_dyn, bz_nt, theta=theta_rad)
    _check_finite("phi", phi_rad)
    r = bow_shock_radius(theta_rad, p_dyn, bz_nt)
    rho = r * math.sin(theta_rad)
    return (r * math.cos(theta_rad), rho * math.cos(phi_rad),
            rho * math.sin(phi_rad))


def bow_shock_surface(p_dyn, bz_nt, n_theta=24, n_phi=24):
    """Grid of bow-shock points (list of (x, y, z) in R_E)."""
    if n_theta < 2 or n_phi < 1:
        raise ValueError("n_theta must be >= 2 and n_phi >= 1")
    return [
        bow_shock_point(math.pi * i / (n_theta - 1),
                        2.0 * math.pi * j / n_phi, p_dyn, bz_nt)
        for i in range(n_theta) for j in range(n_phi)
    ]


def is_inside_bow_shock(x, y, z, p_dyn, bz_nt):
    """True if (x, y, z) in R_E is inside the bow shock."""
    _validate_boundary_inputs(p_dyn, bz_nt)
    _check_finite("x", x); _check_finite("y", y); _check_finite("z", z)
    r = math.sqrt(x * x + y * y + z * z)
    if r == 0.0:
        return True
    theta = math.acos(max(-1.0, min(1.0, x / r)))
    return r < bow_shock_radius(theta, p_dyn, bz_nt)


def field_from_pressure(n_cm3, v_kms, imf, dst_nt, position, year=2020.0):
    """Total field at ``position`` with ``p_dyn`` from (n, v) via nPa."""
    p_dyn = dynamic_pressure_npa(n_cm3, v_kms)
    return total_field(position[0], position[1], position[2],
                      imf=imf, p_dyn=p_dyn, dst_nt=dst_nt, year=year)


# --- Shared polar-slice / field-line helpers ------------------------------
# Single source for the ``(r*cos a, r*sin a)`` boundary contours and the
# RK2/Euler field-line trace used by both ``application/scene_builder``
# (typed ``Slice`` contours) and ``infrastructure/viz/cross_section``
# (JSON dicts).  Keeping the theta convention, validation and trace loop
# here prevents the two callers drifting apart.

def _validate_p_dyn_bz(p_dyn, bz_nt):
    """Shared driver validation for boundary contours (mirrors the
    ``_validate_boundary_inputs`` rules used by the radius functions)."""
    _validate_boundary_inputs(p_dyn, bz_nt)


def _boundary_radius_fn(kind, p_dyn, bz_nt):
    """Radius-vs-angle function for one boundary kind (``earth`` is 1)."""
    if kind == "earth":
        return lambda _a: 1.0
    if kind == "magnetopause":
        return lambda a: shue_magnetopause_radius(a, p_dyn, bz_nt)
    if kind == "bow_shock":
        return lambda a: bow_shock_radius(a, p_dyn, bz_nt)
    raise ValueError(f"unknown contour kind {kind!r}")


def polar_contour_points(kind, p_dyn, bz_nt, n=72):
    """``(r*cos a, r*sin a)`` pairs for a boundary kind, ``a`` in ``[0, 2pi)``.

    ``n`` must be >= 8.  Returns ``(first, second)`` tuples; callers
    name the axes (``x``/``z``, ``x``/``y`` or ``y``/``z``).
    """
    _validate_p_dyn_bz(p_dyn, bz_nt)
    if n < 8:
        raise ValueError("n must be >= 8")
    fn = _boundary_radius_fn(kind, p_dyn, bz_nt)
    th = [2.0 * math.pi * i / n for i in range(n)]
    return (tuple(fn(a) * math.cos(a) for a in th),
            tuple(fn(a) * math.sin(a) for a in th))


def terminator_contour_points(kind, p_dyn, bz_nt, n=72):
    """X=0 (theta=pi/2) circle of radius ``fn(pi/2)`` in ``(y, z)``."""
    _validate_p_dyn_bz(p_dyn, bz_nt)
    if n < 8:
        raise ValueError("n must be >= 8")
    r = _boundary_radius_fn(kind, p_dyn, bz_nt)(math.pi / 2)
    th = [2.0 * math.pi * i / n for i in range(n)]
    return (tuple(r * math.cos(a) for a in th),
            tuple(r * math.sin(a) for a in th))


def trace_field_line(seed, imf=(0.0, 0.0, 0.0), p_dyn=0.0, dst_nt=0.0,
                     step=0.3, max_steps=160, r_min=1.05, r_max=35.0,
                     project=None):
    """RK2/Euler trace along +/-B from ``seed``; returns points from the
    ``-`` branch (reversed) through the seed to the ``+`` branch.

    ``project`` (optional) re-projects each stepped point, e.g. onto a
    plane by zeroing the other coordinate.
    """
    def direction(p):
        b = total_field(p[0], p[1], p[2], imf=imf, p_dyn=p_dyn, dst_nt=dst_nt)
        n = math.sqrt(sum(c * c for c in b))
        return None if n < 1e-9 else tuple(c / n for c in b)
    def walk(sign):
        pts, p = [], tuple(float(v) for v in seed)
        for _ in range(max_steps):
            d = direction(p)
            if d is None:
                break
            q = tuple(p[i] + sign * step * d[i] for i in range(3))
            if math.sqrt(sum(c * c for c in q)) < r_min or math.sqrt(sum(c * c for c in q)) > r_max:
                break
            if project is not None:
                q = project(q)
            pts.append(q); p = q
        return pts
    return list(reversed(walk(-1))) + [tuple(float(v) for v in seed)] + walk(1)


def build_slice(plane, p_dyn, bz_nt, n=72):
    """Single assembly for typed ``Slice`` (all planes incl. yz).

    Uses polar_contour_points for xz/xy and terminator_contour_points
    for yz; validates plane once. Changing Slice/contour format
    touches only this function (plus the Contour/Slice definitions).
    """
    if plane not in ("xz", "xy", "yz"):
        raise ValueError(f"plane must be one of ('xz', 'xy', 'yz'), got {plane!r}")
    _validate_p_dyn_bz(p_dyn, bz_nt)
    if n < 8:
        raise ValueError("n must be >= 8")
    fn = terminator_contour_points if plane == "yz" else polar_contour_points
    return Slice(
        magnetopause=Contour(*fn("magnetopause", p_dyn, bz_nt, n=n)),
        bow_shock=Contour(*fn("bow_shock", p_dyn, bz_nt, n=n)),
        earth=Contour(*fn("earth", p_dyn, bz_nt, n=n)),
        p_dyn_npa=p_dyn, bz_gsm_nt=bz_nt,
    )

def slice_contours_dict(plane, p_dyn, bz_nt, n=72):
    """JSON-dict form of the same assembly (single source).

    Axis naming is the only difference from ``build_slice``: xz->z,
    xy->y, yz->(y,z). Values are rounded to 4dp as before.
    """
    if plane not in ("xz", "xy", "yz"):
        raise ValueError(f"plane must be one of ('xz', 'xy', 'yz'), got {plane!r}")
    _validate_p_dyn_bz(p_dyn, bz_nt)
    if n < 8:
        raise ValueError("n must be >= 8")
    fn = terminator_contour_points if plane == "yz" else polar_contour_points
    if plane == "yz":
        return {kind: {"y": [round(v, 4) for v in t1], "z": [round(v, 4) for v in t2]}
                for kind in ("earth", "magnetopause", "bow_shock")
                for t1, t2 in [fn(kind, p_dyn, bz_nt, n=n)]}
    axis = "z" if plane == "xz" else "y"
    return {kind: {"x": [round(v, 4) for v in t1], axis: [round(v, 4) for v in t2]}
            for kind in ("earth", "magnetopause", "bow_shock")
            for t1, t2 in [fn(kind, p_dyn, bz_nt, n=n)]}
