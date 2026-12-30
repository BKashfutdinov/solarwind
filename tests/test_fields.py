import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import pytest

from models.fields import (
    dipole_field, igrf_field, igrf_coefficients, dipole_tilt_deg,
    subsolar_magnetopause_re, dynamic_pressure_npa,
)


def test_equator_field_points_plus_z():
    # IGRF (not a centred dipole): at (1, 0, 0) Bz is still +Z, but the
    # tilt / higher harmonics give substantial Bx, By and Bz != 31000.
    bx, by, bz = dipole_field(1.0, 0.0, 0.0)
    assert bz > 0
    assert 30000.0 < bz < 35000.0
    assert bx > 0 and by > 0  # tilt + higher harmonics
    bx_i, by_i, bz_i = igrf_field(1.0, 0.0, 0.0)
    assert bz_i > 0 and 30000.0 < bz_i < 35000.0


def test_north_pole_field_points_minus_z():
    bx, by, bz = dipole_field(0.0, 0.0, 1.0)
    assert bz < 0
    assert 60000.0 < -bz < 80000.0  # ~ -2 * dipole, plus higher harmonics
    assert by == pytest.approx(0.0, abs=1e-6)
    assert abs(bx) < 500.0  # near-axis; tilt does not leak into By
    assert igrf_field(0.0, 0.0, 1.0)[2] < -60000.0


def test_south_pole_field_points_minus_z():
    # Both poles point -Z (dipole moment along -Z), but higher harmonics
    # break the dipole symmetry: |Bz| at the south pole is much smaller
    # than at the north pole (~35k vs ~76k nT).
    bx, by, bz = dipole_field(0.0, 0.0, -1.0)
    assert bz < 0
    assert 25000.0 < -bz < 45000.0
    assert by == pytest.approx(0.0, abs=1e-6)
    assert abs(bx) < 500.0
    north = igrf_field(0.0, 0.0, 1.0)[2]
    south = igrf_field(0.0, 0.0, -1.0)[2]
    assert abs(north) > 1.5 * abs(south)


def test_igrf_at_r2_equator_decays():
    # Higher harmonics decay faster than the dipole, so Bz/r^3 falls
    # relative to the surface value.
    bz1 = dipole_field(1.0, 0.0, 0.0)[2]
    bz2 = dipole_field(2.0, 0.0, 0.0)[2]
    assert bz2 > 0
    assert bz2 < bz1 / 8.0  # strictly faster than 1/r^3 dipole decay
    assert 3000.0 < bz2 < 4500.0


def test_igrf_off_axis_signs():
    # Tilt breaks the dipole mirror symmetries: Bz at (1, 0, 1) is
    # positive while at (-1, 0, 1) and (1, 0, -1) it is negative
    # (a pure axial dipole would give the same Bz at all three).
    assert dipole_field(1.0, 0.0, 1.0)[2] > 0
    assert dipole_field(-1.0, 0.0, 1.0)[2] < 0
    assert dipole_field(1.0, 0.0, -1.0)[2] < 0


def test_dipole_custom_magnitude_scales_only_dipole_terms():
    # m_nt scales the degree-1 terms linearly; higher harmonics cancel
    # in differences, so equal steps in m_nt give equal field steps
    # (and f(m) - f(0) is exactly the degree-1 part).
    for p in [(1.0, 0.0, 1.0), (2.0, 0.0, 0.0), (0.5, 0.3, -0.7)]:
        step1 = tuple(a - b for a, b in zip(dipole_field(*p, m_nt=2000.0),
                                           dipole_field(*p, m_nt=1000.0)))
        step2 = tuple(a - b for a, b in zip(dipole_field(*p, m_nt=1000.0),
                                           dipole_field(*p, m_nt=0.0)))
        assert step1 == pytest.approx(step2, rel=1e-9, abs=1e-9)
    # Default strength is the historical 31000 nT scale.
    assert dipole_field(1.0, 0.0, 0.0)[2] > dipole_field(1.0, 0.0, 0.0, m_nt=1000.0)[2]


def test_dipole_origin_raises():
    with pytest.raises(ValueError):
        dipole_field(0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        dipole_field(0, 0, 0)
    with pytest.raises(ValueError):
        igrf_field(0.0, 0.0, 0.0)


def test_igrf_coefficients_epoch_and_secular_variation():
    c2020 = igrf_coefficients(2020.0)
    assert c2020[(1, 0)] == pytest.approx((-30339.4, 0.0))
    assert c2020[(1, 1)] == pytest.approx((-5876.0, -531.3))
    assert c2020[(2, 0)][0] == pytest.approx(-4839.9)  # quadrupole present
    # Linear secular variation: 5 years * rate.
    c2025 = igrf_coefficients(2025.0)
    assert c2025[(1, 0)][0] == pytest.approx(-30339.4 + 5 * 7.7)
    assert c2025[(1, 1)][0] == pytest.approx(-5876.0 + 5 * -12.5)
    assert c2025[(1, 1)][1] == pytest.approx(-531.3 + 5 * -6.6)
    # Field changes with year, and g_1^0 magnitude shrinks.
    assert igrf_field(1.0, 0.0, 0.0, year=2025.0) != igrf_field(1.0, 0.0, 0.0, year=2020.0)
    assert abs(c2025[(1, 0)][0]) < abs(c2020[(1, 0)][0])
    with pytest.raises(ValueError):
        igrf_coefficients(float("nan"))


def test_dipole_tilt_about_11_degrees():
    tilt = dipole_tilt_deg(2020.0)
    assert 10.0 < tilt < 12.0  # IGRF dipole axis is tilted from +Z
    # A pure (1,0) dipole would have tilt 0; tilt comes from (1,1) terms.
    assert dipole_tilt_deg(2025.0) == pytest.approx(tilt, abs=0.5)


def test_higher_harmonics_present():
    # Removing higher harmonics (keep only n=1) would restore exact
    # dipole symmetry; the full IGRF is asymmetric in x vs -x at z=0.
    assert igrf_field(1.0, 0.0, 0.0)[2] != pytest.approx(igrf_field(-1.0, 0.0, 0.0)[2], rel=1e-3)
    assert igrf_field(1.0, 0.0, 0.0)[0] != pytest.approx(igrf_field(-1.0, 0.0, 0.0)[0], rel=1e-3)


def test_magnetopause_zero_pressure_raises():
    with pytest.raises(ValueError):
        subsolar_magnetopause_re(0.0, 0.0)


def test_magnetopause_negative_pressure_raises():
    with pytest.raises(ValueError):
        subsolar_magnetopause_re(-1.0, 0.0)
    with pytest.raises(ValueError):
        subsolar_magnetopause_re(-1e-3, 5.0)


def test_magnetopause_reference_and_monotonic():
    assert subsolar_magnetopause_re(1.0, 0.0) == pytest.approx(11.4)
    # Larger dynamic pressure -> smaller standoff distance.
    assert subsolar_magnetopause_re(10.0, 0.0) < subsolar_magnetopause_re(1.0, 0.0)
    # Positive bz_nt slightly increases, negative bz_nt decreases (11.4 + 0.14*bz).
    assert subsolar_magnetopause_re(1.0, 10.0) > subsolar_magnetopause_re(1.0, 0.0)
    assert subsolar_magnetopause_re(1.0, -10.0) < subsolar_magnetopause_re(1.0, 0.0)


def test_magnetopause_minimum_clamp():
    # Very large pressure would give <5 Re; result is floored at 5.
    assert subsolar_magnetopause_re(1e6, 0.0) == pytest.approx(5.0)


def test_dynamic_pressure_basic():
    assert dynamic_pressure_npa(0.0, 400.0) == pytest.approx(0.0)
    assert dynamic_pressure_npa(5.0, 400.0) == pytest.approx(1.6726e-6 * 5.0 * 400.0**2)
