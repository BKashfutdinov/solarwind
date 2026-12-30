import os, sys, math

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from models.fields import igrf_field, subsolar_magnetopause_re, dynamic_pressure_npa
from models.external_field import (
    ring_current_field, tail_sheet_field, magnetopause_current_field,
    external_field, total_field, ExternalFieldParams,
    shue_magnetopause_radius, magnetopause_point, magnetopause_surface,
    is_inside_magnetopause, bow_shock_subsolar_re, bow_shock_radius,
    bow_shock_point, bow_shock_surface, is_inside_bow_shock,
    field_from_pressure,
)


def norm(v): return math.sqrt(sum(c * c for c in v))


# --- ring current -----------------------------------------------------------
def test_ring_current_zero_dst():
    assert ring_current_field(1.0, 0.0, 0.0, 0.0) == (0.0, 0.0, 0.0)
    assert ring_current_field(3.0, 1.0, -2.0, 0.0) == (0.0, 0.0, 0.0)


def test_ring_current_equator_depression():
    # Normalised to exactly dst at (1, 0, 0), dipole direction +Z there.
    assert ring_current_field(1.0, 0.0, 0.0, -100.0) == pytest.approx((0.0, 0.0, -100.0))
    assert ring_current_field(1.0, 0.0, 0.0, -20.0)[2] == pytest.approx(-20.0)


def test_ring_current_linear_in_dst_and_decays():
    a = ring_current_field(2.0, 0.0, 0.0, -50.0)
    b = ring_current_field(2.0, 0.0, 0.0, -100.0)
    assert tuple(2 * c for c in a) == pytest.approx(b)
    assert abs(ring_current_field(10.0, 0.0, 0.0, -100.0)[2]) < 100.0
    assert abs(ring_current_field(2.0, 0.0, 0.0, -100.0)[2]) < 100.0


def test_ring_current_off_axis_direction():
    # At (1, 0, 1) dipole direction has Bx > 0 and Bz > 0.
    bx, by, bz = ring_current_field(1.0, 0.0, 1.0, -100.0)
    assert bx > 0 and bz > 0 and by == 0.0


def test_ring_current_bad_inputs():
    with pytest.raises(ValueError):
        ring_current_field(0.0, 0.0, 0.0, -10.0)
    with pytest.raises(ValueError):
        ring_current_field(1.0, 0.0, 0.0, -401.0)
    with pytest.raises(ValueError):
        ring_current_field(1.0, 0.0, 0.0, float("nan"))


# --- tail sheet -------------------------------------------------------------
def test_tail_sheet_neutral_sheet_sign_flip():
    north = tail_sheet_field(-20.0, 0.0, 1.0, (0.0, 0.0, 0.0))
    south = tail_sheet_field(-20.0, 0.0, -1.0, (0.0, 0.0, 0.0))
    assert north[2] < 0 and south[2] > 0
    assert north[2] == pytest.approx(-south[2])
    assert tail_sheet_field(-20.0, 0.0, 0.0, (0.0, 0.0, 0.0))[2] == 0.0


def test_tail_sheet_grows_tailward_and_with_southward_imf():
    assert abs(tail_sheet_field(-20.0, 0.0, 1.0, (0.0, 0.0, 0.0))[2]) \
        > abs(tail_sheet_field(-10.0, 0.0, 1.0, (0.0, 0.0, 0.0))[2])
    assert abs(tail_sheet_field(-20.0, 0.0, 1.0, (0.0, 0.0, -10.0))[2]) \
        > abs(tail_sheet_field(-20.0, 0.0, 1.0, (0.0, 0.0, 10.0))[2])


def test_tail_sheet_by_twist_and_dayside_quiet():
    assert tail_sheet_field(-20.0, 0.0, 0.0, (0.0, 10.0, 0.0))[1] > 0
    assert tail_sheet_field(-20.0, 0.0, 0.0, (0.0, -10.0, 0.0))[1] < 0
    # Dayside (x > 0): essentially quiet.
    assert norm(tail_sheet_field(20.0, 0.0, 1.0, (0.0, 5.0, -5.0))) < 0.1


def test_tail_sheet_bad_inputs():
    with pytest.raises(ValueError):
        tail_sheet_field(-20.0, 0.0, 1.0, (0.0, 0.0, 201.0))
    with pytest.raises(ValueError):
        tail_sheet_field(-20.0, 0.0, 1.0, (float("nan"), 0.0, 0.0))


# --- magnetopause currents --------------------------------------------------
def test_magnetopause_current_zero_pressure():
    assert magnetopause_current_field(11.4, 0.0, 0.0, (0.0, 0.0, 0.0), 0.0) == (0.0, 0.0, 0.0)


def test_magnetopause_current_dayside_positive_and_pressure_scaling():
    assert magnetopause_current_field(11.4, 0.0, 0.0, (0.0, 0.0, 0.0), 1.0)[2] > 0
    assert magnetopause_current_field(11.4, 0.0, 0.0, (0.0, 0.0, 0.0), 4.0)[2] \
        > magnetopause_current_field(11.4, 0.0, 0.0, (0.0, 0.0, 0.0), 1.0)[2]
    # Tail side is essentially quiet.
    assert norm(magnetopause_current_field(-20.0, 0.0, 0.0, (0.0, 0.0, 0.0), 1.0)) < 0.01


def test_magnetopause_current_southward_imf_enhances():
    south = magnetopause_current_field(11.4, 0.0, 0.0, (0.0, 0.0, -10.0), 1.0)[2]
    north = magnetopause_current_field(11.4, 0.0, 0.0, (0.0, 0.0, 10.0), 1.0)[2]
    assert south > north


def test_magnetopause_current_bad_inputs():
    with pytest.raises(ValueError):
        magnetopause_current_field(11.4, 0.0, 0.0, (0.0, 0.0, 0.0), -1.0)
    with pytest.raises(ValueError):
        magnetopause_current_field(0.0, 0.0, 0.0, (0.0, 0.0, 0.0), 1.0)


# --- combined external / total --------------------------------------------
def test_external_field_zero_drivers():
    assert external_field(5.0, 0.0, 0.0) == (0.0, 0.0, 0.0)


def test_external_field_is_sum_of_components():
    args = (2.0, 1.0, -1.0)
    imf, p, dst = (0.0, 3.0, -5.0), 2.0, -40.0
    expected = tuple(
        a + b + c for a, b, c in zip(
            ring_current_field(*args, dst),
            tail_sheet_field(*args, imf),
            magnetopause_current_field(*args, imf, p),
        )
    )
    assert external_field(*args, imf=imf, p_dyn=p, dst_nt=dst) == pytest.approx(expected)


def test_total_field_reduces_to_igrf_when_drivers_zero():
    assert total_field(1.0, 0.0, 0.0) == pytest.approx(igrf_field(1.0, 0.0, 0.0))
    # Storm depresses the equatorial field relative to quiet IGRF.
    assert total_field(1.0, 0.0, 0.0, dst_nt=-100.0)[2] \
        < total_field(1.0, 0.0, 0.0)[2]


def test_total_field_bad_inputs():
    with pytest.raises(ValueError):
        total_field(0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        external_field(1.0, 0.0, 0.0, dst_nt=-500.0)
    with pytest.raises(ValueError):
        total_field(1.0, 0.0, 0.0, p_dyn=-1.0)


def test_params_dataclass_and_field_from_pressure():
    p = ExternalFieldParams(imf=(0.0, 0.0, -5.0), p_dyn=1.0, dst_nt=-20.0)
    assert p.field_at(1.0, 0.0, 0.0) == pytest.approx(
        total_field(1.0, 0.0, 0.0, imf=(0.0, 0.0, -5.0), p_dyn=1.0, dst_nt=-20.0))
    with pytest.raises(ValueError):
        ExternalFieldParams(p_dyn=-1.0)
    assert field_from_pressure(5.0, 400.0, (0.0, 0.0, 0.0), 0.0, (1.0, 0.0, 0.0)) \
        == pytest.approx(total_field(1.0, 0.0, 0.0,
                                     p_dyn=dynamic_pressure_npa(5.0, 400.0)))


# --- Shue / Fairfield magnetopause ----------------------------------------
def test_shue_subsolar_matches_fairfield():
    for p, bz in [(1.0, 0.0), (2.0, -5.0), (0.5, 10.0), (10.0, -20.0)]:
        assert shue_magnetopause_radius(0.0, p, bz) == pytest.approx(subsolar_magnetopause_re(p, bz))


def test_shue_flares_tailward_and_monotonic_in_pressure():
    assert shue_magnetopause_radius(math.pi, 1.0, 0.0) > shue_magnetopause_radius(0.0, 1.0, 0.0)
    assert shue_magnetopause_radius(math.pi / 2, 1.0, 0.0) > shue_magnetopause_radius(0.0, 1.0, 0.0)
    assert shue_magnetopause_radius(0.0, 10.0, 0.0) < shue_magnetopause_radius(0.0, 1.0, 0.0)
    assert shue_magnetopause_radius(math.pi, 1.0, -10.0) < shue_magnetopause_radius(math.pi, 1.0, 10.0)


def test_magnetopause_point_on_surface_and_inside_test():
    pt = magnetopause_point(0.0, 0.0, 1.0, 0.0)
    assert pt == pytest.approx((11.4, 0.0, 0.0))
    assert norm(pt) == pytest.approx(shue_magnetopause_radius(0.0, 1.0, 0.0))
    assert is_inside_magnetopause(6.6, 0.0, 0.0, 1.0, 0.0)
    assert not is_inside_magnetopause(20.0, 0.0, 0.0, 1.0, 0.0)
    assert is_inside_magnetopause(0.0, 0.0, 0.0, 1.0, 0.0)  # origin inside


def test_magnetopause_surface_grid():
    pts = magnetopause_surface(1.0, 0.0, n_theta=5, n_phi=4)
    assert len(pts) == 20
    assert pts[0] == pytest.approx((11.4, 0.0, 0.0))
    assert all(norm(p) >= subsolar_magnetopause_re(1.0, 0.0) - 1e-9 for p in pts)
    with pytest.raises(ValueError):
        magnetopause_surface(1.0, 0.0, n_theta=1)


def test_boundary_bad_inputs():
    with pytest.raises(ValueError):
        shue_magnetopause_radius(0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        shue_magnetopause_radius(0.0, -1.0, 0.0)
    with pytest.raises(ValueError):
        shue_magnetopause_radius(float("nan"), 1.0, 0.0)
    with pytest.raises(ValueError):
        is_inside_magnetopause(1.0, 0.0, 0.0, 0.0, 0.0)


# --- Bow shock -------------------------------------------------------------
def test_bow_shock_outside_magnetopause_everywhere():
    for theta in [0.0, math.pi / 4, math.pi / 2, math.pi]:
        assert bow_shock_radius(theta, 1.0, 0.0) > shue_magnetopause_radius(theta, 1.0, 0.0)
    assert bow_shock_subsolar_re(1.0, 0.0) == pytest.approx(1.35 * 11.4)
    assert bow_shock_subsolar_re(10.0, 0.0) < bow_shock_subsolar_re(1.0, 0.0)


def test_bow_shock_point_and_inside():
    assert bow_shock_point(0.0, 0.0, 1.0, 0.0) == pytest.approx((1.35 * 11.4, 0.0, 0.0))
    assert is_inside_bow_shock(15.0, 0.0, 0.0, 1.0, 0.0)
    assert not is_inside_bow_shock(20.0, 0.0, 0.0, 1.0, 0.0)
    pts = bow_shock_surface(1.0, 0.0, n_theta=3, n_phi=2)
    assert len(pts) == 6
    assert all(norm(p) > subsolar_magnetopause_re(1.0, 0.0) for p in pts)
    with pytest.raises(ValueError):
        bow_shock_radius(0.0, 0.0, 0.0)
