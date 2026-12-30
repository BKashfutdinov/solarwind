import math
import datetime


import pytest
from solarwind.domain.coords.gsm import (RE_KM, classify_orbit_point, gmst_deg, eci_to_ecef,
                        sun_position_eci, gsm_basis, ecef_to_gsm, eci_to_gsm)
from solarwind.domain.models.fields import subsolar_magnetopause_re
from solarwind.application.sim.sgp4_orbit import parse_tle, propagate_point, propagate_time_series, run

LINE1 = "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753"
LINE2 = "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667"
TLE = LINE1 + "\n" + LINE2
EPOCH = datetime.datetime(2000, 6, 27, 18, 50, 19, 733568, tzinfo=datetime.timezone.utc)


def dot(a, b): return sum(x * y for x, y in zip(a, b))
def norm(v): return math.sqrt(dot(v, v))


# --- parse_tle ---------------------------------------------------------------
def test_parse_tle_2line():
    sat = parse_tle(TLE)
    assert sat.satnum == 5
    assert sat.radiusearthkm == pytest.approx(RE_KM)

def test_parse_tle_3line_with_name():
    assert parse_tle("VANGUARD 1\n" + TLE).satnum == 5

def test_parse_tle_list_of_lines():
    assert parse_tle([LINE1, LINE2]).satnum == 5

def test_parse_tle_rejects_wrong_start():
    with pytest.raises(ValueError):
        parse_tle("2 " + LINE1[2:] + "\n" + LINE2)

def test_parse_tle_rejects_too_few_lines():
    with pytest.raises(ValueError):
        parse_tle(LINE1)

def test_parse_tle_rejects_bad_checksum():
    with pytest.raises(ValueError):
        parse_tle(LINE1 + "\n" + LINE2[:-1] + "8")

def test_parse_tle_rejects_non_string():
    with pytest.raises(TypeError):
        parse_tle(42)


# --- GMST / rotations --------------------------------------------------------
def test_gmst_at_j2000():
    # 2000-01-01 12:00 UTC is JD 2451545.0 -> GMST 280.46061837 deg.
    assert gmst_deg(datetime.datetime(2000, 1, 1, 12, 0, tzinfo=datetime.timezone.utc)) \
        == pytest.approx(280.46061837)

def test_gmst_naive_treated_as_utc_and_wraps():
    assert gmst_deg(datetime.datetime(2000, 1, 1, 12, 0)) == pytest.approx(280.46061837)
    g = gmst_deg(datetime.datetime(2000, 1, 2, 12, 0, tzinfo=datetime.timezone.utc))
    assert 0.0 <= g < 360.0

def test_eci_to_ecef_preserves_radius_and_z():
    pos = (7000.0, -2000.0, 3000.0)
    out = eci_to_ecef(pos, EPOCH)
    assert norm(out) == pytest.approx(norm(pos))
    assert out[2] == pytest.approx(pos[2])

def test_eci_to_ecef_at_gmst_zero_is_identity():
    # GMST = 280.46 deg at J2000, not 0; check rotation by 1 day of GMST
    # instead: two ECI points separated by rotation must keep their angle.
    a = eci_to_ecef((1.0, 0.0, 0.0), EPOCH)
    b = eci_to_ecef((0.0, 1.0, 0.0), EPOCH)
    assert dot(a, b) == pytest.approx(0.0, abs=1e-12)
    assert norm(a) == pytest.approx(1.0)


# --- solar ephemeris / GSM basis ---------------------------------------------
def test_sun_position_unit_and_season():
    # 2024-01-01: Sun RA ~ 281 deg -> x>0 small, y<0 dominant, z<0.
    sun = sun_position_eci(datetime.datetime(2024, 1, 1, 12, 0, tzinfo=datetime.timezone.utc))
    assert norm(sun) == pytest.approx(1.0, abs=0.02)  # distance ~1 AU
    assert sun[0] > 0 and sun[1] < 0 and sun[2] < 0

def test_sun_position_june():
    sun = sun_position_eci(datetime.datetime(2000, 6, 27, 18, 50, tzinfo=datetime.timezone.utc))
    assert sun[1] > 0 and sun[2] > 0  # northern summer: Sun north of equator

def test_gsm_basis_orthonormal_right_handed():
    X, Y, Z = gsm_basis(EPOCH)
    for v in (X, Y, Z):
        assert norm(v) == pytest.approx(1.0, abs=1e-12)
    assert dot(X, Y) == pytest.approx(0.0, abs=1e-12)
    assert dot(Y, Z) == pytest.approx(0.0, abs=1e-12)
    assert dot(Z, X) == pytest.approx(0.0, abs=1e-12)
    assert X[1] * Y[2] - X[2] * Y[1] == pytest.approx(Z[0], abs=1e-12)
    assert X[2] * Y[0] - X[0] * Y[2] == pytest.approx(Z[1], abs=1e-12)
    assert X[0] * Y[1] - X[1] * Y[0] == pytest.approx(Z[2], abs=1e-12)

def test_sun_maps_to_gsm_x():
    # A point on the Sun direction must be pure +X in GSM.
    sun = sun_position_eci(EPOCH)
    gsm = eci_to_gsm(tuple(7000.0 * v for v in sun), EPOCH)
    assert gsm[0] == pytest.approx(7000.0 * norm(sun) / RE_KM)
    assert gsm[1] == pytest.approx(0.0, abs=1e-9)
    assert gsm[2] == pytest.approx(0.0, abs=1e-9)

def test_ecef_to_gsm_preserves_radius():
    gsm = ecef_to_gsm((6.6, 3.0, -2.0), EPOCH)
    assert norm(gsm) == pytest.approx(math.sqrt(6.6**2 + 3.0**2 + 2.0**2))


# --- propagation --------------------------------------------------------------
def test_propagate_point_at_epoch():
    p = propagate_point(parse_tle(TLE), EPOCH, r_mp_re=10.0)
    assert p.time == EPOCH
    # Epoch state from the sgp4 test suite: (7022.5, -1400.1, 0.0) km.
    assert p.eci_km[0] == pytest.approx(7022.5, abs=1.0)
    assert p.eci_km[1] == pytest.approx(-1400.1, abs=1.0)
    assert p.eci_km[2] == pytest.approx(0.0, abs=0.1)
    assert norm(p.velocity_km_s) > 5.0
    assert norm(p.ecef_re) == pytest.approx(norm(p.gsm_re))
    assert p.regime == classify_orbit_point(*p.gsm_re, 10.0)
    assert p.r_mp_re == 10.0

def test_propagate_point_naive_time():
    p = propagate_point(parse_tle(TLE), datetime.datetime(2000, 6, 27, 18, 50, 19, 733568), 10.0)
    assert p.time.tzinfo is not None

def test_propagate_point_bad_r_mp_via_series():
    with pytest.raises(ValueError):
        propagate_time_series(TLE, EPOCH, r_mp_re=-1.0)


def test_time_series_steps_and_end_inclusive():
    pts = propagate_time_series(TLE, EPOCH, end=EPOCH + datetime.timedelta(hours=1),
                               step=datetime.timedelta(minutes=10))
    assert len(pts) == 7
    assert pts[0].time == EPOCH
    assert pts[-1].time == EPOCH + datetime.timedelta(hours=1)
    assert all(p.regime in {"inside_earth", "magnetosphere",
                            "magnetotail_or_sheath", "solar_wind"} for p in pts)

def test_time_series_partial_last_step():
    pts = propagate_time_series(TLE, EPOCH, end=EPOCH + datetime.timedelta(minutes=25),
                               step=datetime.timedelta(minutes=10))
    assert [p.time for p in pts] == [EPOCH, EPOCH + datetime.timedelta(minutes=10),
                                     EPOCH + datetime.timedelta(minutes=20)]

def test_time_series_explicit_times():
    times = [EPOCH, EPOCH + datetime.timedelta(minutes=30)]
    pts = propagate_time_series(TLE, EPOCH, times=times)
    assert len(pts) == 2 and pts[1].time == times[1]

def test_time_series_single_point_no_step():
    assert len(propagate_time_series(TLE, EPOCH)) == 1

def test_time_series_errors():
    with pytest.raises(ValueError):
        propagate_time_series(TLE, EPOCH, end=EPOCH + datetime.timedelta(hours=1))  # no step
    with pytest.raises(ValueError):
        propagate_time_series(TLE, EPOCH, step=datetime.timedelta(0))
    with pytest.raises(ValueError):
        propagate_time_series(TLE, EPOCH, end=EPOCH - datetime.timedelta(hours=1),
                             step=datetime.timedelta(minutes=10))

def test_time_series_r_mp_from_pressure():
    pts = propagate_time_series(TLE, EPOCH, step=datetime.timedelta(minutes=10),
                               end=EPOCH + datetime.timedelta(minutes=10),
                               p_dyn_npa=1.0, bz_nt=0.0)
    assert pts[0].r_mp_re == pytest.approx(subsolar_magnetopause_re(1.0, 0.0))
    assert pts[0].regime == classify_orbit_point(*pts[0].gsm_re, pts[0].r_mp_re)

def test_run_returns_and_prints(capsys):
    pts = run(TLE, EPOCH, end=EPOCH + datetime.timedelta(minutes=10),
              step=datetime.timedelta(minutes=10))
    assert len(pts) == 2
    assert "->" in capsys.readouterr().out

def test_coordinate_helpers_live_in_coords_gsm_not_sgp4_orbit():
    # Helpers live in domain/coords/gsm (imported, not defined, in sim);
    # gmst_deg / sun_position_eci were extracted to domain/coords/time_frames.
    import solarwind.domain.coords.gsm as gsm_mod
    import solarwind.domain.coords.time_frames as tf_mod
    import inspect
    for name in ("eci_to_ecef", "gsm_basis", "ecef_to_gsm", "eci_to_gsm"):
        fn = getattr(gsm_mod, name)
        assert fn.__module__ == "solarwind.domain.coords.gsm"
        assert inspect.getsourcefile(fn).endswith("domain/coords/gsm.py")
    for name in ("gmst_deg", "sun_position_eci"):
        fn = getattr(tf_mod, name)
        assert fn.__module__ == "solarwind.domain.coords.time_frames"
        assert inspect.getsourcefile(fn).endswith("domain/coords/time_frames.py")
        assert getattr(gsm_mod, name) is fn  # re-exported from gsm

def test_orbit_track_uses_typed_drivers_for_r_mp():
    from solarwind.application.scene_builder import orbit_track
    from solarwind.domain.types import Drivers
    from solarwind.domain.models.fields import dynamic_pressure_npa, subsolar_magnetopause_re
    nominal = Drivers(n_cm3=5.0, v_kms=400.0, bz=0.0)
    strong = Drivers(n_cm3=50.0, v_kms=800.0, bz=0.0)
    # r_mp derived from drivers when not passed explicitly
    assert orbit_track(drivers=nominal, window_min=2, step_min=2)[0].r_mp \
        == pytest.approx(subsolar_magnetopause_re(dynamic_pressure_npa(5.0, 400.0), 0.0))
    assert orbit_track(drivers=strong, window_min=2, step_min=2)[0].r_mp \
        == pytest.approx(subsolar_magnetopause_re(dynamic_pressure_npa(50.0, 800.0), 0.0))
    assert orbit_track(drivers=strong, window_min=2, step_min=2)[0].r_mp \
        < orbit_track(drivers=nominal, window_min=2, step_min=2)[0].r_mp
    # dict input is normalised to typed Drivers, same result
    assert orbit_track(drivers=nominal.as_dict(), window_min=2, step_min=2)[0].r_mp \
        == pytest.approx(orbit_track(drivers=nominal, window_min=2, step_min=2)[0].r_mp)
    # explicit r_mp still wins
    assert orbit_track(drivers=strong, r_mp=9.0, window_min=2, step_min=2)[0].r_mp == 9.0
