import math, pytest
from solarwind.domain.environment import local_environment, environment_along_trajectory, L1_X_RE
from solarwind.domain.types import Drivers
D = Drivers(n_cm3=5.0, v_kms=400.0, bz=-5.0, live=True)
def test_solar_wind_advected():
    e = local_environment((10.0, 0.0, 0.0), D, 10.0)
    assert e.regime == "solar_wind" and e.source_tag == "advected_L1"
    assert e.local_n_cm3 == 5.0 and e.local_v_kms == 400.0 and e.local_bz_nt == -5.0
    assert e.lag_min == pytest.approx((L1_X_RE - 10.0) * 6378.135 / 400.0)
    assert e.local_p_dyn_npa == pytest.approx(1.6726e-6 * 5 * 400**2)
def test_magnetosphere_shielded():
    e = local_environment((5.0, 0.0, 0.0), D, 10.0)
    assert e.regime == "magnetosphere" and e.source_tag == "shielded_magnetosphere"
    assert e.local_n_cm3 is None and e.local_v_kms is None and e.local_p_dyn_npa is None
    assert e.local_bz_nt == -5.0 and e.lag_min == 0.0 and "shielded" in e.condition_note.lower()
def test_inside_earth_shielded():
    e = local_environment((0.5, 0.0, 0.0), D, 10.0)
    assert e.regime == "inside_earth" and e.source_tag == "shielded_magnetosphere" and e.local_p_dyn_npa is None
def test_sheath_attenuated():
    e = local_environment((-5.0, 0.0, 0.0), D, 10.0)
    assert e.regime == "magnetotail_or_sheath" and e.source_tag == "sheath_attenuated"
    assert e.local_v_kms == pytest.approx(160.0) and e.local_n_cm3 == pytest.approx(12.5)
    assert e.local_bz_nt == pytest.approx(-3.0)
    assert e.local_p_dyn_npa == pytest.approx(1.6726e-6 * 12.5 * 160**2)
def test_libration_halo_live_and_fallback():
    e = local_environment((L1_X_RE, 0.0, 0.0), D, 10.0)
    assert e.regime == "libration_halo" and e.source_tag == "L1_live" and e.lag_min == pytest.approx(0.0)
    e2 = local_environment((L1_X_RE, 0.0, 0.0), Drivers(live=False), 10.0)
    assert e2.source_tag == "L1_fallback" and e2.local_n_cm3 == 5.0
def test_trajectory_and_dict_drivers():
    envs = environment_along_trajectory([(10.0, 0.0, 0.0), (5.0, 0.0, 0.0)], {"n_cm3": 5.0, "v_kms": 400.0, "bz": 0.0, "live": True}, 10.0)
    assert [e.regime for e in envs] == ["solar_wind", "magnetosphere"]
    assert envs[0].as_dict()["source_tag"] == "advected_L1"
