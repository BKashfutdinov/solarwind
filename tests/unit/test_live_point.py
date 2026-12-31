import pytest
import solarwind.application.sim.live_point as live_point

def test_run_accepts_wind_mag_without_side_effects(capsys):
    r = live_point.run(wind={"proton_density": 5.0, "proton_speed": 400.0},
                      mag={"bz_gsm": -2.0})
    assert capsys.readouterr().out == ""
    assert r["n_p"] == 5.0 and r["v_sw"] == 400.0 and r["bz"] == -2.0
    assert r["p_dyn"] > 0 and r["r_mp"] > 0 and isinstance(r["regime"], str)

def test_run_accepts_provider(capsys):
    r = live_point.run(provider=lambda: ({"proton_density": 10.0, "proton_speed": 300.0},
                                        {"bz_gsm": 1.0}))
    assert capsys.readouterr().out == ""
    assert r["n_p"] == 10.0

def test_run_requires_inputs():
    with pytest.raises(ValueError):
        live_point.run()

import solarwind.application.scene_builder as sb
import pytest as _pytest

def test_build_scene_requires_drivers():
    with _pytest.raises(ValueError):
        sb.build_scene(window_min=30)

def test_build_scene_accepts_drivers_provider():
    s = sb.build_scene(drivers_provider=lambda: {"n_cm3": 5.0, "v_kms": 400.0, "bx": 0.0, "by": 0.0, "bz": -2.0, "live": True}, window_min=30)
    assert s.live is True and s.bz_gsm_nt == -2.0 and s.p_dyn_npa > 0
