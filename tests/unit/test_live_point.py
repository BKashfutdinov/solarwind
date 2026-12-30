import pytest
from solarwind.application.sim import live_point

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
