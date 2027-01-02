import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from fastapi.testclient import TestClient
import solarwind.interfaces.web.app as web
from solarwind.application.orbit_catalog import ORBIT_PRESETS

@pytest.fixture()
def client():
    return TestClient(web.app)

@pytest.fixture(autouse=True)
def _fake_drivers(monkeypatch):
    monkeypatch.setattr(web, "fetch_drivers", lambda: {"n_cm3": 5.0, "v_kms": 400.0, "bx": 0.0, "by": 0.0, "bz": 0.0, "live": False})

@pytest.mark.parametrize("preset", sorted(ORBIT_PRESETS))
@pytest.mark.parametrize("window", [30, 120, 360, 1440, 4320, 7200])
def test_all_presets_windows(client, preset, window):
    if window not in ORBIT_PRESETS[preset]["windows_min"]:
        pytest.skip(f"{window} not supported for {preset}")
    r = client.get(f"/api/scene?orbit={preset}&window_minutes={window}&n_lines=2")
    assert r.status_code == 200, r.text
    assert r.json()["orbit"], f"/api/scene {preset} {window} has no orbit"
    r2 = client.get(f"/api/cross-section?plane=xz&orbit={preset}&window_minutes={window}")
    assert r2.status_code == 200, r2.text
    tj = r2.json()["threejs"]
    assert tj["orbit_projection_points"], f"no projection for {preset} {window}"
    assert tj["orbit_points"], f"no orbit points for {preset} {window}"
    assert any(o["name"] == "orbit_projection" for o in tj["objects"])
    # Tab 2 HTML contains orbit for the default window of each preset.
    if window == ORBIT_PRESETS[preset]["windows_min"][0]:
        r3 = client.get(f"/?orbit={preset}&window_minutes={window}")
        assert r3.status_code == 200
        assert "orbit_projection" in r3.text and "orbit" in r3.text
        assert r3.text.count("orbit_projection") >= 3  # one per large plane
