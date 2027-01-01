import pytest
from fastapi.testclient import TestClient
import solarwind.interfaces.web.app as web
from solarwind.infrastructure.viz.threejs import build_threejs_scene

@pytest.fixture()
def client():
    return TestClient(web.app)

@pytest.fixture(autouse=True)
def fake_drivers(monkeypatch):
    monkeypatch.setattr(web, "fetch_drivers", lambda: {"n_cm3": 5.0, "v_kms": 400.0, "bx": 0.0, "by": 0.0, "bz": 0.0, "live": False})

def test_figure_l1_halo_covers_235(client):
    r = client.get("/api/figure?orbit=l1_halo&window_minutes=1440")
    assert r.status_code == 200, r.text
    d = r.json()
    x = d["layout"]["scene"]["xaxis"]["range"]
    assert x[1] >= 235.0, x
    assert x[1] >= 280.0 and x[0] <= -235.0, x  # full orbit + margin
    assert d["layout"]["scene"]["yaxis"]["range"] == [-65.0, 65.0]
    assert d["layout"]["scene"]["zaxis"]["range"] == [-65.0, 65.0]

@pytest.mark.parametrize("orbit", ["libration_transfer", "halo", "l1_transfer", "l1_halo", "l2_halo"])
def test_presets_cover_l1_with_margin(client, orbit):
    r = client.get(f"/api/figure?orbit={orbit}&window_minutes=1440")
    assert r.status_code == 200, (orbit, r.text)
    x = r.json()["layout"]["scene"]["xaxis"]["range"]
    assert x[1] >= 235.0 and x[0] <= -235.0, (orbit, x)
    s = client.get(f"/api/scene?orbit={orbit}&window_minutes=1440").json()
    assert s["x_range_re"][1] >= 235.0 and s["yz_range_re"] == [-65.0, 65.0]

def test_scale_l1_expanded():
    fig = build_threejs_scene({
        "timestamp_utc": "2026-01-01T00:00:00+00:00", "orbit_kind": "l1_halo",
        "libration_point_gsm": [235.0, 0.0, 0.0], "scale": "l1",
        "orbit": [{"time": "2026-01-01T00:00:00+00:00", "gsm_re": [235, 0, 0],
                   "mlt": 12.0, "regime": "solar_wind", "velocity_gsm_kms": [0, 0, 0]}]})
    assert fig["layout"]["scene"]["xaxis"]["range"] == [-280.0, 280.0]
    assert fig["layout"]["scene"]["yaxis"]["range"] == [-65.0, 65.0]

def test_auto_expands_from_orbit_extent():
    fig = build_threejs_scene({
        "timestamp_utc": "2026-01-01T00:00:00+00:00", "orbit_kind": "l1_halo",
        "scene_range_re": 260.0, "x_range_re": [-260, 40], "yz_range_re": [-40, 40],
        "orbit": [{"time": "2026-01-01T00:00:00+00:00", "gsm_re": [235, 0, 0],
                   "mlt": 12.0, "regime": "solar_wind", "velocity_gsm_kms": [0, 0, 0]}]})
    x = fig["layout"]["scene"]["xaxis"]["range"]
    assert x[1] >= 235.0 and x[1] == 280.0  # 235 + 45 margin
