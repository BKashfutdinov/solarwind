import pytest
from fastapi.testclient import TestClient
import solarwind.interfaces.web.app as web

@pytest.fixture()
def client():
    return TestClient(web.app)

def _lunar_fake(monkeypatch):
    monkeypatch.setattr(web, "build_scene", lambda *a, **k: {
        "timestamp_utc": "2026-01-01T00:00:00+00:00", "live": True, "r_mp_re": 10.0,
        "p_dyn_npa": 1.0, "bz_gsm_nt": 0.0, "dst_nt": 0.0, "tle_preset": "lunar_transfer",
        "orbit_kind": "lunar_transfer", "ephemeris_label": "TLI Kepler", "window_min": 1440,
        "scene_range_re": 70.0, "moon_marker_gsm": [-60.3, 0.0, 0.0],
        "drivers": {}, "field_lines": [], "field_line_meta": [],
        "orbit": [{"time": "2026-01-01T00:00:00+00:00", "gsm_re": [1.066, 0, 0], "mlt": 12.0,
                   "regime": "magnetosphere", "velocity_gsm_kms": [0, 0.37, 0]},
                  {"time": "2026-01-05T00:00:00+00:00", "gsm_re": [-60.3, 0, 0], "mlt": 0.0,
                   "regime": "solar_wind", "velocity_gsm_kms": [0, 0, 0]}],
        "slice_xz": {"magnetopause": {"x": [10], "z": [0]}, "bow_shock": {"x": [13], "z": [0]},
                     "earth": {"x": [1], "z": [0]}}})

def test_scene_lunar_has_moon_marker_and_far_range(client, monkeypatch):
    _lunar_fake(monkeypatch)
    r = client.get("/api/scene?orbit=lunar_transfer&window_minutes=1440")
    assert r.status_code == 200
    d = r.json()
    assert d["moon_marker_gsm"] == [-60.3, 0.0, 0.0]
    assert d["orbit_kind"] == "lunar_transfer"
    assert d["window_min"] == 1440
    assert d["scene_range_re"] >= 70.0  # far/lunar range, not LEO ~25

def test_figure_endpoint_lunar_has_moon_and_orbit_traces(client, monkeypatch):
    _lunar_fake(monkeypatch)
    r = client.get("/api/figure?orbit=lunar_transfer&window_minutes=1440")
    assert r.status_code == 200
    d = r.json()
    assert "moon_marker" in d["figure_html"] and "moon_ring" in d["figure_html"]
    names = [t.get("name") for t in d["data"]]
    assert "moon_marker" in names and "moon_ring" in names
    assert "orbit" in names and "NOW" in names  # orbit traces rebuilt for this orbit
    assert d["layout"]["scene"]["xaxis"]["range"] == [-75.0, 25.0]
    assert d["layout"]["scene"]["yaxis"]["range"] == [-65.0, 65.0]

def test_figure_endpoint_validation(client):
    assert client.get("/api/figure?orbit=lunar_transfer&window_minutes=30").status_code == 422
    assert client.get("/api/figure?orbit=nope").status_code == 422

def test_refetch_rebuilds_figure(client, monkeypatch):
    _lunar_fake(monkeypatch)
    r = client.get("/")
    assert r.status_code == 200
    assert "rebuildFigure" in r.text and "/api/figure" in r.text
    assert "await rebuildFigure(params)" in r.text and "setThreejsRange" in r.text and "threejsUpdateNow" in r.text
    assert "id=\"scene-wrap\"" in r.text
