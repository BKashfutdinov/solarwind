import pytest
from fastapi.testclient import TestClient
import solarwind.interfaces.web.app as web
from solarwind.infrastructure.viz.threejs import build_threejs_scene

@pytest.fixture()
def client():
    return TestClient(web.app)

def _lunar_fake(monkeypatch):
    monkeypatch.setattr(web, "build_scene", lambda *a, **k: {
        "timestamp_utc": "2026-01-01T00:00:00+00:00", "live": True, "r_mp_re": 10.0,
        "p_dyn_npa": 1.0, "bz_gsm_nt": 0.0, "dst_nt": 0.0, "tle_preset": "lunar_transfer",
        "orbit_kind": "lunar_transfer", "ephemeris_label": "TLI Kepler", "suggested_window_minutes": 1440,
        "scene_range_re": 70.0, "moon_marker_gsm": [-60.3, 0.0, 0.0],
        "window_min": 1440, "step_min": 120, "drivers": {}, "field_lines": [], "field_line_meta": [],
        "orbit": [{"time": "2026-01-01T00:00:00+00:00", "gsm_re": [1.066, 0, 0], "mlt": 12.0, "regime": "magnetosphere", "velocity_gsm_kms": [0, 0.37, 0]},
                  {"time": "2026-01-05T00:00:00+00:00", "gsm_re": [-60.3, 0, 0], "mlt": 0.0, "regime": "solar_wind", "velocity_gsm_kms": [0, 0, 0]}],
        "slice_xz": {"magnetopause": {"x": [10], "z": [0]}, "bow_shock": {"x": [13], "z": [0]}, "earth": {"x": [1], "z": [0]}}})

def test_lunar_html_controls(client, monkeypatch):
    _lunar_fake(monkeypatch)
    r = client.get("/?tle_preset=lunar_transfer&window_hours=24")
    assert r.status_code == 200
    for needle in ['id="orbit-selector"', 'Lunar Transfer TLI ~60 R_E', 'Vanguard-1 TLE',
                   'ISS/LEO ~420km TLE', 'SGP4 not used for TLI', 'id="scale-switch"',
                   'id="window-selector"', 'id="timeline-label"']:
        assert needle in r.text
    # header separation: time and caption are separate spans in flex column container
    assert r.text.count('id="m-time"') == 1 and r.text.count('id="caption"') == 0
    assert 'title="L1 measurement point -> GSM calculation' in r.text
    assert '00:00:00 UTC' in r.text

def test_lunar_figure_far_range_and_moon(client):
    scene = {"timestamp_utc": "2026-01-01T00:00:00+00:00", "p_dyn_npa": 1.0, "r_mp_re": 10.0,
             "orbit_kind": "lunar_transfer", "scene_range_re": 70.0, "moon_marker_gsm": [-60.3, 0.0, 0.0],
             "earth": [[0.0], [0.0], [0.0]], "magnetopause": [[0.0], [0.0], [0.0]], "bow_shock": [[0.0], [0.0], [0.0]],
             "field_lines": [[[1, 0, 0], [2, 0, 0]]], "field_line_meta": [{"open": True, "color": "#ff8c1a", "dash": "dash"}],
             "orbit": [{"time": "2026-01-01T00:00:00+00:00", "gsm_re": [1.066, 0, 0], "mlt": 12.0, "regime": "magnetosphere", "velocity_gsm_kms": [0, 0.37, 0]}],
             "slice_xz": {"bow_shock": {"x": [13], "z": [0]}}}
    fig = build_threejs_scene(scene)
    assert fig["layout"]["scene"]["xaxis"]["range"] == [-75.0, 25.0]
    assert fig["layout"]["scene"]["yaxis"]["range"] == [-65.0, 65.0] and fig["layout"]["scene"]["zaxis"]["range"] == [-65.0, 65.0]
    assert "moon_ring" in [d["name"] for d in fig["data"]] and "moon_marker" in [d["name"] for d in fig["data"]]
