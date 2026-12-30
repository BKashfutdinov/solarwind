import pytest
from fastapi.testclient import TestClient
import solarwind.interfaces.web.app as web

@pytest.fixture()
def client():
    return TestClient(web.app)

@pytest.fixture()
def captured(monkeypatch):
    cap = {}
    def fake(*a, **k):
        cap["kw"] = k
        return {"timestamp_utc": "2026-01-01T00:00:00+00:00", "live": True, "r_mp_re": 10.0, "p_dyn_npa": 1.0, "bz_gsm_nt": 0.0, "dst_nt": 0.0, "tle_preset": k.get("tle_preset", "vanguard"), "window_min": k.get("window_min", 30), "drivers": {}, "field_lines": [], "field_line_meta": [], "orbit": [{"time": "2026-01-01T00:00:00+00:00", "gsm_re": [1, 0, 0], "mlt": 12.0, "regime": "magnetosphere", "velocity_gsm_kms": [1, 0, 0]}], "slice_xz": {"magnetopause": {"x": [10], "z": [0]}, "bow_shock": {"x": [13], "z": [0]}, "earth": {"x": [1], "z": [0]}}}
    monkeypatch.setattr(web, "build_scene", fake)
    return cap

def test_aliases(client, captured):
    assert client.get("/api/scene?orbit=iss&window_min=120").status_code == 200
    assert captured["kw"]["tle_preset"] == "iss" and captured["kw"]["window_min"] == 120
    assert client.get("/api/scene?tle_preset=lunar_transfer&window_minutes=1440").status_code == 200
    assert captured["kw"]["window_min"] == 1440
    assert client.get("/api/scene?tle_preset=lunar_transfer&window_minutes=30").status_code == 422
    assert client.get("/api/scene?window_minutes=45").status_code == 422
    assert client.get("/api/scene?scale=bogus").status_code == 422
    assert client.get("/api/scene?orbit=iss&tle_preset=vanguard").status_code == 422

def test_refetch_checks_resp_ok(client, monkeypatch):
    monkeypatch.setattr(web, "build_scene", lambda *a, **k: {"timestamp_utc": "2026-01-01T00:00:00+00:00", "live": True, "r_mp_re": 10.0, "p_dyn_npa": 1.0, "bz_gsm_nt": 0.0, "dst_nt": 0.0, "tle_preset": "vanguard", "window_min": 30, "drivers": {}, "field_lines": [], "field_line_meta": [], "orbit": [{"time": "2026-01-01T00:00:00+00:00", "gsm_re": [1, 0, 0], "mlt": 12.0, "regime": "magnetosphere", "velocity_gsm_kms": [1, 0, 0]}], "slice_xz": {"magnetopause": {"x": [10], "z": [0]}, "bow_shock": {"x": [13], "z": [0]}, "earth": {"x": [1], "z": [0]}}})
    r = client.get("/")
    assert "if(!resp.ok)" in r.text and "id=\"status\"" in r.text and "window_minutes" in r.text

def test_sync_controls_from_response(client, monkeypatch):
    monkeypatch.setattr(web, "build_scene", lambda *a, **k: {"timestamp_utc": "2026-01-01T00:00:00+00:00", "live": True, "r_mp_re": 10.0, "p_dyn_npa": 1.0, "bz_gsm_nt": 0.0, "dst_nt": 0.0, "tle_preset": "lunar_transfer", "orbit_kind": "lunar_transfer", "window_min": 1440, "drivers": {}, "field_lines": [], "field_line_meta": [], "orbit": [{"time": "2026-01-01T00:00:00+00:00", "gsm_re": [1, 0, 0], "mlt": 12.0, "regime": "magnetosphere", "velocity_gsm_kms": [1, 0, 0]}], "slice_xz": {"magnetopause": {"x": [10], "z": [0]}, "bow_shock": {"x": [13], "z": [0]}, "earth": {"x": [1], "z": [0]}}})
    r = client.get("/?tle_preset=lunar_transfer&window_minutes=1440")
    assert "syncControlsFromResponse" in r.text and "initFromSearch" in r.text
    assert "osel.value=preset" in r.text and "tc.disabled" in r.text


def test_orbit_env_fields(client, monkeypatch):
    # Use real build_scene via fetch_drivers stub returning nominal Drivers.
    from solarwind.domain.types import Drivers
    monkeypatch.setattr(web, "fetch_drivers", lambda: Drivers(live=True))
    r = client.get("/api/scene?orbit=vanguard&window_min=30")
    assert r.status_code == 200
    data = r.json()
    for key in ("orbit", "space_weather_profile"):
        assert key in data and data[key]
        keys = set(data[key][0])
        assert {"regime", "lag_min", "local_n_cm3", "local_v_kms", "local_p_dyn_npa", "local_bz_nt", "condition_note", "source_tag"} <= keys
    assert data["orbit"] == data["space_weather_profile"]


def test_local_ui_blocks_and_handlers(client, monkeypatch):
    monkeypatch.setattr(web, "fetch_drivers", lambda: __import__("solarwind.domain.types", fromlist=["Drivers"]).Drivers(live=True))
    r = client.get("/")
    assert r.status_code == 200
    for needle in ['id="local-block"', 'id="local-panel"', 'id="h-local-regime"', 'id="lp-regime"',
                   'id="view-l1"', 'id="view-local"', 'LOCAL / AT NOW', 'renderLocal(p)',
                   'orbit-points-2d', 'plotly_hover', 'plotly_click', 'customdata',
                   'bindPlotlyOrbit', 'setLocalView', 'magnetosphere']:
        assert needle in r.text, needle
    assert r.text.count("update(") >= 1
>>>>>>> 2517601 (UI: LOCAL/AT NOW header + right-panel local wind vs L1 SOURCE; hover/click on 3D orbit_points and 2D slice sets idx and updates telemetry)
