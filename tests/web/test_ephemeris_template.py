import pytest
from fastapi.testclient import TestClient
import solarwind.interfaces.web.app as web

@pytest.fixture()
def client():
    return TestClient(web.app)

def test_ephemeris_label_rendered_not_raw_expression(client, monkeypatch):
    monkeypatch.setattr(web, "build_scene", lambda *a, **k: {
        "timestamp_utc": "2026-01-01T00:00:00+00:00", "live": True, "r_mp_re": 10.0,
        "p_dyn_npa": 1.0, "bz_gsm_nt": 0.0, "dst_nt": 0.0, "tle_preset": "vanguard",
        "orbit_kind": "tle", "ephemeris_label": "TLE <epoch>", "window_min": 30,
        "drivers": {}, "field_lines": [], "field_line_meta": [],
        "orbit": [{"time": "2026-01-01T00:00:00+00:00", "gsm_re": [1, 0, 0], "mlt": 12.0,
                   "regime": "magnetosphere", "velocity_gsm_kms": [1, 0, 0]}],
        "slice_xz": {"magnetopause": {"x": [10], "z": [0]}, "bow_shock": {"x": [13], "z": [0]}, "earth": {"x": [1], "z": [0]}}})
    r = client.get("/")
    assert "TLE &lt;epoch&gt;" in r.text
    tle_line = [l for l in r.text.splitlines() if 'id="tle-control"' in l][0]
    assert "scene.get" not in tle_line
    assert 'id="ephemeris-option"' in r.text
    assert "ephemeris-option').textContent=d.ephemeris_label" in r.text
