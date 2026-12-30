import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import pytest
from fastapi.testclient import TestClient
import solarwind.interfaces.web.app as web

@pytest.fixture()
def client():
    return TestClient(web.app)

def test_mobile_layout_and_collapsible_layers(client, monkeypatch):
    monkeypatch.setattr(web, "build_scene", lambda *a, **k: {
        "timestamp_utc": "2026-01-01T00:00:00+00:00", "live": True, "r_mp_re": 10.0,
        "p_dyn_npa": 1.0, "bz_gsm_nt": 0.0, "dst_nt": 0.0, "tle_preset": "vanguard",
        "window_min": 30, "drivers": {}, "field_lines": [], "field_line_meta": [],
        "orbit": [{"time": "2026-01-01T00:00:00+00:00", "gsm_re": [1, 0, 0], "mlt": 12.0, "regime": "magnetosphere", "velocity_gsm_kms": [1, 0, 0]}],
        "slice_xz": {"magnetopause": {"x": [10], "z": [0]}, "bow_shock": {"x": [13], "z": [0]}, "earth": {"x": [1], "z": [0]}}})
    r = client.get("/")
    assert r.status_code == 200
    assert "@media (max-width: 900px)" in r.text
    assert "main{{flex-direction:column" in r.text or "main{flex-direction:column" in r.text
    assert "#scene-wrap" in r.text and "height:55vh" in r.text and "min-height:360px" in r.text
    assert '<details' in r.text and '<summary>Layers</summary>' in r.text
    # collapsed by default: no open attribute on the details element
    assert '<details id="layers-details" open' not in r.text and '<details open' not in r.text
    assert 'data-layer="magnetopause"' in r.text
