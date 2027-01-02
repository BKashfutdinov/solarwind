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
    assert "#scene-wrap" in r.text and "height:52dvh" in r.text and "min-height:320px" in r.text and "max-height:460px" in r.text
    assert '<details' in r.text and '<summary>Layers</summary>' in r.text
    # collapsed by default: no open attribute on the details element
    assert '<details id="layers-details" open' not in r.text and '<details open' not in r.text
    assert 'data-layer="magnetopause"' in r.text

def test_svg_slice_proportions_and_axis_labels(client, monkeypatch):
    monkeypatch.setattr(web, "build_scene", lambda *a, **k: {
        "timestamp_utc": "2026-01-01T00:00:00+00:00", "live": True, "r_mp_re": 10.0,
        "p_dyn_npa": 1.0, "bz_gsm_nt": 0.0, "dst_nt": 0.0, "tle_preset": "vanguard",
        "window_min": 30, "drivers": {}, "field_lines": [], "field_line_meta": [],
        "orbit": [{"time": "2026-01-01T00:00:00+00:00", "gsm_re": [1, 0, 0], "mlt": 12.0, "regime": "magnetosphere", "velocity_gsm_kms": [1, 0, 0]}],
        "slice_xz": {"magnetopause": {"x": [10], "z": [0]}, "bow_shock": {"x": [13], "z": [0]}, "earth": {"x": [1], "z": [0]}},
        "slice_xy": {"magnetopause": {"x": [10], "y": [0]}, "bow_shock": {"x": [13], "y": [0]}, "earth": {"x": [1], "y": [0]}},
        "slice_yz": {"magnetopause": {"y": [10], "z": [0]}, "bow_shock": {"y": [13], "z": [0]}, "earth": {"y": [1], "z": [0]}}})
    r = client.get("/")
    assert 'preserveAspectRatio="xMidYMid meet"' in r.text
    assert 'preserveAspectRatio="none"' not in r.text
    assert r.text.count('>+X Sun</text>') >= 2
    assert '>+Z North</text>' in r.text
    assert "X-Z plane: +X Sun (Sun direction), +Z North" in r.text
    assert "X&minus;Y Dusk" not in r.text and "(X-Y Dusk)" not in r.text
    assert "X-Y plane: +X Sun, +Y Dusk" in r.text

def test_footer_safe_area_and_no_duplicate_rm_p(client, monkeypatch):
    monkeypatch.setattr(web, "build_scene", lambda *a, **k: {
        "timestamp_utc": "2026-01-01T00:00:00+00:00", "live": True, "r_mp_re": 10.0,
        "p_dyn_npa": 1.0, "bz_gsm_nt": 0.0, "dst_nt": 0.0, "tle_preset": "vanguard",
        "window_min": 30, "drivers": {}, "field_lines": [], "field_line_meta": [],
        "orbit": [{"time": "2026-01-01T00:00:00+00:00", "gsm_re": [1, 0, 0], "mlt": 12.0, "regime": "magnetosphere", "velocity_gsm_kms": [1, 0, 0]}],
        "slice_xz": {"magnetopause": {"x": [10], "z": [0]}, "bow_shock": {"x": [13], "z": [0]}, "earth": {"x": [1], "z": [0]}}})
    r = client.get("/")
    assert "env(safe-area-inset-bottom" in r.text
    assert 'padding:12px 12px calc(12px + env(safe-area-inset-bottom, 0px))' in r.text
    footer = r.text.split("<footer>")[1].split("</footer>")[0]
    assert "current R_mp" not in footer and "R_mp = 10.0" not in footer
    # header still has R_mp metric
    assert '<b id="m-rmp">10.0</b>' in r.text

def test_plasma_sheet_reads_as_tail_to_minus_x(client, monkeypatch):
    monkeypatch.setattr(web, "build_scene", lambda *a, **k: {
        "timestamp_utc": "2026-01-01T00:00:00+00:00", "live": True, "r_mp_re": 10.0,
        "p_dyn_npa": 1.0, "bz_gsm_nt": 0.0, "dst_nt": 0.0, "tle_preset": "vanguard",
        "window_min": 30, "drivers": {}, "field_lines": [], "field_line_meta": [],
        "orbit": [{"time": "2026-01-01T00:00:00+00:00", "gsm_re": [1, 0, 0], "mlt": 12.0, "regime": "magnetosphere", "velocity_gsm_kms": [1, 0, 0]}],
        "slice_xz": {"magnetopause": {"x": [10, -10], "z": [0, 0]}, "bow_shock": {"x": [13, -13], "z": [0, 0]}, "earth": {"x": [1], "z": [0]}}})
    r = client.get("/")
    # Strong opaque red, dashed outline (not faint/grey over green fill)
    assert 'fill="rgba(255,90,90,0.55)"' in r.text and 'stroke="#ff5a5a"' in r.text
    assert 'rgba(255,90,90,0.25)' not in r.text
    # explicit tail direction: arrow from -8 to -20 and label
    assert 'tail toward -X' in r.text and 'id="tail-arrow"' in r.text
    assert r.text.count('tail toward -X') >= 2  # xz and xy planes


def test_single_threejs_canvas_no_duplicate_renderer(client, monkeypatch):
    monkeypatch.setattr(web, "build_scene", lambda *a, **k: {
        "timestamp_utc": "2026-01-01T00:00:00+00:00", "live": True, "r_mp_re": 10.0,
        "p_dyn_npa": 1.0, "bz_gsm_nt": 0.0, "dst_nt": 0.0, "tle_preset": "vanguard",
        "window_min": 30, "drivers": {}, "field_lines": [], "field_line_meta": [],
        "orbit": [{"time": "2026-01-01T00:00:00+00:00", "gsm_re": [1, 0, 0], "mlt": 12.0, "regime": "magnetosphere", "velocity_gsm_kms": [1, 0, 0]}],
        "slice_xz": {"magnetopause": {"x": [10], "z": [0]}, "bow_shock": {"x": [13], "z": [0]}, "earth": {"x": [1], "z": [0]}}})
    r = client.get("/")
    assert r.status_code == 200
    # Exactly one threejs-wrap in initial HTML.
    assert r.text.count('id="threejs-wrap"') == 1
    # Single-renderer guard: dispose old renderer/controls and remove old canvases before creating a new one.
    assert "__threejsRenderer.dispose" in r.text
    assert "querySelectorAll('canvas')" in r.text
    assert "__threejsOrbitControls.dispose" in r.text
    # Resize handler resizes in place and updates camera aspect (no double init on mobile breakpoint).
    assert "__threejsCamera.aspect" in r.text
    assert "matchMedia('(max-width: 900px)')" in r.text
    assert "resizePlot" in r.text
