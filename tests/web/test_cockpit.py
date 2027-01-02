import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from fastapi.testclient import TestClient
import solarwind.interfaces.web.app as web
import solarwind.application.scene_builder as plot3d
from solarwind.interfaces.web.schemas import serialize_scene

@pytest.fixture()
def client():
    return TestClient(web.app)

def test_build_scene_new_fields():
    s = serialize_scene(plot3d.build_scene(
        drivers_provider=lambda: {"n_cm3": 5.0, "v_kms": 400.0, "bx": 0.0, "by": 0.0, "bz": -2.0, "live": True},
        window_min=30))
    assert isinstance(s["timestamp_utc"], str) and "T" in s["timestamp_utc"]
    assert s["live"] is True
    assert s["r_mp_re"] > 0 and s["p_dyn_npa"] > 0
    assert s["bz_gsm_nt"] == -2.0
    assert "dst_nt" in s
    assert len(s["orbit"]) > 0
    o = s["orbit"][0]
    assert set(["time", "gsm_re", "mlt", "regime"]) <= o.keys()
    assert 0 <= o["mlt"] < 24
    sl = s["slice_xz"]
    assert set(sl) >= {"magnetopause", "bow_shock", "earth"}
    assert set(s["slice_xy"]) >= {"magnetopause", "bow_shock", "earth"}
    assert "slice_yz" in s and "y" in s["slice_yz"]["magnetopause"] and "z" in s["slice_yz"]["magnetopause"]
    from solarwind.application.scene_builder import yz_regime
    assert yz_regime(0.5, 0.0, 1.0, 0.0) == "inside_earth"
    assert yz_regime(5.0, 0.0, 1.0, 0.0) == "magnetosphere"
    assert yz_regime(30.0, 0.0, 1.0, 0.0) == "solar_wind"
    assert len(sl["magnetopause"]["x"]) == len(sl["magnetopause"]["z"]) == len(sl["bow_shock"]["x"])
    assert len(s["field_line_meta"]) == len(s["field_lines"])
    assert "color" in s["field_line_meta"][0]

def test_scene_window_and_tle_validation(client):
    assert client.get("/api/scene?window_minutes=45").status_code == 422
    assert client.get("/api/scene?tle_preset=nope").status_code == 422
    assert client.get("/api/scene?n_lines=0").status_code == 422
    assert client.get("/api/scene?n_lines=33").status_code == 422

def test_scene_new_fields_passthrough(client, monkeypatch):
    fake = {"timestamp_utc": "2026-01-01T00:00:00+00:00", "live": False, "r_mp_re": 10.0,
            "p_dyn_npa": 1.0, "bz_gsm_nt": -1.0, "dst_nt": 0.0,
            "drivers": {"n_cm3": 5.0, "v_kms": 400.0, "bx": 0.0, "by": 0.0, "bz": 0.0},
            "field_lines": ["default"], "field_line_meta": [],
            "orbit": [{"time": "2026-01-01T00:00:00+00:00", "gsm_re": [1, 0, 0], "mlt_h": 12.0, "regime": "magnetosphere"}],
            "slice_xz": {"magnetopause": {"x": [10], "z": [0]}, "bow_shock": {"x": [13], "z": [0]}, "earth": {"x": [1], "z": [0]}}}
    monkeypatch.setattr(web, "build_scene", lambda *a, **k: dict(fake))
    r = client.get("/api/scene")
    assert r.status_code == 200
    d = r.json()
    assert d["timestamp_utc"] == fake["timestamp_utc"] and d["live"] is False
    assert d["bz_gsm_nt"] == -1.0 and d["dst_nt"] == 0.0
    assert d["orbit"][0].get("mlt_h", d["orbit"][0].get("mlt")) == 12.0

def test_index_cockpit_markers(client, monkeypatch):
    monkeypatch.setattr(web, "build_scene", lambda *a, **k: {
        "timestamp_utc": "2026-01-01T00:00:00+00:00", "live": True, "r_mp_re": 10.0,
        "p_dyn_npa": 1.0, "bz_gsm_nt": 0.0, "dst_nt": 0.0, "tle_preset": "vanguard",
        "window_min": 30, "drivers": {}, "field_lines": [], "field_line_meta": [],
        "orbit": [{"time": "2026-01-01T00:00:00+00:00", "gsm_re": [1, 0, 0], "gsm": [1, 0, 0],
                   "mlt_h": 12.0, "mlt": 12.0, "regime": "magnetosphere", "alt_re": 0.0,
                   "velocity_gsm_kms": [1, 0, 0]}],
        "slice_xz": {"magnetopause": {"x": [10], "z": [0]}, "bow_shock": {"x": [13], "z": [0]}, "earth": {"x": [1], "z": [0]}}})
    r = client.get("/")
    assert r.status_code == 200
    for needle in ["LIVE", "P_dyn", "R_mp", "Bz", "Dst", "TLE", "Window", "Refresh",
                   "REGIME", "MLT", "LAYERS", "Play", "Pause", "Empirical model"]:
        assert needle in r.text
    assert 'data-layer="magnetopause"' in r.text
    assert 'id="plane-selector"' not in r.text and 'id="slice2d"' not in r.text
    assert 'id="scene-wrap"' in r.text and r.text.count('id="slice3d-wrap"') == 0  # Tab 1: 3D scene only
    assert "L1 measurement point" in r.text and "GSM" in r.text and 'id="scale-bar"' in r.text and "Earth centre" in r.text
    assert "current-time-regime" in r.text and "id=\"scrub-label\"" not in r.text
    assert "00:00:00 UTC" in r.text
    assert "r = " in r.text and "Alt" in r.text and "alt-km" in r.text

def test_figure_scale_legend():
    from solarwind.infrastructure.viz.threejs import build_threejs_scene
    scene = {
        "timestamp_utc": "2026-01-01T00:00:00+00:00", "p_dyn_npa": 1.0, "r_mp_re": 10.0,
        "earth": [[[0.0, 1.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]], "magnetopause": [[[0.0, 1.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]], "bow_shock": [[[0.0, 1.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]],
        "field_lines": [[[1, 0, 0], [2, 0, 0]], [[1, 0, 0], [2, 0, 0]]],
        "field_line_meta": [{"open": True, "color": "#ff8c1a", "dash": "dash"},
                            {"open": False, "color": "#2fd67e", "dash": "solid"}],
        "orbit": [{"time": "2026-01-01T00:00:00+00:00", "gsm_re": [1, 0, 0], "mlt_h": 12.0,
                   "regime": "magnetosphere", "velocity_gsm_kms": [1, 0, 0]}],
        "slice_xz": {"bow_shock": {"x": [13], "z": [0]}},
    }
    fig = build_threejs_scene(scene)
    layout = fig['layout']
    assert layout["scene"]["aspectmode"] == "data"
    assert layout["scene"]["xaxis"]["range"] == [-25.0, 25.0]  # LEO [-25,25] per catalog
    assert layout["scene"]["yaxis"]["range"] == [-25.0, 25.0] and layout["scene"]["zaxis"]["range"] == [-25.0, 25.0]
    assert all(layout["scene"][a]["showbackground"] is False for a in ("xaxis", "yaxis", "zaxis"))
    names = [d["name"] for d in fig["data"]]
    assert "sun_arrow" in names
    assert layout["paper_bgcolor"] == layout["plot_bgcolor"]
    assert layout["showlegend"] is True and layout["legend"]["orientation"] == "h"
    assert not any(n.startswith("field_line_") or n.startswith("orbit_segment_") for n in names)
    assert "Open field lines" in names and "Closed field lines" in names and "orbit" in names
    assert {d["name"] for d in fig["data"] if d["showlegend"]} == {"magnetopause", "bow_shock", "Open field lines", "Closed field lines", "orbit"}

def test_slice_zones_and_axis_labels(client, monkeypatch):
    monkeypatch.setattr(web, "build_scene", lambda *a, **k: {
        "timestamp_utc": "2026-01-01T00:00:00+00:00", "live": True, "r_mp_re": 10.0,
        "p_dyn_npa": 1.63, "bz_gsm_nt": 1.1, "dst_nt": 0.0, "tle_preset": "vanguard",
        "window_min": 30, "drivers": {}, "field_lines": [], "field_line_meta": [],
        "orbit": [{"time": "2026-01-01T00:00:00+00:00", "gsm_re": [1, 0, 0], "mlt": 12.0, "regime": "magnetosphere", "velocity_gsm_kms": [1, 0, 0]}],
        "slice_xz": {"magnetopause": {"x": [10, -10], "z": [0, 0]}, "bow_shock": {"x": [13, -13], "z": [0, 0]}, "earth": {"x": [1], "z": [0]}},
        "slice_xy": {"magnetopause": {"x": [10], "y": [0]}, "bow_shock": {"x": [13], "y": [0]}, "earth": {"x": [1], "y": [0]}},
        "slice_yz": {"magnetopause": {"y": [10], "z": [0]}, "bow_shock": {"y": [13], "z": [0]}, "earth": {"y": [1], "z": [0]}}})
    r = client.get("/")
    assert r.status_code == 200
    assert 'id="slice-label"' not in r.text  # duplicate label removed
    assert 'id="slice-note"' in r.text and "magnetosheath" in r.text and "schematic" in r.text.lower()
    assert "rgba(79,195,247" in r.text and "rgba(47,214,126" in r.text  # light zone fills
    assert r.text.count('>+X Sun</text>') >= 2 and ('>+Z North</text>' in r.text or '+Z North (X=0' in r.text)

def test_header_telemetry_rounding_nowrap(client, monkeypatch):
    monkeypatch.setattr(web, "build_scene", lambda *a, **k: {
        "timestamp_utc": "2026-01-01T00:00:00+00:00", "live": True, "r_mp_re": 10.62,
        "p_dyn_npa": 1.6284, "bz_gsm_nt": 1.12, "dst_nt": 0.0, "tle_preset": "vanguard",
        "window_min": 30, "drivers": {}, "field_lines": [], "field_line_meta": [],
        "orbit": [{"time": "2026-01-01T00:00:00+00:00", "gsm_re": [1, 0, 0], "mlt": 12.0, "regime": "magnetosphere", "velocity_gsm_kms": [1, 0, 0]}],
        "slice_xz": {"magnetopause": {"x": [10], "z": [0]}, "bow_shock": {"x": [13], "z": [0]}, "earth": {"x": [1], "z": [0]}}})
    r = client.get("/")
    assert 'white-space:nowrap' in r.text
    assert '<b id="m-pdyn">1.63</b>' in r.text and '<b id="m-rmp">10.6</b>' in r.text and '<b id="m-bz">+1.1</b>' in r.text
    assert 'P_dyn exact: 1.6284' in r.text and 'R_mp exact: 10.62' in r.text and 'Bz exact: 1.12' in r.text

def test_legend_single_row_under_header(client, monkeypatch):
    monkeypatch.setattr(web, "build_scene", lambda *a, **k: {
        "timestamp_utc": "2026-01-01T00:00:00+00:00", "live": True, "r_mp_re": 10.0,
        "p_dyn_npa": 1.0, "bz_gsm_nt": 0.0, "dst_nt": 0.0, "tle_preset": "vanguard",
        "window_min": 30, "drivers": {}, "field_lines": [], "field_line_meta": [],
        "orbit": [{"time": "2026-01-01T00:00:00+00:00", "gsm_re": [1, 0, 0], "mlt": 12.0, "regime": "magnetosphere", "velocity_gsm_kms": [1, 0, 0]}],
        "slice_xz": {"magnetopause": {"x": [10], "z": [0]}, "bow_shock": {"x": [13], "z": [0]}, "earth": {"x": [1], "z": [0]}}})
    r = client.get("/")
    assert r.text.index('</header>') < r.text.index('id="legend-row"') < r.text.index('<main>')
    assert 'Magnetopause (orange)' in r.text and 'Bow shock / open field lines (green, dashed)' in r.text
    from solarwind.infrastructure.viz.threejs import build_threejs_scene
    fig = build_threejs_scene({"timestamp_utc": "2026-01-01T00:00:00+00:00", "p_dyn_npa": 1.0, "r_mp_re": 10.0,
        "earth": [[[0.0, 1.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]], "magnetopause": [[[0.0, 1.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]], "bow_shock": [[[0.0, 1.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]],
        "field_lines": [[[1, 0, 0], [2, 0, 0]]], "field_line_meta": [{"open": True, "color": "#ff8c1a", "dash": "dash"}],
        "orbit": [{"time": "2026-01-01T00:00:00+00:00", "gsm_re": [1, 0, 0], "mlt_h": 12.0, "regime": "magnetosphere", "velocity_gsm_kms": [1, 0, 0]}]})
    assert fig["layout"]["showlegend"] is True and fig["layout"]["legend"]["orientation"] == "h"
    assert "Orange=magnetopause" in fig["layout"]["legend"]["title"]
    assert fig["layout"]["legend"]["y"] < 0.1  # legend at bottom

def test_timeline_now_sync_threejs(client, monkeypatch):
    monkeypatch.setattr(web, "build_scene", lambda *a, **k: {
        "timestamp_utc": "2026-01-01T00:00:00+00:00", "live": True, "r_mp_re": 10.0,
        "p_dyn_npa": 1.0, "bz_gsm_nt": 0.0, "dst_nt": 0.0, "tle_preset": "vanguard",
        "window_min": 30, "drivers": {}, "field_lines": [], "field_line_meta": [],
        "orbit": [{"time": "2026-01-01T00:00:00+00:00", "gsm_re": [1, 0, 0], "mlt": 12.0,
                   "regime": "magnetosphere", "velocity_gsm_kms": [1, 0, 0]},
                  {"time": "2026-01-01T01:00:00+00:00", "gsm_re": [2, 0, 0], "mlt": 12.0,
                   "regime": "magnetosphere", "velocity_gsm_kms": [0, 1, 0]}],
        "slice_xz": {"magnetopause": {"x": [10], "z": [0]}, "bow_shock": {"x": [13], "z": [0]}, "earth": {"x": [1], "z": [0]}}})
    r = client.get("/")
    assert r.status_code == 200
    # Timeline slider + Play/Pause drive the single update() entry point.
    assert 'id="scrub"' in r.text and 'id="play"' in r.text and 'id="pause"' in r.text
    assert "playTimeline" in r.text and "pauseTimeline" in r.text
    assert 'id="velocity-vector"' in r.text
    # NOW sync: 3D scene + Tab 2 large planes updated from the same index (Tab 1 has no slice).
    assert "threejsUpdateNow(idx0)" in r.text and "threejsSliceUpdateNow(idx0)" not in r.text
    assert "threejsSliceUpdateNow_large_xz(idx0)" in r.text
    assert "threejs-velocity-line" in r.text and "threejs-velocity-2d" in r.text

def test_threejs_now_and_velocity_payload():
    from solarwind.infrastructure.viz.threejs import build_threejs_scene, build_threejs_slice
    scene = {"timestamp_utc": "2026-01-01T00:30:00+00:00", "p_dyn_npa": 1.0, "r_mp_re": 10.0,
            "orbit": [{"time": "2026-01-01T00:00:00+00:00", "gsm_re": [1, 0, 0], "mlt": 12.0,
                       "regime": "magnetosphere", "velocity_gsm_kms": [1, 0, 0]},
                      {"time": "2026-01-01T01:00:00+00:00", "gsm_re": [2, 0, 0], "mlt": 12.0,
                       "regime": "magnetosphere", "velocity_gsm_kms": [0, 1, 0]}],
            "slice_xz": {"magnetopause": {"x": [10], "z": [0]}, "bow_shock": {"x": [13], "z": [0]}}}
    t3 = build_threejs_scene(scene)
    assert t3["now_index"] == 0 and t3["now"]["point"] == [1.0, 0.0, 0.0]
    assert t3["velocity"]["points"][1] == [1.05, 0.0, 0.0]  # 0.05 * velocity
    sl = build_threejs_slice("xz", data=scene["slice_xz"], orbit=scene["orbit"])
    assert sl["now_index"] == 0
    assert any(o["name"] == "velocity_2d" for o in sl["objects"])
    assert any(o["name"] == "NOW_2d" for o in sl["objects"])

def test_tab2_large_screen_three_planes_and_reference(client, monkeypatch):
    monkeypatch.setattr(web, "build_scene", lambda *a, **k: {
        "timestamp_utc": "2026-01-01T00:00:00+00:00", "live": True, "r_mp_re": 10.0,
        "p_dyn_npa": 1.0, "bz_gsm_nt": 0.0, "dst_nt": 0.0, "tle_preset": "vanguard",
        "window_min": 30, "drivers": {"n_cm3": 5.0, "v_kms": 400.0, "bx": 0.0, "by": 0.0, "bz": 0.0},
        "field_lines": [], "field_line_meta": [],
        "orbit": [{"time": "2026-01-01T00:00:00+00:00", "gsm_re": [1, 0, 0], "mlt": 12.0, "regime": "magnetosphere", "velocity_gsm_kms": [1, 0, 0]}],
        "slice_xz": {"magnetopause": {"x": [10], "z": [0]}, "bow_shock": {"x": [13], "z": [0]}, "earth": {"x": [1], "z": [0]}},
        "slice_xy": {"magnetopause": {"x": [10], "y": [0]}, "bow_shock": {"x": [13], "y": [0]}, "earth": {"x": [1], "y": [0]}},
        "slice_yz": {"magnetopause": {"y": [10], "z": [0]}, "bow_shock": {"y": [13], "z": [0]}, "earth": {"y": [1], "z": [0]}}})
    r = client.get("/")
    assert r.status_code == 200
    # Tab navigation: Tab 1 cockpit + Tab 2 large screen
    assert 'id="tab-nav"' in r.text and 'id="tab-cockpit"' in r.text and 'id="tab-large"' in r.text
    assert "Tab 1" in r.text and "Tab 2" in r.text and "switchTab" in r.text
    # Regression: panel ids must not collide with nav-button ids
    # (getElementById('tab-large') returned the button, so .active never
    # landed on the panel and Tab 2 stayed hidden).
    assert 'id="panel-cockpit"' in r.text and 'id="panel-large"' in r.text
    assert r.text.count('data-panel="') == 3  # cockpit + large + satellite
    assert "pn.getAttribute('data-panel')" in r.text
    assert "getElementById('tab-cockpit')" not in r.text and "getElementById('tab-large')" not in r.text
    # Three planes, each reusing the existing slice renderer with distinct instance ids
    for plane in ("xz", "xy", "yz"):
        assert f'id="large-slice-{plane}"' in r.text
        assert f'id="slice3d-wrap-large_{plane}"' in r.text
        assert f'id="slice3d-data-large_{plane}"' in r.text
        assert f"threejsSliceUpdateNow_large_{plane}" in r.text
        assert f"threejsSetSliceLayer_large_{plane}" in r.text
    assert r.text.count('id="slice3d-wrap"') == 0  # Tab 1 has no slice (3D scene only)
    # Fourth panel: orbit selector + reference info
    assert 'id="large-reference"' in r.text and 'id="orbit-selector-large"' in r.text
    for needle in ["Regime", "MLT", "GSM", "Velocity", "Local", "Ephemeris", "Window", "Scale", "Dst", "Drivers", "large-scale-bar"]:
        assert needle in r.text
    # Shared state: one update() drives all planes and the reference panel
    assert "renderLargeReference" in r.text
    assert r.text.count('threejsSliceUpdateNow_large_') >= 3

def test_satellite_card_api(client):
    r = client.get("/api/satellite-card?mass_kg=1000&length_m=2&width_m=2&height_m=2&panel_count=0&panel_area_m2=0&cr=1.35&pressure_n_per_m2=1&mode=random")
    assert r.status_code == 200
    d = r.json()
    assert d["a_eff_m2"] == pytest.approx(6.0)
    assert d["a_eff_per_kg_m2_per_kg"] == pytest.approx(0.006)
    assert d["acceleration_m_s2"] == pytest.approx(0.0081)
    assert "A_surf/4" in d["note"] and "Approximation" in d["note"]
    assert client.get("/api/satellite-card?mass_kg=1000&length_m=2&width_m=2&height_m=2&panel_count=0&panel_area_m2=0&mode=given&alpha_deg=0&beta_deg=0").json()["a_eff_m2"] == pytest.approx(4.0)
    assert client.get("/api/satellite-card?preset=leo_bus").status_code == 200
    assert client.get("/api/satellite-card?preset=nope").status_code == 422
    assert client.get("/api/satellite-card?mode=bogus").status_code == 422
    assert client.get("/api/satellite-card?cr=9").status_code == 422

def test_satellite_card_tab3(client, monkeypatch):
    monkeypatch.setattr(web, "build_scene", lambda *a, **k: {
        "timestamp_utc": "2026-01-01T00:00:00+00:00", "live": True, "r_mp_re": 10.0,
        "p_dyn_npa": 1.0, "bz_gsm_nt": 0.0, "dst_nt": 0.0, "tle_preset": "vanguard",
        "window_min": 30, "drivers": {}, "field_lines": [], "field_line_meta": [],
        "orbit": [{"time": "2026-01-01T00:00:00+00:00", "gsm_re": [1, 0, 0], "mlt": 12.0, "regime": "magnetosphere", "velocity_gsm_kms": [1, 0, 0]}],
        "slice_xz": {"magnetopause": {"x": [10], "z": [0]}, "bow_shock": {"x": [13], "z": [0]}, "earth": {"x": [1], "z": [0]}}})
    r = client.get("/")
    assert r.status_code == 200
    assert 'id="tab-satellite"' in r.text and 'data-tab="satellite"' in r.text and "Tab 3" in r.text
    for needle in ['id="sat-mass"', 'id="sat-length"', 'id="sat-width"', 'id="sat-height"', 'id="sat-panel-count"', 'id="sat-panel-area"', 'id="sat-panel-angle"', 'id="sat-cr"', 'id="sat-pressure"', 'id="sat-alpha"', 'id="sat-beta"', 'id="sat-mode"', 'id="satellite-preset"', 'id="satellite-scheme"', 'id="sat-aeff"', 'id="sat-aeff-per-kg"', 'id="sat-accel"', "Max (upper estimate)", "Random orientation", "max(0, n", "A_surf/4", "SRP", "Solar-wind", "Residual-atmosphere", "flow vector", "irradiated"]:
        assert needle in r.text, needle
    assert "CubeSat" in r.text and "LEO bus" in r.text and "GEO comms" in r.text
    assert "updateSatelliteCard" in r.text and "/api/satellite-card" in r.text
    assert r.text.count('data-panel="') == 3


def test_tab2_large_trajectory_all_planes(client, monkeypatch):
    """Tab 2 slices must carry orbit track + markers + NOW via build_threejs_slice(orbit=...),
    with instance-scoped update() driving all three planes."""
    monkeypatch.setattr(web, "build_scene", lambda *a, **k: {
        "timestamp_utc": "2026-01-01T00:30:00+00:00", "live": True, "r_mp_re": 10.0,
        "p_dyn_npa": 1.0, "bz_gsm_nt": 0.0, "dst_nt": 0.0, "tle_preset": "vanguard",
        "window_min": 30, "drivers": {}, "field_lines": [], "field_line_meta": [],
        "orbit": [
            {"time": "2026-01-01T00:00:00+00:00", "gsm_re": [1, 0, 0], "mlt": 12.0,
             "regime": "magnetosphere", "velocity_gsm_kms": [1, 0, 0]},
            {"time": "2026-01-01T01:00:00+00:00", "gsm_re": [2, 1, 0.5], "mlt": 12.0,
             "regime": "magnetosphere", "velocity_gsm_kms": [0, 1, 0]}],
        "slice_xz": {"magnetopause": {"x": [10, -10], "z": [0, 0]}, "bow_shock": {"x": [13, -13], "z": [0, 0]}, "earth": {"x": [1], "z": [0]}},
        "slice_xy": {"magnetopause": {"x": [10, -10], "y": [0, 0]}, "bow_shock": {"x": [13, -13], "y": [0, 0]}, "earth": {"x": [1], "y": [0]}},
        "slice_yz": {"magnetopause": {"y": [10, -10], "z": [0, 0]}, "bow_shock": {"y": [13, -13], "z": [0, 0]}, "earth": {"y": [1], "z": [0]}}})
    from solarwind.infrastructure.viz.threejs import build_threejs_slice, build_threejs_slice_html
    scene = {"timestamp_utc": "2026-01-01T00:30:00+00:00",
             "orbit": [{"time": "2026-01-01T00:00:00+00:00", "gsm_re": [1, 0, 0],
                       "velocity_gsm_kms": [1, 0, 0]},
                      {"time": "2026-01-01T01:00:00+00:00", "gsm_re": [2, 1, 0.5],
                       "velocity_gsm_kms": [0, 1, 0]}],
             "slice_xz": {"magnetopause": {"x": [10, -10], "z": [0, 0]}}}
    for plane in ("xz", "xy", "yz"):
        sl = build_threejs_slice(plane, data=scene["slice_xz"], orbit=scene["orbit"])
        assert any(o["name"] == "orbit_projection" for o in sl["objects"]), plane
        assert any(o["name"] == "orbit_points_2d" for o in sl["objects"]), plane
        assert any(o["name"] == "NOW_2d" for o in sl["objects"]), plane
        assert sl["orbit_projection_points"] == [[1.0, 0.0], [2.0, sl["orbit_projection_points"][1][1]]] or len(sl["orbit_projection_points"]) == 2
        assert sl["now_index"] == 0
        html = build_threejs_slice_html(plane, data=scene["slice_xz"], orbit=scene["orbit"], instance=f"large_{plane}")
        assert f"threejsSliceUpdateNow_large_{plane}" in html
        assert f'id="slice3d-data-large_{plane}"' in html
        assert "orbit_projection" in html and "orbit_points_2d" in html and "NOW_2d" in html
    r = client.get("/")
    assert r.status_code == 200
    # Shared update() drives all three instance-scoped trajectories.
    for plane in ("xz", "xy", "yz"):
        assert f"threejsSliceUpdateNow_large_{plane}(idx0)" in r.text
        assert f'id="slice3d-data-large_{plane}"' in r.text
    assert r.text.count("orbit_projection") >= 3  # one per large plane
    assert r.text.count("NOW_2d") >= 3
