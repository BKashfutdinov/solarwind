import pytest
from fastapi.testclient import TestClient
import solarwind.interfaces.web.app as web
from solarwind.application.orbit_catalog import ORBIT_PRESETS, TLE_PRESETS
import re
from solarwind.infrastructure.viz.threejs import build_threejs_scene
@pytest.fixture()
def client(): return TestClient(web.app)
@pytest.fixture(autouse=True)
def fake_drivers(monkeypatch):
    monkeypatch.setattr(web, "fetch_drivers", lambda: {"n_cm3":5.0,"v_kms":400.0,"bx":0.0,"by":0.0,"bz":0.0,"live":False})
def test_api_scale_l1_and_show_all(client):
    r=client.get("/api/scene?orbit=halo&window_minutes=1440&scale=l1&show_all_orbits=true")
    assert r.status_code==200
    d=r.json(); assert d["scene_range_re"]==280.0 and d["scale"]=="l1" and d["show_all_orbits"] is True
    assert client.get("/api/scene?scale=bogus").status_code==422
    assert client.get("/api/scene?orbit=halo&window_minutes=30").status_code==422
def test_figure_l1_range_and_reference(client):
    r=client.get("/api/figure?orbit=halo&window_minutes=1440&scale=l1")
    assert r.status_code==200; d=r.json()
    assert d["layout"]["scene"]["xaxis"]["range"]==[-280.0,280.0]
    assert any(t.get("name","").startswith("reference_") for t in d["data"])
def test_index_new_presets_and_scale(client, monkeypatch):
    monkeypatch.setattr(web, "build_scene", lambda *a, **k: {"timestamp_utc":"2026-01-01T00:00:00+00:00","live":True,"r_mp_re":10.0,"p_dyn_npa":1.0,"bz_gsm_nt":0.0,"dst_nt":0.0,"tle_preset":"halo","orbit_kind":"halo","ephemeris_label":"Schematic halo","window_min":1440,"drivers":{},"field_lines":[],"field_line_meta":[],"orbit":[{"time":"2026-01-01T00:00:00+00:00","gsm_re":[260,0,0],"mlt":12.0,"regime":"solar_wind","velocity_gsm_kms":[0,0,0]}],"slice_xz":{"magnetopause":{"x":[10],"z":[0]},"bow_shock":{"x":[13],"z":[0]},"earth":{"x":[1],"z":[0]}}})
    r=client.get("/?orbit=halo&window_minutes=1440")
    assert r.status_code==200
    for needle in ['Libration Transfer','L1 Halo','show_all_orbits','Reference orbits','value="l1"','value="near"','Schematic','T+']:
        assert needle in r.text, needle

@pytest.mark.parametrize("preset", sorted(ORBIT_PRESETS))
def test_ui_options_are_exact_preset_ids_and_scene_200(client, preset, monkeypatch):
    # Default window from the catalog; stubbed build_scene mirrors the
    # real one (preset/kind/window) so _resolve_scene_params is exercised.
    monkeypatch.setattr(web, "build_scene", lambda *a, **k: {
        "timestamp_utc": "2026-01-01T00:00:00+00:00", "live": True, "r_mp_re": 10.0,
        "p_dyn_npa": 1.0, "bz_gsm_nt": 0.0, "dst_nt": 0.0,
        "tle_preset": k.get("tle_preset", "vanguard"),
        "orbit_kind": ORBIT_PRESETS[k.get("tle_preset", "vanguard")]["kind"],
        "window_min": k.get("window_min", 30), "drivers": {}, "field_lines": [],
        "field_line_meta": [], "orbit": [{"time": "2026-01-01T00:00:00+00:00", "gsm_re": [1, 0, 0],
        "mlt": 12.0, "regime": "magnetosphere", "velocity_gsm_kms": [1, 0, 0]}],
        "slice_xz": {"magnetopause": {"x": [10], "z": [0]}, "bow_shock": {"x": [13], "z": [0]},
                     "earth": {"x": [1], "z": [0]}}})
    # /api/scene?orbit=<each id> returns 200 (default window).
    r = client.get(f"/api/scene?orbit={preset}")
    assert r.status_code == 200, r.text[:200]
    # UI select options are exactly the ORBIT_PRESETS keys, in catalog order.
    r = client.get("/")
    assert r.status_code == 200
    m = re.search(r'<select id="orbit-selector"[^>]*>(.*?)</select>', r.text, re.S)
    assert m, "orbit-selector missing"
    assert [v for v, _ in re.findall(r'<option value="([^"]+)"[^>]*>([^<]+)', m.group(1))] == list(ORBIT_PRESETS)
    # No near-miss aliases (iss_leo / low / lunar) leak into the select.
    for bad in ("iss_leo", "low", "lunar"):
        assert f'value="{bad}"' not in r.text.split('id="orbit-selector"')[1].split('</select>')[0]
    # TLE presets are a subset of orbit presets.
    assert set(TLE_PRESETS) <= set(ORBIT_PRESETS)

@pytest.mark.parametrize("preset", sorted(ORBIT_PRESETS))
def test_orbit_kind_accepts_exact_preset_id(client, preset, monkeypatch):
    monkeypatch.setattr(web, "build_scene", lambda *a, **k: {
        "timestamp_utc": "2026-01-01T00:00:00+00:00", "live": True, "r_mp_re": 10.0,
        "p_dyn_npa": 1.0, "bz_gsm_nt": 0.0, "dst_nt": 0.0,
        "tle_preset": k.get("tle_preset", "vanguard"),
        "orbit_kind": ORBIT_PRESETS[k.get("tle_preset", "vanguard")]["kind"],
        "window_min": k.get("window_min", 30), "drivers": {}, "field_lines": [],
        "field_line_meta": [], "orbit": [{"time": "2026-01-01T00:00:00+00:00", "gsm_re": [1, 0, 0],
        "mlt": 12.0, "regime": "magnetosphere", "velocity_gsm_kms": [1, 0, 0]}],
        "slice_xz": {"magnetopause": {"x": [10], "z": [0]}, "bow_shock": {"x": [13], "z": [0]},
                     "earth": {"x": [1], "z": [0]}}})
    w = ORBIT_PRESETS[preset]["windows_min"][0]
    # orbit_kind=<preset id> (e.g. l1_halo, iss) must not 422.
    assert client.get(f"/api/scene?orbit={preset}&window_minutes={w}&orbit_kind={preset}").status_code == 200
    assert client.get(f"/api/scene?orbit={preset}&window_minutes={w}&orbit_kind=bogus").status_code == 422
