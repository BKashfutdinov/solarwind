import pytest
from fastapi.testclient import TestClient
import solarwind.interfaces.web.app as web
from solarwind.infrastructure.viz.plot3d import _build_figure_from_scene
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
