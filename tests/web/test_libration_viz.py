import pytest
from fastapi.testclient import TestClient
import solarwind.interfaces.web.app as web
from solarwind.infrastructure.viz.plot3d import _build_figure_from_scene
from solarwind.infrastructure.viz.cross_section import build_cross_section
@pytest.fixture()
def client(): return TestClient(web.app)
@pytest.fixture(autouse=True)
def fake_drivers(monkeypatch):
    monkeypatch.setattr(web, "fetch_drivers", lambda: {"n_cm3":5.0,"v_kms":400.0,"bx":0.0,"by":0.0,"bz":0.0,"live":False})
def test_figure_phases_and_marker(client):
    for orbit, phase in [("l1_transfer","transfer_phase"),("l1_halo","halo_phase"),("l2_halo","halo_phase"),("eml1_halo","halo_phase")]:
        r=client.get(f"/api/figure?orbit={orbit}&window_minutes=1440")
        assert r.status_code==200, r.text
        names=[t.get("name") for t in r.json()["data"]]
        assert phase in names and "libration_point_gsm" in names, (orbit, names)
    r=client.get("/api/scene?orbit=l1_halo&window_minutes=1440"); assert r.json()["is_schematic_trajectory"] is True
    r=client.get("/api/scene?orbit=l2_halo&window_minutes=1440"); assert r.json()["libration_point_gsm"]==[-235.0,0.0,0.0]
def test_cross_section_marker_inset():
    d=build_cross_section("xz", p_dyn=2.0, bz_nt=0.0, libration_point_gsm=(235.0,0.0,0.0))
    assert d["libration_point_gsm"]==(235.0,0.0,0.0) and d["earth_magnetosphere_inset"]["r_mp_re"]>0
def test_figure_dict_marker():
    fig=_build_figure_from_scene({"timestamp_utc":"2026-01-01T00:00:00+00:00","orbit_kind":"l1_halo","libration_point_gsm":[235.0,0.0,0.0],"orbit":[{"time":"2026-01-01T00:00:00+00:00","gsm_re":[235,0,0],"mlt":12.0,"regime":"solar_wind","velocity_gsm_kms":[0,0,0]}]})
    names=[t.name for t in fig.data]; assert "libration_point_gsm" in names and "halo_phase" in names and "halo_loop" in names
