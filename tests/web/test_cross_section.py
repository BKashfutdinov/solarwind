import pytest
from fastapi.testclient import TestClient
from solarwind.interfaces.web import app as web

@pytest.fixture()
def client(): return TestClient(web.app)

@pytest.mark.parametrize("plane", ["xz", "xy"])
def test_cross_section_endpoint(client, monkeypatch, plane):
    # avoid live SWPC fetch
    monkeypatch.setattr(web, "fetch_drivers", lambda: {"n_cm3": 5.0, "v_kms": 400.0, "bx": 0.0, "by": 0.0, "bz": 0.0, "live": False})
    r = client.get(f"/api/cross-section?plane={plane}")
    assert r.status_code == 200
    d = r.json()
    assert d["plane"] == plane
    assert d["magnetopause"]["x"][0] == pytest.approx(d["r_mp_re"], abs=1e-4)
    assert d["bow_shock"]["x"][0] > d["magnetopause"]["x"][0]
    assert d["radiation_belts"] and d["cusps"] and d["field_lines"]
    assert d["neutral_sheet"]["x"] == [-20.0, -8.0]

def test_cross_section_explicit_drivers(client):
    r = client.get("/api/cross-section?plane=xy&p_dyn=2.0&bz_nt=0.0")
    assert r.status_code == 200 and r.json()["plane"] == "xy"

def test_cross_section_bad_plane(client):
    assert client.get("/api/cross-section?plane=yz").status_code == 200
    assert client.get("/api/cross-section?plane=qq").status_code == 422
    assert client.get("/api/cross-section?plane=xz&p_dyn=0").status_code == 422
