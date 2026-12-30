import datetime, math, pytest
from solarwind.application.scene_builder import build_scene, ORBIT_PRESETS, orbit_preset, supported_windows_min
from solarwind.interfaces.web.schemas import serialize_scene
from solarwind.domain.coords.gsm import velocity_gsm
from fastapi.testclient import TestClient
import solarwind.interfaces.web.app as web
D={"n_cm3":5.0,"v_kms":400.0,"bx":0.0,"by":0.0,"bz":0.0}
NOW=datetime.datetime(2026,1,1,tzinfo=datetime.timezone.utc)

def test_registry_shape():
    for name, p in ORBIT_PRESETS.items():
        assert set(p) >= {"kind","label","windows_min","default_step_min"}
    assert ORBIT_PRESETS["vanguard"]["windows_min"]==(30,120,360)
    assert ORBIT_PRESETS["lunar_transfer"]["windows_min"]==(1440,4320,7200)
    assert orbit_preset("iss")["kind"]=="tle"
    assert supported_windows_min("lunar_transfer")== (1440,4320,7200)

def test_lunar_transfer_scene():
    s=serialize_scene(build_scene(drivers=D, orbit="lunar_transfer", window_min=1440, now=NOW))
    assert s["orbit_kind"]=="lunar_transfer"
    assert s["scene_range_re"]==70.0
    assert s["supported_windows_min"]==[1440,4320,7200]
    assert s["moon_orbit_gsm"] is not None
    assert s["ephemeris_label"]
    assert all(abs(p["alt_re"]-(p["r_re"]-1.0))<1e-3 for p in s["orbit"])
    times=[p["time"] for p in s["orbit"]]
    assert times==sorted(times)
    assert len(s["orbit"])>1
    # starts near Earth: first point within ~2 R_E
    assert s["orbit"][0]["r_re"] < 2.0
    assert max(p["r_re"] for p in s["orbit"]) > 10.0
    assert len({p["regime"] for p in s["orbit"]})>1  # regime change as r_mp crossed

def test_velocity_gsm_zero_inertial():
    # stationary inertial point: GSM velocity = -omega x r projected (non-zero generally)
    v=velocity_gsm((6378.135,0.0,0.0),(0.0,0.0,0.0),NOW)
    assert len(v)==3 and all(math.isfinite(x) for x in v)
    # pure helper is deterministic
    assert velocity_gsm((6378.135,0.0,0.0),(0.0,0.0,0.0),NOW)==v

def test_api_lunar_200():
    # monkeypatch fetch_drivers to nominal
    orig=web.fetch_drivers
    web.fetch_drivers=lambda: {"n_cm3":5.0,"v_kms":400.0,"bx":0.0,"by":0.0,"bz":0.0,"live":False}
    try:
        c=TestClient(web.app)
        r=c.get("/api/scene?orbit=lunar_transfer&window_minutes=1440")
        assert r.status_code==200
        d=r.json(); assert d["orbit_kind"]=="lunar_transfer" and d["scene_range_re"]==70.0
        r2=c.get("/api/scene?orbit=vanguard&window_minutes=2880")
        assert r2.status_code==422
    finally:
        web.fetch_drivers=orig
