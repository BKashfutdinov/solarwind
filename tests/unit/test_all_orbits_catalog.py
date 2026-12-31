import datetime, pytest
from solarwind.application.scene_builder import build_scene, ORBIT_PRESETS
from solarwind.interfaces.web.schemas import serialize_scene
from solarwind.application.sim.l1_halo import propagate_halo, propagate_libration_transfer
NOW=datetime.datetime(2026,1,1,tzinfo=datetime.timezone.utc)
D={"n_cm3":5.0,"v_kms":400.0,"bx":0.0,"by":0.0,"bz":0.0}
def test_presets_fields():
    for k,p in ORBIT_PRESETS.items():
        assert set(p)>={"id","label","kind","ephemeris_label","windows_min","default_step_min","scene_range_re"}
    assert ORBIT_PRESETS["iss"]["scene_range_re"]==25.0
    assert ORBIT_PRESETS["lunar_transfer"]["scene_range_re"]==70.0
    assert ORBIT_PRESETS["halo"]["scene_range_re"]==280.0
    assert ORBIT_PRESETS["halo"]["x_range_re"]==(-280,280)
@pytest.mark.parametrize("name,kind",[("halo","halo"),("l1_halo","halo"),("libration_transfer","libration_transfer")])
def test_long_scenes(name,kind):
    s=serialize_scene(build_scene(drivers=D, orbit=name, window_min=1440, now=NOW))
    assert s["orbit_kind"]==kind and s["scene_range_re"]==280.0
    assert s["schematic"] is True and "SPICE" in s["ephemeris_label"]
    assert max(p["r_re"] for p in s["orbit"])>190.0
    assert s["reference_orbits"] and {r["id"] for r in s["reference_orbits"]}=={"geo","moon","l1"}
    assert abs(next(r["radius_re"] for r in s["reference_orbits"] if r["id"]=="moon")-60.3)<1e-9
def test_halo_stays_about_l1():
    pts=propagate_halo(NOW, end=NOW+datetime.timedelta(hours=24), step=datetime.timedelta(hours=2))
    assert all(abs(p.gsm_re[0]-235.0)<16 for p in pts)
def test_libration_reaches_apogee():
    pts=propagate_libration_transfer(NOW, end=NOW+datetime.timedelta(hours=96), step=datetime.timedelta(hours=12))
    assert max((p.gsm_re[0]**2+p.gsm_re[1]**2)**0.5 for p in pts)>230.0  # 96h window reaches apogee at 235
