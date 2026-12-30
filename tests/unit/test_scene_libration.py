import datetime
from solarwind.application.scene_builder import build_scene
from solarwind.interfaces.web.schemas import serialize_scene
NOW=datetime.datetime(2026,1,1,tzinfo=datetime.timezone.utc)
D={"n_cm3":5.0,"v_kms":400.0,"bx":0.0,"by":0.0,"bz":0.0}
def test_presets():
    for name, kind, marker in [("l1_transfer","l1_transfer",(235.0,0.0,0.0)),("l1_halo","l1_halo",(235.0,0.0,0.0)),("l2_halo","l2_halo",(-235.0,0.0,0.0)),("eml1_halo","eml1_halo",(51.2,0.0,0.0))]:
        s=serialize_scene(build_scene(drivers=D, orbit=name, window_min=1440, now=NOW))
        assert s["orbit_kind"]==kind and s["libration_point_gsm"]==list(marker)
        assert s["is_schematic_trajectory"] is True and s["schematic"] is True
    assert max(abs(p["gsm_re"][0]-235.0) for p in serialize_scene(build_scene(drivers=D, orbit="l1_halo", window_min=1440, now=NOW))["orbit"])<13.0
    assert max((p["gsm_re"][0]**2+p["gsm_re"][1]**2)**0.5 for p in serialize_scene(build_scene(drivers=D, orbit="l1_transfer", window_min=4320, now=NOW))["orbit"])>230.0
