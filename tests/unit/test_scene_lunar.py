import datetime, pytest
from solarwind.application.scene_builder import build_scene
from solarwind.interfaces.web.schemas import serialize_scene
D={"n_cm3":5.0,"v_kms":400.0,"bx":0.0,"by":0.0,"bz":0.0}
def test_lunar_scene():
    s=serialize_scene(build_scene(drivers=D, tle_preset="lunar_transfer", window_hours=72, now=datetime.datetime(2026,1,1,tzinfo=datetime.timezone.utc)))
    assert s["orbit_kind"]=="lunar_transfer" and s["scene_range_re"]==70.0
    assert s["suggested_window_minutes"]==1440 and s["moon_marker_gsm"] is not None
    assert abs((s["moon_marker_gsm"][0]**2+s["moon_marker_gsm"][1]**2)**0.5-60.3)<1e-6
    assert len(s["orbit"])>10
def test_lunar_invalid_window():
    with pytest.raises(ValueError): build_scene(drivers=D, tle_preset="lunar_transfer", window_min=30)
def test_iss_tle():
    s=serialize_scene(build_scene(drivers=D, tle_preset="iss", window_min=30))
    assert s["orbit_kind"]=="tle" and s["moon_marker_gsm"] is None
    assert all(1.0 <= p["r_re"] < 1.2 for p in s["orbit"])
