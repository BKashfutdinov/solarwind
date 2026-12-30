import datetime, math, pytest
from solarwind.application.sim.lunar_transfer import propagate_lunar_transfer, lunar_transfer_point, moon_marker_gsm
from solarwind.domain.coords.gsm import classify_orbit_point
T0=datetime.datetime(2026,1,1,tzinfo=datetime.timezone.utc)
def test_perigee_and_apogee():
    pts=propagate_lunar_transfer(T0,end=T0+datetime.timedelta(hours=96),step=datetime.timedelta(hours=96))
    assert len(pts)==2
    assert math.hypot(*pts[0].gsm_re[:2])==pytest.approx(1.066)
    assert math.hypot(*pts[1].gsm_re[:2])==pytest.approx(60.3,abs=1e-6)
    assert pts[0].regime==classify_orbit_point(*pts[0].gsm_re,pts[0].r_mp_re)
    assert pts[1].regime==classify_orbit_point(*pts[1].gsm_re,pts[1].r_mp_re)
    assert pts[0].time==T0 and pts[1].time==T0+datetime.timedelta(hours=96)
def test_moon_marker_at_apogee():
    m=moon_marker_gsm()
    assert math.hypot(*m[:2])==pytest.approx(60.3)
    pts=propagate_lunar_transfer(T0,end=T0+datetime.timedelta(hours=96),step=datetime.timedelta(hours=96))
    assert pts[1].gsm_re[:2]==pytest.approx(m[:2],abs=1e-6)
def test_custom_apogee_and_phase():
    pts=propagate_lunar_transfer(T0,end=T0+datetime.timedelta(hours=24),step=datetime.timedelta(hours=24),apogee_re=10.0,phase_deg=90.0,transfer_hours=24)
    assert pts[1].gsm_re==pytest.approx((0.0,-10.0,0.0),abs=1e-6)
    assert lunar_transfer_point(T0,T0,apogee_re=10.0,phase_deg=90.0,transfer_hours=24).gsm_re==pytest.approx((0.0,1.066,0.0),abs=1e-6)
def test_errors():
    with pytest.raises(ValueError): propagate_lunar_transfer(T0,end=T0,step=datetime.timedelta(0))
    with pytest.raises(ValueError): propagate_lunar_transfer(T0,end=T0-datetime.timedelta(hours=1),step=datetime.timedelta(hours=1))
    with pytest.raises(ValueError): lunar_transfer_point(T0,T0,perigee_re=0.5)
    with pytest.raises(ValueError): lunar_transfer_point(T0,T0,apogee_re=1.0)
def test_lunar_r_alias():
    p=lunar_transfer_point(T0,T0+datetime.timedelta(hours=96),lunar_r_re=60.3)
    assert math.hypot(*p.gsm_re[:2])==pytest.approx(60.3,abs=1e-6)
