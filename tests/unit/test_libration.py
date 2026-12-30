import datetime, pytest
from solarwind.application.sim.libration import (
    libration_point_gsm, generate_libration_transfer, generate_halo_orbit)
NOW=datetime.datetime(2026,1,1,tzinfo=datetime.timezone.utc)
def test_l1_l2_defaults():
    assert libration_point_gsm() == (235.0, 0.0, 0.0)
    assert libration_point_gsm(point="L2") == (-235.0, 0.0, 0.0)
    assert libration_point_gsm(system="earth_moon", point="L1")[0] == 51.2
    assert libration_point_gsm(system="earth_moon", point="L2")[0] == 69.3
    assert libration_point_gsm(distance_re=260.0) == (260.0, 0.0, 0.0)
    with pytest.raises(ValueError): libration_point_gsm(system="bogus")
    with pytest.raises(ValueError): libration_point_gsm(point="L3")
def test_transfer_reaches_l1_and_l2():
    for point, expect in [("L1", 235.0), ("L2", -235.0)]:
        pts = generate_libration_transfer(NOW, end=NOW+datetime.timedelta(days=4), step=datetime.timedelta(hours=12), duration_days=4.0, point=point)
        assert abs(abs(pts[0].gsm_re[0]) - 1.066) < 1e-6
        assert abs(pts[-1].gsm_re[0] - expect) < 1e-6
        assert all(p.regime for p in pts)
def test_transfer_eml1():
    pts = generate_libration_transfer(NOW, end=NOW+datetime.timedelta(days=2), step=datetime.timedelta(hours=6), system="earth_moon", point="L1", duration_days=2.0)
    assert abs(pts[-1].gsm_re[0] - 51.2) < 1e-6
def test_halo_around_l1_and_l2():
    for point, centre in [("L1", 235.0), ("L2", -235.0)]:
        pts = generate_halo_orbit(NOW, end=NOW+datetime.timedelta(days=10), step=datetime.timedelta(days=1), point=point, Ax=12, Ay=15, Az=8, period_days=180)
        assert all(abs(p.gsm_re[0] - centre) <= 12.01 for p in pts)
        assert all(abs(p.gsm_re[1]) <= 15.01 and abs(p.gsm_re[2]) <= 8.01 for p in pts)
        assert pts[0].gsm_re == (centre + 12.0, 0.0, 0.0)
def test_halo_eml1_custom_axes():
    pts = generate_halo_orbit(NOW, end=NOW+datetime.timedelta(days=1), step=datetime.timedelta(hours=6), system="earth_moon", point="L1", Ax=5, Ay=6, Az=4, period_days=30)
    assert all(abs(p.gsm_re[0] - 51.2) <= 5.01 for p in pts)
