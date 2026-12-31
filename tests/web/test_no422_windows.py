import pytest
from fastapi.testclient import TestClient
import solarwind.interfaces.web.app as web
from solarwind.application.orbit_catalog import ORBIT_PRESETS

LONG = {"lunar_transfer", "libration_transfer", "halo", "l1_transfer", "l1_halo", "l2_halo", "eml1_halo"}
WINDOWS = [30, 120, 360, 1440, 4320, 7200, 24, 72, 120]

@pytest.fixture()
def client(monkeypatch):
    # Stub build_scene so _resolve_scene_params (the 422 gate) is exercised
    # without real ephemeris/driver work.
    monkeypatch.setattr(web, "build_scene", lambda *a, **k: {
        "timestamp_utc": "2026-01-01T00:00:00+00:00", "live": True, "r_mp_re": 10.0,
        "p_dyn_npa": 1.0, "bz_gsm_nt": 0.0, "dst_nt": 0.0,
        "tle_preset": k.get("tle_preset", "vanguard"), "orbit_kind": ORBIT_PRESETS[k.get("tle_preset", "vanguard")]["kind"],
        "window_min": k.get("window_min", 30), "drivers": {}, "field_lines": [],
        "field_line_meta": [], "orbit": [{"time": "2026-01-01T00:00:00+00:00", "gsm_re": [1, 0, 0],
        "mlt": 12.0, "regime": "magnetosphere", "velocity_gsm_kms": [1, 0, 0]}],
        "slice_xz": {"magnetopause": {"x": [10], "z": [0]}, "bow_shock": {"x": [13], "z": [0]},
                     "earth": {"x": [1], "z": [0]}}})
    return TestClient(web.app)

def _expected_ok(preset, wm):
    if preset in LONG:
        # minutes 1440/4320/7200, or hours 24/72/120 (converted by _resolve_scene_params)
        return wm in (1440, 4320, 7200, 24, 72, 120)
    return wm in (30, 120, 360)

@pytest.mark.parametrize("preset", sorted(ORBIT_PRESETS))
@pytest.mark.parametrize("wm", WINDOWS)
def test_preset_window_matrix(client, preset, wm):
    r = client.get(f"/api/scene?tle_preset={preset}&window_minutes={wm}")
    assert r.status_code == (200 if _expected_ok(preset, wm) else 422), f"{preset} {wm}: {r.text[:200]}"

@pytest.mark.parametrize("preset", ["halo", "l1_halo", "l2_halo", "eml1_halo", "libration_transfer", "l1_transfer"])
def test_long_switch_from_tle_window_yields_200(client, preset):
    # JS syncWindowForOrbit/currentParams remap a stale TLE window (30) to 1440
    # before refetching; the remapped request must succeed, and the raw
    # long-window request must succeed too.
    assert client.get(f"/api/scene?tle_preset={preset}&window_minutes=1440").status_code == 200
    assert client.get(f"/api/scene?tle_preset={preset}&window_minutes=24").status_code == 200

def test_js_long_orbit_set_and_sync(client):
    r = client.get("/?tle_preset=halo&window_minutes=1440")
    assert r.status_code == 200
    # Defined once, used by syncControlsFromResponse/currentParams/syncWindowForOrbit/initFromSearch.
    assert "const LONG_ORBITS=['lunar_transfer','libration_transfer','halo','l1_transfer','l1_halo','l2_halo','eml1_halo']" in r.text
    assert "LONG_ORBITS.includes(preset)" in r.text and "LONG_ORBITS.includes(kind)" in r.text
    assert "isLong && o.dataset.kind==='lunar'" in r.text
    assert "tc.disabled=isLong" in r.text
    # Server-side: halo (not just lunar_transfer) disables the TLE control.
    assert '<select id="tle-control" aria-label="TLE control" disabled>' in r.text

def test_js_l1_halo_from_tle_window(client):
    r = client.get("/?tle_preset=l1_halo&window_minutes=1440")
    assert r.status_code == 200 and "LONG_ORBITS.includes" in r.text
    assert '<select id="tle-control" aria-label="TLE control" disabled>' in r.text
