"""Custom orbits: validated user-defined TLE / Kepler orbits, session store."""
import math
from datetime import datetime, timedelta, timezone
from solarwind.application.sim.sgp4_orbit import parse_tle, propagate_time_series
from solarwind.domain.coords.gsm import RE_KM, classify_orbit_point, ecef_to_gsm, eci_to_ecef, velocity_gsm
CUSTOM_ORBITS: dict = {}
def _slug(name):
    s = "".join(c if (c.isalnum() or c in "-_") else "_" for c in str(name).strip().lower()).strip("_")
    if not s or len(s) > 64: raise ValueError("name must be 1-64 chars (letters, digits, '-' or '_')")
    return s
def validate_kepler(altitude_km, inclination_deg, period_min, phase_deg):
    for v in (altitude_km, inclination_deg, period_min, phase_deg):
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v): raise ValueError("kepler parameters must be finite numbers")
    if not (150.0 <= altitude_km <= 40000.0): raise ValueError("altitude_km must be in [150, 40000]")
    if not (0.0 <= inclination_deg <= 180.0): raise ValueError("inclination_deg must be in [0, 180]")
    if not (45.0 <= period_min <= 2880.0): raise ValueError("period_min must be in [45, 2880]")
    if not (0.0 <= phase_deg <= 360.0): raise ValueError("phase_deg must be in [0, 360]")
    return {"altitude_km": float(altitude_km), "inclination_deg": float(inclination_deg), "period_min": float(period_min), "phase_deg": float(phase_deg)}
def validate_tle_text(tle):
    if not isinstance(tle, str) or not tle.strip(): raise ValueError("tle must be a non-empty string")
    lines = [ln.strip() for ln in tle.splitlines() if ln.strip()]
    if len(lines) not in (2, 3): raise ValueError("tle must have 2 or 3 lines")
    parse_tle(tle)
    return "\n".join(lines[-2:])
def add_custom_orbit(name, kind, tle=None, altitude_km=None, inclination_deg=None, period_min=None, phase_deg=None):
    if kind not in ("tle", "kepler"): raise ValueError("kind must be 'tle' or 'kepler'")
    oid = f"custom:{_slug(name)}"
    if oid in CUSTOM_ORBITS: raise ValueError(f"custom orbit {oid!r} already exists")
    if kind == "tle": spec = {"id": oid, "name": str(name).strip(), "kind": "tle", "tle": validate_tle_text(tle)}
    else: spec = {"id": oid, "name": str(name).strip(), "kind": "kepler", **validate_kepler(altitude_km, inclination_deg, period_min, phase_deg)}
    CUSTOM_ORBITS[oid] = spec; return dict(spec)
def list_custom_orbits(): return [dict(v) for v in sorted(CUSTOM_ORBITS.values(), key=lambda v: v["id"])]
def get_custom_orbit(oid):
    if oid not in CUSTOM_ORBITS: raise ValueError(f"unknown custom orbit {oid!r}; choices: {sorted(CUSTOM_ORBITS)}")
    return dict(CUSTOM_ORBITS[oid])
def remove_custom_orbit(oid):
    if oid not in CUSTOM_ORBITS: raise ValueError(f"unknown custom orbit {oid!r}")
    del CUSTOM_ORBITS[oid]; return True
def custom_preset(oid):
    s = get_custom_orbit(oid)
    return {"id": oid, "kind": s["kind"], "label": f"Custom: {s['name']}",
            "ephemeris_label": "Custom TLE (SGP4)" if s["kind"] == "tle" else f"Custom Kepler: alt {s['altitude_km']} km, incl {s['inclination_deg']} deg, period {s['period_min']} min (schematic, no SGP4)",
            "windows_min": (30, 120, 360), "default_step_min": 2, "scene_range_re": 25.0, "x_range_re": (-25, 25), "yz_range_re": (-25, 25)}
def _mlt(x, y): return (12.0 - math.degrees(math.atan2(y, x)) / 15.0) % 24.0 if (x or y) else 12.0
def kepler_track(spec, now=None, window_min=30, step_min=2, r_mp=10.0):
    now = now or datetime.now(timezone.utc)
    a_re = 1.0 + spec["altitude_km"] / RE_KM; incl = math.radians(spec["inclination_deg"])
    omega = 2 * math.pi / (spec["period_min"] * 60.0); ci, si = math.cos(incl), math.sin(incl)
    out = []; start = now - timedelta(minutes=window_min); end = now + timedelta(minutes=window_min); t = start
    while t <= end:
        u = math.radians(spec["phase_deg"]) + omega * (t - start).total_seconds()
        pos = (a_re * math.cos(u), a_re * math.sin(u) * ci, a_re * math.sin(u) * si)
        vel = (-a_re * math.sin(u) * omega, a_re * math.cos(u) * ci * omega, a_re * math.cos(u) * si * omega)
        gsm = ecef_to_gsm(tuple(v / RE_KM for v in eci_to_ecef(tuple(v * RE_KM for v in pos), t)), t)
        v_gsm = velocity_gsm(tuple(v * RE_KM for v in pos), tuple(v * RE_KM for v in vel), t)
        out.append((t, gsm, v_gsm, classify_orbit_point(*gsm, r_mp))); t += timedelta(minutes=step_min)
    return out
def preview_points(spec, now=None, window_min=30, step_min=2, r_mp=10.0):
    now = now or datetime.now(timezone.utc)
    if spec["kind"] == "tle":
        pts = propagate_time_series(spec["tle"], start=now - timedelta(minutes=window_min), end=now + timedelta(minutes=window_min), step=timedelta(minutes=step_min), r_mp_re=r_mp)
        return [{"time": p.time.isoformat(), "gsm_re": [round(v, 4) for v in p.gsm_re], "mlt": round(_mlt(p.gsm_re[0], p.gsm_re[1]), 3), "regime": p.regime, "r_re": round(math.sqrt(sum(v*v for v in p.gsm_re)), 4), "alt_re": round(math.sqrt(sum(v*v for v in p.gsm_re)) - 1.0, 4), "velocity_gsm_kms": [round(v, 4) for v in p.velocity_gsm_kms]} for p in pts]
    return [{"time": t.isoformat(), "gsm_re": [round(v, 4) for v in g], "mlt": round(_mlt(g[0], g[1]), 3), "regime": reg, "r_re": round(math.sqrt(sum(v*v for v in g)), 4), "alt_re": round(math.sqrt(sum(v*v for v in g)) - 1.0, 4), "velocity_gsm_kms": [round(v, 4) for v in v]} for t, g, v, reg in kepler_track(spec, now=now, window_min=window_min, step_min=step_min, r_mp=r_mp)]
