"""Pydantic schemas for the web interface (request/response shapes).

Kept separate from ``app.py`` so handlers stay thin; FastAPI still
validates query params with ``Query`` for ``n_lines``.
"""
try:
    from pydantic import BaseModel, Field
except ImportError:  # pragma: no cover
    BaseModel = object  # type: ignore
    def Field(*a, **k): return None


class DriversResponse(BaseModel):
    n_cm3: float
    v_kms: float
    bx: float = 0.0
    by: float = 0.0
    bz: float = 0.0
    live: bool = False
    time_tag: str | None = None
    error: str | None = None


class HealthResponse(BaseModel):
    status: str = "ok"

# --- JSON serialization of domain Scene (single place for round(...,4)) ---
def _r4(v): return round(float(v), 4)
def _r3(v): return round(float(v), 3)
def serialize_scene(scene) -> dict:
    """Scene dataclass -> JSON-ready dict. Canonical keys only: gsm_re, mlt."""
    if isinstance(scene, dict):  # legacy / test fixtures
        return scene
    from numpy import round as _np_round
    # surfaces are numpy arrays (x,y,z)
    def _surf(a): return [_np_round(a, 4).tolist() for a in a]
    def _contour(c, axis):
        if axis == "yz": return {"y": [_r4(v) for v in c.x], "z": [_r4(v) for v in c.second]}
        return {"x": [_r4(v) for v in c.x], axis: [_r4(v) for v in c.second]}
    def _slice(s):
        return {"magnetopause": _contour(s.magnetopause, "yz" if s is scene.slice_yz else ("z" if s is scene.slice_xz else "y")),
                "bow_shock": _contour(s.bow_shock, "yz" if s is scene.slice_yz else ("z" if s is scene.slice_xz else "y")),
                "earth": _contour(s.earth, "yz" if s is scene.slice_yz else ("z" if s is scene.slice_xz else "y")),
                "p_dyn_npa": _r4(s.p_dyn_npa), "bz_gsm_nt": _r4(s.bz_gsm_nt)}

    def _orbit_entry(p):
        def _num(v):
            return _r4(v) if v is not None else None
        return {"time": p.time.isoformat(), "gsm_re": [_r4(v) for v in p.gsm_re],
                "mlt": _r3(p.mlt), "regime": p.regime, "r_mp": _r3(p.r_mp),
                "r_re": _r4(p.r_re), "alt_re": _r4(p.alt_re),
                "velocity_gsm_kms": [_r4(v) for v in p.velocity_gsm_kms],
                "source_tag": getattr(p, "source_tag", None),
                "lag_min": _num(getattr(p, "lag_min", None)),
                "local_n_cm3": _num(getattr(p, "local_n_cm3", None)),
                "local_v_kms": _num(getattr(p, "local_v_kms", None)),
                "local_p_dyn_npa": _num(getattr(p, "local_p_dyn_npa", None)),
                "local_bz_nt": _num(getattr(p, "local_bz_nt", None)),
                "condition_note": getattr(p, "condition_note", "")}
    return {
        "timestamp_utc": scene.timestamp_utc.isoformat(), "live": bool(scene.live),
        "dst_nt": _r4(scene.dst_nt), "bz_gsm_nt": _r4(scene.bz_gsm_nt),
        "drivers": scene.drivers.as_dict(), "p_dyn_npa": _r4(scene.p_dyn_npa),
        "r_mp_re": _r4(scene.r_mp_re),
        "earth": _surf(scene.earth), "magnetopause": _surf(scene.magnetopause),
        "bow_shock": _surf(scene.bow_shock),
        "field_lines": [[[_r4(v) for v in p] for p in line] for line in scene.field_lines],
        "field_line_meta": [{"bz_nt": _r4(m.bz_nt), "open": bool(m.open), "color": m.color, "dash": m.dash} for m in scene.field_line_meta],
        "slice_xz": _slice(scene.slice_xz), "slice_xy": _slice(scene.slice_xy), "slice_yz": _slice(scene.slice_yz),
        "window_min": scene.window_min, "step_min": scene.step_min,
        "tle_preset": scene.tle_preset,
        "orbit_kind": getattr(scene, "orbit_kind", "tle"),
        "ephemeris_label": getattr(scene, "ephemeris_label", ""),
        "supported_windows_min": list(getattr(scene, "supported_windows_min", (30, 120, 360))),
        "moon_orbit_gsm": ([_r4(v) for v in getattr(scene, "moon_marker_gsm", None)] if getattr(scene, "moon_marker_gsm", None) else None),
        "reference_orbits": [{"id": r.get("id"), "label": r.get("label"), "kind": r.get("kind"),
            "radius_re": _r4(r.get("radius_re", 0)), "points": [[_r4(v) for v in pt] for pt in r.get("points", ())]} for r in getattr(scene, "reference_orbits", ())],
        "show_all_orbits": bool(getattr(scene, "show_all_orbits", False)),
        "scale": getattr(scene, "scale", "auto"),
        "schematic": bool(getattr(scene, "schematic", False)),
        "is_schematic_trajectory": bool(getattr(scene, "is_schematic_trajectory", False)),
        "libration_point_gsm": ([_r4(v) for v in getattr(scene, "libration_point_gsm", None)] if getattr(scene, "libration_point_gsm", None) else None),
        "suggested_window_minutes": getattr(scene, "suggested_window_minutes", 30),
        "scene_range_re": _r4(getattr(scene, "scene_range_re", 25.0)),
        "moon_marker_gsm": ([_r4(v) for v in scene.moon_marker_gsm] if getattr(scene, "moon_marker_gsm", None) else None),
        "orbit": [_orbit_entry(p) for p in scene.orbit],
        "space_weather_profile": [_orbit_entry(p) for p in scene.orbit],
    }
