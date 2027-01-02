"""Telemetry Cockpit — dark scientific dashboard.

FastAPI (uvicorn) serving Three.js 3D HTML. Backend: ``application.scene_builder``
(``infrastructure.viz.threejs`` builds the Three.js scene). Run: ``python -m solarwind.interfaces.web.app``
(or: ``uvicorn solarwind.interfaces.web.app:app --host 0.0.0.0 --port 8003``).
"""
import html, json, math, os
from datetime import datetime as _dt

from fastapi import FastAPI, Query, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, Response
from solarwind.application.scene_builder import build_scene, WINDOW_MINUTES, LUNAR_WINDOW_HOURS, LONG_KINDS, ORBIT_PRESETS, orbit_kind_for_preset, orbit_preset, supported_windows_min
from solarwind.domain.types import normalize_drivers
from solarwind.domain.satellite import compute_satellite_card, satellite_preset, SATELLITE_PRESETS
from solarwind.infrastructure.ingest.drivers import fetch_drivers
from solarwind.interfaces.web.schemas import serialize_scene
from solarwind.infrastructure.viz.threejs import build_threejs_scene, build_threejs_html, build_threejs_slice, build_threejs_slice_html, LOCAL_THREE_JS
from solarwind.infrastructure.viz.cross_section import build_cross_section

app = FastAPI(title="Telemetry Cockpit", version="1.0")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/static/three.min.js")
def three_min_js():
    return Response(content=LOCAL_THREE_JS, media_type="application/javascript")

@app.get("/api/drivers")
def drivers():
    return normalize_drivers(fetch_drivers()).as_dict()


def _resolve_scene_params(tle_preset=None, orbit=None, window_minutes=None, window_min=None,
                          window_hours=None, scale=None, show_all_orbits=None):
    """Canonicalise aliases: orbit -> tle_preset, window_min -> window_minutes.

    Returns (preset, window_minutes, window_hours, scale) or raises HTTPException.
    Lunar windows are expressed as window_minutes 1440/4320/7200 (or window_hours
    24/72/120, converted); TLE windows are WINDOW_MINUTES.
    """
    preset = tle_preset if tle_preset is not None else orbit
    if preset is None:
        preset = "vanguard"
    if tle_preset is not None and orbit is not None and tle_preset != orbit:
        raise HTTPException(status_code=422, detail="orbit and tle_preset disagree")
    if preset not in ORBIT_PRESETS:
        raise HTTPException(status_code=422, detail=f"unknown orbit preset {preset!r}; choices: {sorted(ORBIT_PRESETS)}")
    _SCALES = {"auto":"auto","near":"near","leo":"near","lunar":"lunar","l1":"l1","260":"l1","280":"l1","75":"lunar","20":"near"}
    if scale is not None and scale not in _SCALES:
        raise HTTPException(status_code=422, detail="scale must be one of ('auto', 'near', 'lunar', 'l1')")
    if scale is not None: scale=_SCALES[scale]
    if window_minutes is not None and window_min is not None and window_minutes != window_min:
        raise HTTPException(status_code=422, detail="window_minutes and window_min disagree")
    wm = window_minutes if window_minutes is not None else window_min
    kind = orbit_preset(preset)["kind"]
    windows = supported_windows_min(preset)
    if window_hours is not None:
        if kind not in ("lunar_transfer", "libration_transfer", "halo", "l1_transfer", "l1_halo", "l2_halo", "eml1_halo"):
            raise HTTPException(status_code=422, detail="window_hours only applies to long-window orbits")
        if window_hours not in LUNAR_WINDOW_HOURS:
            raise HTTPException(status_code=422, detail=f"window_hours must be one of {LUNAR_WINDOW_HOURS}")
        if wm is None:
            wm = window_hours * 60
        elif wm in LUNAR_WINDOW_HOURS:
            wm = wm * 60
        if wm != window_hours * 60:
            raise HTTPException(status_code=422, detail="window_hours and window_minutes disagree")
    elif kind in ("lunar_transfer", "libration_transfer", "halo", "l1_transfer", "l1_halo", "l2_halo", "eml1_halo") and wm in LUNAR_WINDOW_HOURS:
        # window_minutes / window_min given in hours (24/72/120) for lunar.
        window_hours = wm
        wm = wm * 60
    if wm is not None and wm not in windows:
        raise HTTPException(status_code=422, detail=f"window_minutes must be one of {windows} for orbit {preset!r}")
    return preset, (wm if wm is not None else orbit_preset(preset)["windows_min"][0]), window_hours, scale

def _build_serialized_scene(n_lines=8, tle_preset=None, orbit=None, window_minutes=None,
                            window_min=None, window_hours=None, orbit_kind=None, scale=None, show_all_orbits=None):
    preset, wm, wh, _scale = _resolve_scene_params(tle_preset, orbit, window_minutes, window_min, window_hours, scale, show_all_orbits)
    kind = orbit_preset(preset)["kind"]
    # Accept a preset id (e.g. l1_halo / iss / low_inclination) as orbit_kind:
    # normalise it to that preset's kind, so the UI's exact preset ids work
    # wherever a kind is expected. Unknown values still 422.
    if orbit_kind is not None and orbit_kind in ORBIT_PRESETS:
        orbit_kind = orbit_preset(orbit_kind)["kind"]
    if orbit_kind is not None and orbit_kind not in ("tle", "lunar_transfer", "libration_transfer", "halo", "l1_transfer", "l1_halo", "l2_halo", "eml1_halo"):
        raise HTTPException(status_code=422, detail="orbit_kind must be one of tle/lunar_transfer/libration_transfer/halo")
    if orbit_kind is not None and orbit_kind != kind:
        raise HTTPException(status_code=422, detail=f"orbit_kind {orbit_kind!r} does not match preset {preset!r} ({kind})")
    return serialize_scene(build_scene(drivers_provider=fetch_drivers, orbit=preset, tle_preset=preset, window_min=wm, n_lines=n_lines, scale=_scale or "auto", show_all_orbits=bool(show_all_orbits)))

@app.get("/api/scene")
def scene(n_lines: int = Query(8, ge=1, le=32),
          tle_preset: str | None = Query(None),
          orbit: str | None = Query(None),
          window_minutes: int | None = Query(None),
          window_min: int | None = Query(None),
          window_hours: int | None = Query(None),
          orbit_kind: str | None = Query(None),
          scale: str | None = Query(None),
          show_all_orbits: bool = Query(False)):
    return _build_serialized_scene(n_lines, tle_preset, orbit, window_minutes, window_min, window_hours, orbit_kind, scale, show_all_orbits)

@app.get("/api/figure")
def figure(n_lines: int = Query(8, ge=1, le=32),
           tle_preset: str | None = Query(None),
           orbit: str | None = Query(None),
           window_minutes: int | None = Query(None),
           window_min: int | None = Query(None),
           window_hours: int | None = Query(None),
           orbit_kind: str | None = Query(None),
           scale: str | None = Query(None),
           show_all_orbits: bool = Query(False)):
    """Fresh Three.js scene for the same parameters as /api/scene.

    Keeps the /api/figure contract: returns ``figure_html`` (Three.js
    HTML) plus ``data``/``layout`` so refetch() can rebuild the
    Three.js scene instead of leaving the server-rendered scene from
    page load. Axis ranges come from build_threejs_scene(serialized)."""
    serialized = _build_serialized_scene(n_lines, tle_preset, orbit, window_minutes, window_min, window_hours, orbit_kind, scale, show_all_orbits)
    threejs = build_threejs_scene(serialized)
    return {"figure_html": build_threejs_html(serialized),
            "data": threejs["data"], "layout": threejs["layout"],
            "threejs": threejs, "objects": threejs["objects"]}

def _fmt_timestamp_utc(ts):
    """ISO timestamp -> HH:MM:SS UTC (no microseconds)."""
    try:
        from datetime import datetime
        dt = _dt.fromisoformat(str(ts))
        return dt.strftime("%H:%M:%S") + " UTC"
    except Exception:
        return str(ts)



@app.get("/api/cross-section")
def cross_section(plane: str = Query("xz"),
                  p_dyn: float | None = Query(None),
                  bz_nt: float | None = Query(None),
                  n_lines: int = Query(8, ge=1, le=32),
                  orbit: str | None = Query(None)):
    if plane not in ("xz", "xy", "yz"):
        raise HTTPException(status_code=422, detail="plane must be one of 'xz', 'xy', 'yz'")
    try:
        orbit_list = None
        if orbit:
            try: orbit_list = json.loads(orbit)
            except Exception: orbit_list = None
        if p_dyn is None and bz_nt is None:
            data = build_cross_section(plane, drivers=fetch_drivers(), n_lines=n_lines)
        else:
            data = build_cross_section(plane, p_dyn=p_dyn, bz_nt=bz_nt, n_lines=n_lines)
        return {**data, "threejs": build_threejs_slice(plane, data=data, orbit=orbit_list)}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

@app.get("/api/satellite-card")
def satellite_card(mass_kg: float = Query(1500.0, gt=0), length_m: float = Query(2.5, gt=0),
                 width_m: float = Query(2.5, gt=0), height_m: float = Query(2.0, gt=0),
                 panel_count: int = Query(2, ge=0), panel_area_m2: float = Query(20.0, ge=0),
                 panel_angle_deg: float = Query(30.0, ge=0, le=180), cr: float = Query(1.35, ge=0.5, le=2.0),
                 pressure_n_per_m2: float = Query(1.0, ge=0), mode: str = Query("given"),
                 alpha_deg: float = Query(0.0, ge=0, le=360), beta_deg: float = Query(0.0, ge=-90, le=90),
                 preset: str | None = Query(None)):
    try:
        if preset is not None:
            d = satellite_preset(preset)
            for k, v in d.items():
                if k == "mass_kg": mass_kg = v
                elif k == "length_m": length_m = v
                elif k == "width_m": width_m = v
                elif k == "height_m": height_m = v
                elif k == "panel_count": panel_count = v
                elif k == "panel_area_m2": panel_area_m2 = v
                elif k == "panel_angle_deg": panel_angle_deg = v
                elif k == "cr": cr = v
                elif k == "pressure_n_per_m2": pressure_n_per_m2 = v
                elif k == "alpha_deg": alpha_deg = v
                elif k == "beta_deg": beta_deg = v
        return compute_satellite_card(mass_kg, length_m, width_m, height_m, panel_count,
            panel_area_m2, panel_angle_deg, cr, pressure_n_per_m2, mode, alpha_deg, beta_deg)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

def _cockpit_html(scene):
    fig_html = build_threejs_html(scene)
    slice_html = build_threejs_slice_html("xz", data=scene.get("slice_xz", {}), orbit=scene.get("orbit", []), libration_point_gsm=scene.get("libration_point_gsm"), reference_orbits=scene.get("reference_orbits", []))
    orb = scene.get("orbit", [])
    now_idx = 0
    for i, p in enumerate(orb):
        if p["time"] <= scene.get("timestamp_utc", ""):
            now_idx = i
    badge = "LIVE" if scene.get("live") else "FALLBACK"
    badge_cls = "live" if scene.get("live") else "fallback"
    scene_json = json.dumps(scene)
    now_p = orb[now_idx] if orb else {}
    _large_slice = lambda plane, key: build_threejs_slice_html(plane, data=scene.get(key, {}), orbit=scene.get("orbit", []), libration_point_gsm=scene.get("libration_point_gsm"), reference_orbits=scene.get("reference_orbits", []), instance=f"large_{plane}")
    large_xz_html = _large_slice("xz", "slice_xz"); large_xy_html = _large_slice("xy", "slice_xy"); large_yz_html = _large_slice("yz", "slice_yz")
    _drv = scene.get("drivers") or {}
    _large_local_n = now_p.get("local_n_cm3") if now_p.get("local_n_cm3") is not None else _drv.get("n_cm3")
    _large_local_v = now_p.get("local_v_kms") if now_p.get("local_v_kms") is not None else _drv.get("v_kms")
    _large_local_bz = now_p.get("local_bz_nt") if now_p.get("local_bz_nt") is not None else _drv.get("bz")
    _large_gsm = " ".join(f"{float(v):.4f}" for v in now_p.get("gsm_re", [])) if now_p.get("gsm_re") else "—"
    _large_scale_txt = f"{scene.get('scale', 'auto')} · X {scene.get('x_range_re', [-25, 25])} · YZ {scene.get('yz_range_re', [-25, 25])} R_E"
    initial_time = _fmt_timestamp_utc(now_p.get("time", scene.get("timestamp_utc", "")))
    ephemeris_label = html.escape(str(scene.get("ephemeris_label") or scene.get("tle_preset") or "TLE"))
    tle_disabled = " disabled" if scene.get("orbit_kind") in LONG_KINDS else ""
    tle_hint = '<span id="tle-hint">SGP4 not used for TLI</span>' if scene.get("orbit_kind") == "lunar_transfer" else ('<span id="tle-hint">Schematic/modelled — not SGP4/SPICE</span>' if scene.get("orbit_kind") in ("libration_transfer","halo","l1_transfer","l1_halo","l2_halo","eml1_halo") else "")
    def _esc(v):
        return html.escape(str(v))
    def _disp(v, fmt):
        try: return fmt % float(v)
        except Exception: return str(v)
    _now_mlt = now_p.get("mlt", now_p.get("mlt_h"))
    _now_r_re = now_p.get("r_re")
    _now_alt_km = now_p.get("alt_km")
    if _now_alt_km is None and now_p.get("alt_re") is not None:
        try: _now_alt_km = round(float(now_p["alt_re"]) * 6378.135)
        except Exception: _now_alt_km = None
    if _now_r_re is None and now_p.get("gsm_re"):
        try: _now_r_re = round((sum(float(v) ** 2 for v in now_p["gsm_re"]) ** 0.5), 4)
        except Exception: _now_r_re = None
    _initial_mlt = (f"{float(_now_mlt):.2f} h" if isinstance(_now_mlt, (int, float)) else "—")
    _initial_r_re = (f"{float(_now_r_re):.4f}" if isinstance(_now_r_re, (int, float)) else "—")
    _initial_alt_km = (str(int(_now_alt_km)) if isinstance(_now_alt_km, (int, float)) else "—")
    pdisp = _disp(scene.get("p_dyn_npa"), "%.2f"); rmdisp = _disp(scene.get("r_mp_re"), "%.1f")
    bzdisp = _disp(scene.get("bz_gsm_nt"), "%+.1f"); dtdisp = _disp(scene.get("dst_nt", 0), "%.1f")
    badge_esc = html.escape(badge); badge_cls_esc = html.escape(badge_cls); pdisp_esc = html.escape(pdisp); rmdisp_esc = html.escape(rmdisp); bzdisp_esc = html.escape(bzdisp); dtdisp_esc = html.escape(dtdisp)
    # UI options are generated from ORBIT_PRESETS (exact preset ids, in
    # catalog order) so the select can never drift from /api/scene
    # validation (e.g. iss, not iss_leo; low_inclination, not low).
    orbit_options = "".join(
        f'<option value="{html.escape(pid)}"{ " selected" if scene.get("tle_preset")==pid else ""}>{html.escape(ORBIT_PRESETS[pid]["label"])}</option>'
        for pid in ORBIT_PRESETS)
    pdyn_esc = html.escape(str(scene.get("p_dyn_npa"))); rmp_esc = html.escape(str(scene.get("r_mp_re"))); bz_esc = html.escape(str(scene.get("bz_gsm_nt"))); dst_esc = html.escape(str(scene.get("dst_nt", 0))); time_esc = html.escape(_fmt_timestamp_utc(scene.get("timestamp_utc", ""))); initial_time_esc = html.escape(initial_time); regime_esc = html.escape(str(now_p.get("regime", "")))
    sat_preset_options = "".join(f'<option value="{html.escape(k)}"{ " selected" if k=="leo_bus" else ""}>{html.escape(v["label"])} — {v["mass_kg"]:.1f} kg, {v["length_m"]:.1f}×{v["width_m"]:.1f}×{v["height_m"]:.1f} m, {v["panel_count"]} panels</option>' for k, v in SATELLITE_PRESETS.items())
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><meta name='viewport' content='width=device-width, initial-scale=1, viewport-fit=cover'><title>Telemetry Cockpit</title>
<style>
html,body{{height:100vh;height:100dvh;margin:0;overflow:hidden;overflow-x:hidden}}body{{display:flex;flex-direction:column;min-height:100vh;min-height:100dvh}}#panel-cockpit.active{{display:flex;flex-direction:column;flex:1;min-height:0;overflow:hidden}}
body{{background:#05070d;color:#d8e6f5;font-family:monospace}}
header{{display:flex;gap:12px;align-items:center;padding:5px 12px;border-bottom:1px solid #223;background:#0a1220;font-size:13px}}
.header-row-1,.header-row-2,.header-row-3{{display:flex;gap:12px;align-items:center}}
.badge{{padding:3px 8px;border-radius:4px;font-weight:bold}} .live{{background:#1d7a3a}} .fallback{{background:#8a5a00}}
.metric{{white-space:nowrap}} .metric b{{color:#8fd7ff}} #local-block.highlight,#local-panel.highlight{{outline:2px solid #ff8c1a;background:#2a1a00}} #local-block{{display:flex;gap:10px;align-items:center;padding:4px 12px;border-bottom:1px solid #223;background:#0a1220;font-size:13px;flex-wrap:wrap}}
button{{background:#16263a;color:#d8e6f5;border:1px solid #335;padding:4px 8px;cursor:pointer;font-size:12px}}
#legend-row{{display:flex;gap:16px;align-items:center;padding:4px 12px;border-bottom:1px solid #223;background:#0a1220;font-size:12px;white-space:nowrap;overflow:hidden}}
main{{display:flex;gap:10px;padding:8px 10px;flex:1;min-height:0;height:auto}}
#panel{{display:flex;flex-direction:column;gap:4px;flex:1 1 42%;min-height:0;min-width:0}}
#scene-wrap{{flex:1 1 58%;min-height:0;min-width:0}}
#panel{{border:1px solid #223;background:#0a1220;padding:8px;overflow:auto}}
#panel h3{{margin:5px 0}} label{{display:block;margin:3px 0;font-size:13px}} #regime,#mlt,#alt,#tle-hint{{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}} #regime,#mlt,#alt{{white-space:nowrap}} #alt{{white-space:nowrap}}
#slice-wrap{{border-top:1px solid #223;padding:4px 0;flex:1;min-height:0;display:flex;flex-direction:column;overflow:hidden}} #slice-note{{font-size:12px;line-height:1.4;max-width:100%;overflow-wrap:break-word;white-space:normal}}
#slice-wrap .slice-head{{display:flex;gap:8px;align-items:center;font-size:13px;margin:4px 0}}
#slice2d{{width:100%;flex:1;min-height:0;background:#05070d;border:1px solid #223;position:relative;overflow:hidden}} #slice2d .slice3d-wrap{{height:100%}}
#timeline{{display:flex;gap:10px;align-items:center;padding:6px 12px;border-top:1px solid #223;font-size:13px;flex-wrap:wrap;position:static}} #current-time-regime{{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:100%;font-size:12px}} body{{padding-bottom:calc(12px + env(safe-area-inset-bottom, 0px))}}
#timeline input[type=range]{{flex:1}}
footer{{padding:12px 12px calc(12px + env(safe-area-inset-bottom, 0px));color:#9ab;font-size:12px}}
@media (max-width: 900px) {{
  html,body{{height:auto;overflow:auto;overflow-x:hidden}}
  header{{flex-wrap:wrap;flex-direction:column;align-items:stretch;gap:6px}}
  .header-row-1{{display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:space-between}}
  .header-row-2{{display:flex;flex-wrap:nowrap;gap:8px;overflow-x:auto;overflow-y:hidden;white-space:nowrap}}
  .header-row-3{{display:flex;flex-wrap:wrap;gap:8px;align-items:center}}
  #panel-cockpit.active{{display:flex;flex-direction:column;height:auto;flex:none;overflow:visible}} main{{flex-direction:column;height:auto;padding:8px}}
  #scene-wrap{{flex:none;height:52dvh;min-height:320px;max-height:460px;width:100%}}
  #panel{{flex:none;width:100%;max-height:none;overflow:visible}}
  #panel label{{display:inline-block;margin:3px 8px 3px 0}}
  #slice2d{{flex:none;height:auto;min-height:320px;max-height:460px}}
  #timeline{{flex-wrap:wrap}}
}}
#tab-nav{{display:flex;gap:8px;padding:6px 12px;border-bottom:1px solid #223;background:#0a1220}}
#tab-nav button[aria-selected="true"]{{background:#ff8c1a;color:#05070d;font-weight:bold}}
.tab-panel{{display:none}} .tab-panel.active{{display:block}}
#panel-large.active{{display:grid;grid-template-columns:1fr 1fr;grid-template-rows:1fr 1fr;gap:10px;padding:8px 10px;flex:1;min-height:0;overflow:hidden}}
.large-plane{{border:1px solid #223;background:#05070d;padding:8px;min-height:0;overflow:hidden;display:flex;flex-direction:column}}
.large-plane h3{{margin:4px 0;font-size:14px}}
.large-slice{{flex:1;min-height:0;position:relative}}
.large-slice .slice3d-wrap{{height:100%}}
#large-reference{{border:1px solid #223;background:#0a1220;padding:8px;overflow:auto}}
#large-reference h3{{margin:5px 0}}
#large-reference .ref-row{{font-size:13px;margin:3px 0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
@media (max-width: 900px) {{#panel-large.active{{grid-template-columns:1fr;grid-template-rows:auto auto auto auto;height:auto;min-height:0}}}}
#panel-satellite.active{{display:block;padding:8px 10px;flex:1;min-height:0;overflow:auto}}
#satellite-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:10px}}
#satellite-grid .card{{border:1px solid #223;background:#0a1220;padding:8px}}
#satellite-grid input,#satellite-grid select{{width:100%;box-sizing:border-box;background:#05070d;color:#d8e6f5;border:1px solid #335;padding:4px}}
#satellite-grid label{{display:block;margin:4px 0;font-size:13px}}
#satellite-scheme{{width:100%;height:auto;display:block;background:#05070d;border:1px solid #223}}
#satellite-results .metric{{display:block;margin:4px 0}}
@media (max-width: 900px) {{#panel-satellite.active{{height:auto;overflow:auto}}}}
@media (min-width: 1280px) and (max-width: 2559px) {{
  header{{font-size:14px;padding:6px 14px}} .header-row-1,.header-row-2,.header-row-3{{gap:14px}}
  #legend-row{{font-size:13px;padding:5px 14px}} main{{gap:12px;padding:10px 12px}}
  #panel{{padding:10px;font-size:14px}} #slice-note{{font-size:13px}} #timeline{{font-size:14px}}
  #threejs-wrap,#slice3d-wrap{{min-height:0}} #panel-large.active{{gap:12px;padding:10px 12px}} .large-plane{{padding:10px}}
}}
@media (min-width: 2560px) {{
  html{{font-size:125%}} header{{font-size:16px;padding:8px 20px}} .header-row-1,.header-row-2,.header-row-3{{gap:20px}}
  #local-block{{font-size:15px;padding:6px 20px}} #legend-row{{font-size:15px;padding:6px 20px}}
  #tab-nav{{padding:8px 20px}} #tab-nav button{{font-size:14px;padding:6px 12px}}
  main{{gap:16px;padding:12px 16px}} #panel{{padding:14px;font-size:16px}} #slice-note{{font-size:14px}}
  #timeline{{font-size:16px;padding:8px 20px}} footer{{font-size:14px;padding:16px 20px calc(16px + env(safe-area-inset-bottom, 0px))}}
  #threejs-wrap,#slice3d-wrap{{min-height:0}}
  #panel-large.active{{gap:16px;padding:12px 16px}} .large-plane{{padding:14px}} .large-plane h3{{font-size:18px}}
  #large-reference{{padding:14px}} #large-reference .ref-row{{font-size:15px}}
  #satellite-grid{{grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:14px}} #satellite-grid .card{{padding:12px}}
}}

</style></head><body>
<header title="L1 measurement point -> GSM calculation>
<div class="header-row-1"><span class="badge {badge_cls_esc}" id="badge">{badge_esc}</span>
<span id="m-time" style="display:block" title="Drivers measured at L1 (NOAA SWPC RTSW); boundaries and regimes computed in GSM relative to Earth centre using current R_mp.">{time_esc}</span>
<button id="btn-refresh">Refresh</button></div>
<div class="header-row-2" aria-label="Metrics"><span class="metric" title="P_dyn exact: {pdyn_esc} nPa">P_dyn <b id="m-pdyn">{pdisp_esc}</b> nPa</span><span class="metric" title="R_mp exact: {rmp_esc} R_E">R_mp <b id="m-rmp">{rmdisp_esc}</b> R_E</span><span class="metric" title="Bz exact: {bz_esc} nT">Bz <b id="m-bz">{bzdisp_esc}</b> nT</span><span class="metric" title="Dst exact: {dst_esc} nT">Dst <b id="m-dst">{dtdisp_esc}</b> nT</span></div>
<div id="local-block" aria-label="Local environment at orbit vs L1 source"><button id="view-l1" type="button">L1 Source</button><button id="view-local" type="button">At Orbit NOW</button><span id="local-view-label">LOCAL / AT NOW</span><span class="metric">regime <b id="h-local-regime">—</b></span><span class="metric">n <b id="h-local-n">—</b> cm^-3</span><span class="metric">v <b id="h-local-v">—</b> km/s</span><span class="metric">P_dyn <b id="h-local-pdyn">—</b> nPa</span><span class="metric">Bz <b id="h-local-bz">—</b> nT</span><span class="metric">lag <b id="h-local-lag">—</b> min</span><span class="metric">source <b id="h-local-source">—</b></span><span id="h-local-note">—</span><span id="l1-view" style="display:none" class="metric">L1 SOURCE</span></div>
<div class="header-row-3"><label style="white-space:nowrap">Orbit <select id="orbit-selector" aria-label="Orbit selector">{orbit_options}</select></label>
<label style="white-space:nowrap">Window <select id="window-selector" aria-label="Window selector">
<option value="30" data-kind="tle"{{" selected" if scene.get("window_min")==30 else ""}}>30 min</option>
<option value="120" data-kind="tle"{{" selected" if scene.get("window_min")==120 else ""}}>120 min</option>
<option value="360" data-kind="tle"{{" selected" if scene.get("window_min")==360 else ""}}>360 min</option>
<option value="1440" data-kind="lunar"{{" selected" if scene.get("window_min")==1440 else ""}}>24 h</option>
<option value="4320" data-kind="lunar"{{" selected" if scene.get("window_min")==4320 else ""}}>72 h</option>
<option value="7200" data-kind="lunar"{{" selected" if scene.get("window_min")==7200 else ""}}>120 h</option></select></label>
<label style="white-space:nowrap">Scale <select id="scale-switch" aria-label="Scale switch">
<option value="auto" selected>Auto</option><option value="near">Near (20)</option><option value="leo">Near (20)</option><option value="lunar">Lunar (75)</option><option value="l1">L1 (280)</option></select></label>
</div>
<nav id="tab-nav" role="tablist" aria-label="Views">
<button id="tab-cockpit" role="tab" aria-selected="true" data-tab="cockpit">Tab 1 · Cockpit</button>
<button id="tab-large" role="tab" aria-selected="false" data-tab="large">Tab 2 · Large screen</button>
<button id="tab-satellite" role="tab" aria-selected="false" data-tab="satellite">Tab 3 · Satellite card</button>
</nav>
</header>
<span id="status" role="status" aria-live="polite"></span><div id="legend-row" aria-label="Legend"><span><span style="color:#ff8c1a">■</span> Magnetopause (orange)</span><span><span style="color:#2fd67e">■</span> Bow shock / open field lines (green, dashed)</span><span><span style="color:#ffd166">■</span> Radiation belts (yellow, dashed)</span><span><span style="color:#4fc3f7">■</span> Magnetosheath / solar wind</span></div>
<div id="panel-cockpit" data-panel="cockpit" class="tab-panel active" role="tabpanel">
<main>
<div id="scene-wrap">{fig_html}</div>
<aside id="panel">
<h3>REGIME</h3><div id="regime">{html.escape(str(now_p.get("regime", "—")))}</div>
<h3>MLT</h3><div id="mlt">{_initial_mlt}</div>
<h3>ALT — Alt</h3><div id="alt">r_re = <span id="r-re">{_initial_r_re}</span> R_E &middot; alt_km &approx; <span id="alt-km">{_initial_alt_km}</span> km</div>
<h3>LOCAL / AT ORBIT</h3><div id="local-panel"><div id="lp-regime">—</div><div id="lp-source">—</div><div id="lp-lag">—</div><div id="lp-n">—</div><div id="lp-v">—</div><div id="lp-pdyn">—</div><div id="lp-bz">—</div><div id="lp-note">—</div></div>
<h3>L1 SOURCE</h3><div id="l1-panel">L1 source values (header row)</div>
<h3>TLE</h3><label>Ephemeris: <select id="tle-control" aria-label="TLE control"{tle_disabled}><option id="ephemeris-option">{ephemeris_label}</option></select></label>{tle_hint}
<h3>LAYERS</h3><details id="layers-details"><summary>Layers</summary>
<label><input type="checkbox" data-layer="earth" checked> Earth</label>
<label><input type="checkbox" data-layer="magnetopause" checked> Magnetopause</label>
<label><input type="checkbox" data-layer="bow_shock" checked> Bow shock</label>
<label><input type="checkbox" data-layer="field_line" checked> Field lines</label>
<label><input type="checkbox" data-layer="orbit" checked> Orbit track</label>
<label><input type="checkbox" data-layer="dipole" checked> Dipole axis</label>
<label><input type="checkbox" id="show_all_orbits" data-layer="reference_orbits"{{" checked" if scene.get("show_all_orbits") else ""}}> Reference orbits layer (dashed)</label></details>
<div id="slice-wrap">
<div class="slice-head"><span>Plane</span>
<select id="plane-selector" aria-label="Plane selector">
<option value="3d">3D</option><option value="xz" selected>X-Z</option><option value="xy">X-Y</option><option value="yz">Y-Z</option></select>
</div>
<div id="slice2d">{slice_html}</div><div id="slice-note">Reference orbits (dashed, single scale, honest projection; auto-scale/inset for r&gt;20 R_E): GEO 6.6, Moon ~60.3, L1 ~235 R_E. Zones (schematic): magnetosphere (green, inside orange magnetopause); magnetosheath (orange to green dashed bow shock); tail band (red); belts (yellow dashed). X-Z plane: +X Sun (Sun direction), +Z North; X-Y plane: +X Sun, +Y Dusk; Y-Z plane: +Y Dusk, +Z North.</div>
</div>
<div id="scale-bar" style="margin:4px 0;font-size:12px;color:#8fd7ff" title="Scale bar: 10 R_E in GSM (Earth-centre origin)"><span style="display:inline-block;width:100px;border-bottom:2px solid #8fd7ff;border-left:1px solid #8fd7ff;border-right:1px solid #8fd7ff"></span> 10 R_E
</aside>
</main>
</div>
<div id="timeline">
<span id="timeline-label">T+0h .. T+{(int((_dt.fromisoformat(orb[-1]["time"])-_dt.fromisoformat(orb[0]["time"])).total_seconds()//3600) if orb and len(orb)>1 else 0)}h</span>
<button id="play">Play</button><button id="pause">Pause</button>
<input type="range" id="scrub" min="0" max="{max(len(orb)-1, 0)}" value="{now_idx}" step="1">
<div id="current-time-regime" class="compact-time">{initial_time_esc} &middot; {regime_esc}</div>
<div id="velocity-vector" class="compact-time">velocity vector</div>
</div>

<section id="panel-large" data-panel="large" class="tab-panel" role="tabpanel" aria-label="Large screen">
<div class="large-plane"><h3>X-Z plane</h3><div class="large-slice" id="large-slice-xz">{large_xz_html}</div></div>
<div class="large-plane"><h3>X-Y plane</h3><div class="large-slice" id="large-slice-xy">{large_xy_html}</div></div>
<div class="large-plane"><h3>Y-Z plane</h3><div class="large-slice" id="large-slice-yz">{large_yz_html}</div></div>
<div id="large-reference"><h3>Reference</h3>
<p class="ref-row">Orbit <select id="orbit-selector-large" aria-label="Orbit selector (large screen)">{orbit_options}</select></p>
<p class="ref-row">Ephemeris: <span id="large-ephemeris">{ephemeris_label}</span> ({html.escape(str(scene.get('orbit_kind', '')))})</p>
<p class="ref-row">Time: <span id="large-time">{initial_time_esc}</span></p>
<p class="ref-row">Regime: <span id="large-regime">{regime_esc}</span></p>
<p class="ref-row">MLT: <span id="large-mlt">{_initial_mlt}</span> · r_re: <span id="large-r-re">{_initial_r_re}</span> R_E · Alt: <span id="large-alt-km">{_initial_alt_km}</span> km</p>
<p class="ref-row">GSM (R_E): <span id="large-gsm">{_large_gsm}</span></p>
<p class="ref-row">Velocity: <span id="large-velocity">—</span></p>
<p class="ref-row">Local: n <span id="large-local-n">{_large_local_n}</span> cm^-3 · v <span id="large-local-v">{_large_local_v}</span> km/s · Bz <span id="large-local-bz">{_large_local_bz}</span> nT · P_dyn <span id="large-local-pdyn">{pdisp_esc}</span> nPa · R_mp <span id="large-rmp">{rmdisp_esc}</span> R_E</p>
<p class="ref-row">Drivers (L1): n {_drv.get('n_cm3', '—')} cm^-3 · v {_drv.get('v_kms', '—')} km/s · Bx {_drv.get('bx', '—')} nT · By {_drv.get('by', '—')} nT · Bz {_drv.get('bz', '—')} nT</p>
<p class="ref-row">Window: <span id="large-window">{scene.get('window_min', '—')} min</span> · Scale: <span id="large-scale">{_large_scale_txt}</span></p>
<p class="ref-row">Dst: <span id="large-dst">{dtdisp_esc}</span> nT · Bz (GSM): <span id="large-bz">{bzdisp_esc}</span> nT</p>
<div id="large-scale-bar" title="Scale bar: 10 R_E"><span style="display:inline-block;width:100px;border-bottom:2px solid #8fd7ff;border-left:1px solid #8fd7ff;border-right:1px solid #8fd7ff"></span> 10 R_E</div>
<p class="ref-row">GSM: +X Sun, +Y Dusk, +Z North · Earth centre origin · Empirical model (not MHD).</p>
</div>
</section>
<section id="panel-satellite" data-panel="satellite" class="tab-panel" role="tabpanel" aria-label="Satellite card">
<div id="satellite-grid">
<div class="card"><h3>Spacecraft — editable inputs</h3>
<p><label>Preset <select id="satellite-preset" aria-label="Satellite preset">{sat_preset_options}</select></label></p>
<label>Mass <b>m</b> (kg) <input id="sat-mass" type="number" step="0.1" min="0.001" value="1500"></label>
<label>Body length L (m) <input id="sat-length" type="number" step="0.1" min="0.001" value="2.5"></label>
<label>Body width W (m) <input id="sat-width" type="number" step="0.1" min="0.001" value="2.5"></label>
<label>Body height H (m) <input id="sat-height" type="number" step="0.1" min="0.001" value="2.0"></label>
<label>Solar panel count <input id="sat-panel-count" type="number" step="1" min="0" value="2"></label>
<label>Panel area per panel (m<sup>2</sup>) <input id="sat-panel-area" type="number" step="0.1" min="0" value="20"></label>
<label>Panel angle vs flow (deg) <input id="sat-panel-angle" type="number" step="1" min="0" max="180" value="30"></label>
<label>Reflectivity C<sub>R</sub> (default 1.2–1.5) <input id="sat-cr" type="number" step="0.01" min="0.5" max="2" value="1.35"></label>
<label>Flow pressure P (N/m<sup>2</sup>) <input id="sat-pressure" type="number" step="0.1" min="0" value="1.0"></label>
</div>
<div class="card"><h3>A<sub>eff</sub> mode &amp; orientation</h3>
<label>Mode <select id="sat-mode" aria-label="A_eff mode"><option value="min">Min</option><option value="max">Max (upper estimate)</option><option value="random">Random orientation</option><option value="given" selected>Given angles α, β</option></select></label>
<label>α — azimuth from +X (deg) <input id="sat-alpha" type="number" step="1" min="0" max="360" value="0"></label>
<label>β — elevation above X–Y plane (deg) <input id="sat-beta" type="number" step="1" min="-90" max="90" value="0"></label>
<p class="metric">Projection per face: A·max(0, n·u), n = face normal, u = flow unit vector.</p>
<p class="metric">Random orientation: A_surf/4 (Cauchy mean projected area; approximation, panels counted once, one-sided).</p>
<button id="sat-compute" type="button">Compute A<sub>eff</sub></button>
<p id="sat-note">—</p>
</div>
<div class="card" id="satellite-results"><h3>Results</h3>
<p class="metric">A<sub>eff</sub> = <b id="sat-aeff">—</b> m<sup>2</sup></p>
<p class="metric">A<sub>eff</sub> / m = <b id="sat-aeff-per-kg">—</b> m<sup>2</sup>/kg</p>
<p class="metric">a = (P·C<sub>R</sub>·A<sub>eff</sub>) / m = <b id="sat-accel">—</b> m/s<sup>2</sup></p>
<p class="metric">Body A<sub>eff</sub> = <b id="sat-body-aeff">—</b> m<sup>2</sup> · Panels = <b id="sat-panel-aeff">—</b> m<sup>2</sup></p>
<p class="metric">Flow u = (<b id="sat-flow">—</b>)</p>
<div id="sat-face-list"></div>
</div>
<div class="card"><h3>Interactive scheme / 3D (SVG)</h3>
<p>Spacecraft (L×W×H) with flow vector; irradiated faces highlighted (max(0, n·u) &gt; 0).</p>
<svg id="satellite-scheme" viewBox="0 0 400 300" role="img" aria-label="Spacecraft scheme with flow vector and irradiated faces">
<defs><marker id="sat-arrow" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 Z" fill="#4fc3f7"/></marker></defs>
<rect x="110" y="70" width="60" height="20" fill="#ffd166" opacity="0.8" stroke="#ffd166"/><rect x="230" y="70" width="60" height="20" fill="#ffd166" opacity="0.8" stroke="#ffd166"/><text x="200" y="60" fill="#ffd166" text-anchor="middle">solar panels</text>
<rect x="150" y="110" width="100" height="80" fill="#16263a" stroke="#4fc3f7" stroke-width="2"/>
<rect id="sat-face-x" x="150" y="110" width="100" height="80" fill="#ff8c1a" opacity="0.35" style="display:none"/>
<text x="200" y="150" fill="#d8e6f5" text-anchor="middle">spacecraft</text>
<text x="200" y="168" fill="#8fd7ff" text-anchor="middle" id="sat-body-dims">2.5 × 2.5 × 2.0 m</text>
<line id="sat-flow-line" x1="40" y1="250" x2="320" y2="250" stroke="#4fc3f7" stroke-width="3" marker-end="url(#sat-arrow)"/>
<text x="40" y="275" fill="#4fc3f7">flow vector u (pressure P)</text>
</svg>
<p id="sat-irradiated">Irradiated faces: —</p>
</div>
<div class="card"><h3>Methodology note</h3>
<p>SRP (solar radiation pressure) uses the same form a = P·C<sub>R</sub>·A<sub>eff</sub>/m, with P the photon pressure (~4.5×10<sup>−6</sup> N/m<sup>2</sup> at 1 AU). Solar-wind pressure here is the momentum flux of the proton flow (P in N/m<sup>2</sup>, typically ~1 N/m<sup>2</sup>); it is <em>not</em> photon pressure. Residual-atmosphere drag instead uses a = ½ρv<sup>2</sup>C<sub>D</sub>A/m with density ρ and speed v — a different regime (LEO) and not interchangeable with SRP / solar-wind pressure. C<sub>R</sub> ≈ 1.2–1.5 lumps reflectivity / absorption; A<sub>eff</sub> is the projected, irradiated area only.</p>
</div>
</div>
</section>
<footer>L1 measurement point -> GSM calculation. Empirical model (IGRF n&lt;=4, Shue/Fairfield), not MHD. GSM: +X Sun, +Y Dusk, +Z North. Drivers from L1 (NOAA SWPC RTSW); boundaries/regimes computed in GSM relative to Earth centre.</footer>
<script type="application/json" id="scene-data">{scene_json}</script>
<script>
let scene=JSON.parse(document.getElementById('scene-data').textContent);
let orb=scene.orbit||[];
let idx=parseInt(document.getElementById('scrub').value,10), timer=null, sliceMode='xz';
async function rebuildSlice(mode){{ if(mode==='3d'){{ document.getElementById('slice2d').style.display='none'; return; }}
 document.getElementById('slice2d').style.display='';
 if(window.__threejsSliceRenderer){{ try{{ window.__threejsSliceRenderer.dispose(); }}catch(e){{}} }} window.__threejsSliceRenderer=null;
 try{{ const r=await fetch('/api/cross-section?plane='+encodeURIComponent(mode)+'&orbit='+encodeURIComponent(JSON.stringify(scene.orbit||[]))); if(!r.ok) throw new Error('HTTP '+r.status); const d=await r.json();
 if(!d.threejs) return; window.__threejsSlicePayload=d.threejs;
 var wrap=document.getElementById('slice2d'); wrap.innerHTML='';
 var inner=document.createElement('div'); inner.id='slice3d-wrap'; inner.className='slice3d-wrap';
 inner.style.cssText='width:100%;height:100%;min-height:300px;position:relative'; wrap.appendChild(inner);
 var rb=document.createElement('button'); rb.id='reset-slice-view'; rb.type='button'; rb.title='Reset view';
 rb.style.cssText='position:absolute;top:8px;right:8px;z-index:10'; rb.textContent='Reset view'; inner.appendChild(rb);
 var scr=document.createElement('script'); scr.type='application/json'; scr.id='slice3d-data'; scr.textContent=JSON.stringify(d.threejs); wrap.appendChild(scr);
 var src=document.createElement('script'); src.src='/static/three.min.js';
 src.onload=function(){{ var s=document.createElement('script'); s.textContent=window.__threejsSliceScript||''; wrap.appendChild(s); if(window.threejsSliceUpdateNow) threejsSliceUpdateNow(idx); }};
 wrap.appendChild(src);
 }}catch(e){{ console.error('slice refetch failed',e); }} }}
async function setPlane(mode){{ sliceMode=mode; const sel=document.getElementById('plane-selector'); if(sel) sel.value=mode;
 const sceneWrap=document.getElementById('scene-wrap'); if(sceneWrap) sceneWrap.style.display='';
 if(mode==='3d'){{ document.getElementById('slice2d').style.display='none'; return; }}
 await rebuildSlice(mode); renderOrbitPoints2D(); bindOrbitPoints2D(); update(idx); }}
function fmtTime(iso){{try{{const d=new Date(iso); return String(d.getUTCHours()).padStart(2,'0')+':'+String(d.getUTCMinutes()).padStart(2,'0')+':'+String(d.getUTCSeconds()).padStart(2,'0')+' UTC';}}catch(e){{return iso;}}}}
function gd(){{return document.getElementById('threejs-wrap');}}
let localView='local';
function setLocalView(mode){{ localView=mode; const lb=document.getElementById('local-block'); const l1=document.getElementById('l1-view'); if(lb) lb.style.display=mode==='l1'?'':'none'; if(l1) l1.style.display=mode==='l1'?'':'none'; const lbl=document.getElementById('local-view-label'); if(lbl) lbl.textContent=mode==='l1'?'L1 SOURCE':'LOCAL / AT NOW'; }}
function renderLocal(p){{ if(!p) return; const D=(scene&&scene.drivers)||{{}}; const num=v=>(v===null||v===undefined||v==='')?null:Number(v); const n=(()=>{{let v=num(p.local_n_cm3); if(v===null||!Number.isFinite(v)) v=num(D.n_cm3); return (v!==null&&Number.isFinite(v))?v:null;}})(); const v=(()=>{{let vv=num(p.local_v_kms); if(vv===null||!Number.isFinite(vv)) vv=num(D.v_kms); return (vv!==null&&Number.isFinite(vv))?vv:null;}})(); const pd=(()=>{{let vv=num(p.local_p_dyn_npa); if(vv===null||!Number.isFinite(vv)) vv=num(scene.p_dyn_npa); if((vv===null||!Number.isFinite(vv))&&n!==null&&v!==null) vv=1.6726e-6*n*v*v; return (vv!==null&&Number.isFinite(vv))?vv:null;}})(); const bz=(()=>{{let vv=num(p.local_bz_nt); if(vv===null||!Number.isFinite(vv)) vv=num(D.bz); if(vv===null||!Number.isFinite(vv)) vv=num(scene.bz_gsm_nt); return (vv!==null&&Number.isFinite(vv))?vv:null;}})(); const lag=(()=>{{let vv=num(p.lag_min); if(vv!==null&&Number.isFinite(vv)) return vv; if(v!==null&&Number.isFinite(v)&&v>0&&p.gsm_re&&p.gsm_re.length>=1) return (235-Number(p.gsm_re[0]))*6378.135/v; return null;}})(); const src=p.source_tag||(p.regime==='magnetosphere'||p.regime==='inside_earth'?'shielded_magnetosphere':(p.regime==='magnetotail_or_sheath'?'sheath_attenuated':'advected_L1')); const reg=p.regime||''; const set=(id,v)=>{{const el=document.getElementById(id); if(el) el.textContent=(v===null||v===undefined||v==='')?'— (shielded / n/a)':String(v);}}; set('h-local-regime',reg); set('h-local-n',n); set('h-local-v',v); set('h-local-pdyn',pd); set('h-local-bz',bz); set('h-local-lag',lag); set('h-local-source',src); set('h-local-note',p.condition_note); const set2=(id,v,unit)=>{{const el=document.getElementById(id); if(el) el.textContent=(v===null||v===undefined||v==='')?'— (shielded / n/a)':String(v)+(unit||'');}}; set2('lp-regime',reg); set2('lp-source',src); set2('lp-lag',lag,' min'); set2('lp-n',n,' cm^-3'); set2('lp-v',v,' km/s'); set2('lp-pdyn',pd,' nPa'); set2('lp-bz',bz,' nT'); set('lp-note',p.condition_note); const hi=(reg==='magnetosphere'||reg==='magnetotail_or_sheath'); const lb=document.getElementById('local-block'), lp=document.getElementById('local-panel'); if(lb) lb.classList.toggle('highlight',hi); if(lp) lp.classList.toggle('highlight',hi); }}
function renderOrbitPoints2D(){{ /* Three.js slice raycast picking */ }}
function bindOrbitPoints2D(){{ /* Three.js slice raycast picking */ }}
function findTrace(name){{
    const payload=window.__threejsPayload; if(!payload||!payload.data) return -1; return payload.data.findIndex(t=>t.name===name);}}
function update(i){{ if(!orb.length || !Number.isInteger(i)) return;
 const idx0=Math.max(0,Math.min(orb.length-1,i));
 const p=orb[idx0]; if(!p || !p.gsm_re) return; idx=idx0;
 document.getElementById('scrub').value=idx;
 // Only overwrite panel fields with a real (finite) value; an empty/undefined
 // alt_re/mlt/mlt_h must never blank a previously shown REGIME/MLT/ALT.
 // Derive missing values from gsm_re so bottom fields are never left as dashes
 // when /api/scene omits r_re/alt_re/mlt (fixtures / legacy entries).
 let _gsm=p.gsm_re||null;
 let _rRe=(p.r_re!==undefined && p.r_re!==null && p.r_re!=='') ? Number(p.r_re) : null;
 if((_rRe===null || !Number.isFinite(_rRe)) && _gsm && _gsm.length>=3) _rRe=Math.hypot(Number(_gsm[0]), Number(_gsm[1]), Number(_gsm[2]));
 let _mltVal=(p.mlt!==undefined && p.mlt!==null && p.mlt!=='') ? p.mlt
   : ((p.mlt_h!==undefined && p.mlt_h!==null && p.mlt_h!=='') ? p.mlt_h : null);
 if((_mltVal===null || !Number.isFinite(Number(_mltVal))) && _gsm && _gsm.length>=2) _mltVal=(12 - (Math.atan2(Number(_gsm[1]), Number(_gsm[0])) * 180/Math.PI / 15)) % 24;
 if(_mltVal!==null && Number.isFinite(Number(_mltVal))) document.getElementById('mlt').textContent=((Number(_mltVal)%24+24)%24).toFixed(2)+' h';
 if(p.regime) document.getElementById('regime').textContent=p.regime; renderLocal(p);
 if(_rRe!==null && Number.isFinite(_rRe)) document.getElementById('r-re').textContent=_rRe.toFixed(4);
 const _altKm=(p.alt_km!==undefined && p.alt_km!==null && p.alt_km!=='') ? Number(p.alt_km) : null;
 const _altRe=(p.alt_re!==undefined && p.alt_re!==null && p.alt_re!=='') ? Number(p.alt_re)
   : (_rRe!==null && Number.isFinite(_rRe) ? _rRe-1.0 : null);
 if(_altKm!==null && Number.isFinite(_altKm)) document.getElementById('alt-km').textContent=Math.round(_altKm);
 else if(_altRe!==null && Number.isFinite(_altRe)) document.getElementById('alt-km').textContent=Math.round(_altRe*6378.135);
 if(p.velocity_gsm_kms){{const vEl=document.getElementById('velocity-vector'); if(vEl) vEl.textContent='v = '+p.velocity_gsm_kms.map(Number).join(', ')+' km/s';}}
 if(p.time){{document.getElementById('current-time-regime').textContent=fmtTime(p.time)+' · '+p.regime; const tl=document.getElementById('timeline-label'); if(tl&&orb.length>1){{const hrs=(new Date(p.time)-new Date(orb[0].time))/3600000; tl.textContent=(hrs>=24?('T+'+Math.round(hrs/24)+'d '+Math.round(hrs%24)+'h'):('T+'+Math.round(hrs)+'h'));}}}}
 if(window.threejsUpdateNow) threejsUpdateNow(idx0);
 if(window.threejsSliceUpdateNow) threejsSliceUpdateNow(idx0);
 if(window.threejsSliceUpdateNow_large_xz) threejsSliceUpdateNow_large_xz(idx0);
 if(window.threejsSliceUpdateNow_large_xy) threejsSliceUpdateNow_large_xy(idx0);
 if(window.threejsSliceUpdateNow_large_yz) threejsSliceUpdateNow_large_yz(idx0);
 renderLargeReference(p);
}}
document.getElementById('plane-selector').addEventListener('change',e=>setPlane(e.target.value));
renderOrbitPoints2D(); bindOrbitPoints2D();
function bindThreejsOrbit(){{ /* Three.js raycast picking is bound inside build_threejs_html */ }}
bindThreejsOrbit();
(function(){{ var b2b=document.getElementById('reset-slice-view'); function _rs(){{ if(window.resetSliceView) window.resetSliceView(); else if(window.threejsResetSliceView) window.threejsResetSliceView(); }} if(b2b && !b2b.dataset.bound){{ b2b.dataset.bound='1'; b2b.addEventListener('click', _rs); }} }})();
document.getElementById('view-l1').addEventListener('click',()=>setLocalView('l1'));
document.getElementById('view-local').addEventListener('click',()=>setLocalView('local'));
let playing=false;
function playTimeline(){{ if(timer||!orb.length) return; playing=true; document.getElementById('play').textContent='Play'; timer=setInterval(()=>update(idx+1>=orb.length?0:idx+1),500); }}
function pauseTimeline(){{ playing=false; clearInterval(timer); timer=null; }}
document.getElementById('scrub').addEventListener('input',e=>update(parseInt(e.target.value,10)));
document.getElementById('play').addEventListener('click',playTimeline);
document.getElementById('pause').addEventListener('click',pauseTimeline);
document.querySelectorAll('[data-layer]').forEach(cb=>cb.addEventListener('change',()=>{{
 window.__layerState=window.__layerState||{{}}; window.__layerState[cb.dataset.layer]=cb.checked; if(window.threejsSetLayer) threejsSetLayer(cb.dataset.layer, cb.checked); if(window.threejsSetSliceLayer) threejsSetSliceLayer(cb.dataset.layer, cb.checked);
 if(window.threejsSetSliceLayer_large_xz) threejsSetSliceLayer_large_xz(cb.dataset.layer, cb.checked);
 if(window.threejsSetSliceLayer_large_xy) threejsSetSliceLayer_large_xy(cb.dataset.layer, cb.checked);
 if(window.threejsSetSliceLayer_large_yz) threejsSetSliceLayer_large_yz(cb.dataset.layer, cb.checked);}}));
const LONG_ORBITS=['lunar_transfer','libration_transfer','halo','l1_transfer','l1_halo','l2_halo','eml1_halo'];
function syncControlsFromResponse(d){{const preset=d.tle_preset||'vanguard'; const kind=d.orbit_kind||(preset==='lunar_transfer'?'lunar_transfer':'tle');
 const isLong=LONG_ORBITS.includes(kind)||LONG_ORBITS.includes(preset);
 const osel=document.getElementById('orbit-selector'); if(osel && [...osel.options].some(o=>o.value===preset)) osel.value=preset;
 const wsel=document.getElementById('window-selector');
 if(wsel && d.window_min!==undefined && d.window_min!==null){{ const want=String(isLong && [24,72,120].includes(Number(d.window_min)) ? Number(d.window_min)*60 : d.window_min);
   const opts=[...wsel.options]; const idx=opts.findIndex(o=>o.value===want && ((isLong && o.dataset.kind==='lunar') || (!isLong && o.dataset.kind==='tle')));
   if(idx>=0) wsel.selectedIndex=idx; }}
 const sc=document.getElementById('scale-switch'); if(sc) sc.value=d.scale||((preset==='halo'||preset==='libration_transfer'||preset==='l1_halo'||preset==='l1_transfer'||preset==='l2_halo'||kind==='halo'||kind==='libration_transfer'||kind==='l1_transfer'||kind==='l2_halo')?'l1':(preset==='eml1_halo'||kind==='eml1_halo'||kind==='lunar_transfer')?'lunar':'auto');
 const tc=document.getElementById('tle-control'); if(tc) tc.disabled=isLong;
 const los=document.getElementById('orbit-selector-large'); if(los && [...los.options].some(o=>o.value===preset)) los.value=preset;
 const eo=document.getElementById('ephemeris-option'); if(eo) eo.textContent=d.ephemeris_label||preset||'TLE';}}
async function rebuildFigure(params){{try{{const fr=await fetch('/api/figure?' +params); if(!fr.ok) throw new Error('HTTP '+fr.status); const f=await fr.json();
 const wrap=document.getElementById('scene-wrap'); if(!wrap) return;
 // Supersede any previous animate() loop, then dispose the old renderer/controls.
 window.__threejsGeneration=(window.__threejsGeneration||0)+1;
 if(window.__threejsOrbitControls && window.__threejsOrbitControls.dispose){{ try{{ window.__threejsOrbitControls.dispose(); }}catch(e){{}} }}
 if(window.__threejsRenderer){{ try{{ window.__threejsRenderer.dispose(); }}catch(e){{}} }}
 window.__threejsRenderer=null; window.__threejsOrbitControls=null; window.__threejsScene=null; window.__threejsCamera=null; window.__threejsGroups=null;
   // Dispose alone leaves the old <canvas> in the DOM; remove every canvas
   // in #scene-wrap so re-running the scripts cannot append a second one.
   wrap.querySelectorAll('canvas').forEach(function(c){{ c.remove(); }});
 if(f.threejs){{ window.__threejsPayload=f.threejs; }}
 if(f.figure_html){{   // innerHTML-inserted script elements never execute; replace the fragment,
   // then re-append every script via appendChild (which executes them in
   // order) so the new Three.js scene rebuilds from the new /api/figure payload.
   var scripts=wrap.querySelectorAll('script');
   var toRun=[];
   scripts.forEach(function(s){{ var ns=document.createElement('script');
     if(s.getAttribute('src')) ns.setAttribute('src', s.getAttribute('src'));
     if(s.getAttribute('type')) ns.setAttribute('type', s.getAttribute('type'));
     if(s.textContent) ns.textContent=s.textContent;
     if(s.getAttribute('id')) ns.setAttribute('id', s.getAttribute('id'));
     toRun.push(ns); }});
   scripts.forEach(function(s){{ s.remove(); }});
   toRun.forEach(function(ns){{ wrap.appendChild(ns); }});
 }}
}}catch(e){{console.error('figure refetch failed',e);}}}}
async function refetch(params){{try{{const resp=await fetch('/api/scene?' +params); if(!resp.ok) throw new Error('HTTP '+resp.status); const d=await resp.json();
 scene=d; orb=d.orbit||[]; idx=0;
 document.getElementById('scene-data').textContent=JSON.stringify(d);
 document.getElementById('badge').textContent=d.live?'LIVE':'FALLBACK';
 document.getElementById('ephemeris-option').textContent=d.ephemeris_label||d.tle_preset||'TLE';
 document.getElementById('m-pdyn').textContent=Number(d.p_dyn_npa).toFixed(2); document.getElementById('m-rmp').textContent=Number(d.r_mp_re).toFixed(1);
 document.getElementById('m-bz').textContent=(Number(d.bz_gsm_nt)>=0?'+':'')+Number(d.bz_gsm_nt).toFixed(1); document.getElementById('m-dst').textContent=Number(d.dst_nt||0).toFixed(1);
 document.querySelectorAll('.metric').forEach(el=>el.removeAttribute('title'));
 document.getElementById('m-time').textContent=fmtTime(d.timestamp_utc);
 const scrub=document.getElementById('scrub'); scrub.max=Math.max(orb.length-1,0); scrub.value=0;
 if(timer){{clearInterval(timer); timer=null; playing=false;}}
 syncControlsFromResponse(d); await rebuildFigure(params); await rebuildSlice(sliceMode); bindThreejsOrbit(); renderOrbitPoints2D(); bindOrbitPoints2D(); update(0);}}catch(e){{console.error('refetch failed',e); const st=document.getElementById('status'); if(st) st.textContent='Error: '+e.message;}}}}
document.getElementById('btn-refresh').addEventListener('click',()=>refetch(currentParams()));
function currentParams(){{const sel=document.getElementById('orbit-selector'); const preset=sel?sel.value:(scene.tle_preset||'vanguard');
 const wsel=document.getElementById('window-selector'); let w=wsel?wsel.value:String(scene.window_min||30);
 if(LONG_ORBITS.includes(preset) && !['1440','4320','7200'].includes(w)) w='1440';
 if(!LONG_ORBITS.includes(preset) && ['1440','4320','7200'].includes(w)) w='30';
 const sc=document.getElementById('scale-switch'); const sa=document.getElementById('show_all_orbits'); const q='orbit='+encodeURIComponent(preset)+'&tle_preset='+encodeURIComponent(preset)+'&window_minutes='+encodeURIComponent(w); return (sc? q+'&scale='+encodeURIComponent(sc.value) : q) + (sa&&sa.checked?'&show_all_orbits=true':'');}}
function syncWindowForOrbit(){{const sel=document.getElementById('orbit-selector'); const preset=sel?sel.value:(scene.tle_preset||'vanguard');
 const wsel=document.getElementById('window-selector');
 if(LONG_ORBITS.includes(preset)){{ if(wsel && !['1440','4320','7200'].includes(wsel.value)) wsel.value='1440'; }}
 else {{ if(wsel && ['1440','4320','7200'].includes(wsel.value)) wsel.value='30'; }}
 const scale=document.getElementById('scale-switch'); if(scale) scale.value=(preset==='halo'||preset==='libration_transfer'||preset==='l1_halo'||preset==='l1_transfer'||preset==='l2_halo')?'l1':preset==='eml1_halo'?'lunar':preset==='lunar_transfer'?'lunar':'auto';}}
document.getElementById('orbit-selector').addEventListener('change',()=>{{syncWindowForOrbit(); refetch(currentParams());}});
document.getElementById('window-selector').addEventListener('change',()=>refetch(currentParams()));
document.getElementById('scale-switch').addEventListener('change',async e=>{{const mode=e.target.value;
 // Reload /api/scene + /api/figure (refetch -> rebuildFigure, disposing
 // the old renderer) with the new scale, then re-range the rebuilt scene.
 await refetch(currentParams());
 const _presetX=(window.__threejsPayload&&window.__threejsPayload.x_range)||scene.x_range_re||[-25,25], _presetY=(window.__threejsPayload&&window.__threejsPayload.yz_range)||scene.yz_range_re||[-25,25];
 let rng=mode==='l1'?[[-280,280],[-65,65]]:mode==='lunar'?[[-75,25],[-65,65]]:mode==='near'||mode==='leo'?[[-20,20],[-20,20]]:[_presetX,_presetY];
 if(mode==='l1'){{ rng[0]=[Math.min(rng[0][0],_presetX[0]), Math.max(rng[0][1],_presetX[1])]; rng[1]=[Math.min(rng[1][0],_presetY[0]), Math.max(rng[1][1],_presetY[1])]; }}
 // All scales: widen base to orbit extent +45 (never shrink) so L1 +235 is never clipped
 if(orb.length){{ const xs=orb.map(p=>p.gsm_re[0]), ys=orb.map(p=>p.gsm_re[1]).concat(orb.map(p=>p.gsm_re[2])); if(Math.min(...xs)<rng[0][0]) rng[0][0]=Math.min(...xs)-45; if(Math.max(...xs)>rng[0][1]) rng[0][1]=Math.max(...xs)+45; if(Math.min(...ys)<rng[1][0]) rng[1][0]=Math.min(...ys)-45; if(Math.max(...ys)>rng[1][1]) rng[1][1]=Math.max(...ys)+45; }}
 if(window.setThreejsRange) setThreejsRange(rng[0], rng[1]);}});
function resizePlot(){{ // Single renderer only: resize the live renderer in place, never re-init. Update camera aspect so crossing @media (max-width: 900px) does not leave a stale second view.
   const wrap=document.getElementById('threejs-wrap'); if(wrap && window.__threejsRenderer){{ const w=wrap.clientWidth||0, h=wrap.clientHeight||0; if(w && h){{ window.__threejsRenderer.setSize(w,h); if(window.__threejsCamera){{ window.__threejsCamera.aspect=w/h; window.__threejsCamera.updateProjectionMatrix(); }} }} }}
   const swrap=document.getElementById('slice3d-wrap'); if(swrap && window.__threejsSliceRenderer){{ const w2=swrap.clientWidth||0, h2=swrap.clientHeight||0; if(w2 && h2) window.__threejsSliceRenderer.setSize(w2,h2); }}
 [["slice3d-wrap-large-xz","__threejsSliceRenderer_large_xz"],["slice3d-wrap-large-xy","__threejsSliceRenderer_large_xy"],["slice3d-wrap-large-yz","__threejsSliceRenderer_large_yz"]].forEach(function(pair){{ var w=document.getElementById(pair[0]); var r=window[pair[1]]; if(w && r){{ var ww=w.clientWidth||0, hh=w.clientHeight||0; if(ww && hh) r.setSize(ww,hh); }} }}); }} window.addEventListener('resize',resizePlot); window.addEventListener('orientationchange',resizePlot); if(window.matchMedia) try{{ window.matchMedia('(max-width: 900px)').addEventListener('change',resizePlot); }}catch(e){{}} const layersDetails=document.getElementById('layers-details'); if(layersDetails && window.matchMedia('(min-width: 901px)').matches) layersDetails.open=true;
window.__layerState={{}}; document.querySelectorAll('[data-layer]').forEach(cb=>{{ window.__layerState[cb.dataset.layer]=cb.checked; }}); if(window.__applyThreejsLayers) __applyThreejsLayers();
update(idx);

function renderLargeReference(p){{
  if(!p) return; var set=function(id,v){{ var el=document.getElementById(id); if(el) el.textContent=(v===null||v===undefined||v==='')?'—':String(v); }};
  set('large-time', p.time ? fmtTime(p.time) : ''); set('large-regime', p.regime||'');
  set('large-mlt', (p.mlt!==undefined&&p.mlt!==null)?Number(p.mlt).toFixed(2)+' h':(p.mlt_h!==undefined&&p.mlt_h!==null)?Number(p.mlt_h).toFixed(2)+' h':'—');
  set('large-r-re', (p.r_re!==undefined&&p.r_re!==null)?Number(p.r_re).toFixed(4):(p.gsm_re?Math.hypot(p.gsm_re[0],p.gsm_re[1],p.gsm_re[2]).toFixed(4):'—'));
  set('large-alt-km', (p.alt_km!==undefined&&p.alt_km!==null)?Math.round(Number(p.alt_km)):(p.alt_re!==undefined&&p.alt_re!==null)?Math.round(Number(p.alt_re)*6378.135):'—');
  set('large-gsm', p.gsm_re ? p.gsm_re.map(Number).join(', ') : '—');
  set('large-velocity', p.velocity_gsm_kms ? p.velocity_gsm_kms.map(Number).join(', ')+' km/s' : '—');
  var D=(scene&&scene.drivers)||{{}};
  set('large-local-n', (p.local_n_cm3!==undefined&&p.local_n_cm3!==null)?p.local_n_cm3:(D.n_cm3!==undefined?D.n_cm3:'—'));
  set('large-local-v', (p.local_v_kms!==undefined&&p.local_v_kms!==null)?p.local_v_kms:(D.v_kms!==undefined?D.v_kms:'—'));
  set('large-local-bz', (p.local_bz_nt!==undefined&&p.local_bz_nt!==null)?p.local_bz_nt:(D.bz!==undefined?D.bz:'—'));
  set('large-local-pdyn', (p.local_p_dyn_npa!==undefined&&p.local_p_dyn_npa!==null)?p.local_p_dyn_npa:(scene.p_dyn_npa!==undefined?scene.p_dyn_npa:'—'));
  set('large-rmp', scene.r_mp_re!==undefined?scene.r_mp_re:'—');
  set('large-window', scene.window_min!==undefined?scene.window_min:'—');
  set('large-dst', scene.dst_nt!==undefined?scene.dst_nt:'—');
  set('large-bz', scene.bz_gsm_nt!==undefined?scene.bz_gsm_nt:'—');
}}
function updateSatelliteCard(){{ var q=new URLSearchParams({{mass_kg:document.getElementById('sat-mass').value,length_m:document.getElementById('sat-length').value,width_m:document.getElementById('sat-width').value,height_m:document.getElementById('sat-height').value,panel_count:document.getElementById('sat-panel-count').value,panel_area_m2:document.getElementById('sat-panel-area').value,panel_angle_deg:document.getElementById('sat-panel-angle').value,cr:document.getElementById('sat-cr').value,pressure_n_per_m2:document.getElementById('sat-pressure').value,mode:document.getElementById('sat-mode').value,alpha_deg:document.getElementById('sat-alpha').value,beta_deg:document.getElementById('sat-beta').value}}); fetch('/api/satellite-card?'+q).then(function(r){{return r.json();}}).then(function(d){{ if(d.detail){{document.getElementById('sat-note').textContent='Error: '+d.detail; return;}} var set=function(id,v){{var el=document.getElementById(id); if(el) el.textContent=String(v);}}; set('sat-aeff',Number(d.a_eff_m2).toFixed(4)); set('sat-aeff-per-kg',Number(d.a_eff_per_kg_m2_per_kg).toFixed(6)); set('sat-accel',Number(d.acceleration_m_s2).toExponential(4)); set('sat-body-aeff',Number(d.body_a_eff_m2).toFixed(4)); set('sat-panel-aeff',Number(d.panel_a_eff_m2).toFixed(4)); set('sat-flow',d.flow_unit.map(function(x){{return Number(x).toFixed(3);}}).join(', ')); set('sat-note',d.note||''); var irr=(d.faces||[]).filter(function(f){{return f.irradiated;}}).map(function(f){{return f.name+' ('+Number(f.projection_m2).toFixed(3)+' m²)';}}); set('sat-irradiated','Irradiated faces: '+(irr.length?irr.join(', '):'none (random / extremal mode)')); var fx=document.getElementById('sat-face-x'); if(fx) fx.style.display=(d.faces||[]).some(function(f){{return f.irradiated;}}) ? 'block' : 'none'; var bd=document.getElementById('sat-body-dims'); if(bd) bd.textContent=d.length_m+' × '+d.width_m+' × '+d.height_m+' m'; var fl=document.getElementById('sat-face-list'); if(fl) fl.innerHTML=(d.faces||[]).map(function(f){{return '<p class="metric">'+f.name+': '+Number(f.area_m2).toFixed(3)+' m² · proj '+Number(f.projection_m2).toFixed(3)+' m²'+(f.irradiated ? ' · irradiated' : '')+'</p>';}}).join(''); }}); }}
function applySatellitePreset(){{ var name=document.getElementById('satellite-preset').value; fetch('/api/satellite-card?preset='+encodeURIComponent(name)).then(function(r){{return r.json();}}).then(function(d){{ if(d.detail) return; var set=function(id,v){{var el=document.getElementById(id); if(el) el.value=v;}}; set('sat-mass',d.mass_kg); set('sat-length',d.length_m); set('sat-width',d.width_m); set('sat-height',d.height_m); set('sat-panel-count',d.panel_count); set('sat-panel-area',d.panel_area_m2); set('sat-panel-angle',d.panel_angle_deg); set('sat-cr',d.cr); set('sat-pressure',d.pressure_n_per_m2); set('sat-alpha',d.alpha_deg); set('sat-beta',d.beta_deg); updateSatelliteCard(); }}); }}
function switchTab(name){{
  document.querySelectorAll('#tab-nav [role="tab"]').forEach(function(b){{ b.setAttribute('aria-selected', String(b.dataset.tab===name)); }});
  document.querySelectorAll('.tab-panel').forEach(function(pn){{ pn.classList.toggle('active', pn.getAttribute('data-panel')===name); }});
  if(name==='large'){{ update(idx); resizePlot(); }}
  if(name==='satellite'){{ updateSatelliteCard(); }}
}}
document.querySelectorAll('#tab-nav [role="tab"]').forEach(function(b){{ b.addEventListener('click', function(){{ switchTab(b.dataset.tab); }}); }});
var satPresetEl=document.getElementById('satellite-preset'); if(satPresetEl) satPresetEl.addEventListener('change',applySatellitePreset);
var satComputeEl=document.getElementById('sat-compute'); if(satComputeEl) satComputeEl.addEventListener('click',updateSatelliteCard);
['sat-mass','sat-length','sat-width','sat-height','sat-panel-count','sat-panel-area','sat-panel-angle','sat-cr','sat-pressure','sat-alpha','sat-beta','sat-mode'].forEach(function(id){{var el=document.getElementById(id); if(el) el.addEventListener('change',updateSatelliteCard);}});
updateSatelliteCard();
var largeOrbitSel=document.getElementById('orbit-selector-large');
if(largeOrbitSel) largeOrbitSel.addEventListener('change', function(){{ var main=document.getElementById('orbit-selector'); if(main) main.value=largeOrbitSel.value; syncWindowForOrbit(); refetch(currentParams()); }});
(function initFromSearch(){{const q=new URLSearchParams(location.search); if(!q.has('orbit') && !q.has('tle_preset') && !q.has('window_minutes') && !q.has('window_min') && !q.has('window_hours') && !q.has('scale')) return;
 const preset=q.get('orbit')||q.get('tle_preset')||'vanguard'; let wm=q.get('window_minutes')||q.get('window_min'); if(q.get('window_hours')) wm=String(Number(q.get('window_hours'))*60);
 if(!wm) wm=LONG_ORBITS.includes(preset)?'1440':'30'; const sc=q.get('scale'); refetch('tle_preset='+encodeURIComponent(preset)+'&window_minutes='+encodeURIComponent(wm)+(sc?'&scale='+encodeURIComponent(sc):''));}})();
</script></body></html>"""
@app.get("/", response_class=HTMLResponse)
def index(tle_preset: str | None = Query(None), orbit: str | None = Query(None),
          window_minutes: int | None = Query(None), window_min: int | None = Query(None),
          window_hours: int | None = Query(None), scale: str | None = Query(None), show_all_orbits: bool = Query(False)):
    preset, wm, wh, _scale = _resolve_scene_params(tle_preset, orbit, window_minutes, window_min, window_hours, scale, show_all_orbits)
    return _cockpit_html(serialize_scene(build_scene(drivers_provider=fetch_drivers, orbit=preset, tle_preset=preset, window_min=wm, scale=_scale or "auto", show_all_orbits=bool(show_all_orbits))))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", "8003")))
