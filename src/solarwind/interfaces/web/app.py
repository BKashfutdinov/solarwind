"""Telemetry Cockpit — dark scientific dashboard.

FastAPI (uvicorn) serving Plotly 3D HTML. Backend: ``application.scene_builder``
(``infrastructure.viz.plot3d`` adds Plotly figures). Run: ``python -m solarwind.interfaces.web.app``
(or: ``uvicorn solarwind.interfaces.web.app:app --host 0.0.0.0 --port 8003``).
"""
import html, json, math, os
from datetime import datetime as _dt

from fastapi import FastAPI, Query, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from solarwind.application.scene_builder import build_scene, WINDOW_MINUTES, LUNAR_WINDOW_HOURS, LONG_KINDS, ORBIT_PRESETS, orbit_kind_for_preset, orbit_preset, supported_windows_min
from solarwind.domain.types import normalize_drivers
from solarwind.infrastructure.ingest.drivers import fetch_drivers
from solarwind.interfaces.web.schemas import serialize_scene
from solarwind.infrastructure.viz.plot3d import build_figure_html, _build_figure_from_scene
from solarwind.infrastructure.viz.cross_section import build_cross_section

app = FastAPI(title="Telemetry Cockpit", version="1.0")

@app.get("/health")
def health():
    return {"status": "ok"}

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
    """Fresh Plotly figure for the same parameters as /api/scene.

    Returns figure_html (build_figure_html) plus data/layout so refetch()
    can Plotly.react() the existing plot div instead of leaving the
    server-rendered figure from page load. Moon/orbit traces and the
    far (lunar) axis ranges come from build_figure_html(scene)."""
    serialized = _build_serialized_scene(n_lines, tle_preset, orbit, window_minutes, window_min, window_hours, orbit_kind, scale, show_all_orbits)
    fig = _build_figure_from_scene(serialized)
    payload = json.loads(fig.to_json())
    return {"figure_html": build_figure_html(serialized),
            "data": payload.get("data", []), "layout": payload.get("layout", {})}

def _fmt_timestamp_utc(ts):
    """ISO timestamp -> HH:MM:SS UTC (no microseconds)."""
    try:
        from datetime import datetime
        dt = _dt.fromisoformat(str(ts))
        return dt.strftime("%H:%M:%S") + " UTC"
    except Exception:
        return str(ts)

def _svg_path(points, scale=55, cx=450, cy=180, axis="z"):
    key = "z" if axis == "z" else "y"
    return " ".join(f"{cx + x*scale:.1f},{cy - v*scale:.1f}" for x, v in points)


@app.get("/api/cross-section")
def cross_section(plane: str = Query("xz"),
                  p_dyn: float | None = Query(None),
                  bz_nt: float | None = Query(None),
                  n_lines: int = Query(8, ge=1, le=32)):
    if plane not in ("xz", "xy", "yz"):
        raise HTTPException(status_code=422, detail="plane must be one of 'xz', 'xy', 'yz'")
    try:
        if p_dyn is None and bz_nt is None:
            return build_cross_section(plane, drivers=fetch_drivers(), n_lines=n_lines)
        return build_cross_section(plane, p_dyn=p_dyn, bz_nt=bz_nt, n_lines=n_lines)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

def _cockpit_html(scene):
    fig_html = build_figure_html(scene)
    sl_xz = scene.get("slice_xz", {}); sl_xy = scene.get("slice_xy", {}); sl_yz = scene.get("slice_yz", {})
    r_mp = scene.get("r_mp_re") or 10.0
    scale2d = 170.0 / max(2.2 * r_mp, 15.0)
    def pts(d, axis):
        return list(zip(d.get("x", []), d.get(axis, [])))
    def poly(d, axis, fill):
        return f'<polygon points="{_svg_path(pts(d, axis), scale=scale2d)}" fill="{fill}" stroke="none"/>'
    libration_marker = scene.get("libration_point_gsm")
    def libration_svg(axis):
        if not libration_marker: return ""
        return f'<circle cx="{450.0+libration_marker[0]*scale2d:.1f}" cy="{180.0-(libration_marker[2] if axis=="z" else libration_marker[1])*scale2d:.1f}" r="6" fill="none" stroke="#ffd166" stroke-width="2"/><text x="{450.0+libration_marker[0]*scale2d:.1f}" y="{170.0-(libration_marker[2] if axis=="z" else libration_marker[1])*scale2d:.1f}" fill="#ffd166">L1/L2 {libration_marker[0]:.1f} R_E</text><g id="magnetosphere-inset"><circle cx="80" cy="320" r="{10*scale2d:.1f}" fill="none" stroke="#2fd67e" stroke-dasharray="3 3"/><text x="80" y="340" fill="#2fd67e">Earth magnetosphere mini-inset</text></g>'
    def belt_circles(axis):
        out = []
        for r in (1.5, 2.5, 3.5, 4.5):
            cx, cy = 450.0, 180.0
            out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r*scale2d:.1f}" fill="none" stroke="#ffd166" stroke-width="1" stroke-dasharray="3 3"/>')
        return "".join(out)
    orb = scene.get("orbit", [])
    now_idx = 0
    for i, p in enumerate(orb):
        if p["time"] <= scene.get("timestamp_utc", ""):
            now_idx = i
    badge = "LIVE" if scene.get("live") else "FALLBACK"
    badge_cls = "live" if scene.get("live") else "fallback"
    scene_json = json.dumps(scene)
    now_p = orb[now_idx] if orb else {}
    initial_time = _fmt_timestamp_utc(now_p.get("time", scene.get("timestamp_utc", "")))
    ephemeris_label = html.escape(str(scene.get("ephemeris_label") or scene.get("tle_preset") or "TLE"))
    tle_disabled = " disabled" if scene.get("orbit_kind") in LONG_KINDS else ""
    tle_hint = '<span id="tle-hint">SGP4 not used for TLI</span>' if scene.get("orbit_kind") == "lunar_transfer" else ('<span id="tle-hint">Schematic/modelled — not SGP4/SPICE</span>' if scene.get("orbit_kind") in ("libration_transfer","halo","l1_transfer","l1_halo","l2_halo","eml1_halo") else "")
    def _esc(v):
        return html.escape(str(v))
    def _disp(v, fmt):
        try: return fmt % float(v)
        except Exception: return str(v)
    pdisp = _disp(scene.get("p_dyn_npa"), "%.2f"); rmdisp = _disp(scene.get("r_mp_re"), "%.1f")
    bzdisp = _disp(scene.get("bz_gsm_nt"), "%+.1f"); dtdisp = _disp(scene.get("dst_nt", 0), "%.1f")
    badge_esc = html.escape(badge); badge_cls_esc = html.escape(badge_cls); pdisp_esc = html.escape(pdisp); rmdisp_esc = html.escape(rmdisp); bzdisp_esc = html.escape(bzdisp); dtdisp_esc = html.escape(dtdisp)
    pdyn_esc = html.escape(str(scene.get("p_dyn_npa"))); rmp_esc = html.escape(str(scene.get("r_mp_re"))); bz_esc = html.escape(str(scene.get("bz_gsm_nt"))); dst_esc = html.escape(str(scene.get("dst_nt", 0))); time_esc = html.escape(_fmt_timestamp_utc(scene.get("timestamp_utc", ""))); initial_time_esc = html.escape(initial_time); regime_esc = html.escape(str(now_p.get("regime", "")))
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><meta name='viewport' content='width=device-width, initial-scale=1, viewport-fit=cover'><title>Telemetry Cockpit</title>
<style>
html,body{{height:100vh;margin:0;overflow:hidden;overflow-x:hidden}}
body{{background:#05070d;color:#d8e6f5;font-family:monospace}}
header{{display:flex;gap:12px;align-items:center;padding:5px 12px;border-bottom:1px solid #223;background:#0a1220;font-size:13px}}
.header-row-1,.header-row-2,.header-row-3{{display:flex;gap:12px;align-items:center}}
.badge{{padding:3px 8px;border-radius:4px;font-weight:bold}} .live{{background:#1d7a3a}} .fallback{{background:#8a5a00}}
.metric{{white-space:nowrap}} .metric b{{color:#8fd7ff}} #local-block.highlight,#local-panel.highlight{{outline:2px solid #ff8c1a;background:#2a1a00}} #local-block{{display:flex;gap:10px;align-items:center;padding:4px 12px;border-bottom:1px solid #223;background:#0a1220;font-size:13px;flex-wrap:wrap}}
button{{background:#16263a;color:#d8e6f5;border:1px solid #335;padding:4px 8px;cursor:pointer;font-size:12px}}
#legend-row{{display:flex;gap:16px;align-items:center;padding:4px 12px;border-bottom:1px solid #223;background:#0a1220;font-size:12px;white-space:nowrap;overflow:hidden}}
main{{display:flex;gap:10px;padding:8px 10px;height:64vh}}
#panel{{display:flex;flex-direction:column;gap:4px}}
#scene-wrap{{flex:0 0 58%;min-height:0}}
#panel{{flex:0 0 42%;border:1px solid #223;background:#0a1220;padding:8px;overflow:auto}}
#panel h3{{margin:5px 0}} label{{display:block;margin:3px 0;font-size:13px}} #regime,#mlt,#alt,#tle-hint{{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}} #regime,#mlt,#alt{{white-space:nowrap}} #alt{{white-space:nowrap}}
#slice-wrap{{border-top:1px solid #223;padding:4px 0}} #slice-note{{font-size:12px;line-height:1.4;max-width:100%;overflow-wrap:break-word;white-space:normal}}
#slice-wrap .slice-head{{display:flex;gap:8px;align-items:center;font-size:13px;margin:4px 0}}
#slice2d{{width:100%;height:34vh;background:#05070d;border:1px solid #223}}
#timeline{{display:flex;gap:10px;align-items:center;padding:6px 12px;border-top:1px solid #223;font-size:13px;flex-wrap:wrap;position:static}} #current-time-regime{{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:100%;font-size:12px}} body{{padding-bottom:calc(12px + env(safe-area-inset-bottom, 0px))}}
#timeline input[type=range]{{flex:1}}
footer{{padding:12px 12px calc(12px + env(safe-area-inset-bottom, 0px));color:#9ab;font-size:12px}}
@media (max-width: 900px) {{
  html,body{{height:auto;overflow:auto;overflow-x:hidden}}
  header{{flex-wrap:wrap;flex-direction:column;align-items:stretch;gap:6px}}
  .header-row-1{{display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:space-between}}
  .header-row-2{{display:flex;flex-wrap:nowrap;gap:8px;overflow-x:auto;overflow-y:hidden;white-space:nowrap}}
  .header-row-3{{display:flex;flex-wrap:wrap;gap:8px;align-items:center}}
  main{{flex-direction:column;height:auto;padding:8px}}
  #scene-wrap{{flex:none;height:52dvh;min-height:320px;max-height:460px;width:100%}}
  #panel{{flex:none;width:100%;max-height:none;overflow:visible}}
  #panel label{{display:inline-block;margin:3px 8px 3px 0}}
  #slice2d{{height:auto;min-height:320px;max-height:460px}}
  #timeline{{flex-wrap:wrap}}
}}
</style></head><body>
<header title="L1 measurement point -> GSM calculation>
<div class="header-row-1"><span class="badge {badge_cls_esc}" id="badge">{badge_esc}</span>
<span id="m-time" style="display:block" title="Drivers measured at L1 (NOAA SWPC RTSW); boundaries and regimes computed in GSM relative to Earth centre using current R_mp.">{time_esc}</span>
<button id="btn-refresh">Refresh</button></div>
<div class="header-row-2" aria-label="Metrics"><span class="metric" title="P_dyn exact: {pdyn_esc} nPa">P_dyn <b id="m-pdyn">{pdisp_esc}</b> nPa</span><span class="metric" title="R_mp exact: {rmp_esc} R_E">R_mp <b id="m-rmp">{rmdisp_esc}</b> R_E</span><span class="metric" title="Bz exact: {bz_esc} nT">Bz <b id="m-bz">{bzdisp_esc}</b> nT</span><span class="metric" title="Dst exact: {dst_esc} nT">Dst <b id="m-dst">{dtdisp_esc}</b> nT</span></div>
<div id="local-block" aria-label="Local environment at orbit vs L1 source"><button id="view-l1" type="button">L1 Source</button><button id="view-local" type="button">At Orbit NOW</button><span id="local-view-label">LOCAL / AT NOW</span><span class="metric">regime <b id="h-local-regime">—</b></span><span class="metric">n <b id="h-local-n">—</b> cm^-3</span><span class="metric">v <b id="h-local-v">—</b> km/s</span><span class="metric">P_dyn <b id="h-local-pdyn">—</b> nPa</span><span class="metric">Bz <b id="h-local-bz">—</b> nT</span><span class="metric">lag <b id="h-local-lag">—</b> min</span><span class="metric">source <b id="h-local-source">—</b></span><span id="h-local-note">—</span><span id="l1-view" style="display:none" class="metric">L1 SOURCE</span></div>
<div class="header-row-3"><label style="white-space:nowrap">Orbit <select id="orbit-selector" aria-label="Orbit selector">
<option value="vanguard"{{" selected" if scene.get("tle_preset")=="vanguard" else ""}}>Vanguard-1 TLE</option>
<option value="low_inclination"{{" selected" if scene.get("tle_preset")=="low_inclination" else ""}}>Low Inclination TLE</option>
<option value="iss"{{" selected" if scene.get("tle_preset")=="iss" else ""}}>ISS/LEO ~420km TLE</option>
<option value="lunar_transfer"{{" selected" if scene.get("tle_preset")=="lunar_transfer" else ""}}>Lunar Transfer TLI ~60 R_E</option>
<option value="libration_transfer"{{" selected" if scene.get("tle_preset")=="libration_transfer" else ""}}>Libration Transfer to L1 ~235 R_E</option>
<option value="halo"{{" selected" if scene.get("tle_preset")=="halo" else ""}}>L1 Halo (Sun-Earth)</option>
<option value="l1_halo"{{" selected" if scene.get("tle_preset")=="l1_halo" else ""}}>L1 Halo (Sun-Earth)</option>
<option value="l1_transfer"{{" selected" if scene.get("tle_preset")=="l1_transfer" else ""}}>L1 Transfer ~235 R_E</option>
<option value="l2_halo"{{" selected" if scene.get("tle_preset")=="l2_halo" else ""}}>L2 Halo (Sun-Earth)</option>
<option value="eml1_halo"{{" selected" if scene.get("tle_preset")=="eml1_halo" else ""}}>Earth-Moon L1 Halo</option></select></label>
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
</header>
<span id="status" role="status" aria-live="polite"></span><div id="legend-row" aria-label="Legend"><span><span style="color:#ff8c1a">■</span> Magnetopause (orange)</span><span><span style="color:#2fd67e">■</span> Bow shock / open field lines (green, dashed)</span><span><span style="color:#ffd166">■</span> Radiation belts (yellow, dashed)</span><span><span style="color:#4fc3f7">■</span> Magnetosheath / solar wind</span></div>
<main>
<div id="scene-wrap">{fig_html}</div>
<aside id="panel">
<h3>REGIME</h3><div id="regime">—</div>
<h3>MLT</h3><div id="mlt">—</div>
<h3>ALT</h3><div id="alt">r_re = <span id="r-re">—</span> R_E &middot; alt_km &approx; <span id="alt-km">—</span> km</div>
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
<svg id="slice2d" viewBox="0 0 900 360" preserveAspectRatio="xMidYMid meet">
<defs><marker id="tail-arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 Z" fill="#ff8c1a"/></marker></defs>
<g id="slice-xz-g">{libration_svg('z')}
{poly(sl_xz.get('bow_shock', {}), 'z', 'rgba(79,195,247,0.18)')}{poly(sl_xz.get('magnetopause', {}), 'z', 'rgba(47,214,126,0.18)')}<g><rect x="{450.0-20*scale2d:.1f}" y="{180.0-scale2d:.1f}" width="{12*scale2d:.1f}" height="{2*scale2d:.1f}" fill="rgba(255,90,90,0.55)" stroke="#ff5a5a" stroke-width="1.5" stroke-dasharray="5 3"/><line x1="{450.0-20*scale2d:.1f}" y1="180" x2="{450.0-8*scale2d:.1f}" y2="180" stroke="#ff5a5a" stroke-width="2"/><line x1="{450.0-8*scale2d:.1f}" y1="180" x2="{450.0-20*scale2d:.1f}" y2="180" stroke="#ff8c1a" stroke-width="2" marker-end="url(#tail-arrow)"/><text x="{450.0-20*scale2d:.1f}" y="{180.0-1.6*scale2d:.1f}" fill="#ff8c1a">tail toward -X</text></g>
{belt_circles('z')}
<polyline points="{_svg_path(pts(sl_xz.get('magnetopause', {}), 'z'), scale=scale2d)}" fill="none" stroke="#ff8c1a" stroke-width="2"/>
<polyline points="{_svg_path(pts(sl_xz.get('bow_shock', {}), 'z'), scale=scale2d)}" fill="none" stroke="#2fd67e" stroke-width="1.5" stroke-dasharray="4 3"/>
<circle cx="450" cy="180" r="{scale2d:.1f}" fill="rgba(30,100,180,0.5)" stroke="#8fd7ff"/>
<text x="20" y="20" fill="#8fd7ff">+Z North</text><text x="860" y="20" text-anchor="end" fill="#8fd7ff">+X Sun</text>
</g>
<g id="slice-xy-g" style="display:none">{libration_svg('y')}
{poly(sl_xy.get('bow_shock', {}), 'y', 'rgba(79,195,247,0.18)')}{poly(sl_xy.get('magnetopause', {}), 'y', 'rgba(47,214,126,0.18)')}<g><rect x="{450.0-20*scale2d:.1f}" y="{180.0-scale2d:.1f}" width="{12*scale2d:.1f}" height="{2*scale2d:.1f}" fill="rgba(255,90,90,0.55)" stroke="#ff5a5a" stroke-width="1.5" stroke-dasharray="5 3"/><line x1="{450.0-20*scale2d:.1f}" y1="180" x2="{450.0-8*scale2d:.1f}" y2="180" stroke="#ff5a5a" stroke-width="2"/><line x1="{450.0-8*scale2d:.1f}" y1="180" x2="{450.0-20*scale2d:.1f}" y2="180" stroke="#ff8c1a" stroke-width="2" marker-end="url(#tail-arrow)"/><text x="{450.0-20*scale2d:.1f}" y="{180.0-1.6*scale2d:.1f}" fill="#ff8c1a">tail toward -X</text></g>
{belt_circles('y')}
<polyline points="{_svg_path(pts(sl_xy.get('magnetopause', {}), 'y'), scale=scale2d)}" fill="none" stroke="#ff8c1a" stroke-width="2"/>
<polyline points="{_svg_path(pts(sl_xy.get('bow_shock', {}), 'y'), scale=scale2d)}" fill="none" stroke="#2fd67e" stroke-width="1.5" stroke-dasharray="4 3"/>
<circle cx="450" cy="180" r="{scale2d:.1f}" fill="rgba(30,100,180,0.5)" stroke="#8fd7ff"/>
<text x="20" y="340" fill="#8fd7ff">+Y Dusk</text><text x="860" y="20" text-anchor="end" fill="#8fd7ff">+X Sun</text>
</g>
<g id="slice-yz-g" style="display:none">
{poly({'x': sl_yz.get('bow_shock', {}).get('y', []), 'z': sl_yz.get('bow_shock', {}).get('z', [])}, 'z', 'rgba(79,195,247,0.18)')}{poly({'x': sl_yz.get('magnetopause', {}).get('y', []), 'z': sl_yz.get('magnetopause', {}).get('z', [])}, 'z', 'rgba(47,214,126,0.18)')}{belt_circles('z')}
<polyline points="{_svg_path(list(zip(sl_yz.get("magnetopause", {}).get("y", []), sl_yz.get("magnetopause", {}).get("z", []))), scale=scale2d)}" fill="none" stroke="#ff8c1a" stroke-width="2"/>
<polyline points="{_svg_path(list(zip(sl_yz.get("bow_shock", {}).get("y", []), sl_yz.get("bow_shock", {}).get("z", []))), scale=scale2d)}" fill="none" stroke="#2fd67e" stroke-width="1.5" stroke-dasharray="4 3"/>
<circle cx="450" cy="180" r="{scale2d:.1f}" fill="rgba(30,100,180,0.5)" stroke="#8fd7ff"/>
<text x="20" y="20" fill="#8fd7ff">+Z North</text><text x="860" y="20" text-anchor="end" fill="#8fd7ff">+Y Dusk</text>
</g>
<text id="slice-inset" x="20" y="340" fill="#8fd7ff" style="display:none">Inset: r&gt;20 R_E (auto-scale)</text><line id="vel2d" x1="450" y1="180" x2="450" y2="180" stroke="#ff5a5a" stroke-width="2"/>
<g id="orbit-points-2d"></g>
<circle id="sat2d" cx="450" cy="180" r="5" fill="#ff5a5a"/>
</svg><div id="slice-note">Reference orbits (dashed, single scale, honest projection; auto-scale/inset for r&gt;20 R_E): GEO 6.6, Moon ~60.3, L1 ~235 R_E. Zones (schematic): magnetosphere (green, inside orange magnetopause); magnetosheath (orange to green dashed bow shock); tail band (red); belts (yellow dashed). X-Z plane: +X Sun (Sun direction), +Z North; X-Y plane: +X Sun, +Y Dusk; Y-Z plane: +Y Dusk, +Z North.</div>
</div>
<div id="scale-bar" style="margin:4px 0;font-size:12px;color:#8fd7ff" title="Scale bar: 10 R_E in GSM (Earth-centre origin)"><span style="display:inline-block;width:{10*scale2d:.0f}px;border-bottom:2px solid #8fd7ff;border-left:1px solid #8fd7ff;border-right:1px solid #8fd7ff"></span> 10 R_E
</aside>
</main>
</div>
<div id="timeline">
<span id="timeline-label">T+0h .. T+{(int((_dt.fromisoformat(orb[-1]["time"])-_dt.fromisoformat(orb[0]["time"])).total_seconds()//3600) if orb and len(orb)>1 else 0)}h</span>
<button id="play">Play</button><button id="pause">Pause</button>
<input type="range" id="scrub" min="0" max="{max(len(orb)-1, 0)}" value="{now_idx}" step="1">
<div id="current-time-regime" class="compact-time">{initial_time_esc} &middot; {regime_esc}</div>
</div>
<footer>L1 measurement point -> GSM calculation. Empirical model (IGRF n&lt;=4, Shue/Fairfield), not MHD. GSM: +X Sun, +Y Dusk, +Z North. Drivers from L1 (NOAA SWPC RTSW); boundaries/regimes computed in GSM relative to Earth centre.</footer>
<script type="application/json" id="scene-data">{scene_json}</script>
<script>
let scene=JSON.parse(document.getElementById('scene-data').textContent);
let orb=scene.orbit||[];
let idx=parseInt(document.getElementById('scrub').value,10), timer=null, sliceMode='xz';
function setPlane(mode){{ sliceMode=mode; const sel=document.getElementById('plane-selector'); if(sel) sel.value=mode;
 const sceneWrap=document.getElementById('scene-wrap'); if(sceneWrap) sceneWrap.style.display='';
 document.getElementById('slice-xz-g').style.display=mode==='xz'?'':'none';
 document.getElementById('slice-xy-g').style.display=mode==='xy'?'':'none';
 document.getElementById('slice-yz-g').style.display=mode==='yz'?'':'none';
 renderOrbitPoints2D(); bindOrbitPoints2D(); update(idx);}}
function fmtTime(iso){{try{{const d=new Date(iso); return String(d.getUTCHours()).padStart(2,'0')+':'+String(d.getUTCMinutes()).padStart(2,'0')+':'+String(d.getUTCSeconds()).padStart(2,'0')+' UTC';}}catch(e){{return iso;}}}}
function gd(){{return document.querySelector('.plotly-graph-div');}}
let localView='local';
function setLocalView(mode){{ localView=mode; const lb=document.getElementById('local-block'); const l1=document.getElementById('l1-view'); if(lb) lb.style.display=mode==='l1'?'':'none'; if(l1) l1.style.display=mode==='l1'?'':'none'; const lbl=document.getElementById('local-view-label'); if(lbl) lbl.textContent=mode==='l1'?'L1 SOURCE':'LOCAL / AT NOW'; }}
function renderLocal(p){{ if(!p) return; const set=(id,v)=>{{const el=document.getElementById(id); if(el) el.textContent=(v===null||v===undefined||v==='')?'— (shielded / n/a)':String(v);}}; set('h-local-regime',p.regime); set('h-local-n',p.local_n_cm3); set('h-local-v',p.local_v_kms); set('h-local-pdyn',p.local_p_dyn_npa); set('h-local-bz',p.local_bz_nt); set('h-local-lag',p.lag_min); set('h-local-source',p.source_tag); set('h-local-note',p.condition_note); set('lp-regime',p.regime); set('lp-source',p.source_tag); set('lp-lag',(p.lag_min===null||p.lag_min===undefined)?'—':p.lag_min+' min'); set('lp-n',(p.local_n_cm3===null||p.local_n_cm3===undefined)?'n: shielded / n/a':p.local_n_cm3+' cm^-3'); set('lp-v',(p.local_v_kms===null||p.local_v_kms===undefined)?'v: shielded / n/a':p.local_v_kms+' km/s'); set('lp-pdyn',(p.local_p_dyn_npa===null||p.local_p_dyn_npa===undefined)?'P_dyn: shielded / n/a':p.local_p_dyn_npa+' nPa'); set('lp-bz',p.local_bz_nt); set('lp-note',p.condition_note); const hi=(p.regime==='magnetosphere'||p.regime==='magnetotail_or_sheath'); const lb=document.getElementById('local-block'), lp=document.getElementById('local-panel'); if(lb) lb.classList.toggle('highlight',hi); if(lp) lp.classList.toggle('highlight',hi); }}
function renderOrbitPoints2D(){{ const g=document.getElementById('orbit-points-2d'); if(!g||!orb.length) return; const NS='http://www.w3.org/2000/svg'; g.innerHTML=''; orb.forEach((p,i)=>{{ const horiz=sliceMode==='yz'?p.gsm_re[1]:p.gsm_re[0]; const coord=sliceMode==='xz'?p.gsm_re[2]:(sliceMode==='yz'?p.gsm_re[2]:p.gsm_re[1]); const c=document.createElementNS(NS,'circle'); c.setAttribute('cx',450+horiz*{scale2d}); c.setAttribute('cy',180-coord*{scale2d}); c.setAttribute('r','3'); c.setAttribute('fill','rgba(255,255,255,0.85)'); c.setAttribute('data-idx',String(i)); c.setAttribute('style','cursor:pointer'); g.appendChild(c); }}); }}
function bindOrbitPoints2D(){{ const g=document.getElementById('orbit-points-2d'); if(!g) return; g.querySelectorAll('circle').forEach(c=>{{ c.addEventListener('click',e=>{{ e.stopPropagation(); update(parseInt(c.getAttribute('data-idx'),10)); }}); c.addEventListener('mouseover',e=>{{ update(parseInt(c.getAttribute('data-idx'),10)); }}); }}); }}
function findTrace(name){{const g=gd(); if(!g||!g.data) return -1; return g.data.findIndex(t=>t.name===name);}}
function update(i){{ if(!orb.length || !Number.isInteger(i)) return;
 const idx0=Math.max(0,Math.min(orb.length-1,i));
 const p=orb[idx0]; if(!p || !p.gsm_re) return; idx=idx0;
 document.getElementById('scrub').value=idx;
 // Only overwrite panel fields with a real (finite) value; an empty/undefined
 // alt_re/mlt/mlt_h must never blank a previously shown REGIME/MLT/ALT.
 const mltVal=(p.mlt!==undefined && p.mlt!==null && p.mlt!=='') ? p.mlt
   : ((p.mlt_h!==undefined && p.mlt_h!==null && p.mlt_h!=='') ? p.mlt_h : null);
 if(mltVal!==null && Number.isFinite(Number(mltVal))) document.getElementById('mlt').textContent=Number(mltVal).toFixed(2)+' h';
 if(p.regime) document.getElementById('regime').textContent=p.regime; renderLocal(p);
 const rRe=(p.r_re!==undefined && p.r_re!==null && p.r_re!=='') ? Number(p.r_re) : null;
 if(rRe!==null && Number.isFinite(rRe)) document.getElementById('r-re').textContent=rRe.toFixed(4);
 const altRe=(p.alt_re!==undefined && p.alt_re!==null && p.alt_re!=='') ? Number(p.alt_re)
   : (rRe!==null ? rRe-1.0 : null);
 if(altRe!==null && Number.isFinite(altRe)) document.getElementById('alt-km').textContent=Math.round(altRe*6378.135);
 if(p.time){{document.getElementById('current-time-regime').textContent=fmtTime(p.time)+' · '+p.regime; const tl=document.getElementById('timeline-label'); if(tl&&orb.length>1){{const hrs=(new Date(p.time)-new Date(orb[0].time))/3600000; tl.textContent=(hrs>=24?('T+'+Math.round(hrs/24)+'d '+Math.round(hrs%24)+'h'):('T+'+Math.round(hrs)+'h'));}}}}
 const g=gd(); if(g&&window.Plotly){{
   let ii=findTrace('NOW'); if(ii>=0) Plotly.restyle(g,{{x:[p.gsm_re[0]],y:[p.gsm_re[1]],z:[p.gsm_re[2]],text:[p.time+' MLT '+(p.mlt!==undefined?p.mlt:p.mlt_h)+' '+p.regime]}},[ii]);
   let vi=findTrace('velocity'); if(vi>=0&&p.velocity_gsm_kms){{
     const v=p.velocity_gsm_kms, s=0.05;
     Plotly.restyle(g,{{x:[p.gsm_re[0],p.gsm_re[0]+v[0]*s],y:[p.gsm_re[1],p.gsm_re[1]+v[1]*s],z:[p.gsm_re[2],p.gsm_re[2]+v[2]*s]}},[vi]);}}
 }}
 const coord=sliceMode==='xz'?p.gsm_re[2]:(sliceMode==='yz'?p.gsm_re[2]:p.gsm_re[1]);
 const horiz=sliceMode==='yz'?p.gsm_re[1]:p.gsm_re[0];
 const inset=document.getElementById('slice-inset'); if(inset) inset.style.display=(Math.hypot(p.gsm_re[0],p.gsm_re[1],p.gsm_re[2])>20)?'':'none'; const sat=document.getElementById('sat2d'); if(sat){{sat.setAttribute('cx',450+horiz*{scale2d}); sat.setAttribute('cy',180-coord*{scale2d});}}
 const vel=document.getElementById('vel2d'); if(vel&&p.velocity_gsm_kms){{
   const vcoord=sliceMode==='xz'?p.velocity_gsm_kms[2]:(sliceMode==='yz'?p.velocity_gsm_kms[2]:p.velocity_gsm_kms[1]);
 const vhoriz=sliceMode==='yz'?p.velocity_gsm_kms[1]:p.velocity_gsm_kms[0];
   vel.setAttribute('x1',450+horiz*{scale2d}); vel.setAttribute('y1',180-coord*{scale2d});
   vel.setAttribute('x2',450+(horiz+vhoriz*0.05)*{scale2d}); vel.setAttribute('y2',180-(coord+vcoord*0.05)*{scale2d});}}
}}
document.getElementById('plane-selector').addEventListener('change',e=>setPlane(e.target.value));
renderOrbitPoints2D(); bindOrbitPoints2D();
function bindPlotlyOrbit(){{ const g=gd(); if(!g||!window.Plotly) return; const handler=(ev)=>{{ const pt=ev.points&&ev.points[0]; if(!pt||!pt.customdata) return; const idx0=Number(pt.customdata[0]); if(Number.isInteger(idx0)) update(idx0); }}; if(!g._orbitHoverBound){{ g.on('plotly_hover',handler); g.on('plotly_click',handler); g._orbitHoverBound=true; }} }}
bindPlotlyOrbit();
document.getElementById('view-l1').addEventListener('click',()=>setLocalView('l1'));
document.getElementById('view-local').addEventListener('click',()=>setLocalView('local'));
document.getElementById('scrub').addEventListener('input',e=>update(parseInt(e.target.value,10)));
document.getElementById('play').addEventListener('click',()=>{{if(timer) return; timer=setInterval(()=>update(idx+1>=orb.length?0:idx+1),500);}});
document.getElementById('pause').addEventListener('click',()=>{{clearInterval(timer); timer=null;}});
document.querySelectorAll('[data-layer]').forEach(cb=>cb.addEventListener('change',()=>{{
 const g=gd(); if(!g||!g.data||!window.Plotly) return;
 const match=(n)=>cb.dataset.layer==='field_line'?/field lines/i.test(n):cb.dataset.layer==='orbit'?n.startsWith('orbit'):cb.dataset.layer==='dipole'?n==='dipole_axis':n===cb.dataset.layer;
 const idxs=g.data.map((t,i)=>match(t.name)?i:-1).filter(i=>i>=0);
 if(idxs.length) Plotly.restyle(g,{{visible:cb.checked}},idxs);}}));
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
 const eo=document.getElementById('ephemeris-option'); if(eo) eo.textContent=d.ephemeris_label||preset||'TLE';}}
async function rebuildFigure(params){{try{{const fr=await fetch('/api/figure?' +params); if(!fr.ok) throw new Error('HTTP '+fr.status); const f=await fr.json();
 const wrap=document.getElementById('scene-wrap'); if(!wrap) return;
 const g=gd();
 if(g && window.Plotly && f.data && f.layout){{ Plotly.react(g, f.data, f.layout); }}
 else if(f.figure_html){{ wrap.innerHTML=f.figure_html; }}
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
 if(timer){{clearInterval(timer); timer=null;}}
 syncControlsFromResponse(d); await rebuildFigure(params); bindPlotlyOrbit(); renderOrbitPoints2D(); bindOrbitPoints2D(); update(0);}}catch(e){{console.error('refetch failed',e); const st=document.getElementById('status'); if(st) st.textContent='Error: '+e.message;}}}}
document.getElementById('btn-refresh').addEventListener('click',()=>refetch(currentParams()));
function currentParams(){{const sel=document.getElementById('orbit-selector'); const preset=sel?sel.value:(scene.tle_preset||'vanguard');
 const wsel=document.getElementById('window-selector'); let w=wsel?wsel.value:String(scene.window_min||30);
 if(LONG_ORBITS.includes(preset) && !['1440','4320','7200'].includes(w)) w='1440';
 if(!LONG_ORBITS.includes(preset) && ['1440','4320','7200'].includes(w)) w='30';
 const sc=document.getElementById('scale-switch'); const sa=document.getElementById('show_all_orbits'); const q='tle_preset='+encodeURIComponent(preset)+'&window_minutes='+w; return (sc? q+'&scale='+encodeURIComponent(sc.value) : q) + (sa&&sa.checked?'&show_all_orbits=true':'');}}
function syncWindowForOrbit(){{const sel=document.getElementById('orbit-selector'); const preset=sel?sel.value:(scene.tle_preset||'vanguard');
 const wsel=document.getElementById('window-selector');
 if(LONG_ORBITS.includes(preset)){{ if(wsel && !['1440','4320','7200'].includes(wsel.value)) wsel.value='1440'; }}
 else {{ if(wsel && ['1440','4320','7200'].includes(wsel.value)) wsel.value='30'; }}
 const scale=document.getElementById('scale-switch'); if(scale) scale.value=(preset==='halo'||preset==='libration_transfer'||preset==='l1_halo'||preset==='l1_transfer'||preset==='l2_halo')?'l1':preset==='eml1_halo'?'lunar':preset==='lunar_transfer'?'lunar':'auto';}}
document.getElementById('orbit-selector').addEventListener('change',()=>{{syncWindowForOrbit(); refetch(currentParams());}});
document.getElementById('window-selector').addEventListener('change',()=>refetch(currentParams()));
document.getElementById('scale-switch').addEventListener('change',e=>{{const g=gd(); if(!g||!window.Plotly) return; const mode=e.target.value;
 const _presetX=scene.x_range_re||[-25,25], _presetY=scene.yz_range_re||[-25,25];
 let rng=mode==='l1'?[[-280,280],[-65,65]]:mode==='lunar'?[[-75,25],[-65,65]]:mode==='near'||mode==='leo'?[[-20,20],[-20,20]]:mode==='auto'?[_presetX,_presetY]:[_presetX,_presetY];
 // auto: widen preset range to orbit extent +45 (never shrink) so L1 +235 is never clipped
 if(mode==='auto' && orb.length){{ const xs=orb.map(p=>p.gsm_re[0]), ys=orb.map(p=>p.gsm_re[1]).concat(orb.map(p=>p.gsm_re[2])); if(Math.min(...xs)<rng[0][0]) rng[0][0]=Math.min(...xs)-45; if(Math.max(...xs)>rng[0][1]) rng[0][1]=Math.max(...xs)+45; if(Math.min(...ys)<rng[1][0]) rng[1][0]=Math.min(...ys)-45; if(Math.max(...ys)>rng[1][1]) rng[1][1]=Math.max(...ys)+45; }}
 
 Plotly.relayout(g,{{'scene.xaxis.range':rng[0],'scene.yaxis.range':rng[1],'scene.zaxis.range':rng[1]}},0);}});
function resizePlot(){{const g=gd(); if(g&&window.Plotly&&window.Plotly.Plots) window.Plotly.Plots.resize(g);}} window.addEventListener('resize',resizePlot); window.addEventListener('orientationchange',resizePlot); const layersDetails=document.getElementById('layers-details'); if(layersDetails && window.matchMedia('(min-width: 901px)').matches) layersDetails.open=true;
update(idx);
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
