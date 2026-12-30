"""Telemetry Cockpit — dark scientific dashboard.

FastAPI (uvicorn) serving Plotly 3D HTML. Backend: ``application.scene_builder``
(``infrastructure.viz.plot3d`` adds Plotly figures). Run: ``python -m solarwind.interfaces.web.app``
(or: ``uvicorn solarwind.interfaces.web.app:app --host 0.0.0.0 --port 8003``).
"""
import json, math, os

from fastapi import FastAPI, Query, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from solarwind.application.scene_builder import (build_scene, fetch_drivers, field_lines, field_line_meta, WINDOW_MINUTES, tle_for_preset)
from solarwind.infrastructure.viz.cross_section import build_cross_section

app = FastAPI(title="Telemetry Cockpit", version="1.0")

REGIME_COLORS = {"magnetosphere": "#2fd67e", "magnetotail_or_sheath": "#ff8c1a",
                 "solar_wind": "#4fc3f7", "inside_earth": "#ff5a5a"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/api/drivers")
def drivers():
    return fetch_drivers()

@app.get("/api/scene")
def scene(n_lines: int = Query(8, ge=1, le=32),
          tle_preset: str = Query("vanguard"),
          window_minutes: int = Query(30, ge=30, le=360)):
    if window_minutes not in WINDOW_MINUTES:
        raise HTTPException(status_code=422, detail=f"window_minutes must be one of {WINDOW_MINUTES}")
    try:
        tle_for_preset(tle_preset)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    data = build_scene(tle_preset=tle_preset, window_min=window_minutes, n_lines=n_lines)
    if n_lines != 8:
        from solarwind.application.scene_builder import field_lines
        data["field_lines"] = field_lines(data["drivers"], n_lines=n_lines)
        try:
            from solarwind.application.scene_builder import field_line_meta
            data["field_line_meta"] = field_line_meta(data["drivers"], n_lines=n_lines)
        except Exception:
            pass
    return data

@app.get("/api/cross-section")
def cross_section(plane: str = Query("xz"),
                  p_dyn: float | None = Query(None),
                  bz_nt: float | None = Query(None),
                  n_lines: int = Query(8, ge=1, le=32)):
    if plane not in ("xz", "xy"):
        raise HTTPException(status_code=422, detail="plane must be 'xz' or 'xy'")
    try:
        if p_dyn is None and bz_nt is None:
            return build_cross_section(plane, drivers=fetch_drivers(), n_lines=n_lines)
        return build_cross_section(plane, p_dyn=p_dyn, bz_nt=bz_nt, n_lines=n_lines)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

def _svg_path(points, scale=55, cx=120, cy=120):
    return " ".join(f"{cx + x*scale:.1f},{cy - z*scale:.1f}" for x, z in points)

def _cockpit_html(scene):
    import plotly.graph_objects as go  # noqa
    try:
        fig_html = build_figure_html(scene)
    except Exception:
        fig_html = build_figure_html(scene, include_plotlyjs="cdn")
    sl = scene.get("slice_xz", {})
    mp = sl.get("magnetopause", {}); bs = sl.get("bow_shock", {})
    mp_pts = list(zip(mp.get("x", []), mp.get("z", [])))
    bs_pts = list(zip(bs.get("x", []), bs.get("z", [])))
    orb = scene.get("orbit", [])
    now_idx = max(range(len(orb)), key=lambda i: orb[i]["time"] <= scene.get("timestamp_utc", "")) if orb else 0
    # Actually choose last point at/before timestamp (string compare works for ISO)
    now_idx = 0
    for i, p in enumerate(orb):
        if p["time"] <= scene.get("timestamp_utc", ""):
            now_idx = i
    badge = "LIVE" if scene.get("live") else "FALLBACK"
    badge_cls = "live" if scene.get("live") else "fallback"
    scene_json = json.dumps(scene)
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Telemetry Cockpit</title>
<style>
body{{background:#05070d;color:#d8e6f5;font-family:monospace;margin:0}}
header{{display:flex;gap:14px;align-items:center;padding:10px 14px;border-bottom:1px solid #223;background:#0a1220}}
.badge{{padding:4px 10px;border-radius:4px;font-weight:bold}} .live{{background:#1d7a3a}} .fallback{{background:#8a5a00}}
.metric{{display:flex;gap:6px}} .metric b{{color:#8fd7ff}}
button{{background:#16263a;color:#d8e6f5;border:1px solid #335;padding:5px 10px;cursor:pointer}}
main{{display:flex;gap:10px;padding:10px}}
#scene-wrap{{flex:0 0 68%;min-height:55vh}}
#panel{{flex:1;border:1px solid #223;background:#0a1220;padding:10px}}
#panel h3{{margin:6px 0}} label{{display:block;margin:4px 0}}
#timeline{{padding:10px 14px;border-top:1px solid #223}}
footer{{padding:8px 14px;color:#9ab;font-size:12px}}
input[type=range]{{width:100%}}
</style></head><body>
<header>
<span class="badge {badge_cls}" id="badge">{badge}</span>
<span class="metric">P_dyn <b id="m-pdyn">{scene.get('p_dyn_npa')}</b> nPa</span>
<span class="metric">R_mp <b id="m-rmp">{scene.get('r_mp_re')}</b> R_E</span>
<span class="metric">Bz <b id="m-bz">{scene.get('bz_gsm_nt')}</b> nT</span>
<span class="metric">Dst <b id="m-dst">{scene.get('dst_nt', 0)}</b> nT</span>
<span id="m-time">{scene.get('timestamp_utc')}</span>
<button id="btn-tle">TLE</button>
<button id="btn-window">Window</button>
<button id="btn-refresh">Refresh</button>
<button id="btn-plane-xz">X-Z plane</button>
<button id="btn-plane-xy">X-Y plane</button>
</header>
<main>
<div id="scene-wrap">{fig_html}</div>
<aside id="panel">
<h3>REGIME / STATUS</h3><div id="regime">—</div>
<h3>MLT</h3><div id="mlt">—</div>
<h3>Alt (R_E)</h3><div id="alt">—</div>
<h3>LAYERS</h3>
<label><input type="checkbox" data-layer="earth" checked> Earth</label>
<label><input type="checkbox" data-layer="magnetopause" checked> Magnetopause</label>
<label><input type="checkbox" data-layer="bow_shock" checked> Bow shock</label>
<label><input type="checkbox" data-layer="field_line" checked> Field lines</label>
<label><input type="checkbox" data-layer="orbit" checked> Orbit track</label>
<label><input type="checkbox" data-layer="dipole" checked> Dipole axis</label>
<h3>2D X-Z slice</h3>
<svg id="slice2d" viewBox="0 0 240 240" width="240" height="240" style="background:#05070d;border:1px solid #223">
<polyline points="{_svg_path(mp_pts)}" fill="none" stroke="#ff8c1a" stroke-width="2"/>
<polyline points="{_svg_path(bs_pts)}" fill="none" stroke="#2fd67e" stroke-width="1.5" stroke-dasharray="4 3"/>
<circle cx="120" cy="120" r="55" fill="rgba(30,100,180,0.5)" stroke="#8fd7ff"/>
<line id="vel2d" x1="120" y1="120" x2="120" y2="120" stroke="#ff5a5a" stroke-width="2"/>
<circle id="sat2d" cx="120" cy="120" r="5" fill="#ff5a5a"/>
<text x="8" y="14" fill="#8fd7ff">+X Sun</text><text x="8" y="235" fill="#8fd7ff">+Z North</text>
</svg>
</aside>
</main>
<div id="cross-section" style="padding:10px 14px;border-top:1px solid #223">Cross-section: <button id="btn-plane-xz-2">X-Z</button> <button id="btn-plane-xy-2">X-Y</button> <span id="cs-label">—</span><svg id="cs-svg" viewBox="0 0 240 240" width="240" height="240" style="background:#05070d;border:1px solid #223;display:block;margin-top:6px"></svg></div>
<div id="timeline">
<button id="play">Play</button>
<button id="pause">Pause</button>
<input type="range" id="scrub" min="0" max="{max(len(orb)-1, 0)}" value="{now_idx}" step="1">
<span id="scrub-label">NOW</span>
</div>
<footer>Empirical model (IGRF n&lt;=4, Shue/Fairfield), not MHD. GSM: +X Sun, +Y Dusk, +Z North.</footer>
<script type="application/json" id="scene-data">{scene_json}</script>
<script>
const scene=JSON.parse(document.getElementById('scene-data').textContent);
const orb=scene.orbit||[];
let idx=parseInt(document.getElementById('scrub').value,10), timer=null;
function gd(){{return document.querySelector('.plotly-graph-div');}}
function findTrace(name){{const g=gd(); if(!g||!g.data) return -1; return g.data.findIndex(t=>t.name===name);}}
function update(i){{ if(!orb.length) return; idx=Math.max(0,Math.min(orb.length-1,i));
 const p=orb[idx];
 document.getElementById('scrub').value=idx;
 document.getElementById('regime').textContent=p.regime;
 document.getElementById('mlt').textContent=(p.mlt_h!==undefined?p.mlt_h:p.mlt)+' h';
 document.getElementById('alt').textContent=p.alt_re;
 document.getElementById('scrub-label').textContent=p.time+'  '+p.regime;
 const g=gd(); if(g&&window.Plotly){{
   let ii=findTrace('NOW'); if(ii>=0) Plotly.restyle(g,{{x:[p.gsm_re[0]],y:[p.gsm_re[1]],z:[p.gsm_re[2]],text:[p.time+' MLT '+p.mlt_h+' '+p.regime]}},[ii]);
   let vi=findTrace('velocity'); if(vi>=0&&p.velocity_gsm_kms){{
     const v=p.velocity_gsm_kms, s=0.05;
     Plotly.restyle(g,{{x:[p.gsm_re[0],p.gsm_re[0]+v[0]*s],y:[p.gsm_re[1],p.gsm_re[1]+v[1]*s],z:[p.gsm_re[2],p.gsm_re[2]+v[2]*s]}},[vi]);}}
 }}
 const sat=document.getElementById('sat2d'); if(sat){{sat.setAttribute('cx',120+p.gsm_re[0]*55); sat.setAttribute('cy',120-p.gsm_re[2]*55);}}
 const vel=document.getElementById('vel2d'); if(vel&&p.velocity_gsm_kms){{
   vel.setAttribute('x1',120+p.gsm_re[0]*55); vel.setAttribute('y1',120-p.gsm_re[2]*55);
   vel.setAttribute('x2',120+(p.gsm_re[0]+p.velocity_gsm_kms[0]*0.05)*55); vel.setAttribute('y2',120-(p.gsm_re[2]+p.velocity_gsm_kms[2]*0.05)*55);}}
}}
document.getElementById('scrub').addEventListener('input',e=>update(parseInt(e.target.value,10)));
document.getElementById('play').addEventListener('click',()=>{{if(timer) return; timer=setInterval(()=>update(idx+1>=orb.length?0:idx+1),500);}});
document.getElementById('pause').addEventListener('click',()=>{{clearInterval(timer); timer=null;}});
document.querySelectorAll('[data-layer]').forEach(cb=>cb.addEventListener('change',()=>{{
 const g=gd(); if(!g||!g.data||!window.Plotly) return;
 const idxs=g.data.map((t,i)=>t.name.startsWith(cb.dataset.layer)?i:-1).filter(i=>i>=0);
 if(idxs.length) Plotly.restyle(g,{{visible:cb.checked}},idxs);}}));
async function refetch(params){{const r=await fetch('/api/scene?'+params); const d=await r.json();
 document.getElementById('badge').textContent=d.live?'LIVE':'FALLBACK';
 document.getElementById('m-pdyn').textContent=d.p_dyn_npa; document.getElementById('m-rmp').textContent=d.r_mp_re;
 document.getElementById('m-bz').textContent=d.bz_gsm_nt; document.getElementById('m-dst').textContent=d.dst_nt;
 document.getElementById('m-time').textContent=d.timestamp_utc;
 // orbit is re-fetched via full reload for 3D/2D consistency; keep header update client-side only
 location.search='?'+params;}}
document.getElementById('btn-refresh').addEventListener('click',()=>refetch('tle_preset='+encodeURIComponent(scene.tle_preset||'vanguard')+'&window_minutes='+(scene.window_min||30)));
document.getElementById('btn-tle').addEventListener('click',()=>refetch('tle_preset='+(scene.tle_preset==='vanguard'?'low_inclination':'vanguard')+'&window_minutes='+(scene.window_min||30)));
document.getElementById('btn-window').addEventListener('click',()=>{{const w=scene.window_min===30?120:(scene.window_min===120?360:30);
 refetch('tle_preset='+encodeURIComponent(scene.tle_preset||'vanguard')+'&window_minutes='+w);}});
async function showCrossSection(plane){{ const r=await fetch('/api/cross-section?plane='+plane); const d=await r.json();
 document.getElementById('cs-label').textContent=d.plane+'  R_mp='+d.r_mp_re+' R_E  P_dyn='+d.p_dyn_npa+' nPa';
 const svg=document.getElementById('cs-svg'); const axis=d.plane==='xz'?'z':'y';
 const pts=(c)=>c.x.map((x,i)=>`${{120+x*5.5}},${{120-c[axis][i]*5.5}}`).join(' ');
 svg.innerHTML=`<polyline points="${{pts(d.magnetopause)}}" fill="none" stroke="#ff8c1a" stroke-width="2"/><polyline points="${{pts(d.bow_shock)}}" fill="none" stroke="#2fd67e" stroke-width="1.5" stroke-dasharray="4 3"/><circle cx="120" cy="120" r="5.5" fill="rgba(30,100,180,0.5)" stroke="#8fd7ff"/>`+
 d.radiation_belts.map(b=>`<polyline points="${{pts(b)}}" fill="none" stroke="#ffd166" stroke-width="1" stroke-dasharray="3 3"/>`).join('')+
 d.field_lines.map(l=>`<polyline points="${{pts(l)}}" fill="none" stroke="cyan" stroke-width="1"/>`).join('')+
 `<text x="8" y="14" fill="#8fd7ff">+X Sun</text><text x="8" y="235" fill="#8fd7ff">+${{axis.toUpperCase()}} ${{d.plane==='xz'?'North':'Dusk'}}</text>`; }}
document.getElementById('btn-plane-xz').addEventListener('click',()=>showCrossSection('xz'));
document.getElementById('btn-plane-xy').addEventListener('click',()=>showCrossSection('xy'));
document.getElementById('btn-plane-xz-2').addEventListener('click',()=>showCrossSection('xz'));
document.getElementById('btn-plane-xy-2').addEventListener('click',()=>showCrossSection('xy'));
showCrossSection('xz');
update(idx);
</script></body></html>"""

def build_figure_html(scene, include_plotlyjs="local"):
    import plotly.graph_objects as go
    fig = go.Figure()
    def surf(name, colour, opacity):
        if name in scene:
            x, y, z = scene[name]
            fig.add_trace(go.Surface(x=x, y=y, z=z, colorscale=[[0, colour], [1, colour]],
                                     opacity=opacity, showscale=False, name=name))
    surf("earth", "rgba(30,100,180,0.55)", 0.55)
    surf("magnetopause", "rgba(255,120,40,0.35)", 0.35)
    surf("bow_shock", "rgba(80,200,120,0.25)", 0.25)
    fig.add_trace(go.Scatter3d(x=[0, 0], y=[0, 0], z=[-1.5, 1.5], mode="lines",
                               name="dipole_axis", line=dict(color="white", dash="dash", width=2)))
    meta = scene.get("field_line_meta", [])
    for i, line in enumerate(scene.get("field_lines", [])):
        m = meta[i] if i < len(meta) else {}
        fig.add_trace(go.Scatter3d(x=[p[0] for p in line], y=[p[1] for p in line], z=[p[2] for p in line],
                                   mode="lines", name=f"field_line_{i}",
                                   line=dict(color=m.get("color", "cyan"), width=2, dash=m.get("dash", "solid"))))
    orb = scene.get("orbit", [])
    ts = scene.get("timestamp_utc", "")
    past = [p for p in orb if p["time"] <= ts]; future = [p for p in orb if p["time"] > ts]
    if past:
        fig.add_trace(go.Scatter3d(x=[p["gsm_re"][0] for p in past], y=[p["gsm_re"][1] for p in past],
                                   z=[p["gsm_re"][2] for p in past], mode="markers+lines",
                                   name="orbit_past", marker=dict(size=3, color="rgba(120,120,120,0.6)"),
                                   line=dict(color="rgba(120,120,120,0.6)", width=2)))
    if future:
        fig.add_trace(go.Scatter3d(x=[p["gsm_re"][0] for p in future], y=[p["gsm_re"][1] for p in future],
                                   z=[p["gsm_re"][2] for p in future], mode="markers+lines",
                                   name="orbit_future", marker=dict(size=3, color="gray"),
                                   line=dict(color="gray", width=2, dash="dash")))
    def _seg(run):
        if len(run) >= 2:
            fig.add_trace(go.Scatter3d(x=[p["gsm_re"][0] for p in run], y=[p["gsm_re"][1] for p in run],
                                       z=[p["gsm_re"][2] for p in run], mode="lines",
                                       name=f"orbit_segment_{run[0]['regime']}",
                                       line=dict(color=REGIME_COLORS.get(run[0]["regime"], "yellow"), width=3)))
    run = []
    for p in orb:
        if run and run[-1]["regime"] != p["regime"]:
            _seg(run); run = []
        run.append(p)
    if run: _seg(run)
    if orb:
        now_idx = 0
        for i, p in enumerate(orb):
            if p["time"] <= ts: now_idx = i
        np_ = orb[now_idx]
        fig.add_trace(go.Scatter3d(x=[np_["gsm_re"][0]], y=[np_["gsm_re"][1]], z=[np_["gsm_re"][2]],
                                   mode="markers", name="NOW", marker=dict(size=8, color="yellow"),
                                   text=[f"{np_['time']} MLT {np_.get('mlt_h', np_.get('mlt'))} {np_['regime']}"]))
        v = np_.get("velocity_gsm_kms", [0, 0, 0])
        fig.add_trace(go.Scatter3d(x=[np_["gsm_re"][0], np_["gsm_re"][0] + v[0]*0.05],
                                   y=[np_["gsm_re"][1], np_["gsm_re"][1] + v[1]*0.05],
                                   z=[np_["gsm_re"][2], np_["gsm_re"][2] + v[2]*0.05],
                                   mode="lines", name="velocity", line=dict(color="#ff5a5a", width=3)))
    # bow-shock X-Z contour (y=0)
    bs = scene.get("slice_xz", {}).get("bow_shock", {})
    if bs.get("x"):
        fig.add_trace(go.Scatter3d(x=bs["x"], y=[0]*len(bs["x"]), z=bs["z"], mode="lines",
                                   name="bow_shock_contour", line=dict(color="#2fd67e", width=2)))
    fig.update_layout(title=f"Telemetry Cockpit — P_dyn={scene.get('p_dyn_npa')} nPa, R_mp={scene.get('r_mp_re')} R_E",
                      paper_bgcolor="#05070d", plot_bgcolor="#05070d",
                      scene=dict(xaxis_title="+X Sun", yaxis_title="+Y Dusk", zaxis_title="+Z North",
                                 aspectmode="data"), margin=dict(l=0, r=0, t=40, b=0))
    try:
        return fig.to_html(full_html=False, include_plotlyjs=include_plotlyjs)
    except Exception:
        return fig.to_html(full_html=False, include_plotlyjs="cdn")

@app.get("/", response_class=HTMLResponse)
def index(tle_preset: str = Query("vanguard"), window_minutes: int = Query(30, ge=30, le=360)):
    if window_minutes not in WINDOW_MINUTES:
        raise HTTPException(status_code=422, detail=f"window_minutes must be one of {WINDOW_MINUTES}")
    try:
        tle_for_preset(tle_preset)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    scene = build_scene(tle_preset=tle_preset, window_min=window_minutes)
    return _cockpit_html(scene)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", "8003")))
