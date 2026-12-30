"""Telemetry Cockpit — dark scientific dashboard.

FastAPI (uvicorn) serving Plotly 3D HTML. Backend: ``application.scene_builder``
(``infrastructure.viz.plot3d`` adds Plotly figures). Run: ``python -m solarwind.interfaces.web.app``
(or: ``uvicorn solarwind.interfaces.web.app:app --host 0.0.0.0 --port 8003``).
"""
import json, math, os

from fastapi import FastAPI, Query, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from solarwind.application.scene_builder import build_scene, WINDOW_MINUTES, tle_for_preset
from solarwind.infrastructure.ingest.drivers import fetch_drivers
from solarwind.interfaces.web.schemas import serialize_scene
from solarwind.infrastructure.viz.plot3d import build_figure_html
from solarwind.infrastructure.viz.cross_section import build_cross_section

app = FastAPI(title="Telemetry Cockpit", version="1.0")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/api/drivers")
def drivers():
    d = fetch_drivers()
    return d.as_dict() if hasattr(d, 'as_dict') else dict(d)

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
    return serialize_scene(build_scene(drivers_provider=fetch_drivers, tle_preset=tle_preset, window_min=window_minutes, n_lines=n_lines))

def _fmt_timestamp_utc(ts):
    """ISO timestamp -> HH:MM:SS UTC (no microseconds)."""
    try:
        from datetime import datetime
        dt = datetime.fromisoformat(str(ts))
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
    if plane not in ("xz", "xy"):
        raise HTTPException(status_code=422, detail="plane must be 'xz' or 'xy'")
    try:
        if p_dyn is None and bz_nt is None:
            return build_cross_section(plane, drivers=fetch_drivers(), n_lines=n_lines)
        return build_cross_section(plane, p_dyn=p_dyn, bz_nt=bz_nt, n_lines=n_lines)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

def _cockpit_html(scene):
    fig_html = build_figure_html(scene)
    sl_xz = scene.get("slice_xz", {}); sl_xy = scene.get("slice_xy", {})
    r_mp = scene.get("r_mp_re") or 10.0
    scale2d = 170.0 / max(2.2 * r_mp, 15.0)
    def pts(d, axis):
        return list(zip(d.get("x", []), d.get(axis, [])))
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
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Telemetry Cockpit</title>
<style>
html,body{{height:100vh;margin:0;overflow:hidden}}
body{{background:#05070d;color:#d8e6f5;font-family:monospace}}
header{{display:flex;gap:12px;align-items:center;padding:5px 12px;border-bottom:1px solid #223;background:#0a1220;font-size:13px}}
.badge{{padding:3px 8px;border-radius:4px;font-weight:bold}} .live{{background:#1d7a3a}} .fallback{{background:#8a5a00}}
.metric b{{color:#8fd7ff}}
button{{background:#16263a;color:#d8e6f5;border:1px solid #335;padding:4px 8px;cursor:pointer;font-size:12px}}
main{{display:flex;gap:10px;padding:8px 10px;height:52vh}}
#scene-wrap{{flex:0 0 73%;min-height:0}}
#panel{{flex:0 0 27%;border:1px solid #223;background:#0a1220;padding:8px;overflow:auto}}
#panel h3{{margin:5px 0}} label{{display:block;margin:3px 0;font-size:13px}}
#slice-wrap{{height:28vh;padding:0 10px 6px;border-top:1px solid #223}}
#slice-wrap .slice-head{{display:flex;gap:8px;align-items:center;font-size:13px;margin:4px 0}}
#slice2d{{width:100%;height:calc(28vh - 30px);background:#05070d;border:1px solid #223}}
#timeline{{display:flex;gap:10px;align-items:center;padding:6px 12px;border-top:1px solid #223;font-size:13px}}
#timeline input[type=range]{{flex:1}}
footer{{padding:4px 12px;color:#9ab;font-size:12px}}
</style></head><body>
<header>
<span class="badge {badge_cls}" id="badge">{badge}</span>
<span class="metric">P_dyn <b id="m-pdyn">{scene.get('p_dyn_npa')}</b> nPa</span>
<span class="metric">R_mp <b id="m-rmp">{scene.get('r_mp_re')}</b> R_E</span>
<span class="metric">Bz <b id="m-bz">{scene.get('bz_gsm_nt')}</b> nT</span>
<span class="metric">Dst <b id="m-dst">{scene.get('dst_nt', 0)}</b> nT</span>
<span id="m-time">{_fmt_timestamp_utc(scene.get("timestamp_utc", ""))}</span>
<button id="btn-tle">TLE</button><button id="btn-window">Window</button><button id="btn-refresh">Refresh</button>
</header>
<main>
<div id="scene-wrap">{fig_html}</div>
<aside id="panel">
<h3>REGIME</h3><div id="regime">—</div>
<h3>MLT</h3><div id="mlt">—</div>
<h3>ALT</h3><div id="alt">r_re = <span id="r-re">—</span> R_E &middot; alt_km &approx; <span id="alt-km">—</span> km</div>
<h3>LAYERS</h3>
<label><input type="checkbox" data-layer="earth" checked> Earth</label>
<label><input type="checkbox" data-layer="magnetopause" checked> Magnetopause</label>
<label><input type="checkbox" data-layer="bow_shock" checked> Bow shock</label>
<label><input type="checkbox" data-layer="field_line" checked> Field lines</label>
<label><input type="checkbox" data-layer="orbit" checked> Orbit track</label>
<label><input type="checkbox" data-layer="dipole" checked> Dipole axis</label>
</aside>
</main>
<div id="slice-wrap">
<div class="slice-head"><span>2D slice</span>
<button id="slice-xz-btn">X-Z</button><button id="slice-xy-btn">X-Y</button>
<span id="slice-label">X-Z</span></div>
<svg id="slice2d" viewBox="0 0 900 360" preserveAspectRatio="none">
<g id="slice-xz-g">
<polyline points="{_svg_path(pts(sl_xz.get('magnetopause', {}), 'z'), scale=scale2d)}" fill="none" stroke="#ff8c1a" stroke-width="2"/>
<polyline points="{_svg_path(pts(sl_xz.get('bow_shock', {}), 'z'), scale=scale2d)}" fill="none" stroke="#2fd67e" stroke-width="1.5" stroke-dasharray="4 3"/>
<circle cx="450" cy="180" r="{scale2d:.1f}" fill="rgba(30,100,180,0.5)" stroke="#8fd7ff"/>
<text x="8" y="14" fill="#8fd7ff">+X Sun</text><text x="8" y="355" fill="#8fd7ff">+Z North</text>
</g>
<g id="slice-xy-g" style="display:none">
<polyline points="{_svg_path(pts(sl_xy.get('magnetopause', {}), 'y'), scale=scale2d)}" fill="none" stroke="#ff8c1a" stroke-width="2"/>
<polyline points="{_svg_path(pts(sl_xy.get('bow_shock', {}), 'y'), scale=scale2d)}" fill="none" stroke="#2fd67e" stroke-width="1.5" stroke-dasharray="4 3"/>
<circle cx="450" cy="180" r="{scale2d:.1f}" fill="rgba(30,100,180,0.5)" stroke="#8fd7ff"/>
<text x="8" y="14" fill="#8fd7ff">+X Sun</text><text x="8" y="355" fill="#8fd7ff">+Y Dusk</text>
</g>
<line id="vel2d" x1="450" y1="180" x2="450" y2="180" stroke="#ff5a5a" stroke-width="2"/>
<circle id="sat2d" cx="450" cy="180" r="5" fill="#ff5a5a"/>
</svg>
</div>
<div id="timeline">
<button id="play">Play</button><button id="pause">Pause</button>
<input type="range" id="scrub" min="0" max="{max(len(orb)-1, 0)}" value="{now_idx}" step="1">
<span id="current-time-regime">{initial_time} &middot; {now_p.get('regime', '')}</span>
</div>
<footer>Empirical model (IGRF n&lt;=4, Shue/Fairfield), not MHD. GSM: +X Sun, +Y Dusk, +Z North.</footer>
<script type="application/json" id="scene-data">{scene_json}</script>
<script>
const scene=JSON.parse(document.getElementById('scene-data').textContent);
const orb=scene.orbit||[];
let idx=parseInt(document.getElementById('scrub').value,10), timer=null, sliceMode='xz';
function fmtTime(iso){{try{{const d=new Date(iso); return String(d.getUTCHours()).padStart(2,'0')+':'+String(d.getUTCMinutes()).padStart(2,'0')+':'+String(d.getUTCSeconds()).padStart(2,'0')+' UTC';}}catch(e){{return iso;}}}}
function gd(){{return document.querySelector('.plotly-graph-div');}}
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
 if(p.regime) document.getElementById('regime').textContent=p.regime;
 const rRe=(p.r_re!==undefined && p.r_re!==null && p.r_re!=='') ? Number(p.r_re) : null;
 if(rRe!==null && Number.isFinite(rRe)) document.getElementById('r-re').textContent=rRe.toFixed(4);
 const altRe=(p.alt_re!==undefined && p.alt_re!==null && p.alt_re!=='') ? Number(p.alt_re)
   : (rRe!==null ? rRe-1.0 : null);
 if(altRe!==null && Number.isFinite(altRe)) document.getElementById('alt-km').textContent=Math.round(altRe*6378.135);
 if(p.time) document.getElementById('current-time-regime').textContent=fmtTime(p.time)+' · '+p.regime;
 const g=gd(); if(g&&window.Plotly){{
   let ii=findTrace('NOW'); if(ii>=0) Plotly.restyle(g,{{x:[p.gsm_re[0]],y:[p.gsm_re[1]],z:[p.gsm_re[2]],text:[p.time+' MLT '+(p.mlt!==undefined?p.mlt:p.mlt_h)+' '+p.regime]}},[ii]);
   let vi=findTrace('velocity'); if(vi>=0&&p.velocity_gsm_kms){{
     const v=p.velocity_gsm_kms, s=0.05;
     Plotly.restyle(g,{{x:[p.gsm_re[0],p.gsm_re[0]+v[0]*s],y:[p.gsm_re[1],p.gsm_re[1]+v[1]*s],z:[p.gsm_re[2],p.gsm_re[2]+v[2]*s]}},[vi]);}}
 }}
 const coord=sliceMode==='xz'?p.gsm_re[2]:p.gsm_re[1];
 const sat=document.getElementById('sat2d'); if(sat){{sat.setAttribute('cx',450+p.gsm_re[0]*{scale2d}); sat.setAttribute('cy',180-coord*{scale2d});}}
 const vel=document.getElementById('vel2d'); if(vel&&p.velocity_gsm_kms){{
   const vcoord=sliceMode==='xz'?p.velocity_gsm_kms[2]:p.velocity_gsm_kms[1];
   vel.setAttribute('x1',450+p.gsm_re[0]*{scale2d}); vel.setAttribute('y1',180-coord*{scale2d});
   vel.setAttribute('x2',450+(p.gsm_re[0]+p.velocity_gsm_kms[0]*0.05)*{scale2d}); vel.setAttribute('y2',180-(coord+vcoord*0.05)*{scale2d});}}
}}
function setSlice(mode){{sliceMode=mode; document.getElementById('slice-xz-g').style.display=mode==='xz'?'':'none';
 document.getElementById('slice-xy-g').style.display=mode==='xy'?'':'none';
 document.getElementById('slice-label').textContent=mode==='xz'?'X-Z':'X-Y'; update(idx);}}
document.getElementById('slice-xz-btn').addEventListener('click',()=>setSlice('xz'));
document.getElementById('slice-xy-btn').addEventListener('click',()=>setSlice('xy'));
document.getElementById('scrub').addEventListener('input',e=>update(parseInt(e.target.value,10)));
document.getElementById('play').addEventListener('click',()=>{{if(timer) return; timer=setInterval(()=>update(idx+1>=orb.length?0:idx+1),500);}});
document.getElementById('pause').addEventListener('click',()=>{{clearInterval(timer); timer=null;}});
document.querySelectorAll('[data-layer]').forEach(cb=>cb.addEventListener('change',()=>{{
 const g=gd(); if(!g||!g.data||!window.Plotly) return;
 const match=(n)=>cb.dataset.layer==='field_line'?/field lines/i.test(n):cb.dataset.layer==='orbit'?n.startsWith('orbit'):cb.dataset.layer==='dipole'?n==='dipole_axis':n===cb.dataset.layer;
 const idxs=g.data.map((t,i)=>match(t.name)?i:-1).filter(i=>i>=0);
 if(idxs.length) Plotly.restyle(g,{{visible:cb.checked}},idxs);}}));
async function refetch(params){{const r=await fetch('/api/scene?'+params); const d=await r.json();
 scene=d; orb=d.orbit||[]; idx=0;
 document.getElementById('scene-data').textContent=JSON.stringify(d);
 document.getElementById('badge').textContent=d.live?'LIVE':'FALLBACK';
 document.getElementById('m-pdyn').textContent=d.p_dyn_npa; document.getElementById('m-rmp').textContent=d.r_mp_re;
 document.getElementById('m-bz').textContent=d.bz_gsm_nt; document.getElementById('m-dst').textContent=d.dst_nt;
 document.getElementById('m-time').textContent=fmtTime(d.timestamp_utc);
 const scrub=document.getElementById('scrub'); scrub.max=Math.max(orb.length-1,0); scrub.value=0;
 if(timer){{clearInterval(timer); timer=null;}}
 update(0);}}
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
@app.get("/", response_class=HTMLResponse)
def index(tle_preset: str = Query("vanguard"), window_minutes: int = Query(30, ge=30, le=360)):
    if window_minutes not in WINDOW_MINUTES:
        raise HTTPException(status_code=422, detail=f"window_minutes must be one of {WINDOW_MINUTES}")
    try:
        tle_for_preset(tle_preset)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    scene = serialize_scene(build_scene(drivers_provider=fetch_drivers, tle_preset=tle_preset, window_min=window_minutes))
    return _cockpit_html(scene)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", "8003")))
