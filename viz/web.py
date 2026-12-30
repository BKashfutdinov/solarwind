"""Web interface for the 3D magnetosphere scene.

FastAPI (uvicorn) serving Plotly 3D HTML. ``viz/plot3d.py`` is the
backend: surfaces, field lines, orbit track + MLT, live SWPC drivers.
Run:  python viz/web.py        (or: uvicorn viz.web:app --host 0.0.0.0 --port 8000)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, JSONResponse
from viz.plot3d import build_scene, build_figure, fetch_drivers

app = FastAPI(title="Magnetosphere 3D — live SWPC", version="1.0")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/api/drivers")
def drivers():
    return fetch_drivers()

@app.get("/api/scene")
def scene(n_lines: int = Query(8, ge=1, le=32)):
    # build_scene uses fixed field_lines count; rebuild if requested differently
    data = build_scene()
    if n_lines != 8:
        from viz.plot3d import field_lines
        data["field_lines"] = field_lines(data["drivers"], n_lines=n_lines)
    return data

@app.get("/", response_class=HTMLResponse)
def index():
    fig = build_figure()
    html = fig.to_html(full_html=True, include_plotlyjs="cdn")
    drivers = fetch_drivers()
    banner = (f'<p style="font-family:monospace">Live SWPC: n={drivers["n_cm3"]} cm^-3, '
              f"V={drivers['v_kms']} km/s, B=({drivers['bx']}, {drivers['by']}, {drivers['bz']}) nT "
              f"— live={drivers.get('live')} {drivers.get('time_tag', '')}</p>")
    return banner + html

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", "8000")))
