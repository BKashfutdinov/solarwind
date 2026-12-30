"""3D magnetosphere scene backend (Plotly data, no web server).

Builds, in GSM (X sunward, Z north, R_E):
  * magnetopause + bow-shock surfaces (Shue/Fairfield,
    ``models.external_field``),
  * Earth (unit sphere),
  * field lines traced through IGRF + empirical external field
    (``models.external_field.total_field``),
  * an SGP4 orbit track annotated with magnetic local time (MLT)
    and regime (``sim.sgp4_orbit`` / ``coords.gsm``),
  * live NOAA SWPC RTSW drivers, with a documented nominal fallback
    when SWPC is unreachable.

MLT convention (documented, not an ephemeris): noon (MLT=12) is the
sunward +X direction, midnight (MLT=0) is -X, and MLT decreases
from 12 as ``atan2(y, x)`` increases.  ``mlt = (12 - atan2(y,x)/(2pi)*24) mod 24``.
"""
import math, os, sys, threading
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datetime import datetime, timedelta, timezone
import numpy as np

from models.fields import dynamic_pressure_npa, subsolar_magnetopause_re
from models.external_field import (
    magnetopause_surface, bow_shock_surface, total_field, ExternalFieldParams,
)
from coords.gsm import classify_orbit_point
from ingest.swpc import fetch_wind, fetch_mag, fetch_latest_valid, RTSW_WIND_URL, RTSW_MAG_URL

DEFAULT_DRIVERS = {"n_cm3": 5.0, "v_kms": 400.0, "bx": 0.0, "by": 0.0, "bz": 0.0}
# Vanguard-1 test TLE (sgp4 test data, epoch 2000-06-27 18:50:19 UTC).
DEFAULT_TLE = (
    "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753\n"
    "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667"
)

def mlt_from_gsm(x, y):
    """Magnetic local time (hours, 0-24) for a GSM position (x, y)."""
    if x == 0 and y == 0:
        return 12.0  # on Z axis: undefined azimuth; noon by convention
    return (12.0 - math.degrees(math.atan2(y, x)) / 15.0) % 24.0

def _surface_grid(points, n_theta, n_phi):
    """Flat row-major surface list -> (X, Y, Z) 2D arrays (n_theta x n_phi)."""
    arr = np.array(points, dtype=float).reshape(n_theta, n_phi, 3)
    return arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

def earth_grid(n_theta=20, n_phi=36):
    th = np.linspace(0, np.pi, n_theta); ph = np.linspace(0, 2*np.pi, n_phi, endpoint=False)
    T, P = np.meshgrid(th, ph, indexing="ij")
    return np.cos(T), np.sin(T)*np.cos(P), np.sin(T)*np.sin(P)  # x,y,z

def surface_grids(p_dyn, bz, n_theta=25, n_phi=36):
    mx, my, mz = _surface_grid(magnetopause_surface(p_dyn, bz, n_theta, n_phi), n_theta, n_phi)
    bx, by, bz_ = _surface_grid(bow_shock_surface(p_dyn, bz, n_theta, n_phi), n_theta, n_phi)
    return {"magnetopause": (mx, my, mz), "bow_shock": (bx, by, bz_)}

def _trace_one(params, seed, step=0.3, max_steps=160, r_min=1.05, r_max=35.0):
    """RK2 trace along +/-B from seed; returns list of points."""
    def direction(p):
        b = total_field(p[0], p[1], p[2], imf=params.imf, p_dyn=params.p_dyn, dst_nt=params.dst_nt)
        n = math.sqrt(sum(c*c for c in b))
        return None if n < 1e-9 else tuple(c/n for c in b)
    def walk(sign):
        pts, p = [], tuple(float(v) for v in seed)
        for _ in range(max_steps):
            d = direction(p)
            if d is None: break
            q = tuple(p[i] + sign*step*d[i] for i in range(3))
            if math.sqrt(sum(c*c for c in q)) < r_min or math.sqrt(sum(c*c for c in q)) > r_max: break
            pts.append(q); p = q
        return pts
    return list(reversed(walk(-1))) + [tuple(float(v) for v in seed)] + walk(1)

def field_lines(drivers, n_lines=8, **kw):
    p_dyn = dynamic_pressure_npa(drivers["n_cm3"], drivers["v_kms"])
    params = ExternalFieldParams(imf=(drivers["bx"], drivers["by"], drivers["bz"]), p_dyn=p_dyn)
    lines = []
    for k in range(n_lines):
        phi = 2*math.pi*k/n_lines
        seed = (1.8*math.sin(math.radians(35))*math.cos(phi),
                1.8*math.sin(math.radians(35))*math.sin(phi), 1.8*math.cos(math.radians(35)))
        pts = _trace_one(params, seed, **kw)
        if len(pts) >= 2:
            lines.append([[round(v, 4) for v in p] for p in pts])
    return lines

def orbit_track(tle=DEFAULT_TLE, now=None, window_min=30, step_min=2, r_mp=None, drivers=None):
    from sim.sgp4_orbit import propagate_time_series
    now = now or datetime.now(timezone.utc)
    pts = propagate_time_series(tle, start=now-timedelta(minutes=window_min),
                              end=now+timedelta(minutes=window_min),
                              step=timedelta(minutes=step_min), r_mp_re=r_mp)
    out = []
    for p in pts:
        x, y, z = p.gsm_re
        out.append({"time": p.time.isoformat(), "gsm": [round(v, 4) for v in (x, y, z)],
                    "mlt": round(mlt_from_gsm(x, y), 3), "regime": p.regime, "r_mp": round(p.r_mp_re, 3)})
    return out

def fetch_drivers():
    """Live SWPC RTSW drivers; falls back to nominal values on failure."""
    try:
        wind = fetch_latest_valid(RTSW_WIND_URL, ["proton_density", "proton_speed"])
        mag = fetch_latest_valid(RTSW_MAG_URL, ["bx_gsm", "by_gsm", "bz_gsm"])
        d = {"n_cm3": float(wind["proton_density"]), "v_kms": float(wind["proton_speed"]),
             "bx": float(mag["bx_gsm"]), "by": float(mag["by_gsm"]), "bz": float(mag["bz_gsm"])}
        if not all(math.isfinite(v) for v in d.values()):
            raise ValueError("non-finite SWPC value")
        return {**d, "live": True, "time_tag": wind.get("time_tag")}
    except Exception as exc:
        return {**DEFAULT_DRIVERS, "live": False, "error": str(exc)}

def build_scene(drivers=None, tle=DEFAULT_TLE, **kw):
    drivers = dict(drivers) if drivers is not None else fetch_drivers()
    drivers.setdefault("live", False)
    p_dyn = dynamic_pressure_npa(drivers["n_cm3"], drivers["v_kms"])
    r_mp = subsolar_magnetopause_re(p_dyn, drivers["bz"])
    grids = surface_grids(p_dyn, drivers["bz"])
    def serialise(a): return np.round(a, 4).tolist()
    return {
        "drivers": drivers, "p_dyn_npa": round(p_dyn, 4), "r_mp_re": round(r_mp, 4),
        "earth": [serialise(a) for a in earth_grid()],
        "magnetopause": [serialise(a) for a in grids["magnetopause"]],
        "bow_shock": [serialise(a) for a in grids["bow_shock"]],
        "field_lines": field_lines(drivers),
        "orbit": orbit_track(tle=tle, r_mp=r_mp, drivers=drivers, **{k: v for k, v in kw.items() if k in ("now", "window_min", "step_min")}),
    }

def build_figure(drivers=None, **kw):
    import plotly.graph_objects as go
    scene = build_scene(drivers, **kw)
    fig = go.Figure()
    for name, colour, opacity in [("earth", "rgba(30,100,180,0.55)", 0.55),
                                 ("magnetopause", "rgba(255,120,40,0.35)", 0.35),
                                 ("bow_shock", "rgba(80,200,120,0.25)", 0.25)]:
        x, y, z = scene[name]
        fig.add_trace(go.Surface(x=x, y=y, z=z, colorscale=[[0, colour], [1, colour]],
                                 opacity=opacity, showscale=False, name=name))
    for i, line in enumerate(scene["field_lines"]):
        fig.add_trace(go.Scatter3d(x=[p[0] for p in line], y=[p[1] for p in line], z=[p[2] for p in line],
                                  mode="lines", name=f"field line {i}", line=dict(color="cyan", width=2)))
    orb = scene["orbit"]
    fig.add_trace(go.Scatter3d(x=[p["gsm"][0] for p in orb], y=[p["gsm"][1] for p in orb], z=[p["gsm"][2] for p in orb],
                              mode="markers+lines", name="orbit (MLT annotated)",
                              text=[f"MLT {p['mlt']:.1f}h {p['regime']}" for p in orb],
                              marker=dict(size=4, color="yellow"), line=dict(color="yellow")))
    fig.update_layout(title=f"Magnetopause / bow shock — P_dyn={scene['p_dyn_npa']} nPa, R_mp={scene['r_mp_re']} R_E (live={scene['drivers'].get('live')})",
                      scene=dict(xaxis_title="X GSM (R_E)", yaxis_title="Y GSM (R_E)", zaxis_title="Z GSM (R_E)",
                                 aspectmode="data"), margin=dict(l=0, r=0, t=40, b=0))
    return fig

if __name__ == "__main__":
    print(build_figure().to_json()[:200])
