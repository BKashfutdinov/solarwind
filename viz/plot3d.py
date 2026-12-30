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
# Second preset: same epoch/period, inclination 23.2682 deg (checksum recomputed).
TLE_PRESETS = {
    "vanguard": DEFAULT_TLE,
    "low_inclination": (
        "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753\n"
        "2 00005  23.2682 348.7242 1859667 331.7664  19.3264 10.82419157413665"
    ),
}
WINDOW_MINUTES = (30, 120, 360)
def tle_for_preset(name="vanguard"):
    if name not in TLE_PRESETS:
        raise ValueError(f"unknown TLE preset {name!r}; choices: {sorted(TLE_PRESETS)}")
    return TLE_PRESETS[name]
def step_for_window(window_min):
    return {30: 2, 120: 5, 360: 15}.get(window_min, 2)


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
    lines = []; meta = []
    for k in range(n_lines):
        phi = 2*math.pi*k/n_lines
        seed = (1.8*math.sin(math.radians(35))*math.cos(phi),
                1.8*math.sin(math.radians(35))*math.sin(phi), 1.8*math.cos(math.radians(35)))
        pts = _trace_one(params, seed, **kw)
        if len(pts) >= 2:
            mid = pts[len(pts)//2]
            bz_mid = total_field(mid[0], mid[1], mid[2], imf=params.imf, p_dyn=params.p_dyn)[2]
            r_end = max(math.sqrt(sum(c*c for c in pts[0])), math.sqrt(sum(c*c for c in pts[-1])))
            is_open = r_end >= 10.0
            lines.append([[round(v, 4) for v in p] for p in pts])
            meta.append({"bz_nt": round(float(bz_mid), 4), "open": bool(is_open),
                         "color": "#ff8c1a" if bz_mid < 0 else "#2fd67e",
                         "dash": "dash" if is_open else "solid"})
    return lines
def field_line_meta(drivers, n_lines=8, **kw):
    # Recompute meta aligned with field_lines (kept separate so build_scene
    # can expose metadata without changing field_lines return contract).
    lines = field_lines(drivers, n_lines=n_lines, **kw)
    p_dyn = dynamic_pressure_npa(drivers["n_cm3"], drivers["v_kms"])
    params = ExternalFieldParams(imf=(drivers["bx"], drivers["by"], drivers["bz"]), p_dyn=p_dyn)
    out = []
    for line in lines:
        mid = line[len(line)//2]
        bz_mid = total_field(mid[0], mid[1], mid[2], imf=params.imf, p_dyn=params.p_dyn)[2]
        r_end = max(math.sqrt(sum(c*c for c in line[0])), math.sqrt(sum(c*c for c in line[-1])))
        is_open = r_end >= 10.0
        out.append({"bz_nt": round(float(bz_mid), 4), "open": bool(is_open),
                    "color": "#ff8c1a" if bz_mid < 0 else "#2fd67e",
                    "dash": "dash" if is_open else "solid"})
    return out

def orbit_track(tle=DEFAULT_TLE, now=None, window_min=30, step_min=2, r_mp=None, drivers=None):
    from sim.sgp4_orbit import propagate_time_series
    now = now or datetime.now(timezone.utc)
    pts = propagate_time_series(tle, start=now-timedelta(minutes=window_min),
                              end=now+timedelta(minutes=window_min),
                              step=timedelta(minutes=step_min), r_mp_re=r_mp)
    out = []
    for i, p in enumerate(pts):
        x, y, z = p.gsm_re
        # GSM velocity (km/s) by finite difference of GSM positions.
        if i == 0 and len(pts) > 1:
            dt_s = (pts[1].time - p.time).total_seconds(); d = tuple((pts[1].gsm_re[k]-p.gsm_re[k])*6378.135/dt_s for k in range(3))
        elif i == len(pts)-1 and len(pts) > 1:
            dt_s = (p.time - pts[i-1].time).total_seconds(); d = tuple((p.gsm_re[k]-pts[i-1].gsm_re[k])*6378.135/dt_s for k in range(3))
        else:
            d = tuple(p.velocity_km_s[k] for k in range(3))
        out.append({"time": p.time.isoformat(), "gsm": [round(v, 4) for v in (x, y, z)],
                    "gsm_re": [round(v, 4) for v in (x, y, z)],
                    "mlt": round(mlt_from_gsm(x, y), 3), "mlt_h": round(mlt_from_gsm(x, y), 3),
                    "regime": p.regime, "r_mp": round(p.r_mp_re, 3),
                    "r_re": round(math.sqrt(x*x+y*y+z*z), 4),
                    "alt_re": round(math.sqrt(x*x+y*y+z*z)-1.0, 4),
                    "velocity_gsm_kms": [round(v, 4) for v in d]})
    return out

def slice_xz(p_dyn, bz_nt, n=72):
    """Precomputed X-Z (y=0) contours: magnetopause, bow shock, Earth."""
    from models.external_field import shue_magnetopause_radius, bow_shock_radius
    th = [2*math.pi*i/n for i in range(n)]
    def contour(fn):
        return {"x": [round(fn(a)*math.cos(a), 4) for a in th],
                "z": [round(fn(a)*math.sin(a), 4) for a in th]}
    return {"magnetopause": contour(lambda a: shue_magnetopause_radius(a, p_dyn, bz_nt)),
            "bow_shock": contour(lambda a: bow_shock_radius(a, p_dyn, bz_nt)),
            "earth": {"x": [round(math.cos(a), 4) for a in th], "z": [round(math.sin(a), 4) for a in th]},
            "p_dyn_npa": round(p_dyn, 4), "bz_gsm_nt": round(bz_nt, 4)}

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
    now = kw.get("now") or datetime.now(timezone.utc)
    window_min = kw.get("window_min", 30)
    if window_min not in WINDOW_MINUTES:
        raise ValueError(f"window_min must be one of {WINDOW_MINUTES}, got {window_min!r}")
    if isinstance(tle, str) and tle in TLE_PRESETS and "tle_preset" not in kw:
        # bare preset name passed as tle
        tle = TLE_PRESETS[tle]
    if "tle_preset" in kw:
        tle = tle_for_preset(kw["tle_preset"])
    p_dyn = dynamic_pressure_npa(drivers["n_cm3"], drivers["v_kms"])
    r_mp = subsolar_magnetopause_re(p_dyn, drivers["bz"])
    grids = surface_grids(p_dyn, drivers["bz"])
    def serialise(a): return np.round(a, 4).tolist()
    n_lines = kw.get("n_lines", 8)
    return {
        "timestamp_utc": now.isoformat(), "live": bool(drivers.get("live", False)),
        "dst_nt": round(float(drivers.get("dst_nt", 0.0)), 4),
        "bz_gsm_nt": round(float(drivers["bz"]), 4),
        "drivers": drivers, "p_dyn_npa": round(p_dyn, 4), "r_mp_re": round(r_mp, 4),
        "earth": [serialise(a) for a in earth_grid()],
        "magnetopause": [serialise(a) for a in grids["magnetopause"]],
        "bow_shock": [serialise(a) for a in grids["bow_shock"]],
        "field_lines": field_lines(drivers, n_lines=n_lines),
        "field_line_meta": field_line_meta(drivers, n_lines=n_lines),
        "slice_xz": slice_xz(p_dyn, drivers["bz"]),
        "window_min": window_min, "step_min": kw.get("step_min", step_for_window(window_min)),
        "tle_preset": kw.get("tle_preset", "vanguard"),
        "orbit": orbit_track(tle=tle, now=now, window_min=window_min,
                             step_min=kw.get("step_min", step_for_window(window_min)),
                             r_mp=r_mp, drivers=drivers),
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
