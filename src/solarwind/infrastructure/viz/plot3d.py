"""3D magnetosphere scene backend (Plotly data, no web server).

Data builders live in ``solarwind.application.scene_builder``; this
module adds the Plotly figure on top of ``build_scene`` and re-exports
the scene-builder API for backwards compatibility.
"""
from solarwind.application.scene_builder import (  # noqa: F401
    DEFAULT_DRIVERS, DEFAULT_TLE, mlt_from_gsm, _surface_grid, earth_grid,
    surface_grids, _trace_one, field_lines, orbit_track, fetch_drivers,
    build_scene,
)
from solarwind.infrastructure.ingest.swpc import fetch_latest_valid  # noqa: F401


def _build_figure_from_scene(scene):
    """Single scene path: build Plotly figure from a build_scene dict."""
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
                                   line=dict(color=m.get("color", "cyan"), width=2, dash=m.get("dash", "solid")), showlegend=False))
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
                                       line=dict(color=REGIME_COLORS.get(run[0]["regime"], "yellow"), width=3), showlegend=False))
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
    bs = scene.get("slice_xz", {}).get("bow_shock", {})
    if bs.get("x"):
        fig.add_trace(go.Scatter3d(x=bs["x"], y=[0]*len(bs["x"]), z=bs["z"], mode="lines",
                                   name="bow_shock_contour", line=dict(color="#2fd67e", width=2)))
    r_mp = scene.get('r_mp_re') or 10.0
    rng = (-1.6 * r_mp, 1.6 * r_mp)
    fig.update_layout(title=f"Telemetry Cockpit — P_dyn={scene.get('p_dyn_npa')} nPa, R_mp={scene.get('r_mp_re')} R_E",
                      showlegend=False, paper_bgcolor="#05070d", plot_bgcolor="#05070d",
                      scene=dict(xaxis_title="+X Sun", yaxis_title="+Y Dusk", zaxis_title="+Z North",
                                 aspectmode="data", camera=dict(eye=dict(x=1.5, y=1.5, z=1.0)),
                                 xaxis=dict(range=rng, gridcolor="#223", zerolinecolor="#334"),
                                 yaxis=dict(range=rng, gridcolor="#223", zerolinecolor="#334"),
                                 zaxis=dict(range=rng, gridcolor="#223", zerolinecolor="#334")),
                      margin=dict(l=0, r=0, t=40, b=0))
    return fig


def build_figure(drivers=None, **kw):
    """Backward-compatible: build_scene then the single scene path."""
    return _build_figure_from_scene(build_scene(drivers, **kw))


REGIME_COLORS = {"magnetosphere": "#2fd67e", "magnetotail_or_sheath": "#ff8c1a",
                 "solar_wind": "#4fc3f7", "inside_earth": "#ff5a5a"}

def build_figure_html(scene, include_plotlyjs="local"):
    return _build_figure_from_scene(scene).to_html(full_html=False, include_plotlyjs=include_plotlyjs)


if __name__ == "__main__":
    print(build_figure().to_json()[:200])
