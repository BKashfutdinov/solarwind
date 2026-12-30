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
