"""3D magnetosphere scene backend (Plotly data, no web server).

This module only turns an *already serialized* scene dict into a
Plotly figure, or takes a ready ``Scene`` object plus caller-supplied
``serializer`` / ``scene_builder`` callbacks. It imports nothing from
``solarwind.application`` (or any upper layer): callers own scene
construction and serialization and pass them in. Legacy re-exports
of ``scene_builder`` / ``swpc`` helpers were removed with the
deprecated ``plot3d_shim`` module; import those names from their
real homes (``solarwind.application.scene_builder`` /
``solarwind.infrastructure.ingest.swpc``).
"""
import math

import plotly.graph_objects as go

__all__ = ["_build_figure_from_scene", "build_figure", "build_figure_html"]

REGIME_COLORS = {
    "magnetosphere": "#2fd67e",
    "magnetotail_or_sheath": "#ff8c1a",
    "solar_wind": "#4fc3f7",
    "inside_earth": "#ff5a5a",
}



def _axis_range_from_orbit(orb, preset_range, margin=45.0):
    """Widen ``preset_range`` only if an orbit point lies outside it.

    The preset is kept verbatim when the whole orbit fits (so LEO
    stays ``(-25, 25)`` and the L1 preset stays ``(-280, 280)``);
    when a point exceeds a bound, that bound is moved to the
    extreme point +/- ``margin`` (so L1 at +235 R_E is never
    clipped by a legacy ``(-260, 40)`` axis).
    """
    if not orb:
        return tuple(float(v) for v in preset_range)
    lo, hi = float(preset_range[0]), float(preset_range[1])
    xs = [float(p["gsm_re"][0]) for p in orb]
    if min(xs) < lo:
        lo = min(xs) - margin
    if max(xs) > hi:
        hi = max(xs) + margin
    return (lo, hi)

def _yz_range_from_orbit(orb, preset_yz, margin=45.0):
    if not orb:
        return tuple(float(v) for v in preset_yz)
    lo, hi = float(preset_yz[0]), float(preset_yz[1])
    vals = [float(p["gsm_re"][1]) for p in orb] + [float(p["gsm_re"][2]) for p in orb]
    if min(vals) < lo:
        lo = min(vals) - margin
    if max(vals) > hi:
        hi = max(vals) + margin
    return (lo, hi)

def _require_serialized_scene(scene):
    if not isinstance(scene, dict):
        raise TypeError(
            "expected an already-serialized scene dict; "
            "serialize the scene in the caller (e.g. serialize_scene) "
            "and pass the dict here"
        )
    return scene


def _orbit_customdata(p, idx):
    """Per-point customdata so hover/click can set the UI idx."""
    return [idx, p.get("regime", ""), p.get("source_tag", ""),
            p.get("local_n_cm3"), p.get("local_v_kms"), p.get("local_p_dyn_npa"),
            p.get("local_bz_nt"), p.get("lag_min"), p.get("condition_note", "")]

def _build_figure_from_scene(scene):
    """Build a Plotly figure from an already-serialized scene dict."""
    scene = _require_serialized_scene(scene)
    fig = go.Figure()

    def surf(name, colour, opacity):
        if name in scene:
            x, y, z = scene[name]
            fig.add_trace(go.Surface(
                x=x, y=y, z=z,
                colorscale=[[0, colour], [1, colour]],
                opacity=opacity, showscale=False, name=name,
                showlegend=(name in ("magnetopause", "bow_shock")),
            ))

    surf("earth", "rgba(30,100,180,0.55)", 0.55)
    surf("magnetopause", "rgba(255,120,40,0.35)", 0.35)
    surf("bow_shock", "rgba(80,200,120,0.25)", 0.25)
    fig.add_trace(go.Scatter3d(
        x=[0, 0], y=[0, 0], z=[-1.5, 1.5], mode="lines",
        name="dipole_axis",
        line=dict(color="white", dash="dash", width=2), showlegend=False,
    ))

    meta = scene.get("field_line_meta", [])
    seen_open = seen_closed = False
    for i, line in enumerate(scene.get("field_lines", [])):
        m = meta[i] if i < len(meta) else {}
        is_open = bool(m.get("open"))
        show = (is_open and not seen_open) or (not is_open and not seen_closed)
        if is_open:
            seen_open = True
        else:
            seen_closed = True
        fig.add_trace(go.Scatter3d(
            x=[p[0] for p in line], y=[p[1] for p in line],
            z=[p[2] for p in line], mode="lines",
            name="Open field lines" if is_open else "Closed field lines",
            line=dict(color=m.get("color", "cyan"), width=2,
                      dash=m.get("dash", "solid")),
            showlegend=show,
            hovertemplate="x %{x:.1f} y %{y:.1f} z %{z:.1f}",
        ))

    orb = scene.get("orbit", [])
    kind = scene.get("orbit_kind", "")
    if kind in ("l1_transfer", "libration_transfer"):
        fig.add_trace(go.Scatter3d(
            x=[p["gsm_re"][0] for p in orb], y=[p["gsm_re"][1] for p in orb],
            z=[p["gsm_re"][2] for p in orb], mode="markers+lines",
            name="transfer_phase", marker=dict(size=3, color="#ff8c1a"),
            line=dict(color="#ff8c1a", width=3, dash="dash"), showlegend=True,
        ))
    elif kind in ("halo", "l1_halo", "l2_halo", "eml1_halo"):
        fig.add_trace(go.Scatter3d(
            x=[p["gsm_re"][0] for p in orb], y=[p["gsm_re"][1] for p in orb],
            z=[p["gsm_re"][2] for p in orb], mode="markers+lines",
            name="halo_phase", marker=dict(size=3, color="#e056e8"),
            line=dict(color="#e056e8", width=3, dash="solid"), showlegend=True,
        ))

    ts = scene.get("timestamp_utc", "")
    past = [p for p in orb if p["time"] <= ts]
    future = [p for p in orb if p["time"] > ts]
    if past:
        fig.add_trace(go.Scatter3d(
            x=[p["gsm_re"][0] for p in past], y=[p["gsm_re"][1] for p in past],
            z=[p["gsm_re"][2] for p in past], mode="markers+lines",
            name="orbit", marker=dict(size=3, color="rgba(120,120,120,0.6)"),
            line=dict(color="rgba(120,120,120,0.6)", width=2),
            showlegend=True,
            hovertemplate="x %{x:.1f} y %{y:.1f} z %{z:.1f}",
        ))
    if future:
        fig.add_trace(go.Scatter3d(
            x=[p["gsm_re"][0] for p in future],
            y=[p["gsm_re"][1] for p in future],
            z=[p["gsm_re"][2] for p in future], mode="markers+lines",
            name="orbit_future", marker=dict(size=3, color="gray"),
            showlegend=False, line=dict(color="gray", width=2, dash="dash"),
        ))

    def _seg(run):
        if len(run) >= 2:
            fig.add_trace(go.Scatter3d(
                x=[p["gsm_re"][0] for p in run], y=[p["gsm_re"][1] for p in run],
                z=[p["gsm_re"][2] for p in run], mode="lines",
                name=f"orbit_segment_{run[0]['regime']}",
                line=dict(color=REGIME_COLORS.get(run[0]["regime"], "yellow"),
                          width=3),
                showlegend=False,
            ))

    run = []
    for p in orb:
        if run and run[-1]["regime"] != p["regime"]:
            _seg(run)
            run = []
        run.append(p)
    if run:
        _seg(run)

    if orb:
        fig.add_trace(go.Scatter3d(x=[p["gsm_re"][0] for p in orb], y=[p["gsm_re"][1] for p in orb],
                                   z=[p["gsm_re"][2] for p in orb], mode="markers", name="orbit_points",
                                   marker=dict(size=4, color="rgba(255,255,255,0.9)"),
                                   customdata=[_orbit_customdata(p, i) for i, p in enumerate(orb)],
                                   hovertemplate="idx %{customdata[0]} %{customdata[1]} n %{customdata[3]} v %{customdata[4]} Pdyn %{customdata[5]} Bz %{customdata[6]} lag %{customdata[7]}<extra>%{customdata[2]}</extra>", showlegend=False))
    if orb:
        now_idx = 0
        for i, p in enumerate(orb):
            if p["time"] <= ts:
                now_idx = i
        np_ = orb[now_idx]
        fig.add_trace(go.Scatter3d(
            x=[np_["gsm_re"][0]], y=[np_["gsm_re"][1]],
            z=[np_["gsm_re"][2]], mode="markers", name="NOW",
            marker=dict(size=8, color="yellow"),
            text=[f"{np_['time']} MLT {np_.get('mlt', np_.get('mlt_h'))} {np_['regime']}"],
            hovertemplate="NOW %{text}", showlegend=False,
        ))
        v = np_.get("velocity_gsm_kms", [0, 0, 0])
        fig.add_trace(go.Scatter3d(
            x=[np_["gsm_re"][0], np_["gsm_re"][0] + v[0] * 0.05],
            y=[np_["gsm_re"][1], np_["gsm_re"][1] + v[1] * 0.05],
            z=[np_["gsm_re"][2], np_["gsm_re"][2] + v[2] * 0.05],
            mode="lines", name="velocity",
            line=dict(color="#ff5a5a", width=3), showlegend=False,
        ))

    bs = scene.get("slice_xz", {}).get("bow_shock", {})
    if bs.get("x"):
        fig.add_trace(go.Scatter3d(
            x=bs["x"], y=[0] * len(bs["x"]), z=bs["z"], mode="lines",
            name="bow_shock_contour", line=dict(color="#2fd67e", width=2),
            showlegend=False,
        ))

    fig.add_trace(go.Scatter3d(
        x=[16, 25], y=[0, 0], z=[0, 0], mode="lines",
        name="sun_arrow", line=dict(color="#ffd166", width=1),
        showlegend=False, hovertemplate="+X Sun",
    ))

    scale = (scene.get("scale") or "auto").lower()
    sr = scene.get("scene_range_re") or 25.0
    # Prefer the serialized preset ranges when present (they are the
    # source of truth for the preset; e.g. L1 presets carry
    # (-280, 280) / (-65, 65)); fall back to the scale presets.
    preset_x = scene.get("x_range_re") or (-25.0, 25.0)
    preset_yz = scene.get("yz_range_re") or (-25.0, 25.0)
    if scale == "near":
        x_range, yz_range = (-20.0, 20.0), (-20.0, 20.0)
    elif scale == "leo":
        x_range, yz_range = (-20.0, 20.0), (-20.0, 20.0)
    elif scale == "lunar":
        x_range, yz_range = (-75.0, 25.0), (-65.0, 65.0)
    elif scale == "l1":
        # L1 zone: must cover +235 R_E (L1) with margin on both sides
        # and -235 R_E (L2 / halo extent).  Never fall back to the
        # old (-260, 40) / (-40, 40) which clipped +235.
        x_range = _axis_range_from_orbit(orb, (-280.0, 280.0))
        yz_range = _yz_range_from_orbit(orb, (-65.0, 65.0))
    elif scale == "auto" and sr >= 280.0:
        # Auto for L1/libration/halo presets: preset range, expanded
        # to the actual orbit extent + margin.
        x_range = _axis_range_from_orbit(orb, preset_x)
        yz_range = _yz_range_from_orbit(orb, preset_yz)
    elif scale == "auto" and sr >= 260.0:
        x_range = _axis_range_from_orbit(orb, preset_x)
        yz_range = _yz_range_from_orbit(orb, preset_yz)
    elif scale == "auto" and sr >= 70.0:
        if "x_range_re" in scene:
            x_range = _axis_range_from_orbit(orb, preset_x)
            yz_range = _yz_range_from_orbit(orb, preset_yz)
        else:
            x_range, yz_range = (-75.0, 25.0), (-65.0, 65.0)
    elif scale == "auto":
        # Auto (default): never clip the orbit; expand the preset
        # range to the orbit extent + margin.
        x_range = _axis_range_from_orbit(orb, preset_x)
        yz_range = _yz_range_from_orbit(orb, preset_yz)
    else:
        x_range, yz_range = (-25.0, 25.0), (-25.0, 25.0)
    # Safety net: any explicit scale (near/leo/lunar) whose preset
    # would clip an orbit point is widened to cover it + margin.
    if scale in ("near", "leo", "lunar") and orb:
        x_range = _axis_range_from_orbit(orb, x_range)
        yz_range = _yz_range_from_orbit(orb, yz_range)

    if scene.get("moon_marker_gsm"):
        mm = scene["moon_marker_gsm"]
        ring_r = math.hypot(mm[0], mm[1]) or 60.3
        ring = [(math.cos(a) * ring_r, math.sin(a) * ring_r, 0.0)
                for a in [2 * math.pi * i / 72 for i in range(73)]]
        fig.add_trace(go.Scatter3d(
            x=[r[0] for r in ring], y=[r[1] for r in ring],
            z=[r[2] for r in ring], mode="lines", name="moon_ring",
            line=dict(color="#cdd6e4", width=1), showlegend=False,
        ))
        fig.add_trace(go.Scatter3d(
            x=[mm[0]], y=[mm[1]], z=[mm[2]], mode="markers",
            name="moon_marker", marker=dict(size=5, color="#e8eef5"),
            showlegend=False, text=["Moon ~60.3 R_E"],
            hovertemplate="Moon %{text}",
        ))

    if scene.get("libration_point_gsm"):
        mm = scene["libration_point_gsm"]
        fig.add_trace(go.Scatter3d(
            x=[mm[0]], y=[mm[1]], z=[mm[2]], mode="markers",
            name="libration_point_gsm",
            marker=dict(size=7, color="#ffd166", symbol="diamond"),
            text=[f"L1/L2 {mm[0]:.1f} R_E"],
            hovertemplate="L1/L2 %{text}", showlegend=False,
        ))
        if scene.get("orbit_kind") in ("halo", "l1_halo", "l2_halo", "eml1_halo") and orb:
            fig.add_trace(go.Scatter3d(
                x=[p["gsm_re"][0] for p in orb],
                y=[p["gsm_re"][1] for p in orb],
                z=[p["gsm_re"][2] for p in orb], mode="lines",
                name="halo_loop",
                line=dict(color="#e056e8", width=2, dash="solid"),
                showlegend=False,
            ))

    # Reference orbits layer (default off/dashed when show_all_orbits off;
    # always present in data as dashed grey contours for the toggle).
    for ref in scene.get("reference_orbits", []):
        pts = ref.get("points", [])
        if pts:
            fig.add_trace(go.Scatter3d(
                x=[p[0] for p in pts], y=[p[1] for p in pts],
                z=[p[2] for p in pts], mode="lines",
                name=f"reference_{ref.get('id', 'orbit')}",
                line=dict(color="grey", width=1, dash="dash"),
                showlegend=False,
                hovertemplate=ref.get("label", "reference"),
            ))

    if scene.get("show_all_orbits"):
        for ref in scene.get("reference_orbits", []):
            pts = ref.get("points", [])
            if pts:
                fig.add_trace(go.Scatter3d(
                    x=[p[0] for p in pts], y=[p[1] for p in pts],
                    z=[p[2] for p in pts], mode="lines",
                    name=f"show_all_{ref.get('id', 'orbit')}",
                    line=dict(color="white", width=1, dash="dash"),
                    showlegend=False,
                ))

    fig.update_layout(
        title=f"Telemetry Cockpit — P_dyn={scene.get('p_dyn_npa')} nPa, "
              f"R_mp={scene.get('r_mp_re')} R_E",
        showlegend=True,
        legend=dict(
            title="Orange=magnetopause · green/dashed=shock/open lines",
            x=0.5, y=0.02, orientation="h", xanchor="center",
            yanchor="bottom", font=dict(size=10),
        ),
        paper_bgcolor="#05070d", plot_bgcolor="#05070d",
        scene=dict(
            xaxis_title="+X Sun", yaxis_title="+Y Dusk",
            zaxis_title="+Z North", aspectmode="data",
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.0)),
            xaxis=dict(showbackground=False, range=x_range,
                       gridcolor="#223", zerolinecolor="#334",
                       tickcolor="#334"),
            yaxis=dict(showbackground=False, range=yz_range,
                       gridcolor="#223", zerolinecolor="#334",
                       tickcolor="#334"),
            zaxis=dict(showbackground=False, range=yz_range,
                       gridcolor="#223", zerolinecolor="#334",
                       tickcolor="#334"),
        ),
        margin=dict(l=0, r=0, t=60, b=40),
    )
    return fig


def build_figure(scene=None, serializer=None, scene_builder=None,
                 drivers=None, drivers_provider=None, **kw):
    """Build a figure from a ready scene, or via caller callbacks.

    * ``scene``: an already-serialized scene ``dict`` (used directly), or
      a ready ``Scene`` object, in which case ``serializer`` must be
      supplied (e.g. ``serialize_scene``).
    * ``scene is None``: ``scene_builder`` (e.g. ``build_scene``) and
      ``serializer`` are both required; ``scene_builder`` is called as
      ``scene_builder(drivers=drivers, drivers_provider=drivers_provider,
      **kw)`` and its result is passed to ``serializer``.
    """
    if isinstance(scene, dict):
        return _build_figure_from_scene(scene)
    if scene is not None:
        if serializer is None:
            raise TypeError(
                "build_figure requires a serializer callback for a "
                "non-dict Scene (e.g. serialize_scene)"
            )
        return _build_figure_from_scene(serializer(scene))
    if scene_builder is None:
        raise TypeError(
            "build_figure requires a scene_builder callback when no "
            "ready scene is given (e.g. scene_builder=build_scene)"
        )
    if serializer is None:
        raise TypeError(
            "build_figure requires a serializer callback from the upper "
            "layer (e.g. serialize_scene); pass serializer=serialize_scene"
        )
    if not callable(scene_builder):
        raise TypeError("scene_builder must be callable")
    return _build_figure_from_scene(
        serializer(scene_builder(drivers=drivers,
                                drivers_provider=drivers_provider, **kw))
    )


def build_figure_html(scene, include_plotlyjs="local"):
    """HTML for an already-serialized scene dict (see _build_figure_from_scene)."""
    return _build_figure_from_scene(
        _require_serialized_scene(scene)
    ).to_html(full_html=False, include_plotlyjs=include_plotlyjs)


# No __main__ demo: infrastructure must not import application. Callers
# (CLI/web) pass scene_builder/serializer callbacks to build_figure.
