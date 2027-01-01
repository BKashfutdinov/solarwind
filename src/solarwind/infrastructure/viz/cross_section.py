"""Perpendicular cross-sections through Earth centre (GSM).

Planes (both through origin, sunward +X):
  * ``xz`` — meridional (X-Z, y=0): north/south cusps, plasma sheet
    in the equatorial (z~0) tail, radiation belts as circles.
  * ``xy`` — equatorial (X-Y, z=0): neutral/plasma sheet is the
    plane itself (z=0); cusps shown as their projection onto the plane.

Boundaries use the existing Shue/Fairfield surfaces
(``domain.models.external``); field lines are traced in-plane with
``total_field`` (IGRF + empirical external).  Solar-wind flow is
from the Sun (+X) toward -X.  All outputs are plain JSON-serialisable
dicts/lists of floats, so the web endpoint can return them directly.
"""
import math

from solarwind.domain.models.fields import dynamic_pressure_npa, subsolar_magnetopause_re
from solarwind.domain.types import normalize_drivers
from solarwind.domain.models.external import (
    shue_magnetopause_radius, bow_shock_subsolar_re,
    is_inside_magnetopause, is_inside_bow_shock,
    slice_contours_dict, trace_field_line,
)

PLANES = ("xz", "xy", "yz")
# Van Allen belts (schematic radii, R_E) — rings centred on Earth.
BELT_RADII = (1.5, 2.5, 3.5, 4.5)
PLASMA_SHEET_X0 = -8.0   # tailward onset (matches tail-sheet switch)
PLASMA_SHEET_X1 = -20.0
PLASMA_SHEET_HALF_THICKNESS = 1.0


def _validate_plane(plane):
    if plane not in PLANES:
        raise ValueError(f"plane must be one of {PLANES}, got {plane!r}")
    return plane


def _validate_drivers(p_dyn, bz_nt):
    if not math.isfinite(p_dyn) or p_dyn <= 0:
        raise ValueError(f"p_dyn must be > 0, got {p_dyn!r}")
    if not math.isfinite(bz_nt) or abs(bz_nt) > 200.0:
        raise ValueError(f"bz_nt must be within +/-200 nT, got {bz_nt!r}")


def _slice_contours(plane, p_dyn, bz_nt, n=72):
    """All boundary contours for ``plane``; single assembly in ``domain.models.external.slice_contours_dict``."""
    _validate_plane(plane)
    _validate_drivers(p_dyn, bz_nt)
    return slice_contours_dict(plane, p_dyn, bz_nt, n=n)


def slice_plane(plane, p_dyn, bz_nt, n=72):
    """Slice contours for ``plane``: ``{"earth", "magnetopause", "bow_shock"}``."""
    return _slice_contours(plane, p_dyn, bz_nt, n=n)


def slice_yz(p_dyn, bz_nt, n=72):
    """Y-Z terminator (X=0) slice contours; see ``_slice_contours``."""
    return slice_plane("yz", p_dyn, bz_nt, n=n)


def contour(plane, p_dyn, bz_nt, n=72, kind="magnetopause"):
    """One boundary contour for ``plane``; delegates to ``slice_contours_dict``."""
    _validate_plane(plane)
    _validate_drivers(p_dyn, bz_nt)
    return slice_contours_dict(plane, p_dyn, bz_nt, n=n)[kind]


def radiation_belts(plane, n=72):
    """Radiation-belt rings (circles in the plane) at BELT_RADII."""
    _validate_plane(plane)
    axis = "z" if plane == "xz" else "y"
    belts = []
    for r in BELT_RADII:
        belts.append({"radius_re": r,
                     "label": f"radiation belt {r:.1f} R_E",
                     "x": [round(r * math.cos(2 * math.pi * i / n), 4) for i in range(n)],
                     axis: [round(r * math.sin(2 * math.pi * i / n), 4) for i in range(n)]})
    return belts


def plasma_sheet(plane):
    """Plasma sheet (thick band) and neutral sheet (z~0 line) in the tail.

    In xz: a band around z=0, x in [-20, -8].  In xy the sheet is
    the plane itself (z=0); the band is represented in-plane by the
    x-interval [-20, -8] at y=0, with the same thickness metadata.
    """
    _validate_plane(plane)
    axis = "z" if plane == "xz" else "y"
    # Polygon: top edge (x0->x1), bottom edge (x1->x0).
    sheet = {"x_min": PLASMA_SHEET_X1, "x_max": PLASMA_SHEET_X0,
             "half_thickness_re": PLASMA_SHEET_HALF_THICKNESS,
             "axis": axis,
             "polygon_x": [PLASMA_SHEET_X0, PLASMA_SHEET_X1, PLASMA_SHEET_X1, PLASMA_SHEET_X0],
             "polygon_" + axis: [PLASMA_SHEET_HALF_THICKNESS, PLASMA_SHEET_HALF_THICKNESS,
                                -PLASMA_SHEET_HALF_THICKNESS, -PLASMA_SHEET_HALF_THICKNESS]}
    neutral = {"x": [PLASMA_SHEET_X1, PLASMA_SHEET_X0],
               axis: [0.0, 0.0], "other_coord": 0.0,
               "label": "neutral sheet (z~0)"}
    return sheet, neutral


def cusps(plane, p_dyn, bz_nt):
    """Cusp markers on the magnetopause at ~65 deg from +X (both sides).

    In xz these are the north/south cusps; in xy they are the
    projection of the cusps onto the equatorial plane.
    """
    _validate_plane(plane)
    _validate_drivers(p_dyn, bz_nt)
    axis = "z" if plane == "xz" else "y"
    out = []
    for sign, label in ((1, "north"), (-1, "south")):
        a = sign * math.radians(65.0)
        r = shue_magnetopause_radius(a, p_dyn, bz_nt)
        out.append({"label": f"{label} cusp", "x": round(r * math.cos(a), 4),
                    axis: round(r * math.sin(a), 4), "radius_re": round(r, 4)})
    return out


def solar_wind_arrows(plane, x_start=18.0, length=4.0):
    """Solar-wind flow arrows: start at +X (Sun), pointing to -X."""
    _validate_plane(plane)
    axis = "z" if plane == "xz" else "y"
    arrows = []
    for t in (-8.0, -4.0, 0.0, 4.0, 8.0):
        arrows.append({"start": {"x": x_start, axis: t},
                        "end": {"x": x_start - length, axis: t},
                        "direction": "-x", "label": "solar wind"})
    return arrows


def regime_at(x, transverse, plane, p_dyn, bz_nt):
    """Regime of a point in ``plane`` (transverse = z for xz, y for xy)."""
    _validate_plane(plane)
    _validate_drivers(p_dyn, bz_nt)
    if plane == "yz":
        pos = (0.0, x, transverse)  # x here is y; transverse is z
    elif plane == "xz":
        pos = (x, 0.0, transverse)
    else:
        pos = (x, transverse, 0.0)
    if math.hypot(x, transverse) < 1.0:
        return "inside_earth"
    if is_inside_magnetopause(*pos, p_dyn, bz_nt):
        return "magnetosphere"
    if is_inside_bow_shock(*pos, p_dyn, bz_nt):
        return "magnetotail_or_sheath"
    return "solar_wind"


def regime_polygons(plane, p_dyn, bz_nt, n=72):
    """Shading polygons: earth / magnetosphere / sheath / solar wind."""
    contours = _slice_contours(plane, p_dyn, bz_nt, n=n)
    mp, bs = contours["magnetopause"], contours["bow_shock"]
    return {"earth": contours["earth"], "magnetosphere": mp, "magnetosheath": bs,
            "solar_wind": bs, "bow_shock": bs, "magnetopause": mp}


def _trace_in_plane(plane, seed, imf, p_dyn, dst_nt, step=0.3, max_steps=120):
    """In-plane trace via shared ``trace_field_line`` (re-projecting
    the other coordinate to exactly 0)."""
    project = (lambda q: (q[0], q[1], 0.0)) if plane == "xy" else (lambda q: (q[0], 0.0, q[2]))
    return trace_field_line(seed, imf=imf, p_dyn=p_dyn, dst_nt=dst_nt,
                            step=step, max_steps=max_steps, project=project)


def field_lines_2d(plane, imf=(0.0, 0.0, 0.0), p_dyn=2.0, dst_nt=0.0, n_lines=8, **kw):
    """Field lines traced in ``plane`` from seeds at r=1.8, lat 35 deg.

    Returns ``{"x": [...], "axis": [...]}`` per line; the other
    coordinate is identically 0 (verified in tests).
    """
    _validate_plane(plane)
    _validate_drivers(p_dyn, imf[2])
    axis = "z" if plane == "xz" else "y"
    lines = []
    for k in range(n_lines):
        phi = 2.0 * math.pi * k / n_lines
        # Seed: polar angle 35 deg from +Z, azimuth phi in X-Y.
        seed_xy = (1.8 * math.sin(math.radians(35)) * math.cos(phi),
                   1.8 * math.sin(math.radians(35)) * math.sin(phi),
                   1.8 * math.cos(math.radians(35)))
        seed = (seed_xy[0], 0.0, seed_xy[2]) if plane == "xz" else (seed_xy[0], seed_xy[2], 0.0)
        pts = _trace_in_plane(plane, seed, imf, p_dyn, dst_nt, **kw)
        if len(pts) >= 2:
            lines.append({"x": [round(p[0], 4) for p in pts],
                          axis: [round(p[2] if plane == "xz" else p[1], 4) for p in pts]})
    return lines



def characteristic_points(plane="xz", drivers=None, p_dyn=None, bz_nt=None):
    """Expected solar-wind values at characteristic plane points.

    Points lie in ``plane`` (fixed coordinate 0): subsolar (+X at R_mp),
    dawn/dusk (0, +/-R_mp, 0), north/south (0, 0, +/-R_mp), tail
    (-20, 0, 0), magnetosphere (0.5*R_mp, 0, 0) and Earth centre.
    Values come from ``domain.environment.local_environment`` under the
    supplied drivers, so shielded points report n/V=None and sheath
    points the attenuated local values.
    """
    from solarwind.domain.environment import local_environment
    _validate_plane(plane)
    drivers = normalize_drivers(drivers)
    p_dyn = float(p_dyn if p_dyn is not None else dynamic_pressure_npa(drivers.n_cm3, drivers.v_kms))
    bz_nt = float(bz_nt if bz_nt is not None else drivers.bz)
    _validate_drivers(p_dyn, bz_nt)
    r_mp = subsolar_magnetopause_re(p_dyn, bz_nt)
    candidates = [
        ("subsolar", (r_mp, 0.0, 0.0)), ("dawn", (0.0, -r_mp, 0.0)),
        ("dusk", (0.0, r_mp, 0.0)), ("north", (0.0, 0.0, r_mp)),
        ("south", (0.0, 0.0, -r_mp)), ("tail", (-20.0, 0.0, 0.0)),
        ("magnetosphere", (0.5 * r_mp, 0.0, 0.0)), ("earth", (0.0, 0.0, 0.0)),
    ]
    fixed = {"xz": 1, "xy": 2, "yz": 0}[plane]
    out = []
    for name, gsm in candidates:
        if gsm[fixed] != 0.0:
            continue
        env = local_environment(gsm, drivers, r_mp)
        out.append({
            "name": name, "label": name, "gsm_re": [float(v) for v in gsm],
            "point": [float(gsm[{"x": 0, "y": 1, "z": 2}[plane[0]]]),
                      float(gsm[{"x": 0, "y": 1, "z": 2}[plane[1]]])],
            "n_cm3": round(float(env.local_n_cm3), 4) if env.local_n_cm3 is not None else None,
            "v_kms": round(float(env.local_v_kms), 4) if env.local_v_kms is not None else None,
            "bz_nt": round(float(env.local_bz_nt), 4),
            "p_dyn_npa": round(float(env.local_p_dyn_npa), 4) if env.local_p_dyn_npa is not None else None,
            "regime": env.regime, "source_tag": env.source_tag,
            "lag_min": round(float(env.lag_min), 4),
        })
    return out


def build_cross_section(plane="xz", drivers=None, p_dyn=None, bz_nt=None,
                       imf=None, dst_nt=0.0, n_lines=8, n_points=72, libration_point_gsm=None):
    """Full JSON-serialisable cross-section dict for one plane."""
    _validate_plane(plane)
    drivers = normalize_drivers(drivers)
    p_dyn = float(p_dyn if p_dyn is not None else dynamic_pressure_npa(drivers.n_cm3, drivers.v_kms))
    bz_nt = float(bz_nt if bz_nt is not None else drivers.bz)
    _validate_drivers(p_dyn, bz_nt)
    imf = tuple(imf if imf is not None else (drivers.bx, drivers.by, bz_nt))
    sheet, neutral = plasma_sheet(plane)
    return {
        "plane": plane,
        "axes": {"x": "X (sunward)", "y": "Y (dusk)" if plane == "xy" else "Z (north)",
                 "other_coord": 0.0},
        "p_dyn_npa": round(p_dyn, 4), "bz_gsm_nt": round(bz_nt, 4),
        "r_mp_re": round(subsolar_magnetopause_re(p_dyn, bz_nt), 4),
        "bow_shock_subsolar_re": round(bow_shock_subsolar_re(p_dyn, bz_nt), 4),
        **_slice_contours(plane, p_dyn, bz_nt, n=n_points),
        "radiation_belts": radiation_belts(plane, n=n_points),
        "plasma_sheet": sheet, "neutral_sheet": neutral,
        "cusps": cusps(plane, p_dyn, bz_nt),
        "solar_wind_arrows": solar_wind_arrows(plane),
        "field_lines": field_lines_2d(plane, imf=imf, p_dyn=p_dyn, dst_nt=dst_nt,
                                       n_lines=n_lines),
        "regimes": regime_polygons(plane, p_dyn, bz_nt, n=n_points),
        "characteristic_points": characteristic_points(plane, drivers=drivers, p_dyn=p_dyn, bz_nt=bz_nt),
        "libration_point_gsm": libration_point_gsm,
        "earth_magnetosphere_inset": {"center_re": [0.0, 0.0, 0.0], "r_mp_re": round(subsolar_magnetopause_re(p_dyn, bz_nt), 4), "scale": "mini-inset (Earth/magnetosphere at origin)"} if libration_point_gsm else None,
    }


def plot_cross_section(plane="xz", out="cross_section.png", **kw):
    """Matplotlib rendering (Agg) of one cross-section plane."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = build_cross_section(plane, **kw)
    # Keys come from the unified contour dicts themselves, so yz
    # (y/z) renders through the same code as xz/xy (x/z, x/y).
    def _keys(d):
        return ("y", "z") if "x" not in d else ("x", "z" if "z" in d else "y")
    def _plot(d):
        a, b = _keys(d); return d[a], d[b]
    # Contours use their own keys; plasma sheet / cusps / arrows
    # use the plane transverse axis (z for xz, y otherwise).
    axis = "z" if plane == "xz" else "y"
    fig, ax = plt.subplots(figsize=(8, 8))
    # Regime shading: sheath = bow shock fill, magnetosphere = mp fill.
    ax.fill(*_plot(data["bow_shock"]), color="#4fc3f7", alpha=0.15, label="solar wind / sheath")
    ax.fill(*_plot(data["magnetopause"]), color="#2fd67e", alpha=0.15, label="magnetosphere")
    ax.fill(*_plot(data["earth"]), color="#1e64b4", alpha=0.6, label="Earth")
    for belt in data["radiation_belts"]:
        ax.plot(*_plot(belt), color="#ffd166", lw=1, linestyle="--", label=belt["label"])
    ax.plot(*_plot(data["magnetopause"]), color="#ff8c1a", label="magnetopause")
    ax.plot(*_plot(data["bow_shock"]), color="#2fd67e", linestyle="--", label="bow shock")
    # Plasma sheet (polygon) + neutral sheet (line).
    ps = data["plasma_sheet"]
    ax.fill(ps["polygon_x"], ps["polygon_" + axis], color="#ff5a5a", alpha=0.3, label="plasma sheet")
    ax.plot(data["neutral_sheet"]["x"], data["neutral_sheet"][axis], color="#ff5a5a", label="neutral sheet")
    for line in data["field_lines"]:
        ax.plot(*_plot(line), color="cyan", lw=1, label="field line")
    for c in data["cusps"]:
        ax.plot([c["x"]], [c[axis]], "o", color="white", markersize=6, label=c["label"])
    for arr in data["solar_wind_arrows"]:
        ax.annotate("", xy=(arr["end"]["x"], arr["end"][axis]),
                     xytext=(arr["start"]["x"], arr["start"][axis]),
                     arrowprops=dict(color="#4fc3f7", lw=1.5))
    ax.set_xlabel("X (R_E)"); ax.set_ylabel(f"{axis.upper()} (R_E)")
    ax.set_title(f"Cross-section {plane.upper()} — R_mp={data['r_mp_re']:.2f} R_E")
    ax.axis("equal"); ax.legend(loc="upper right", fontsize=8)
    fig.savefig(out); print(f"saved {out}")
    return data
