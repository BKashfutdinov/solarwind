import math
MODES = ("min", "max", "random", "given")
SATELLITE_PRESETS = {
    "cube_sat_3u": {"label": "CubeSat 3U", "mass_kg": 4.0, "length_m": 0.10, "width_m": 0.10, "height_m": 0.30, "panel_count": 2, "panel_area_m2": 0.02, "panel_angle_deg": 45.0, "cr": 1.35, "pressure_n_per_m2": 1.0, "alpha_deg": 0.0, "beta_deg": 0.0},
    "leo_bus": {"label": "LEO bus (ISS-class)", "mass_kg": 1500.0, "length_m": 2.5, "width_m": 2.5, "height_m": 2.0, "panel_count": 2, "panel_area_m2": 20.0, "panel_angle_deg": 30.0, "cr": 1.35, "pressure_n_per_m2": 1.0, "alpha_deg": 0.0, "beta_deg": 0.0},
    "geo_comms": {"label": "GEO comms satellite", "mass_kg": 2500.0, "length_m": 2.0, "width_m": 2.0, "height_m": 1.5, "panel_count": 2, "panel_area_m2": 25.0, "panel_angle_deg": 0.0, "cr": 1.4, "pressure_n_per_m2": 1.0, "alpha_deg": 0.0, "beta_deg": 0.0},
}
def _flow(alpha_deg, beta_deg):
    a = math.radians(alpha_deg); b = math.radians(beta_deg)
    return (math.cos(b) * math.cos(a), math.cos(b) * math.sin(a), math.sin(b))
def _faces(length, width, height):
    return [("+X", (1.0, 0.0, 0.0), width * height), ("-X", (-1.0, 0.0, 0.0), width * height), ("+Y", (0.0, 1.0, 0.0), length * height), ("-Y", (0.0, -1.0, 0.0), length * height), ("+Z", (0.0, 0.0, 1.0), length * width), ("-Z", (0.0, 0.0, -1.0), length * width)]
def compute_satellite_card(mass_kg, length_m, width_m, height_m, panel_count=0, panel_area_m2=0.0, panel_angle_deg=0.0, cr=1.35, pressure_n_per_m2=1.0, mode="given", alpha_deg=0.0, beta_deg=0.0):
    if mass_kg <= 0: raise ValueError("mass_kg must be > 0")
    if length_m <= 0 or width_m <= 0 or height_m <= 0: raise ValueError("body dimensions must be > 0")
    if panel_count < 0: raise ValueError("panel_count must be >= 0")
    if panel_area_m2 < 0: raise ValueError("panel_area_m2 must be >= 0")
    if not (0.5 <= cr <= 2.0): raise ValueError("cr must be in [0.5, 2.0]")
    if pressure_n_per_m2 < 0: raise ValueError("pressure_n_per_m2 must be >= 0")
    if not (0.0 <= panel_angle_deg <= 180.0): raise ValueError("panel_angle_deg must be in [0, 180]")
    if not (0.0 <= alpha_deg <= 360.0): raise ValueError("alpha_deg must be in [0, 360]")
    if not (-90.0 <= beta_deg <= 90.0): raise ValueError("beta_deg must be in [-90, 90]")
    if mode not in MODES: raise ValueError("mode must be one of min/max/random/given")
    faces = _faces(length_m, width_m, height_m)
    body_surface = sum(a for _, _, a in faces)
    total_panel_area = panel_count * panel_area_m2
    panel_contrib = total_panel_area * max(0.0, math.cos(math.radians(panel_angle_deg)))
    if mode == "random":
        body_aeff = body_surface / 4.0; panel_aeff = total_panel_area / 4.0
        a_eff = (body_surface + total_panel_area) / 4.0
        face_detail = [{"name": n, "area_m2": a, "projection_m2": 0.0, "irradiated": False} for n, _, a in faces]
        note = "Random orientation: A_eff = A_surf/4 (Cauchy mean projected area of a convex body; panels counted once, one-sided). Approximation - panel articulation and non-convexity are not modelled."
    else:
        if mode == "given":
            u = _flow(alpha_deg, beta_deg)
            body_aeff = sum(a * max(0.0, sum(n[i] * u[i] for i in range(3))) for _, n, a in faces)
        elif mode == "min": body_aeff = min(a for _, _, a in faces)
        else: body_aeff = max(a for _, _, a in faces)
        a_eff = body_aeff + panel_contrib; panel_aeff = panel_contrib
        extremal = (min(faces, key=lambda f: f[2]) if mode == "min" else max(faces, key=lambda f: f[2]))
        face_detail = []
        for n, normal, a in faces:
            if mode == "given": proj = a * max(0.0, sum(normal[i] * u[i] for i in range(3)))
            elif n == extremal[0]: proj = a
            else: proj = 0.0
            face_detail.append({"name": n, "area_m2": a, "projection_m2": proj, "irradiated": proj > 0})
        note = ("Min/Max are orientation extrema along a body axis (upper estimate for Max); panels use panel_angle relative to the flow.") if mode != "given" else "Given angles: u from alpha (azimuth from +X) and beta (elevation); per-face projection A*max(0, n.u)."
    return {"mass_kg": mass_kg, "length_m": length_m, "width_m": width_m, "height_m": height_m, "panel_count": panel_count, "panel_area_m2": panel_area_m2, "panel_total_area_m2": total_panel_area, "panel_angle_deg": panel_angle_deg, "cr": cr, "pressure_n_per_m2": pressure_n_per_m2, "mode": mode, "alpha_deg": alpha_deg, "beta_deg": beta_deg, "flow_unit": _flow(alpha_deg, beta_deg), "body_surface_m2": body_surface, "total_surface_m2": body_surface + total_panel_area, "body_a_eff_m2": body_aeff, "panel_a_eff_m2": panel_aeff, "a_eff_m2": a_eff, "a_eff_per_kg_m2_per_kg": a_eff / mass_kg, "acceleration_m_s2": pressure_n_per_m2 * cr * a_eff / mass_kg, "faces": face_detail, "note": note}
def satellite_preset(name):
    if name not in SATELLITE_PRESETS: raise ValueError(f"unknown satellite preset {name!r}; choices: {sorted(SATELLITE_PRESETS)}")
    return dict(SATELLITE_PRESETS[name])
