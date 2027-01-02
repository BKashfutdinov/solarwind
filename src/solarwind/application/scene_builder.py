"""Scene data backend (no web server).

Extracted from the former 3D viz backend: surfaces, field lines, orbit track +
MLT and live SWPC drivers. ``infrastructure/viz/threejs`` builds the Three.js scene
figures on top of a caller-supplied ``build_scene`` callback.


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
import math

from datetime import datetime, timedelta, timezone
import numpy as np

from solarwind.domain.models.fields import dynamic_pressure_npa, subsolar_magnetopause_re
from solarwind.domain.models.external import (
    magnetopause_surface, bow_shock_surface, total_field, ExternalFieldParams,
    build_slice, trace_field_line,
)
from solarwind.domain.types import Drivers, DriversProvider, normalize_drivers, FieldLineMeta, OrbitPointView, Contour, Slice, Scene

from solarwind.application.orbit_catalog import (
    DEFAULT_TLE, TLE_PRESETS, ORBIT_PRESETS, ORBIT_KINDS, LUNAR_WINDOW_HOURS, LUNAR_STEP_HOURS, EPHEMERIS_LABELS, WINDOW_MINUTES, tle_for_preset, orbit_preset, step_for_window, orbit_kind_for_preset, supported_windows_min, suggested_window_minutes, step_for_lunar_window,
)

DEFAULT_DRIVERS = {"n_cm3": 5.0, "v_kms": 400.0, "bx": 0.0, "by": 0.0, "bz": 0.0}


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
    """Thin wrapper over shared ``trace_field_line`` (ExternalFieldParams)."""
    return trace_field_line(seed, imf=params.imf, p_dyn=params.p_dyn,
                             dst_nt=params.dst_nt, step=step,
                             max_steps=max_steps, r_min=r_min, r_max=r_max)


def _field_lines_and_meta(drivers, n_lines=8, p_dyn=None, **kw):
    """Single trace: return (lines, meta) computed in one pass.

    ``p_dyn`` is computed once here when not supplied; callers that
    already computed it (e.g. ``build_scene``) pass it in so it is
    not recomputed.  ``field_lines`` / ``field_line_meta`` are thin
    wrappers over this single tracing place.
    """
    drivers = normalize_drivers(drivers)
    if p_dyn is None:
        p_dyn = dynamic_pressure_npa(drivers.n_cm3, drivers.v_kms)
    params = ExternalFieldParams(imf=(drivers.bx, drivers.by, drivers.bz), p_dyn=p_dyn)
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
            lines.append(tuple(tuple(float(v) for v in p) for p in pts))
            meta.append(FieldLineMeta(bz_nt=float(bz_mid), open=bool(is_open),
                         color="#ff8c1a" if bz_mid < 0 else "#2fd67e",
                         dash="dash" if is_open else "solid"))
    return lines, meta

def field_lines(drivers, n_lines=8, p_dyn=None, **kw):
    """Thin wrapper: lines from the single ``_field_lines_and_meta`` trace."""
    return _field_lines_and_meta(drivers, n_lines=n_lines, p_dyn=p_dyn, **kw)[0]

def field_line_meta(drivers, n_lines=8, p_dyn=None, **kw):
    """Thin wrapper: meta from the single ``_field_lines_and_meta`` trace."""
    return _field_lines_and_meta(drivers, n_lines=n_lines, p_dyn=p_dyn, **kw)[1]


def _annotate_env(view, drivers, r_mp):
    """Attach local environment fields to an OrbitPointView."""
    from solarwind.domain.environment import local_environment
    env = local_environment(view.gsm_re, drivers, r_mp)
    return OrbitPointView(time=view.time, gsm_re=view.gsm_re, mlt=view.mlt,
        regime=env.regime, r_mp=view.r_mp, r_re=view.r_re, alt_re=view.alt_re,
        velocity_gsm_kms=view.velocity_gsm_kms, source_tag=env.source_tag,
        lag_min=env.lag_min, local_n_cm3=env.local_n_cm3, local_v_kms=env.local_v_kms,
        local_p_dyn_npa=env.local_p_dyn_npa, local_bz_nt=env.local_bz_nt,
        condition_note=env.condition_note)

def lunar_orbit_track(now=None, window_hours=24, step_hours=2, r_mp=None,
                     drivers=None, perigee_re=1.066, apogee_re=60.3, transfer_hours=96.0, phase_deg=0.0):
    """Lunar-transfer track from perigee at now-window_hours to now+window_hours."""
    from solarwind.application.sim.lunar_transfer import propagate_lunar_transfer, moon_marker_gsm
    drivers = normalize_drivers(drivers)
    now = now or datetime.now(timezone.utc)
    if r_mp is None:
        r_mp = subsolar_magnetopause_re(dynamic_pressure_npa(drivers.n_cm3, drivers.v_kms), drivers.bz)
    start = now - timedelta(hours=window_hours)
    pts = propagate_lunar_transfer(start, end=now + timedelta(hours=window_hours),
                                  step=timedelta(hours=step_hours), perigee_re=perigee_re,
                                  apogee_re=apogee_re, transfer_hours=transfer_hours,
                                  phase_deg=phase_deg, r_mp_re=r_mp)
    out = []
    for i, p in enumerate(pts):
        x, y, z = p.gsm_re
        r = math.sqrt(x*x+y*y+z*z)
        out.append(_annotate_env(OrbitPointView(time=p.time, gsm_re=(x, y, z), mlt=mlt_from_gsm(x, y),
                    regime=p.regime, r_mp=p.r_mp_re, r_re=r, alt_re=r-1.0,
                    velocity_gsm_kms=p.velocity_gsm_kms), drivers, r_mp))
    return out, moon_marker_gsm(apogee_re=apogee_re, phase_deg=phase_deg)

def orbit_track(tle=DEFAULT_TLE, now=None, window_min=30, step_min=2, r_mp=None,
               drivers: Drivers | dict | None = None):
    """Orbit track; regime classification uses the typed ``Drivers``.

    ``drivers`` is normalized via ``normalize_drivers`` (``Drivers``,
    mapping, or ``as_dict()`` object; ``None`` is nominal defaults).  When ``r_mp`` is not given, the
    magnetopause standoff is derived from the drivers
    (``dynamic_pressure_npa(n_cm3, v_kms)`` + ``subsolar_magnetopause_re``),
    so changing the drivers changes the regimes, instead of the
    parameter being silently ignored.
    """
    from solarwind.application.sim.sgp4_orbit import propagate_time_series
    drivers = normalize_drivers(drivers)
    now = now or datetime.now(timezone.utc)
    if r_mp is None:
        p_dyn = dynamic_pressure_npa(drivers.n_cm3, drivers.v_kms)
        r_mp = subsolar_magnetopause_re(p_dyn, drivers.bz)
    pts = propagate_time_series(tle, start=now-timedelta(minutes=window_min),
                              end=now+timedelta(minutes=window_min),
                              step=timedelta(minutes=step_min), r_mp_re=r_mp)
    out = []
    for i, p in enumerate(pts):
        x, y, z = p.gsm_re
        d = tuple(p.velocity_gsm_kms[k] for k in range(3))
        r = math.sqrt(x*x+y*y+z*z)
        out.append(_annotate_env(OrbitPointView(time=p.time, gsm_re=(x, y, z), mlt=mlt_from_gsm(x, y),
                    regime=p.regime, r_mp=p.r_mp_re, r_re=r, alt_re=r-1.0,
                    velocity_gsm_kms=d), drivers, r_mp))
    return out

def slice_plane(plane, p_dyn, bz_nt, n=72):
    """Typed Slice for ``plane``; single assembly in ``domain.models.external.build_slice``."""
    if plane not in ("xz", "xy"):
        raise ValueError(f"plane must be one of ('xz', 'xy'), got {plane!r}")
    return build_slice(plane, p_dyn, bz_nt, n=n)


def slice_xz(p_dyn, bz_nt, n=72):
    """Thin wrapper: ``slice_plane("xz", ...)``."""
    return slice_plane("xz", p_dyn, bz_nt, n=n)

def slice_xy(p_dyn, bz_nt, n=72):
    """Thin wrapper: ``slice_plane("xy", ...)``."""
    return slice_plane("xy", p_dyn, bz_nt, n=n)

def slice_yz(p_dyn, bz_nt, n=72):
    """Y-Z terminator Slice; delegates to ``build_slice("yz", ...)``."""
    return build_slice("yz", p_dyn, bz_nt, n=n)


def yz_regime(y, z, p_dyn, bz_nt):
    """Regime of a Y-Z (X=0) point from rho = sqrt(Y^2+Z^2) vs current R_mp."""
    rho = math.hypot(y, z)
    if rho < 1.0: return "inside_earth"
    from solarwind.domain.models.external import shue_magnetopause_radius, bow_shock_radius
    if rho < shue_magnetopause_radius(math.pi / 2, p_dyn, bz_nt): return "magnetosphere"
    if rho < bow_shock_radius(math.pi / 2, p_dyn, bz_nt): return "magnetotail_or_sheath"
    return "solar_wind"

LONG_KINDS = ("lunar_transfer", "libration_transfer", "halo", "l1_transfer", "l1_halo", "l2_halo", "eml1_halo")
def _long_orbit_track(kind, now, window_hours, step_hours, drivers, r_mp, preset_name=None):
    from solarwind.application.sim.libration import generate_libration_transfer, generate_halo_orbit, libration_point_gsm
    start = now - timedelta(hours=window_hours)
    if kind == "lunar_transfer":
        return lunar_orbit_track(now=now, window_hours=window_hours, step_hours=step_hours, drivers=drivers)
    if kind in ("libration_transfer", "l1_transfer"):
        pts = generate_libration_transfer(start, end=now+timedelta(hours=window_hours), step=timedelta(hours=step_hours), point="L1", duration_days=4.0, r_mp_re=r_mp)
        marker = libration_point_gsm(system="sun_earth", point="L1")
    elif kind in ("halo", "l1_halo", "l2_halo", "eml1_halo"):
        if kind == "halo":
            pts = generate_halo_orbit(start, end=now+timedelta(hours=window_hours), step=timedelta(hours=step_hours), system="sun_earth", point="L1", r_mp_re=r_mp)
            marker = libration_point_gsm(system="sun_earth", point="L1")
        elif kind == "l1_halo":
            pts = generate_halo_orbit(start, end=now+timedelta(hours=window_hours), step=timedelta(hours=step_hours), system="sun_earth", point="L1", r_mp_re=r_mp)
            marker = libration_point_gsm(system="sun_earth", point="L1")
        elif kind == "l2_halo":
            pts = generate_halo_orbit(start, end=now+timedelta(hours=window_hours), step=timedelta(hours=step_hours), system="sun_earth", point="L2", r_mp_re=r_mp)
            marker = libration_point_gsm(system="sun_earth", point="L2")
        else:  # eml1_halo
            pts = generate_halo_orbit(start, end=now+timedelta(hours=window_hours), step=timedelta(hours=step_hours), system="earth_moon", point="L1", r_mp_re=r_mp)
            marker = libration_point_gsm(system="earth_moon", point="L1")
    out=[]
    for pt in pts:
        x,y,z=pt.gsm_re; r=math.sqrt(x*x+y*y+z*z)
        out.append(_annotate_env(OrbitPointView(time=pt.time, gsm_re=(x,y,z), mlt=mlt_from_gsm(x,y), regime=pt.regime, r_mp=pt.r_mp_re, r_re=r, alt_re=r-1.0, velocity_gsm_kms=pt.velocity_gsm_kms), drivers, r_mp))
    return out, marker

def reference_orbits(now=None, r_mp=None, drivers=None):
    """Dashed reference contours (schematic): GEO 6.6, Moon 60.3, L1 235 R_E."""
    def ring(r, n=72):
        return tuple((r*math.cos(2*math.pi*i/n), r*math.sin(2*math.pi*i/n), 0.0) for i in range(n+1))
    return (
        {"id":"geo","label":"GEO ~6.6 R_E","kind":"reference","radius_re":6.6,"points":ring(6.6)},
        {"id":"moon","label":"Moon ~60.3 R_E","kind":"reference","radius_re":60.3,"points":ring(60.3)},
        {"id":"l1","label":"L1 ~235 R_E","kind":"reference","radius_re":235.0,"points":ring(235.0)},
    )

def _custom_orbit_track(oid, now, window_min, step_min, drivers, r_mp):
    from solarwind.application.custom_orbits import get_custom_orbit, kepler_track
    spec = get_custom_orbit(oid)
    if spec["kind"] == "tle":
        return orbit_track(tle=spec["tle"], now=now, window_min=window_min, step_min=step_min, drivers=drivers)
    out = []
    for t, gsm, vel, regime in kepler_track(spec, now=now, window_min=window_min, step_min=step_min, r_mp=r_mp):
        r = math.sqrt(sum(v*v for v in gsm))
        out.append(_annotate_env(OrbitPointView(time=t, gsm_re=gsm, mlt=mlt_from_gsm(gsm[0], gsm[1]), regime=regime, r_mp=r_mp, r_re=r, alt_re=r-1.0, velocity_gsm_kms=vel), drivers, r_mp))
    return out

def build_scene(drivers=None, tle=DEFAULT_TLE, drivers_provider: DriversProvider | None = None, **kw):
    if drivers is None:
        if drivers_provider is None:
            raise ValueError('drivers required: pass drivers= or drivers_provider= (callers fetch live drivers)')
        if not callable(drivers_provider):
            raise TypeError('drivers_provider must be callable')
        drivers = drivers_provider()
    drivers = normalize_drivers(drivers)
    now = kw.get("now") or datetime.now(timezone.utc)
    orbit_name = kw.get("orbit", kw.get("tle_preset", kw.get("orbit_preset", "vanguard")))
    if "orbit" in kw and "tle_preset" in kw and kw["orbit"] != kw["tle_preset"]:
        raise ValueError(f"orbit and tle_preset disagree: {kw['orbit']!r} vs {kw['tle_preset']!r}")
    if isinstance(orbit_name, str) and orbit_name.startswith("custom:"):
        from solarwind.application.custom_orbits import custom_preset, get_custom_orbit
        _spec = get_custom_orbit(orbit_name); preset = custom_preset(orbit_name); orbit_kind = _spec["kind"]
    else:
        preset = orbit_preset(orbit_name); orbit_kind = preset["kind"]
    window_min = kw.get("window_min", kw.get("window_minutes", preset["windows_min"][0]))
    # Lunar: window_min may be minutes (1440/4320/7200) or window_hours kw.
    if orbit_kind in LONG_KINDS:
        window_hours = kw.get("window_hours", None)
        if window_hours is not None:
            if window_hours not in LUNAR_WINDOW_HOURS:
                raise ValueError(f"window_hours must be one of {LUNAR_WINDOW_HOURS}, got {window_hours!r}")
        elif window_min in (1440, 4320, 7200):
            window_hours = window_min // 60
        elif window_min in LUNAR_WINDOW_HOURS:
            window_hours = window_min
        else:
            raise ValueError(f"{orbit_kind} window must be 24/72/120 h (1440/4320/7200 min), got {window_min!r}")
        window_min = int(window_hours * 60)  # stored as minutes for serialization
        step_min = kw.get("step_min", int(step_for_lunar_window(window_hours) * 60))
        # tle arg ignored for lunar
        tle = None
    else:
        if window_min not in preset["windows_min"]:
            raise ValueError(f"window_min must be one of {preset['windows_min']}, got {window_min!r}")
        if isinstance(tle, str) and tle in TLE_PRESETS and "tle_preset" not in kw:
            tle = TLE_PRESETS[tle]
        if orbit_kind == "tle" and ("tle_preset" in kw or "orbit" in kw or "orbit_preset" in kw) and not (isinstance(orbit_name, str) and orbit_name.startswith("custom:")):
            tle = tle_for_preset(orbit_name)
        step_min = kw.get("step_min", step_for_window(window_min, orbit_name))
    p_dyn = dynamic_pressure_npa(drivers.n_cm3, drivers.v_kms)
    r_mp = subsolar_magnetopause_re(p_dyn, drivers.bz)
    grids = surface_grids(p_dyn, drivers.bz)
    moon_marker = None; libration_marker = None; orbit = None
    if orbit_kind in LONG_KINDS:
        orbit, _marker = _long_orbit_track(orbit_kind, now, window_hours,
            step_min // 60, drivers, r_mp, preset_name=orbit_name)
        if orbit_kind == "lunar_transfer":
            moon_marker = _marker
        else:
            libration_marker = _marker
    n_lines = kw.get("n_lines", 8)
    field_lines_list, field_line_meta_list = _field_lines_and_meta(drivers, n_lines=n_lines, p_dyn=p_dyn)
    return Scene(
        timestamp_utc=now, live=bool(drivers.live),
        dst_nt=float(drivers.dst_nt or 0.0),
        bz_gsm_nt=float(drivers.bz), drivers=drivers,
        p_dyn_npa=p_dyn, r_mp_re=r_mp,
        earth=earth_grid(), magnetopause=grids["magnetopause"], bow_shock=grids["bow_shock"],
        field_lines=tuple(field_lines_list), field_line_meta=tuple(field_line_meta_list),
        slice_xz=slice_plane("xz", p_dyn, drivers.bz), slice_xy=slice_plane("xy", p_dyn, drivers.bz), slice_yz=slice_yz(p_dyn, drivers.bz),
        window_min=window_min, step_min=step_min,
        tle_preset=orbit_name, orbit_kind=orbit_kind,
        supported_windows_min=preset["windows_min"],
        ephemeris_label=EPHEMERIS_LABELS.get(orbit_name, preset.get("ephemeris_label", orbit_name)),
        suggested_window_minutes=(preset["windows_min"][0] if isinstance(orbit_name, str) and orbit_name.startswith("custom:") else suggested_window_minutes(orbit_name, orbit_kind)),
        scene_range_re=preset.get("scene_range_re", 25.0),
        x_range_re=tuple(preset.get("x_range_re", (-25, 25))),
        yz_range_re=tuple(preset.get("yz_range_re", (-25, 25))),
        moon_marker_gsm=(moon_marker if orbit_kind == "lunar_transfer" else None),
        moon_orbit_gsm=(moon_marker if orbit_kind == "lunar_transfer" else None),
        reference_orbits=reference_orbits(now=now, r_mp=r_mp, drivers=drivers),
        show_all_orbits=bool(kw.get("show_all_orbits", False)),
        scale=kw.get("scale", "auto"),
        schematic=orbit_kind in ("libration_transfer", "halo", "lunar_transfer", "l1_transfer", "l1_halo", "l2_halo", "eml1_halo") or (isinstance(orbit_name, str) and orbit_name.startswith("custom:") and orbit_kind == "kepler"),
        libration_point_gsm=(libration_marker if orbit_kind in ("libration_transfer", "halo", "l1_transfer", "l1_halo", "l2_halo", "eml1_halo") else None),
        is_schematic_trajectory=orbit_kind in ("libration_transfer", "halo", "l1_transfer", "l1_halo", "l2_halo", "eml1_halo"),
        orbit=tuple(orbit if orbit_kind in LONG_KINDS else (
            _custom_orbit_track(orbit_name, now, window_min, step_min, drivers, r_mp) if isinstance(orbit_name, str) and orbit_name.startswith("custom:")
            else orbit_track(tle=tle, now=now, window_min=window_min, step_min=step_min, drivers=drivers))),
    )

