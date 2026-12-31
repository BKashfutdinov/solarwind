"""L1/L2 libration-point transfers and halo orbits (schematic, not SPICE/SGP4).

GSM coordinates: +X sunward, +Y dusk, +Z north; positions in R_E.
Sun-Earth defaults (single canonical value, shared by ``scene_builder``):
``SUN_EARTH_L1_RE = 235.0`` (L1 ~+235 R_E) and ``SUN_EARTH_L2_RE = -235.0``
(L2 ~-235 R_E). The 260 R_E figure seen in scene viewports
(``scene_range_re``/``x_range_re``) is only a display range, not the
L1 distance; every L1/L2 track, marker and reference contour uses 235 R_E.
Earth-Moon (schematic Moon along +X): L1 ~+51.2 R_E (between Earth and
Moon at 60.3 R_E), L2 ~+69.3 R_E (beyond the Moon).

``generate_libration_transfer`` is a smooth Kepler-ellipse arc from a
near-Earth perigee to the libration-point neighbourhood; the half-period
is ``duration_days`` (apogee reached after ``duration_days``).
``generate_halo_orbit`` is a parametric Richardson/Lissajous-like halo:
  x = centre + Ax*cos(theta), y = Ay*sin(theta), z = Az*sin(2*theta)
with analytic GSM velocities and period ``period_days``.
Both return lists of ``OrbitPoint`` (same shape as ``sgp4_orbit`` /
``lunar_transfer`` results).
"""
import math
from datetime import timedelta

from solarwind.domain.coords.gsm import classify_orbit_point
from solarwind.domain.coords.time_frames import _as_utc
from solarwind.domain.types import OrbitPoint
from solarwind.application.sim.lunar_transfer import _state

SUN_EARTH_L1_RE = 235.0
SUN_EARTH_L2_RE = -235.0
EARTH_MOON_L1_RE = 51.2
EARTH_MOON_L2_RE = 69.3
MOON_RE = 60.3
DEFAULT_PERIGEE_RE = 1.066
DEFAULT_DURATION_DAYS = 4.0
DEFAULT_HALO_AXES_RE = (12.0, 15.0, 8.0)  # Ax, Ay, Az
DEFAULT_HALO_PERIOD_DAYS = 180.0

_SYSTEMS = ("sun_earth", "earth_moon")
_POINTS = ("L1", "L2")


def libration_point_gsm(system="sun_earth", point="L1", distance_re=None):
    """GSM (x, y, z) in R_E of a libration point.

    ``distance_re`` overrides the magnitude (sign is fixed by the point /
    system: Sun-Earth L1 is sunward (+X), L2 anti-sunward (-X);
    Earth-Moon L1/L2 are along +X, the schematic Earth->Moon direction).
    """
    if system not in _SYSTEMS:
        raise ValueError(f"system must be one of {_SYSTEMS}, got {system!r}")
    if point not in _POINTS:
        raise ValueError(f"point must be one of {_POINTS}, got {point!r}")
    if system == "sun_earth":
        default = SUN_EARTH_L1_RE if point == "L1" else SUN_EARTH_L2_RE
        sign = 1.0 if point == "L1" else -1.0
    else:
        default = EARTH_MOON_L1_RE if point == "L1" else EARTH_MOON_L2_RE
        sign = 1.0
    if distance_re is None:
        return (default, 0.0, 0.0)
    if float(distance_re) <= 0:
        raise ValueError(f"distance_re must be > 0, got {distance_re!r}")
    return (sign * float(distance_re), 0.0, 0.0)


def _phase_for_target(target_x):
    """Kepler arc from lunar _state: perigee at +X by default, apogee at -X.
    Apogee must land on target_x, so rotate 180 deg if target is +X."""
    return 180.0 if target_x > 0 else 0.0


def _make_point(start, dt, gsm, vel, r_mp_re):
    return OrbitPoint(time=dt, eci_km=gsm, velocity_km_s=vel, velocity_gsm_kms=vel,
                     ecef_re=gsm, gsm_re=gsm, r_mp_re=float(r_mp_re),
                     regime=classify_orbit_point(*gsm, float(r_mp_re)))


def _validate_window(start, end, step, times):
    if times is not None:
        return "times"
    if step is None:
        if end is not None:
            raise ValueError("end given without step: provide step or times")
        return "single"
    if not isinstance(step, timedelta) or step <= timedelta(0):
        raise ValueError(f"step must be a positive timedelta, got {step!r}")
    if end is None:
        return "single"
    if end < start:
        raise ValueError("end before start")
    return "range"


def _iter_times(start, end, step, times):
    if times is not None:
        return [_as_utc(t) for t in times]
    if end is None or step is None:
        return [start]
    t, out = start, []
    while t <= end:
        out.append(t); t += step
    return out


def generate_libration_transfer(start=None, end=None, step=None, times=None, *,
                               system="sun_earth", point="L1", duration_days=DEFAULT_DURATION_DAYS,
                               perigee_re=DEFAULT_PERIGEE_RE, distance_re=None, phase_deg=None,
                               r_mp_re=10.0, **kw):
    """Smooth transfer arc from near-Earth perigee to an L1/L2 neighbourhood.

    ``duration_days`` is the half-period: apogee (the libration point)
    is reached after ``duration_days``. Accepts ``start`` (required
    unless ``times`` given), plus ``end``/``step``/``times`` like the
    other generators. ``duration`` (days) is accepted as an alias.
    """
    if "duration" in kw:
        duration_days = kw.pop("duration")
    if kw:
        raise TypeError(f"unexpected kwargs: {sorted(kw)}")
    if duration_days is None or float(duration_days) <= 0:
        raise ValueError(f"duration_days must be > 0, got {duration_days!r}")
    if perigee_re < 1.0:
        raise ValueError(f"perigee_re must be >= 1.0, got {perigee_re!r}")
    target = libration_point_gsm(system, point, distance_re)
    apogee = abs(target[0])
    if apogee <= perigee_re:
        raise ValueError(f"libration distance ({apogee}) must exceed perigee_re ({perigee_re})")
    if start is None:
        if times is None:
            raise ValueError("start is required (or provide times)")
        start = _as_utc(times[0])
    start = _as_utc(start)
    if end is not None:
        end = _as_utc(end)
    _validate_window(start, end, step, times)
    if phase_deg is None:
        phase_deg = _phase_for_target(target[0])
    transfer_hours = float(duration_days) * 24.0
    out = []
    for t in _iter_times(start, end, step, times):
        elapsed = (t - start).total_seconds()
        if elapsed < 0:
            raise ValueError(f"time {t} is before start {start}")
        gsm, vel = _state(elapsed, float(perigee_re), float(apogee), transfer_hours, float(phase_deg))
        out.append(_make_point(start, t, gsm, vel, r_mp_re))
    return out


def _halo_state(centre, axes, elapsed_s, period_days):
    Ax, Ay, Az = axes
    period_s = float(period_days) * 86400.0
    theta = 2 * math.pi * (elapsed_s % period_s) / period_s
    omega = 2 * math.pi / period_s
    gsm = (centre[0] + Ax * math.cos(theta),
           centre[1] + Ay * math.sin(theta),
           centre[2] + Az * math.sin(2 * theta))
    vel = (-Ax * omega * math.sin(theta), Ay * omega * math.cos(theta),
           2 * Az * omega * math.cos(2 * theta))
    return gsm, vel


def generate_halo_orbit(start=None, end=None, step=None, times=None, *,
                       system="sun_earth", point="L1", Ax=DEFAULT_HALO_AXES_RE[0],
                       Ay=DEFAULT_HALO_AXES_RE[1], Az=DEFAULT_HALO_AXES_RE[2],
                       period_days=DEFAULT_HALO_PERIOD_DAYS, distance_re=None,
                       r_mp_re=10.0, **kw):
    """Parametric 3D halo (Richardson/Lissajous-like) around an L1/L2 point.

    ``Ax``/``Ay``/``Az`` are semi-axes (R_E); ``period`` (days) is an
    alias for ``period_days``. Returns a list of ``OrbitPoint``.
    """
    if "period" in kw:
        period_days = kw.pop("period")
    if "axes" in kw:
        Ax, Ay, Az = kw.pop("axes")
    if kw:
        raise TypeError(f"unexpected kwargs: {sorted(kw)}")
    if float(period_days) <= 0:
        raise ValueError(f"period_days must be > 0, got {period_days!r}")
    if Ax <= 0 or Ay <= 0 or Az <= 0:
        raise ValueError(f"halo axes Ax, Ay, Az must be > 0, got {(Ax, Ay, Az)}")
    centre = libration_point_gsm(system, point, distance_re)
    if start is None:
        if times is None:
            raise ValueError("start is required (or provide times)")
        start = _as_utc(times[0])
    start = _as_utc(start)
    if end is not None:
        end = _as_utc(end)
    _validate_window(start, end, step, times)
    out = []
    for t in _iter_times(start, end, step, times):
        elapsed = (t - start).total_seconds()
        if elapsed < 0:
            raise ValueError(f"time {t} is before start {start}")
        gsm, vel = _halo_state(centre, (float(Ax), float(Ay), float(Az)), elapsed, float(period_days))
        out.append(_make_point(start, t, gsm, vel, r_mp_re))
    return out


def halo_point(start, dt, *, system="sun_earth", point="L1", Ax=DEFAULT_HALO_AXES_RE[0],
               Ay=DEFAULT_HALO_AXES_RE[1], Az=DEFAULT_HALO_AXES_RE[2],
               period_days=DEFAULT_HALO_PERIOD_DAYS, distance_re=None, r_mp_re=10.0):
    """Single halo ``OrbitPoint`` at ``dt``."""
    return generate_halo_orbit(start, times=[dt], system=system, point=point,
                               Ax=Ax, Ay=Ay, Az=Az, period_days=period_days,
                               distance_re=distance_re, r_mp_re=r_mp_re)[0]


def transfer_point(start, dt, **kw):
    """Single transfer ``OrbitPoint`` at ``dt``."""
    return generate_libration_transfer(start, times=[dt], **kw)[0]
