"""Schematic (modelled, not SPICE/SGP4) Sun-Earth L1 halo and libration-transfer tracks.

Thin legacy facade over ``libration``: the single canonical L1 distance
is ``libration.SUN_EARTH_L1_RE`` (235.0 R_E), the halo state, the
time-window validation and the time-grid generation all live in
``libration``.  This module only preserves the historical public names
(``L1_RE``, ``HALO_AXES_RE``, ``HALO_PERIOD_HOURS``, ``_halo_state``,
``halo_point``, ``propagate_halo``, ``libration_transfer_point``,
``propagate_libration_transfer``) and delegates to ``libration``.
"""
from solarwind.application.sim.libration import (
    SUN_EARTH_L1_RE as L1_RE,
    DEFAULT_HALO_AXES_RE as HALO_AXES_RE,
    DEFAULT_HALO_PERIOD_DAYS,
    _halo_state as _libration_halo_state,
    _validate_window,
    _iter_times,
    halo_point as _libration_halo_point,
    transfer_point as _libration_transfer_point,
)
from solarwind.domain.coords.time_frames import _as_utc

HALO_PERIOD_HOURS = DEFAULT_HALO_PERIOD_DAYS * 24.0


def _halo_state(elapsed_s):
    """Legacy one-arg halo state at ``elapsed_s`` about L1 (235 R_E)."""
    return _libration_halo_state((L1_RE, 0.0, 0.0), HALO_AXES_RE, elapsed_s,
                                 DEFAULT_HALO_PERIOD_DAYS)


def halo_point(start, dt, r_mp_re=10.0, **kw):
    """Single halo ``OrbitPoint`` at ``dt`` (delegates to ``libration.halo_point``)."""
    return _libration_halo_point(start, dt, r_mp_re=r_mp_re, **kw)


def propagate_halo(start, end=None, step=None, times=None, r_mp_re=10.0, **kw):
    """Halo track; window validation / time grid via ``libration`` helpers."""
    start = _as_utc(start)
    if end is not None:
        end = _as_utc(end)
    _validate_window(start, end, step, times)
    return [halo_point(start, t, r_mp_re=r_mp_re, **kw)
            for t in _iter_times(start, end, step, times)]


def libration_transfer_point(start, dt, r_mp_re=10.0, perigee_re=1.066,
                             apogee_re=235.0, transfer_hours=96.0, phase_deg=0.0):
    """Single transfer ``OrbitPoint`` at ``dt`` (delegates to ``libration``)."""
    return _libration_transfer_point(
        start, dt, duration_days=float(transfer_hours) / 24.0,
        perigee_re=perigee_re, distance_re=float(apogee_re),
        phase_deg=phase_deg, r_mp_re=r_mp_re)


def propagate_libration_transfer(start, end=None, step=None, times=None,
                                 r_mp_re=10.0, **kw):
    """Transfer track; window validation / time grid via ``libration`` helpers."""
    start = _as_utc(start)
    if end is not None:
        end = _as_utc(end)
    _validate_window(start, end, step, times)
    return [libration_transfer_point(start, t, r_mp_re=r_mp_re, **kw)
            for t in _iter_times(start, end, step, times)]
