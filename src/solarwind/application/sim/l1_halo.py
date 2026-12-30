"""Schematic (modelled, not SPICE/SGP4) Sun-Earth L1 halo and libration-transfer tracks.

L1 is at +235 R_E sunward (canonical ``libration.SUN_EARTH_L1_RE``;
260 R_E is only a scene viewport range). Halo: ellipse centred on L1,
semi-axes (12, 15, 8) R_E, period 180 d. Libration transfer: Kepler
ellipse perigee 1.066 -> apogee 235 R_E, half-period 96 h. Velocities
are GSM derivatives (analytic).
"""
import math
from datetime import timedelta
from solarwind.domain.coords.gsm import classify_orbit_point
from solarwind.domain.coords.time_frames import _as_utc
from solarwind.domain.types import OrbitPoint
from solarwind.application.sim.lunar_transfer import _state

from solarwind.application.sim.libration import SUN_EARTH_L1_RE as L1_RE
HALO_AXES_RE = (12.0, 15.0, 8.0)  # x, y, z semi-axes about L1
HALO_PERIOD_HOURS = 180.0 * 24.0

def _halo_state(elapsed_s):
    t = (elapsed_s % (HALO_PERIOD_HOURS*3600.0)) / (HALO_PERIOD_HOURS*3600.0)
    ang = 2*math.pi*t
    x = L1_RE + HALO_AXES_RE[0]*math.cos(ang)
    y = HALO_AXES_RE[1]*math.sin(ang)
    z = HALO_AXES_RE[2]*math.sin(2*ang)  # halo-like z double-frequency
    omega = 2*math.pi/(HALO_PERIOD_HOURS*3600.0)
    vx = -HALO_AXES_RE[0]*omega*math.sin(ang)
    vy = HALO_AXES_RE[1]*omega*math.cos(ang)
    vz = 2*HALO_AXES_RE[2]*omega*math.cos(2*ang)
    return (x, y, z), (vx, vy, vz)

def halo_point(start, dt, r_mp_re=10.0, **kw):
    start=_as_utc(start); dt=_as_utc(dt)
    elapsed=(dt-start).total_seconds()
    if elapsed<0: raise ValueError(f"dt {dt} is before start {start}")
    gsm, vel=_halo_state(elapsed)
    return OrbitPoint(time=dt, eci_km=gsm, velocity_km_s=vel, velocity_gsm_kms=vel,
                     ecef_re=gsm, gsm_re=gsm, r_mp_re=float(r_mp_re),
                     regime=classify_orbit_point(*gsm, float(r_mp_re)))

def propagate_halo(start, end=None, step=None, times=None, r_mp_re=10.0, **kw):
    start=_as_utc(start)
    if times is not None: return [halo_point(start, t, r_mp_re=r_mp_re) for t in times]
    if step is None:
        if end is not None: raise ValueError("end given without step: provide step or times")
        return [halo_point(start, start, r_mp_re=r_mp_re)]
    if not isinstance(step, timedelta) or step<=timedelta(0): raise ValueError(f"step must be a positive timedelta, got {step!r}")
    if end is None: return [halo_point(start, start, r_mp_re=r_mp_re)]
    end=_as_utc(end)
    if end<start: raise ValueError("end before start")
    pts,t=[],start
    while t<=end: pts.append(halo_point(start,t,r_mp_re=r_mp_re)); t+=step
    return pts

def libration_transfer_point(start, dt, r_mp_re=10.0, perigee_re=1.066, apogee_re=235.0, transfer_hours=96.0, phase_deg=0.0):
    start=_as_utc(start); dt=_as_utc(dt)
    elapsed=(dt-start).total_seconds()
    if elapsed<0: raise ValueError(f"dt {dt} is before start {start}")
    gsm, vel=_state(elapsed, float(perigee_re), float(apogee_re), float(transfer_hours), float(phase_deg))
    return OrbitPoint(time=dt, eci_km=gsm, velocity_km_s=vel, velocity_gsm_kms=vel,
                     ecef_re=gsm, gsm_re=gsm, r_mp_re=float(r_mp_re), regime=classify_orbit_point(*gsm, float(r_mp_re)))

def propagate_libration_transfer(start, end=None, step=None, times=None, r_mp_re=10.0, **kw):
    start=_as_utc(start)
    if times is not None: return [libration_transfer_point(start,t,r_mp_re=r_mp_re,**kw) for t in times]
    if step is None:
        if end is not None: raise ValueError("end given without step: provide step or times")
        return [libration_transfer_point(start,start,r_mp_re=r_mp_re,**kw)]
    if not isinstance(step, timedelta) or step<=timedelta(0): raise ValueError(f"step must be a positive timedelta, got {step!r}")
    if end is None: return [libration_transfer_point(start,start,r_mp_re=r_mp_re,**kw)]
    end=_as_utc(end)
    if end<start: raise ValueError("end before start")
    pts,t=[],start
    while t<=end: pts.append(libration_transfer_point(start,t,r_mp_re=r_mp_re,**kw)); t+=step
    return pts
