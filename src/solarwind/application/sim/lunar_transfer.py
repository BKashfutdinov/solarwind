"""Lunar Transfer Injection (TLI) orbit generator -- no SGP4/TLE.

Kepler ellipse in GSM from perigee (LEO) to apogee ~ lunar distance
(60.3 R_E), half-period = ``transfer_hours``.  Position/velocity are
computed in GSM (perifocal XY plane rotated by ``phase_deg``), then
converted GSM -> ECEF (via ``gsm_basis``) -> ECI (via +GMST), so the
returned ``OrbitPoint`` has the same shape as ``sgp4_orbit`` results
and is classified with ``classify_orbit_point(..., r_mp)``.
"""
import math
from datetime import timedelta

from solarwind.domain.coords.gsm import RE_KM, classify_orbit_point, gsm_basis
from solarwind.domain.coords.time_frames import _as_utc, gmst_deg
from solarwind.domain.models.fields import subsolar_magnetopause_re
from solarwind.domain.types import OrbitPoint

MU_KM3_S2 = 398600.4418  # Earth gravitational parameter
DEFAULT_PERIGEE_RE = 1.066  # ~420 km altitude
DEFAULT_APOGEE_RE = 60.3  # lunar distance, R_E
DEFAULT_TRANSFER_HOURS = 96.0
DEFAULT_PHASE_DEG = 0.0


def _resolve_r_mp(r_mp_re=None, p_dyn_npa=None, bz_nt=None):
    if p_dyn_npa is not None:
        return subsolar_magnetopause_re(p_dyn_npa, bz_nt or 0.0)
    if r_mp_re is None:
        return 10.0
    if r_mp_re <= 0:
        raise ValueError(f"r_mp_re must be > 0, got {r_mp_re!r}")
    return float(r_mp_re)


def _resolve_apogee(apogee_re=None, lunar_r_re=None):
    if lunar_r_re is not None:
        return float(lunar_r_re)
    return float(apogee_re if apogee_re is not None else DEFAULT_APOGEE_RE)




def _state(elapsed_s, perigee_re, apogee_re, transfer_hours, phase_deg):
    a_re = 0.5 * (perigee_re + apogee_re)
    e = (apogee_re - perigee_re) / (apogee_re + perigee_re)
    period_s = 2.0 * transfer_hours * 3600.0
    M = 2.0 * math.pi * (elapsed_s % period_s) / period_s
    # Solve Kepler E - e sinE = M (Newton, start E=M).
    E = M
    for _ in range(50):
        f = E - e * math.sin(E) - M
        if abs(f) < 1e-12:
            break
        E -= f / (1.0 - e * math.cos(E))
    x_peri = a_re * (math.cos(E) - e)
    y_peri = a_re * math.sqrt(max(0.0, 1.0 - e * e)) * math.sin(E)
    a_km = a_re * RE_KM
    v_factor = math.sqrt(MU_KM3_S2 / a_km)  # km/s
    vx_peri = -v_factor * math.sin(E)
    vy_peri = v_factor * math.sqrt(max(0.0, 1.0 - e * e)) * math.cos(E)
    c, s = math.cos(math.radians(phase_deg)), math.sin(math.radians(phase_deg))
    gsm_re = (x_peri * c - y_peri * s, x_peri * s + y_peri * c, 0.0)
    vel_gsm = (vx_peri * c - vy_peri * s, vx_peri * s + vy_peri * c, 0.0)
    return gsm_re, vel_gsm


def _gsm_to_eci(gsm_re, vel_gsm, dt):
    X, Y, Z = gsm_basis(dt)
    ecef_re = tuple(sum(gsm_re[k] * basis[j] for k, basis in enumerate((X, Y, Z))) for j in range(3))
    ecef_km = tuple(v * RE_KM for v in ecef_re)
    ecef_vel = tuple(sum(vel_gsm[k] * basis[j] for k, basis in enumerate((X, Y, Z))) for j in range(3))
    theta = math.radians(gmst_deg(dt))
    c, s = math.cos(theta), math.sin(theta)
    eci_km = (c * ecef_km[0] - s * ecef_km[1], s * ecef_km[0] + c * ecef_km[1], ecef_km[2])
    vel_eci = (c * ecef_vel[0] - s * ecef_vel[1], s * ecef_vel[0] + c * ecef_vel[1], ecef_vel[2])
    return eci_km, vel_eci, ecef_re


def lunar_transfer_point(start, dt, perigee_re=DEFAULT_PERIGEE_RE, apogee_re=None,
                         lunar_r_re=None, transfer_hours=DEFAULT_TRANSFER_HOURS,
                         phase_deg=DEFAULT_PHASE_DEG, r_mp_re=None, p_dyn_npa=None, bz_nt=None):
    start = _as_utc(start); dt = _as_utc(dt)
    if perigee_re < 1.0:
        raise ValueError(f"perigee_re must be >= 1.0 (above Earth surface), got {perigee_re!r}")
    apogee = _resolve_apogee(apogee_re, lunar_r_re)
    if apogee <= perigee_re:
        raise ValueError(f"apogee_re ({apogee}) must exceed perigee_re ({perigee_re})")
    if transfer_hours <= 0:
        raise ValueError(f"transfer_hours must be > 0, got {transfer_hours!r}")
    r_mp = _resolve_r_mp(r_mp_re, p_dyn_npa, bz_nt)
    elapsed = (dt - start).total_seconds()
    if elapsed < 0:
        raise ValueError(f"dt {dt} is before start {start}")
    gsm_re, vel_gsm = _state(elapsed, float(perigee_re), apogee, float(transfer_hours), float(phase_deg))
    eci_km, vel_eci, ecef_re = _gsm_to_eci(gsm_re, vel_gsm, dt)
    return OrbitPoint(time=dt, eci_km=eci_km, velocity_km_s=vel_eci, velocity_gsm_kms=vel_gsm,
                     ecef_re=ecef_re, gsm_re=gsm_re, r_mp_re=r_mp,
                     regime=classify_orbit_point(*gsm_re, r_mp))


def propagate_lunar_transfer(start, end=None, step=None, times=None,
                            perigee_re=DEFAULT_PERIGEE_RE, apogee_re=None, lunar_r_re=None,
                            transfer_hours=DEFAULT_TRANSFER_HOURS, phase_deg=DEFAULT_PHASE_DEG,
                            r_mp_re=None, p_dyn_npa=None, bz_nt=None):
    start = _as_utc(start)
    kw = dict(perigee_re=perigee_re, apogee_re=apogee_re, lunar_r_re=lunar_r_re,
              transfer_hours=transfer_hours, phase_deg=phase_deg,
              r_mp_re=r_mp_re, p_dyn_npa=p_dyn_npa, bz_nt=bz_nt)
    if times is not None:
        return [lunar_transfer_point(start, t, **kw) for t in times]
    if step is None:
        if end is not None:
            raise ValueError("end given without step: provide step or times")
        return [lunar_transfer_point(start, start, **kw)]
    if not isinstance(step, timedelta) or step <= timedelta(0):
        raise ValueError(f"step must be a positive timedelta, got {step!r}")
    if end is None:
        return [lunar_transfer_point(start, start, **kw)]
    end = _as_utc(end)
    if end < start:
        raise ValueError(f"end {end} is before start {start}")
    pts, t = [], start
    while t <= end:
        pts.append(lunar_transfer_point(start, t, **kw)); t += step
    return pts


def moon_marker_gsm(perigee_re=DEFAULT_PERIGEE_RE, apogee_re=None, lunar_r_re=None,
                    phase_deg=DEFAULT_PHASE_DEG):
    """GSM position of the Moon target at apogee (elapsed=transfer_hours)."""
    apogee = _resolve_apogee(apogee_re, lunar_r_re)
    c, s = math.cos(math.radians(phase_deg)), math.sin(math.radians(phase_deg))
    return (-apogee * c, -apogee * s, 0.0)  # apogee is opposite perigee direction


def run(start, end=None, step=None, times=None, **kw):
    pts = propagate_lunar_transfer(start, end=end, step=step, times=times, **kw)
    for p in pts:
        print(f"{p.time.isoformat()}  GSM=({p.gsm_re[0]:.3f}, {p.gsm_re[1]:.3f}, {p.gsm_re[2]:.3f}) R_E  R_mp={p.r_mp_re:.2f}  -> {p.regime}")
    return pts
