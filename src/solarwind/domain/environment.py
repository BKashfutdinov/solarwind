"""Local space-weather environment along an orbit trajectory.

Pure domain logic (no I/O): given a GSM position, the L1 drivers and the
subsolar magnetopause standoff ``r_mp``, decide the regime and the
*effective local* solar-wind quantities at that point.

Regimes (``classify_orbit_point`` plus the L1-halo vicinity):

* ``inside_earth``   -- r < 1 R_E
* ``libration_halo`` -- within 30 R_E of the L1 halo centre (235 R_E
  sunward); the L1 reference values apply there.
* ``magnetosphere``  -- sunward, r < r_mp
* ``magnetotail_or_sheath`` -- anti-sunward, rho < 1.35 * r_mp
* ``solar_wind``    -- everything else

``source_tag`` records how the local values were derived:

* ``L1_live`` / ``L1_fallback`` -- L1 reference values, live or fallback
  drivers (``libration_halo`` vicinity).
* ``advected_L1`` -- solar wind advected from L1 to the point;
  ``lag_min = (x_l1 - x_gsm) * R_E / V_sw`` (signed; negative when the
  point is sunward of L1).
* ``sheath_attenuated`` -- magnetotail/sheath: qualitative slowdown and
  compression (v x 0.4, n x 2.5, Bz x 0.6, P_dyn recomputed).
* ``shielded_magnetosphere`` -- inside the magnetosphere / Earth:
  external wind is shielded, so ``local_n_cm3`` / ``local_v_kms`` /
  ``local_p_dyn_npa`` are ``None`` (not applicable); ``local_bz_nt``
  keeps the L1 reference value and ``lag_min`` is 0.0.
"""
import math

from solarwind.domain.coords.gsm import RE_KM, magnitude
from solarwind.domain.models.fields import dynamic_pressure_npa

__all__ = ["L1_X_RE", "HALO_RADIUS_RE", "LocalEnvironment",
           "local_environment", "environment_along_trajectory"]

L1_X_RE = 235.0
HALO_RADIUS_RE = 30.0

# Qualitative sheath slowdown/compression factors (documented, not MHD).
SHEATH_V_FACTOR = 0.4
SHEATH_N_FACTOR = 2.5
SHEATH_BZ_FACTOR = 0.6


class LocalEnvironment:
    """Effective local environment at one orbit point."""
    __slots__ = ("regime", "source_tag", "lag_min", "local_n_cm3",
                 "local_v_kms", "local_p_dyn_npa", "local_bz_nt",
                 "condition_note")

    def __init__(self, regime, source_tag, lag_min, local_n_cm3,
                 local_v_kms, local_p_dyn_npa, local_bz_nt, condition_note):
        self.regime = regime
        self.source_tag = source_tag
        self.lag_min = lag_min
        self.local_n_cm3 = local_n_cm3
        self.local_v_kms = local_v_kms
        self.local_p_dyn_npa = local_p_dyn_npa
        self.local_bz_nt = local_bz_nt
        self.condition_note = condition_note

    def as_dict(self):
        return {"regime": self.regime, "source_tag": self.source_tag,
                "lag_min": self.lag_min, "local_n_cm3": self.local_n_cm3,
                "local_v_kms": self.local_v_kms,
                "local_p_dyn_npa": self.local_p_dyn_npa,
                "local_bz_nt": self.local_bz_nt,
                "condition_note": self.condition_note}


def _lag_min(x_gsm, v_kms):
    if v_kms and math.isfinite(v_kms) and v_kms > 0:
        return (L1_X_RE - x_gsm) * RE_KM / v_kms
    return 0.0


def regime_for_gsm(x, y, z, r_mp):
    """Regime including the libration-halo vicinity near L1."""
    if magnitude(x, y, z) < 1.0:
        return "inside_earth"
    if math.sqrt((x - L1_X_RE) ** 2 + y * y + z * z) <= HALO_RADIUS_RE:
        return "libration_halo"
    rho = math.sqrt(y * y + z * z)
    if x > 0 and magnitude(x, y, z) < r_mp:
        return "magnetosphere"
    if x <= 0 and rho < 1.35 * r_mp:
        return "magnetotail_or_sheath"
    return "solar_wind"


def local_environment(gsm_re, drivers, r_mp):
    """Effective local environment at ``gsm_re`` under ``drivers``.

    ``drivers`` may be a ``Drivers`` dataclass or a dict.
    """
    if hasattr(drivers, "as_dict"):
        d = drivers.as_dict()
    else:
        d = dict(drivers)
    n, v, bz = float(d.get("n_cm3", 5.0)), float(d.get("v_kms", 400.0)), float(d.get("bz", 0.0))
    x, y, z = float(gsm_re[0]), float(gsm_re[1]), float(gsm_re[2])
    regime = regime_for_gsm(x, y, z, float(r_mp))
    p_dyn = dynamic_pressure_npa(n, v) if n and v else None
    if regime == "libration_halo":
        return LocalEnvironment(
            regime, "L1_live" if d.get("live") else "L1_fallback",
            _lag_min(x, v), n, v, p_dyn, bz,
            "Near L1: L1 reference values (live" + ("" if d.get("live") else " fallback") + "); lag from L1 advection.")
    if regime == "solar_wind":
        return LocalEnvironment(
            regime, "advected_L1", _lag_min(x, v), n, v, p_dyn, bz,
            "Solar wind advected from L1; lag_min = (x_l1 - x_gsm)*R_E/V_sw.")
    if regime == "magnetotail_or_sheath":
        lv, ln = SHEATH_V_FACTOR * v, SHEATH_N_FACTOR * n
        return LocalEnvironment(
            regime, "sheath_attenuated", _lag_min(x, v), ln, lv,
            dynamic_pressure_npa(ln, lv), SHEATH_BZ_FACTOR * bz,
            "Sheath qualitative slowdown/compression: v x 0.4, n x 2.5, Bz x 0.6.")
    # magnetosphere / inside_earth: external wind shielded / not applicable.
    return LocalEnvironment(
        regime, "shielded_magnetosphere", 0.0, None, None, None, bz,
        "External P_dyn shielded / not applicable inside the magnetosphere" +
        (" (inside Earth)" if regime == "inside_earth" else "") +
        "; L1 wind does not reach this point.")


def environment_along_trajectory(points, drivers, r_mp):
    """Local environments for an iterable of GSM positions."""
    return [local_environment(p, drivers, r_mp) for p in points]
