"""Orbit weather run: given position (R_E, GSM) and L1 data, classify regime.

Pure application logic: no network and no printing. Callers (interfaces)
supply ``wind``/``mag`` rows (or a ``provider`` callable returning them)
and print/serialize the returned dict themselves.
"""
from solarwind.domain.models.fields import dynamic_pressure_npa, subsolar_magnetopause_re
from solarwind.domain.coords.gsm import classify_orbit_point


def _resolve_inputs(wind, mag, provider):
    if provider is not None:
        if not callable(provider):
            raise TypeError("provider must be callable")
        result = provider()
        if isinstance(result, dict):
            if "wind" in result and "mag" in result:
                wind, mag = result["wind"], result["mag"]
            else:
                # Single mapping carrying both wind and mag fields.
                wind, mag = result, result
        elif isinstance(result, (tuple, list)):
            if len(result) != 2:
                raise ValueError("provider must return (wind, mag)")
            wind, mag = result
        else:
            raise TypeError("provider must return (wind, mag) or a mapping")
    if wind is None or mag is None:
        raise ValueError("wind and mag are required (pass wind=/mag= or provider=)")
    return wind, mag


def run(pos_re=(6.6, 0.0, 0.0), wind=None, mag=None, provider=None):
    wind, mag = _resolve_inputs(wind, mag, provider)
    n_p = float(wind["proton_density"]); v_sw = float(wind["proton_speed"])
    bz = float(mag["bz_gsm"])
    p_dyn = dynamic_pressure_npa(n_p, v_sw)
    r_mp = subsolar_magnetopause_re(p_dyn, bz)
    regime = classify_orbit_point(*pos_re, r_mp)
    return {"n_p": n_p, "v_sw": v_sw, "bz": bz, "p_dyn": p_dyn, "r_mp": r_mp, "regime": regime}
