"""Orbit weather run: given position (R_E, GSM) and L1 data, classify regime."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ingest.swpc import fetch_wind, fetch_mag
from models.fields import dynamic_pressure_npa, subsolar_magnetopause_re
from coords.gsm import classify_orbit_point

def run(pos_re=(6.6, 0.0, 0.0)):
    wind = fetch_wind(); mag = fetch_mag()
    n_p = float(wind["proton_density"]); v_sw = float(wind["proton_speed"])
    bz = float(mag["bz_gsm"])
    p_dyn = dynamic_pressure_npa(n_p, v_sw)
    r_mp = subsolar_magnetopause_re(p_dyn, bz)
    regime = classify_orbit_point(*pos_re, r_mp)
    print(f"n_p={n_p:.2f} cm^-3, V={v_sw:.1f} km/s, Bz={bz:.2f} nT")
    print(f"P_dyn={p_dyn:.2f} nPa, R_mp≈{r_mp:.2f} R_E, точка {pos_re} -> {regime}")
    return {"n_p": n_p, "v_sw": v_sw, "bz": bz, "p_dyn": p_dyn, "r_mp": r_mp, "regime": regime}

if __name__ == "__main__":
    run()
