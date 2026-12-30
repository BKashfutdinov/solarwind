"""2D X-Z / X-Y slices (matplotlib), from domain Shue/Fairfield contours only.

No scene payload / web serialization: contours are computed directly
from ``domain.models.external`` so 2D rendering is decoupled from
``application.scene_builder`` and ``interfaces.web``.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from solarwind.domain.models.external import shue_magnetopause_radius, bow_shock_radius, subsolar_magnetopause_re

def plot_slice(p_dyn=2.0, bz=0.0, out="slice.png", axis="z"):
    import numpy as np
    theta = np.linspace(0, 2*np.pi, 200)
    r_mp = subsolar_magnetopause_re(p_dyn, bz)
    mp_r = [shue_magnetopause_radius(float(a), p_dyn, bz) for a in theta]
    bs_r = [bow_shock_radius(float(a), p_dyn, bz) for a in theta]
    plt.figure(figsize=(6, 6))
    plt.plot([r*float(np.cos(a)) for r, a in zip(mp_r, theta)], [r*float(np.sin(a)) for r, a in zip(mp_r, theta)], label="Magnetopause")
    plt.plot([r*float(np.cos(a)) for r, a in zip(bs_r, theta)], [r*float(np.sin(a)) for r, a in zip(bs_r, theta)], label="Bow shock", linestyle="--")
    plt.plot([1.0], [0.0], "o", label="Earth")
    plt.plot([6.6], [0.0], "o", label="GEO point (6.6, 0)")
    plt.xlabel("X (R_E)"); plt.ylabel(f"{axis.upper()} (R_E)"); plt.legend(); plt.axis("equal")
    plt.savefig(out); print(f"saved {out}")

def plot_libration_marker(axis="z", out="libration.png", system="sun_earth", point="L1", **kw):
    """2D X-Z/X-Y slice with a libration-point marker (and Earth mini-inset data)."""
    from solarwind.application.sim.libration import libration_point_gsm
    x, y, z = libration_point_gsm(system=system, point=point, **kw)
    plt.figure(figsize=(6, 6))
    plt.plot([x], [z if axis == "z" else y], "D", label=f"{point} ({x:.1f}, 0)")
    plt.plot([1.0], [0.0], "o", label="Earth")
    plt.xlabel("X (R_E)"); plt.ylabel(f"{axis.upper()} (R_E)"); plt.legend(); plt.axis("equal")
    plt.savefig(out); print(f"saved {out}")
    return (x, y, z)
