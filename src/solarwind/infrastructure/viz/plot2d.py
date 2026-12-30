"""2D X–Z / X–Y slices (matplotlib)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from solarwind.domain.models.fields import subsolar_magnetopause_re

def plot_slice(p_dyn=2.0, bz=0.0, out="slice.png"):
    r_mp = subsolar_magnetopause_re(p_dyn, bz)
    import numpy as np
    theta = np.linspace(0, 2*np.pi, 200)
    x = r_mp * np.cos(theta); z = r_mp * np.sin(theta)
    plt.figure(figsize=(6, 6))
    plt.plot(x, z, label=f"Magnetopause R_mp={r_mp:.2f} R_E")
    plt.plot([6.6], [0.0], "o", label="GEO point (6.6, 0)")
    plt.xlabel("X (R_E)"); plt.ylabel("Z (R_E)"); plt.legend(); plt.axis("equal")
    plt.savefig(out); print(f"saved {out}")
