"""Live SWPC driver fetching (infrastructure only).

The only place that knows SWPC RTSW URLs / ``fetch_latest_valid``.
Returns the domain ``Drivers`` dataclass; application code imports
this interface, never raw URLs.
"""
import math

from solarwind.domain.types import Drivers
from solarwind.infrastructure.ingest.swpc import fetch_latest_valid, RTSW_WIND_URL, RTSW_MAG_URL

DEFAULT_DRIVERS = Drivers()  # nominal fallback: n=5, V=400, B=0

def fetch_drivers() -> Drivers:
    """Live SWPC RTSW drivers; nominal fallback (live=False) on failure."""
    try:
        wind = fetch_latest_valid(RTSW_WIND_URL, ["proton_density", "proton_speed"])
        mag = fetch_latest_valid(RTSW_MAG_URL, ["bx_gsm", "by_gsm", "bz_gsm"])
        d = Drivers(
            n_cm3=float(wind["proton_density"]), v_kms=float(wind["proton_speed"]),
            bx=float(mag["bx_gsm"]), by=float(mag["by_gsm"]), bz=float(mag["bz_gsm"]),
            live=True, time_tag=wind.get("time_tag"))
        if not all(math.isfinite(v) for v in (d.n_cm3, d.v_kms, d.bx, d.by, d.bz)):
            raise ValueError("non-finite SWPC value")
        return d
    except Exception as exc:
        return Drivers(live=False, error=str(exc))
