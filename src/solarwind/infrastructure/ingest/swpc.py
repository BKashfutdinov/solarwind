"""NOAA SWPC RTSW near-real-time client (L1)."""
import json
import urllib.request

RTSW_WIND_URL = "https://services.swpc.noaa.gov/json/rtsw/rtsw_wind_1m.json"
RTSW_MAG_URL = "https://services.swpc.noaa.gov/json/rtsw/rtsw_mag_1m.json"
RTSW_EPH_URL = "https://services.swpc.noaa.gov/json/rtsw/rtsw_ephemerides_1h.json"

def fetch_latest_valid(url: str, keys: list[str]) -> dict:
    with urllib.request.urlopen(url, timeout=15) as resp:
        rows = json.loads(resp.read().decode("utf-8"))
    for row in reversed(rows):
        if all(row.get(k) is not None for k in keys):
            return row
    raise RuntimeError(f"Нет валидных записей для {keys}")

def fetch_wind():
    return fetch_latest_valid(RTSW_WIND_URL, ["proton_density", "proton_speed"])

def fetch_mag():
    return fetch_latest_valid(RTSW_MAG_URL, ["bz_gsm"])
