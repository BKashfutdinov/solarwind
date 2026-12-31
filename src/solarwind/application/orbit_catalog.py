"""Orbit preset catalog: TLE / orbit presets, window/step helpers.

Extracted from ``scene_builder``; ``scene_builder`` re-exports these names
for backwards compatibility with existing imports.
"""

# Vanguard-1 test TLE (sgp4 test data, epoch 2000-06-27 18:50:19 UTC).
DEFAULT_TLE = (
    "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753\n"
    "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667"
)
# Second preset: same epoch/period, inclination 23.2682 deg (checksum recomputed).
TLE_PRESETS = {
    "vanguard": DEFAULT_TLE,
    "low_inclination": (
        "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753\n"
        "2 00005  23.2682 348.7242 1859667 331.7664  19.3264 10.82419157413665"
    ),
    "iss": (
        "1 25544U 98067A   24001.50000000  .00000000  00000-0  00000-0  0  005\n"
        "2 25544  51.6320  10.0000 0005000  90.0000 270.0000 15.50000000000004"
    ),
}
ORBIT_PRESETS = {
    "vanguard": {"id": "vanguard", "kind": "tle", "label": "Vanguard-1 TLE",
                 "ephemeris_label": "TLE epoch 2000-06-27 18:50:19 UTC (SGP4)",
                 "windows_min": (30, 120, 360), "default_step_min": 2,
                 "scene_range_re": 25.0, "x_range_re": (-25, 25), "yz_range_re": (-25, 25)},
    "low_inclination": {"id": "low_inclination", "kind": "tle", "label": "Low Inclination TLE",
                 "ephemeris_label": "TLE epoch 2000-06-27 18:50:19 UTC (SGP4)",
                 "windows_min": (30, 120, 360), "default_step_min": 2,
                 "scene_range_re": 25.0, "x_range_re": (-25, 25), "yz_range_re": (-25, 25)},
    "iss": {"id": "iss", "kind": "tle", "label": "ISS/LEO ~420km TLE",
                 "ephemeris_label": "ISS/LEO ~420 km TLE (SGP4)",
                 "windows_min": (30, 120, 360), "default_step_min": 2,
                 "scene_range_re": 25.0, "x_range_re": (-25, 25), "yz_range_re": (-25, 25)},
    "lunar_transfer": {"id": "lunar_transfer", "kind": "lunar_transfer", "label": "Lunar Transfer TLI ~60 R_E",
                 "ephemeris_label": "TLI Kepler transfer, perigee 1.066 R_E to apogee 60.3 R_E (no SGP4)",
                 "windows_min": (1440, 4320, 7200), "default_step_min": 120,
                 "scene_range_re": 70.0, "x_range_re": (-75, 25), "yz_range_re": (-65, 65)},
    "libration_transfer": {"id": "libration_transfer", "kind": "libration_transfer",
                 "label": "Libration Transfer to L1 ~235 R_E",
                 "ephemeris_label": "Schematic Kepler transfer, perigee 1.066 R_E to apogee 235 R_E (L1, no SGP4/SPICE)",
                 "windows_min": (1440, 4320, 7200), "default_step_min": 120,
                 "scene_range_re": 280.0, "x_range_re": (-280, 280), "yz_range_re": (-65, 65)},
    "halo": {"id": "halo", "kind": "halo", "label": "L1 Halo (Sun-Earth)",
                 "ephemeris_label": "Schematic halo orbit about L1 at 235 R_E (no SGP4/SPICE)",
                 "windows_min": (1440, 4320, 7200), "default_step_min": 120,
                 "scene_range_re": 280.0, "x_range_re": (-280, 280), "yz_range_re": (-65, 65)},
    "l1_transfer": {"id": "l1_transfer", "kind": "l1_transfer", "label": "L1 Transfer (Sun-Earth)",
                 "ephemeris_label": "Schematic transfer, perigee 1.066 R_E to L1 ~235 R_E (no SGP4/SPICE)",
                 "windows_min": (1440, 4320, 7200), "default_step_min": 120,
                 "scene_range_re": 280.0, "x_range_re": (-280, 280), "yz_range_re": (-65, 65)},
    "l1_halo": {"id": "l1_halo", "kind": "halo", "label": "L1 Halo (Sun-Earth)",
                 "ephemeris_label": "Schematic halo orbit about L1 ~235 R_E (no SGP4/SPICE)",
                 "windows_min": (1440, 4320, 7200), "default_step_min": 120,
                 "scene_range_re": 280.0, "x_range_re": (-280, 280), "yz_range_re": (-65, 65)},
    "l2_halo": {"id": "l2_halo", "kind": "l2_halo", "label": "L2 Halo (Sun-Earth)",
                 "ephemeris_label": "Schematic halo orbit about L2 ~-235 R_E (no SGP4/SPICE)",
                 "windows_min": (1440, 4320, 7200), "default_step_min": 120,
                 "scene_range_re": 280.0, "x_range_re": (-280, 280), "yz_range_re": (-65, 65)},
    "eml1_halo": {"id": "eml1_halo", "kind": "eml1_halo", "label": "Earth-Moon L1 Halo",
                 "ephemeris_label": "Schematic halo orbit about Earth-Moon L1 ~51.2 R_E (no SGP4/SPICE)",
                 "windows_min": (1440, 4320, 7200), "default_step_min": 120,
                 "scene_range_re": 70.0, "x_range_re": (-25, 75), "yz_range_re": (-25, 25)},
}
ORBIT_KINDS = ("tle", "lunar_transfer", "libration_transfer", "halo", "l1_transfer", "l1_halo", "l2_halo", "eml1_halo")
LUNAR_WINDOW_HOURS = tuple(w // 60 for w in ORBIT_PRESETS["lunar_transfer"]["windows_min"])
LUNAR_STEP_HOURS = {24: 2, 72: 4, 120: 6}
EPHEMERIS_LABELS = {k: v["ephemeris_label"] for k, v in ORBIT_PRESETS.items()}
WINDOW_MINUTES = ORBIT_PRESETS["vanguard"]["windows_min"]
def tle_for_preset(name="vanguard"):
    if name not in TLE_PRESETS:
        raise ValueError(f"unknown TLE preset {name!r}; choices: {sorted(TLE_PRESETS)}")
    return TLE_PRESETS[name]
def orbit_preset(name):
    if name not in ORBIT_PRESETS:
        raise ValueError(f"unknown orbit preset {name!r}; choices: {sorted(ORBIT_PRESETS)}")
    return ORBIT_PRESETS[name]
def step_for_window(window_min, preset=None):
    if preset in ("lunar_transfer", "libration_transfer", "halo", "l1_transfer", "l1_halo", "l2_halo", "eml1_halo") or window_min in (1440, 4320, 7200):
        return {1440: 120, 4320: 240, 7200: 360}.get(window_min, 120)
    return {30: 2, 120: 5, 360: 15}.get(window_min, 2)
def orbit_kind_for_preset(name):
    return orbit_preset(name)["kind"]
def supported_windows_min(name):
    return orbit_preset(name)["windows_min"]
def suggested_window_minutes(name, kind=None):
    return orbit_preset(name)["windows_min"][0]
def step_for_lunar_window(window_hours):
    return LUNAR_STEP_HOURS.get(window_hours, 2)
