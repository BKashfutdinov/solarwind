# Solar Wind / Magnetosphere Weather — Earth-orbit apparatuses

`Solarwind` estimates the near-Earth space weather environment for
Earth-orbiting spacecraft and apparatuses: it combines live solar-wind
and interplanetary magnetic field (IMF) measurements from L1, historical
OMNI data, an empirical magnetospheric field model, and SGP4 orbit
propagation, then classifies each spacecraft position by regime
(`inside_earth`, `magnetosphere`, `magnetotail_or_sheath`, `solar_wind`)
and visualises the magnetopause, bow shock, field lines, and orbit
track in GSM coordinates.

This is a live/empirical weather tool, **not** a full 3D MHD simulation:
boundaries and external currents are parameterised by the measured
solar-wind dynamic pressure and IMF, not solved from first principles.

## Overview

The pipeline is:

1. Fetch current solar-wind density/speed and IMF `Bx, By, Bz` from
   NOAA SWPC RTSW (L1), or fetch historical, already synchronised
   OMNI records from NASA SPDF.
2. Compute dynamic pressure `P_dyn` and the subsolar magnetopause
   standoff distance `R_mp`.
3. Evaluate the internal field (truncated IGRF) plus an empirical
   external field (ring current, tail sheet, magnetopause currents)
   and the Shue/Fairfield magnetopause / bow-shock surfaces.
4. Propagate a TLE with SGP4, convert ECI → ECEF → GSM, annotate
   magnetic local time (MLT), and classify each point against
   `R_mp`.
5. Serve the resulting 3D scene (Three.js) through a FastAPI web
   interface, or use the Python APIs / CLI entry points directly.

## Architecture

Four functional modules, implemented in five top-level packages:

| Layer | Packages | Responsibility |
|---|---|---|
| Domain | `src/solarwind/domain/` | GSM/time-frame conversions and regime classification (`coords/`); truncated IGRF internal field, dynamic pressure, magnetopause / bow-shock boundaries, Tsyganenko-style external field (`models/`); local environment (`environment.py`); typed contracts in `domain/types.py`. No I/O. |
| Application | `src/solarwind/application/` | `scene_builder.build_scene` (typed `Scene`), `serialization.serialize_scene` (neutral JSON, re-exported by `interfaces/web/schemas.py`), `orbit_catalog` (presets/windows), `sim/` — SGP4/TLE propagation, libration/L1 halo and lunar-transfer tracks, live-point run. |
| Infrastructure | `src/solarwind/infrastructure/` | `ingest/` — NOAA SWPC RTSW (L1) client (`swpc.py`, `drivers.py`), historical OMNI / SPDF fetch, parsing, validation, SQLite/Parquet caching. `viz/` — Three.js 3D (`threejs.py`), 2D slice (`plot2d.py`), in-plane cross-sections (`cross_section.py`). |
| Interfaces | `src/solarwind/interfaces/` | `web/app.py` (FastAPI/uvicorn, port 8003, Telemetry Cockpit HTML + JSON APIs) and `cli/main.py` (`solarwind` entry point). |

`arch_dump.py` regenerates `arch_snapshot.md` (file tree, per-module public API and layer import edges / boundary warnings); run `python3 arch_dump.py` from the repo root.

Units throughout: positions in Earth radii (`R_E`), fields in nT,
dynamic pressure in nPa, solar-wind speed in km/s, density in cm^-3.
The Earth radius used for SGP4 conversions is `6378.135 km` (WGS84).

## Data sources

### NOAA SWPC RTSW — near-real-time L1 (`src/solarwind/infrastructure/ingest/swpc.py`)

| Endpoint | Contents |
|---|---|
| `https://services.swpc.noaa.gov/json/rtsw/rtsw_wind_1m.json` | 1-minute proton density / speed (`fetch_wind`) |
| `https://services.swpc.noaa.gov/json/rtsw/rtsw_mag_1m.json` | 1-minute IMF in GSM (`fetch_mag`, requires `bz_gsm`) |
| `https://services.swpc.noaa.gov/json/rtsw/rtsw_ephemerides_1h.json` | Hourly ephemerides (URL constant defined; not consumed by the current fetch helpers) |

`fetch_latest_valid(url, keys)` scans the JSON array backwards and
returns the newest record where all requested fields are present
(15 s timeout); it raises `RuntimeError` if no valid record exists.
`infrastructure/ingest/drivers.py:fetch_drivers()` uses these helpers and falls back to
documented nominal drivers (`n=5 cm^-3`, `V=400 km/s`, `B=(0, 0, 0) nT`,
`live=False`) when SWPC is unreachable, so the scene still renders
offline — the banner/API clearly mark the data as non-live.

### NASA SPDF OMNI — historical (`src/solarwind/infrastructure/ingest/omni.py`)

- **Hourly OMNI2**: `https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_{year}.dat`
  — 55 whitespace-separated fields; wind and IMF are already co-located
  per record, so no wind/mag synchronisation is needed.
- **1-minute HRO**: `https://spdf.gsfc.nasa.gov/pub/data/omni/high_res_omni/monthly_1min/omni_min{year}{month}.asc`
  — one record per minute, likewise unified.

Parsing keeps a curated subset (IMF `Bx, By, Bz` in GSM, speed, density,
temperature, pressure, `Dst`, `Kp`, plus extra fields such as proton
fluxes and indices). `9`-filled dummy values (e.g. `999.9`, `99999.99`)
are converted to `NaN` via per-field fill thresholds, never kept as
real values; malformed dates and physically implausible values raise
`OmniValidationError`. `fetch_omni` / `fetch_range` fetch with retries
(default 3 attempts, 30 s timeout), and `synchronize(wind, mag,
tolerance_s=0)` merges two *separate* wind/mag streams onto a common
timestamp grid (nearest match within tolerance, unmatched records
dropped).

`OmniCache` stores validated `OmniRecord`s in SQLite (stdlib
`sqlite3`; primary key = timestamp, so re-fetching overwrites rather
than duplicates) and can export/import the same records as Parquet
via the optional, lazily imported `pyarrow`.

## Models

### Internal field — truncated IGRF (`src/solarwind/domain/models/fields.py`)

Gauss coefficients `g_n^m` / `h_n^m` for `n = 1..4` (dipole,
quadrupole, octupole, hexadecupole) at the IGRF-13 epoch 2020.0,
advanced linearly with the 2020–2025 secular-variation rates:
`c(year) = c(2020.0) + (year − 2020.0) · dc/dt`. The degree-1 terms
give the ~11° dipole tilt. `igrf_field(x, y, z, year)` evaluates the
spherical-harmonic potential in `R_E` and returns Cartesian field in
nT; `dipole_field(...)` is kept for API compatibility and returns the
IGRF field with only the degree-1 coefficients scaled by `m_nt`.
Terms `n = 5..13` are omitted — see Limitations.

### Dynamic pressure and subsolar magnetopause

```python
dynamic_pressure_npa(n_cm3, v_kms) = 1.6726e-6 * n * v**2   # nPa
```

`subsolar_magnetopause_re(p_dyn, bz_nt)` implements the Fairfield
subsolar scaling (Shue & Ness form):

```
bz_term = 11.4 + 0.013 * bz        (bz >= 0)
bz_term = 11.4 + 0.14  * bz        (bz <  0)
R_mp    = max(5.0, bz_term * p_dyn**(-1/6.6))   # R_E
```

`p_dyn <= 0` raises `ValueError`.

### External field — Tsyganenko-style (`src/solarwind/domain/models/external.py`)

`total_field = IGRF + external`, where the external field is the sum
of three empirical current systems, parameterised by IMF, dynamic
pressure, and `Dst`:

- **Ring current** — toroidal current depressing the equatorial field,
  scaled by `Dst` (exactly `(0, 0, dst_nt)` at `(1, 0, 0)`).
- **Tail sheet** — lobe field `Bz = -sign(z) · Bt` across the neutral
  sheet, growing tailward of ~−8 `R_E` and with southward IMF; `By`
  twists with IMF `By`.
- **Magnetopause (Chapman–Ferraro) currents** — dayside enhancement
  scaling as `sqrt(p_dyn)`, peaking at the subsolar magnetopause
  radius, enhanced by southward IMF and twisted by IMF `By`.

Inputs are validated: `Dst` in `[-400, 200]` nT, IMF components
within ±200 nT, finite `p_dyn >= 0`, non-origin position.
`ExternalFieldParams` bundles validated `(imf, p_dyn, dst_nt, year)`.

This implements the *structure* of Tsyganenko (1996/2004) with
closed-form empirical scalings — it is **not** a digitisation of the
Tsyganenko coefficient tables, and must not be used for sub-nT
field prediction.

### Boundaries — Shue/Fairfield (`src/solarwind/domain/models/external.py`)

Both surfaces flare from their subsolar radius via
`R(theta) = R_sub · (1 + A·(1 − cos theta))`, `theta` from the
sunward (+X) direction:

- **Magnetopause**: `A = 0.5`, `R_sub` = Fairfield subsolar radius
  above. `magnetopause_surface` / `is_inside_magnetopause`.
- **Bow shock**: `A = 0.7`, subsolar distance `1.35 · R_sub`.
  `bow_shock_surface` / `is_inside_bow_shock`.

## SGP4 / TLE pipeline (`src/solarwind/application/sim/sgp4_orbit.py`)

```
TLE --(sgp4, WGS84)--> ECI (km) --GMST--> ECEF (R_E)
     --(solar ephemeris / GSM basis)--> GSM (R_E) --classify--> regime
```

- `parse_tle` accepts a 2- or 3-line TLE (string or list of lines),
  validates line prefixes, minimum 68 characters, and checksums
  (when available), then builds `sgp4.api.Satrec`.
All conversions live in `src/solarwind/domain/coords/gsm.py` (not a stub): `gmst_deg` and
`eci_to_ecef` rotate ECI → ECEF by −GMST, `sun_position_eci` is a
low-precision Meeus ephemeris (~0.01° accuracy, ample for the GSM X
axis), `gsm_basis(dt)` builds the GSM basis in ECEF (**X** toward the
Sun, **Z** = ECEF +Z projected perpendicular to X, **Y** = **Z** × **X**,
right-handed), and `ecef_to_gsm` / `eci_to_gsm` project positions onto
that basis. `src/solarwind/application/sim/sgp4_orbit.py` only propagates with SGP4 and
orchestrates these conversions (plus MLT/regime classification).
- `propagate_time_series(tle, start, end=None, step=None, times=None,
  r_mp_re=None, p_dyn_npa=None, bz_nt=None)` returns `OrbitPoint`
  records (time, ECI position/velocity, ECEF and GSM positions,
  `r_mp`, regime). `r_mp` defaults to 10 `R_E`, or is derived from
  `p_dyn` / `bz` via `subsolar_magnetopause_re`. `run(...)` prints
  each classified point.

`src/solarwind/application/sim/live_point.py:run(pos_re=(6.6, 0.0, 0.0))` is the simpler live
entry point: fetch SWPC wind/mag, compute `P_dyn` and `R_mp`, and
classify a fixed position (the GEO point by default).

`src/solarwind/domain/coords/gsm.py` provides `magnitude`, `classify_orbit_point`, and
the full ECI→ECEF→GSM conversion chain (`gmst_deg`, `eci_to_ecef`,
`sun_position_eci`, `gsm_basis`, `ecef_to_gsm`, `eci_to_gsm`);
`src/solarwind/application/sim/sgp4_orbit.py` imports these and only propagates/orchestrates.

## Web interface (`src/solarwind/interfaces/web/app.py`, port 8003)

FastAPI + uvicorn serving the Three.js 3D scene from `src/solarwind/infrastructure/viz/threejs.py` (built on typed `application.scene_builder.build_scene`, serialized via `application/serialization.serialize_scene` re-exported by `interfaces/web/schemas.py`):
Earth sphere, magnetopause and bow-shock surfaces, RK2-traced field lines through IGRF + external field, and an orbit track annotated with MLT (noon = sunward +X, `mlt = (12 - atan2(y, x)/(2π)·24) mod 24`) and regime. The default orbit window is 30 min at a 2-minute step, using the built-in Vanguard-1 test TLE. The `GET /` page is the Telemetry Cockpit: orbit/scale/window controls, L1-source vs local-at-orbit views, 2D cross-section slices, and layer toggles; refetches go through `/api/figure`.

### Orbit presets (`src/solarwind/application/orbit_catalog.py`)

All presets are in `ORBIT_PRESETS` (`kind` + `windows_min` + scene ranges); TLE presets are in `TLE_PRESETS`. Unknown presets, mismatched `orbit`/`tle_preset`, `orbit_kind` mismatches, and unsupported windows return HTTP 422. TLE kinds use SGP4; the non-TLE kinds are schematic/Kepler tracks, explicitly labelled “no SGP4/SPICE” — not SGP4 or SPICE ephemerides.

| Preset | Kind | Windows (min) | Track |
|---|---|---|---|
| `vanguard`, `low_inclination`, `iss` | `tle` | 30, 120, 360 | SGP4 TLE (Vanguard-1 / low-inclination variant / ISS ~420 km) |
| `lunar_transfer` | `lunar_transfer` | 1440, 4320, 7200 (24/72/120 h) | Kepler TLI, perigee 1.066 R_E → apogee 60.3 R_E |
| `libration_transfer` | `libration_transfer` | 1440, 4320, 7200 | Schematic Kepler transfer, perigee 1.066 R_E → ~235 R_E (L1) |
| `halo`, `l1_halo` | `halo` | 1440, 4320, 7200 | Schematic halo about Sun–Earth L1 ~235 R_E |
| `l1_transfer` | `l1_transfer` | 1440, 4320, 7200 | Schematic transfer to L1 ~235 R_E |
| `l2_halo` | `l2_halo` | 1440, 4320, 7200 | Schematic halo about Sun–Earth L2 ~-235 R_E |
| `eml1_halo` | `eml1_halo` | 1440, 4320, 7200 | Schematic halo about Earth–Moon L1 ~51.2 R_E |

`window_hours` (24/72/120) is accepted only for the long-window kinds and is equivalent to `window_minutes` 1440/4320/7200. `show_all_orbits=true` adds the dashed reference-orbits layer (GEO/Moon/L1 rings).

### Scale: `Auto | Near | Lunar | L1`

`scale` is accepted on `/api/scene`, `/api/figure` and `/` (case-insensitive aliases `leo`/`20`→`near`, `75`→`lunar`, `260`→`l1`; anything else → 422):

| Value | Meaning |
|---|---|
| `auto` (default) | Range follows the preset (`scene_range_re`): 25 R_E for TLE, 70 R_E for lunar/EML1, 260 R_E for L1/L2/libration. |
| `near` | Near-Earth view, ±20 R_E. |
| `lunar` | Lunar view, X −75…25, Y/Z −65…65 R_E. |
| `l1` | L1 view, X −260…40, Y/Z −40…40 R_E. |

The cockpit scale switch also applies these axis ranges client-side via `setThreejsRange`.

### Interactive local wind

Each serialized orbit point carries a local environment (`application/scene_builder._annotate_env` → `domain/environment.local_environment`): `regime`, `source_tag`, `lag_min`, `local_n_cm3`, `local_v_kms`, `local_p_dyn_npa`, `local_bz_nt`, `condition_note`. L1 drivers are advected to the point with `lag_min = (235 − x_gsm) · R_E / V_sw` (signed; negative sunward of L1); inside the magnetosphere/Earth the wind is shielded (`local_*` are `None`, `lag_min=0`, `source_tag=shielded_magnetosphere`); in the magnetotail/sheath the values are qualitatively attenuated (v ×0.4, n ×2.5, Bz ×0.6, `sheath_attenuated`). Near the L1 halo centre (within 30 R_E of 235 R_E) the L1 reference values are used (`libration_halo`, `L1_live`/`L1_fallback`). The cockpit toggles between “L1 Source” and “At Orbit NOW” using these fields; these are qualitative estimates, not a plasma-transport model.

### API contracts

| Route | Contract |
|---|---|
| `GET /health` | `{"status": "ok"}` |
| `GET /api/drivers` | Live SWPC drivers (or nominal fallback, marked `live=False`): `n_cm3`, `v_kms`, `bx`, `by`, `bz`, `live`, `time_tag`, `error`. |
| `GET /api/scene` | Serialized `Scene` JSON: `timestamp_utc`, `live`, `drivers`, `p_dyn_npa`, `r_mp_re`, `earth`/`magnetopause`/`bow_shock` surfaces, `field_lines`/`field_line_meta`, `slice_xz`/`slice_xy`/`slice_yz`, `window_min`/`step_min`, `tle_preset`/`orbit_kind`/`ephemeris_label`/`supported_windows_min`, `scale`, `scene_range_re`, `reference_orbits`, `show_all_orbits`, `moon_marker_gsm`, `libration_point_gsm`, `orbit` (and `space_weather_profile`, same entries: `time`, `gsm_re`, `mlt`, `regime`, `r_mp`, `r_re`, `alt_re`, `velocity_gsm_kms` plus the local-wind fields above). Params: `n_lines` (1..32, default 8), `tle_preset`/`orbit` (alias), `window_minutes`/`window_min`/`window_hours`, `orbit_kind`, `scale`, `show_all_orbits`. |
| `GET /api/figure` | Same params/validation as `/api/scene`; returns `{"figure_html", "data", "layout"}` — a fresh Three.js scene built from the serialized scene, for client-side `rebuildFigure` refetch. |
| `GET /api/cross-section` | `plane` ∈ `xz`/`xy`/`yz` (default `xz`), `n_lines` (1..32, default 8), optional `p_dyn` and `bz_nt` (if omitted, live drivers are fetched; `p_dyn>0`, `|bz|≤200` else 422). Returns `plane`, `axes`, `p_dyn_npa`, `bz_gsm_nt`, `r_mp_re`, `bow_shock_subsolar_re`, `earth`/`magnetopause`/`bow_shock` contours, `radiation_belts`, `plasma_sheet`, `neutral_sheet`, `cusps`, `solar_wind_arrows`, `field_lines`, `regimes`, `libration_point_gsm`, `earth_magnetosphere_inset`. |
| `GET /` | Telemetry Cockpit HTML (same `tle_preset`/`orbit`/`window_*`/`scale`/`show_all_orbits` params). |

Run it (the code default is port 8003):

```bash
python -m solarwind.interfaces.web.app
# equivalently: uvicorn solarwind.interfaces.web.app:app --host 0.0.0.0 --port 8003
```

For LAN access, bind to `0.0.0.0` (the default `HOST`) and open `http://<host-ip>:8003` from another machine on the same network. For remote access without opening a firewall port, use an SSH tunnel:

```bash
ssh -L 8003:localhost:8003 user@host   # then open http://localhost:8003
```

## Docker

```bash
docker build -t solarwind .
docker run -p 8003:8003 solarwind
# or:
docker compose up
```

The image is based on `python:3.12-slim`, installs the package with
`pip install -e .[web,parquet]`, runs as a non-root user, and serves
uvicorn on `0.0.0.0:8003` (see `Dockerfile` / `docker-compose.yml`).
Check it:

```bash
curl http://localhost:8003/health
curl http://localhost:8003/api/drivers
```

## CI

`.github/workflows/ci.yml` runs on push / pull request: Python **3.12 only** (`actions/setup-python@v5`), `pip install -r requirements.txt`, then `python -m pytest -q`. No other Python versions are tested in CI.

## Installation

```bash
git clone git@github.com:BKashfutdinov/solarwind.git
cd solarwind
pip install -r requirements.txt
```

`requirements.txt` (pinned versions):

```text
matplotlib==3.11.2, numpy==2.6.0, sgp4==2.27, pyarrow==27.0.0, fastapi==0.168.3, uvicorn==0.58.0, flake8==7.1.2, pytest==8.3.4, ruff==0.8.6
```

`pytest` is required only to run the test suite (`pip install pytest`);
`pyarrow` is needed only for Parquet export/import.

## Usage examples

```python
# Live SWPC drivers -> pressure / magnetopause
from solarwind.infrastructure.ingest.swpc import fetch_wind, fetch_mag
from solarwind.domain.models.fields import dynamic_pressure_npa, subsolar_magnetopause_re

wind, mag = fetch_wind(), fetch_mag()
p_dyn = dynamic_pressure_npa(float(wind["proton_density"]), float(wind["proton_speed"]))
r_mp  = subsolar_magnetopause_re(p_dyn, float(mag["bz_gsm"]))
print(f"P_dyn={p_dyn:.2f} nPa, R_mp≈{r_mp:.2f} R_E")

# Total field at a GSM point (IGRF + empirical external field)
from solarwind.domain.models.external import total_field
print(total_field(6.6, 0.0, 0.0, imf=(0.0, 0.0, -5.0), p_dyn=p_dyn, dst_nt=-20.0))

# Historical OMNI -> SQLite cache -> Parquet
from solarwind.infrastructure.ingest.omni import fetch_omni, OmniCache
cache = OmniCache("omni.sqlite")
cache.store(fetch_omni(2024, resolution="hourly"))
cache.export_parquet("omni_2024.parquet")

# SGP4 propagation and regime classification
from datetime import datetime, timedelta, timezone
from solarwind.application.sim.sgp4_orbit import propagate_time_series
points = propagate_time_series(TLE, start=datetime.now(timezone.utc),
                               end=datetime.now(timezone.utc) + timedelta(hours=1),
                               step=timedelta(minutes=10), p_dyn_npa=p_dyn,
                               bz_nt=float(mag["bz_gsm"]))
for p in points:
    print(p.time, p.gsm_re, p.regime)

# 3D scene / figure without the web server
from solarwind.application.scene_builder import build_scene
from solarwind.infrastructure.viz.threejs import build_threejs_scene
scene = build_scene(drivers_provider=fetch_drivers)  # typed Scene; serialize via interfaces.web.schemas.serialize_scene
payload = build_threejs_scene(scene)  # Three.js payload
```

CLI entry points:

```bash
python -m solarwind.interfaces.cli.main weather   # live SWPC weather at (6.6, 0, 0) R_E
python -m solarwind.interfaces.cli.main orbit ...  # Vanguard-1 test TLE
python -c "from solarwind.infrastructure.viz.threejs import build_threejs_scene"  # Three.js payload builder
python -m solarwind.infrastructure.viz.plot2d   # 2D magnetopause slice -> slice.png
python -m solarwind.interfaces.web.app          # port 8003
```

## Tests

```bash
python -m pytest -q        # 291 passed
```

Coverage:

- `tests/unit/test_fields.py` — IGRF signs/structure, secular variation,
  tilt, dynamic pressure, magnetopause scaling.
- `tests/unit/test_external_field.py` — ring current, tail sheet,
  magnetopause currents, `total_field`, boundary shapes and
  `is_inside_*`, input validation.
- `tests/unit/test_omni.py` — URL templates, OMNI2/HRO parsing, fill→NaN,
  validation errors, `synchronize`, cache behaviour.
- `tests/unit/test_sgp4_orbit.py` — TLE parsing/checksums, GMST,
  ECI→ECEF/GSM, propagation and regime classification.
- `tests/unit/test_lunar_transfer.py`, `test_libration.py`, `test_all_orbits_catalog.py`, `test_orbit_registry.py`, `test_scene_lunar.py`, `test_scene_libration.py` — lunar/libration/L1/L2/EML1 presets and windows.
- `tests/unit/test_environment.py`, `test_cross_section.py`, `test_live_point.py`, `test_swpc.py` — local wind, cross-sections, live point, SWPC fetch.
- `tests/web/` — `/api/scene`, `/api/figure` refetch, `/api/cross-section`, cockpit/local-wind UI, scale and 422 window/preset handling, mobile layout.
- `tests/integration/test_cli.py` — CLI entry points.

## Limitations

- **Empirical models only.** External currents are closed-form
  scalings, not Tsyganenko coefficient tables; boundaries are
  axisymmetric Shue/Fairfield shapes with no IMF `By` / flow-angle
  asymmetry. No full MHD, no plasma transport, no radiation-belt
  or plasma-sheet physics.
- **Truncated IGRF.** Only `n = 1..4` Gauss coefficients (IGRF-13,
  epoch 2020.0, linear secular-variation extrapolation). Terms
  `n = 5..13` are omitted; at the surface they add a few percent and
  decay as `(1/r)^(n+1)`, so signs and dominant structure are
  preserved, but this model is not suitable for sub-percent
  surface-field accuracy.
- **Live data.** `src/solarwind/infrastructure/ingest/swpc.py` fetches the newest valid record
  only (no SWPC caching/history); if SWPC is unreachable the web
  scene silently falls back to nominal drivers, marked `live=False`.
- **Coordinates.** `src/solarwind/domain/coords/gsm.py` implements the full
  ECI→ECEF→GSM chain (GMST, low-precision solar ephemeris,
  geographic-axis dipole approximation for the GSM basis); the
  ephemeris/basis approximations limit GSM accuracy, but
  `src/solarwind/application/sim/sgp4_orbit.py` only propagates/orchestrates.
- **Orbit accuracy.** SGP4/TLE propagation degrades as TLEs age;
  no TLE fetching or decay handling is built in. The default
  built-in TLE is the `sgp4` Vanguard-1 test element.
- **Web.** No authentication, no persistence, and the HTML page
  loads Three.js from a CDN, so a browser needs internet access
  even when the server is local.

## Roadmap

- Full IGRF-13 (`n` up to 13) and migration to the current IGRF
  release, with proper epoch handling instead of linear extrapolation.
- Digitised Tsyganenko (2004) coefficient tables (IMF, `P_dyn`,
  `Dst`-dependent current systems) replacing closed-form scalings.
- Asymmetric magnetopause / bow-shock models (IMF `By`, solar-wind
  flow angle), and a proper GSM rotation + dipole-based MLT.
- TLE ingestion (e.g. CelesTrak) with freshness checks and
  SGP4 error handling for decayed objects.
- Live `Dst` ingestion and integration of OMNI records into the
  field/boundary drivers for historical replay.
- SWPC caching / time-series endpoints, web authentication and
  deployment notes, and tests for the web endpoints.
