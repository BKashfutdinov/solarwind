# Solar Wind / Magnetosphere Weather — Earth-orbit apparatuses

Four independent modules:
- `ingest/` — NOAA SWPC RTSW (L1) client, caching, validation.
- `coords/` — ECI/ECEF -> GSM, magnetic coordinates / MLT.
- `models/` — IGRF dipole, external field, magnetopause / bow shock boundaries.
- `sim/` — orbit propagation (SGP4/TLE), weather time series.
- `viz/` — 2D X–Z / X–Y slices and 3D scene.

Live modelling uses empirical external field + parameterised boundaries driven by
current L1 data, not full 3D MHD.
