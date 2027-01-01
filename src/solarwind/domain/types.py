"""Shared domain types (Onion-lite inner ring): no I/O, no web, no plotting.

``Drivers``: live SWPC drivers as a plain dataclass (was a dict in
``viz/threejs`` / ``application.scene_builder``).
``OrbitPoint``: SGP4 propagation result (moved from ``sim/sgp4_orbit``).
``OmniRecord`` + validation: moved from ``infrastructure/ingest/omni``
so the domain owns the record shape; ``omni`` imports it back.
"""
import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Mapping, Protocol, runtime_checkable

__all__ = ["Drivers", "DriversProvider", "normalize_drivers", "OrbitPoint", "OmniRecord", "OmniValidationError"]


@dataclass(frozen=True)
class Drivers:
    """Solar-wind / IMF drivers for a scene or live-point run."""
    n_cm3: float = 5.0
    v_kms: float = 400.0
    bx: float = 0.0
    by: float = 0.0
    bz: float = 0.0
    live: bool = False
    dst_nt: float = 0.0
    time_tag: str | None = None
    error: str | None = None

    def as_dict(self) -> dict:
        return {"n_cm3": self.n_cm3, "v_kms": self.v_kms,
                "bx": self.bx, "by": self.by, "bz": self.bz,
                "live": self.live, "dst_nt": self.dst_nt,
                "time_tag": self.time_tag, "error": self.error}

    @classmethod
    def from_dict(cls, d: Mapping) -> "Drivers":
        dst = d.get("dst_nt", 0.0)
        return cls(n_cm3=float(d.get("n_cm3", 5.0)), v_kms=float(d.get("v_kms", 400.0)),
                   bx=float(d.get("bx", 0.0)), by=float(d.get("by", 0.0)),
                   bz=float(d.get("bz", 0.0)), live=bool(d.get("live", False)),
                   dst_nt=float(dst) if dst is not None else 0.0,
                   time_tag=d.get("time_tag"), error=d.get("error"))

@runtime_checkable
class DriversProvider(Protocol):
    """Callable supplying drivers: returns a ``Drivers``, a mapping,
    or any object exposing ``as_dict()`` (e.g. ``fetch_drivers``).
    The single normalization point is ``normalize_drivers`` below."""
    def __call__(self) -> object: ...

def normalize_drivers(value=None) -> Drivers:
    """Single normalization helper for every drivers input.

    ``None`` -> nominal ``Drivers()``; ``Drivers`` -> itself;
    mapping -> ``Drivers.from_dict``; object with ``as_dict()`` ->
    ``Drivers.from_dict`` of that mapping. ``live`` and ``dst_nt``
    are preserved (``dst_nt`` defaults to 0.0 when absent).
    Anything else raises ``TypeError``.
    """
    if value is None:
        return Drivers()
    if isinstance(value, Drivers):
        return value
    if isinstance(value, Mapping):
        return Drivers.from_dict(value)
    as_dict = getattr(value, "as_dict", None)
    if callable(as_dict):
        return Drivers.from_dict(as_dict())
    raise TypeError(f"drivers must be Drivers, a mapping, or an object with as_dict(), got {type(value).__name__}")


# Plausible physical ranges (inclusive).  NaN (missing) passes validation.
_RANGES = {
    "speed_km_s": (0.0, 2000.0), "density_cm3": (0.0, 1000.0),
    "temperature_k": (0.0, 5e6), "pressure_npa": (0.0, 100.0),
    "bx_gsm": (-200.0, 200.0), "by_gsm": (-200.0, 200.0),
    "bz_gsm": (-200.0, 200.0), "b_mag": (0.0, 200.0),
    "dst_nt": (-450.0, 200.0), "kp": (0.0, 99.0),
    "alpha_ratio": (0.0, 1.0), "plasma_beta": (0.0, 200.0),
    "alfven_mach": (0.0, 100.0), "electric_field_mv_m": (-100.0, 100.0),
}



class OmniValidationError(ValueError):
    """A parsed record is malformed or physically implausible."""



@dataclass(frozen=True)
class OmniRecord:
    """One synchronised wind+mag record (IMF in GSM, wind in GSE speed)."""
    timestamp: datetime
    resolution: str  # "hourly" or "1min"
    speed_km_s: float = math.nan
    density_cm3: float = math.nan
    temperature_k: float = math.nan
    pressure_npa: float = math.nan
    bx_gsm: float = math.nan
    by_gsm: float = math.nan
    bz_gsm: float = math.nan
    b_mag: float = math.nan
    dst_nt: float = math.nan
    kp: float = math.nan
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        # Single source of truth for range validation: every numeric
        # field, whether a dataclass attribute or an ``extra`` entry,
        # is checked here exactly once (fill conversion happens
        # earlier, in _build_record, before construction).
        if self.timestamp.tzinfo is None:
            raise OmniValidationError("timestamp must be timezone-aware (UTC)")
        if self.resolution not in ("hourly", "1min"):
            raise OmniValidationError(f"unknown resolution {self.resolution!r}")
        if self.extra is None:
            raise OmniValidationError("extra must be a dict, not None")
        _validate_ranges(
            {name: getattr(self, name) for name in (
                "speed_km_s", "density_cm3", "temperature_k",
                "pressure_npa", "bx_gsm", "by_gsm", "bz_gsm",
                "b_mag", "dst_nt", "kp")},
            extra=self.extra)



def _validate_ranges(values, extra=None):
    """Validate every numeric value against _RANGES (NaN passes).

    The only range-validation entry point; called from
    OmniRecord.__post_init__ on the final (fill-converted) values,
    including ``extra`` entries. _build_record does not validate
    ranges itself.
    """
    for name, val in values.items():
        if isinstance(val, (int, float)) and not isinstance(val, bool) \
                and math.isfinite(val) and name in _RANGES:
            lo, hi = _RANGES[name]
            if not (lo <= val <= hi):
                raise OmniValidationError(f"{name}={val!r} outside [{lo}, {hi}]")
    if extra:
        for name, val in extra.items():
            if isinstance(val, (int, float)) and not isinstance(val, bool) \
                    and math.isfinite(val) and name in _RANGES:
                lo, hi = _RANGES[name]
                if not (lo <= val <= hi):
                    raise OmniValidationError(
                        f"extra[{name!r}]={val!r} outside [{lo}, {hi}]")



@dataclass(frozen=True)
class OrbitPoint:
    time: datetime            # aware UTC
    eci_km: tuple             # (x, y, z) km
    velocity_km_s: tuple      # (vx, vy, vz) km/s, ECI
    velocity_gsm_kms: tuple      # (vx, vy, vz) km/s, GSM (rotated from ECI)
    ecef_re: tuple           # (x, y, z) R_E
    gsm_re: tuple            # (x, y, z) R_E
    r_mp_re: float          # magnetopause standoff used for classification
    regime: str             # coords.gsm.classify_orbit_point(gsm_re, r_mp)



@dataclass(frozen=True)
class FieldLineMeta:
    bz_nt: float
    open: bool
    color: str
    dash: str

@dataclass(frozen=True)
class OrbitPointView:
    time: datetime
    gsm_re: tuple
    mlt: float
    regime: str
    r_mp: float
    r_re: float
    alt_re: float
    velocity_gsm_kms: tuple
    source_tag: str | None = None
    lag_min: float | None = None
    local_n_cm3: float | None = None
    local_v_kms: float | None = None
    local_p_dyn_npa: float | None = None
    local_bz_nt: float | None = None
    condition_note: str = ""

@dataclass(frozen=True)
class Contour:
    x: tuple
    second: tuple  # y or z, depending on plane

@dataclass(frozen=True)
class Slice:
    magnetopause: Contour
    bow_shock: Contour
    earth: Contour
    p_dyn_npa: float
    bz_gsm_nt: float

@dataclass(frozen=True)
class Scene:
    timestamp_utc: datetime
    live: bool
    dst_nt: float
    bz_gsm_nt: float
    drivers: Drivers
    p_dyn_npa: float
    r_mp_re: float
    earth: tuple  # (x,y,z) numpy arrays
    magnetopause: tuple
    bow_shock: tuple
    field_lines: tuple  # tuple of tuples of (x,y,z)
    field_line_meta: tuple  # FieldLineMeta
    slice_xz: Slice
    slice_xy: Slice
    slice_yz: Slice
    window_min: int
    step_min: int
    tle_preset: str
    orbit: tuple  # OrbitPointView
    orbit_kind: str = "tle"
    ephemeris_label: str = ""
    suggested_window_minutes: int = 30
    scene_range_re: float = 25.0
    x_range_re: tuple = (-25.0, 25.0)
    yz_range_re: tuple = (-25.0, 25.0)
    moon_marker_gsm: tuple | None = None
    supported_windows_min: tuple = (30, 120, 360)
    moon_orbit_gsm: tuple | None = None
    reference_orbits: tuple = ()
    show_all_orbits: bool = False
    scale: str = "auto"
    schematic: bool = False
    libration_point_gsm: tuple | None = None
    is_schematic_trajectory: bool = False
