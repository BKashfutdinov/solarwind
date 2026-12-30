"""Historical OMNI data (NASA SPDF): fetch, parse, validate, cache.

Sources
-------
Hourly OMNI2 (``omni2_YYYY.dat``):
    https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_YYYY.dat
    55 whitespace-separated fields; IMF (GSE/GSM) and solar-wind plasma
    parameters are already co-located in one record, so wind and mag
    are synchronised by the record timestamp itself.

1-minute HRO (``omni_minYYYYMM.asc``):
    https://spdf.gsfc.nasa.gov/pub/data/omni/high_res_omni/monthly_1min/
    46 whitespace-separated fields, one per minute, likewise unified.

Both formats use ``9``-filled dummy values for missing data
(e.g. ``999.9`` for an nT field, ``99999.99`` for a flux).  Those are
converted to ``NaN`` by per-field fill thresholds, never silently kept
as real values.  Physically implausible values raise ``ValueError``
instead of entering the cache.

Caching
------
``OmniCache`` stores validated records in SQLite (stdlib ``sqlite3``,
primary key = timestamp+resolution, so re-fetching overwrites rather
than duplicates) and can export the same records to Parquet via
``pyarrow`` (optional dependency; import is lazy).  SQLite is the
authoritative cache; Parquet is an export / interchange format.

Synchronisation
--------------
``synchronize(wind, mag, tolerance_s)`` merges two already-separated
wind and magnetometer streams onto a common timestamp grid: each wind
record is paired with the nearest mag record within ``tolerance_s``
seconds (default 0, i.e. exact timestamp match) and unmatched records
are dropped.  This is what ``fetch_omni`` needs *not* to do for
OMNI files (they are already synchronised), but it is provided for
combining, e.g., a plasma-only and an IMF-only source.
"""
import bisect
import math
import sqlite3
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone

__all__ = [
    "OmniRecord", "OmniFetchError", "OmniValidationError",
    "OMNI2_URL_TEMPLATE", "HRO_URL_TEMPLATE",
    "omni2_url", "hro_url", "parse_omni2_line", "parse_hro_line",
    "parse_omni_text", "fetch_bytes", "fetch_omni", "fetch_range",
    "synchronize", "OmniCache",
]

OMNI2_URL_TEMPLATE = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_{year}.dat"
HRO_URL_TEMPLATE = "https://spdf.gsfc.nasa.gov/pub/data/omni/high_res_omni/monthly_1min/omni_min{year}{month:02d}.asc"

# OMNI2 (1-based word numbers in omni2.text) -> field name.  Only fields
# we keep; the rest are parsed over and discarded.
_OMNI2_FIELDS = {
    9: "b_mag", 13: "bx_gsm", 16: "by_gsm", 17: "bz_gsm",
    23: "temperature_k", 24: "density_cm3", 25: "speed_km_s",
    28: "alpha_ratio", 29: "pressure_npa", 36: "electric_field_mv_m",
    37: "plasma_beta", 38: "alfven_mach",
    39: "kp", 40: "sunspot_number", 41: "dst_nt", 42: "ae_nt",
    43: "proton_flux_1mev", 44: "proton_flux_2mev",
    45: "proton_flux_4mev", 46: "proton_flux_10mev",
    47: "proton_flux_30mev", 48: "proton_flux_60mev",
    50: "ap_index", 51: "f107_sfu", 52: "pc_n", 53: "al_nt", 54: "au_nt",
    55: "magnetosonic_mach",
}
# Fill (dummy) thresholds: a value >= threshold means "missing".
_OMNI2_FILL = {
    "b_mag": 999.0, "bx_gsm": 999.0, "by_gsm": 999.0, "bz_gsm": 999.0,
    "temperature_k": 9999999.0, "density_cm3": 999.9, "speed_km_s": 9999.0,
    "alpha_ratio": 9.99, "pressure_npa": 99.99,
    "electric_field_mv_m": 999.99, "plasma_beta": 999.99,
    "alfven_mach": 999.0, "kp": 99.0, "sunspot_number": 999.0,
    "dst_nt": 99999.0, "proton_flux_1mev": 999999.0,
    "proton_flux_2mev": 99999.0, "proton_flux_4mev": 99999.0,
    "proton_flux_10mev": 99999.0, "proton_flux_30mev": 99999.0,
    "proton_flux_60mev": 99999.0, "ap_index": 999.0, "f107_sfu": 999.0,
    "pc_n": 999.0, "al_nt": 99999.0, "au_nt": 99999.0,
    "magnetosonic_mach": 99.0,
}
# HRO (1-based) -> field name; B fields are GSE except By/Bz GSM (words 18/19).
_HRO_FIELDS = {
    14: "b_mag", 15: "bx_gsm", 18: "by_gsm", 19: "bz_gsm",
    22: "speed_km_s", 26: "density_cm3", 27: "temperature_k",
    28: "pressure_npa", 29: "electric_field_mv_m",
    30: "plasma_beta", 31: "alfven_mach",
    38: "ae_nt", 39: "al_nt", 40: "au_nt", 45: "pc_n",
    46: "magnetosonic_mach",
}
_HRO_FILL = {
    "b_mag": 999999.0, "bx_gsm": 99999.9, "by_gsm": 99999.9, "bz_gsm": 99999.9,
    "speed_km_s": 99999.9, "density_cm3": 999.99, "temperature_k": 9999999.0,
    "pressure_npa": 99.99, "electric_field_mv_m": 99.99,
    "plasma_beta": 99.99, "alfven_mach": 99.9,
    "ae_nt": 99999.0, "al_nt": 99999.0, "au_nt": 99999.0,
    "pc_n": 999.99, "magnetosonic_mach": 99.9,
}

# Fields whose fill (dummy) values can appear with either sign, so the
# fill test must use abs(val) >= threshold (e.g. -999.9 for a B field).
_NEGATIVE_FILL_FIELDS = frozenset(
    {"bx_gsm", "by_gsm", "bz_gsm", "dst_nt", "electric_field_mv_m"})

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


class OmniFetchError(RuntimeError):
    """Fetch failed after all retries."""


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


def _parse_float(tok, name):
    try:
        return float(tok)
    except ValueError as exc:
        raise OmniValidationError(f"{name}: non-numeric token {tok!r}") from exc


def _validate_time(year, doy, hour, minute=0):
    if not (1 <= doy <= 366):
        raise OmniValidationError(f"day-of-year {doy} out of range")
    if not (0 <= hour <= 23):
        raise OmniValidationError(f"hour {hour} out of range")
    if not (0 <= minute <= 59):
        raise OmniValidationError(f"minute {minute} out of range")
    try:
        dt = date.fromordinal(date(year, 1, 1).toordinal() + doy - 1)
    except ValueError as exc:
        raise OmniValidationError(f"invalid date year={year} doy={doy}") from exc
    if dt.year != year:  # doy 366 in a non-leap year
        raise OmniValidationError(f"doy {doy} invalid for year {year}")
    return datetime(dt.year, dt.month, dt.day, hour, minute, tzinfo=timezone.utc)


def _build_record(timestamp, resolution, raw, fill, extra):
    fields = {}
    for name, val in raw.items():
        if math.isfinite(val) and name in fill:
            if name in _NEGATIVE_FILL_FIELDS:
                if abs(val) >= fill[name]:
                    val = math.nan
            elif val >= fill[name]:
                val = math.nan
        fields[name] = val
    kwargs = {k: fields.pop(k) for k in (
        "speed_km_s", "density_cm3", "temperature_k", "pressure_npa",
        "bx_gsm", "by_gsm", "bz_gsm", "b_mag", "dst_nt", "kp") if k in fields}
    fields.update(extra)
    return OmniRecord(timestamp=timestamp, resolution=resolution,
                      extra=fields, **kwargs)


def parse_omni2_line(line: str) -> OmniRecord:
    """Parse one OMNI2 hourly line (55 whitespace-separated fields)."""
    toks = line.split()
    if len(toks) < 55:
        raise OmniValidationError(
            f"OMNI2 line has {len(toks)} fields, expected 55: {line!r}")
    try:
        year, doy, hour = int(toks[0]), int(toks[1]), int(toks[2])
    except ValueError as exc:
        raise OmniValidationError(f"bad time words: {line!r}") from exc
    ts = _validate_time(year, doy, hour)
    raw = {name: _parse_float(toks[i - 1], name)
           for i, name in _OMNI2_FIELDS.items()}
    return _build_record(ts, "hourly", raw, _OMNI2_FILL,
                         {"bartels": int(toks[3])})


def parse_hro_line(line: str) -> OmniRecord:
    """Parse one HRO 1-minute line (46 whitespace-separated fields)."""
    toks = line.split()
    if len(toks) < 46:
        raise OmniValidationError(
            f"HRO line has {len(toks)} fields, expected 46: {line!r}")
    try:
        year, doy, hour, minute = (int(toks[0]), int(toks[1]),
                                    int(toks[2]), int(toks[3]))
    except ValueError as exc:
        raise OmniValidationError(f"bad time words: {line!r}") from exc
    ts = _validate_time(year, doy, hour, minute)
    raw = {name: _parse_float(toks[i - 1], name)
           for i, name in _HRO_FIELDS.items()}
    return _build_record(ts, "1min", raw, _HRO_FILL,
                         {"id_imf": int(toks[4]), "id_plasma": int(toks[5])})


def parse_omni_text(text: str, resolution: str = "hourly") -> list[OmniRecord]:
    """Parse a whole SPDF file body; skip blank lines, reject bad ones."""
    parse = parse_omni2_line if resolution == "hourly" else parse_hro_line
    return [parse(ln) for ln in text.splitlines() if ln.strip()]


def omni2_url(year: int) -> str:
    return OMNI2_URL_TEMPLATE.format(year=year)


def hro_url(year: int, month: int) -> str:
    return HRO_URL_TEMPLATE.format(year=year, month=month)


def _is_http_404(exc) -> bool:
    return isinstance(exc, urllib.error.HTTPError) and exc.code == 404


def fetch_bytes(url: str, retries: int = 3, timeout: float = 30.0,
               backoff: float = 1.0, fetcher=None, retry_404: bool = False) -> bytes:
    """Fetch ``url`` with exponential-backoff retries.

    ``fetcher(url, timeout) -> bytes`` is injectable for tests; the
    default uses urllib.  Retries on URLError / HTTP 5xx (and 429).
    HTTP 404 fails immediately (no retry) by default -- a missing
    file will not appear; pass ``retry_404=True`` to opt into
    retrying 404s (e.g. when a SPDF file is not yet published).
    """
    if retries < 1:
        raise ValueError("retries must be >= 1")
    last: Exception = None
    for attempt in range(retries):
        try:
            if fetcher is None:
                with urllib.request.urlopen(url, timeout=timeout) as resp:
                    return resp.read()
            return fetcher(url, timeout)
        except Exception as exc:  # URLError, HTTPError, injected failures
            last = exc
            if _is_http_404(exc) and not retry_404:
                raise OmniFetchError(f"HTTP 404 (not retried): {url}") from exc
            if attempt + 1 < retries:
                time.sleep(backoff * 2 ** attempt)
    raise OmniFetchError(f"fetch failed after {retries} attempts: {url}") from last


def _fetch_text(url, **kw) -> str:
    return fetch_bytes(url, **kw).decode("utf-8", errors="replace")


def fetch_omni(year: int, resolution: str = "hourly", month: int = None,
               **fetch_kw) -> list[OmniRecord]:
    """Fetch and validate one SPDF file (a year, or a month for 1-min)."""
    if resolution == "hourly":
        url, res = omni2_url(year), "hourly"
    elif resolution == "1min":
        if month is None:
            raise ValueError("month is required for resolution='1min'")
        if not (1 <= month <= 12):
            raise ValueError(f"month {month} out of range")
        url, res = hro_url(year, month), "1min"
    else:
        raise ValueError(f"unknown resolution {resolution!r}")
    return parse_omni_text(_fetch_text(url, **fetch_kw), res)


def fetch_range(start: datetime, end: datetime, resolution: str = "hourly",
               **fetch_kw) -> list[OmniRecord]:
    """Fetch all files covering [start, end] and filter to that window."""
    if end < start:
        raise ValueError("end must not precede start")
    if resolution == "hourly":
        years = range(start.year, end.year + 1)
        records = [r for y in years for r in fetch_omni(y, "hourly", **fetch_kw)]
    elif resolution == "1min":
        months = [(y, m) for y in range(start.year, end.year + 1)
                  for m in range(1, 13)
                  if (y, m) >= (start.year, start.month)
                  and (y, m) <= (end.year, end.month)]
        records = [r for y, m in months
                   for r in fetch_omni(y, "1min", month=m, **fetch_kw)]
    else:
        raise ValueError(f"unknown resolution {resolution!r}")
    return sorted(r for r in records if start <= r.timestamp <= end)


def _ts_of(row):
    if isinstance(row, OmniRecord):
        return row.timestamp
    return row["timestamp"]


def synchronize(wind, mag, tolerance_s: float = 0.0):
    """Merge wind and mag streams onto common timestamps.

    Each wind record pairs with the nearest mag record within
    ``tolerance_s`` seconds; unmatched wind records are dropped and a
    mag record can be reused only once (first come).  Records are
    dicts (or ``OmniRecord``); the result is a list of dicts merging
    both, with wind fields winning on name clashes except ``timestamp``.
    """
    if tolerance_s < 0:
        raise ValueError("tolerance_s must be >= 0")
    mag_list = sorted(mag, key=_ts_of)
    mag_ts = [_ts_of(m) for m in mag_list]
    used = [False] * len(mag_list)
    out = []
    for w in wind:
        t = _ts_of(w)
        i = bisect.bisect_left(mag_ts, t)
        best = None
        for j in (i - 1, i):
            if 0 <= j < len(mag_list) and not used[j]:
                if abs((mag_ts[j] - t).total_seconds()) <= tolerance_s:
                    if best is None or abs((mag_ts[j] - t).total_seconds()) \
                       < abs((mag_ts[best] - t).total_seconds()):
                        best = j
        if best is None:
            continue
        used[best] = True
        merged = dict(mag_list[best]) if isinstance(mag_list[best], dict) \
            else vars(mag_list[best]).copy()
        if isinstance(w, dict):
            merged.update(w)
        else:
            merged.update(vars(w))
        merged["timestamp"] = t
        out.append(merged)
    return sorted(out, key=lambda r: r["timestamp"])


class OmniCache:
    """SQLite cache + Parquet export for validated ``OmniRecord``s."""

    _COLS = ("timestamp", "resolution", "speed_km_s", "density_cm3",
             "temperature_k", "pressure_npa", "bx_gsm", "by_gsm",
             "bz_gsm", "b_mag", "dst_nt", "kp")

    def __init__(self, db_path):
        self.db_path = str(db_path)
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS omni ("
                "timestamp TEXT PRIMARY KEY, resolution TEXT, "
                + ", ".join(f"{c} REAL" for c in self._COLS[2:]) + ")")
            conn.commit()
        finally:
            conn.close()

    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def store(self, records) -> int:
        """Insert/replace records; returns count.  Idempotent."""
        rows = [(_iso(r.timestamp), r.resolution)
                + tuple(getattr(r, c) for c in self._COLS[2:])
                for r in records]
        with self._conn() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO omni VALUES (" +
                ", ".join("?" for _ in self._COLS) + ")", rows)
        return len(rows)

    def query(self, start=None, end=None, resolution=None) -> list[OmniRecord]:
        where, params = [], []
        if start is not None:
            where.append("timestamp >= ?"); params.append(_iso(start))
        if end is not None:
            where.append("timestamp <= ?"); params.append(_iso(end))
        if resolution is not None:
            where.append("resolution = ?"); params.append(resolution)
        q = f"SELECT * FROM omni" + (
            " WHERE " + " AND ".join(where) if where else "") + " ORDER BY timestamp"
        with self._conn() as conn:
            rows = conn.execute(q, params).fetchall()
        def _num(v): return math.nan if v is None else float(v)
        return [OmniRecord(
            timestamp=datetime.fromisoformat(r[0]), resolution=r[1],
            speed_km_s=_num(r[2]), density_cm3=_num(r[3]),
            temperature_k=_num(r[4]), pressure_npa=_num(r[5]),
            bx_gsm=_num(r[6]), by_gsm=_num(r[7]), bz_gsm=_num(r[8]),
            b_mag=_num(r[9]), dst_nt=_num(r[10]), kp=_num(r[11]),
            extra={}) for r in rows]

    def __len__(self):
        with self._conn() as conn:
            return conn.execute("SELECT COUNT(*) FROM omni").fetchone()[0]

    def export_parquet(self, path, start=None, end=None, resolution=None):
        """Write cached records to Parquet (requires pyarrow)."""
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq_write
        except ImportError as exc:
            raise RuntimeError("pyarrow is required for Parquet export") from exc
        records = self.query(start, end, resolution)
        cols = {c: [getattr(r, c) for r in records] for c in self._COLS}
        cols["timestamp"] = [r.timestamp for r in records]
        table = pa.table(cols)
        pq_write.write_table(table, str(path))
        return path

    @classmethod
    def load_parquet(cls, db_path, path):
        """Load a Parquet file into a (new) SQLite cache."""
        import pyarrow.parquet as pq
        table = pq.read_table(path)
        records = [
            OmniRecord(timestamp=row["timestamp"], resolution=row["resolution"],
                       speed_km_s=row["speed_km_s"], density_cm3=row["density_cm3"],
                       temperature_k=row["temperature_k"],
                       pressure_npa=row["pressure_npa"], bx_gsm=row["bx_gsm"],
                       by_gsm=row["by_gsm"], bz_gsm=row["bz_gsm"],
                       b_mag=row["b_mag"], dst_nt=row["dst_nt"],
                       kp=row["kp"], extra={})
            for row in table.to_pylist()]
        cache = cls(db_path)
        cache.store(records)
        return cache


def _iso(dt):
    return dt.isoformat()
