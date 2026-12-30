import math

import urllib.error
import pytest
from datetime import datetime, timezone

from solarwind.infrastructure.ingest.omni import (
    OmniRecord, OmniFetchError, OmniValidationError, OmniCache,
    omni2_url, hro_url, parse_omni2_line, parse_hro_line, parse_omni_text,
    fetch_bytes, fetch_omni, fetch_range, synchronize,
)

OMNI2_LINE = (
    "2024 1 0 2596 51 52 60 36 5.3 5.1 -7.3 322.9 4.0 -3.0 -0.6 -2.8 -1.3 "
    "0.1 1.5 0.3 0.4 1.5 31114. 7.4 306. -2.3 2.8 0.042 1.35 4691. 0.4 2. "
    "0.3 1.2 0.008 0.40 1.75 7.9 7 55 0 20 999999.99 99999.99 99999.99 "
    "99999.99 99999.99 99999.99 0 3 131.2 0.3 -9 11 5.0")
HRO_LINE = (
    "2025 1 0 0 51 99 1 999 100 2689 0 0.00 999999 14.24 -8.13 11.69 -0.38 "
    "11.42 2.54 0.00 0.00 99999.9 99999.9 99999.9 99999.9 999.99 9999999. "
    "99.99 999.99 999.99 999.9 9999.99 9999.99 9999.99 11.16 0.21 -1.51 "
    "413 -249 164 -3 -25 62 45 999.99 99.9")

def utc(*a): return datetime(*a, tzinfo=timezone.utc)

def test_urls():
    assert omni2_url(2024) == "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_2024.dat"
    assert hro_url(2025, 1).endswith("omni_min202501.asc")

def test_parse_omni2_real_layout():
    r = parse_omni2_line(OMNI2_LINE)
    assert r.timestamp == utc(2024, 1, 1, 0) and r.resolution == "hourly"
    assert r.speed_km_s == 306.0 and r.density_cm3 == 7.4
    assert r.temperature_k == 31114.0 and r.pressure_npa == 1.35
    assert (r.bx_gsm, r.by_gsm, r.bz_gsm, r.b_mag) == (4.0, -2.8, -1.3, 5.3)
    assert r.dst_nt == 0.0 and r.kp == 7.0
    # Fill values become NaN, not real fluxes.
    assert math.isnan(r.extra["proton_flux_1mev"])
    assert r.extra["bartels"] == 2596

def test_parse_hro_fill_and_gsm():
    r = parse_hro_line(HRO_LINE)
    assert r.timestamp == utc(2025, 1, 1, 0) and r.resolution == "1min"
    assert (r.bx_gsm, r.by_gsm, r.bz_gsm) == (-8.13, 11.42, 2.54)
    assert math.isnan(r.speed_km_s) and math.isnan(r.density_cm3)
    assert r.extra["ae_nt"] == 413.0

def test_parse_bad_lines():
    with pytest.raises(OmniValidationError): parse_omni2_line("2024 1 0")
    with pytest.raises(OmniValidationError):  # hour out of range
        parse_omni2_line(OMNI2_LINE.replace("2024 1 0", "2024 1 24"))
    with pytest.raises(OmniValidationError):  # doy 366 in non-leap year
        parse_omni2_line(OMNI2_LINE.replace("2024 1 0", "2023 366 0"))
    with pytest.raises(OmniValidationError):  # non-numeric
        parse_omni2_line(OMNI2_LINE.replace("306.", "abc"))
    with pytest.raises(OmniValidationError):  # implausible speed
        parse_omni2_line(OMNI2_LINE.replace("306.", "2500."))

def test_parse_omni_text_skips_blanks():
    assert len(parse_omni_text("\n" + OMNI2_LINE + "\n\n")) == 1

def test_fetch_retry_then_success():
    calls = {"n": 0}
    def flaky(url, timeout):
        calls["n"] += 1
        if calls["n"] < 3: raise ConnectionError("boom")
        return b"ok"
    assert fetch_bytes("http://x", retries=3, backoff=0.001, fetcher=flaky) == b"ok"
    assert calls["n"] == 3

def test_fetch_exhausts_retries():
    with pytest.raises(OmniFetchError):
        fetch_bytes("http://x", retries=2, backoff=0.001,
                    fetcher=lambda u, t: (_ for _ in ()).throw(ConnectionError()))
    with pytest.raises(ValueError):
        fetch_bytes("http://x", retries=0)

def test_fetch_omni_and_range_filter():
    def fetcher(url, timeout):
        return (OMNI2_LINE + "\n").encode()
    recs = fetch_omni(2024, fetcher=fetcher)
    assert len(recs) == 1 and recs[0].timestamp == utc(2024, 1, 1, 0)
    assert len(fetch_range(utc(2024, 1, 1), utc(2024, 1, 2), fetcher=fetcher)) == 1
    assert fetch_range(utc(2024, 2, 1), utc(2024, 2, 2), fetcher=fetcher) == []
    with pytest.raises(ValueError): fetch_omni(2025, resolution="1min", fetcher=fetcher)
    with pytest.raises(ValueError): fetch_omni(2025, resolution="1min", month=13, fetcher=fetcher)

def test_synchronize_exact_and_tolerance():
    wind = [{"timestamp": utc(2024, 1, 1, 0), "speed": 300.0},
            {"timestamp": utc(2024, 1, 1, 1), "speed": 310.0}]
    mag = [{"timestamp": utc(2024, 1, 1, 0, 30), "bz": -5.0},
           {"timestamp": utc(2024, 1, 1, 1), "bz": 2.0}]
    assert synchronize(wind, mag) == [{"timestamp": utc(2024, 1, 1, 1), "speed": 310.0, "bz": 2.0}]
    out = synchronize(wind, mag, tolerance_s=1800)
    assert len(out) == 2 and out[0]["bz"] == -5.0
    with pytest.raises(ValueError): synchronize(wind, mag, tolerance_s=-1)

def test_synchronize_mag_reused_once():
    wind = [{"timestamp": utc(2024, 1, 1, 0), "v": 1}, {"timestamp": utc(2024, 1, 1, 0), "v": 2}]
    assert len(synchronize(wind, [{"timestamp": utc(2024, 1, 1, 0), "b": 1}], tolerance_s=0)) == 1

def test_cache_sqlite_roundtrip_idempotent(tmp_path):
    cache = OmniCache(tmp_path / "omni.db")
    assert cache.store([parse_omni2_line(OMNI2_LINE)]) == 1
    assert cache.store([parse_omni2_line(OMNI2_LINE)]) == 1  # replace, not duplicate
    assert len(cache) == 1
    rows = cache.query(start=utc(2024, 1, 1), end=utc(2024, 1, 1))
    assert rows[0].speed_km_s == 306.0 and rows[0].bz_gsm == -1.3
    assert cache.query(resolution="1min") == []

def test_cache_parquet_roundtrip(tmp_path):
    cache = OmniCache(tmp_path / "omni.db")
    cache.store([parse_omni2_line(OMNI2_LINE)])
    pq = tmp_path / "omni.parquet"
    assert cache.export_parquet(pq) == pq
    loaded = OmniCache.load_parquet(tmp_path / "loaded.db", pq)
    assert len(loaded) == 1 and loaded.query()[0].bz_gsm == -1.3

def test_record_validation():
    with pytest.raises(OmniValidationError):
        OmniRecord(timestamp=utc(2024, 1, 1), resolution="hourly", speed_km_s=-1.0)
    with pytest.raises(OmniValidationError):  # naive timestamp
        OmniRecord(timestamp=datetime(2024, 1, 1), resolution="hourly")

def test_negative_fill_values_become_nan():
    # Negative dummy values for B / Dst / E-field must be treated as missing.
    line = OMNI2_LINE.replace("4.0 -3.0 -0.6 -2.8 -1.3", "-999.9 -999.9 -999.9 -999.9 -999.9")  # words 13,16,17 = bx/by/bz
    r = parse_omni2_line(line)
    assert math.isnan(r.bx_gsm) and math.isnan(r.by_gsm) and math.isnan(r.bz_gsm)
    # Negative Dst fill dummy (e.g. -99999) -> NaN, not a range error.
    line2 = OMNI2_LINE.replace(" 0 20 ", " -99999 20 ")
    assert math.isnan(parse_omni2_line(line2).dst_nt)

def test_extra_range_validation_via_post_init():
    # Extra fields in _RANGES are validated by the single helper.
    with pytest.raises(OmniValidationError):
        OmniRecord(timestamp=utc(2024, 1, 1), resolution="hourly",
                   extra={"electric_field_mv_m": 999.99})
    assert OmniRecord(timestamp=utc(2024, 1, 1), resolution="hourly",
                      extra={"electric_field_mv_m": -50.0}).extra["electric_field_mv_m"] == -50.0
    assert OmniRecord(timestamp=utc(2024, 1, 1), resolution="hourly").extra == {}

def test_fetch_404_fails_immediately():
    calls = {"n": 0}
    def not_found(url, timeout):
        calls["n"] += 1
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
    with pytest.raises(OmniFetchError):
        fetch_bytes("http://x/missing", retries=3, backoff=0.001, fetcher=not_found)
    assert calls["n"] == 1  # no retry on 404 by default
    calls["n"] = 0
    with pytest.raises(OmniFetchError):
        fetch_bytes("http://x/missing", retries=2, backoff=0.001,
                    fetcher=not_found, retry_404=True)
    assert calls["n"] == 2  # configurable retry opt-in

def test_cache_composite_pk_keeps_hourly_and_1min(tmp_path):
    cache = OmniCache(tmp_path / "omni.db")
    hourly = parse_omni2_line(OMNI2_LINE)
    one_min = parse_hro_line(HRO_LINE.replace("2025 1 0 0", "2024 1 0 0"))
    assert one_min.timestamp == hourly.timestamp and one_min.resolution == "1min"
    cache.store([hourly, one_min])
    assert len(cache) == 2  # same timestamp, different resolutions: no overwrite
    assert cache.query(resolution="hourly")[0].resolution == "hourly"
    assert cache.query(resolution="1min")[0].resolution == "1min"
    cache.store([hourly])  # same (timestamp, resolution) replaces, not duplicates
    assert len(cache) == 2

def test_cache_migrates_legacy_single_pk(tmp_path):
    import sqlite3
    db = tmp_path / "legacy.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE omni (timestamp TEXT PRIMARY KEY, resolution TEXT, "
                 "speed_km_s REAL, density_cm3 REAL, temperature_k REAL, pressure_npa REAL, "
                 "bx_gsm REAL, by_gsm REAL, bz_gsm REAL, b_mag REAL, dst_nt REAL, kp REAL)")
    conn.execute("INSERT INTO omni VALUES (?, 'hourly', 306.0, 7.4, 31114.0, 1.35, 4.0, -2.8, -1.3, 5.3, 0.0, 7.0)",
                 ("2024-01-01T00:00:00+00:00",))
    conn.commit(); conn.close()
    cache = OmniCache(db)  # migration preserves the legacy row
    assert len(cache) == 1 and cache.query()[0].speed_km_s == 306.0
    cache.store([parse_hro_line(HRO_LINE.replace("2025 1 0 0", "2024 1 0 0"))])
    assert len(cache) == 2

def test_cache_preserves_extra_sqlite_and_parquet(tmp_path):
    cache = OmniCache(tmp_path / "omni.db")
    cache.store([parse_omni2_line(OMNI2_LINE), parse_hro_line(HRO_LINE)])
    rows = {r.resolution: r for r in cache.query()}
    assert rows["hourly"].extra["bartels"] == 2596
    assert math.isnan(rows["hourly"].extra["proton_flux_1mev"])
    assert rows["1min"].extra["ae_nt"] == 413.0
    assert rows["1min"].extra["id_imf"] == 51 and rows["1min"].extra["id_plasma"] == 99
    pq = tmp_path / "omni.parquet"
    cache.export_parquet(pq)
    loaded = OmniCache.load_parquet(tmp_path / "loaded.db", pq)
    rows2 = {r.resolution: r for r in loaded.query()}
    assert rows2["hourly"].extra["bartels"] == 2596
    assert rows2["1min"].extra["ae_nt"] == 413.0
