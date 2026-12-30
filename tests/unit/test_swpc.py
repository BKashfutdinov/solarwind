import math
import pytest
import solarwind.infrastructure.ingest.swpc as swpc

class FakeResp:
    def __init__(self, payload): self._p = payload
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def read(self): return self._p.encode()

@pytest.fixture()
def fake_urlopen(monkeypatch):
    def set_payload(payload):
        monkeypatch.setattr(swpc.urllib.request, "urlopen", lambda *a, **k: FakeResp(payload))
    return set_payload

def test_non_list_response_rejected(fake_urlopen):
    fake_urlopen('{"proton_density": 5}')
    with pytest.raises(RuntimeError):
        swpc.fetch_latest_valid("x", ["proton_density"])

def test_nan_bool_and_string_values_skipped(fake_urlopen):
    fake_urlopen('[{"proton_density": NaN, "proton_speed": 400}, {"proton_density": true, "proton_speed": 400}, {"proton_density": "5", "proton_speed": 400}, {"proton_density": 5.0, "proton_speed": 400.0}]')
    # reversed order: valid last row is scanned first; use all-invalid payload instead
    fake_urlopen('[{"proton_density": NaN, "proton_speed": 400}, {"proton_density": true, "proton_speed": 400}, {"proton_density": "5", "proton_speed": 400}]')
    with pytest.raises(RuntimeError):
        swpc.fetch_latest_valid("x", ["proton_density", "proton_speed"])

def test_inf_and_none_skipped_valid_row_returned(fake_urlopen):
    fake_urlopen('[{"proton_density": 5.0, "proton_speed": 400.0}, {"proton_density": null, "proton_speed": 400.0}]')
    row = swpc.fetch_latest_valid("x", ["proton_density", "proton_speed"])
    assert row == {"proton_density": 5.0, "proton_speed": 400.0}
    fake_urlopen('[{"proton_density": Infinity, "proton_speed": 400.0}]')
    with pytest.raises(RuntimeError):
        swpc.fetch_latest_valid("x", ["proton_density", "proton_speed"])
