import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from fastapi.testclient import TestClient

import viz.web as web
import viz.plot3d as plot3d


@pytest.fixture()
def client():
    return TestClient(web.app)


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_drivers_swpc_unavailable_fallback(client, monkeypatch):
    # Mock SWPC unavailable at the fetch_latest_valid level: the real
    # fetch_drivers() must fall back to nominal drivers, live=False.
    monkeypatch.setattr(plot3d, "fetch_latest_valid",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("SWPC unavailable")))
    resp = client.get("/api/drivers")
    assert resp.status_code == 200
    data = resp.json()
    assert data["live"] is False
    assert data["n_cm3"] == plot3d.DEFAULT_DRIVERS["n_cm3"]
    assert data["v_kms"] == plot3d.DEFAULT_DRIVERS["v_kms"]
    assert data["bz"] == 0.0


def test_drivers_live(client, monkeypatch):
    monkeypatch.setattr(web, "fetch_drivers", lambda: {
        "n_cm3": 5.0, "v_kms": 400.0, "bx": 1.0, "by": 2.0, "bz": -3.0,
        "live": True, "time_tag": "2024-01-01T00:00:00Z"})
    resp = client.get("/api/drivers")
    assert resp.status_code == 200
    assert resp.json()["bz"] == -3.0
    assert resp.json()["live"] is True


def _mock_scene(monkeypatch, captured):
    def fake_build_scene(*args, **kw):
        return {"drivers": {"n_cm3": 5.0, "v_kms": 400.0, "bx": 0.0, "by": 0.0, "bz": 0.0},
                "field_lines": ["default"]}
    def fake_field_lines(drivers, n_lines=8, **kw):
        captured["n_lines"] = n_lines
        return [f"line-{n_lines}"]
    monkeypatch.setattr(web, "build_scene", fake_build_scene)
    monkeypatch.setattr(plot3d, "field_lines", fake_field_lines)


def test_scene_default(client, monkeypatch):
    captured = {}
    _mock_scene(monkeypatch, captured)
    resp = client.get("/api/scene")
    assert resp.status_code == 200
    assert resp.json()["field_lines"] == ["default"]
    assert captured == {}  # n_lines==8 uses build_scene default


@pytest.mark.parametrize("n", [1, 2, 8, 31, 32])
def test_scene_n_lines_boundaries_valid(client, monkeypatch, n):
    captured = {}
    _mock_scene(monkeypatch, captured)
    resp = client.get(f"/api/scene?n_lines={n}")
    assert resp.status_code == 200
    if n != 8:
        assert captured["n_lines"] == n
        assert resp.json()["field_lines"] == [f"line-{n}"]


@pytest.mark.parametrize("n", [0, -1, 33, 100])
def test_scene_n_lines_out_of_range(client, n):
    resp = client.get(f"/api/scene?n_lines={n}")
    assert resp.status_code == 422


def test_scene_n_lines_non_integer(client):
    assert client.get("/api/scene?n_lines=abc").status_code == 422
