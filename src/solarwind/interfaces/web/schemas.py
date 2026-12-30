"""Pydantic schemas for the web interface (request/response shapes).

Kept separate from ``app.py`` so handlers stay thin; FastAPI still
validates query params with ``Query`` for ``n_lines``.
"""
try:
    from pydantic import BaseModel, Field
except ImportError:  # pragma: no cover
    BaseModel = object  # type: ignore
    def Field(*a, **k): return None


class DriversResponse(BaseModel):
    n_cm3: float
    v_kms: float
    bx: float = 0.0
    by: float = 0.0
    bz: float = 0.0
    live: bool = False
    time_tag: str | None = None
    error: str | None = None


class HealthResponse(BaseModel):
    status: str = "ok"
