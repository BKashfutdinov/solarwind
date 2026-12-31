"""Deprecated shim: legacy ``viz.plot3d`` re-exports.

``plot3d`` no longer re-exports ``scene_builder`` / ``swpc`` helpers.
Import them from their real homes instead:

* ``solarwind.application.scene_builder`` (``build_scene`` etc.)
* ``solarwind.infrastructure.ingest.swpc`` (``fetch_latest_valid``)

This shim exists only so old ``from ...plot3d import <name>`` code keeps
working; it warns on import of the deprecated names.
"""
import warnings

from solarwind.application.scene_builder import (  # noqa: F401
    DEFAULT_DRIVERS, DEFAULT_TLE, build_scene, earth_grid, field_lines,
    mlt_from_gsm, orbit_track, surface_grids,
)
from solarwind.infrastructure.ingest.swpc import fetch_latest_valid  # noqa: F401

warnings.warn(
    "solarwind.infrastructure.viz.plot3d_shim is deprecated; "
    "import from solarwind.application.scene_builder or "
    "solarwind.infrastructure.ingest.swpc directly",
    DeprecationWarning, stacklevel=2,
)

__all__ = [
    "DEFAULT_DRIVERS", "DEFAULT_TLE", "build_scene", "earth_grid",
    "field_lines", "mlt_from_gsm", "orbit_track", "surface_grids",
    "fetch_latest_valid",
]
