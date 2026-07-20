"""Paths for repository assets, outputs, and externally supplied MANO files.

The project is commonly used from a source checkout, but the small public
assets are also included in built wheels. Environment variables take priority:

- ``DAS_EGO_HUG_ROOT``: repository/workspace root;
- ``DAS_EGO_HUG_ASSETS``: directory containing public ``.npy/.json`` assets;
- ``MANO_MODELS_DIR``: separately downloaded MANO model directory;
- ``DAS_EGO_HUG_OUTPUTS``: default output directory.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _existing_directory(value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value).expanduser().resolve()
    return path if path.is_dir() else None


def _source_root() -> Path | None:
    """Find a source checkout containing ``assets/norm_stats.json``."""
    candidates = [
        Path(__file__).resolve().parents[2],
        Path.cwd().resolve(),
    ]
    for candidate in candidates:
        if (candidate / "assets" / "norm_stats.json").is_file():
            return candidate
    return None


def _asset_root(project_root: Path) -> Path:
    override = _existing_directory(os.environ.get("DAS_EGO_HUG_ASSETS"))
    if override is not None:
        return override

    source_assets = project_root / "assets"
    if (source_assets / "norm_stats.json").is_file():
        return source_assets

    installed_assets = (
        Path(sys.prefix)
        / "share"
        / "das-ego-hug-pipeline"
        / "assets"
    )
    if (installed_assets / "norm_stats.json").is_file():
        return installed_assets

    # Keep a deterministic path so downstream errors clearly report what is
    # missing instead of silently selecting unrelated files.
    return source_assets


PROJECT_ROOT = (
    _existing_directory(os.environ.get("DAS_EGO_HUG_ROOT"))
    or _source_root()
    or Path.cwd().resolve()
)
ASSETS_ROOT = _asset_root(PROJECT_ROOT)

# MANO is license-restricted and must be supplied separately.
MANO_MODELS_FOLDER = (
    _existing_directory(os.environ.get("MANO_MODELS_DIR"))
    or ASSETS_ROOT / "mano"
)
MANO_RIGHT_MESH_FACES_FILE = ASSETS_ROOT / "mano_rhand_mesh_faces.npy"
MANO_RIGHT_SHAPE_FILE = ASSETS_ROOT / "mano_rhand_shape.npy"
NORM_STATS_FILE = ASSETS_ROOT / "norm_stats.json"
OUTPUTS_FOLDER = Path(
    os.environ.get("DAS_EGO_HUG_OUTPUTS", str(PROJECT_ROOT / "outputs"))
).expanduser().resolve()
