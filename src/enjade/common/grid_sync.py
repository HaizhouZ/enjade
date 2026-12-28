"""Cooperative barrier shared by contact, joint and linear solve kernels."""
import os
from pathlib import Path

from cutlass import cute

_sync_bc = Path(__file__).with_name("grid_sync.bc")
if not _sync_bc.is_file():
    _sync_bc = Path(__file__).resolve().parents[3] / "build/cmake/generated/grid_sync.bc"


@cute.extern(name="vertex_grid_sync", overloaded=False, source=cute.BitCode(
    os.environ.get("VERTEX_GRID_SYNC_BC", str(_sync_bc))
))
def _grid_sync() -> None:
    ...
