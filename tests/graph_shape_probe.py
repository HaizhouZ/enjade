"""Export the graph for each real submission. Use only outside memcheck.

Compile cuda_graph_shape.cu as both a standalone program and a shared
library using nvcc -arch=sm_120 -O2 --cudart shared, adding -shared
-Xcompiler=-fPIC for the library. Pass -p graph_shape_probe --shape-dir NEW.
Set ENJADE_SHAPE_LIB to the absolute library path.
"""

import ctypes
import os
from pathlib import Path

import pytest

from enjade.common import runtime as gpu


def pytest_addoption(parser):
    parser.addoption("--shape-dir", type=Path, required=True)


def pytest_configure(config):
    root = config.getoption("--shape-dir")
    root.mkdir()
    export = ctypes.CDLL(os.environ["ENJADE_SHAPE_LIB"]).save_shape
    export.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    patch = pytest.MonkeyPatch()
    config.add_cleanup(patch.undo)
    replay = gpu.Graph.replay
    count = 0

    def emit(self):
        nonlocal count
        # Graph::graph is the first member in common/runtime.cc.
        graph = ctypes.c_void_p.from_address(self._graph)
        if not graph.value or export(graph, os.fsencode(root / f"{count}.shape")):
            raise RuntimeError("Unable to export this graph")
        count += 1
        return replay(self)

    patch.setattr(gpu.Graph, "replay", emit)
