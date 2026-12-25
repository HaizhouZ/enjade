"""Optional pytest plugin checking BSR storage identity across graph replay.

Use pytest -s -p graph_storage_probe with tests on PYTHONPATH. Driver
queries can perturb timing. No synchronization, memory edits or strong
references to graphs, worlds or device buffers are added by this probe.
"""

import os
from weakref import WeakKeyDictionary

from cuda.bindings import driver

from enjade import Simulation
from enjade.solver.lifecycle import StepGraph
from enjade.solver.rod import CudaRod, _RodGraph


def _identity(tensor):
    pointer = tensor.data_ptr()
    code, base, length = driver.cuMemGetAddressRange(pointer)
    if code != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"Address range unavailable for {pointer:#x} ({code})")
    code, key = driver.cuPointerGetAttribute(
        driver.CUpointer_attribute.CU_POINTER_ATTRIBUTE_BUFFER_ID, pointer
    )
    if code != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"Allocation identity unavailable for {pointer:#x} ({code})")
    size = tensor.numel() * tensor.element_size()
    if not int(base) <= pointer <= int(base) + length - size:
        raise RuntimeError(f"View outside CUDA allocation at {pointer:#x}")
    return f"{pointer:#x}/{size}/{int(key)}"


def _storage(sim):
    result = {"status": _identity(sim._status)}
    for i, owner in enumerate(sim._solvers):
        data = owner.assembly.data
        for name in ("active", "forces"):
            tensor = getattr(data, name, None)
            if tensor is not None and tensor.numel():
                result[f"{name}[{i}]"] = _identity(tensor)
    return result


def _log(line):
    os.write(1, (line + "\n").encode())


def pytest_configure(config):
    import pytest

    bound = WeakKeyDictionary()
    patch = pytest.MonkeyPatch()
    config.add_cleanup(patch.undo)
    capture, replay = Simulation.enable_graph, StepGraph.replay

    def record(sim):
        result = capture(sim)
        bound[sim.graph] = _storage(sim)
        _log(f"capture {id(sim.graph)} {bound[sim.graph]}")
        return result

    init_rod, replay_rod = CudaRod.__init__, _RodGraph.replay

    def record_rod(rod, *args, **kwargs):
        init_rod(rod, *args, **kwargs)
        if rod.simulation is not None:
            bound[rod.graph] = _storage(rod.simulation)
            _log(f"capture {id(rod.graph)} {bound[rod.graph]}")

    def verify(graph):
        owner = graph._owner()
        if owner is not None and owner.graph is graph:
            rod = isinstance(graph, _RodGraph)
            sim = owner.simulation if rod else owner
            if sim is not None:
                actual = _storage(sim)
                if actual != bound[graph]:
                    raise RuntimeError(
                        f"Rebound graph storage {bound[graph]} -> {actual}"
                    )
                at = owner.frames if rod else sim.time
                _log(f"replay {id(graph)} {at:.6g} {actual}")
        return (replay_rod if isinstance(graph, _RodGraph) else replay)(graph)

    patch.setattr(CudaRod, "__init__", record_rod)
    patch.setattr(_RodGraph, "replay", verify)
    patch.setattr(Simulation, "enable_graph", record)
    patch.setattr(StepGraph, "replay", verify)
