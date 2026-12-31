"""Isolated eager probe. Instrumentation never runs in a timed comparison."""

from collections import defaultdict
from collections.abc import Callable
from time import perf_counter

import numpy as np
import pytest
from contracts.scenes import solids
from cuda.bindings import runtime as cu
from solver_helpers import cloth

from enjade import Simulation, SimulationCfg, SolverSettings
from enjade.backend import runtime as gpu


def probe() -> dict[str, object]:
    sim = Simulation(
        cloth(33, height=0.0009, pinned=False),
        cfg=SimulationCfg(sweeps=5, solver=SolverSettings(inner=8)),
    )
    sim.graph = None
    sim.step()
    (solver,) = sim.execution.solvers
    events: dict[str, list[tuple[cu.cudaEvent_t, cu.cudaEvent_t]]] = defaultdict(list)
    call = gpu.cuda_call

    def timed[**P, T](name: str, method: Callable[P, T]) -> Callable[P, T]:
        def run(*args: P.args, **kwargs: P.kwargs) -> T:
            stream = gpu.current_stream().cuda_stream
            start, end = (call(cu.cudaEventCreate) for _ in range(2))
            events[name].append((start, end))
            call(cu.cudaEventRecord, start, stream)
            result = method(*args, **kwargs)
            call(cu.cudaEventRecord, end, stream)
            return result

        return run

    try:
        with pytest.MonkeyPatch.context() as patch:
            for owner, name in (
                (solver, "refresh_outer"),
                (solver, "assemble_outer"),
                (solver.pcg, "solve"),
                (solver, "finish_outer"),
            ):
                patch.setattr(owner, name, timed(name, getattr(owner, name)))
            sim.step()
            gpu.synchronize()
        phases = {
            name: sum(call(cu.cudaEventElapsedTime, *pair) for pair in pairs)
            for name, pairs in events.items()
        }
        if len(phases) != 4:
            raise ValueError(f"Incomplete phase measurement: {phases}")
    finally:
        for pairs in events.values():
            for pair in pairs:
                for event in pair:
                    call(cu.cudaEventDestroy, event)
    residual = solver.pcg.workspace.residual.numpy(expected=np.float32).astype(float)
    mixed = Simulation(solids())
    mixed.enable_graph()
    mixed.step()
    gpu.synchronize()
    start = perf_counter()
    mixed.step()
    gpu.synchronize()
    elapsed = (perf_counter() - start) * 1000
    return {
        "plane_ms": phases,
        "fixed_inner_updates": len(events["solve"]) * solver.pcg.inner,
        "last_workspace_residual_l2": float(np.linalg.norm(residual)),
        "mixed_step_ms": elapsed,
    }
