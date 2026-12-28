"""Run the same workloads in separate processes for each checkout."""
import json
import sys
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from contracts.scenes import fluid_scene, slider, snapshot
from cuda.bindings import runtime as cu
from solver_helpers import box

from enjade import (
    MPMCfg,
    MPMClay,
    MPMSettings,
    RodCfg,
    SceneCfg,
    Simulation,
    SimulationCfg,
    SolverSettings,
)
from enjade.common import runtime as gpu
from enjade.model.primitive import Primitive
from enjade.model.scene import cloth


def cases(long):
    yield "rigid", SceneCfg(obstacles=(box(angular=(.2, .1, .4)),)), 1, None
    yield "fem", cloth(21), 1, None
    for kind in ("mesh", "box"):
        bodies, joint = slider()
        if kind == "box":
            bodies[1].primitives = (Primitive.box([.02] * 3),)
        sheet = cloth(9, size=.14, height=.144, pinned=False)
        for body in bodies:
            body.translation[:2] -= np.array([.14, .14])
        model = sheet.with_bodies(bodies, joints=[joint])
        model.contact.capacity = 1024
        yield f"joint-{kind}", model, 1, SimulationCfg(dt=.004, sweeps=5, solver=SolverSettings.mesh_hybrid())
    yield "rod", SceneCfg(rods={"rope": RodCfg(centerline=np.linspace(
        [.04, .04, .1], [1.32, .04, .1], 129), pinned=(0,))}), 1, None
    for n in ([8, 16, 32] if long else [16]):
        q = (np.indices((n,) * 3).reshape(3, -1).T - (n - 1) / 2) * .005 + .2
        spec = MPMCfg(positions=q, rest_volumes=.005**3, material=MPMClay(),
                      settings=MPMSettings(nodes=36, spacing=.012, dt=.002, sweeps=5))
        yield f"clay{n**3}", SceneCfg(mpm={"clay": spec}), 1, None
    yield "fluid", fluid_scene("none"), 1, None
    for n in ([1, 4, 16] if long else [4]):
        yield f"mixed{n}", fluid_scene("mixed"), n, None
    if long:
        scene = fluid_scene("mixed")
        clay = scene.mpm["clay"]
        scene.mpm["points"] = replace(clay, positions=clay.positions - [.06, .04, .025], surface=None)
        yield "mixed-samples", scene, 1, None
        for radius in (0, 2):
            cfg = SimulationCfg(sweeps=5, solver=SolverSettings(pcg_radius=radius, inner=8))
            yield f"plane{radius}", cloth(33, height=.0009, pinned=False), 1, cfg


def sample(model, width, cfg, path, eager):
    call = gpu._cuda
    free = gpu.memory_info()[0]
    sim = Simulation(model, cfg=cfg, num_envs=width)
    start = snapshot(sim)
    peak = free - gpu.memory_info()[0]
    times, capture = [], []
    begin, end = (call(cu.cudaEventCreate) for _ in range(2))
    steps = 12
    try:
        for _ in range(6):
            sim.reset()
            gpu.synchronize()
            t = perf_counter()
            if eager:
                sim.graph = None
            else:
                sim.enable_graph()
            gpu.synchronize()
            capture.append((perf_counter() - t) * 1000)
            stream = gpu.current_stream().cuda_stream
            call(cu.cudaEventRecord, begin, stream)
            for _ in range(steps):
                sim.step()
            call(cu.cudaEventRecord, end, stream)
            call(cu.cudaEventSynchronize, end)
            peak = max(peak, free - gpu.memory_info()[0])
            times.append(call(cu.cudaEventElapsedTime, begin, end) / steps)
    finally:
        for event in (begin, end):
            call(cu.cudaEventDestroy, event)
    np.savez(path, **start, **{"end-" + k: v for k, v in snapshot(sim).items()})
    ms = median(times[1:])
    return {"steps": steps, "ms": ms, "samples": times, "env_steps_s": 1000 * width / ms, "capture_ms": median(capture[1:]),
                "allocated_bytes": peak, "dt": sim.dt, "sweeps": sim.sweeps,
                "settings": str(sim.pcg_options), "plan": sim.execution_report()[0]}


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir()
    long = "long" in sys.argv
    results = {}
    for name, model, width, cfg in cases(long):
        results[name] = sample(model, width, cfg, out / name, False)
        if long and name == "fem":
            results["eager"] = sample(model, width, cfg, out / "eager", True)
    (out / "metrics.json").write_text(json.dumps(results, default=str, indent=2))
