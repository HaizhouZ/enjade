"""Fixtures and configuration come from throughput.py --sandwich-adjoint."""

import hashlib
import json
import time
from dataclasses import asdict

import numpy as np
import torch

from enjade import Simulation, SimulationCfg, SolverSettings
from enjade.solver.adjoint import MeshAdjoint


def measure(name, out, cloth_scene, Targets, fixtures):
    out.mkdir()
    scene, free, fabric = cloth_scene(name)
    with np.load(fixtures / f"{name}.npz") as data:
        x, v, y, targets = (data[k][0] for k in ("x", "v", "y", "target"))
    controller = Targets(targets[None], free)
    cfg = SimulationCfg(
        dt=1 / 300,
        sweeps=15,
        solver=SolverSettings(inner=20, linesearch=True, hybrid_dat_coordinates="auto"),
    )
    cache = 65536 if name == "press1" else 1048576
    (out / "run.json").write_text(
        json.dumps(
            {
                "fixture": name,
                "world": 0,
                "material": str(fabric),
                "contact": str(scene.contact),
                "solver": asdict(cfg.solver),
                "sweeps": cfg.sweeps,
                "dt": cfg.dt,
                "cache_capacity": cache,
                "initial": {
                    k: hashlib.sha256(a.tobytes()).hexdigest()
                    for k, a in zip(("x", "v", "y", "target"), (x, v, y, targets))
                },
            },
            indent=2,
        )
    )
    sim = Simulation(scene, cfg=cfg, cache_capacity=cache)
    w = sim.world
    w.set_kinematics(x, v)
    w.set_targets(y)
    run = sim.capture_run(controller=controller, record=40)

    def advance(count, end):
        status = run.launch(count).result()
        if status["error"] or status["completed"] != end:
            raise RuntimeError(status)
        if sim._solvers[0].assembly.data.diagnostic.numpy().any():
            raise RuntimeError("Forward assembly diagnostic")

    def restart():
        run.reset()
        w.set_kinematics(x, v)
        w.set_targets(y)

    def digest(values):
        return hashlib.sha256(values.tobytes()).hexdigest()

    def positions():
        return run.records[0].positions.numpy()[1:]

    forward_ms = []
    for rep in range(3):
        if rep:
            restart()
        advance(8, 8)
        start = time.perf_counter()
        advance(32, 40)
        forward_ms.append(1000 * (time.perf_counter() - start) / 32)
        if not rep:
            baseline = positions()
        else:
            np.testing.assert_array_equal(positions(), baseline)
    print(name, "forward ms", forward_ms, "live rows", w.contact_history.control.numpy())
    result = {
        "forward_ms": forward_ms,
        "native_hash": digest(baseline),
        "live_rows": int(w.contact_history.control.numpy()[1]),
        "checks": {},
    }
    axes = {"normal": 2, "drag": 0}
    plate = slice(-100, None)
    assert targets.shape == (40, 200, 3) and np.all(targets[:, plate, 2] > 0)
    layer = free if name == "press1" else free // 4

    def seed(axis, top=False):
        rhs = torch.zeros((w.n, 3), device="cuda")
        size = layer if top else free
        rhs[free - size : free, axis] = 1.0 / size
        return rhs

    for steps in (1, 3, 5, 10):
        a = MeshAdjoint(sim, inner=steps)
        timing = time_backward(a, seed(2))
        grads = {}
        for key, axis in axes.items():
            g = seed(axis)
            grad = a.vjp(g)
            grads[key] = {
                "adjoint": float(grad.target[plate, axis].sum()),
                "relative_residual": float(a.residual.norm() / g.norm()),
            }
            if layer < free:
                local = a.vjp(seed(axis, top=True))
                grads[key]["top_layer"] = float(local.target[plate, axis].sum())
        a.check()
        result["checks"][steps] = dict(**timing, **grads)
        print("PCG", steps, timing, grads)
    a = MeshAdjoint(sim, inner=5)
    warm = a.snapshot()
    warm.vjp(seed(2))
    result["refill"] = time_gpu(warm.refresh)
    warm.check()
    for got, want in zip(warm.vjp(seed(2)), a.vjp(seed(2))):
        torch.testing.assert_close(got, want, atol=1.0e-6, rtol=1.0e-4)
    torch.cuda.synchronize()
    restart()
    advance(36, 36)
    tape = []
    recording_ms = []
    for step in range(37, 41):
        advance(1, step)
        start = time.perf_counter()
        tape.append(a.snapshot())
        torch.cuda.synchronize()
        recording_ms.append(1000 * (time.perf_counter() - start))
        # Exercise backward between native steps. It must not modify the rollout.
        live = a.vjp(seed(2))
        saved = tape[-1].vjp(seed(2))
        for u, t in zip(live, saved):
            torch.testing.assert_close(u, t, rtol=1.0e-4, atol=1.0e-6)
    np.testing.assert_array_equal(positions(), baseline)
    a.check()
    result.update(snapshot_ms=recording_ms, enabled_hash=digest(positions()), window={})
    for key, axis in axes.items():
        q = seed(axis)
        velocity = torch.zeros_like(q)
        controls = []
        for frame in reversed(tape):
            grad = frame.vjp(q, velocity)
            controls.append(float(grad.target[plate, axis].sum()))
            q, velocity = grad.position, grad.velocity
        a.check()
        result["window"][key] = {"controls": controls[::-1], "adjoint": sum(controls)}
    result["window"]["timing"] = time_backward(tape, seed(2))
    result["snapshot_bytes"] = [
        sum(
            t.numel() * t.element_size()
            for t in (
                frame.pcg.assembly.rows,
                frame.pcg.assembly.metadata,
                frame.pcg.assembly.coefficients,
                frame.pcg.assembly.inverse,
                *frame.contacts,
            )
        )
        for frame in tape
    ]
    print("4 frame grads", result["window"])
    # Hold the prefix and all solver budgets fixed. Translate the upper plate.
    ref = controller.poses.clone()
    for key, axis in axes.items():
        for frames in (1, 4):
            checks, top_checks = {}, {}
            for micron in (1, 3, 10):
                values, top_values = [], []
                inputs = []
                for sign in (-1, 1):
                    restart()
                    controller.poses.copy_(ref)
                    shift = controller.poses[0, -frames:, plate, axis]
                    shift.add_(sign * micron * 1.0e-6)
                    inputs.append(float((shift - ref[0, -frames:, plate, axis]).double().mean()))
                    advance(40, 40)
                    pos = positions()
                    np.testing.assert_array_equal(pos[:-frames], baseline[:-frames])
                    values.append(float(pos[-1, :free, axis].astype(np.float64).mean()))
                    top_values.append(
                        float(pos[-1, free - layer : free, axis].astype(np.float64).mean())
                    )
                top_checks[micron] = (top_values[1] - top_values[0]) / (inputs[1] - inputs[0])
                checks[micron] = (values[1] - values[0]) / (inputs[1] - inputs[0])
            if layer < free and frames == 1:
                result.setdefault("fd_top", {})[key] = top_checks
            print("FD", key, frames, checks)
            result.setdefault("fd", {}).setdefault(key, {})[frames] = checks
    (out / "gradients.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def time_backward(a, g):
    frames = a if isinstance(a, list) else [a]

    def backward():
        dx, dv = g, velocity
        outputs = []
        for frame in reversed(frames):
            grad = frame.vjp(dx, dv)
            outputs.append(grad.target)
            dx, dv = grad.position, grad.velocity
        return outputs

    velocity = torch.zeros_like(g)
    timing = time_gpu(backward)
    frames[0].check()
    return timing


def time_gpu(operation):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            operation()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = operation()
        samples = []
        for _ in range(5):
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(128):
                graph.replay()
            stop.record()
            stop.synchronize()
            samples.append(start.elapsed_time(stop) / 128)
        torch.testing.assert_close(output, operation(), atol=1.0e-6, rtol=1.0e-4)
        eager = []
        for _ in range(3):
            stream.synchronize()
            start_time = time.perf_counter()
            for _ in range(32):
                operation()
            stream.synchronize()
            eager.append(1000 * (time.perf_counter() - start_time) / 32)
        stream.synchronize()
    return {"cuda_ms": samples, "eager_ms": eager}
