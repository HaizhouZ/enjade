# ruff: noqa: E402
"""Same-state capture, operator check and Nsight-only performance driver."""

import sys
import os

sys.path[:0] = [os.environ.get("VERTEX_LAB_SOURCE", "src")]
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation
from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg


def tensors(sim):
    result = {}
    for j, w in enumerate(sim.worlds):
        result.update({f"w{j}.arg{k}": t for k, t in enumerate(w.args)})
        result.update(
            {f"w{j}.{k}": t for k, t in vars(w).items() if isinstance(t, torch.Tensor)}
        )
    for j, b in enumerate(sim.runtime_batches):
        result.update({f"b{j}.arg{k}": t for k, t in enumerate(b.args)})
        for name, obj in [
            ("storage", b.storage),
            ("local", b.compact_local.values),
            ("cache", vars(b.search_cache)),
            ("grouped", vars(b.search_cache.grouped)),
            ("pcg", vars(b.compact_local.pcg)),
            ("base", vars(b.compact_local.pcg.base)),
            ("body", vars(b.rigid_bodies)),
        ]:
            result.update(
                {
                    f"b{j}.{name}.{k}": t
                    for k, t in obj.items()
                    if isinstance(t, torch.Tensor)
                }
            )
        for k, (_, bounds, *_) in enumerate(b.trees):
            result[f"b{j}.tree{k}"] = bounds
    return result


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("mode", choices=["capture", "measure"])
    ap.add_argument("--cheap-trial", action="store_true")
    ap.add_argument("output", type=Path)
    ap.add_argument(
        "--snapshot",
        type=Path,
        default=Path("results/contact-optimization-capture.npz"),
    )
    ap.add_argument("--worlds", type=int, default=1)
    ap.add_argument("--inner", type=int, default=5)
    ap.add_argument("--graph-repeats", type=int, default=2)
    ap.add_argument(
        "--model",
        type=Path,
        default=Path("results/motosim-dat-fix/sandwich-20x5/model.npz"),
    )
    ap.add_argument(
        "--steady",
        action="store_true",
        help="Warm GPU graph and restore from resident device snapshots",
    )
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    m = Model.load(a.model)
    sim = Simulation(
        [m.clone() for _ in range(a.worlds)],
        dt=0.01,
        sweeps=20,
        gravity=(0, 0, -9.81),
        cache_capacity=262144,
    )
    install_dual_state_local_pcg(sim, a.inner, residual_forwarding=True)
    if a.cheap_trial:
        from cheap_trial import install

        install(sim, 20)
    sim.enable_graph()
    if a.mode == "capture":
        for _ in range(10):
            sim.step()
        arrays = tensors(sim)
        # Retain a single copy per exact tensor view; aliases restore together.
        seen = {}
        unique = {}
        aliases = {}
        for key, t in arrays.items():
            identity = (t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype)
            if identity not in seen:
                seen[identity] = key
                unique[key] = t.cpu().numpy()
            aliases[key] = seen[identity]
        np.savez_compressed(a.snapshot, **unique)
        a.snapshot.with_suffix(".json").write_text(json.dumps(aliases))
    data = np.load(a.snapshot)
    alias = json.loads(a.snapshot.with_suffix(".json").read_text())
    live = tensors(sim)
    resident = (
        {key: torch.from_numpy(data[key]).cuda() for key in set(alias.values())}
        if a.steady
        else None
    )

    def restore():
        for key, t in live.items():
            # These buffers are static scheduling metadata or overwritten partials.
            if any(
                x in key
                for x in (
                    "PcgProducts",
                    "RFSeed",
                    "seed_parts",
                    "base.products",
                    "BodyPartial",
                    "BodyChunks",
                    "BodyRanges",
                    "body.partial",
                    "body.chunks",
                    "body.ranges",
                    "dual_state_body_partial",
                    "dual_state_body_chunks",
                    "dual_state_body_ranges",
                )
            ):
                continue
            if key not in alias and "contact_slot_episode" in key:
                # Pre-persistence captures have no lease; their live rows start
                # with a full episode. Free-slot values are ignored until birth.
                t.fill_(1)
            if key in alias:
                v = resident[alias[key]] if resident is not None else data[alias[key]]
                if tuple(v.shape) != tuple(t.shape):
                    raise ValueError((key, v.shape, t.shape))
                t.copy_(v if resident is not None else torch.from_numpy(v).to(t.device))
        sim.time = 0.1
        sim.failed = False

    b = sim.runtime_batches[0]
    pcg = b.compact_local.pcg
    graph = sim.graph
    sim.graph = None
    restore()
    # Warm compilation and profile local actions on one frozen linearization.
    original = pcg.initialize

    class CaptureReady(Exception):
        pass

    def initialize(*args):
        original(*args)
        raise CaptureReady()

    pcg.initialize = initialize
    try:
        sim.step()
    except CaptureReady:
        pass
    pcg.initialize = original
    b.in_nonlocal_step = False
    baseline_rhs = pcg.residual.cpu().numpy().copy()
    baseline_inv = pcg.inverse.cpu().numpy().copy()
    body_inv = pcg.body_inverse.cpu().numpy().copy()
    rng = np.random.default_rng(932)
    directions = rng.normal(size=tuple(pcg.direction.shape)).astype("float32")
    pcg.direction.copy_(torch.from_numpy(directions).cuda())
    pcg.matrix_action()
    operator = pcg.action.cpu().numpy().copy()
    np.savez_compressed(
        a.output / "operator.npz",
        rhs=baseline_rhs,
        inverse=baseline_inv,
        body_inverse=body_inv,
        direction=directions,
        action=operator,
    )
    if a.steady:
        warm = torch.cuda.CUDAGraph()
        with torch.cuda.graph(warm):
            for _ in range(100):
                pcg.matrix_action()
        for _ in range(100):
            warm.replay()
        torch.cuda.synchronize()
    # Synchronization boundaries enclose each independently restored frame.
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    with torch.cuda.nvtx.range("measure/frozen_action"):
        for _ in range(10):
            pcg.matrix_action()
        torch.cuda.synchronize()
    runs = [("eager", None), ("graph", graph), ("graph_repeat", graph)]
    runs += [(f"graph_repeat_{i}", graph) for i in range(2, a.graph_repeats)]
    for label, g in runs:
        restore()
        if a.steady:
            # Output serialization/host work can downclock a laptop GPU between
            # independent frames. Rewarm, then restore all modified scratch.
            for _ in range(100):
                warm.replay()
            restore()
        sim.graph = g
        torch.cuda.synchronize()
        with torch.cuda.nvtx.range("measure/" + label):
            sim.step()
            torch.cuda.synchronize()
        np.savez_compressed(
            a.output / (label + ".npz"),
            q=np.array([w.positions() for w in sim.worlds]),
            pose=b.rigid_bodies.committed.cpu().numpy(),
        )
    torch.cuda.cudart().cudaProfilerStop()
    x = np.load(a.output / "graph.npz")["q"]
    y = np.load(a.output / "graph_repeat.npz")["q"]
    np.testing.assert_array_equal(x, y)
    (a.output / "report.json").write_text(
        json.dumps(
            dict(
                worlds=a.worlds,
                inner=a.inner,
                outer=20,
                dt=0.01,
                model=str(a.model),
                snapshot=str(a.snapshot),
                contact_margin_m=m.contact.margin / m.units_per_meter,
                steady=a.steady,
                cheap_trial=a.cheap_trial,
                rewarm_each_frame=a.steady,
                repeat_bitwise=True,
                finite=bool(np.isfinite(x).all()),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
