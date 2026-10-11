"""Frozen equivalence and Nsight cost of separate initialization phases.

The reference uses the original fused kernel on the exact same loaded state.
"""

# ruff: noqa: E402
import argparse
import json
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--case", default="two_gripper_grasping")
p.add_argument("--worlds", type=int, default=1)
p.add_argument("--frame", type=int, default=180)
p.add_argument("--margin", type=float)
p.add_argument("--profile", action="store_true")
p.add_argument("--no-rf", action="store_true")
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
sys.path[:0] = ["src", "tests/motosim", "tests/grasp", "scripts"]
import torch
from scenes import build, control
from vertex_lab.runtime import Simulation
from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg
from vertex_lab.tile_compact_material import make_generic_local

if a.case == "grasp":
    from grasp_input import load_input

    model, motion, identity = load_input()
    meta = identity["profile"]["run_defaults"] | dict(
        gravity=(0, 0, -9.81 * model.units_per_meter)
    )
else:
    model, meta = build(a.case)
if a.margin:
    model.contact.margin = a.margin
sim = Simulation(
    [model.clone() for _ in range(a.worlds)],
    dt=meta["dt"],
    sweeps=20,
    gravity=meta["gravity"],
    cache_capacity=meta.get("cache_capacity", 262144),
)
install_dual_state_local_pcg(sim, 5, residual_forwarding=not a.no_rf)
sim.enable_graph()


def controls(frame):
    for w in sim.worlds:
        if a.case == "grasp":
            goal = model.rest.copy()
            for side in (1, 2):
                goal[motion["group"] == side] += (
                    motion["targets"][frame, side - 1] - motion["targets"][0, side - 1]
                )
            w.set_targets(goal)
        else:
            control(w, a.case, frame * meta["dt"])


for frame in range(1, a.frame):
    controls(frame)
    sim.step()
controls(a.frame)
for wi, w in enumerate(sim.worlds):
    if wi:
        w.force[:, 0].fill_(0.001 * wi)
sim.graph = None
b = sim.runtime_batches[0]
rf = b.compact_local.pcg
base = getattr(rf, "base", rf)
local = base.local
original = rf.initialize
calls = 0
init_args = None


class Ready(Exception):
    pass


def stop(*args):
    global calls, init_args
    calls += 1
    if calls == 5:
        init_args = args
        raise Ready()
    original(*args)


rf.initialize = stop
try:
    sim.step()
except Ready:
    pass
else:
    raise AssertionError("no initialization captured")
rf.initialize = original
# Reconstruct the fused reference without altering physics or the loaded state.
local.init_prerequisites = {}
for name, config in base.material_configs.items():
    local.bindings[name] = local.bindings[name] | {
        "InitMaterial": local.values["InitMaterial"]
    }
    local._register(name, make_generic_local(**config, pcg="init", rf=not a.no_rf))
names = (
    "RFHistory",
    "PcgProducts",
    "PcgInv",
    "PcgResidual",
    "PcgDirection",
    "PcgDisplacement",
    "PcgDiagnostic",
    "RFSeed",
    "ContactH",
    "ContactPrevious",
    "ContactResponse",
)
buffers = {k: base.values[k] for k in names if k in base.values}
buffers["BodyInverse"] = base.body_inverse
saved = {k: v.clone() for k, v in buffers.items()}
ready = local.contact_response_ready
kernels = {k: local.kernels[k] for k in base.material_configs}
bindings = {k: local.bindings[k] for k in base.material_configs}


def restore():
    for k, v in saved.items():
        buffers[k].copy_(v)
    local.contact_response_ready = ready
    torch.cuda.synchronize()


restore()
original(*init_args)
torch.cuda.synchronize()
reference = {k: v.clone() for k, v in buffers.items()}
for name, config in base.material_configs.items():
    base._register_initialization(name, config, rf=not a.no_rf)
restore()
original(*init_args)
torch.cuda.synchronize()
result = {}
for k, ref in reference.items():
    actual = buffers[k]
    if ref.dtype == torch.int32:
        assert torch.equal(ref, actual)
        continue
    error = (actual - ref).float()
    nr = float(ref.norm())
    ne = float(error.norm())
    ma = float(error.abs().max())
    result[k] = dict(
        reference_norm=nr, error_norm=ne, relative=ne / max(nr, 1e-30), max_abs=ma
    )
    assert torch.isfinite(actual).all(), k
    assert ne <= 2e-5 * max(nr, 1e-12), (k, result[k])
    axis = 0 if k == "ContactResponse" else ref.ndim - 1
    if ref.shape[axis] == a.worlds:
        en = error.movedim(axis, 0).reshape(a.worlds, -1).norm(dim=1)
        rn = ref.movedim(axis, 0).reshape(a.worlds, -1).norm(dim=1)
        result[k]["per_world_relative"] = (en / rn.clamp_min(1e-30)).tolist()
        assert (en <= 2e-5 * rn.clamp_min(1e-12)).all(), (k, result[k])
repeated = {k: v.clone() for k, v in buffers.items()}
restore()
original(*init_args)
torch.cuda.synchronize()
assert all(torch.equal(v, buffers[k]) for k, v in repeated.items())
from vertex_lab.fields import Field

integers = base.values["AllI"]
lo = base.layout[Field.contact_offsets]
offset = integers[:, lo : lo + base.geometry_n + 1]
degrees = offset[:, 1:] - offset[:, :-1]
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(
    json.dumps(
        dict(
            case=a.case,
            worlds=a.worlds,
            frame=a.frame,
            margin=a.margin,
            max_degree=int(degrees.max()),
            incidences=int(degrees.sum()),
            errors=result,
            deterministic=True,
        ),
        indent=2,
    )
)
print(
    "HASHES",
    json.dumps(
        {
            k: v
            for k, v in local.hashes.items()
            if k in base.material_configs or k.endswith("_material_init")
        }
    ),
    flush=True,
)
print("PASS", a.case, a.worlds, "degree", int(degrees.max()), result, flush=True)

if a.profile:
    candidate = {k: local.kernels[k] for k in base.material_configs}
    candidate_bindings = {k: local.bindings[k] for k in base.material_configs}
    graphs = []
    prerequisites = local.init_prerequisites.copy()
    for name, selected in [("baseline", kernels), ("candidate", candidate)]:
        local.init_prerequisites = prerequisites if name == "candidate" else {}
        local.bindings.update(candidate_bindings if name == "candidate" else bindings)
        local.kernels.update(selected)
        restore()
        original(*init_args)
        torch.cuda.synchronize()
        restore()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            original(*init_args)
        graphs.append((name, graph))
    for _ in range(12):
        for name, graph in graphs:
            restore()
            graph.replay()
            torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for repeat in range(24):
        for name, graph in graphs:
            restore()
            with torch.cuda.nvtx.range(f"measure/{name}/{repeat}"):
                graph.replay()
                torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
