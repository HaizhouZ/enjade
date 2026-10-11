"""Frozen BSR/full-local oracle and Nsight throughput; native artifacts only."""

# ruff: noqa: E402
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path[:0] = ["src", "tests/performance", "scripts", "examples"]
import torch
from vertex_lab.runtime import Simulation
from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg
from vertex_lab.aot import Library
from bsr_runtime import MaterialBSR

p = argparse.ArgumentParser(__doc__)
p.add_argument("--scene", choices=["6603", "franka"], default="franka")
p.add_argument("--worlds", type=int, default=1)
p.add_argument("--grid", type=int, default=45)
p.add_argument("--frame", type=int, default=144)
p.add_argument("--replays", type=int, default=16)
p.add_argument("--frozen-input", type=Path)
p.add_argument("--bank-library", type=Path)
p.add_argument("--prepared-kinds", type=int, choices=(2, 7), default=7)
p.add_argument(
    "--defer-profile",
    action="store_true",
    help="Return captured graphs to an interleaved-scene driver",
)
p.add_argument("--library", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument(
    "--variants", nargs="*", help="Run only named variants, retaining matrixfree oracle"
)
a = p.parse_args()
if a.worlds not in (1, 2, 4, 8):
    p.error("This complete-local harness requires one native batch: worlds=1/2/4/8")
a.output.mkdir(parents=True, exist_ok=True)
if a.scene == "6603":
    from grasp_input import load_input

    model, motion, _ = load_input()
else:
    from franka_cloth import build, targets, gravity_efforts

    model, _ = build(a.grid)
sim = Simulation(
    [model.clone() for _ in range(a.worlds)],
    dt=1 / 120,
    sweeps=20,
    gravity=(0, 0, -9.81 * model.units_per_meter),
    cache_capacity=1048576 if a.scene == "6603" else 262144,
)
install_dual_state_local_pcg(sim, 5, residual_forwarding=True)
local = sim.runtime_batches[0].compact_local
rf = local.pcg
base = rf.base
sim.enable_graph()


def control(frame):
    if a.scene == "6603":
        q = model.rest.copy()
        for side in (1, 2):
            q[motion["group"] == side] += (
                motion["targets"][frame, side - 1] - motion["targets"][0, side - 1]
            )
        for w in sim.worlds:
            w.set_targets(q)
    else:
        for w in sim.worlds:
            efforts = gravity_efforts(model, w.body_pose.cpu().numpy())
            for j in range(len(model.joints)):
                w.set_joint_control(
                    j,
                    target=targets(frame / 120)[j],
                    velocity=(targets(frame / 120)[j] - targets((frame - 1) / 120)[j])
                    * 120,
                    effort=float(efforts[j]),
                )


for frame in range(1, 1 if a.frozen_input else a.frame):
    control(frame)
    sim.step()
control(a.frame)
sim.graph = None
initialize = rf.initialize
calls = 0
init_args = None


class Frozen(Exception):
    pass


def freeze(*args):
    global calls, init_args
    calls += 1
    if calls == 5:
        init_args = args
        raise Frozen
    initialize(*args)


rf.initialize = freeze
try:
    sim.step()
except Frozen:
    pass
finally:
    rf.initialize = initialize
assert init_args is not None
owners = {}
if base.body_owner is not None:
    owners["body"] = base.body_owner
    if base.body_owner.joints is not None:
        owners["joint"] = base.body_owner.joints
owner_tensors = {
    f"{name}/{key}": value
    for name, owner in owners.items()
    for key, value in vars(owner).items()
    if isinstance(value, torch.Tensor)
}
if a.frozen_input:
    frozen = torch.load(a.frozen_input, map_location="cpu", weights_only=True)
    skipped = []
    for key, value in frozen["values"].items():
        dst = local.values[key]
        if dst.shape == value.shape:
            dst.copy_(value)
        elif len(dst.shape) == len(value.shape):
            axes = [i for i, (x, y) in enumerate(zip(value.shape, dst.shape)) if x != y]
            if (
                len(axes) == 1
                and value.shape[axes[0]] == 1
                and dst.shape[axes[0]] == a.worlds
            ):
                dst.copy_(value.expand(dst.shape))
            else:
                skipped.append(key)
        else:
            skipped.append(key)
    assert set(skipped) <= {
        "PcgProducts",
        "RFSeed",
        "InitMaterial",
        "InitMaterialScratch",
    }, skipped
    for key, value in frozen["owners"].items():
        dst = owner_tensors[key]
        dst.copy_(value.expand(dst.shape))
    local.contact_response_ready = frozen["ready"]
    print("REPLICATED INPUT; overwritten initialization scratch", skipped, flush=True)
else:
    assert a.worlds == 1, "Use a frozen single-world input for scaling measurements"
    torch.save(
        dict(
            values={
                k: v.detach().cpu()
                for k, v in local.values.items()
                if isinstance(v, torch.Tensor)
            },
            owners={k: v.detach().cpu() for k, v in owner_tensors.items()},
            ready=local.contact_response_ready,
        ),
        a.output / "frozen.pt",
    )
initialize(*init_args)
keys = (
    "AllD",
    "PcgInv",
    "PcgResidual",
    "PcgDirection",
    "PcgDisplacement",
    "PcgAction",
    "PcgProducts",
    "PcgDiagnostic",
    "RFHistory",
    "RFImage",
    "RFSeed",
    "RFScalars",
    "ContactH",
    "ContactPrevious",
    "ContactResponse",
)
buffers = {key: base.values[key] for key in keys}
buffers.update(Scalars=base.scalars, RFParts=rf.parts)
saved = {key: value.clone() for key, value in buffers.items()}
ready = local.contact_response_ready
bsr = MaterialBSR(base, Library(a.library))
bsr.prepare()
bsr.prepare_direct()
from assembly_runtime import PreparedAssembly

prepared = PreparedAssembly(base, bsr.library, bsr.records, a.prepared_kinds)


def restore():
    for key, value in saved.items():
        buffers[key].copy_(value)
    local.contact_response_ready = ready
    torch.cuda.synchronize()


original_action = base.matrix_action
original_recycled = base.recycled_action
active = False


def action(reduce=True):
    if active and bsr.fused:
        base.prepare_contact_action()
        bsr.coupled(False)
        if base.body_owner is not None:
            base.body_owner.local("action", contact_prepared=True)
        if reduce:
            base.reduce_kernels["action"](base.products, base.scalars, 0)
    else:
        if active:
            bsr.apply()
        original_action(reduce)


def recycled():
    if active and bsr.fused:
        base.prepare_contact_action()
        bsr.coupled(True)
        if base.body_owner is not None:
            base.body_owner.local("action", rf=True, contact_prepared=True)
    else:
        if active:
            bsr.apply()
        original_recycled()


base.matrix_action = action
base.recycled_action = recycled


def assembly():
    if bsr.direct:
        bsr.assemble_direct()
    else:
        bsr.assemble()


def initialization():
    if prepared.enabled:
        prepared.prepare()
    initialize(*init_args)
    if active:
        assembly()


def complete():
    initialization()
    rf.solve()


rng = torch.Generator(device="cuda").manual_seed(137)
mask = base.inverse.abs().sum(1) != 0
if base.bodies:
    mask[bsr.soft_n :] = (base.body_inverse.abs().sum((1, 2)) != 0).repeat_interleave(
        2, dim=0
    )
# Identical vectors across worlds; geometry identity is reported separately.
probes = [
    torch.randn((base.n, 3, 1), generator=rng, device="cuda")
    .expand(-1, -1, a.worlds)
    .contiguous()
    * mask[:, None, :]
    for _ in range(3)
]
probes[2] = (
    torch.randn(base.direction.shape, generator=rng, device="cuda") * mask[:, None, :]
)
if a.worlds > 1:
    isolated = probes[0].clone()
    isolated[:, :, 1:] = 0
    probes.append(isolated)
probes.append(torch.zeros_like(base.direction))
variants = [
    ("matrixfree", None, False),
    ("bank", None, False),
    ("paired", None, False),
    ("prepared_paired", None, False),
    ("prepared", None, False),
    ("prepared_actions", None, False),
    ("prepared_prefetch", None, False),
    ("prepared_direct_fused", "upper", False),
    ("prepared_direct_fused_coeff_vector", "upper_packed", True),
    ("robot32", None, False),
    ("robot_parallel", None, False),
    ("upper_direct_cached_fused_coeff_vector", "upper_packed", True),
    ("full", "full", False),
    ("upper", "upper", False),
    ("full_scalar_packed", "full_packed", False),
    ("full_vector_packed", "full_packed", True),
    ("upper_vector_packed", "upper_packed", True),
    ("full_coeff_vector", "full_packed", True),
    ("upper_coeff_vector", "upper_packed", True),
    ("upper_fused", "upper", False),
    ("upper_direct_fused", "upper", False),
    ("upper_direct_fused_coeff_vector", "upper_packed", True),
]
if not base.bodies:
    variants = [v for v in variants if not v[0].startswith("robot")]
if a.variants:
    variants = [v for v in variants if v[0] == "matrixfree" or v[0] in a.variants]

# One native invocation emits one device kernel. Record graph call order for
# Nsight node attribution; no compiler or runtime timing instrumentation.
from vertex_lab.aot.library import NativeKernel

from vertex_lab.aot.dispatch import runtime_library

manifest_names = {}
bank_library = Library(a.bank_library) if a.bank_library else None
for manifest in (
    bsr.library.manifest,
    runtime_library().manifest,
    bank_library.manifest if bank_library else {"kernels": {}},
):
    for name, entry in manifest["kernels"].items():
        manifest_names[entry["input_sha256"]] = dict(
            name=name,
            operation=entry.get("operation", name),
            choices=entry.get("choices"),
        )
native_call = NativeKernel.__call__
capture_calls = None
graph_calls = {}


def record_call(self, *args):
    if capture_calls is not None:
        capture_calls.append(manifest_names[self.source_hash])
    return native_call(self, *args)


NativeKernel.__call__ = record_call
robot_original = {
    name: local.kernels[name]
    for name in ("body_chunks_init", "body_rf_reduce_init")
    if name in local.kernels
}
outputs = {}
graphs = []
errors = {}
symmetry = {}
for label, kind, vectorized in variants:
    local.kernels.update(robot_original)
    if label.startswith("robot") and base.bodies:
        from vertex_lab.kernel_binding import bind

        local._register(
            "body_chunks_init",
            bind(bsr.library["robot_chunks32"], scalars=(base.body_owner.planes,)),
        )
        if label == "robot_parallel":
            local._register("body_rf_reduce_init", bsr.library["robot_reduce"])
    active = kind is not None
    bsr.fused = "fused" in label
    bsr.direct = "direct" in label
    bsr.cached_bending = "cached" in label
    prepared.select(
        label.startswith("prepared"),
        initialization=label != "prepared_actions",
        prefetch=label == "prepared_prefetch",
    )
    if label in ("paired", "prepared_paired"):
        prepared.pair_centers(prepared=label == "prepared_paired")
    if label == "bank":
        if bank_library is None:
            continue
        from vertex_lab.kernel_binding import bind

        for name, (old, *_) in prepared.original.items():
            identity = manifest_names[old.get_kernel_source()]["name"]
            if identity in bank_library.functions:
                local._register(
                    name,
                    bind(
                        bank_library[identity],
                        views=dict(old.views),
                        scalars=old.scalars,
                    ),
                )
    bsr.prepared_states = prepared.states if prepared.enabled else None
    if kind is not None:
        bsr.select(kind, vectorized, not label.endswith("coeff_vector"))
    restore()
    initialization()
    actions = []
    for probe in probes:
        base.direction.copy_(probe)
        action()
        actions.append(base.action.clone())
        assert (
            torch.count_nonzero(
                base.action.masked_select(~mask[:, None, :].expand_as(base.action))
            )
            == 0
        )
    if a.worlds > 1:
        assert torch.count_nonzero(actions[-2][:, :, 1:]) == 0, (
            "cross-world contamination"
        )
    assert torch.equal(actions[-1], torch.zeros_like(actions[-1])), label
    # Bilinear identity, full coupled free operator.
    ap, aq = actions[:2]
    p0, p1 = probes[:2]
    sym = ((p1.double() * ap).sum((0, 1)) - (p0.double() * aq).sum((0, 1))).abs() / (
        p1.double().norm(dim=(0, 1)) * ap.double().norm(dim=(0, 1))
        + p0.double().norm(dim=(0, 1)) * aq.double().norm(dim=(0, 1))
    ).clamp_min(1e-30)
    symmetry[label] = sym.tolist()
    if float(sym.max()) >= 2e-6:
        torch.save(
            dict(
                label=label,
                probes=probes,
                actions=actions,
                reference=outputs["matrixfree"],
                state=prepared.state,
                counts=[v.shape[0] for v in prepared.states],
            ),
            a.output / "failed-symmetry.pt",
        )
    assert float(sym.max()) < 2e-6, (label, symmetry[label])
    restore()
    complete()
    outputs[label] = {"action" + str(i): value for i, value in enumerate(actions[:-1])}
    outputs[label].update(
        displacement=base.displacement.clone(),
        history=rf.history.clone(),
        residual=base.residual.clone(),
    )
    reference = outputs["matrixfree"]
    errors[label] = {}
    for key, value in outputs[label].items():
        delta = value - reference[key]
        error = float(delta.norm() / reference[key].norm().clamp_min(1e-30))
        errors[label][key] = dict(relative=error, max_abs=float(delta.abs().max()))
        assert torch.isfinite(value).all(), (label, key)
        assert error < 2e-4, (label, key, errors[label][key])
        if key.startswith("action"):
            soft_error = float(
                delta[: bsr.soft_n].norm()
                / reference[key][: bsr.soft_n].norm().clamp_min(1e-30)
            )
            errors[label][key]["soft_relative"] = soft_error
            assert soft_error < 3e-6, (label, key, soft_error)
    restore()
    complete()
    assert torch.equal(base.displacement, outputs[label]["displacement"]), label
    for phase, run in (
        [
            ("initialization", initialization),
            ("action", action),
            ("complete", complete),
        ]
        + ([("spmv", bsr.apply), ("assembly", assembly)] if active else [])
        + ([("material_prepare", prepared.prepare)] if prepared.enabled else [])
    ):
        restore()
        initialization()
        base.direction.copy_(probes[0])
        run()
        torch.cuda.synchronize()
        restore()
        initialization()
        base.direction.copy_(probes[0])
        graph = torch.cuda.CUDAGraph()
        capture_calls = []
        with torch.cuda.graph(graph):
            run()
        graph_calls[label + "/" + phase] = capture_calls
        capture_calls = None
        graphs.append((label + "/" + phase, graph))
    print("PASS", label, errors[label], flush=True)
q = local.values["Q32"].detach().cpu()
report = dict(
    scene=a.scene,
    grid=a.grid,
    worlds=a.worlds,
    frame=a.frame,
    soft_vertices=bsr.soft_n,
    solver_units=base.n,
    action_sha256=[
        hashlib.sha256(
            outputs["matrixfree"]["action0"][:, :, w].detach().cpu().numpy().tobytes()
        ).hexdigest()
        for w in range(a.worlds)
    ],
    actions_per_solve=5,
    rf_action_included=True,
    q_sha256=[
        hashlib.sha256(q[:, w].numpy().tobytes()).hexdigest() for w in range(a.worlds)
    ],
    world_geometry_bitwise_equal=all(
        torch.equal(q[:, 0], q[:, w]) for w in range(a.worlds)
    ),
    errors=errors,
    symmetry=symmetry,
    element_blocks=bsr.plan["element_blocks"],
    full_blocks=bsr.plan["full"]["block_count"],
    upper_blocks=bsr.plan["upper"]["block_count"],
    prepared_allocation_bytes=prepared.bytes,
    prepared_state_bytes=prepared.state.numel() * prepared.state.element_size(),
)
(a.output / "checks.json").write_text(json.dumps(report, indent=2))
(a.output / "graph-calls.json").write_text(json.dumps(graph_calls, indent=2))
for _ in range(4):
    for label, graph in graphs:
        restore()
        base.direction.copy_(probes[0])
        graph.replay()
torch.cuda.synchronize()
if not a.defer_profile:
    torch.cuda.cudart().cudaProfilerStart()
    for repeat in range(a.replays):
        ordered = graphs if repeat % 2 == 0 else graphs[::-1]
        for label, graph in ordered:
            restore()
            base.direction.copy_(probes[0])
            with torch.cuda.nvtx.range(f"measure/{label}/{repeat}"):
                graph.replay()
                torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
