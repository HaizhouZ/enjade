"""Frozen direct/cached contact action oracles and paired Nsight graph timing."""
# ruff: noqa: E402

import argparse
import json
import sys
from pathlib import Path

sys.path[:0] = [
    "src",
    "tests/motosim",
    "tests/grasp",
    "scripts",
    "examples",
]
import torch
from vertex_lab.runtime import Simulation
from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg
from franka_cloth import build, targets, gravity_efforts

p = argparse.ArgumentParser()
p.add_argument("--worlds", type=int, default=1)
p.add_argument("--frame", type=int, default=296)
p.add_argument("--profile", action="store_true")
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=True)
model, _ = build(45)
meta = {"dt": 1 / 120}
sim = Simulation(
    [model.clone() for _ in range(a.worlds)],
    dt=meta["dt"],
    sweeps=20,
    gravity=(0, 0, -9.81 * model.units_per_meter),
    cache_capacity=262144,
)
install_dual_state_local_pcg(sim, 5, residual_forwarding=True)
local = sim.runtime_batches[0].compact_local
rf = local.pcg
base = rf.base
sim.enable_graph()


def control(frame):
    for w in sim.worlds:
        effort = gravity_efforts(model, w.body_pose.cpu().numpy())
        for j in range(len(model.joints)):
            w.set_joint_control(
                j,
                target=targets(frame / 120)[j],
                velocity=(targets(frame / 120)[j] - targets((frame - 1) / 120)[j])
                * 120,
                effort=float(effort[j]),
            )


for frame in range(1, a.frame):
    control(frame)
    sim.step()
control(a.frame)
sim.graph = None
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
    raise AssertionError("capture not reached")
rf.initialize = original
keys = [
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
]
buffers = {k: base.values[k] for k in keys}
buffers.update(Scalars=base.scalars, RFParts=rf.parts)
saved = {k: v.clone() for k, v in buffers.items()}
ready = local.contact_response_ready


def restore():
    for k, v in saved.items():
        buffers[k].copy_(v)
    local.contact_response_ready = ready
    torch.cuda.synchronize()


def initialization():
    rf.initialize(*init_args)


def complete():
    initialization()
    rf.solve()


# Fixed arbitrary directions exercise the complete operator, including contacts.
generator = torch.Generator(device="cuda")
generator.manual_seed(137)
probe = torch.randn(base.direction.shape, generator=generator, device="cuda")


def action():
    base.matrix_action()


outputs = {}
symmetry_errors = {}
graphs = []
for variant in ["baseline", "cached"]:
    if variant in ("baseline", "cached"):
        cached = variant == "cached"
        from vertex_lab.kernel_api import make_generic_local
        from vertex_lab.kernel_api import make_contact_action
        from vertex_lab.kernel_api import make_body_action

        base.cached_contacts = cached
        for name, config in base.material_configs.items():
            for suffix, is_rf in [("_action", False), ("_rf_action", True)]:
                local._register(
                    name + suffix,
                    make_generic_local(
                        **(
                            config
                            | base.action_layouts[name]
                            | {"cached_contacts": cached}
                        ),
                        pcg="action",
                        rf=is_rf,
                    ),
                )
        local.bindings["contact_action"] = {"jobs": max(1, 128 // base.worlds)}
        local._register(
            "contact_action",
            make_contact_action(
                base.worlds,
                base.geometry_n,
                model.soft_vertex_count,
                base.bodies,
                base.ni,
                base.cap,
                base.layout,
            ),
        )
        for name, is_rf in [("body_action", False), ("body_rf_action", True)]:
            local._register(
                name,
                make_body_action(
                    **(base.body_owner.action_config | {"cached": cached}), rf=is_rf
                ),
            )
    restore()
    initialization()
    torch.cuda.synchronize()
    outputs[variant] = {"rhs": base.residual.clone(), "inverse": base.inverse.clone()}
    if variant == "baseline":
        mask = base.inverse.abs().sum(dim=1) != 0
        mask[model.soft_vertex_count :] = (
            base.body_inverse.abs().sum((1, 2)) != 0
        ).repeat_interleave(2, dim=0)
        probe *= mask[:, None, :]
        probe2 = torch.randn(base.direction.shape, generator=generator, device="cuda")
        probe2 *= mask[:, None, :]
    base.direction.copy_(probe)
    action()
    torch.cuda.synchronize()
    outputs[variant]["action"] = base.action.clone()
    base.direction.copy_(probe2)
    action()
    torch.cuda.synchronize()
    ap = outputs[variant]["action"].double()
    aq = base.action.double()
    numerator = (
        (probe2.double() * ap).sum((0, 1)) - (probe.double() * aq).sum((0, 1))
    ).abs()
    scale = probe2.double().norm(dim=(0, 1)) * ap.norm(
        dim=(0, 1)
    ) + probe.double().norm(dim=(0, 1)) * aq.norm(dim=(0, 1))
    symmetry_errors[variant] = (numerator / scale.clamp_min(1e-30)).tolist()
    assert max(symmetry_errors[variant]) < 2e-6, symmetry_errors
    restore()
    complete()
    torch.cuda.synchronize()
    for k in [
        "AllD",
        "PcgResidual",
        "PcgDirection",
        "RFHistory",
        "PcgDiagnostic",
        "PcgDisplacement",
    ]:
        outputs[variant][k] = buffers[k].clone()
    repeated = buffers["AllD"].clone()
    restore()
    complete()
    torch.cuda.synchronize()
    assert torch.equal(repeated, buffers["AllD"])
    restore()
    rf.history.zero_()
    complete()
    torch.cuda.synchronize()
    outputs[variant]["zero_history_displacement"] = buffers["AllD"].clone()
    if a.profile:
        for phase, fn in [
            ("initialization", initialization),
            ("action", action),
            ("complete", complete),
        ]:
            restore()
            initialization()
            base.direction.copy_(probe)
            fn()
            torch.cuda.synchronize()
            restore()
            initialization()
            base.direction.copy_(probe)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                fn()
            graphs.append((variant + "/" + phase, graph, phase))
errors = {}
for variant in ("cached",):
    errors[variant] = {}
    for key, ref in outputs["baseline"].items():
        actual = outputs[variant][key]
        if not ref.is_floating_point():
            assert torch.equal(actual, ref), key
            continue
        delta = actual - ref
        norm, diff = float(ref.norm()), float(delta.norm())
        errors[variant][key] = dict(
            relative=diff / max(norm, 1e-30), max_abs=float(delta.abs().max())
        )
        assert torch.isfinite(actual).all(), key
        assert diff <= 2e-4 * max(norm, 1e-12), (variant, key, errors[variant][key])


report = dict(
    worlds=a.worlds,
    frame=a.frame,
    errors=errors,
    deterministic=True,
    symmetry_errors=symmetry_errors,
    contacts=base.values["ContactCounts"].cpu().tolist(),
    groups=[
        dict(kinds=g.material_kinds, blocks=g.blocks, steps=g.steps)
        for g in base.patch_groups
    ],
)
(a.output / "check.json").write_text(json.dumps(report, indent=2))
print("PASS", json.dumps(report), flush=True)

if a.profile:
    for _ in range(8):
        for label, graph, phase in graphs:
            restore()
            graph.replay()
            torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for repeat in range(24):
        for phase in ["initialization", "action", "complete"]:
            for label, graph, p in graphs:
                if p != phase:
                    continue
                restore()
                if phase == "action":
                    base.direction.copy_(probe)
                with torch.cuda.nvtx.range(f"measure/{label}/{repeat}"):
                    graph.replay()
                    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
