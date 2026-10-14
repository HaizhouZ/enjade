"""Profile complete production Franka steps, restoring one state per repeat.

Use Nsight Systems --capture-range=cudaProfilerApi --cuda-graph-trace=graph.
Restore the same selected frame between samples; grasp quality is tested separately.
"""

# ruff: noqa: E402
import argparse
import json
from pathlib import Path
import sys

sys.path[:0] = ["src", "examples", "tests/grasp"]
from vertex_lab.common import runtime as gpu
from franka_cloth import build, targets, gravity_efforts
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg
from state_snapshot import snapshot, restore

p = argparse.ArgumentParser(__doc__)
p.add_argument("--worlds", type=int, default=1)
p.add_argument("--frame", type=int, default=144)
p.add_argument("--repeats", type=int, default=5)
p.add_argument("--group-size", type=int)
p.add_argument("--execution", choices=("serial", "concurrent"), default="serial")
p.add_argument(
    "--nodes",
    action="store_true",
    help="Record native graph launch order for Nsight node attribution",
)
p.add_argument(
    "--host-snapshot",
    action="store_true",
    help="Restore outside measured ranges without a second GPU allocation",
)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
m, _ = build(45)
sim = Simulation(
    [m.clone() for _ in range(a.worlds)],
    dt=1 / 120,
    sweeps=20,
    group_size=a.group_size or a.worlds,
    batch_execution=a.execution,
)
install_dual_state_local_pcg(sim, 5, residual_forwarding=True)
label = "mesh"
if a.nodes:
    from vertex_lab.aot.library import NativeKernel
    from vertex_lab.aot.dispatch import runtime_library

    entries = {
        e["input_sha256"]: e for e in runtime_library().manifest["kernels"].values()
    }
    calls = []
    invoke = NativeKernel.__call__

    def tracked(kernel, *args):
        if gpu.is_current_stream_capturing():
            entry = entries[kernel.source_hash]
            calls.append(dict(operation=entry["operation"], choices=entry["choices"]))
        return invoke(kernel, *args)

    NativeKernel.__call__ = tracked
    try:
        sim.enable_graph()
    finally:
        NativeKernel.__call__ = invoke
    a.output.with_suffix(".calls.json").write_text(
        json.dumps({f"{label}/{a.worlds}": calls})
    )
else:
    sim.enable_graph()
for frame in range(1, a.frame + 1):
    goal, prior = targets(frame / 120), targets((frame - 1) / 120)
    for w in sim.worlds:
        efforts = gravity_efforts(m, w.body_pose.numpy())
        for j in range(len(m.joints)):
            w.set_joint_control(
                j,
                target=goal[j],
                velocity=(goal[j] - prior[j]) * 120,
                effort=float(efforts[j]),
            )
    if frame < a.frame:
        sim.step()
saved = snapshot(sim, host=a.host_snapshot)
gpu.checked(gpu.cu.cudaProfilerStart())
for repeat in range(a.repeats):
    restore(sim, saved)
    with gpu.trace(f"measure/{label}/{a.worlds}/{repeat}"):
        sim.step()
gpu.checked(gpu.cu.cudaProfilerStop())
report = dict(
    worlds=a.worlds,
    variant=label,
    group_size=a.group_size or a.worlds,
    execution=a.execution,
    frame=a.frame,
    repeats=a.repeats,
    outer=20,
    pcg=5,
    rf=True,
    dt=1 / 120,
    grid=45,
    capacity=sim.worlds[0].cap,
    soft_vertices=m.soft_vertex_count,
    searched_triangles=len(m.collision_triangles),
    source_triangles=len(m.surface_triangles),
    gpu_memory_used=(lambda x: x[1] - x[0])(gpu.checked(gpu.cu.cudaMemGetInfo())),
    contacts=[int(w.contact_slot_control[1]) for w in sim.worlds],
)
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(json.dumps(report, indent=2) + "\n")
print(report)
