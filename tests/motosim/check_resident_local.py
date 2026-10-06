"""Complete resident versus distributed local solve on a loaded coupled scene.

Optional Nsight capture measures only complete solves; restoring each identical
input is outside the graph/range. No hand timing is used.
"""

# ruff: noqa: E402
import argparse
import sys

sys.path[:0] = ["src", "tests/motosim"]
import torch
from vertex_lab.runtime import Simulation
from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg
from vertex_lab.compact_local_resident import ResidentLocal
from scenes import build, control

p = argparse.ArgumentParser(__doc__)
p.add_argument("--case", default="two_gripper_grasping")
p.add_argument("--worlds", type=int, default=1)
p.add_argument("--frame", type=int, default=240)
p.add_argument("--profile", action="store_true")
a = p.parse_args()
model, meta = build(a.case)
sim = Simulation(
    [model.clone() for _ in range(a.worlds)],
    dt=meta["dt"],
    sweeps=meta["outer"],
    gravity=meta["gravity"],
    cache_capacity=262144,
)
install_dual_state_local_pcg(sim, meta["inner"], residual_forwarding=True)
rf = sim.runtime_batches[0].compact_local.pcg
base = rf.base
resident = ResidentLocal(rf)
assert resident.eligible, resident.resources
sim.enable_graph()
for frame in range(1, a.frame):
    for w in sim.worlds:
        control(w, a.case, frame * meta["dt"])
    sim.step()
for wi, w in enumerate(sim.worlds):
    control(w, a.case, a.frame * meta["dt"])
    if base.bodies:
        # Distinct RHS in each world exposes accidental mixing of world sums.
        w.body_force[0, 0] = wi * 0.001
sim.graph = None
original = rf.solve
calls = 0


class Ready(Exception):
    pass


def stop():
    global calls
    calls += 1
    if calls == 5:
        raise Ready()
    original()


rf.solve = stop
try:
    sim.step()
except Ready:
    pass
rf.solve = original
buffers = {
    key: base.values[key]
    for key in (
        "PcgResidual",
        "PcgDirection",
        "PcgDisplacement",
        "RFHistory",
        "RFScalars",
        "PcgDiagnostic",
    )
}
buffers["PcgScalars"] = base.scalars
state = {k: v.clone() for k, v in buffers.items()}


def restore():
    for k, v in state.items():
        buffers[k].copy_(v)


for zero in (False, True):
    restore()
    if zero:
        rf.history.zero_()
        base.direction.zero_()
    original()
    ref = {
        k: getattr(base, k).clone() for k in ("displacement", "residual", "direction")
    }
    ref["history"] = rf.history.clone()
    ref["diagnostic"] = base.diagnostic.clone()
    restore()
    if zero:
        rf.history.zero_()
        base.direction.zero_()
    resident()
    torch.cuda.synchronize()
    for k, v in ref.items():
        actual = rf.history if k == "history" else getattr(base, k)
        if k == "diagnostic":
            torch.testing.assert_close(actual, v, rtol=0, atol=0)
            continue
        error = (actual - v).norm(dim=(0, 1)) / v.norm(dim=(0, 1)).clamp_min(1e-20)
        print(zero, k, "relative per world", error.tolist(), "absolute", (actual-v).norm(dim=(0,1)).tolist(), "reference norm", v.norm(dim=(0,1)).tolist(), flush=True)
        assert torch.isfinite(actual).all()
        assert (error < 0.002).all()
        repeated = actual.clone()
    # Same complete solve from the same state must be deterministic.
    restore()
    if zero:
        rf.history.zero_()
        base.direction.zero_()
    resident()
    assert torch.equal(rf.history, repeated)
print("PASS complete local", a.case, a.worlds, resident.resources, flush=True)
if a.profile:
    graphs = []
    for name, solve in [("distributed", original), ("resident", resident)]:
        restore()
        solve()
        torch.cuda.synchronize()
        restore()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            solve()
        graphs.append((name, graph))
    for _ in range(10):
        for _, graph in graphs:
            restore()
            graph.replay()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for repeat in range(100):
        for name, graph in graphs:
            restore()
            with torch.cuda.nvtx.range(f"measure/{name}/{repeat}"):
                graph.replay()
            torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
