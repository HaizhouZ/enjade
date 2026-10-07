"""Run identical saved centimetre inputs against an explicitly selected source."""

# ruff: noqa: E402
import argparse
import json
import importlib.util
from pathlib import Path
import sys
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--source", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--dat-passes", type=int)
p.add_argument("--grasp-metrics", action="store_true")
p.add_argument(
    "--timing", action="store_true", help="Record CUDA events around the unchanged step"
)
p.add_argument("--profile-frame", type=int, default=0)
p.add_argument("--frames", type=int, default=204)
a = p.parse_args()
if not 1 <= a.frames <= 204:
    p.error("frames must be between 1 and 204")
sys.path.insert(0, str(a.source.resolve()))
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation
from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg

if a.dat_passes is not None:
    from vertex_lab.retained_dat.relative_accept import RelativeAcceptance

    original_init = RelativeAcceptance.__init__

    def patched_init(self, owner, *args, **kwargs):
        kwargs["passes"] = a.dat_passes
        original_init(self, owner, *args, **kwargs)

    RelativeAcceptance.__init__ = patched_init

old = Path("results/test-videos-9b72057/robot_cloth_grasp/scene")
m = Model.load(old / "model.npz")
motion = np.load(old / "motion.npz")
if a.grasp_metrics:
    spec = importlib.util.spec_from_file_location(
        "grasp_fixture", "tests/body/check_cloth_grasp.py"
    )
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    group = motion["group"]
    patch = (
        (group == 0) & (abs(m.rest[:, 0] - 22) <= 1) & (abs(m.rest[:, 1] + 17.5) <= 1)
    )
    assert patch.any()
dt = 1 / 120
out = a.output
out.mkdir(parents=True, exist_ok=False)
m.save(out / "model.npz")
sim = Simulation([m], dt=dt, sweeps=20, cache_capacity=1048576)
install_dual_state_local_pcg(sim, 5, residual_forwarding=True)
sim.enable_graph()
w = sim.worlds[0]
q = [w.positions()]
poses = [w.body_pose.cpu().numpy().copy()]
rows = []
controls = []
tri = m.data["tri_indices"]
P = m.data["tri_poses"]
error = None
if a.timing:
    import torch

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(204)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(204)]
for f in range(1, a.frames + 1):
    w.set_body_target(0, motion["base_targets"][f], [1, 0, 0, 0])
    for i in (0, 1):
        w.set_joint_control(
            i,
            target=motion["joint_targets"][f, i],
            velocity=(motion["joint_targets"][f, i] - motion["joint_targets"][f - 1, i])
            / dt,
        )
    controls.append(w.joint_control.cpu().numpy().copy())
    try:
        if f == a.profile_frame:
            import torch

            torch.cuda.cudart().cudaProfilerStart()
        if a.timing:
            starts[f - 1].record()
        sim.step()
        if a.timing:
            ends[f - 1].record()
        if f == a.profile_frame:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
    except RuntimeError as exc:
        error = str(exc)
        break
    x = w.positions()
    q.append(x)
    poses.append(w.body_pose.cpu().numpy().copy())
    F = np.stack((x[tri[:, 1]] - x[tri[:, 0]], x[tri[:, 2]] - x[tri[:, 0]]), -1) @ P
    s = np.linalg.svd(F, compute_uv=False)[:, 0]
    rows.append(
        dict(
            frame=f, max_stretch=float(s.max()), p99_stretch=float(np.quantile(s, 0.99))
        )
    )
    if a.grasp_metrics:
        values = fixture.metrics(w, group, patch, f)
        values.pop("body_target_error_mm")
        values["joint_anchor_error_mm"] = float(
            abs(w.joint_snapshot()["anchor_residual"]).max() * 10
        )
        rows[-1].update(values)
    if f % 30 == 0:
        print(rows[-1], flush=True)
np.savez_compressed(out / "trajectory.npz", q=q, pose=poses, control=controls, dt=dt)
report = dict(
    error=error,
    frames=len(rows),
    rows=rows,
    source=str(a.source),
    dat_passes=a.dat_passes,
    peak_stretch=max(r["max_stretch"] for r in rows),
)
if a.timing:
    torch.cuda.synchronize()
    samples = [starts[i].elapsed_time(ends[i]) for i in range(2, len(rows))]
    report["warmed_step_gpu_ms"] = dict(
        median=float(np.median(samples)) if samples else None,
        mean=float(np.mean(samples)) if samples else None,
        samples=samples,
        excluded_frames=min(2, len(rows)),
    )
if a.grasp_metrics:
    hold = rows[155:]
    report["grasp_passed"] = bool(
        len(hold) == 49
        and all(r["patch_height_mm"] > 50 and all(r["loaded_contacts"]) for r in hold)
        and max(r["joint_anchor_error_mm"] for r in rows) < 1
    )
    report["min_hold_patch_height_mm"] = min(
        (r["patch_height_mm"] for r in hold), default=None
    )
(out / "report.json").write_text(json.dumps(report, indent=2))
print({k: v for k, v in report.items() if k != "rows"}, flush=True)
