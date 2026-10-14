"""Two elastic blocks collide and land using implicit MPM Lite grid VBD."""

# ruff: noqa: E402
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from vertex_lab.model.mpm_lite import MPMLite, MPMMaterial, MPMSettings


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--frames", type=int, default=180)
    p.add_argument("--sweeps", type=int, default=10)
    a = p.parse_args()
    if a.frames < 1:
        p.error("frames must be positive")
    a.output.mkdir(parents=True, exist_ok=False)
    settings = MPMSettings(
        nodes=33, spacing=1 / 32, dt=1 / 240, sweeps=a.sweeps, boundary=3
    )
    material = MPMMaterial(young=2e4, poisson=0.25, density=500)
    spacing = settings.spacing / 2
    local = (np.indices((12, 12, 12)).reshape(3, -1).T + 0.5) * spacing
    x = np.concatenate(
        [local + [0.21875, 0.375, 0.21875], local + [0.5, 0.375, 0.34375]]
    )
    v = np.concatenate(
        [
            np.tile([0.75, 0, 0], (len(local), 1)),
            np.tile([-0.75, 0, 0], (len(local), 1)),
        ]
    )
    group = np.repeat([0, 1], len(local))
    meta = dict(
        case="mpm_lite_elastic_blocks",
        method="implicit MPM Lite / 8-color grid VBD",
        settings=asdict(settings),
        material=asdict(material),
        particles=len(x),
        cells=(settings.nodes - 1) ** 3,
        frames=a.frames,
        frame_dt=1 / 60,
        substeps=4,
        constitutive="compressible neo-Hookean (log J)",
        transfer="affine unload / PIC load",
        boundary="stationary no-slip grid band; common velocity field",
        limitations=[
            "No plasticity",
            "No FEM/robot coupling",
            "Fixed-budget VBD is not a convergence claim",
            "P2C float atomics are not bitwise deterministic",
        ],
    )
    (a.output / "run.json").write_text(json.dumps(meta, indent=2))
    sim = MPMLite(x, spacing**3, v, material=material, settings=settings)
    sim.enable_graph()
    positions = [x.astype(np.float32)]
    rows = []
    error = None
    start = time.monotonic()
    for frame in range(1, a.frames + 1):
        try:
            sim.step(4)
            state = sim.snapshot()
        except RuntimeError as e:
            error = str(e)
            break
        positions.append(state["x"])
        singular = np.linalg.svd(state["F"], compute_uv=False)
        J = np.linalg.det(state["F"])
        row = dict(
            frame=frame,
            time_s=state["time"],
            min_J=float(J.min()),
            max_J=float(J.max()),
            max_stretch=float(singular.max()),
            min_stretch=float(singular.min()),
            min_z=float(state["x"][:, 2].min()),
            max_speed=float(np.linalg.norm(state["v"], axis=1).max()),
        )
        rows.append(row)
        if frame % 30 == 0:
            print(row, flush=True)
    np.savez_compressed(
        a.output / "trajectory.npz", q=np.array(positions), group=group, dt=1 / 60
    )
    report = dict(
        completed_frames=len(rows),
        error=error,
        finite_positive_deformation=error is None and len(rows) == a.frames,
        visual_review_pending=True,
        rows=rows,
        wall_seconds_with_diagnostics=time.monotonic() - start,
    )
    (a.output / "report.json").write_text(json.dumps(report, indent=2))
    print({k: v for k, v in report.items() if k != "rows"}, flush=True)
    if error:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
