"""Full 420-frame production Franka45 grasp; every world must remain loaded."""

# ruff: noqa: E402
import argparse
import json
from pathlib import Path
import sys

sys.path[:0] = ["src", "examples"]
import numpy as np
import franka_cloth as fixture
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--worlds", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model, metadata = fixture.build(45)
    sim = Simulation(
        [model.clone() for _ in range(args.worlds)],
        dt=1 / 120,
        sweeps=20,
        group_size=args.worlds,
    )
    install_dual_state_local_pcg(sim, 5, residual_forwarding=True)
    sim.enable_graph()
    patch = (abs(model.rest[: model.soft_vertex_count, 0] - 0.22) < 0.016) & (
        abs(model.rest[: model.soft_vertex_count, 1] + 0.17525) < 0.02
    )
    assert np.asarray(patch).any()
    reference = np.array([fixture.targets(i / 120) for i in range(421)])
    samples = []
    for frame in range(1, 421):
        for world in sim.worlds:
            efforts = fixture.gravity_efforts(model, world.body_pose.numpy())
            for joint in range(len(model.joints)):
                world.set_joint_control(
                    joint,
                    target=reference[frame, joint],
                    velocity=(reference[frame, joint] - reference[frame - 1, joint])
                    * 120,
                    effort=float(efforts[joint]),
                )
        sim.step()
        if frame >= 300:
            for index, world in enumerate(sim.worlds):
                q = world.positions()[: model.soft_vertex_count]
                assert np.isfinite(q).all(), (frame, index)
                contacts = world.contact_snapshot()
                active = np.count_nonzero(contacts["weights"], axis=1) > 1
                ids = contacts["ids"][active]
                owners = np.where(
                    ids >= 0, model.data["vertex_body"][np.maximum(ids, 0)], -2
                )
                loads = np.maximum(
                    0,
                    np.einsum(
                        "ij,ij->i", contacts["lam"][active], contacts["normals"][active]
                    ),
                )
                fingers = [
                    float(
                        loads[
                            np.any(owners == body, axis=1)
                            & np.any(owners == -1, axis=1)
                        ].sum()
                    )
                    for body in metadata["finger_ids"]
                ]
                height = float(q[patch, 2].mean())
                samples.append(
                    dict(
                        frame=frame,
                        world=index,
                        height_m=height,
                        finger_loads_N=fingers,
                    )
                )
        if frame % 60 == 0:
            print(f"frame {frame}/420", flush=True)
    report = dict(
        grid=45,
        worlds=args.worlds,
        frames=420,
        outer=20,
        pcg=5,
        rf=True,
        dt=1 / 120,
        collision="mesh",
        samples=samples,
        passed=all(
            s["height_m"] > 0.1 and min(s["finger_loads_N"]) > 0.1 for s in samples
        ),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}))
    assert report["passed"], "Grasp lost height or bilateral load during hold"


if __name__ == "__main__":
    main()
