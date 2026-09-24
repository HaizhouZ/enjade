"""Read-only setting and first inverted-substep stage audit; no numerical changes."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation
from vertex_lab.packing import FLOAT


def volumes(q, t):
    x = np.asarray(q, np.float64)[t]
    return (
        np.einsum(
            "ij,ij->i",
            np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]),
            x[:, 3] - x[:, 0],
        )
        / 6
    )


def run(args):
    m = Model.load(args.scene / "model.npz")
    with np.load(args.scene / "motion.npz") as a:
        motion = {k: a[k].copy() for k in a.files}
    t = m.data["tet_indices"]
    rv = volumes(m.rest, t)
    roots = motion["roots"]
    group = motion["group"]
    s = Simulation([m], dt=1 / 480, sweeps=100)
    s.enable_graph()
    w = s.worlds[0]
    tensors = w.args + [
        w.velocity,
        w.count,
        w.keys,
        w.oldkeys,
        w.oldnormals,
        w.oldlam,
        w.oldk,
        w.oldcount,
        w.degrees,
        w.cursor,
        w.history_table,
    ]
    records = []
    saved = None
    first = None
    for frame in range(1, 145):
        target = m.rest.copy()
        for side in (1, 2):
            target[group == side] += (
                motion["targets"][frame, side - 1] - motion["targets"][0, side - 1]
            )
        w.set_targets(target)
        for sub in range(1, 5):
            oldroots = w.positions()[roots]
            if frame >= 115:
                saved = [x.clone() for x in tensors]
            w.state("drive")
            afterdrive = w.positions()
            rootmotion = float(
                np.linalg.norm(afterdrive[roots] - oldroots, axis=1).max()
            )
            s.step()
            q = w.positions()
            ratios = volumes(q, t) / rv
            if frame >= 115:
                records.append(
                    dict(
                        frame=frame,
                        substep=sub,
                        min_ratio=float(ratios.min()),
                        inverted=int(sum(ratios <= 0)),
                        root_increment_m=rootmotion,
                    )
                )
            if ratios.min() <= 0:
                first = dict(
                    frame=frame,
                    substep=sub,
                    tet=int(ratios.argmin()),
                    min_ratio=float(ratios.min()),
                    root_increment_m=rootmotion,
                )
                break
        if first:
            break
    assert first and saved
    args.output.mkdir(parents=True, exist_ok=False)
    for dst, src in zip(tensors, saved):
        dst.copy_(src)
    before = w.positions()
    velocity = w.velocity.cpu().numpy()
    w.state("drive")
    after = w.positions()
    tet = first["tet"]
    ids = t[tet]
    stages = []

    def record(label, q):
        ratio = volumes(q, t) / rv
        stages.append(
            dict(
                stage=label,
                min_ratio=float(ratio.min()),
                inverted=int(sum(ratio <= 0)),
                witness_ratio=float(ratio[tet]),
                witness_tet=tet,
            )
        )

    def field(name):
        start = w.header[FLOAT[name]]
        return w.args[1][start : start + 3 * w.n].cpu().numpy().reshape(w.n, 3)

    record("before_root_assignment", before)
    record("after_root_assignment", after)
    w.state("predict")
    inertia = field("inertia")
    record("inertial_target", inertia)
    w.refresh(predict=True)
    _, a, kernels, nc = s.groups[0]
    kernels["dat"](*a, 0)
    kernels["apply"](*a, 0)
    record("after_prediction_DAT", w.positions())
    for sweep in range(100):
        w.state("reference")
        w.refresh(first=sweep == 0)
        for color in range(nc):
            kernels["local"](*a, color)
            if sweep == 0:
                record(
                    f"sweep1_color{color}_tentative",
                    field("reference") + w.args[3].cpu().numpy(),
                )
            kernels["dat"](*a, color)
            kernels["apply"](*a, color)
            if sweep == 0:
                record(f"sweep1_color{color}_DAT", w.positions())
        kernels["dual"](*a, 0)
        w.snapshot_history()
        if sweep + 1 in (1, 5, 10, 20, 50, 100):
            record(f"sweep{sweep + 1}", w.positions())
    # Rest altitudes quantify mesh scale without changing it.
    x = m.rest[ids].astype(float)
    areas = []
    for omit in range(4):
        face = np.delete(x, omit, axis=0)
        areas.append(np.linalg.norm(np.cross(face[1] - face[0], face[2] - face[0])) / 2)
    altitudes = 3 * rv[tet] / np.array(areas)
    info = dict(
        first=first,
        dt=s.dt,
        sweeps=s.sweeps,
        rest_min_volume_m3=float(rv.min()),
        rest_nonpositive=int(sum(rv <= 0)),
        witness=dict(
            ids=ids.tolist(),
            prescribed=((m.data["particle_flags"][ids] & 1) == 0).tolist(),
            rest_altitudes_mm=(altitudes * 1000).tolist(),
            velocity_m_s=velocity[ids].tolist(),
            prediction_displacements_mm=((inertia - after)[ids] * 1000).tolist(),
            young_Pa=1e5,
            nu=0.45,
            tet_material=m.data["tet_materials"][tet].tolist(),
            masses_kg=m.data["particle_mass"][ids].tolist(),
        ),
        stage_trace=stages,
        recent_endpoints=records,
        scope="Same incoming physical substep replay with stage readback; no material, damping, cap, budget or driving change. Stage readback may perturb contact ordering; no unique global causal claim.",
    )
    np.savez_compressed(
        args.output / "witness.npz",
        q=before,
        velocity=velocity,
        inertia=inertia,
        tet=t,
        rest=m.rest,
        ids=ids,
    )
    (args.output / "audit.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--scene", type=Path, default=Path("data/original-grasp-v3"))
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
