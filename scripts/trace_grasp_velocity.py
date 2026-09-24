# ruff: noqa: E402, E741
"""Observe boundary energy and forces before inversion; never alter physics."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
import tilelang.language.common as T

p = argparse.ArgumentParser(__doc__)
p.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
sys.path.insert(0, str(a.source / "src"))
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation, device
from vertex_lab.tile_backend import jit
from vertex_lab.tile_math import tet, contact
from vertex_lab.fields import Field


@jit
def make_forces(n: int, ni: int, nf: int, cap: int, nv: int):
    @T.prim_func
    def main(
        I: T.Tensor((ni,), "int32"),
        F: T.Tensor((nf,), "float32"),
        Q: T.Tensor((n, 3), "float32"),
        L: T.Tensor((cap, 3), "float32"),
        K: T.Tensor((cap,), "float32"),
        Ids: T.Tensor((nv,), "int32"),
        Out: T.Tensor((nv, 2, 3), "float32"),
    ):
        with T.Kernel(1):
            for vj, kind in T.Parallel(nv, 2):
                v = Ids[vj]
                f = T.alloc_local((3,), "float32")
                h = T.alloc_local((3, 3), "float32")
                branches = T.alloc_local((4,), "int32")
                for k in T.unroll(3):
                    f[k] = 0.0
                    for l in T.unroll(3):
                        h[k, l] = 0.0
                if kind == 0:
                    for j in T.serial(
                        I[I[Field.tet_offsets] + v], I[I[Field.tet_offsets] + v + 1]
                    ):
                        e = I[I[Field.tet_inc] + j]
                        tet(e // 4, e % 4, I, F, Q, F[I[Field.dt]], f, h)
                else:
                    for j in T.serial(
                        I[I[Field.contact_offsets] + v],
                        I[I[Field.contact_offsets] + v + 1],
                    ):
                        e = I[I[Field.contact_inc] + j]
                        contact(
                            e // 4, e % 4, I, F, Q, L, K, F[I[Field.dt]], f, h, branches
                        )
                for k in T.unroll(3):
                    Out[vj, kind, k] = f[k]

    return main


def run():
    m = Model.load("data/original-grasp-v3/model.npz")
    motion = dict(np.load("data/original-grasp-v3/motion.npz"))
    group, roots = motion["group"], motion["roots"]
    s = Simulation([m], dt=1 / 480, sweeps=100)
    s.enable_graph()
    w = s.worlds[0]
    ids = np.array([6212, 6412, 6352, 6115], np.int32)
    gpu_ids = device(ids)
    out = torch.empty((len(ids), 2, 3), device="cuda")
    force_fn = make_forces(w.n, w.ni, w.nf, w.cap, len(ids))
    t = m.data["tet_indices"]
    inv = m.data["tet_poses"].astype(float)
    mu, lam = m.data["tet_materials"][:, :2].astype(float).T
    ln = mu + lam
    alpha = 1 + mu / ln
    vol = 1 / (6 * np.linalg.det(inv))
    mass = m.data["particle_mass"].astype(float)
    free = (m.data["particle_flags"] & 1) != 0
    incident = np.any(np.isin(t, roots), axis=1)
    rows = []
    replay_tensors = w.args + [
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
        w.target,
    ]
    replay_saved = None
    replay_expected = None

    def sample():
        q = w.positions().astype(float)
        v = w.velocity.cpu().numpy().astype(float)
        x = q[t]
        f = x[:, 1:] - x[:, :1]
        # Ds columns are current edges; P is inverse rest-edge matrix.
        f = np.matmul(f.transpose(0, 2, 1), inv)
        j = np.linalg.det(f)
        energy = vol * (
            mu / 2 * (np.sum(f * f, axis=(1, 2)) - 3)
            + ln / 2 * ((j - alpha) ** 2 - (1 - alpha) ** 2)
        )
        kinetic = mass * np.sum(v * v, axis=1) / 2
        return q, dict(
            min_J=float(j.min()),
            tet_energy_J=float(energy.sum()),
            root_incident_tet_energy_J=float(energy[incident].sum()),
            kinetic_J=[float(kinetic[(group == i) & free].sum()) for i in range(3)],
            witness_velocity_m_s=v[ids].tolist(),
            max_free_speed_m_s=[
                float(np.linalg.norm(v[(group == i) & free], axis=1).max())
                for i in range(3)
            ],
        )

    def forces():
        force_fn(w.args[0], w.args[1], w.args[2], w.args[5], w.args[6], gpu_ids, out)
        return out.cpu().numpy().tolist()

    for frame in range(1, 123):
        goal = m.rest.copy()
        for side in (1, 2):
            goal[group == side] += (
                motion["targets"][frame, side - 1] - motion["targets"][0, side - 1]
            )
        w.set_targets(goal)
        for sub in range(1, 5):
            if frame >= 110:
                q0, before = sample()
                fb = forces() if frame >= 119 else None
            w.state("drive")
            if frame >= 110:
                qd, driven = sample()
                fd = forces() if frame >= 119 else None
            if frame == 121 and sub == 1:
                replay_saved = [x.clone() for x in replay_tensors]
            s.step()
            if frame == 121 and sub == 1:
                replay_expected = w.positions()
            if frame >= 110:
                _, solved = sample()
                row = dict(
                    frame=frame,
                    substep=sub,
                    before=before,
                    driven=driven,
                    solved=solved,
                    root_displacement_m=float(
                        np.linalg.norm(qd[roots] - q0[roots], axis=1).max()
                    ),
                    before_forces_N=fb,
                    driven_forces_N=fd,
                    solved_forces_N=forces() if frame >= 119 else None,
                )
                rows.append(row)
        if frame >= 110:
            print(json.dumps({"frame": frame, "last": rows[-1]["solved"]}), flush=True)
    # Replay the same physical input to observe force sources within every color.
    for dst, src in zip(replay_tensors, replay_saved):
        dst.copy_(src)
    force_trace = []
    stages = s.groups[0][2]

    def instrument(name, fn):
        def call(*args):
            fn(*args)
            value = np.asarray(forces())
            force_trace.append(
                dict(
                    stage=name,
                    color=int(args[-1]),
                    tet_norm_N=np.linalg.norm(value[:, 0], axis=1).tolist(),
                    contact_norm_N=np.linalg.norm(value[:, 1], axis=1).tolist(),
                )
            )

        return call

    for name in ("local", "apply", "prediction_apply"):
        stages[name] = instrument(name, stages[name])
    s._advance()
    replay_error = float(abs(w.positions() - replay_expected).max())
    result = dict(
        ids=ids.tolist(),
        force_components=["tet", "contact"],
        dt=s.dt,
        sweeps=s.sweeps,
        rows=rows,
        frame121_substep1_force_trace=force_trace,
        replay_endpoint_error_m=replay_error,
        replay_max_contact_force_N=np.max(
            [r["contact_norm_N"] for r in force_trace], axis=0
        ).tolist(),
        replay_max_tet_force_N=np.max(
            [r["tet_norm_N"] for r in force_trace], axis=0
        ).tolist(),
        scope="Unmodified trajectory. Force samples use current stored contact geometry/dual; before/after-drive contact geometry is from the previous solve, not redetected. Boundary energy jump measures prescribed-position work at fixed free state. No claim that endpoint force equals time-integrated impulse.",
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run()
