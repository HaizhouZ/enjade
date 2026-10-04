"""Read-only per-sweep instrumentation for the existing Newton comparison runner."""

import json
from pathlib import Path
import numpy as np


class NewtonTrace:
    def __init__(self, solver, contacts, model, source, snapshot):
        self.solver, self.contacts, self.model = solver, contacts, model
        self.source, self.snapshot = source, snapshot
        self.frame, self.sweep, self.rows = 0, 0, []
        self.starts = []
        self.shape_body = model.shape_body.numpy()
        tri = source.data["tri_indices"]
        self.edges = np.unique(
            np.sort(
                np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1
            ),
            axis=0,
        )
        self.rest = np.linalg.norm(
            source.rest[self.edges[:, 0]] - source.rest[self.edges[:, 1]], axis=1
        )
        original = solver.soft_avbd.end_sweep

        def end_sweep(state, dt):
            original(state, dt)
            self.sweep += 1
            if self.frame <= 14 or self.frame in [
                20,
                60,
                64,
                65,
                66,
                67,
                68,
                69,
                70,
                71,
                72,
                80,
                100,
            ]:
                self.capture(state)

        solver.soft_avbd.end_sweep = end_sweep
        original_begin = solver.soft_avbd.begin_contacts

        def begin_contacts(c):
            original_begin(c)
            count = int(c.rigid_contact_count.numpy()[0])
            b0 = self.shape_body[c.rigid_contact_shape0.numpy()[:count]]
            b1 = self.shape_body[c.rigid_contact_shape1.numpy()[:count]]
            mask = ((b0 == 0) & (b1 < 0)) | ((b1 == 0) & (b0 < 0))
            k = solver.body_body_contact_penalty_k.numpy()[:count][mask]
            lam = solver.body_body_contact_lambda.numpy()[:count]
            support = (lam * np.where(b1 == 0, 1.0, -1.0)[:, None])[mask].sum(0)
            matches = c.rigid_contact_match_index.numpy()[:count][mask]
            self.starts.append(
                dict(
                    frame=self.frame,
                    ground_rows=int(mask.sum()),
                    matched_ground_rows=int((matches >= 0).sum()),
                    k=k.tolist(),
                    lambda_on_lower_N=support.tolist(),
                )
            )

        solver.soft_avbd.begin_contacts = begin_contacts

    def capture(self, state):
        solver, c = self.solver, self.contacts
        q, pose = self.snapshot(state)
        n = self.source.soft_vertex_count
        count = int(c.rigid_contact_count.numpy()[0])
        shape0 = c.rigid_contact_shape0.numpy()[:count]
        shape1 = c.rigid_contact_shape1.numpy()[:count]
        b0, b1 = self.shape_body[shape0], self.shape_body[shape1]
        normal = c.rigid_contact_normal.numpy()[:count]
        lam = solver.body_body_contact_lambda.numpy()[:count]
        k = solver.body_body_contact_penalty_k.numpy()[:count]
        mask = ((b0 == 0) & (b1 < 0)) | ((b1 == 0) & (b0 < 0))
        support = (lam * np.where(b1 == 0, 1.0, -1.0)[:, None])[mask].sum(0)
        d = solver.soft_avbd.data
        sc = int(d.count.numpy()[0])
        sl = d.lam.numpy()[:sc]
        sh = d.shapes.numpy()[:sc]
        sk = d.k.numpy()[:sc]
        sn = d.normals.numpy()[:sc]
        corners = d.corners.numpy()[:sc]
        weights = d.weights.numpy()[:sc]
        group = []
        for b in [-1, 0, 1]:
            use = self.shape_body[sh] == b
            f = np.zeros((n, 3))
            for j in range(3):
                valid = use & (corners[:, j] >= 0)
                np.add.at(f, corners[valid, j], weights[valid, j, None] * sl[valid])
            group.append(
                dict(
                    body=b,
                    rows=int(use.sum()),
                    loaded_rows=int(np.sum(use & (np.einsum("ij,ij->i", sl, sn) > 0))),
                    lambda_net_on_cloth_N=f.sum(0).tolist(),
                    lambda_field_l2_N=float(np.linalg.norm(f)),
                    max_k=float(sk[use].max()) if use.any() else 0,
                )
            )
        row = dict(
            frame=self.frame,
            sweep=(self.sweep - 1) % solver.iterations + 1,
            lower_bottom_z_m=float(q[n : n + 8, 2].min()),
            lower_top_z_m=float(q[n : n + 8, 2].max()),
            cloth_min_z_m=float(q[:n, 2].min()),
            max_edge_ratio=float(
                (
                    np.linalg.norm(q[self.edges[:, 0]] - q[self.edges[:, 1]], axis=1)
                    / self.rest
                ).max()
            ),
            ground_rows=int(mask.sum()),
            ground_lambda_on_lower_N=support.tolist(),
            ground_k_range=[float(k[mask].min()), float(k[mask].max())]
            if mask.any()
            else None,
            ground_lambda_n_sum_N=float(
                np.einsum("ij,ij->i", lam[mask], normal[mask]).sum()
            ),
            soft_groups=group,
        )
        self.rows.append(row)

    def save(self, path, trajectory):
        reference_name = "default" if self.solver.soft_avbd.k_start == 100 else "k1600"
        ref = np.load(
            Path("results/newton-sandwich") / reference_name / "trajectory.npz"
        )["q"][: len(trajectory)]
        measured = np.asarray(trajectory)
        delta = np.linalg.norm(measured - ref, axis=2)
        Path(path).write_text(
            json.dumps(
                dict(
                    scope="Post-dual multipliers, not a fresh extra force evaluation. Read-only copies only. Native atomic ordering may change on rerun.",
                    replay_bitwise_equal=bool(np.array_equal(measured, ref)),
                    replay_max_vertex_difference_m=float(delta.max()),
                    replay_frame_difference_m=delta.max(1).tolist(),
                    rows=self.rows,
                    frame_starts=self.starts,
                ),
                indent=2,
            )
            + "\n"
        )
