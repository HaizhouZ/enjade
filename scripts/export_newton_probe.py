"""Read-only bridge: native real-state sweep inputs and per-color oracle outputs.

Run with the existing Newton Python environment. No bridge code is timed.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np


def run(args):
    sys.path.insert(0, str(args.moto / "tests/python"))
    import benchmark_newton_per_color as b
    from newton_pd_subspace import Snapshot
    from newton.solvers import SolverVBD

    def probe(s, si, so, ctl, c, dt, pipeline, folder, unused):
        folder.mkdir()
        snap = Snapshot(s, si, so, ctl, c, pipeline)
        s.iterations = 1
        arrays = {}
        trace = []
        active = False

        def save_inputs():
            m = s.model
            assert m.body_count == 0 and m.spring_count == 0, (
                "First bridge supports this particle-only scene without springs"
            )
            for key in [
                "particle_mass",
                "particle_flags",
                "particle_colors",
                "tri_indices",
                "tri_poses",
                "tri_materials",
                "tri_areas",
                "edge_indices",
                "edge_rest_angle",
                "edge_rest_length",
                "edge_bending_properties",
                "tet_indices",
                "tet_poses",
                "tet_materials",
            ]:
                arrays[key] = getattr(m, key).numpy()
            arrays["reference"] = s.pos_prev_collision_detection.numpy()
            arrays["old_q"] = s.particle_q_prev.numpy()
            arrays["inertia"] = s.inertia.numpy()
            info = s.trimesh_collision_detector.collision_info
            tri = arrays["tri_indices"]
            edge = arrays["edge_indices"]
            candidates = []
            for kind, prefix in enumerate(
                ["vertex_colliding_triangles", "edge_colliding_edges"]
            ):
                raw = getattr(info, prefix).numpy().reshape(-1, 2)
                offs = getattr(info, prefix + "_offsets").numpy()
                sizes = getattr(info, prefix + "_buffer_sizes").numpy()
                for i, (begin, size) in enumerate(zip(offs, sizes)):
                    for _, other in raw[begin : begin + size]:
                        if other >= 0:
                            ids = (
                                [i, *tri[other]]
                                if kind == 0
                                else [*edge[i, 2:4], *edge[other, 2:4]]
                            )
                            candidates.append([kind, *ids])
            arrays["dat_candidates"] = np.array(candidates, dtype=np.int32).reshape(
                -1, 5
            )
            ids = []
            weights = []
            normals = []
            params = []
            lams = []
            slips = []
            for kind, data in enumerate([s.soft_avbd.data, s.soft_avbd.self_data]):
                n = int(data.count.numpy()[0])
                corner = data.corners.numpy()[:n]
                w = data.weights.numpy()[:n]
                normal = data.normals.numpy()[:n]
                lam = data.lam.numpy()[:n]
                stiff = data.k.numpy()[:n]
                c0 = data.c0.numpy()[:n]
                for j in range(n):
                    if kind == 0:
                        shape = data.shapes.numpy()[j]
                        assert data.shape_body.numpy()[shape] < 0
                        offset = (
                            max([data.radii.numpy()[v] for v in corner[j] if v >= 0])
                            + data.margins.numpy()[shape]
                            + np.dot(normal[j], data.points.numpy()[j])
                        )
                        mu = data.mu.numpy()[j]
                        kd = data.kd.numpy()[j]
                        slip = dt * data.velocities.numpy()[j]
                        ids.append([*corner[j], -1])
                        weights.append([*w[j], 0.0])
                    else:
                        offset = data.radius
                        mu = data.mu
                        kd = data.kd
                        slip = np.zeros(3)
                        ids.append(corner[j])
                        weights.append(w[j])
                    normals.append(normal[j])
                    params.append(
                        [stiff[j], mu, kd, c0[j], data.alpha, offset, data.beta]
                    )
                    lams.append(lam[j])
                    slips.append(slip)
            arrays["contact_ids"] = np.asarray(ids, dtype=np.int32).reshape(-1, 4)
            arrays["contact_weights"] = np.asarray(weights, dtype=np.float32).reshape(
                -1, 4
            )
            arrays["contact_normals"] = np.asarray(normals, dtype=np.float32).reshape(
                -1, 3
            )
            arrays["contact_params"] = np.asarray(params, dtype=np.float32).reshape(
                -1, 7
            )
            arrays["contact_lam"] = np.asarray(lams, dtype=np.float32).reshape(-1, 3)
            arrays["contact_slip_offset"] = np.asarray(slips, dtype=np.float32).reshape(
                -1, 3
            )
            arrays["dt"] = np.float32(dt)
            arrays["dat_eps"] = np.float32(
                s.trimesh_collision_detector.edge_edge_parallel_epsilon
            )
            arrays["dat_gamma"] = np.float32(s.particle_conservative_bound_relaxation)

        def dat(solver, q=None):
            if active:
                if not trace:
                    save_inputs()
                before = dict(q=q.numpy(), dstar=s.particle_displacements.numpy())
                b.DAT(solver, q)
                before.update(
                    qout=q.numpy(),
                    dout=s.particle_displacements.numpy(),
                    t=s.truncation_ts.numpy(),
                )
                trace.append(before)
            else:
                b.DAT(solver, q)

        def particle(*a):
            nonlocal active
            active = True
            b.NATIVE_PARTICLE(*a)
            active = False

        with (
            patch.object(SolverVBD, "_solve_particle_iteration", particle),
            patch.object(SolverVBD, "_penetration_free_truncation", dat),
        ):
            b.STEP(s, si, so, ctl, c, dt)
        assert len(trace) == len(s.model.particle_color_groups)
        for key in trace[0]:
            arrays["trace_" + key] = np.stack([r[key] for r in trace])
        arrays["dual_lam"] = np.concatenate(
            [
                d.lam.numpy()[: int(d.count.numpy()[0])]
                for d in [s.soft_avbd.data, s.soft_avbd.self_data]
            ]
        )
        arrays["dual_k"] = np.concatenate(
            [
                d.k.numpy()[: int(d.count.numpy()[0])]
                for d in [s.soft_avbd.data, s.soft_avbd.self_data]
            ]
        )
        np.savez_compressed(folder / "sweep.npz", **arrays)
        (folder / "input.json").write_text(
            json.dumps(
                dict(
                    colors=len(trace),
                    vertices=len(arrays["reference"]),
                    DAT_candidates=len(arrays["dat_candidates"]),
                    contacts=len(arrays["contact_ids"]),
                    dt=dt,
                    scope="One native sweep including all per-color DAT; original collision refresh completed before this sweep; dual oracle after sweep. No frozen multi-sweep simulation.",
                ),
                indent=2,
            )
        )
        print("EXPORTED", folder.name, len(arrays["dat_candidates"]), flush=True)
        snap.restore()

    with patch.object(b, "probe", probe):
        b.run(args)
    path = Path(__file__)
    (args.output / "export-source.json").write_text(
        json.dumps(
            dict(
                path=str(path.resolve()),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--moto", type=Path, default=Path("/home/harper/Documents/moto_sim"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--frames", type=int, nargs="+", default=[56, 110, 156])
    a = p.parse_args()
    a.budgets = [1]
    a.repeats = 1
    run(a)
