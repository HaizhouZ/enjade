# ruff: noqa: E741
"""Independent affine membrane/tet and dihedral prior checks for native tables."""

import numpy as np
from vertex_lab.common import runtime as rt
from vertex_lab.common.fields import Field


def check_materials(library):
    checks = []
    for worlds, count, dtype in ((1, 1, "uint16"), (3, 7, "uint32")):
        # Repeat independent identical elements to exercise runtime table extents.
        header = np.zeros(64 + count * 11, np.int32)
        floats = []

        def field(name, values):
            header[getattr(Field, name)] = len(floats)
            floats.extend(np.asarray(values, np.float32).ravel())

        field("length_scale", [1])
        field("tri_poses", np.tile(np.eye(2).ravel(), count))
        field("tri_areas", np.ones(count) * 0.5)
        field("tri_materials", np.tile([2, 3, 0.1, 0, 0], count))
        field("edge_rest_length", np.ones(count))
        field("edge_rest_angle", np.ones(count) * 0.2)
        field("edge_bending_properties", np.tile([0.4, 0.05], count))
        field("tet_poses", np.tile(np.eye(3).ravel(), count))
        field("tet_materials", np.tile([7, 11, 0.2], count))
        q = np.array([[0, 0, 0], [1.2, 0, 0], [0, 0.8, 0], [0, 0, 1.1]], np.float32)
        field("old_q", q)
        field("prior_tri_metric", np.zeros((count, 3)))
        field("prior_edge_angle", np.zeros((count, 2)))
        field("prior_tet_state", np.zeros((count, 19)))
        end = 64
        for name, indices in (
            ("tri_indices", [0, 1, 2]),
            ("edge_indices", [2, 3, 0, 1]),
            ("tet_indices", [0, 1, 2, 3]),
        ):
            values = np.tile(indices, count)
            header[getattr(Field, name)] = end
            header[end : end + len(values)] = values
            end += len(values)

        def gpu(x):
            return rt.tensor(np.asarray(x), device="cuda")

        I = gpu(np.tile(header, (worlds, 1)))
        F = gpu(np.tile(np.asarray(floats, np.float32), (worlds, 1)))
        error = rt.zeros(1, dtype=rt.int32, device="cuda")
        reps = gpu(np.arange(count, dtype=np.int32))
        geo, mat, tail, gtail = [], [], [], []
        for k in range(3):
            geo.append(rt.zeros((count, worlds, (4, 2, 8)[k]), device="cuda"))
            mat.append(rt.zeros((count, worlds, 2 if k == 1 else 4), device="cuda"))
            tail.append(
                rt.zeros(
                    (count, worlds, 1 if k == 1 else 2),
                    dtype=rt.uint32 if k == 1 else rt.float32,
                    device="cuda",
                )
            )
            gtail.append(rt.zeros((count, worlds), device="cuda"))
        counts = gpu(np.full((3, 3), count, np.int32))
        gs = gpu(np.array([2, 4, 8, 16, 32], np.float32))
        ms = gpu(np.tile(np.array([2, 4, 8, 16, 32, 1], np.float32), (3, 1)))
        library.select("model.material_tables.material_tables_program")(
            I,
            F,
            error,
            geo[0],
            mat[0],
            tail[0],
            reps,
            reps,
            gtail[0],
            geo[1],
            mat[1],
            tail[1],
            reps,
            reps,
            geo[2],
            mat[2],
            tail[2],
            reps,
            reps,
            gtail[2],
            counts,
            gs,
            ms,
        )
        np.testing.assert_allclose(mat[0][0, 0].cpu(), [1, 0.75, 0.0125, 0.3125])
        np.testing.assert_allclose(mat[2][0, 0].cpu(), [3.5, 2.75, 0.025, 1.125])
        np.testing.assert_allclose(geo[2][0, 0].cpu(), np.eye(3).ravel()[:8] / 32)
        prior = [rt.zeros((count, worlds, k), device="cuda") for k in (4, 2, 4, 2)]
        bendids = gpu(np.arange(count, dtype=dtype))
        library.select("model.material_tables.material_prior_program", dtype)(
            I,
            F,
            gpu(np.tile(q.ravel(), (worlds, 1))),
            error,
            geo[1],
            *prior,
            bendids,
            counts,
            gs,
        )
        membrane = np.array([1.2**2 - 1, 0, 0.8**2 - 1, 0], np.float32)
        tet = np.array([1.2**2 - 1, 0, 0, 0.8**2 - 1, 0, 1.1**2 - 1], np.float32)
        for w in range(worlds):
            np.testing.assert_allclose(
                prior[0][:, w].cpu(), np.tile(membrane, (count, 1)), atol=3e-7
            )
            actual = np.concatenate(
                (prior[2].numpy()[:, w], prior[3].numpy()[:, w]), axis=1
            )
            np.testing.assert_allclose(actual, np.tile(tet, (count, 1)), atol=3e-7)
            np.testing.assert_allclose(
                prior[1][:, w, 0].cpu(), -np.pi / 2 - 0.2, atol=3e-7
            )
        assert not error.numpy().any()
        checks.append(dict(material_worlds=worlds, elements=count, id_dtype=dtype))
    return checks
