# ruff: noqa: E402, E741
"""Real VT/EE feature reductions through production geometry and publication."""

import json
from pathlib import Path
import sys

sys.path.insert(0, "src")
import numpy as np
import torch
from vertex_lab.fields import Field
from vertex_lab.tile_contact_dedup import make_response_geometry, make_response_publish


def check(points, label):
    worlds, n, _ = points.shape
    cap, cache_cap = 16, 16
    tris = np.array([[1, 2, 3], [2, 1, 4]], np.int32)
    edges = np.array([[0, 0, 1, 2], [0, 0, 0, 5], [0, 0, 5, 0], [0, 0, 2, 1]], np.int32)
    header = np.zeros(55, np.int32)
    ints = list(header)
    for field, values in (
        (Field.surface_tri_indices, tris.ravel()),
        (Field.surface_edge_indices, edges.ravel()),
        (Field.dat_candidates, np.zeros(5 * cap, np.int32)),
        (Field.contact_ids, np.zeros(4 * cap, np.int32)),
    ):
        header[field] = len(ints)
        ints.extend(values)
    nf = 0
    for field, size in (
        (Field.contact_weights, 4 * cap),
        (Field.contact_normals, 3 * cap),
        (Field.contact_params, 7 * cap),
        (Field.contact_slip_offset, 3 * cap),
        (Field.old_q, n * 3),
        (Field.inertia, n * 3),
        (Field.dt, 1),
        (Field.length_scale, 1),
    ):
        header[field] = nf
        nf += size
    ints[:55] = header
    ni = len(ints)

    def tensor(x, dtype=torch.int32):
        return torch.as_tensor(x, dtype=dtype, device="cuda").contiguous()

    def zero(shape, dtype=torch.float32):
        return torch.zeros(shape, dtype=dtype, device="cuda")

    I = tensor(np.tile(ints, (worlds, 1)))
    F = zero((worlds, nf))
    F[:, header[Field.length_scale]] = 1
    F[:, header[Field.dt]] = 0.01
    Q = tensor(points, torch.float32)
    counts = zero((worlds, 3), torch.int32)
    keys = zero((worlds, cap, 3), torch.int32)
    settings = zero((worlds, 14))
    settings[:, 0:2] = 0.001
    settings[:, 7] = 1600
    geometry = zero((worlds, cap, 10))
    heads = torch.full((worlds, n + 1), -1, dtype=torch.int32, device="cuda")
    raw = zero((worlds, cap, 4), torch.int32)
    control = zero((worlds, 4), torch.int32)
    sizes = tensor(np.tile([2, 4], (worlds, 1)))
    producer = make_response_geometry(worlds, n, ni, nf, cap, cache_cap, -1)
    publisher = make_response_publish(
        worlds, n, ni, nf, cap, 1, tuple(map(int, header))
    )
    args = (
        I,
        F,
        Q,
        counts,
        keys,
        settings,
        geometry,
        heads,
        raw,
        zero((worlds, 3, cap), torch.int32),
        zero((worlds, 4, cap), torch.int32),
        zero((worlds, 4, cap)),
        zero((worlds, 16, cap)),
        zero((worlds, 4, cap)),
        zero((worlds, cap), torch.int32),
        control,
        zero((worlds, cap), torch.int32),
        zero((worlds, cap), torch.int32),
        torch.full((worlds, 2 * cap), cap, dtype=torch.int32, device="cuda"),
        zero((1, cap, worlds), torch.uint32),
        zero((worlds, n + 1), torch.int32),
    )
    rng = np.random.default_rng(948)
    expected_candidates = {(0, 0, *tri) for tri in tris}
    pairs = np.array([[0, 1], [0, 2], [1, 3], [2, 3]])
    expected_candidates.update((1, *edges[a, 2:], *edges[b, 2:]) for a, b in pairs)
    for repeat in range(4):
        queue = np.zeros((worlds, cache_cap, 2), np.int32)
        queue[:, :2] = np.array([[0, 0], [0, 1]])[rng.permutation(2)]
        queue[:, -4:] = pairs[rng.permutation(4)]
        heads.fill_(-1)
        heads[:, n] = 0
        counts.zero_()
        control.zero_()
        producer(
            I.flatten(),
            F.flatten(),
            Q.reshape(-1, 3),
            counts.flatten(),
            keys.reshape(-1, 3),
            settings.flatten(),
            tensor(queue),
            sizes,
            geometry,
            heads,
            raw,
            args[9],
            args[18],
        )
        # Six DAT candidates survive; only physical responses are canonicalized.
        np.testing.assert_array_equal(counts[:, 0].cpu(), 6)
        np.testing.assert_array_equal(heads[:, n].cpu(), 6)
        all_ids = (
            I[:, header[Field.dat_candidates] : header[Field.dat_candidates] + 30]
            .cpu()
            .numpy()
            .reshape(worlds, 6, 5)
        )
        for rows in all_ids:
            assert set(map(tuple, rows)) == expected_candidates
        publisher(*args, 0)
        np.testing.assert_array_equal(counts[:, 1].cpu(), 1)
        np.testing.assert_array_equal(counts[:, 2].cpu(), 0)
        np.testing.assert_array_equal(keys[:, 0].cpu(), np.zeros((worlds, 3), np.int32))
        # Independent FP64 closest point on AB; original VT corner order is A,B,C,P.
        q = points.astype(float)
        e = q[:, 2] - q[:, 1]
        t = np.clip(
            np.sum((q[:, 0] - q[:, 1]) * e, axis=1) / np.sum(e * e, axis=1), 0, 1
        )
        d = q[:, 0] - q[:, 1] - t[:, None] * e
        normals = d / np.linalg.norm(d, axis=1)[:, None]
        actual = (
            F[:, header[Field.contact_normals] : header[Field.contact_normals] + 3]
            .cpu()
            .numpy()
        )
        np.testing.assert_allclose(actual, normals, rtol=2e-5, atol=5e-6)
        expected = np.stack((-(1 - t), -t, np.zeros(worlds), np.ones(worlds)), axis=1)
        actual = F[:, :4].cpu().numpy()
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=2e-7)
    return dict(
        feature=label, cases=worlds, permutations=4, dat_rows=6, physical_rows=1
    )


def main():
    rng = np.random.default_rng(421)
    results = []
    for label, point in (("VE", [0.008, 0, 0.0004]), ("VV", [-0.0003, 0, 0.0004])):
        base = np.array(
            [
                point,
                [0, 0, 0],
                [0.02, 0, 0],
                [0, 0.02, -0.01],
                [0.02, -0.02, -0.01],
                np.array(point) + [0, 0, 0.02],
            ]
        )
        samples = []
        for _ in range(128):
            rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            samples.append(base @ rotation + [0.02, 0.02, 0.02])
        points = np.array(samples, np.float32)
        # Distinct rotations exercise geometric rounding; repeated worlds test
        # the same arithmetic independently of batching and raw append order.
        results.append(check(points, label))
        results.append(check(np.repeat(points[:1], 8, axis=0), label + "-W8"))
    Path("results/contact-features-check.json").write_text(
        json.dumps(results, indent=2)
    )
    print(results)


if __name__ == "__main__":
    main()
