# ruff: noqa: E402, E741
"""Adversarial VV representations, distinct responses and append-order invariance."""

import sys

sys.path[:0] = ["src", "tests/motosim"]
import json
from pathlib import Path
import numpy as np
import torch
from scenes import build
from vertex_lab.fields import Field
from vertex_lab.tile_contact_dedup import make_response_publish


def main():
    m, _ = build("cloth_sandwich")
    tris = np.asarray(m.surface_triangles, np.int32)
    edges = np.asarray(m.surface_edges, np.int32)
    p, q = 0, 60
    # Inject one collision bucket deliberately. Production hash/feature
    # construction is covered independently by check_contact_features.py.
    support_hash = (((p + 1) * 2654435761) ^ ((q + 1) * 2654435761)) & 0xFFFFFFFF
    records = [(0, p, t) for t, tri in enumerate(tris) if q in tri]
    pe = [j for j, e in enumerate(edges) if p in e[2:]]
    qe = [j for j, e in enumerate(edges) if q in e[2:]]
    records += [(1, min(a, b), max(a, b)) for a in pe for b in qe]
    records = sorted(set(records))[:14]
    assert len(records) == 14
    # Each group shares support but only the first six have the same response.
    normals = [[0, 0, 1]] * 6 + [[1, 0, 0]] * 4 + [[0, 0, 1]] * 4
    distances = [0.0001] * 10 + [0.0002] * 4
    expected = {records[0], records[6], records[10]}
    # A repeated primitive and FP32 roundoff must not create new responses.
    records.append(records[0])
    normals.append([0, 0, 1])
    distances.append(0.0001)
    normals[4] = [0, 0, 1 + 2e-7]
    distances[4] += 1e-10
    cap, n = 32, len(m.rest)
    header = np.zeros(55, np.int32)
    ints = [*header]
    for field, values in (
        (Field.surface_tri_indices, tris.ravel()),
        (Field.surface_edge_indices, edges.ravel()),
        (Field.contact_ids, np.zeros(4 * cap, np.int32)),
        (Field.particle_colors, np.zeros(n, np.int32)),
    ):
        header[field] = len(ints)
        ints.extend(values)
    header[Field.contact_weights] = 0
    header[Field.contact_normals] = 4 * cap
    header[Field.contact_params] = 7 * cap
    header[Field.old_q] = 14 * cap
    header[Field.dt] = 14 * cap + n * 3
    header[Field.length_scale] = header[Field.dt] + 1
    ints[:55] = header
    ni, nf = len(ints), int(header[Field.length_scale]) + 1
    rng = np.random.default_rng(7801)
    for W in (1, 8):

        def ti(x, dtype=torch.int32):
            return torch.as_tensor(x, device="cuda", dtype=dtype).contiguous()

        I = ti(np.tile(ints, (W, 1)))
        F = torch.zeros((W, nf), device="cuda")
        F[:, header[Field.dt]] = 0.01
        F[:, header[Field.length_scale]] = 1
        Q = torch.zeros((W, n, 3), device="cuda")
        counts = ti(np.zeros((W, 3), np.int32))
        keys = ti(np.zeros((W, cap, 3), np.int32))
        settings = torch.zeros((W, 14), device="cuda")
        settings[:, 0] = 0.0005
        settings[:, 2] = 1.5
        settings[:, 4] = 0.95
        settings[:, 6] = 0.99
        settings[:, 7] = 1600
        geometry = torch.zeros((W, cap, 10), device="cuda")
        heads = ti(np.zeros((W, n + 1), np.int32))
        raw = ti(np.zeros((W, cap, 4), np.int32))
        sk = ti(np.zeros((W, 3, cap), np.int32))
        si = ti(np.zeros((W, 4, cap), np.int32))
        sw = torch.zeros((W, 4, cap), device="cuda")
        sd = torch.zeros((W, 16, cap), device="cuda")
        ss = torch.zeros((W, 4, cap), device="cuda")
        seen = ti(np.zeros((W, cap), np.int32))
        control = ti(np.zeros((W, 4), np.int32))
        rows = ti(np.zeros((W, cap), np.int32))
        births = ti(np.zeros((W, cap), np.int32))
        table = ti(np.full((W, 2 * cap), cap, np.int32))
        mask = ti(np.zeros((1, cap, W), np.uint32), torch.uint32)
        degrees = ti(np.zeros((W, n + 1), np.int32))
        kernel = make_response_publish(W, n, ni, nf, cap, 1, tuple(map(int, header)))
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
            sk,
            si,
            sw,
            sd,
            ss,
            seen,
            control,
            rows,
            births,
            table,
            mask,
            degrees,
        )
        for trial in range(12):
            order = rng.permutation(len(records)) if trial else np.arange(len(records))
            h = np.full((W, n + 1), -1, np.int32)
            h[:, n] = len(records)
            r = np.zeros((W, cap, 4), np.int32)
            g = np.zeros((W, cap, 10), np.float32)
            for j, source in enumerate(order):
                kind, a, b = records[source]
                ids = (
                    np.r_[a, tris[b]]
                    if kind == 0
                    else np.r_[edges[a, 2:], edges[b, 2:]]
                )
                assert p in ids and q in ids
                sign = 1 if list(ids).index(p) < (1 if kind == 0 else 2) else -1
                weights = np.where(ids == p, sign, np.where(ids == q, -sign, 0))
                g[:, j, :4] = weights
                g[:, j, 4:7] = sign * np.array(normals[source])
                g[:, j, 7] = distances[source]
                g[:, j, 8] = np.array(support_hash, np.uint32).view(np.float32)
                permutation = sorted(
                    range(4), key=lambda h: int(ids[h]) if weights[h] else 2147483647
                )
                encoded = sum(corner << (2 * h) for h, corner in enumerate(permutation))
                g[:, j, 9] = np.array(encoded, np.uint32).view(np.float32)
                r[:, j, :3] = (kind, a, b)
                r[:, j, 3] = h[:, support_hash % n]
                h[:, support_hash % n] = j
            raw.copy_(ti(r))
            heads.copy_(ti(h))
            geometry.copy_(ti(g, torch.float32))
            counts.zero_()
            counts[:, 0] = 29
            control.zero_()
            control[:, 0] = 7
            kernel(*args, 0)
            count = counts.cpu().numpy()
            assert np.all(count[:, 0] == 29) and np.all(count[:, 2] == 0)
            assert np.all(count[:, 1] == len(expected)), count
            for wi in range(W):
                got = set(map(tuple, keys[wi, : len(expected)].cpu().numpy()))
                assert got == expected, (got, expected)
            assert np.all(control[:, 2].cpu().numpy() == len(expected))
        # Only the selected primitive carries its existing history. Suppressed
        # rows do not publish and cannot rescale the same multiplier repeatedly.
        kind, left, right = records[0]
        location = ((kind * 73856093) ^ (left * 19349663) ^ (right * 83492791)) & (
            2 * cap - 1
        )
        table[:, location] = 0
        sk[:, :, 0] = ti([kind, left, right])
        si[:, :, 0] = ti(np.r_[left, tris[right]])
        sd[:, 5, 0] = 1
        ss[:, 2, 0] = 2
        ss[:, 3, 0] = 2000
        counts[:, 1] = 0
        control[:, 2] = 0
        kernel(*args, 1)
        np.testing.assert_allclose(
            ss[:, 2, 0].cpu().numpy(), 2 * 0.95 * 0.99, rtol=2e-7
        )
        np.testing.assert_allclose(ss[:, 3, 0].cpu().numpy(), 1980, rtol=2e-7)
        assert torch.all(control[:, 2] == 2).item()
        assert torch.all(seen[:, 0] == 7).item()
        # Empty batches have no publication and preserve the DAT counter.
        heads[:, n] = 0
        counts[:, 1] = 0
        control[:, 2] = 0
        kernel(*args, 0)
        assert torch.all(counts[:, 1] == 0).item()
        print(f"W{W}: 12 permutations, distinct normals/distances and empty batch PASS")
    Path("results/response-dedup-check.json").write_text(
        json.dumps(
            dict(
                passed=True,
                worlds=[1, 8],
                append_permutations=12,
                raw_rows=15,
                retained_rows=3,
            )
        )
    )


if __name__ == "__main__":
    main()
