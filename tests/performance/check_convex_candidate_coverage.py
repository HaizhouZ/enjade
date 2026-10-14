"""Exhaustive shape/cloth contact coverage at a captured accepted anchor."""

# ruff: noqa: E402
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, "src")
import numpy as np
import torch
from vertex_lab.common.fields import Field
from vertex_lab.common.fields import ShapeField as S
from inspect_convex_candidates import distances


p = argparse.ArgumentParser(__doc__)
p.add_argument("capture", type=Path)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
x = torch.load(a.capture, weights_only=False)
v = dict(zip(x["arguments"], x["values"]))
i = v["ArgI"][0].numpy()
f = v["ArgF"][0].numpy()
m = i[Field.shape_geometry]
ns, nv, nt = int(i[m + S.count]), int(i[m + S.vertices]), int(i[m + S.triangles])
shapes = i[i[m + S.shapes] : i[m + S.shapes] + 4 * ns].reshape(-1, 4)
params = f[i[m + S.data] : i[m + S.data] + 15 * ns].reshape(-1, 15)
vertices = f[i[m + S.points] : i[m + S.points] + 3 * nv].reshape(-1, 3)
triangles = i[
    i[Field.surface_tri_indices] : i[Field.surface_tri_indices] + 3 * nt
].reshape(-1, 3)
tags = i[
    i[Field.vertex_shape] : i[Field.vertex_shape] + 2 * v["ArgQ"].shape[1]
].reshape(-1, 2)
# Exhaust all shape/cloth-triangle pairs, not only those admitted by the BVH.
vertex_body = i[i[Field.vertex_body] : i[Field.vertex_body] + v["ArgQ"].shape[1]]
soft_tri = np.flatnonzero(np.all(vertex_body[triangles] < 0, axis=1))
pairs = np.array([(s, -1 - int(t)) for s in range(ns) for t in soft_tri], np.int32)
kernel = distances()
reports = []
for world in [0]:
    queue = v["Queue"][world, : int(v["Sizes"][world, 0])].numpy()
    present = {
        (int(tags[left, 0] - 1), -1 - int(right))
        for left, right in queue
        if tags[left, 0] > 0 and right < nt
    }
    n = len(pairs)
    inputs = [
        torch.as_tensor(z, device="cuda")
        for z in [
            shapes,
            params,
            vertices,
            triangles,
            v["ArgQ"][world : world + 1].numpy(),
            v["BodyPose"][world : world + 1].numpy(),
            pairs,
        ]
    ]
    result = torch.empty((1, n, 7), device="cuda")
    status = torch.empty((1, n, 2), device="cuda", dtype=torch.int32)
    normals = torch.empty((1, n, 3), device="cuda")
    kernel(*inputs, result, status, normals, 1e-7 * float(f[i[Field.length_scale]]))
    r, s = result.cpu().numpy()[0], status.cpu().numpy()[0]
    near = np.flatnonzero(
        (s[:, 0] == 1) & (r[:, 0] < float(v["ArgSettings"][world, 1]))
    )
    missing = [
        pairs[row].tolist()
        for row in near
        if tuple(map(int, pairs[row])) not in present
    ]
    uncertain = np.flatnonzero(s[:, 0] != 1)
    reports.append(
        dict(
            world=world,
            exhaustive_pairs=n,
            near=len(near),
            missing=missing,
            nonseparating_or_invalid=len(uncertain),
        )
    )
    assert not missing, reports[-1]
    assert not len(uncertain), reports[-1]
a.output.write_text(json.dumps(reports, indent=2))
print(reports)
