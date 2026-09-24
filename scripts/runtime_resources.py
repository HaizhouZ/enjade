"""Construction cost and explicit tensor payload, excluding driver/compiler caches."""

import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import Model
from vertex_lab.spatial import build_tree
from vertex_lab.runtime import World

p = argparse.ArgumentParser(__doc__)
p.add_argument("--model", type=Path, default=Path("data/original-grasp-v3/model.npz"))
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
m = Model.load(a.model)
rows = []
for _ in range(3):
    t = time.perf_counter()
    trees = [
        build_tree(m.rest, p)
        for p in (m.data["tri_indices"], m.data["edge_indices"][:, 2:])
    ]
    rows.append(time.perf_counter() - t)
w = World(m)
tensors = w.args + [
    w.velocity,
    w.force,
    w.target,
    w.gravity,
    w.rest,
    w.planes,
    w.settings,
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
for nodes, bounds, levels, _ in w.trees:
    tensors += [nodes, bounds] + [i for _, i in levels]
result = dict(
    cpu_tree_build_seconds=rows,
    cpu_tree_build_median_s=float(np.median(rows)),
    per_world_payload_bytes=sum(t.numel() * t.element_size() for t in tensors),
    triangle_nodes=len(trees[0][0]),
    edge_nodes=len(trees[1][0]),
    refit_launches=sum(len(t[1]) for t in trees),
    hash_size=w.hash_size,
    exclusions="Payload excludes Python/NumPy scene copies, compiler/runtime caches and CUDA Graph driver storage. Topology build occurs on creation/replacement only.",
)
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
