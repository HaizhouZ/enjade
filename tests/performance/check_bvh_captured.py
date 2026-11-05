"""Verify each removed historical candidate has a swept separating certificate."""

import argparse
import json
from pathlib import Path

import numpy as np

from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field
from vertex_lab.contact.data import SearchData
from vertex_lab.contact.runtime_dat import SearchTreeAlgo
from vertex_lab.solver.data import IntegrationData


def wide_children(tree):
    result = gpu.empty((*tree.shape[:2], 2, 8), dtype="int32")
    programs().contact.bvh.wide_children(tree, result)
    return result

AXES = np.array(
    [[1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1]], float
)


def device(x):
    return gpu.tensor(np.ascontiguousarray(x))


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--input", type=Path, default=Path("build/dobb-bvh/warm"))
    p.add_argument(
        "--output", type=Path, default=Path("build/dobb-bvh/production/coverage.json")
    )
    a = p.parse_args()
    report = []
    for frame in (1200, 1260):
        for kind, label in enumerate(("vt", "ee")):
            x = dict(np.load(a.input / f"{label}{frame}-q0.npz"))
            tree = x["AllTree"]
            nn = tree.shape[1]
            q = x["AllQ"]
            n = q.shape[1]
            i = x["AllI"]
            f = x["AllF"]
            count = (nn + 1) // 2
            ints = i[0]
            ids = (
                ints[
                    ints[Field.surface_tri_indices] : ints[Field.surface_tri_indices]
                    + 3 * count
                ].reshape(-1, 3)
                if kind == 0
                else ints[
                    ints[Field.surface_edge_indices] : ints[Field.surface_edge_indices]
                    + 4 * count
                ].reshape(-1, 4)[:, 2:]
            )
            leaves = np.flatnonzero(tree[0, :, 3] >= 0)
            wide = wide_children(device(tree))
            dop = gpu.empty((1, count, 6, 2))
            boxes = gpu.empty((1, nn, 2, 3))
            sizes = gpu.zeros(1, dtype=gpu.int32)
            kernels = programs().contact.dat_search
            old_dop = None
            for step in range(21):
                if step:
                    x.update(dict(np.load(a.input / f"{label}{frame}-q{step}.npz")))
                q = x["AllQ"]
                d = x["Delta"]
                dirty = x["Dirty"]
                control = x["Control"]
                # Generate each primitive support with the production forced-refit implementation.
                owner = SearchTreeAlgo.__new__(SearchTreeAlgo)
                owner.Tree, owner.Bounds, owner.Dop = device(tree), boxes, dop
                owner.ArgAllLevel = device(leaves[None].astype(np.int32))
                owner.predict = int(x["predict"])
                owner.data = SearchData()
                owner.data.search_delta = device(d)
                owner.data.query_sizes = sizes
                owner.integration = IntegrationData(
                    integers=device(i), scalars=device(f), positions=device(q)
                )
                kernels.bind_kernel_refit(owner, kind, True, 128, True, False, True)()
                raw = dop.numpy()
                if old_dop is not None:
                    changed = dirty[0, ids].max(1).astype(bool)
                    if not control[0, 0]:
                        changed[:] = False
                    raw[..., 0] -= 2 * float(x["slack"])
                    raw[..., 1] += 2 * float(x["slack"])
                    raw[0, changed, :, 0] = np.minimum(
                        raw[0, changed, :, 0], old_dop[0, changed, :, 0]
                    )
                    raw[0, changed, :, 1] = np.maximum(
                        raw[0, changed, :, 1], old_dop[0, changed, :, 1]
                    )
                    raw[0, ~changed] = old_dop[0, ~changed]
                old_dop = raw.copy()
                dop.copy_(device(raw))
                cap = 262144
                rows = gpu.empty((1, cap, 2), dtype=gpu.int32)
                failure = gpu.zeros((1, 3), dtype=gpu.int32)
                sizes.zero_()
                owner.data.control = device(control)
                owner.Bounds = device(x["AllBounds"])
                owner.data.vertex_dirty = device(dirty)
                owner.data.node_dirty = device(x["NodeDirty"])
                owner.data.slack = float(x["slack"])
                owner.data.query_rows = rows
                owner.QueryPlan = device(x["QueryPlan"])
                owner.Wide = wide
                owner.jobs = int(x["jobs"])
                owner.node_offset = int(x["node_offset"])
                owner.integration.status = failure
                owner.integration.settings = device(x["Physical"])
                kernels.bind_kernel_group_query(owner, kind, True, False)()
                num = int(sizes.numpy()[0])
                assert num <= cap and not failure.numpy().any()
                new = set(map(tuple, rows.numpy()[0, :num]))
                old = set(map(tuple, x["pairs"]))
                assert len(new) == num
                removed = old - new
                # FP64 proof uses the stored conservative leaf support, not a nearest-point shortcut.
                for left, right in removed:
                    if kind:
                        lp, rp = tree[0, left, 3], tree[0, right, 3]
                        low, high = (
                            raw[0, lp, :, 0].astype(float),
                            raw[0, lp, :, 1].astype(float),
                        )
                        target = raw[0, rp].astype(float)
                    else:
                        start = q[0, left].astype(float) @ AXES.T
                        end = (
                            q[0, left].astype(float) + d[0, left, :3].astype(float)
                        ) @ AXES.T
                        low = np.minimum(start, end) - 2 * float(d[0, left, 3])
                        high = np.maximum(start, end) + 2 * float(d[0, left, 3])
                        target = raw[0, right].astype(float)
                    pad = 2 * (float(x["Physical"][0, 1]) + 2 * float(x["slack"]))
                    assert np.any(
                        (low > target[:, 1] + pad) | (high < target[:, 0] - pad)
                    ), (frame, kind, step, left, right)
                report.append(
                    dict(
                        frame=frame,
                        kind=kind,
                        step=step,
                        old=len(old),
                        new=num,
                        certified_removed=len(removed),
                        extra=len(new - old),
                    )
                )
            print(frame, label, "PASS", flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        "PASS 84 moving-query inputs; every removed candidate has a conservative swept separating certificate"
    )


if __name__ == "__main__":
    main()
