"""Offline traversal work and warp address reuse from explicitly exported queries."""

import argparse
import json
from pathlib import Path

import numpy as np


def analyze(path, kind, *, reverse=False):
    with np.load(path) as data:
        tree, bounds = data["AllTree"][0], data["AllBounds"][0]
        plan, positions, delta = data["QueryPlan"][0], data["AllQ"][0], data["Delta"][0]
        integers = data["AllI"][0]
        dirty, node_dirty = data["Dirty"][0], data["NodeDirty"][0]
        jobs, offset = int(data["jobs"]), int(data["node_offset"])
        from vertex_lab.common.fields import Field

        tile = int(data["tile"]) if "tile" in data else 128
        query_tile = tile // (8 if kind == 0 else 2)
        flat = np.arange(((jobs + query_tile - 1) // query_tile) * tile)
        lane = flat % tile
        rank = flat // tile * query_tile + lane % query_tile
        valid = rank < jobs
        flat, lane, rank = flat[valid], lane[valid], rank[valid]
        identity = plan[rank, 0]
        if kind == 0:
            start, end = positions[identity], positions[identity] + delta[identity, :3]
            lo, hi = np.minimum(start, end), np.maximum(start, end)
            if delta.shape[1] >= 4:
                lo -= delta[identity, 3:4]
                hi += delta[identity, 3:4]
            query_dirty = dirty[identity]
        else:
            edges = integers[integers[Field.surface_edge_indices] :][
                : 4 * jobs
            ].reshape(-1, 4)[:, 2:]
            own_node = plan[rank, 1] - 1
            lo, hi = bounds[own_node, 0], bounds[own_node, 1]
            query_dirty = np.maximum(
                dirty[edges[identity]].max(1), node_dirty[offset + own_node]
            )
        start_row = jobs + lane // query_tile
        current, stop = plan[start_row, 0].copy(), plan[start_row, 1]
        if kind == 1:
            if reverse:
                stop = np.minimum(stop, plan[rank, 1] - 1)
            else:
                current = np.maximum(current, plan[rank, 1])
        work = np.zeros(len(current), np.int64)
        distinct_nodes, distinct_bound_sectors = 0, 0
        radius = np.float32(data["Physical"][0, 1])
        slack = np.float32(data["slack"])
        while np.any(current < stop):
            active = np.flatnonzero(current < stop)
            node = current[active]
            work[active] += 1
            warp = flat[active] // 32
            distinct_nodes += len(np.unique(warp * len(tree) + node))
            sectors = len(tree) * 24 // 32 + 2
            first_sector, last_sector = node * 24 // 32, (node * 24 + 23) // 32
            distinct_bound_sectors += len(
                np.unique(
                    np.concatenate(
                        (warp * sectors + first_sector, warp * sectors + last_sector)
                    )
                )
            )
            box_lo, box_hi = bounds[node, 0], bounds[node, 1]
            low, high = lo[active], hi[active]
            scale = np.ones_like(low)
            if kind == 1:
                scale = np.maximum(
                    scale,
                    np.maximum(
                        np.maximum(abs(low), abs(high)),
                        np.maximum(abs(box_lo), abs(box_hi)),
                    ),
                )
            low_pad = np.float32(1e-6) * np.maximum(scale, abs(low))
            high_pad = np.float32(1e-6) * np.maximum(scale, abs(high))
            overlap = ~np.any(
                (low > box_hi + radius + 2 * slack + low_pad)
                | (high < box_lo - radius - 2 * slack - high_pad),
                axis=1,
            )
            overlap &= (query_dirty[active] != 0) | (node_dirty[offset + node] != 0)
            current[active] = np.where(
                overlap & (tree[node, 3] < 0), node + 1, tree[node, 2]
            )
        extent = bounds[:, 1] - bounds[:, 0]
        area = 2 * (
            extent[:, 0] * extent[:, 1]
            + extent[:, 0] * extent[:, 2]
            + extent[:, 1] * extent[:, 2]
        )
        warp_steps = np.zeros((int(flat.max()) + 32) // 32, np.int64)
        np.maximum.at(warp_steps, flat // 32, work)
        block_steps = np.zeros((int(flat.max()) + tile) // tile, np.int64)
        np.maximum.at(block_steps, flat // tile, work)
        return dict(
            node_visits=int(work.sum()),
            distinct_warp_nodes=distinct_nodes,
            warp_node_reuse=float(work.sum() / max(1, distinct_nodes)),
            distinct_warp_bound_sectors=distinct_bound_sectors,
            internal_surface_area_sum=float(area[tree[:, 3] < 0].sum()),
            max_lane_visits=int(work.max()),
            warp_steps=int(warp_steps.sum()),
            block_steps=int(block_steps.sum()),
            block_step_p95=float(np.quantile(block_steps, 0.95)),
            active_lanes=int(np.count_nonzero(work)),
            raw_pairs=len(data["pairs"]),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--kind", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    result = analyze(args.snapshot, args.kind)
    print(json.dumps(result, indent=2))
    args.snapshot.with_suffix(".work.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
