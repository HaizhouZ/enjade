"""Static, local-owned neighbor patches for the single-color PCG traversal."""

from collections import defaultdict

import numpy as np

from .compact_static_plan import StaticGroup


def build_local_patches(group, sentinel):
    """Regroup centers, retaining every vertex's ordered incidence sequence.

    Only material corner IDs become patch-local. Element, geometry and material
    IDs keep their original identities; Jobs still publishes global vertex IDs.
    """
    records, halos = {}, {}
    classes, sharing = defaultdict(set), defaultdict(set)
    source = group.arrays["Generic"]
    if source.shape[0] != 1:
        raise ValueError("Local PCG patches require a single color")
    for block, owned in enumerate(group.arrays["Jobs"][0]):
        for lane, vertex in enumerate(owned):
            vertex = int(vertex)
            if vertex < 0:
                continue
            rows = source[0, block, :, lane]
            rows = rows[rows[:, 0] != sentinel].copy()
            halo = {vertex}
            for row in rows:
                halo.update(map(int, row[5 : 8 if row[0] == 0 else 9]))
            records[vertex], halos[vertex] = rows, halo
            classes[tuple((int(row[0]), int(row[2])) for row in rows)].add(vertex)
            for node in halo:
                sharing[node].add(vertex)

    patches = []
    for _, members in sorted(classes.items()):
        remaining = members.copy()
        while remaining:
            patch, neighbors, candidates = [], set(), set()
            while remaining and len(patch) < 8:
                options = candidates & remaining
                vertex = (
                    min(
                        options,
                        key=lambda v: (
                            len(halos[v] - neighbors),
                            -len(halos[v] & neighbors),
                            v,
                        ),
                    )
                    if options
                    else min(remaining)
                )
                remaining.remove(vertex)
                patch.append(vertex)
                neighbors.update(halos[vertex])
                for node in halos[vertex]:
                    candidates.update(sharing[node])
            patches.append((patch, sorted(neighbors)))

    blocks = max(1, (len(patches) + 1) // 2)
    capacity = max(1, max((len(nodes) for _, nodes in patches), default=0))
    jobs = np.full((1, blocks, 16), -1, np.int32)
    generic = np.full((1, blocks, group.steps, 16, 9), sentinel, source.dtype)
    steps = np.zeros((1, blocks, 2), np.int32)
    vertices = np.full((1, blocks, 2, capacity), -1, np.int32)
    counts = np.zeros((1, blocks, 2), np.int32)
    seen = []
    for index, (patch, nodes) in enumerate(patches):
        block, sub = divmod(index, 2)
        mapping = {v: i for i, v in enumerate(nodes)}
        vertices[0, block, sub, : len(nodes)] = nodes
        counts[0, block, sub] = len(nodes)
        for lane, vertex in enumerate(patch):
            seen.append(vertex)
            target_lane = sub * 8 + lane
            jobs[0, block, target_lane] = vertex
            rows = records[vertex].copy()
            for row in rows:
                width = 3 if row[0] == 0 else 4
                original = row[5 : 5 + width].copy()
                row[5 : 5 + width] = [mapping[int(v)] for v in original]
                if not np.array_equal(np.asarray(nodes)[row[5 : 5 + width]], original):
                    raise AssertionError("Patch corner identities changed")
            generic[0, block, : len(rows), target_lane] = rows
            steps[0, block, sub] = max(steps[0, block, sub], len(rows))
    if sorted(seen) != sorted(records) or len(seen) != len(set(seen)):
        raise AssertionError("Patch plan must cover each vertex exactly once")
    return StaticGroup(
        dict(
            Jobs=jobs,
            Generic=generic,
            BlockSteps=steps,
            PatchVertices=vertices,
            PatchCounts=counts,
        ),
        group.steps,
        blocks,
        (blocks,),
        group.material_kinds,
    )
