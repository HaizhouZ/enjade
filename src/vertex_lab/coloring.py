"""Deterministic topology coloring; numerical state and device buffers are external."""

import heapq
import time
import numpy as np


def conflict_graph(n, elements):
    neighbors = [set() for _ in range(n)]
    for rows in elements:
        for row in rows:
            vertices = set(int(v) for v in row if v >= 0)
            if any(v >= n for v in vertices):
                raise ValueError("Vertex outside graph")
            for v in vertices:
                neighbors[v].update(vertices - {v})
    return neighbors


def dsatur(neighbors):
    """Highest saturation, highest static degree, lowest vertex ID; no balancing."""
    started = time.perf_counter()
    n = len(neighbors)
    colors = np.full(n, -1, np.int32)
    used = [set() for _ in range(n)]
    heap = [(0, -len(adj), v) for v, adj in enumerate(neighbors)]
    heapq.heapify(heap)
    pushes, stale = n, 0
    while heap:
        saturation, _, v = heapq.heappop(heap)
        if colors[v] >= 0 or -saturation != len(used[v]):
            stale += 1
            continue
        color = 0
        while color in used[v]:
            color += 1
        colors[v] = color
        for u in sorted(neighbors[v]):
            if colors[u] < 0 and color not in used[u]:
                used[u].add(color)
                heapq.heappush(heap, (-len(used[u]), -len(neighbors[u]), u))
                pushes += 1
    validate_coloring(neighbors, colors)
    return colors, dict(
        seconds=time.perf_counter() - started, pushes=pushes, stale_pops=stale
    )


def validate_coloring(neighbors, colors):
    if len(colors) != len(neighbors) or np.any(colors < 0):
        raise ValueError("Coloring must cover every vertex")
    conflicts = sum(
        colors[v] == colors[u] for v, adj in enumerate(neighbors) for u in adj if u > v
    )
    if conflicts:
        raise ValueError(f"{conflicts} conflicting edges")


def balance_colors(neighbors, colors):
    """Legal single-vertex moves; strictly decrease sum of squared class sizes."""
    started = time.perf_counter()
    colors = np.asarray(colors, np.int32).copy()
    validate_coloring(neighbors, colors)
    counts = np.bincount(colors)
    passes = moves = 0
    while True:
        changed = 0
        for v, adjacent in enumerate(neighbors):
            forbidden = {colors[u] for u in adjacent}
            target = min(
                (c for c in range(len(counts)) if c not in forbidden),
                key=lambda c: (counts[c], c),
            )
            source = colors[v]
            if counts[source] > counts[target] + 1:
                colors[v] = target
                counts[source] -= 1
                counts[target] += 1
                changed += 1
        moves += changed
        passes += 1
        if not changed:
            break
    validate_coloring(neighbors, colors)
    return colors, dict(
        seconds=time.perf_counter() - started, passes=passes, moves=moves
    )
