"""Independent exhaustive broad-phase oracle for the precompiled BVH query."""

import numpy as np
import torch
from vertex_lab.common.fields import Field


def check_queries(
    library,
    *,
    capacity=4096,
    scrambled=False,
    conservative=False,
    native=False,
    expanded=False,
    reference=None,
):
    rng = np.random.default_rng(127)
    checked = []
    cases = (
        (1, 1, False),
        (2, 3, False),
        (3, 3, True),
        (4, 7, False),
        (8, 17, True),
        (16, 7, True),
    )
    for worlds, leaves, curved in cases:
        n, cap = 3 * leaves + 4, capacity
        ni = 64 + leaves * 7 + n
        q = rng.uniform(-0.1, 0.1, (worlds, n, 3)).astype(np.float32)
        delta = rng.uniform(-0.03, 0.03, (worlds, n, 4 if curved else 3)).astype(
            np.float32
        )
        if curved:
            delta[:, :, 3] = abs(delta[:, :, 3])
        if native:
            delta.fill(0)
        triangles = np.arange(3 * leaves).reshape(-1, 3)
        edges = triangles[:, :2]
        integer = np.zeros((worlds, ni), np.int32)
        integer[:, Field.surface_tri_indices] = 64
        integer[:, 64 : 64 + 3 * leaves] = triangles.reshape(-1)
        integer[:, Field.surface_edge_indices] = 64 + 3 * leaves
        integer[:, 64 + 3 * leaves : 64 + 7 * leaves] = np.column_stack(
            (edges, edges)
        ).reshape(-1)
        integer[:, Field.collision_vertex_count] = n
        integer[:, Field.collision_vertices] = 64 + 7 * leaves
        integer[:, 64 + 7 * leaves :] = np.arange(n)
        nodes = []
        primitive_order = rng.permutation(leaves) if scrambled else np.arange(leaves)

        def visit(lo, hi):
            index = len(nodes)
            nodes.append([-1, -1, -1, -1])
            if hi - lo == 1:
                nodes[index][3] = int(primitive_order[lo])
            else:
                mid = int(rng.integers(lo + 1, hi)) if scrambled else (lo + hi) // 2
                nodes[index][0] = visit(lo, mid)
                nodes[index][1] = visit(mid, hi)
            nodes[index][2] = len(nodes)
            return index

        visit(0, leaves)
        tree = np.asarray(nodes, np.int32)
        nn = len(tree)
        dirty = rng.integers(0, 2, (worlds, n), dtype=np.int32)
        control = np.ones((worlds, 6), np.int32)
        if worlds > 1:
            control[-1, 0] = 0
        for kind in (0, 1):
            primitives = triangles if kind == 0 else edges
            lo = np.minimum(q, q + delta[:, :, :3])
            hi = np.maximum(q, q + delta[:, :, :3])
            if curved:
                lo -= delta[:, :, 3:]
                hi += delta[:, :, 3:]
            boxes = np.zeros((worlds, nn, 2, 3), np.float32)
            node_dirty = np.zeros((worlds, nn), np.int32)
            for node in range(nn - 1, -1, -1):
                a, b, _, leaf = tree[node]
                if leaf >= 0:
                    ids = primitives[leaf]
                    boxes[:, node, 0] = lo[:, ids].min(axis=1)
                    boxes[:, node, 1] = hi[:, ids].max(axis=1)
                    if expanded:
                        boxes[:, node, 0] -= rng.uniform(0, 0.3, (worlds, 3))
                        boxes[:, node, 1] += rng.uniform(0, 0.3, (worlds, 3))
                    node_dirty[:, node] = dirty[:, ids].max(axis=1)
                else:
                    boxes[:, node, 0] = np.minimum(boxes[:, a, 0], boxes[:, b, 0])
                    boxes[:, node, 1] = np.maximum(boxes[:, a, 1], boxes[:, b, 1])
                    node_dirty[:, node] = np.maximum(node_dirty[:, a], node_dirty[:, b])
            expected = [[] for _ in range(worlds)]
            jobs = n if kind == 0 else leaves
            for w in range(worlds):
                if not control[w, 0]:
                    continue
                for left in range(jobs):
                    ids = np.array([left]) if kind == 0 else edges[left]
                    lower, upper = lo[w, ids].min(0), hi[w, ids].max(0)
                    for node, (_, _, _, right) in enumerate(tree):
                        if right < 0 or np.intersect1d(ids, primitives[right]).size:
                            continue
                        if not (dirty[w, ids].max() or node_dirty[w, node]):
                            continue
                        if np.all(lower <= boxes[w, node, 1] + 0.001001) and np.all(
                            upper >= boxes[w, node, 0] - 0.001001
                        ):
                            expected[w].append((left, right))

            def device(x):
                return torch.as_tensor(x.copy(), device="cuda")

            def zeros(shape, dtype=torch.int32):
                return torch.zeros(shape, dtype=dtype, device="cuda")

            counts, rows, sizes = (
                zeros((worlds, 3)),
                zeros((worlds, cap, 2)),
                zeros((worlds,)),
            )
            settings = zeros((worlds, 14), torch.float32)
            settings[:, 1] = 0.001
            kernel = (
                library.resolve(
                    "contact.tile_search_cache.group_query_program", (kind, False, 128)
                )
                if native
                else library[f"query_{kind}_{int(curved)}"]
            )
            extra = ()
            if "QueryPlan" in kernel.argument_names:
                from vertex_lab.contact.morton import morton_order
                from vertex_lab.contact.retained_dat.query_plan import build_query_plan

                plans = [
                    build_query_plan(
                        tree,
                        morton_order(q[w] if kind == 0 else q[w, edges].mean(axis=1)),
                        8 if kind == 0 else 2,
                        symmetric=kind == 1,
                    )
                    for w in range(worlds)
                ]
                extra = (device(np.stack(plans)),)
            if "QueryIds" in kernel.argument_names:
                from vertex_lab.contact.morton import morton_order
                from vertex_lab.contact.retained_dat.query_plan import build_query_plan

                ids = [
                    morton_order(q[w] if kind == 0 else q[w, edges].mean(axis=1))
                    for w in range(worlds)
                ]
                if kind == 1:
                    ids = [
                        build_query_plan(tree, order, 1, symmetric=True)[
                            :jobs
                        ].T.reshape(-1)
                        for order in ids
                    ]
                extra = (device(np.stack(ids)),)
            motion_args = (
                ()
                if native
                else (zeros((worlds, n), torch.float32), settings, device(delta))
            )
            base_args = (
                device(integer),
                zeros((worlds, 3 * n), torch.float32),
                device(q),
                device(q),
                counts,
                zeros((worlds, cap, 2)),
                settings,
                device(np.tile(tree, (worlds, 1, 1))),
                device(boxes),
                zeros((worlds, cap, 4)),
                zeros((worlds, cap, 4), torch.float32),
                device(dirty),
                device(node_dirty),
                device(control),
                0.0,
                0,
                rows,
                sizes,
            )
            kernel(*base_args, *motion_args, jobs, 0, *extra)
            directed_expected = expected
            if kind == 1:
                expected = [[] for _ in range(worlds)]
                leaf_nodes = np.flatnonzero(tree[:, 3] >= 0)
                for w in range(worlds):
                    if not control[w, 0]:
                        continue
                    for li, left_node in enumerate(leaf_nodes):
                        left = tree[left_node, 3]
                        for right_node in leaf_nodes[li + 1 :]:
                            right = tree[right_node, 3]
                            if np.intersect1d(edges[left], edges[right]).size:
                                continue
                            if not (
                                node_dirty[w, left_node] or node_dirty[w, right_node]
                            ):
                                continue
                            if np.all(
                                boxes[w, left_node, 0]
                                <= boxes[w, right_node, 1] + 0.001001
                            ) and np.all(
                                boxes[w, left_node, 1]
                                >= boxes[w, right_node, 0] - 0.001001
                            ):
                                expected[w].append((int(left_node), int(right_node)))
                # Decode scratch with independent original directional predicates.
                # This checks cached-box asymmetry without changing the oracle.
                for w in range(worlds):
                    if len(expected[w]) <= cap:
                        decoded = []
                        for na, nb in rows[w, : int(sizes[w].item())].cpu().tolist():
                            for source, target in ((na, nb), (nb, na)):
                                left, right = tree[source, 3], tree[target, 3]
                                lower, upper = (
                                    lo[w, edges[left]].min(0),
                                    hi[w, edges[left]].max(0),
                                )
                                if (
                                    (
                                        dirty[w, edges[left]].max()
                                        or node_dirty[w, target]
                                    )
                                    and np.all(lower <= boxes[w, target, 1] + 0.001001)
                                    and np.all(upper >= boxes[w, target, 0] - 0.001001)
                                ):
                                    decoded.append((int(left), int(right)))
                        assert sorted(decoded) == sorted(directed_expected[w]), (
                            worlds,
                            w,
                            decoded,
                            directed_expected[w],
                        )
            status = counts[:, 2].cpu().tolist()
            for w, count in enumerate(sizes.cpu().tolist()):
                if conservative:
                    assert count >= len(expected[w]), (worlds, kind, w, count)
                else:
                    assert count == len(expected[w]), (worlds, kind, w, count)
                assert status[w] == (5 if count > cap else 0), status
                actual = sorted(map(tuple, rows[w, : min(count, cap)].cpu().tolist()))
                if count > cap:
                    # Reservation order is unspecified, but stored rows must be
                    # distinct valid pairs; overflow must never be hidden.
                    assert len(actual) == len(set(actual)) == cap
                    if not conservative:
                        assert set(actual).issubset(expected[w])
                elif conservative:
                    assert len(actual) == len(set(actual))
                    assert set(expected[w]).issubset(actual), (worlds, kind, w)
                else:
                    assert actual == sorted(expected[w]), (
                        worlds,
                        kind,
                        w,
                        actual,
                        expected[w],
                    )
            if reference is not None and cap >= 4096:
                # Compare the actual GPU filter's published identities AND normal
                # bit patterns against the previous executable, not a CPU decoder.
                output_cache = []
                for lib in (reference, library):
                    raw = zeros((worlds, cap, 4))
                    group_rows = zeros((worlds, cap, 2))
                    group_counts = zeros((worlds, 2 * leaves))
                    state = list(base_args)
                    state[4] = zeros((worlds, 3))
                    state[9] = raw
                    state[13] = device(control)
                    state[13][:, 1].zero_()
                    if lib is reference:
                        expected_rows = np.zeros((worlds, cap, 2), np.int32)
                        for w, pairs in enumerate(directed_expected):
                            expected_rows[w, : len(pairs)] = np.asarray(
                                pairs, np.int32
                            ).reshape(-1, 2)
                        state[16] = device(expected_rows)
                        state[17] = device(
                            np.array([len(x) for x in directed_expected], np.int32)
                        )
                    operation = (
                        "contact.tile_search_cache."
                        if native
                        else "contact.retained_dat.tile_search_cache."
                    ) + "group_pair_filter_program"
                    filt = lib.resolve(
                        operation, (kind, 128) if native else (kind, 128, True)
                    )
                    inputs = (*state, group_rows, group_counts)
                    if not native:
                        inputs += (zeros((worlds, n), torch.float32), settings)
                    inputs += (1, leaves)
                    if "SearchDelta" in filt.argument_names:
                        inputs += (device(delta),)
                    if "tight_leaves" in filt.argument_names:
                        inputs += (0,)
                    filt(*inputs)
                    values = []
                    for w, count in enumerate(state[13][:, 1].cpu().tolist()):
                        assert count <= cap
                        value = np.column_stack(
                            (
                                group_rows[w, :count, 0].cpu().numpy(),
                                raw[w, :count].cpu().numpy(),
                            )
                        )
                        values.append(value[np.lexsort((value[:, 4], value[:, 0]))])
                    assert not state[4][:, 2].any().item()
                    output_cache.append(values)
                for old, current in zip(*output_cache):
                    np.testing.assert_array_equal(
                        old,
                        current,
                        err_msg=f"filter kind={kind} worlds={worlds} expanded={expanded}",
                    )
            checked.append(
                dict(
                    query_worlds=worlds,
                    leaves=leaves,
                    kind=kind,
                    curved=curved,
                    capacity=cap,
                )
            )
    return checked
