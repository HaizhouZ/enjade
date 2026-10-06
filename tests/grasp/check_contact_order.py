"""Incremental CSR must match full identity sorting across changing slot sets."""

# ruff: noqa: E402
import sys
import numpy as np
import torch

sys.path.insert(0, "src")
from vertex_lab.fields import Field
from vertex_lab.tile_contact_order import make_contact_order
from vertex_lab.tile_nonlocal_refresh import (
    make_refresh_tiles,
    make_refresh_scan,
    make_refresh_scatter,
)


def check(worlds, cap=512):
    n = 273  # Includes a prefix-tile boundary and empty vertices.
    layout = [0] * 55
    layout[Field.contact_offsets] = 64
    layout[Field.contact_inc] = 64 + n + 1
    layout[Field.dat_mask] = layout[Field.contact_inc] + 4 * cap
    layout[Field.dat_vertices] = layout[Field.dat_mask] + n
    ni = layout[Field.dat_vertices] + n
    layout = tuple(layout)
    blocks = (n + 256) // 256
    shapes = dict(
        integers=(worlds, ni),
        keys=(worlds, 3, cap),
        ids=(worlds, 4, cap),
        control=(worlds, 4),
        counts=(worlds, 3),
        rows=(worlds, cap),
        table=(worlds, 2 * cap),
        table_entries=(worlds, cap + 1),
        degrees=(worlds, n + 1),
        cursor=(worlds, n),
        totals=(worlds, blocks),
        bases=(worlds, blocks),
        planes=(worlds,),
        old_offsets=(worlds, 2, n + 1),
        rank=(worlds, 4 * cap),
        work=(worlds, 8 * cap),
    )
    t = {k: torch.zeros(s, dtype=torch.int32, device="cuda") for k, s in shapes.items()}
    t["rank"].fill_(-1)
    t["table"].fill_(cap)
    previous = torch.zeros((1, 4 * cap, 2, worlds), device="cuda")
    tiles = make_refresh_tiles(cap, n, ni, 256, worlds, layout)
    scan = make_refresh_scan(cap, n, ni, 256, worlds)
    scatter = make_refresh_scatter(cap, layout, n, ni, 128, worlds)
    order = make_contact_order(worlds, n, ni, cap, layout)

    def publish():
        tiles(
            t["integers"].flatten(),
            t["degrees"].flatten(),
            t["totals"],
            t["table"],
            t["control"],
            t["old_offsets"],
            t["work"],
            t["table_entries"],
        )
        scan(
            t["integers"].flatten(),
            t["counts"].flatten(),
            t["totals"],
            t["bases"],
            t["planes"],
            t["control"],
            t["table_entries"],
        )
        scatter(
            t["integers"],
            t["counts"],
            t["keys"],
            t["ids"],
            t["control"],
            t["rows"],
            t["table"],
            t["degrees"],
            t["cursor"],
            previous,
            t["bases"],
            t["planes"],
            t["rank"],
            t["work"],
            t["table_entries"],
        )
        order(
            t["integers"],
            t["keys"],
            t["control"],
            t["old_offsets"],
            t["rank"],
            t["work"],
            t["cursor"],
        )

    publish()  # Compile before capture, with an empty set.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        publish()
    rng = np.random.default_rng(71)
    live = [set() for _ in range(worlds)]
    keys = np.zeros((worlds, 3, cap), np.int32)
    ids = np.full((worlds, 4, cap), -1, np.int32)
    for cycle in range(6):
        wanted = []
        for w in range(worlds):
            if cycle == 0:
                active = set(range(400))
            elif cycle == 1:
                active = (live[w] - set(range(w % 5, 400, 5))) | set(range(400, 500))
            elif cycle == 2:
                active = live[w] if w % 2 else set(range(480))
            elif cycle == 3:
                active = set()
            else:
                active = set(range(cap))
            wanted.append(active)
        degrees = np.zeros(shapes["degrees"], np.int32)
        rows = np.full(shapes["rows"], -1, np.int32)
        ranks = t["rank"].cpu().numpy()
        control = np.zeros(shapes["control"], np.int32)
        expected = []
        for w, active in enumerate(wanted):
            born = active - live[w]
            control[w, 3] = int(active != live[w])
            for slot in born:
                keys[w, :, slot] = (
                    slot % 2,
                    cycle * 100000000 + slot * 100003,
                    999999937 - slot,
                )
                # High degree plus sparse/empty vertices; corners may share a vertex.
                ids[w, :, slot] = (2, rng.integers(3, n), rng.integers(3, n), -1)
                if slot % 7 == 0:
                    ids[w, 2, slot] = 2
                ranks[w, 4 * slot : 4 * slot + 4] = -1
            shuffled = np.array(sorted(active), np.int32)
            rng.shuffle(shuffled)
            rows[w, : len(active)] = shuffled
            adj = [[] for _ in range(n)]
            for slot in active:
                for h, v in enumerate(ids[w, :, slot]):
                    if v >= 0:
                        adj[v].append(4 * slot + h)
                        degrees[w, v + 1] += 1
            for entries in adj:
                entries.sort(key=lambda e: (*keys[w, :, e // 4], e % 4))
            expected.append(adj)
        for name, data in [
            ("keys", keys),
            ("ids", ids),
            ("rows", rows),
            ("rank", ranks),
            ("degrees", degrees),
            ("control", control),
        ]:
            t[name].copy_(torch.from_numpy(data).cuda())
        t["cursor"].zero_()
        t["counts"].zero_()
        t["counts"][:, 1].copy_(torch.tensor([len(a) for a in wanted], device="cuda"))
        previous.fill_(37)
        # Native prediction owns this packed CSR temporarily between sweeps.
        # Persistent ordering must survive unrelated prediction contents.
        t["integers"][:, 64 : 64 + n + 1].fill_(0)
        start = layout[Field.contact_inc]
        t["integers"][:, start : start + 4 * cap].fill_(-73)
        saved = {k: v.clone() for k, v in t.items()}
        for repeat in range(3):
            for k, value in saved.items():
                t[k].copy_(value)
            previous.fill_(37)
            graph.replay()
            actual = t["integers"].cpu().numpy()
            actual_rank = t["rank"].cpu().numpy()
            table = t["table"].cpu().numpy()
            occupied = t["table_entries"].cpu().numpy()
            coefficients = previous.cpu().numpy()
            for w, adj in enumerate(expected):
                locations = np.flatnonzero(table[w] < cap)
                np.testing.assert_array_equal(
                    np.sort(occupied[w, : occupied[w, cap]]), locations
                )
                assert set(table[w, locations]) == wanted[w]
                assert len(locations) == len(wanted[w])
                # Lookup must survive clustered keys, retirement, empty sets,
                # full capacity and reuse of retired slot IDs in the same step.
                for slot in wanted[w]:
                    kind, left, right = map(int, keys[w, :, slot])
                    location = (
                        kind * 73856093 ^ left * 19349663 ^ right * 83492791
                    ) & (2 * cap - 1)
                    for _ in range(2 * cap):
                        found = table[w, location]
                        assert found < cap
                        if found == slot:
                            break
                        location = (location + 1) & (2 * cap - 1)
                    else:
                        raise AssertionError("Live slot missing from lookup table")
                offsets = np.concatenate(([0], np.cumsum([len(a) for a in adj])))
                entries = np.array([e for a in adj for e in a], np.int32)
                np.testing.assert_array_equal(actual[w, 64 : 64 + n + 1], offsets)
                start = layout[Field.contact_inc]
                np.testing.assert_array_equal(
                    actual[w, start : start + len(entries)], entries
                )
                np.testing.assert_array_equal(
                    actual_rank[w, entries], np.arange(len(entries))
                )
                assert np.all(coefficients[0, : len(entries), :, w] == 0)
        live = wanted
    print(
        f"PASS incremental contact CSR: {worlds} worlds, capacity {cap}, 6 transitions, 3 graph replays each"
    )


if __name__ == "__main__":
    for worlds in (1, 8):
        check(worlds)

    check(1, cap=2048)
