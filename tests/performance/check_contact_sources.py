"""Direct BSR sources: births, retirement/reuse, unchanged epochs and exact order."""

# ruff: noqa: E402
import sys
import numpy as np

sys.path[:0] = ["src", "tests/body", "tests/performance"]
from check_rigid import make_scene
from vertex_lab.common.fields import Field


def main():
    sim = make_scene()
    b = sim.runtime_batches[0]
    p = b.compact_local.pcg
    s = b.contact_slots.tensors
    owners = p.local.values["AllI"][0].numpy()
    owners = owners[p.local.layout[Field.vertex_body] :][: p.geometry_n]

    def node(v, part):
        if v < 0:
            return -1
        return (
            (v if part == 0 else -1) if owners[v] < 0 else p.soft + 2 * owners[v] + part
        )

    previous = {}
    publication_cases = set()
    clean_rows_checked = 0
    relocated_rows = 0
    for epoch in range(1, 13):
        # Reuse slots immediately at different vertices, including same-vertex
        # reuse; mix repeated support IDs, soft/body and body/body coupling.
        contacts = (
            {}
            if epoch == 12
            else {
                k: (
                    (k + 100 * (epoch // 3 if k % 3 == 0 else 0), 5),
                    [
                        0 if epoch in (6, 7, 8) else k % (p.soft - 2),
                        (k + epoch // 3) % (p.soft - 2),
                        9 + k % 8,
                        17 + k % 16,
                    ],
                )
                for k in range(96 if epoch in (6, 7, 8) else 24)
                if (k + epoch // 2) % 5 != 0
            }
        )
        dirty = contacts != previous
        if dirty:
            old_rows = [[] for _ in range(p.geometry_n)]
            new_rows = [[] for _ in range(p.geometry_n)]
            birth_rows = [0] * p.geometry_n
            for slot, (_, ids) in previous.items():
                for corner, v in enumerate(ids):
                    if v >= 0:
                        old_rows[v].append(slot * 4 + corner)
            for slot, record in contacts.items():
                for corner, v in enumerate(record[1]):
                    if v >= 0:
                        new_rows[v].append(slot * 4 + corner)
                        birth_rows[v] += previous.get(slot) != record
            for old, new, births in zip(old_rows, new_rows, birth_rows):
                if births:
                    publication_cases.add("births")
                elif old and len(old) == len(new):
                    publication_cases.add("unchanged_row_in_dirty_epoch")
                elif old and new:
                    publication_cases.add("retire_only_nonempty")
                elif old:
                    publication_cases.add("retire_all")
        # Exercise the actual retire boundary before same-slot births overwrite ranks.
        s["control"][0] = np.asarray([epoch, len(previous), 0, 0])
        s["free_count"][0] = p.cap - len(previous)
        for row, (slot, record) in enumerate(previous.items()):
            s["previous"][0, row] = slot
            if contacts.get(slot) == record:
                s["seen"][0, slot] = epoch
        p.retire_contacts()
        s["control"][0] = np.asarray([epoch, len(contacts), 0, int(dirty)])
        b.storage["count"][0, 1] = len(contacts)
        for row, (slot, (key, ids)) in enumerate(reversed(list(contacts.items()))):
            s["rows"][0, row] = slot
            s["keys"][0, :, slot] = np.asarray(key)
            s["ids"][0, :, slot] = np.asarray(ids)
            s["seen"][0, slot] = epoch
            if previous.get(slot) != (key, ids):
                s["order_rank"][0, slot * 4 : slot * 4 + 4] = -1
        counts = np.bincount(
            [v for _, ids in contacts.values() for v in ids if v >= 0],
            minlength=p.geometry_n,
        )
        b.storage["degrees"][0].copy_(np.asarray(np.r_[0, counts].astype(np.int32)))
        previous_starts = p.arrays["contact_offsets"].clone()
        previous_capacity = p.arrays["reserve"][: p.geometry_n].clone()
        previous_sources = p.current_contact_sources().clone()
        previous_ranks = s["order_rank"].clone()
        # During a globally dirty refresh, clean soft rows must not reread
        # their material topology. Poison that input only across reset.
        affected = set()
        for slot in previous.keys() | contacts.keys():
            if previous.get(slot) != contacts.get(slot):
                for records in (previous, contacts):
                    if slot in records:
                        for vertex in records[slot][1]:
                            affected.update(node(vertex, part) for part in range(2))
        clean = [v for v in range(p.soft) if v not in affected]
        mr_host = p.arrays["material_rows"].numpy()
        poison = (
            [
                (v, int(mr_host[v]), int(mr_host[v + 1]))
                for v in clean
                if mr_host[v + 1] > mr_host[v]
            ]
            if dirty and epoch > 1
            else []
        )
        clean_rows_checked += len(poison)
        saved_material = p.arrays["material_cols"].clone()
        saved_bits = p.arrays["bits"].clone()
        native_refresh = p.assembly.live_contact_refresh

        def inspect_reset(*args):
            if args[2] in (0, 3):
                for v, begin, end in poison:
                    p.arrays["material_cols"][begin:end].fill_(v)
            code = native_refresh(*args)
            if args[2] in (0, 3):
                for v, _, _ in poison:
                    assert np.array_equal(
                        np.asarray(p.arrays["bits"][v]), np.asarray(saved_bits[v])
                    ), (epoch, v)
                    assert p.arrays["degrees"][v].item() >= 0
                p.arrays["material_cols"].copy_(saved_material)
            return code

        p.assembly.live_contact_refresh = inspect_reset
        try:
            p.refresh_contacts()
        finally:
            p.assembly.live_contact_refresh = native_refresh
        for v in clean if epoch > 1 else []:
            assert int(p.arrays["contact_offsets"][v]) == int(previous_starts[v])
            begin = int(previous_starts[v])
            end = int(p.arrays["contact_ends"][v])
            assert np.array_equal(
                np.asarray(p.current_contact_sources()[begin:end]),
                np.asarray(previous_sources[begin:end]),
            )
            for code in previous_sources[begin:end].cpu().tolist():
                assert int(s["order_rank"][0, code]) == int(previous_ranks[0, code])
        relocated_rows += int(
            (
                p.arrays["contact_offsets"].numpy()[:-1] != previous_starts.numpy()[:-1]
            ).sum()
        )
        for v in range(p.geometry_n):
            if counts[v] and counts[v] <= int(previous_capacity[v]):
                assert int(p.arrays["contact_offsets"][v]) == int(previous_starts[v]), (
                    epoch,
                    v,
                    "unnecessary relocation",
                )
        from check_bsr_only import seed_contact_inputs

        seed_contact_inputs(p)
        symbolic_names = ("rowptr", "columns", "refs", "destinations")
        if not dirty:
            symbolic = {k: p.arrays[k].clone() for k in symbolic_names}
            degrees, bits = p.arrays["degrees"].clone(), p.arrays["bits"].clone()
            # A clean iteration must not consume/rebuild these structure inputs.
            p.arrays["degrees"].fill_(-999)
            p.arrays["bits"].zero_()
        p.arrays["rhs"].fill_(float("nan"))
        p.local.contact_response_ready = True
        p.initialize()
        assert np.isfinite(np.asarray(p.arrays["rhs"])).all(), (
            "numeric work was skipped"
        )
        if not dirty:
            for k in symbolic_names:
                assert np.array_equal(
                    np.asarray(p.arrays[k]), np.asarray(symbolic[k])
                ), (epoch, k)
            p.arrays["degrees"].copy_(degrees)
            p.arrays["bits"].copy_(bits)
            from check_bsr_only import matrix

            reused_matrix, reused_inverse, _ = matrix(p)
            reused_rhs = p.arrays["rhs"].clone()
            # Rebuilding the same graph is an independent oracle for reuse.
            s["control"][0, 3] = 1
            p.arrays["degrees"].copy_(~p.arrays["degrees"].numpy())
            p.local.contact_response_ready = True
            p.initialize()
            rebuilt_matrix, rebuilt_inverse, _ = matrix(p)
            np.testing.assert_array_equal(reused_matrix, rebuilt_matrix)
            np.testing.assert_array_equal(reused_inverse, rebuilt_inverse)
            assert np.array_equal(np.asarray(p.arrays["rhs"]), np.asarray(reused_rhs))
            s["control"][0, 3] = 0
        assert p.diagnostic[0, 0].item() == 0
        a = {
            k: p.arrays[k].numpy()
            for k in ["contact_offsets", "contact_sources", "rowptr", "columns"]
        }

        a["contact_sources"] = p.current_contact_sources().numpy()

        def order(code):
            return (*contacts[code // 4][0], code % 4)

        expected = [[] for _ in range(p.geometry_n)]
        mr = p.arrays["material_rows"].numpy()
        mc = p.arrays["material_cols"].numpy()
        support = [
            set(mc[mr[v] : mr[v + 1]]) - {v}
            if v < p.soft
            else set(range(p.soft, p.nodes))
            for v in range(p.nodes)
        ]
        for slot, (_, ids) in contacts.items():
            nodes = {node(u, part) for u in ids for part in range(2)} - {-1}
            for u in nodes:
                support[u].update(nodes - ({u} if u < p.soft else set()))
            for corner, v in enumerate(ids):
                if v < 0:
                    continue
                code = slot * 4 + corner
                expected[v].append(code)
        for v, codes in enumerate(expected):
            assert a["contact_sources"][
                a["contact_offsets"][v] : int(p.arrays["contact_ends"][v])
            ].tolist() == sorted(codes, key=order), (epoch, v)
        for v in range(p.nodes):
            assert a["columns"][
                a["rowptr"][4 * v] : a["rowptr"][4 * v + 1]
            ].tolist() == sorted(support[v]), (epoch, v)
        previous = contacts
    assert relocated_rows > 0, "Fixture did not exercise interval growth"
    assert clean_rows_checked > 0, (
        "Fixture did not exercise clean rows in dirty refreshes"
    )
    assert publication_cases == {
        "births",
        "unchanged_row_in_dirty_epoch",
        "retire_only_nonempty",
        "retire_all",
    }, publication_cases
    print(
        "PASS: 12 epochs, exact corner order and direct BSR support, slot reuse, clean reuse, empty retirement"
    )


if __name__ == "__main__":
    main()
