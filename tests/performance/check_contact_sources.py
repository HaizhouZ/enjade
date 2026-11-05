"""Direct BSR sources: births, retirement/reuse, unchanged epochs and exact order."""

# ruff: noqa: E402
import sys

import numpy as np


sys.path[:0] = ["src", "tests/body", "tests/performance"]
from check_rigid import make_scene

from vertex_lab.common.fields import Field


def main():
    sim = make_scene()
    assert not sim.worlds[0].model.joints, "Fixture assumes unconnected bodies"
    b = sim.solvers[0]
    assembly = b.assembly
    p = assembly.data
    local = assembly.local
    history = b.contact.history
    s = vars(history)
    owners = b.integration.integers[0].numpy()
    owners = owners[owners[Field.vertex_body]:][:p.geometry_n]
    nodes = p.bits.shape[0]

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
        assembly.call_retire()
        s["control"][0] = np.asarray([epoch, len(contacts), 0, int(dirty)])
        b.integration.status[0, 1] = len(contacts)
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
        assembly.vertex_degrees[0].copy_(np.asarray(np.r_[0, counts].astype(np.int32)))
        previous_starts = local.contact_offsets[0].clone()
        previous_capacity = p.reserve[: p.geometry_n].clone()
        previous_sources = p.contact_sources[0].clone()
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
        mr_host = assembly.material.rows.numpy()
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
        saved_material = assembly.material.columns.clone()
        saved_bits = p.bits.clone()

        for index, stage in enumerate(assembly.refresh):
            inspect = index in (0, 3)
            if inspect:
                for v, begin, end in poison:
                    assembly.material.columns[begin:end].fill_(v)
            stage()
            if inspect:
                for v, _, _ in poison:
                    assert np.array_equal(p.bits[v].numpy(), saved_bits[v].numpy()), (epoch, v)
                    assert p.degrees[v].item() >= 0
                assembly.material.columns.copy_(saved_material)
        for v in clean if epoch > 1 else []:
            assert int(local.contact_offsets[0][v]) == int(previous_starts[v])
            begin = int(previous_starts[v])
            end = int(p.contact_ends[0][v])
            assert np.array_equal(
                p.contact_sources[0][begin:end].numpy(),
                previous_sources[begin:end].numpy(),
            )
            for code in previous_sources[begin:end].numpy().tolist():
                assert int(s["order_rank"][0, code]) == int(previous_ranks[0, code])
        relocated_rows += int(
            (
                local.contact_offsets[0].numpy()[:-1] != previous_starts.numpy()[:-1]
            ).sum()
        )
        for v in range(p.geometry_n):
            if counts[v] and counts[v] <= int(previous_capacity[v]):
                assert int(local.contact_offsets[0][v]) == int(previous_starts[v]), (
                    epoch,
                    v,
                    "unnecessary relocation",
                )
        # Seed the same packed input used by numeric assembly for the live rows.
        slots = history.ids.numpy()[0].T.copy()
        weights = history.weights.numpy()[0].T.copy()
        packed = np.zeros((p.cap, 20), np.float32)
        packed[:, :4] = slots.view(np.float32)
        packed[:, 4:8] = weights
        b.contact.inputs[0].copy_(packed)
        history.numeric_slots.zero_()
        history.numeric_counts.zero_()
        if not dirty:
            symbolic = (p.rows.clone(), p.metadata.clone(), p.destinations.clone())
            degrees, bits = p.degrees.clone(), p.bits.clone()
            p.degrees.fill_(-999)
            p.bits.zero_()
        p.rhs.fill_(float("nan"))
        b.pcg.initialize()
        assembly()
        assert np.isfinite(p.rhs.numpy()).all(), "numeric work was skipped"
        if not dirty:
            for actual, expected in zip((p.rows, p.metadata, p.destinations), symbolic):
                np.testing.assert_array_equal(actual.numpy(), expected.numpy())
            p.degrees.copy_(degrees)
            p.bits.copy_(bits)
            reused_values = p.coefficients.clone()
            reused_inverse = p.inverse.clone()
            reused_rhs = p.rhs.clone()
            s["control"][0, 3] = 1
            p.degrees.copy_(~p.degrees.numpy())
            assembly()
            np.testing.assert_array_equal(p.coefficients.numpy(), reused_values.numpy())
            np.testing.assert_array_equal(p.inverse.numpy(), reused_inverse.numpy())
            np.testing.assert_array_equal(p.rhs.numpy(), reused_rhs.numpy())
            s["control"][0, 3] = 0
        assert p.diagnostic[0, 0].item() == 0
        a = {
            "contact_offsets": local.contact_offsets.numpy()[0],
            "contact_sources": p.contact_sources.numpy()[0],
            "rowptr": p.rows.numpy(),
            "columns": p.metadata.numpy()[:, 0],
        }

        def order(code):
            return (*contacts[code // 4][0], code % 4)

        expected = [[] for _ in range(p.geometry_n)]
        mr = assembly.material.rows.numpy()
        mc = assembly.material.columns.numpy()
        support = [
            set(mc[mr[v] : mr[v + 1]]) - {v}
            if v < p.soft
            else {p.soft + 2 * ((v - p.soft) // 2) + part for part in range(2)}
            for v in range(nodes)
        ]
        for slot, (_, ids) in contacts.items():
            targets = {node(u, part) for u in ids for part in range(2)} - {-1}
            for u in targets:
                support[u].update(targets - ({u} if u < p.soft else set()))
            for corner, v in enumerate(ids):
                if v < 0:
                    continue
                code = slot * 4 + corner
                expected[v].append(code)
        for v, codes in enumerate(expected):
            assert a["contact_sources"][
                a["contact_offsets"][v] : int(p.contact_ends[0][v])
            ].tolist() == sorted(codes, key=order), (epoch, v)
        for v in range(nodes):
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
