"""Fused survivor/birth publication against the standalone frozen response.

Exercise immutable trial inputs, ordinary/analytic geometry, area-once semantics,
multiple worlds, and changing contact histories in the real dual-state pipeline.
An optional precompiled baseline library makes the response oracle independent
of the currently installed response implementation.
"""

# ruff: noqa: E402
import argparse
import sys
from pathlib import Path

sys.path[:0] = ["src", "tests/body"]
from vertex_lab.common import runtime as rt
import numpy as np
from vertex_lab.common.fields import Field
from check_rigid import box
from vertex_lab.aot.library import Library
from vertex_lab.common.launch import bind
from vertex_lab.aot.dispatch import argument_names
from vertex_lab.model.model import cloth
from vertex_lab.model.primitive import Primitive
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg


def check(library, analytic, area):
    model = cloth(5, size=0.06, height=0.5203, pinned=False, ground=False)
    model.contact.capacity = 1024
    model.contact.reference_area = 1e-4 if area else 0
    rigid = box("static")
    if analytic:
        rigid.primitives = [Primitive.sphere(0.02)]
    model = model.with_bodies([rigid])
    sim = Simulation([model.clone() for _ in range(8)], sweeps=3, cache_capacity=4096)
    install_dual_state_local_pcg(sim, 5, residual_forwarding=True)
    batch = sim.runtime_batches[0]
    dual, local, slots = batch.nonlocal_step, batch.compact_local, batch.contact_slots
    original = dual.refresh
    old_kernel = local.kernels["contact_response"]
    jobs = max((sim.worlds[0].n + 127) // 128, min((1024 + 127) // 128, 128 // 8))
    oracle = bind(
        library.resolve("contact.contact_slots.slot_response_program", (128, analytic)),
        scalars=(jobs,),
    )
    checked, births, survivors = 0, 0, 0
    pcg = local.pcg
    owners = (
        local.values["AllI"][0, local.layout[Field.vertex_body] :][: pcg.geometry_n]
        .cpu()
        .numpy()
    )

    def check_support():
        count = int(batch.storage["count"][0, 1])
        live = slots.tensors["rows"][0, :count].numpy().astype(np.int64)
        ids = slots.tensors["ids"].numpy()[0][:, live].T
        keys = slots.tensors["keys"][0].numpy()
        mr, mc = (pcg.arrays[k].numpy() for k in ("material_rows", "material_cols"))
        bits = np.zeros((pcg.nodes, pcg.arrays["bits"].shape[1]), np.uint32)
        sources = [[] for _ in range(pcg.geometry_n)]
        for row in range(pcg.nodes):
            peers = (
                mc[mr[row] : mr[row + 1]]
                if row < pcg.soft
                else range(pcg.soft, pcg.nodes)
            )
            for col in peers:
                if col != row or row >= pcg.soft:
                    bits[row, col // 32] |= np.uint32(1) << np.uint32(col % 32)
        for slot, corners in zip(live.tolist(), ids):
            nodes = set()
            for corner, vertex in enumerate(corners):
                if vertex >= 0:
                    sources[vertex].append(slot * 4 + corner)
                    body = owners[vertex]
                    nodes.update(
                        [vertex]
                        if body < 0
                        else [pcg.soft + 2 * body, pcg.soft + 2 * body + 1]
                    )
            for row in nodes:
                for col in nodes:
                    if row != col or row >= pcg.soft:
                        bits[row, col // 32] |= np.uint32(1) << np.uint32(col % 32)
        np.testing.assert_array_equal(bits, pcg.arrays["bits"].numpy().view(np.uint32))
        offsets = pcg.arrays["contact_offsets"].numpy()
        ends = pcg.arrays["contact_ends"].numpy()
        entries = pcg.current_contact_sources().numpy()
        for vertex, codes in enumerate(sources):
            expected = sorted(codes, key=lambda code: (*keys[:, code // 4], code % 4))
            assert entries[offsets[vertex] : ends[vertex]].tolist() == expected, (
                analytic,
                area,
                checked,
                vertex,
                int(pcg.arrays["contact_ends"][0].item()),
                entries[offsets[vertex] : ends[vertex]].tolist(),
                expected,
                slots.tensors["control"].cpu().tolist(),
            )

    def compare(first):
        nonlocal checked, births, survivors
        if not area:
            slots.response.fill_(float("nan"))
            slots.tensors["data"][:, 6:12].fill_(float("nan"))
        original(first)
        assert local.contact_response_ready
        check_support()
        assert "mask" not in slots.tensors
        force = slots.response.clone()
        inputs = slots.inputs.clone()
        # Keep the independent old-formula oracle usable without a production
        # compatibility representation. Only the test converts its input ABI.
        values = dict(local.values, color=0)
        values["ContactData"] = slots.tensors["data"].clone()
        # Old oracle requires a mask even for its single-color fixture.
        values["ColorMask"] = rt.ones(
            (1, slots.cap, batch.size), dtype=rt.uint32, device="cuda"
        )
        names = argument_names(oracle)
        if "SlotEpisode" in names:
            history = slots.tensors["state"]
            values["SlotState"] = np.asarray(
                history.numpy()[:, :, :4].transpose(0, 2, 1)
            )
            values["SlotEpisode"] = history[:, :, 7].contiguous()
            values["ContactData"][:, 3:6] = history.numpy()[:, :, 4:7].transpose(
                0, 2, 1
            )
        if not area:
            assert np.isnan(np.asarray(slots.tensors["data"][:, 6:12])).all()
            if "SlotEpisode" in names:
                data = values["ContactData"]
                for j, (a, b) in enumerate(
                    ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
                ):
                    data[:, 6 + j] = data.numpy()[:, 3 + a] * data.numpy()[:, 3 + b]
        # The current standalone consumer must also work with an empty mask.
        local._run("contact_response")
        for world in range(batch.size):
            count = int(batch.storage["count"][world, 1])
            active = slots.tensors["rows"][world, :count].numpy().astype(np.int64)
            if not area:
                np.testing.assert_allclose(
                    np.asarray(slots.inputs.numpy()[world, active, 8:17]),
                    np.asarray(inputs.numpy()[world, active, 8:17]),
                    rtol=2e-5,
                    atol=2e-5,
                )
        oracle(*(values[name] for name in names))
        dual.contact_area.apply()
        local.kernels["contact_response"] = old_kernel
        for w in range(batch.size):
            count = int(batch.storage["count"][w, 1])
            birth_count = int(slots.tensors["control"][w, 2])
            births += birth_count
            survivors += count - birth_count
            ids = slots.tensors["rows"][w, :count].numpy().astype(np.int64)
            if area:
                assert np.array_equal(
                    np.asarray(force.numpy()[w][:, ids].view(np.int32)),
                    np.asarray(slots.response.numpy()[w][:, ids].view(np.int32)),
                ), (analytic, area, checked, "response")
            else:
                assert np.isnan(np.asarray(force.numpy()[w][:, ids])).all(), (
                    "redundant response write"
                )
            assert np.array_equal(
                np.asarray(inputs.numpy()[w, ids].view(np.int32)),
                np.asarray(slots.inputs.numpy()[w, ids].view(np.int32)),
            ), (analytic, area, checked, "assembly inputs")
            checked += count
        if not area:
            slots.response.fill_(float("nan"))
            slots.tensors["data"][:, 6:12].fill_(float("nan"))

    dual.refresh = compare
    for _ in range(16):
        sim.step()
    assert checked > 0 and births > 0 and survivors > 0, (checked, births, survivors)
    assert not np.asarray(local.pcg.diagnostic).any()
    print(
        dict(
            analytic=analytic,
            area=area,
            worlds=8,
            checked=checked,
            births=births,
            survivors=survivors,
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument(
        "--baseline-artifacts", type=Path, default=Path("build/native/artifacts")
    )
    args = parser.parse_args()
    pass
    library = Library(args.baseline_artifacts)
    for analytic in (False, True):
        for area in (False, True):
            check(library, analytic, area)
