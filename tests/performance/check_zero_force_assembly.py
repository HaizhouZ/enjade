"""Contributing corners, zero-force payload isolation and response reactivation."""

# ruff: noqa: E402
import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

sys.path[:0] = ["src", "tests/body", "tests/performance"]
import numpy as np
from check_mixed_linesearch import simulation
from check_rigid import box

from enjade.solver.runtime import SolverSettings
from enjade.model.scene import cloth
from enjade.model.primitive import Primitive
from enjade.solver.runtime import Simulation, SimulationCfg


def check_assembly(assembly, samples):
    data, history = assembly.data, assembly.contact_history
    n, soft = data.geometry_n, data.soft
    starts_numeric = data.reserve.numpy()[3 * n : 4 * n]
    counts_numeric = history.numeric_counts.numpy()[0]
    numeric = assembly.local.births.numpy()[0]
    starts, ends = assembly.local.contact_offsets.numpy()[0], data.contact_ends.numpy()[0]
    sources = data.contact_sources.numpy()[0]
    inputs = assembly.contact_inputs.numpy()[0]
    kept = total = 0
    for vertex in range(soft):
        old = sources[starts[vertex] : ends[vertex]]
        wanted = [
            code for code in old
            if np.any(inputs[code // 4, 8:11] != 0)
            and inputs[code // 4, 4 + code % 4] != 0
        ]
        begin = starts_numeric[vertex]
        actual = numeric[begin : begin + counts_numeric[vertex + 1]]
        np.testing.assert_array_equal(actual, wanted)
        kept += len(wanted)
        total += len(old)
    samples.append((total, kept))


def response_transitions(solver, samples):
    """Same history: loaded -> zero force -> loaded, including old BSR cleanup."""
    assembly, history = solver.assembly, solver.contact.history
    data = assembly.data
    count = int(history.control[0, 1])
    live = history.rows[0, :count].numpy()
    original = assembly.contact_inputs.numpy()[0]
    ids = original[:, :4].copy().view(np.int32)
    weights = original[:, 4:8]
    selected = [
        slot for slot in live
        if np.any((ids[slot] >= 0) & (ids[slot] < data.soft) & (weights[slot] != 0))
    ]
    assert selected, "Expected at least one live soft contact"
    frozen = [history.keys, history.state, history.rows]
    before = [tensor.numpy() for tensor in frozen]
    results = []
    for loaded in (True, False, True):
        packed = original.copy()
        packed[selected, 8:11] = [0, 0, 1e-3] if loaded else 0
        packed[selected, 11:17] = [10, 0, 0, 10, 0, 10]
        assembly.contact_inputs[0].copy_(packed)
        queue = np.zeros(data.cap + 1, np.int32)
        counts = np.zeros(data.geometry_n + 1, np.int32)
        entries = []
        for slot in live:
            corners = (ids[slot] >= 0) & (ids[slot] < data.soft) & (weights[slot] != 0)
            if np.any(packed[slot, 8:11] != 0) and np.any(corners):
                entries.append(slot)
        queue[:len(entries)], queue[-1] = entries, len(entries)
        history.numeric_slots[0].copy_(queue)
        history.numeric_counts[0].copy_(counts)
        solver.pcg.initialize()
        assembly.prepare_bulk()
        if solver.body_transition is not None:
            solver.body_transition.call_bulk()
        if solver.body_transition is not None:
            solver.body_transition.initialize()
        assembly()
        check_assembly(assembly, samples)
        results.append(tuple(t.numpy() for t in (data.coefficients, data.inverse, data.rhs)))
        for tensor, saved in zip(frozen, before):
            np.testing.assert_array_equal(tensor.numpy(), saved)
        if not loaded:
            soft_calls = []
            if data.nt:
                soft_calls.append(assembly.call_factors)
            if data.tasks:
                soft_calls.append(assembly.call_material)
            if data.soft:
                soft_calls.append(lambda: assembly.call_contact(assembly.analytic_collision, assembly.initial_dt))
            for call in soft_calls:
                call()
            expected = [t.numpy() for t in (data.coefficients, data.inverse, data.rhs)]
            poison = packed.copy()
            poison[selected] = np.nan
            assembly.contact_inputs[0].copy_(poison)
            for call in soft_calls:
                call()
            for tensor, saved in zip((data.coefficients, data.inverse, data.rhs), expected):
                np.testing.assert_array_equal(tensor.numpy(), saved, err_msg="zero-force payload was read")
            assembly.contact_inputs[0].copy_(packed)
    assert any(not np.array_equal(a, b) for a, b in zip(results[0], results[1]))
    for a, b in zip(results[0], results[2]):
        np.testing.assert_array_equal(a, b)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = []
    for analytic, area in ((False, False), (True, False), (False, True), (True, True)):
        if not area:
            sim = simulation(analytic)
        else:
            model = cloth(5, height=0.022, pinned=False)
            body = box(center=(0, 0, 0), angular=(0.1, 0.2, 0))
            if analytic:
                body.primitives = [Primitive.sphere(0.02)]
            model = model.with_bodies([body])
            model.contact.capacity = 1024
            model.contact.reference_area = 1e-4
            sim = Simulation(
                model, cfg=SimulationCfg(dt=1 / 120, sweeps=3, solver=SolverSettings(linesearch=False))
            )
        solver = sim.solvers[0]
        assembly = solver.assembly
        samples = []
        original_call = type(assembly).__call__

        def tracked(instance):
            original_call(instance)
            if instance is assembly:
                check_assembly(assembly, samples)

        with patch.object(type(assembly), "__call__", tracked):
            for _ in range(12):
                sim.step()
                if int(solver.contact.history.control[0, 1]) and any(total > kept for total, kept in samples):
                    break
        assert samples
        assert any(total > kept for total, kept in samples)
        response_transitions(solver, samples)
        reports.append(dict(analytic=analytic, area=area, samples=samples))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(reports, indent=2))
    print(
        "PASS zero-force payload isolation, reactivation and exact contributing subset"
    )


if __name__ == "__main__":
    main()
