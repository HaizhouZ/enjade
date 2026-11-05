from dataclasses import dataclass
from typing import Any

# ruff: noqa: E741
"""Change-driven DAT must equal the independent directed-FP32 finite-pass oracle."""

import json
from pathlib import Path

import numpy as np

from tests.motosim.dat_fixture import propagation
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field


@dataclass
class InvalidSimulation:
    graph: Any
    time: Any


def fixture(vertices, edges, worlds=2):
    capacity = max(1, len(edges))
    header = np.zeros((worlds, 256 + vertices + 5 * capacity), np.int32)
    header[:, Field.vertex_count] = vertices
    header[:, Field.vertex_body] = 256
    header[:, 256 : 256 + vertices] = -1
    header[:, Field.dat_candidates] = 256 + vertices
    header[:, Field.candidate_count] = len(edges)
    coefficients = np.zeros((worlds, capacity, 8), np.float32)
    for row, (a, b, gap, ca, cb) in enumerate(edges):
        header[:, 256 + vertices + 5 * row : 256 + vertices + 5 * row + 5] = [
            0,
            a,
            b,
            b,
            b,
        ]
        coefficients[:, row, :3] = gap
        coefficients[:, row, 4:] = [ca, cb, cb, cb]
    caps = np.ones((worlds, vertices), np.float32)
    if worlds > 1:
        caps[1, ::7] = 0.3
    arrays = dict(
        I=header,
        F=np.full((worlds, 1), 0.9, np.float32),
        Coefficients=coefficients,
        Previous=np.zeros_like(caps),
        Next=caps.copy(),
        Caps=caps,
        Active=np.tile(np.arange(capacity, dtype=np.int32), (worlds, 1)),
        ActiveCount=np.full(worlds, len(edges), np.int32),
        Factors=np.zeros_like(caps),
        BodyFactors=np.zeros((worlds, 1), np.float32),
        Count=np.tile([len(edges), 0, 0], (worlds, 1)).astype(np.int32),
        D=np.zeros((worlds, vertices, 3), np.float32),
        Curve=np.zeros((worlds, 1, 5), np.float32),
        Geometry=np.zeros((worlds, capacity, 10), np.float32),
    )
    values = {}
    for name, array in arrays.items():
        tensor = gpu.empty(array.shape, dtype=str(array.dtype))
        tensor.copy_(array)
        values[name] = tensor
    values.update(AllI=values["I"], AllF=values["F"], Status=values["Count"], jobs=8)
    return values


def oracle(values, passes):
    """Offline synchronous mapping with explicit directed FP32 arithmetic."""
    header, coeff, caps, scalars, active, counts = (
        values[k].numpy()
        for k in ("I", "Coefficients", "Caps", "F", "Active", "ActiveCount")
    )
    vertices = values["Factors"].shape[1]
    result = np.zeros_like(caps)

    def rounded(value, upward=False):
        nearest = np.float32(value)
        if (upward and float(nearest) < value) or (
            not upward and float(nearest) > value
        ):
            nearest = np.nextafter(nearest, np.float32(np.inf if upward else -np.inf))
        return float(nearest)

    for _ in range(passes):
        prior, result = result, caps.copy()
        for w, I in enumerate(header):
            for e in active[w, : counts[w]]:
                kind, *ids = I[
                    I[Field.dat_candidates] + 5 * e : I[Field.dat_candidates]
                    + 5 * e
                    + 5
                ]
                owners = []
                for v in ids:
                    owner = I[I[Field.dat_group] + v] if I[Field.dat_group] else v
                    if caps.shape[1] > vertices and I[I[Field.vertex_body] + v] >= 0:
                        owner = vertices + I[I[Field.vertex_body] + v]
                    owners.append(owner)
                if I[Field.rigid_dat_disabled] and any(
                    v >= I[Field.vertex_count] for v in owners
                ):
                    continue
                c = coeff[w, e, 4:].astype(float)
                for h in range(3 if kind == 0 else 4):
                    a, b = (0, h + 1) if kind == 0 else (h // 2, 2 + h % 2)
                    closing = rounded(max(-c[a], 0) + max(-c[b], 0), upward=True)
                    if closing == 0:
                        continue
                    budget = rounded(
                        float(scalars[w, I[Field.dat_gamma]]) * float(coeff[w, e, h])
                    )
                    budget = rounded(max(c[a], 0) * float(prior[w, owners[a]]) + budget)
                    budget = rounded(max(c[b], 0) * float(prior[w, owners[b]]) + budget)
                    bound = max(0, rounded(budget / closing)) if budget < closing else 1
                    for j in (a, b):
                        if c[j] < 0:
                            result[w, owners[j]] = min(result[w, owners[j]], bound)
    return result


def check(name, vertices, edges, worlds=2):
    values = fixture(vertices, edges, worlds)
    values["Passes"] = 2
    start = gpu.tensor(oracle(values, 1))
    result = []
    previous = None
    for passes in (1, 2, 3, 8, 32):
        values["Passes"] = passes
        refine, workspace = propagation(values, passes)
        values["Previous"].zero_()
        values["Next"].copy_(start)
        expected = oracle(values, passes)
        refine()
        actual = values["Next"].numpy()
        np.testing.assert_array_equal(actual, expected)
        assert np.all(actual >= 0)
        assert np.all(actual <= values["Caps"].numpy())
        if previous is not None:
            assert np.all(actual >= previous)
        previous = actual
        for a, b, gap, ca, cb in edges:
            assert np.all(
                gap + ca * actual[:, a].astype(float) + cb * actual[:, b] >= -1e-8
            )
        result.append(dict(passes=passes, acceptance_sum=float(actual.sum())))
    # Captured replay must refresh incidence indexing when the input rows change.
    graph = gpu.Graph()
    with graph.capture():
        values["Previous"].zero_()
        values["Next"].copy_(start)
        refine()
    graph.replay()
    np.testing.assert_array_equal(values["Next"].numpy(), previous)
    active_count = values["ActiveCount"].clone()
    values["ActiveCount"].zero_()
    start.copy_(values["Caps"])
    graph.replay()
    np.testing.assert_array_equal(values["Next"].numpy(), values["Caps"].numpy())
    assert not workspace.Counts.numpy().any()
    values["ActiveCount"].copy_(active_count)
    start.copy_(oracle(values, 1))
    graph.replay()
    np.testing.assert_array_equal(values["Next"].numpy(), previous)
    return dict(name=name, owners=vertices, rows=len(edges), runs=result)


def random_rows():
    """VT/EE, shared owners, disabled rigid DAT, and changing candidate order."""
    rng = np.random.default_rng(729)
    vertices, rows = 64, 300
    values = fixture(vertices, [(0, 1, 0.01, -1, 1)] * rows)
    header = values["I"].numpy()
    base = header[0, Field.dat_candidates]
    pairs = np.column_stack(
        (rng.integers(0, 2, rows), rng.integers(0, vertices, (rows, 4)))
    )
    header[:, base : base + 5 * rows] = pairs.ravel()
    # Map the second half onto repeated DAT owners, without changing the vertices.
    group_start = header.shape[1]
    groups = np.tile(np.arange(vertices) % 32, (2, 1)).astype(np.int32)
    header = np.concatenate((header, groups), axis=1)
    header[:, Field.dat_group] = group_start
    values["I"] = gpu.empty(header.shape, dtype="int32")
    values["I"].copy_(header)
    values["AllI"] = values["I"]
    coefficients = np.empty((2, rows, 8), np.float32)
    coefficients[:, :, :4] = rng.uniform(0.001, 0.1, (2, rows, 4))
    coefficients[:, :, 4:] = rng.uniform(-1, 1, (2, rows, 4))
    values["Coefficients"].copy_(coefficients)
    for disabled in (False, True):
        header[:, Field.rigid_dat_disabled] = int(disabled)
        # With this vertex-count sentinel all pair owners are disabled; otherwise
        # it is a normal grouped-soft fixture. No body motion is introduced.
        header[:, Field.vertex_count] = 0 if disabled else vertices
        values["I"].copy_(header)
        for passes in (2, 3, 8):
            values["Passes"] = passes
            values["Previous"].zero_()
            values["Next"].copy_(oracle(values, 1))
            first = values["Next"].clone()
            expected = oracle(values, passes)
            refine, _ = propagation(values, passes)
            refine()
            np.testing.assert_array_equal(values["Next"].numpy(), expected)
            order = np.tile(rng.permutation(rows), (2, 1)).astype(np.int32)
            values["Active"].copy_(order)
            values["Next"].copy_(first)
            refine, _ = propagation(values, passes)
            refine()
            np.testing.assert_array_equal(values["Next"].numpy(), expected)
    return dict(name="random_vt_ee_grouped_disabled_reordered", passed=True)


def main():
    cases = [
        (
            "separate_chains",
            128,
            [(i, i + 1, 0.01, -1, 1) for i in range(127) if i % 8 != 7],
        ),
        ("zero_cycle", 4, [(0, 1, 0, -1, 1), (1, 0, 0, -1, 1)]),
        ("closing", 4, [(0, 1, 0.05, -1, -2), (1, 2, 0.01, -1, 1)]),
        ("large_component", 2050, [(i, i + 1, 0.01, -1, 1) for i in range(2049)]),
    ]
    results = [check(*case) for case in cases]
    results.append(random_rows())
    results.append(
        check(
            "eight_worlds", 32, [(i, i + 1, 0.01, -1, 1) for i in range(31)], worlds=8
        )
    )
    from vertex_lab.solver.runtime import SolverSettings

    for options in [
        dict(dat_max_passes=value) for value in (0, -1, True, 2.5, 2**31)
    ] + [
        dict(joint_dat="block"),
        dict(joint_dat="ipm"),
        dict(joint_dat=True, affine_bodies=False),
    ]:
        try:
            SolverSettings(**options)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid propagation options accepted: {options}")
    Path("build/dat-refine-correctness.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
