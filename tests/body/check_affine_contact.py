import sys

sys.path.insert(0, ".")

"""The existing contact-corner traversal assembles complete affine diagonals.

CPU arithmetic is only an independent test oracle. Contact IDs/history/support
are the production records; no second contact list or assembly scheduler is used.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import cuda.bindings.driver as cuda
from cutlass import cute

from enjade.aot.dispatch import artifact_directory, programs
from enjade.common import runtime as gpu
from enjade.common.fields import Field
from enjade.solver.runtime import Simulation, SolverSettings, SimulationCfg

sys.path.insert(0, str(Path(__file__).parent))
from check_rigid import make_scene


def run(analytic):
    model = make_scene().worlds[0].model
    sim = Simulation(model, cfg=SimulationCfg(solver=SolverSettings(affine_bodies=True)))
    batch = sim.runtime_batches[0]
    body = sim.solvers[0].body_transition
    state = body.data
    vertices, cap = body.geometry_n, batch.contact_history.ids.shape[2]
    rng = np.random.default_rng(812)
    count = 65
    owners = sim.worlds[0].model.data.vertex_body.numpy()
    material = state.points.numpy()[:, :, 0]
    slots = batch.contact_history
    ids = rng.integers(body.soft_n, vertices, (count, 4), dtype=np.int32)
    # Include repeated vertices, several corners on one body, and soft peers.
    ids[::3, 0] = np.arange(len(ids[::3])) % body.soft_n
    ids[::5, 2] = ids[::5, 1]
    weights = rng.normal(size=(count, 4)).astype(np.float32)
    weights -= weights.mean(axis=1, keepdims=True)
    slots.ids.fill_(-1)
    slots.ids[0, :, :count] = ids.T.copy()
    slots.weights[0, :, :count] = weights.T.copy()
    force = rng.normal(size=(count, 3)).astype(np.float32)
    K = rng.normal(size=(count, 3, 3)).astype(np.float32)
    K = K.transpose(0, 2, 1) @ K
    inputs = np.zeros((1, cap, 20), np.float32)
    inputs[0, :count, :4] = ids.view(np.float32)
    inputs[0, :count, 4:8] = weights
    inputs[0, :count, 8:11] = force
    inputs[0, :count, 11:17] = K[:, *np.triu_indices(3)]
    data = np.zeros((1, 32 if analytic else 16, cap), np.float32)
    witness = rng.normal(size=(count, 4, 3)).astype(np.float32) * 0.1
    if analytic:
        for c in range(count):
            for h, v in enumerate(ids[c]):
                if owners[v] >= 0 and h % 2 == 0:
                    data[0, 16 + h, c] = owners[v] + 1
                    data[0, 20 + 3 * h : 23 + 3 * h, c] = witness[c, h]
    integer = batch.integration.integers.numpy()
    start_offset = int(integer[0, Field.contact_offsets])
    # Actual indexing publishes at most one source per distinct vertex/contact.
    # Repeated corners still have their full coefficient in the contact record.
    starts, ends, sources = [], [], []
    for v in range(vertices):
        starts.append(len(sources))
        for c, corners in enumerate(ids):
            where = np.flatnonzero(corners == v)
            if len(where):
                sources.append(4 * c + int(where[0]))
        ends.append(len(sources))
    integer[0, start_offset : start_offset + vertices] = starts
    source_array = np.zeros((1, 8 * cap), np.int32)
    source_array[0, : len(sources)] = sources
    q = np.zeros((1, body.count, 12), np.float32)
    q[0, :, :3] = state.trial.numpy()[0, :, :3]
    q[0, :, 3:] = np.eye(3).ravel()
    partial = gpu.zeros((1, len(state.chunks), 90))
    batch.integration.integers.copy_(gpu.tensor(integer))
    state.trial.copy_(gpu.tensor(q))
    state.prior.copy_(gpu.tensor(q))
    state.partial = partial
    body.contact_inputs = gpu.tensor(inputs)
    body.history.data = gpu.tensor(data)
    body.assembly.contact_sources = gpu.tensor(source_array)
    body.assembly.contact_ends = gpu.tensor(np.array([ends], np.int32))
    body.plane_data.state = gpu.zeros((0, vertices, 8 if analytic else 4, 1))
    plane = body.plane_data
    fields = (body.history.ids, body.history.weights, body.history.data, body.contact_inputs,
              body.assembly.contact_sources, batch.integration.integers, batch.integration.positions,
              state.trial, state.points, batch.integration.scalars, state.plane_tangent, state.prior,
              plane.table, plane.active, plane.state, plane.depth, plane.compliance,
              plane.tangent_compliance, state.chunks, body.assembly.contact_ends, state.partial)
    tensors = [cute.runtime.from_dlpack(t).mark_layout_dynamic(leading_dim=t.ndim - 1) for t in fields]
    directory = artifact_directory()
    manifest = json.loads((directory / "manifest.json").read_text())
    artifacts = [entry for entry in manifest["kernels"].values()
                 if entry["operation"] == "model.body.body_chunks"
                 and entry["choices"] == [analytic, 12]]
    assert len(artifacts) == 1
    assert b".f64" not in (directory / artifacts[0]["file"]).read_bytes()
    programs().model.body.body_chunks(analytic, 12)(*tensors, cuda.CUstream(gpu.current_stream().cuda_stream))
    values = dict(
        AllI=batch.integration.integers, BodyPose=state.trial,
        BodyPoints=state.points, BodyPartial=partial,
        ContactData=body.history.data, ContactInputs=body.contact_inputs,
        ContactSources=body.assembly.contact_sources,
        ContactEnds=body.assembly.contact_ends,
    )
    destination = Path("build/abd-complete") / (
        "contact-analytic.json" if analytic else "contact-mesh.json"
    )
    actual = partial.numpy()[0]
    ranges = state.ranges.numpy()
    actual = np.array(
        [actual[ranges[b] : ranges[b + 1]].sum(axis=0) for b in range(body.count)]
    )
    expected = np.zeros_like(actual, dtype=float)
    for c, corners in enumerate(ids):
        for b in range(body.count):
            J = np.zeros((3, 12))
            for h, v in enumerate(corners):
                if owners[v] == b:
                    point = (
                        witness[c, h]
                        if analytic and h % 2 == 0
                        else material[v - body.soft_n]
                    )
                    J += weights[c, h] * np.kron(np.r_[1.0, point][None], np.eye(3))
            expected[b, :12] += J.T @ force[c]
            H = J.T @ K[c] @ J
            expected[b, 12:] += H[np.triu_indices(12)]
    np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=3e-5)
    report = dict(
        analytic=analytic,
        contacts=count,
        bodies=body.count,
        maximum_error=float(np.max(abs(actual - expected))),
        production_aot=True,
        fp64_in_device=False,
    )
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(report)
    return sim, values, expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--analytic", action="store_true")
    args = parser.parse_args()
    run(args.analytic)
