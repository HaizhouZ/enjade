"""Independent dense oracle for affine contact and joint BSR assembly."""
import json
from pathlib import Path

import numpy as np
import cuda.bindings.driver as cuda
from cutlass import cute

from tests.body.check_affine import reference
from tests.body.check_affine_contact import run as contact_fixture
from vertex_lab.aot.dispatch import artifact_directory, programs
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field
from vertex_lab.model.joint_state import JointData


def main():
    directory = artifact_directory()
    manifest = json.loads((directory / "manifest.json").read_text())
    required = {
        ("assembly.bsr.affine.assemble", (True,)),
        ("assembly.bsr.runtime.contact", (12,)),
        ("assembly.bsr.runtime.body", (12,)),
        ("solver.pcg.pcg", (12,)),
    }
    checked = set()
    for entry in manifest["kernels"].values():
        key = entry["operation"], tuple(entry["choices"])
        if key in required:
            assert b".f64" not in (directory / entry["file"]).read_bytes(), key
            checked.add(key)
    assert checked == required, required - checked
    sim, inputs, contacts = contact_fixture(True)
    batch = sim.runtime_batches[0]
    owner = sim.solvers[0]
    body = owner.body_transition
    rigid = body.data
    B, soft, N = body.count, body.soft_n, body.geometry_n
    nodes = soft + 4 * B
    dofs = 3 * nodes
    dt = 0.02
    rng = np.random.default_rng(913)
    q = inputs["BodyPose"].numpy().reshape(B, 12)
    q[:, 3:] += rng.normal(size=(B, 9)).astype(np.float32) * 0.01
    parameters = np.zeros((B, 11), np.float32)
    parameters[:, 0] = 0.1
    parameters[:, 1:10] = np.diag([0.001, 0.002, 0.002]).ravel()
    parameters[:, 10] = 1e5
    # A coupled joint-like Gram adds nonzero strain/strain and rotation/strain
    # blocks. The independent joint-law derivative test covers its construction.
    J = rng.normal(size=(7, 24)).astype(np.float32)
    HJ = J.T @ J
    fj = rng.normal(size=24).astype(np.float32)
    jp = np.zeros((1, 2, 90), np.float32)
    for side in range(2):
        jp[0, side, :12] = fj[12 * side : 12 * (side + 1)]
        jp[0, side, 12:] = HJ[12 * side : 12 * (side + 1), 12 * side : 12 * (side + 1)][
            np.triu_indices(12)
        ]
    rigid.trial.copy_(q[None])
    rigid.inertia.copy_(q[None])
    rigid.parameters.copy_(parameters[None])
    rigid.mode.zero_()
    scalars = batch.integration.scalars.numpy()
    dt_offset = int(batch.integration.integers.numpy()[0, Field.dt])
    scalars[0, dt_offset] = dt
    batch.integration.scalars.copy_(scalars)
    joint_data = JointData()
    joint_data.offsets = gpu.tensor(np.array([0, 1, 2, 2], np.int32))
    joint_data.entries = gpu.tensor(np.array([0, 1], np.int32))
    joint_data.partial = gpu.tensor(jp)
    body.joint_data = joint_data
    fields = (rigid.trial, rigid.parameters, rigid.inertia, rigid.mode, rigid.basis,
              rigid.rhs, rigid.diagonal, rigid.inverse, rigid.ranges, rigid.partial,
              batch.integration.integers, batch.integration.scalars, body.assembly.diagnostic,
              body.assembly.displacement, joint_data.offsets, joint_data.entries, joint_data.partial)
    tensors = [cute.runtime.from_dlpack(t).mark_layout_dynamic(leading_dim=t.ndim-1) for t in fields]
    programs().assembly.bsr.affine.assemble(True)(*tensors, cuda.CUstream(gpu.current_stream().cuda_stream))
    body_coefficients = rigid.diagonal
    body_rhs = rigid.rhs
    inverse = rigid.inverse
    basis = rigid.basis
    error = body.assembly.diagnostic
    # Construct the mathematical basis independently in FP64. Applying the huge
    # raw orthogonality Hessian to a rounded FP32 basis injects spurious strain
    # off-diagonals; production deliberately forms 8*c*I analytically.
    basis_cpu = np.zeros((B, 12, 12))
    for b in range(B):
        A = q[b, 3:].reshape(3, 3).T.astype(float)
        basis_cpu[b, :3, :3] = np.eye(3)
        for k in range(3):
            e = np.eye(3)[k]
            skew = np.array(
                [[0.0, -e[2], e[1]], [e[2], 0.0, -e[0]], [-e[1], e[0], 0.0]]
            )
            basis_cpu[b, 3:, 3 + k] = (skew @ A).T.ravel()
        symmetric = [np.diag(np.eye(3)[k]) for k in range(3)]
        for i, j in [(0, 1), (0, 2), (1, 2)]:
            S = np.zeros((3, 3))
            S[i, j] = S[j, i] = 1 / np.sqrt(2)
            symmetric.append(S)
        for k, S in enumerate(symmetric):
            basis_cpu[b, 3:, 6 + k] = np.linalg.solve(A.T, S).T.ravel()
    np.testing.assert_allclose(basis.numpy()[0], basis_cpu, atol=3e-7, rtol=3e-7)
    ids = batch.contact_history.ids.numpy()[0]
    weights = batch.contact_history.weights.numpy()[0]
    contact_input = inputs["ContactInputs"].numpy()[0]
    data = inputs["ContactData"].numpy()[0]
    integers = inputs["AllI"].numpy()[0]
    owners = sim.worlds[0].model.data.vertex_body.numpy()
    material = rigid.points.numpy()[:, :, 0]
    matrix = np.zeros((dofs, dofs))
    force = np.zeros(dofs)
    mass_offset = int(integers[Field.particle_mass])
    scalars = batch.integration.scalars.numpy()[0]
    # Set unit soft inertia and a matching target. No material law is modified.
    scalars[mass_offset : mass_offset + soft] = dt * dt
    qworld = batch.integration.positions.view(N, 3).numpy()
    target_offset = int(integers[Field.inertia])
    scalars[target_offset : target_offset + 3 * N] = qworld.ravel()
    for v in range(soft):
        matrix[3 * v : 3 * v + 3, 3 * v : 3 * v + 3] = np.eye(3)
    for b in range(B):
        _, gradient, H = reference(
            q[b].astype(float), q[b].astype(float), parameters[b].astype(float), dt
        )
        sl = slice(3 * soft + 12 * b, 3 * soft + 12 * (b + 1))
        matrix[sl, sl] = basis_cpu[b].T @ H @ basis_cpu[b]
        force[sl] = -basis_cpu[b].T @ gradient
    transform = np.zeros((24, 24))
    transform[:12, :12] = basis_cpu[0]
    transform[12:, 12:] = basis_cpu[1]
    start = 3 * soft
    matrix[start : start + 24, start : start + 24] += transform.T @ HJ @ transform
    force[start : start + 24] += transform.T @ fj
    for c in range(65):
        jac = np.zeros((3, dofs))
        for h, v in enumerate(ids[:, c]):
            if v < soft:
                jac[:, 3 * v : 3 * v + 3] += weights[h, c] * np.eye(3)
            else:
                b = owners[v]
                point = (
                    data[20 + 3 * h : 23 + 3 * h, c]
                    if data[16 + h, c] > 0
                    else material[v - soft]
                )
                jac[:, 3 * soft + 12 * b : 3 * soft + 12 * (b + 1)] += (
                    weights[h, c]
                    * np.kron(np.r_[1.0, point][None], np.eye(3))
                    @ basis_cpu[b]
                )
        K = np.zeros((3, 3))
        K[np.triu_indices(3)] = contact_input[c, 11:17]
        K = K + np.triu(K, 1).T
        matrix += jac.T @ K @ jac
        force += jac.T @ contact_input[c, 8:11]
    # Dense support here is a test fixture only. Production owns dynamic BSR indices.
    pairs = [(a, b) for a in range(nodes) for b in range(a, nodes)]
    references = {pair: 9 * k for k, pair in enumerate(pairs)}
    rows = np.zeros(4 * nodes + 1, np.int32)
    metadata = []
    for a in range(nodes):
        rows[4 * a] = len(metadata)
        for b in range(nodes):
            offset = references[min(a, b), max(a, b)]
            metadata.append([b, 4 * offset + int(a > b)])
        rows[4 * a + 1] = len(metadata)
    coefficients = gpu.zeros((9 * len(pairs),))
    rhs = gpu.zeros((dofs,))
    global_inverse = gpu.zeros((dofs, 12))
    offsets = integers[
        int(integers[Field.contact_offsets]) : int(integers[Field.contact_offsets]) + N
    ].copy()
    ends = inputs["ContactEnds"].numpy()[0]
    numeric_counts = np.r_[0, ends - offsets].astype(np.int32)
    reserve = np.zeros(4 * N, np.int32)
    reserve[3 * N :] = offsets
    bs_values = dict(
        Integers=gpu.tensor(integers),
        Scalars=gpu.tensor(scalars),
        Positions=gpu.tensor(qworld),
        Rows=gpu.tensor(rows),
        Metadata=gpu.tensor(np.array(metadata, np.int32)),
        Coefficients=coefficients,
        Inverse=global_inverse,
        Rhs=rhs,
        Residual=rhs,
        Error=error,
        BodyMode=rigid.mode,
        BodyRanges=rigid.ranges,
        BodyInverse=inverse,
        BodyBasis=basis,
        BodyDiagonal=body_coefficients,
        BodyRhs=body_rhs,
        BodyPoints=rigid.points.view(-1, 3),
        Pose=gpu.tensor(q),
        JointIds=gpu.tensor(np.array([[0, 1, 0]], np.int32)),
        JointCross=gpu.tensor(HJ[:12, 12:][None].copy()),
        JointOffsets=joint_data.offsets,
        JointEntries=joint_data.entries,
        ContactOffsets=gpu.tensor(np.r_[offsets, 0]),
        ContactEnds=gpu.tensor(ends),
        ContactSources=inputs["ContactSources"].view(-1),
        Ids=batch.contact_history.ids.view(4, -1),
        Weights=batch.contact_history.weights.view(4, -1),
        Inputs=inputs["ContactInputs"].view(-1, 20),
        ContactData=inputs["ContactData"].view(32, -1),
        soft=soft,
        dt=dt,
        Active=gpu.tensor(np.r_[soft, np.arange(soft)].astype(np.int32)),
        Offsets=gpu.zeros((soft + 1,), dtype="int32"),
        Incidence=gpu.zeros((1,), dtype="int32"),
        Forces=gpu.zeros((12, 1)),
        NumericCounts=gpu.tensor(numeric_counts),
        Reserve=gpu.tensor(reserve),
        Births=inputs["ContactSources"].view(-1)[
            : 4 * inputs["ContactInputs"].shape[1]
        ],
        PlaneState=gpu.zeros((0, N, 8)),
        PlaneActive=gpu.zeros((0, N), dtype="int32"),
        PlaneDepth=gpu.zeros((0, N)),
        PlaneTable=gpu.zeros((0, 22)),
    )
    assembly = owner.assembly
    assembly.data.rows = bs_values["Rows"]
    assembly.data.metadata = bs_values["Metadata"]
    assembly.data.coefficients = coefficients
    assembly.data.inverse = global_inverse
    assembly.data.rhs = rhs
    assembly.data.diagnostic = error
    assembly.data.residual = rhs.view(nodes, 3, 1)
    assembly.data.active = bs_values["Active"]
    assembly.data.reserve = bs_values["Reserve"]
    assembly.data.contact_ends = bs_values["ContactEnds"].view(1, N)
    assembly.data.contact_sources = inputs["ContactSources"]
    assembly.data.soft = soft
    assembly.data.forces = bs_values["Forces"]
    assembly.body = rigid
    assembly.contact_inputs = inputs["ContactInputs"]
    assembly.integration.integers = bs_values["Integers"].view(1, -1)
    assembly.integration.scalars = bs_values["Scalars"].view(1, -1)
    assembly.integration.positions = bs_values["Positions"].view(1, N, 3)
    assembly.local.contact_offsets = bs_values["ContactOffsets"].view(1, -1)
    assembly.local.births = bs_values["Births"].view(1, -1)
    assembly.material.offsets = bs_values["Offsets"]
    assembly.material.incidence = bs_values["Incidence"]
    assembly.plane.state = bs_values["PlaneState"].view(0, N, 8, 1)
    assembly.plane.active = bs_values["PlaneActive"].view(0, N, 1)
    assembly.plane.depth = bs_values["PlaneDepth"].view(0, N, 1)
    assembly.plane.table = bs_values["PlaneTable"].view(1, 0, 22)
    assembly.contact_history.numeric_counts = bs_values["NumericCounts"].view(1, -1)
    assembly.contact_history.data = inputs["ContactData"]
    joint_data.ids = bs_values["JointIds"]
    joint_data.cross = bs_values["JointCross"].view(1, 1, 12, 12)
    assembly.joints = joint_data
    assembly.initial_dt = dt
    native = programs().assembly.bsr.runtime
    assembly.call_contact(True, dt)
    assembly.call_body(True)
    values = coefficients.numpy()
    actual = np.zeros_like(matrix)
    for (a, b), offset in references.items():
        block = values[offset : offset + 9].reshape(3, 3)
        actual[3 * a : 3 * a + 3, 3 * b : 3 * b + 3] = block
        if a != b:
            actual[3 * b : 3 * b + 3, 3 * a : 3 * a + 3] = block.T
    # Soft diagonals live in the preconditioner cache until the final BSR references
    # stage. Substitute those exact published blocks for this index-only fixture.
    inverse_cpu = global_inverse.numpy()
    for v in range(soft):
        block = inverse_cpu[3 * v : 3 * v + 3, 3:6]
        actual[3 * v : 3 * v + 3, 3 * v : 3 * v + 3] = block
        coefficients[references[v, v] : references[v, v] + 9] = block.ravel().copy()
    relative_matrix = np.max(abs(actual - matrix)) / np.max(abs(matrix))
    np.testing.assert_allclose(actual, matrix, rtol=6e-5, atol=8e-4)
    np.testing.assert_allclose(rhs.numpy(), force, rtol=5e-5, atol=3e-3)
    solution = gpu.zeros((dofs,))
    pcg_values = dict(
        Rows=bs_values["Rows"],
        Metadata=bs_values["Metadata"],
        Coefficients=coefficients,
        Bounds=gpu.tensor(np.array([0, dofs], np.int32)),
        Inverse=global_inverse,
        UnitStart=gpu.tensor(
            np.r_[
                np.repeat(3 * np.arange(soft), 3),
                np.repeat(3 * soft + 12 * np.arange(B), 12),
            ].astype(np.int32)
        ),
        UnitSize=gpu.tensor(
            np.r_[np.full(3 * soft, 3), np.full(12 * B, 12)].astype(np.int32)
        ),
        CacheControl=gpu.tensor(np.array([len(metadata)], np.int32)),
        Rhs=rhs,
        History=gpu.zeros((dofs,)),
        Exchange=gpu.empty((dofs,)),
        Work=gpu.zeros((2, 5, 1)),
        Solution=solution,
        Residual=gpu.empty((dofs,)),
        SoftSolution=gpu.empty((soft, 3)),
        Error=error,
        cache_size=len(metadata),
        iterations=10,
        soft=soft,
    )
    pcg_values.update(BodyBasis=basis, BodyDirection=gpu.empty((B, 12)))
    pcg = owner.pcg
    data = pcg.assembly
    data.rows, data.metadata, data.coefficients = pcg_values["Rows"], pcg_values["Metadata"], coefficients
    data.bounds, data.inverse = pcg_values["Bounds"], global_inverse
    data.unit_start, data.unit_size = pcg_values["UnitStart"], pcg_values["UnitSize"]
    data.cache_control, data.rhs = pcg_values["CacheControl"], rhs
    data.solution = solution.view(nodes, 3, 1)
    data.diagnostic = gpu.zeros((1, 3), dtype="int32")
    data.body_basis, data.body_direction = basis, pcg_values["BodyDirection"].view(1, B, 12)
    data.solver_soft = soft
    pcg.workspace.exchange = pcg_values["Exchange"]
    pcg.workspace.work = pcg_values["Work"]
    pcg.workspace.residual = pcg_values["Residual"].view(nodes, 3, 1)
    pcg.history = pcg_values["History"].view(nodes, 3, 1)
    pcg.soft_result = pcg_values["SoftSolution"]
    pcg.cache_blocks = len(metadata)
    pcg.inner = 10
    pcg.residual_forwarding = False
    data.body_dofs = 12
    pcg._solve()
    residual = np.linalg.norm(actual @ solution.numpy() - rhs.numpy()) / np.linalg.norm(
        rhs.numpy()
    )
    assert residual < 2e-4, residual
    assert not data.diagnostic.numpy().any()
    report = dict(
        contacts=65,
        soft_vertices=soft,
        bodies=B,
        dofs=dofs,
        pcg_iterations=10,
        matrix_relative_error=float(relative_matrix),
        relative_residual=float(residual),
        fp64_in_device=False,
    )
    Path("build/abd-complete/mixed-bsr.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(report)


if __name__ == "__main__":
    main()
