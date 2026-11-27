"""FP32 affine components and coupled resident-PCG regression checks.

Reference arithmetic is offline. The dynamics case executes only GPU kernels
inside a captured graph; it is not the full Franka/G1 release acceptance.
"""

import argparse
from pathlib import Path


def joint_reference(s, f, kind):
    import numpy as np

    from vertex_lab.model.body_model import rotation

    A = s[:, 3:].reshape(2, 3, 3).transpose(0, 2, 1)
    U = np.array([rotation(x[3:]) for x in f])
    axes = A @ U
    point = s[:, :3] + np.einsum("bij,bj->bi", A, f[:, :3])
    d = point[1] - point[0]
    relative = np.linalg.solve(axes[0], axes[1, :, 0] if kind == 1 else d)
    c = np.zeros(12)
    if kind != 2:
        c[:3] = d
    else:
        c[:2] = relative[:2]
    for col in range(3):
        if kind in (0, 2) or (kind == 1 and col == 2):
            c[3 + 3 * col : 6 + 3 * col] = 0.2 * (axes[1, :, col] - axes[0, :, col])
    q = (
        np.arctan2(relative[1], relative[0])
        if kind == 1
        else relative[2]
        if kind == 2
        else 0.0
    )
    return np.r_[c, q]


def check_joint_geometry():
    import json
    from pathlib import Path

    import numpy as np
    import cutlass
    import cuda.bindings.driver as cuda
    from cutlass import cute

    from vertex_lab.common import runtime as gpu
    from vertex_lab.model.joint import affine_joint_geometry

    def program():
        @cute.kernel
        def main(
            S: cute.Tensor,
            F: cute.Tensor,
            Kind: cute.Tensor,
            C: cute.Tensor,
            J: cute.Tensor,
            Q: cute.Tensor,
            G: cute.Tensor,
            V: cute.Tensor,
        ):
            b = cute.arch.block_idx()[0]
            if cute.arch.thread_idx()[0] == 0:
                s = cute.make_rmem_tensor(cute.make_ordered_layout((2, 12), order=(1, 0)), cutlass.Float32)
                f = cute.make_rmem_tensor(cute.make_ordered_layout((2, 7), order=(1, 0)), cutlass.Float32)
                c = cute.make_rmem_tensor(cute.make_ordered_layout((12,), order=(0,)), cutlass.Float32)
                j = cute.make_rmem_tensor(cute.make_ordered_layout((12, 24), order=(1, 0)), cutlass.Float32)
                q = cute.make_rmem_tensor(cute.make_ordered_layout((1,), order=(0,)), cutlass.Float32)
                g = cute.make_rmem_tensor(cute.make_ordered_layout((24,), order=(0,)), cutlass.Float32)
                v = cute.make_rmem_tensor(cute.make_ordered_layout((1,), order=(0,)), cutlass.Int32)
                for side in cutlass.range_constexpr(2):
                    for a in range(12):
                        s[side, a] = S[b, side, a]
                    for a in cutlass.range_constexpr(7):
                        f[side, a] = F[b, side, a]
                affine_joint_geometry(s, f, Kind[b], 0.2, c, j, q, g, v)
                for r in cutlass.range_constexpr(12):
                    C[b, r] = c[r]
                    for a in range(24):
                        J[b, r, a] = j[r, a]
                for a in range(24):
                    G[b, a] = g[a]
                Q[b], V[b] = q[0], v[0]

        @cute.jit
        def launch(S: cute.Tensor, F: cute.Tensor, Kind: cute.Tensor, C: cute.Tensor,
                   J: cute.Tensor, Q: cute.Tensor, G: cute.Tensor, V: cute.Tensor,
                   stream: cuda.CUstream):
            main(S, F, Kind, C, J, Q, G, V).launch(
                grid=[cute.size(S, mode=[0]), 1, 1], block=[1, 1, 1], stream=stream)
        return launch

    rng = np.random.default_rng(11)
    n = 18
    s = rng.normal(size=(n, 2, 12)).astype(np.float32) * 0.1
    s[:, :, 3:] += np.eye(3).ravel()
    f = rng.normal(size=(n, 2, 7)).astype(np.float32)
    f[:, :, :3] *= 0.1
    f[:, :, 3:] /= np.linalg.norm(f[:, :, 3:], axis=2, keepdims=True)
    k = np.arange(n, dtype=np.int32) % 3
    out = [
        gpu.empty((n, 12)),
        gpu.empty((n, 12, 24)),
        gpu.empty((n,)),
        gpu.empty((n, 24)),
        gpu.empty((n,), dtype="int32"),
    ]
    inputs = [gpu.tensor(s), gpu.tensor(f), gpu.tensor(k), *out]
    tensors = [cute.runtime.from_dlpack(t).mark_layout_dynamic(leading_dim=t.ndim-1) for t in inputs]
    stream = cuda.CUstream(gpu.current_stream().cuda_stream)
    run = cute.compile(program(), *tensors, stream, options="--gpu-arch sm_89")
    run.export_to_c("build/abd-complete", "joint")
    assert b".f64" not in Path("build/abd-complete/joint.o").read_bytes()
    run(*tensors, stream)
    c, j, q, g, v = [a.numpy() for a in out]
    assert np.all(v == 1)
    err = 0
    for b in range(n):
        x = s[b].astype(float)
        expected = joint_reference(x, f[b], k[b])
        np.testing.assert_allclose(np.r_[c[b], q[b]], expected, atol=1e-5, rtol=1e-5)
        eps = 1e-5
        derivative = np.column_stack(
            [
                (
                    joint_reference(x + eps * np.eye(24)[i].reshape(2, 12), f[b], k[b])
                    - joint_reference(
                        x - eps * np.eye(24)[i].reshape(2, 12), f[b], k[b]
                    )
                )
                / (2 * eps)
                for i in range(24)
            ]
        )
        actual = np.vstack((j[b], g[b]))
        err = max(err, float(np.max(abs(actual - derivative))))
        np.testing.assert_allclose(actual, derivative, rtol=2e-5, atol=2e-5)
    result = dict(cases=n, maximum_derivative_error=err, fp64_in_device=False)
    Path("build/abd-complete/joint.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(result)


def check_state():
    import json
    from pathlib import Path

    import numpy as np
    from vertex_lab.aot.dispatch import artifact_directory, programs
    from vertex_lab.common import runtime as gpu
    from vertex_lab.model.rigid_data import RigidBodyStateData
    from vertex_lab.model.body_model import rotation
    from vertex_lab.model.data import BodyPhase

    W, B = 2, 3
    s = RigidBodyStateData()
    rng = np.random.default_rng(8)
    p = np.zeros((W, B, 7), np.float32)
    p[:, :, :3] = rng.uniform(-1, 1, (W, B, 3))
    p[:, :, 3:] = rng.normal(size=(W, B, 4))
    p[:, :, 3:] /= np.linalg.norm(p[:, :, 3:], axis=2, keepdims=True)
    t = rng.normal(size=(W, B, 6)).astype(np.float32) * 0.1
    s.mode = gpu.tensor(np.array([0, 1, 2], np.int32))
    s.parameters = gpu.ones((W, B, 11))
    s.force = gpu.zeros((W, B, 3))
    s.committed = gpu.empty((W, B, 12))
    s.prior = gpu.empty_like(s.committed)
    s.trial = gpu.empty_like(s.committed)
    s.anchor = gpu.empty_like(s.committed)
    s.target = gpu.empty_like(s.committed)
    s.velocity = gpu.empty_like(s.committed)
    s.inertia = gpu.empty_like(s.committed)
    s.motion = gpu.empty_like(s.committed)
    s.factor = gpu.empty((W, B))
    s.basis = gpu.empty((W, B, 12, 12))
    s.initial_pose = gpu.tensor(p)
    s.initial_twist = gpu.tensor(t)
    s.ranges = gpu.zeros((B + 1,), dtype="int32")
    s.chunks = gpu.zeros((0, 3), dtype="int32")
    displacement = gpu.zeros((4 * B, 3, W))
    integers = gpu.zeros((W, 64), dtype="int32")
    scalars = gpu.tensor(np.full((W, 1), 0.02, np.float32))
    status = gpu.zeros((W, 3), dtype="int32")
    gravity = gpu.tensor(np.tile([0, 0, -9.81], (W, 1)).astype(np.float32))
    diagnostic = gpu.zeros((W, 3), dtype="int32")
    native = programs().model.affine
    directory = artifact_directory()
    manifest = json.loads((directory / "manifest.json").read_text())
    operations = {"model.affine.initialize_affine", "model.affine.state"}
    entries = [entry for entry in manifest["kernels"].values() if entry["operation"] in operations]
    assert {entry["operation"] for entry in entries} == operations
    for entry in entries:
        assert b".f64" not in (directory / entry["file"]).read_bytes()

    def run(mode):
        import cuda.bindings.driver as cuda
        from cutlass import cute

        if mode == "initialize":
            fields = (s.initial_pose, s.initial_twist, s.committed, s.prior, s.trial,
                      s.anchor, s.target, s.inertia, s.motion, s.velocity, s.basis,
                      s.factor, s.ranges, s.chunks, integers)
            tensors = [cute.runtime.from_dlpack(t).mark_layout_dynamic(leading_dim=t.ndim-1) for t in fields]
            native.initialize_affine(*tensors, cuda.CUstream(gpu.current_stream().cuda_stream))
        else:
            phases = {"begin": BodyPhase.BEGIN.value, "trial": BodyPhase.TRIAL.value,
                      "motion": BodyPhase.MOTION.value, "anchor": BodyPhase.ANCHOR.value,
                      "commit": BodyPhase.COMMIT.value}
            fields = (s.committed, s.prior, s.anchor, s.trial, s.target, s.velocity,
                      s.inertia, s.force, s.parameters, s.mode, s.basis, s.factor,
                      s.motion, integers, scalars, status, gravity, displacement, diagnostic)
            tensors = [cute.runtime.from_dlpack(t).mark_layout_dynamic(leading_dim=t.ndim-1) for t in fields]
            native.state(phases[mode])(*tensors, cuda.CUstream(gpu.current_stream().cuda_stream))

    run("initialize")
    initial = s.committed.numpy()
    for w in range(W):
        for b in range(B):
            A = rotation(p[w, b, 3:])
            np.testing.assert_allclose(initial[w, b, 3:].reshape(3, 3).T, A, atol=2e-7)
    # No polar or SO3 projection may erase this strain, even on a kinematic body.
    target = initial.copy()
    target[:, 1, 3:] *= 1.03
    s.target.copy_(target)
    run("begin")
    trial = s.trial.numpy()
    np.testing.assert_array_equal(trial[:, 1], target[:, 1])
    np.testing.assert_array_equal(trial[:, 2], initial[:, 2])
    delta = rng.normal(size=(4 * B, 3, W)).astype(np.float32) * 0.002
    displacement.copy_(delta)
    run("trial")
    trial2 = s.trial.numpy()
    expected = trial.copy()
    expected[:, 0] += delta[:4].reshape(12, W).T
    np.testing.assert_allclose(trial2, expected, atol=2e-7)
    run("motion")
    s.factor.fill_(0.25)
    run("anchor")
    run("commit")
    expected = initial + 0.25 * (trial2 - initial)
    np.testing.assert_allclose(s.committed.numpy(), expected, atol=2e-7)
    np.testing.assert_allclose(
        s.velocity.numpy(), (expected - initial) / 0.02, atol=1e-5
    )
    # Capture all transitions with device-owned values and no host state transfer.
    graph = gpu.Graph()
    with graph.capture():
        for mode in ["begin", "trial", "motion", "anchor", "commit"]:
            run(mode)
    graph.replay()
    assert np.isfinite(s.committed.numpy()).all()
    result = dict(
        worlds=W,
        bodies=B,
        state_dimension=12,
        graph_replay=True,
        fp64_in_device=False,
        kinematic_strain_preserved=True,
    )
    Path("build/abd-complete/state.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(result)


def check_diagonal():
    import json
    from pathlib import Path

    import numpy as np

    from tests.body.check_affine import reference
    from vertex_lab.aot.dispatch import artifact_directory, programs
    from vertex_lab.model.rigid_data import RigidBodyStateData
    from vertex_lab.common import runtime as gpu

    rng = np.random.default_rng(71)
    N = 20
    q = np.zeros((N, 12), np.float32)
    q[:, 3:] = np.eye(3).ravel()
    q += rng.normal(size=q.shape).astype(np.float32) * 0.01
    target = q.copy()
    target += rng.normal(size=q.shape).astype(np.float32) * 0.001
    parameters = np.zeros((N, 11), np.float32)
    parameters[:, 0] = 1
    parameters[:, 1:10] = np.diag([2e-3] * 3).ravel()
    parameters[:, 10] = 10.0 ** np.repeat(np.arange(0, 10), 2)
    force = rng.normal(size=q.shape).astype(np.float32)
    K = rng.normal(size=(N, 12, 12)).astype(np.float32)
    K = K.transpose(0, 2, 1) @ K
    state = RigidBodyStateData()
    state.trial = gpu.tensor(q[None])
    state.inertia = gpu.tensor(target[None])
    state.parameters = gpu.tensor(parameters[None])
    state.mode = gpu.zeros((N,), dtype="int32")
    state.diagonal = gpu.empty((1, N, 4, 4, 3, 3))
    state.rhs = gpu.empty((1, N, 12))
    state.inverse = gpu.empty((N, 12, 12, 1))
    state.basis = gpu.empty((1, N, 12, 12))
    state.ranges = gpu.tensor(np.arange(N + 1, dtype=np.int32))
    partial = np.zeros((1, N, 90), np.float32)
    partial[0, :, :12] = force
    partial[0, :, 12:] = K[:, *np.triu_indices(12)]
    state.partial = gpu.tensor(partial)
    integers = gpu.zeros((1, 64), dtype="int32")
    scalars = gpu.tensor(np.array([[0.02]], np.float32))
    diagnostic = gpu.zeros((1, 3), dtype="int32")
    displacement = gpu.zeros((4 * N, 3, 1))
    directory = artifact_directory()
    manifest = json.loads((directory / "manifest.json").read_text())
    artifacts = [entry for entry in manifest["kernels"].values()
                 if entry["operation"] == "assembly.bsr.affine.assemble"
                 and entry["choices"] == [False]]
    assert len(artifacts) == 1
    assert b".f64" not in (directory / artifacts[0]["file"]).read_bytes()
    import cuda.bindings.driver as cuda
    from cutlass import cute
    fields = (state.trial, state.parameters, state.inertia, state.mode, state.basis,
              state.rhs, state.diagonal, state.inverse, state.ranges, state.partial,
              integers, scalars, diagnostic, displacement)
    tensors = [cute.runtime.from_dlpack(t).mark_layout_dynamic(leading_dim=t.ndim-1) for t in fields]
    programs().assembly.bsr.affine.assemble(False)(*tensors, None, None, None, cuda.CUstream(gpu.current_stream().cuda_stream))
    c, r = state.diagonal.numpy()[0], state.rhs.numpy()[0]
    inv, basis = state.inverse.numpy()[:, :, :, 0], state.basis.numpy()[0]
    error = diagnostic.numpy()[0]
    H = c.transpose(0, 1, 3, 2, 4).reshape(N, 12, 12)
    result = []
    for b in range(N):
        e, g, h = reference(
            q[b].astype(float),
            target[b].astype(float),
            parameters[b].astype(float),
            0.02,
        )
        h = basis[b].astype(float).T @ (h + K[b]) @ basis[b].astype(float)
        target_gradient = basis[b].astype(float).T @ (force[b] - g)
        matrix_relative = np.max(abs(H[b] - h)) / np.max(abs(h))
        gradient_relative = np.max(abs(r[b] - target_gradient)) / max(
            1.0, np.max(abs(target_gradient))
        )
        assert matrix_relative < 3e-6
        assert gradient_relative < 3e-5
        residual = np.linalg.norm(H[b].astype(float) @ inv[b] - np.eye(12), ord=np.inf)
        assert residual < 1e-4, residual
        result.append(
            dict(
                coefficient=float(parameters[b, 10]),
                condition=float(np.linalg.cond(h)),
                inverse_residual=float(residual),
            )
        )
    report = dict(error=error.tolist(), cases=result)
    Path("build/abd-complete/diagonal.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))
    assert not error.any()


def check_pcg():
    import json
    from pathlib import Path

    import numpy as np

    from vertex_lab.aot.dispatch import artifact_directory
    from vertex_lab.common import runtime as gpu
    from vertex_lab.solver.pcg_step import PCGAlgo
    from vertex_lab.solver.data import AssemblyData, PcgWorkspaceData

    rng = np.random.default_rng(22)
    soft, bodies = 3, 3
    n = 3 * soft + 12 * bodies
    nodes = n // 3
    H = np.diag(rng.uniform(1, 2, n))
    for b in range(bodies):
        at = 3 * soft + 12 * b
        J = rng.normal(size=(6, 12))
        H[at : at + 12, at : at + 12] += J.T @ J * 20
    # The body-strain coupling is intentionally nonzero, including FEM/body coupling.
    for _ in range(20):
        J = rng.normal(size=(3, n))
        H += J.T @ J
    rhs = rng.normal(size=n)
    rows = np.zeros(4 * nodes + 1, np.int32)
    metadata = []
    coefficients = []
    inverse = np.zeros((n, 12), np.float32)
    start = np.zeros(n, np.int32)
    size = np.zeros(n, np.int32)
    for row in range(nodes):
        rows[4 * row] = len(metadata)
        for col in range(nodes):
            if row == col and row < soft:
                continue
            metadata.append([col, len(coefficients) * 4])
            coefficients.extend(H[3 * row : 3 * row + 3, 3 * col : 3 * col + 3].ravel())
        rows[4 * row + 1] = len(metadata)
    for node in range(soft):
        ids = slice(3 * node, 3 * node + 3)
        inverse[ids, :3] = np.linalg.inv(H[ids, ids])
        inverse[ids, 3:6] = H[ids, ids]
        start[ids], size[ids] = 3 * node, 3
    for body in range(bodies):
        at = 3 * soft + 12 * body
        ids = slice(at, at + 12)
        inverse[ids] = np.linalg.inv(H[ids, ids])
        start[ids], size[ids] = at, 12
    values = dict(
        Rows=gpu.tensor(rows),
        Metadata=gpu.tensor(np.array(metadata, np.int32)),
        Coefficients=gpu.tensor(np.array(coefficients, np.float32)),
        Bounds=gpu.tensor(np.array([0, n], np.int32)),
        Inverse=gpu.tensor(inverse),
        UnitStart=gpu.tensor(start),
        UnitSize=gpu.tensor(size),
        CacheControl=gpu.tensor(np.array([len(metadata)], np.int32)),
        Rhs=gpu.tensor(rhs.astype(np.float32)),
        History=gpu.zeros((n,)),
        Exchange=gpu.zeros((n,)),
        Work=gpu.zeros((2, 5, 1)),
        Solution=gpu.zeros((n,)),
        Residual=gpu.zeros((n,)),
        SoftSolution=gpu.zeros((soft, 3)),
        Error=gpu.zeros((1,), dtype="int32"),
        cache_size=len(metadata),
        iterations=30,
        soft=soft,
    )
    values.update(
        BodyBasis=gpu.tensor(np.tile(np.eye(12, dtype=np.float32), (bodies, 1, 1))),
        BodyDirection=gpu.empty((bodies, 12)),
    )
    owner = PCGAlgo.__new__(PCGAlgo)
    owner.assembly = data = AssemblyData(solver_soft=soft, body_dofs=12)
    data.rows, data.metadata, data.coefficients = values["Rows"], values["Metadata"], values["Coefficients"]
    data.bounds, data.inverse = values["Bounds"], values["Inverse"]
    data.unit_start, data.unit_size, data.cache_control = values["UnitStart"], values["UnitSize"], values["CacheControl"]
    data.rhs, data.solution = values["Rhs"], values["Solution"].view(nodes, 3, 1)
    data.diagnostic = gpu.zeros((1, 3), dtype="int32")
    data.body_basis, data.body_direction = values["BodyBasis"].view(1, bodies, 12, 12), values["BodyDirection"].view(1, bodies, 12)
    owner.workspace = PcgWorkspaceData(
        exchange=values["Exchange"], work=values["Work"],
        residual=values["Residual"].view(nodes, 3, 1),
    )
    owner.history = values["History"].view(nodes, 3, 1)
    owner.soft_result = values["SoftSolution"]
    owner.cache_blocks = len(metadata)
    owner.inner = 30
    owner.residual_forwarding = False
    directory = artifact_directory()
    manifest = json.loads((directory / "manifest.json").read_text())
    artifacts = [entry for entry in manifest["kernels"].values()
                 if entry["operation"] == "solver.pcg.pcg"
                 and entry["choices"] == [12]]
    assert len(artifacts) == 1
    assert b".f64" not in (directory / artifacts[0]["file"]).read_bytes()
    owner._solve()
    x = values["Solution"].numpy()
    reference = np.linalg.solve(H, rhs)
    print("error", data.diagnostic.numpy(), "residual", np.linalg.norm(H @ x - rhs))
    assert not data.diagnostic.numpy().any()
    np.testing.assert_allclose(x, reference, atol=1e-6, rtol=5e-5)
    result = dict(
        soft_vertices=soft,
        bodies=bodies,
        dofs=n,
        relative_solution_error=float(
            np.linalg.norm(x - reference) / np.linalg.norm(reference)
        ),
        relative_residual=float(np.linalg.norm(H @ x - rhs) / np.linalg.norm(rhs)),
        fp64_in_device=False,
    )
    Path("build/abd-complete/pcg.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


def check_joint_assembly():
    import json
    from pathlib import Path

    import numpy as np

    from vertex_lab.aot.dispatch import artifact_directory
    from vertex_lab.common import runtime as gpu
    from vertex_lab.model.data import JointPhase
    from vertex_lab.model.rigid_data import RigidBodyStateData
    from vertex_lab.model.joint_state import JointAlgo
    from vertex_lab.solver.data import AssemblyData, IntegrationData

    rng = np.random.default_rng(331)
    J = 4
    owner = JointAlgo()
    state = owner.data
    state.ids = gpu.empty((J, 3), dtype="int32")
    state.frames = gpu.empty((1, J, 2, 7))
    state.params = gpu.empty((1, J, 3))
    state.values = gpu.empty((1, J, 3))
    state.control = gpu.empty((1, J, 5))
    state.multiplier = gpu.empty((1, J, 12))
    state.response = gpu.empty((1, J, 13))
    state.partial = gpu.empty((1, 2 * J, 90))
    state.cross = gpu.empty((1, J, 12, 12))
    ids = np.array([[2 * j, 2 * j + 1, j] for j in range(J)], np.int32)
    state.ids.copy_(ids)
    f = np.zeros((1, J, 2, 7), np.float32)
    f[:, :, :, 3] = 1
    f[:, :, :, :3] = rng.normal(size=(1, J, 2, 3)) * 0.05
    state.frames.copy_(f)
    state.params.copy_(np.tile([0.1, 1e4, 0.95], (1, J, 1)).astype(np.float32))
    state.values.zero_()
    state.control.zero_()
    state.multiplier.zero_()
    p = np.zeros((1, 8, 12), np.float32)
    p[:, :, 3:] = np.eye(3).ravel()
    p += rng.normal(size=p.shape).astype(np.float32) * 0.02
    owner.rigid = RigidBodyStateData()
    owner.rigid.trial = gpu.tensor(p)
    owner.integration = IntegrationData()
    owner.integration.integers = gpu.zeros((1, 64), dtype="int32")
    owner.integration.scalars = gpu.tensor(np.array([[0.01]], np.float32))
    owner.integration.status = gpu.zeros((1, 3), dtype="int32")
    owner.assembly = AssemblyData()
    owner.assembly.diagnostic = gpu.zeros((1, 3), dtype="int32")
    owner.body_dofs = 12
    state.error = gpu.zeros((1, J, 12))
    directory = artifact_directory()
    manifest = json.loads((directory / "manifest.json").read_text())
    artifacts = [entry for entry in manifest["kernels"].values()
                 if entry["operation"] == "model.joint.joint_state"
                 and entry["choices"] == [JointPhase.PREPARE.value, 12]]
    assert len(artifacts) == 1
    assert b".f64" not in (directory / artifacts[0]["file"]).read_bytes()
    owner._call_state(JointPhase.PREPARE, owner.assembly.diagnostic)

    # Independent residual definition and numerical derivative, including ball joints.
    def residual(q, j):
        A = q[:, 3:].reshape(2, 3, 3).transpose(0, 2, 1)
        points = q[:, :3] + np.einsum("bij,bj->bi", A, f[0, j, :, :3])
        d = points[1] - points[0]
        c = np.zeros(12)
        if j != 2:
            c[:3] = d
        else:
            c[:2] = np.linalg.solve(A[0], d)[:2]
        for col in range(3):
            if j in (0, 2) or j == 1 and col == 2:
                c[3 + 3 * col : 6 + 3 * col] = 0.1 * (A[1, :, col] - A[0, :, col])
        return c

    partial = state.partial.numpy()[0]
    cross = state.cross.numpy()[0]
    worst = 0
    for j in range(J):
        q = p[0, 2 * j : 2 * j + 2].astype(float)
        eps = 1e-5
        D = np.column_stack(
            [
                (
                    residual(q + eps * np.eye(24)[i].reshape(2, 12), j)
                    - residual(q - eps * np.eye(24)[i].reshape(2, 12), j)
                )
                / (2 * eps)
                for i in range(24)
            ]
        )
        H = 1e4 * D.T @ D
        force = -1e4 * D.T @ residual(q, j)
        for side in range(2):
            at = slice(12 * side, 12 * side + 12)
            np.testing.assert_allclose(
                partial[2 * j + side, :12], force[at], rtol=3e-5, atol=0.002
            )
            packed = H[at, at][np.triu_indices(12)]
            np.testing.assert_allclose(
                partial[2 * j + side, 12:], packed, rtol=3e-5, atol=0.002
            )
        np.testing.assert_allclose(cross[j], H[:12, 12:], rtol=3e-5, atol=0.002)
        worst = max(worst, float(np.max(abs(cross[j] - H[:12, 12:]))))
    assert not owner.assembly.diagnostic.numpy().any()
    report = dict(
        joint_types=["fixed", "revolute", "prismatic", "ball"],
        body_dofs=12,
        maximum_cross_error=worst,
        fp64_in_device=False,
    )
    Path("build/abd-complete/joint_assembly.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(report)


def check_dat():
    import json
    from pathlib import Path

    import numpy as np
    from scipy.optimize import linprog

    from tests.robot.check_joint_block_solver import frozen_propagation, packed
    from vertex_lab.aot.dispatch import artifact_directory
    from vertex_lab.common import runtime as gpu
    from vertex_lab.model.rigid_data import RigidBodyStateData
    from vertex_lab.model.joint_dat import JointBlockStep
    from vertex_lab.solver.data import IntegrationData

    B = 4
    nq = B - 1
    state = np.zeros((1, B, 12), np.float32)
    state[0, :, 0] = np.arange(B) * 0.4
    state[:, :, 3:] = np.eye(3).ravel()
    frames = np.zeros((1, B - 1, 2, 7), np.float32)
    frames[:, :, :, 3] = 1
    frames[:, :, 0, 0] = 0.2
    frames[:, :, 1, 0] = -0.2
    tree = np.array([[-1, -1, 0]] + [[b - 1, b - 1, b] for b in range(1, B)], np.int32)
    kinds = np.array([-1, 1, 1, 1], np.int32)
    rng = np.random.default_rng(23)
    trial = state + rng.normal(size=state.shape).astype(np.float32) * 0.02
    trial[:, 0] = state[:, 0]
    path = gpu.empty((1, B, nq, 12))
    status = gpu.zeros((1, 3), dtype="int32")
    block = JointBlockStep()
    block.Rows = gpu.zeros((1,), dtype="int32")
    block.Path = path
    block.Tree = gpu.tensor(tree)
    block.Kinds = gpu.tensor(kinds)
    block.ColumnOffset = 2
    block.integration = IntegrationData()
    block.integration.status = status
    block.rigid = RigidBodyStateData()
    block.rigid.anchor = gpu.tensor(state)
    block.rigid.trial = gpu.tensor(trial)
    block.joint_frames = gpu.tensor(frames)
    directory = artifact_directory()
    manifest = json.loads((directory / "manifest.json").read_text())
    artifacts = [entry for entry in manifest["kernels"].values()
                 if entry["operation"] == "model.joint_block.path"]
    assert len(artifacts) == 1
    assert b".f64" not in (directory / artifacts[0]["file"]).read_bytes()
    block._call_path()
    assert status.numpy()[0, 2] == 0
    D = path.numpy()[0].astype(float)
    worst = 0.0
    for alpha in rng.uniform(size=(100, nq)):
        q = state[0].astype(float) + np.einsum("bka,k->ba", D, alpha)
        A = q[:, 3:].reshape(B, 3, 3).transpose(0, 2, 1)
        for b in range(1, B):
            parentpoint = q[b - 1, :3] + A[b - 1] @ frames[0, b - 1, 0, :3]
            childpoint = q[b, :3] + A[b] @ frames[0, b - 1, 1, :3]
            worst = max(
                worst,
                np.max(abs(parentpoint - childpoint)),
                np.max(abs(A[b - 1, :, 2] - A[b, :, 2])),
            )
    assert worst < 2e-7, worst
    # Exact plane pullback includes every affine column; no rotational remainder.
    rows = []
    for _ in range(25):
        body = int(rng.integers(1, B))
        normal = rng.normal(size=3)
        normal /= np.linalg.norm(normal)
        point = rng.normal(size=3) * 0.2
        J = np.kron(np.r_[1.0, point].reshape(1, 4), np.eye(3))
        rows.append(-normal @ J @ D[body].T)
    rows = np.array(rows)
    bound = np.maximum(rows, 0).sum(1) * rng.uniform(0.1, 0.9, len(rows))
    values = packed(rows, bound, nq)
    run = frozen_propagation(values, nq, 8)
    run()
    x = values["JointNext"].numpy()[0]
    # JointNext is the first (and only, for a pure joint block) round's output.
    ref = linprog(
        -np.ones(nq), A_ub=rows, b_ub=bound, bounds=[(0, 1)] * nq, method="highs"
    )
    assert ref.success
    error = int(values["Status"].numpy()[0, 2])
    assert error == 0, error
    np.testing.assert_allclose(x.sum(), ref.x.sum(), atol=2e-5)
    violation = float(np.max(rows @ x - bound))
    assert violation < 8e-7
    result = dict(
        hinge_samples=100,
        maximum_joint_error_m=float(worst),
        simplex_solution=x.tolist(),
        oracle_solution=ref.x.tolist(),
        maximum_plane_violation_m=violation,
        fp64_in_device=False,
    )
    Path("build/abd-complete/path.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


def check_dynamics():
    import json
    from pathlib import Path

    import numpy as np
    from vertex_lab.aot.dispatch import artifact_directory
    from vertex_lab.model.body_model import BodyModel
    from vertex_lab.model.scene import Model
    from vertex_lab.solver.runtime import Simulation, SolverSettings

    bodies = [
        BodyModel(
            [], [], 1, np.diag([0.1, 0.12, 0.15]), translation=[float(i), 0, 0],
            angular_velocity=[0.7, 1.2, 0.3],
            orthogonality_energy=1 if i == 0 else 1e5,
        )
        for i in range(2)
    ]
    model = Model.mesh([], bodies=bodies)
    model.contact.self_contact = False
    sim = Simulation(
        [model], dt=1 / 120, sweeps=5, gravity=(0, 0, 0),
        solver_options=SolverSettings(inner=10, affine_bodies=True),
    )
    owner = sim.solvers[0]
    # The public model requires positive stiffness; set the explicit zero-stiffness
    # experimental control directly before graph capture.
    owner.rigid_data.parameters[0, 0, 10] = 0
    directory = artifact_directory()
    manifest = json.loads((directory / "manifest.json").read_text())
    required = {
        ("assembly.bsr.affine.assemble", (False,)),
        ("solver.pcg.pcg", (12,)),
    }
    checked = set()
    for entry in manifest["kernels"].values():
        key = entry["operation"], tuple(entry["choices"])
        if key in required:
            assert b".f64" not in (directory / entry["file"]).read_bytes(), key
            checked.add(key)
    assert checked == required
    sim.enable_graph()
    for _ in range(240):
        sim.step()
    q = owner.rigid_data.committed.numpy()[0]
    A = q[:, 3:].reshape(2, 3, 3).transpose(0, 2, 1)
    strain = np.linalg.norm(A.transpose(0, 2, 1) @ A - np.eye(3), axis=(1, 2))
    diagnostic = owner.pcg.assembly.diagnostic.numpy()
    report = dict(
        frames=240, dt=1 / 120, outer=5, pcg=10, state_dofs=12,
        graph_replay=True, error=diagnostic.tolist(),
        strain_without_orthogonality=float(strain[0]),
        strain_with_orthogonality=float(strain[1]),
        determinants=np.linalg.det(A).tolist(), fp64_in_device=False,
    )
    Path("build/abd-complete/dynamics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)
    assert not diagnostic.any()
    assert strain[0] > 0.1
    assert strain[1] < 1e-3
    assert np.all(np.linalg.det(A) > 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case",
        choices=(
            "all",
            "joint_geometry",
            "state",
            "diagonal",
            "pcg",
            "joint_assembly",
            "dat",
            "dynamics",
        ),
        default="all",
    )
    args = parser.parse_args()
    Path("build/abd-complete").mkdir(parents=True, exist_ok=True)
    checks = (
        check_joint_geometry,
        check_state,
        check_diagonal,
        check_pcg,
        check_joint_assembly,
        check_dat,
        check_dynamics,
    )
    for check in checks:
        if args.case == "all" or check.__name__ == "check_" + args.case:
            check()


if __name__ == "__main__":
    main()
