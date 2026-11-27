"""Contact-free native diagonal versus an independent material-block oracle."""
from pathlib import Path
import inspect
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src")]

import numpy as np
import cutlass
from cutlass import cute
from cutlass.runtime import make_fake_stream
import cuda.bindings.driver as cuda
from vertex_lab.assembly.bsr.runtime import soft_bulk
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field


def block(f, corner, kind):
    """Dense FP64 material diagonal block, independent of native reduction."""
    if kind == "membrane":
        p = np.array([int(corner == 1)-int(corner == 0),
                      int(corner == 2)-int(corner == 0)])
        m = np.array([[f[6], f[8]], [f[7], f[15]]]) @ p
        deformation = f[:6].reshape(2, 3).T
        area_gradient = f[9:15].reshape(2, 3).T @ m
        normal_metric = np.array([[f[27], f[28]], [f[28], f[29]]])
        direction = deformation @ m
        return f[17] * (
            f[16]*np.outer(area_gradient, area_gradient)
            + f[30]*(m @ m)*np.eye(3)
            - (m @ normal_metric @ m)*np.outer(f[24:27], f[24:27])
            + f[18]*((m @ m)*(deformation @ deformation.T)
                     + np.outer(direction, direction))
        ) if f[19] else np.zeros((3, 3))
    if kind == "bending":
        gradient = f[3*corner:3*corner+3]
        return f[12]*np.outer(gradient, gradient)
    gradients = f[9:18].reshape(3, 3)
    gradient = -gradients.sum(axis=0) if corner == 0 else gradients[corner-1]
    cofactor = f[18:27].reshape(3, 3).T @ gradient
    h = f[27]*(gradient @ gradient)*np.eye(3)+f[28]*np.outer(cofactor, cofactor)
    deformation = f[:9].reshape(3, 3)
    if f[29] > 0:
        for u in range(3):
            for v in range(u, 3):
                g = deformation[v]*gradient[u]+deformation[u]*gradient[v]
                h += f[29]*(1 if u == v else 2)*np.outer(g, g)
    return h


def tensor(value):
    return cute.runtime.from_dlpack(value).mark_layout_dynamic(leading_dim=value.ndim - 1)


def stream():
    return cuda.CUstream(gpu.current_stream().cuda_stream)


def check(tetrahedral):
    rng = np.random.default_rng(163)
    n, elements = 133, 41
    membranes = 13
    factors = rng.uniform(-.5, .5, (32, elements)).astype("float32")
    factors[16:20, :membranes] = [[2], [.7], [.4], [1]]
    factors[30, :membranes] = 3
    factors[12, membranes:] = 2
    factors[27:30, membranes:] = [[3], [2], [.2]]
    factors[31, membranes:] = np.arange(elements-membranes) % 2 if tetrahedral else 1
    incidence = [[] for _ in range(n)]
    expected = np.zeros((n, 3))
    for e in range(elements):
        kind = "membrane" if e < membranes else "bending" if factors[31, e] == 1 else "tetrahedron"
        for c, vertex in enumerate(rng.choice(n-4, 3 if e < membranes else 4, replace=False)):
            incidence[vertex].append(4*e+c)
            expected[vertex] += np.diag(block(factors[:, e].astype(float), c, kind))
    offsets = np.r_[0, np.cumsum([len(row) for row in incidence])].astype("int32")
    entries = np.array([code for row in incidence for code in row], "int32")
    mass = rng.uniform(.01, .1, n).astype("float32")
    mass[3] = 0
    flags = np.ones(n, "int32"); flags[2] = 0
    dt = np.float32(.01)
    header = np.zeros(65+n, "int32")
    header[Field.particle_flags] = 65
    header[65:] = flags
    header[Field.particle_mass] = 1
    header[Field.dt] = 0
    scalars = np.r_[dt, mass][None].astype("float32")
    expected += mass[:, None].astype(float)/float(dt)**2
    expected[(flags == 0) | (mass <= 0)] = 0
    output = gpu.empty((1, 3*(n+2)))
    output.fill_(-123)
    diagnostic = gpu.zeros((1, 3), dtype=gpu.int32)
    operands = {
        "data.bulk_diagonal": output,
        "data.factors": gpu.tensor(factors),
        "data.diagnostic": diagnostic,
        "integration.integers": gpu.tensor(header[None]),
        "integration.scalars": gpu.tensor(scalars),
        "material.offsets": gpu.tensor(offsets),
        "material.incidence": gpu.tensor(entries),
        "local.plan.tri_count": membranes,
    }
    values = [tensor(operands[name]) for name in (
        "integration.integers", "integration.scalars", "material.offsets",
        "material.incidence", "data.factors", "data.diagnostic", "data.bulk_diagonal",
    )]
    kernel = cute.compile(
        soft_bulk, *values, cutlass.Int32(0), cutlass.Boolean(False), make_fake_stream(),
        options="--gpu-arch sm_89",
    )
    kernel(*values, membranes, tetrahedral, stream())
    actual = output.numpy()[0, :3*n].reshape(n, 3)
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-5)
    np.testing.assert_array_equal(output.numpy()[0, 3*n:], -123)
    np.testing.assert_array_equal(diagnostic.numpy(), 0)
    np.testing.assert_array_equal(operands["data.factors"].numpy(), factors)
    # The soft-diagonal kernel has no contact, plane or prior-response operand.
    names = inspect.signature(soft_bulk).parameters
    assert not any("contact" in name or "plane" in name or "inverse" in name for name in names)
    # Invalid dynamic diagonal uses the assembly diagnostic, never an epsilon.
    broken = factors.copy(); broken[30, :membranes] = -1e9
    operands["data.factors"].copy_(broken)
    kernel(*values, membranes, tetrahedral, stream())
    assert diagnostic.numpy()[0, 0] != 0
    print(f"PASS native soft bulk tetrahedral={tetrahedral}: 133 vertices, dense material oracle, fixed/massless/empty rows, invalid diagonal diagnostic")


def check_rigid():
    from vertex_lab.model import body
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(164)
    count, worlds, soft = 35, 2, 3
    dt = .02
    rotations = Rotation.random(count*worlds, random_state=rng)
    pose = np.zeros((worlds, count, 7), "float32")
    pose[:, :, 3:] = rotations.as_quat()[:, [3, 0, 1, 2]].reshape(worlds, count, 4)
    params = np.zeros((worlds, count, 10), "float32")
    expected = np.zeros((worlds, count, 6))
    partial = np.zeros((worlds, count, 27), "float32")
    mode = np.arange(count, dtype="int32") % 3
    for w in range(worlds):
        for i in range(count):
            a = rng.normal(size=(3, 3))*.1
            inertia = a.T @ a + .02*np.eye(3)
            params[w, i] = np.r_[1+rng.random(), inertia.ravel()]
            # Evaluate the same rounded input independently in host arithmetic.
            r = Rotation.from_quat(pose[w, i, [4, 5, 6, 3]].astype(float)).as_matrix()
            expected[w, i, :3] = params[w, i, 0]/dt**2
            expected[w, i, 3:] = np.diag(r @ params[w, i, 1:].reshape(3, 3) @ r.T)/dt**2
            gram = rng.normal(size=(7, 6)); gram = gram.T @ gram
            partial[w, i, 6:] = gram[np.triu_indices(6)]
    header = np.zeros((worlds, 65), "int32")
    scalar = np.full((worlds, 1), dt, "float32")
    for joints in (False, True):
        kernel = cute.compile(
            body.body_bulk, *body.aot_arguments(body.body_bulk, (joints,)),
            options="--gpu-arch sm_89",
        )
        output = gpu.empty((worlds, 3*soft+6*count)); output.fill_(-123)
        diagnostic = gpu.zeros((worlds, 3), dtype=gpu.int32)
        args = {
            "integration.integers": gpu.tensor(header),
            "integration.scalars": gpu.tensor(scalar),
            "assembly.bulk_diagonal": output,
            "assembly.diagnostic": diagnostic,
            "assembly.displacement": gpu.zeros((soft + 2*count, 3, worlds)),
            "data.trial": gpu.tensor(pose),
            "data.params": gpu.tensor(params),
            "data.mass_matrix": gpu.empty((count, 10, worlds)),
            "data.mode": gpu.tensor(mode),
            "data.inertia": gpu.tensor(np.zeros((worlds, count, 12), "float32")),
            "joint_data.offsets": gpu.tensor(np.arange(count+1, dtype="int32")),
            "joint_data.entries": gpu.tensor(np.arange(count, dtype="int32")),
            "joint_data.partial": gpu.tensor(partial),
        }
        kernel(
            tensor(args["data.mode"]), tensor(args["integration.scalars"]),
            tensor(args["integration.integers"]), tensor(args["data.trial"]),
            tensor(args["data.params"]), tensor(args["data.mass_matrix"]),
            tensor(args["data.inertia"]),
            tensor(args["joint_data.offsets"]) if joints else None,
            tensor(args["joint_data.partial"]) if joints else None,
            tensor(args["joint_data.entries"]) if joints else None,
            tensor(args["assembly.diagnostic"]), tensor(args["assembly.bulk_diagonal"]),
            tensor(args["assembly.displacement"]), stream(),
        )
        answer = expected.copy()
        if joints:
            answer += partial[:, :, 6:][:, :, [0, 6, 11, 15, 18, 20]]
        answer[:, mode != 0] = 0
        np.testing.assert_allclose(output.numpy()[:, 3*soft:].reshape(worlds, count, 6),
                                   answer, rtol=2e-6, atol=2e-4)
        np.testing.assert_array_equal(output.numpy()[:, :3*soft], -123)
        np.testing.assert_array_equal(diagnostic.numpy(), 0)
        names = inspect.signature(body.body_bulk).parameters
        assert not any("contact" in name or name == "partial" for name in names)
        print(f"PASS native 6D bulk joints={joints}: two worlds, 35 rotated bodies, prescribed masking, no contact partial")


def check_affine():
    from vertex_lab.assembly.bsr import affine
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(165)
    worlds, count, soft = 2, 5, 3
    dt = np.float32(.02)
    pose = np.zeros((worlds, count, 12), "float32")
    params = np.zeros((worlds, count, 11), "float32")
    partial = np.zeros((worlds, count, 90), "float32")
    joint = np.zeros_like(partial)
    mode = np.arange(count, dtype="int32") % 3
    expected_basis = np.zeros((worlds, count, 12, 12))
    bulk = np.zeros_like(expected_basis)
    full = np.zeros_like(bulk)
    bulk_force = np.zeros((worlds, count, 12))
    full_force = np.zeros_like(bulk_force)
    for w in range(worlds):
        for i in range(count):
            A = Rotation.random(random_state=rng).as_matrix() + rng.normal(size=(3, 3))*.02
            pose[w, i, 3:] = A.T.ravel()
            A = pose[w, i, 3:].reshape(3, 3).T.astype(float)
            p = params[w, i]
            p[0], p[1:10], p[10] = 2, np.diag([.03, .04, .05]).ravel(), 2000
            moment = .5*np.trace(p[1:10].reshape(3, 3))*np.eye(3)-p[1:10].reshape(3, 3)
            metric = np.zeros((4, 4)); metric[0, 0] = p[0]; metric[1:, 1:] = moment
            mass = np.kron(metric, np.eye(3))/float(dt)**2
            basis = np.zeros((12, 12)); basis[:3, :3] = np.eye(3)
            for k in range(3):
                axis = np.eye(3)[k]
                skew = np.array([[0., -axis[2], axis[1]], [axis[2], 0., -axis[0]], [-axis[1], axis[0], 0.]])
                basis[3:, 3+k] = (skew @ A).T.ravel()
            strains = [np.diag(np.eye(3)[k]) for k in range(3)]
            for a, b in ((0, 1), (0, 2), (1, 2)):
                strain = np.zeros((3, 3)); strain[a, b] = strain[b, a] = 1/np.sqrt(2)
                strains.append(strain)
            for k, strain in enumerate(strains):
                basis[3:, 6+k] = np.linalg.solve(A.T, strain).T.ravel()
            expected_basis[w, i] = basis if mode[i] == 0 else np.eye(12)
            c = rng.normal(size=(8, 12)); contact = c.T @ c
            j = rng.normal(size=(5, 12)); joints = j.T @ j
            fc, fj = rng.normal(size=(2, 12))
            partial[w, i, :12], partial[w, i, 12:] = fc, contact[np.triu_indices(12)]
            joint[w, i, :12], joint[w, i, 12:] = fj, joints[np.triu_indices(12)]
            if mode[i] == 0:
                bulk[w, i] = basis.T @ (mass+joints) @ basis
                bulk[w, i, 6:, 6:] += 8*p[10]*np.eye(6)
                full[w, i] = bulk[w, i]+basis.T @ contact @ basis
                gradient = np.r_[np.zeros(3), (4*p[10]*A@(A.T@A-np.eye(3))).T.ravel()]
                bulk_force[w, i] = basis.T @ (fj-gradient)
                full_force[w, i] = bulk_force[w, i]+basis.T @ fc
    output = gpu.empty((worlds, 3*soft+12*count)); output.fill_(-123)
    diagonal = gpu.empty((worlds, count, 4, 4, 3, 3))
    rhs = gpu.empty((worlds, count, 12))
    inverse = gpu.empty((count, 12, 12, worlds)); inverse.fill_(-123)
    basis = gpu.empty((worlds, count, 12, 12))
    diagnostic = gpu.zeros((worlds, 3), dtype=gpu.int32)
    args = {
        "data.trial": gpu.tensor(pose), "data.inertia": gpu.tensor(pose.copy()),
        "data.parameters": gpu.tensor(params), "data.mode": gpu.tensor(mode),
        "data.diagonal": diagonal, "data.rhs": rhs, "data.inverse": inverse,
        "data.basis": basis, "data.ranges": gpu.tensor(np.arange(count+1, dtype="int32")),
        "data.partial": gpu.tensor(partial),
        "integration.integers": gpu.tensor(np.zeros((worlds, 65), "int32")),
        "integration.scalars": gpu.tensor(np.full((worlds, 1), dt, "float32")),
        "assembly.diagnostic": diagnostic, "assembly.bulk_diagonal": output,
        "assembly.displacement": gpu.zeros((soft + 4*count, 3, worlds)),
        "joint_data.offsets": gpu.tensor(np.arange(count+1, dtype="int32")),
        "joint_data.entries": gpu.tensor(np.arange(count, dtype="int32")),
        "joint_data.partial": gpu.tensor(joint),
    }
    def run(name, choices):
        function = getattr(affine, name)
        kernel = cute.compile(
            function, *affine.aot_arguments(function, choices), options="--gpu-arch sm_89"
        )
        common = [tensor(args[key]) for key in (
            "data.mode", "data.basis", "data.rhs", "data.diagonal", "data.inverse",
            "data.ranges", "data.partial",
        )]
        if name == "complete":
            kernel(*common, tensor(args["assembly.diagnostic"]), stream())
            return
        values = [tensor(args[key]) for key in (
            "data.trial", "data.parameters", "data.inertia",
        )] + common + [tensor(args[key]) for key in (
            "integration.integers", "integration.scalars", "assembly.diagnostic",
            "assembly.displacement", "joint_data.offsets", "joint_data.entries",
            "joint_data.partial",
        )]
        if name == "bulk":
            values.append(tensor(args["assembly.bulk_diagonal"]))
        kernel(*values, stream())
    def matrix():
        return diagonal.numpy().transpose(0, 1, 2, 4, 3, 5).reshape(worlds, count, 12, 12)
    run("bulk", (True,))
    np.testing.assert_allclose(basis.numpy(), expected_basis, rtol=2e-6, atol=3e-7)
    np.testing.assert_allclose(matrix(), bulk, rtol=5e-6, atol=2e-3)
    np.testing.assert_allclose(rhs.numpy(), bulk_force, rtol=2e-5, atol=2e-3)
    np.testing.assert_allclose(output.numpy()[:, 3*soft:].reshape(worlds, count, 12),
                               np.diagonal(bulk, axis1=-2, axis2=-1), rtol=3e-6, atol=2e-3)
    np.testing.assert_array_equal(output.numpy()[:, :3*soft], -123)
    # No bulk inverse is produced. Fixed-body inverse is cleared for its consumer.
    np.testing.assert_array_equal(inverse.numpy()[mode == 0], -123)
    run("complete", ())
    np.testing.assert_allclose(matrix(), full, rtol=5e-6, atol=2e-3)
    np.testing.assert_allclose(rhs.numpy(), full_force, rtol=3e-5, atol=2e-3)
    inverse_host = inverse.numpy().transpose(3, 0, 1, 2)
    for w in range(worlds):
        for i in np.flatnonzero(mode == 0):
            np.testing.assert_allclose(full[w, i] @ inverse_host[w, i], np.eye(12), rtol=2e-5, atol=1e-5)
    split_matrix, split_force = matrix().copy(), rhs.numpy().copy()
    run("assemble", (True,))
    np.testing.assert_allclose(matrix(), split_matrix, rtol=5e-6, atol=2e-3)
    np.testing.assert_allclose(rhs.numpy(), split_force, rtol=3e-5, atol=2e-3)
    np.testing.assert_array_equal(diagnostic.numpy(), 0)
    print("PASS native ABD bulk+contact completion: current basis, inertia/rigidity/joints, independent matrix/force/inverse, legacy assembly agreement")


if __name__ == "__main__":
    check(False)
    check(True)
    check_rigid()
    check_affine()
