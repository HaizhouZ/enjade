"""Independent support/distance oracles. Run with PYTHONPATH=src."""

import json
from pathlib import Path

import numpy as np
import cutlass
from cutlass import cute

from cutlass.cute import jit
import cuda.bindings.driver as cuda
from vertex_lab.common import runtime as rt
from vertex_lab.contact.views import ShapeStateData
from vertex_lab.contact.geometry import pair_distance
from vertex_lab.model.body_model import BodyModel, rotation
from vertex_lab.model.primitive import ConvexPolyhedron, Primitive
from vertex_lab.model.scene import Model


def shape_state(shapes, data, triangles, positions, pose):
    state = ShapeStateData()
    state.shapes = shapes
    state.data = data
    state.triangles = triangles
    state.positions = positions
    state.pose = pose
    return state


def distance_program():

    @cute.kernel
    def main(
        Shapes: cute.Tensor,
        Data: cute.Tensor,
        Vertices: cute.Tensor,
        Triangles: cute.Tensor,
        Q: cute.Tensor,
        Pose: cute.Tensor,
        Result: cute.Tensor,
        Status: cute.Tensor,
        Normals: cute.Tensor,
        right: cutlass.Int32,
        tolerance: cutlass.Float32,
    ):
        if cute.arch.thread_idx()[0] == 0:
            state = shape_state(Shapes, Data, Triangles, Q, Pose)
            pair_distance(
                state,
                Result,
                Status,
                0,
                0,
                0,
                right,
                Normals,
            )

    @cute.jit
    def launch(Shapes: cute.Tensor, Data: cute.Tensor, Vertices: cute.Tensor,
               Triangles: cute.Tensor, Q: cute.Tensor, Pose: cute.Tensor,
               Result: cute.Tensor, Status: cute.Tensor, Normals: cute.Tensor,
               right: cutlass.Int32, tolerance: cutlass.Float32, stream: cuda.CUstream):
        main(Shapes, Data, Vertices, Triangles, Q, Pose, Result, Status, Normals,
             right, tolerance).launch(grid=[1, 1, 1], block=[1, 1, 1], stream=stream)
    return launch


def hull():
    return ConvexPolyhedron(
        [
            [x, y, z]
            for x in (-0.02, 0.02)
            for y in (-0.02, 0.02)
            for z in (-0.02, 0.02)
        ],
        (
            [0, 1, 3, 2],
            [4, 6, 7, 5],
            [0, 4, 5, 1],
            [2, 3, 7, 6],
            [0, 2, 6, 4],
            [1, 5, 7, 3],
        ),
    )


def table(shapes):
    bodies = [
        BodyModel(
            [], [], 1.0, np.eye(3),
            primitives=() if isinstance(s, ConvexPolyhedron) else (s,),
            convex_parts=(s,) if isinstance(s, ConvexPolyhedron) else (),
        )
        for s in shapes
    ]
    return Model.mesh([], bodies=bodies).pack_shapes()


_compiled = {}


def evaluate(kernel, shapes, pose, right=1, q=None, tolerance=1e-7):
    integers, values, vertices = table(shapes)
    tri = np.array([[0, 1, 2]], np.int32)
    if q is None:
        q = np.zeros((3, 3), np.float32)
    tensors = [
        rt.tensor(a, device="cuda")
        for a in (
            integers,
            values,
            vertices,
            tri,
            np.asarray(q, np.float32)[None],
            np.asarray(pose, np.float32)[None],
        )
    ]
    out = rt.empty((1, 1, 7), device="cuda")
    status = rt.empty((1, 1, 2), dtype=rt.int32, device="cuda")
    normal = rt.empty((1, 1, 3), device="cuda")
    descriptors = [cute.runtime.from_dlpack(t).mark_layout_dynamic(leading_dim=t.ndim - 1)
                   for t in [*tensors, out, status, normal]]
    stream = cuda.CUstream(rt.current_stream().cuda_stream)
    signature = (kernel, *(tuple(t.shape) for t in [*tensors, out, status, normal]))
    if signature not in _compiled:
        _compiled[signature] = cute.compile(kernel, *descriptors, cutlass.Int32(right),
                                            cutlass.Float32(tolerance), stream)
    _compiled[signature](*descriptors, right, tolerance, stream)
    return (out.numpy().ravel(), status.numpy().ravel(), normal.numpy().ravel())


def main():
    kernel = distance_program()
    results = []
    shapes = [Primitive.sphere(0.02), Primitive.capsule(0.02, 0.01)]
    for shape in shapes:
        name = getattr(shape, "kind", "convex")
        for scale in (1.0, 1000.0):
            for angle in (0.0, 0.7):
                shape_copy = (
                    ConvexPolyhedron(**shape.to_dict())
                    if name == "convex"
                    else Primitive(**shape.to_dict())
                )
                shape_copy.rescale(scale)
                quaternion = np.array([np.cos(angle / 2), 0, 0, np.sin(angle / 2)])
                r = rotation(quaternion)
                offset = np.array([0.12, -0.08, 0.3]) * scale
                pose = np.array(
                    [
                        np.r_[offset, quaternion],
                        np.r_[offset + r @ [scale * 0.1, 0, 0], quaternion],
                    ]
                )
                out, status, normal = evaluate(
                    kernel, [shape_copy, shape_copy], pose, tolerance=1e-7 * scale
                )
                assert status[0] == 1, (name, scale, angle, out, status)
                np.testing.assert_allclose(
                    out[0], 0.06 * scale, atol=2e-6 * scale, rtol=0
                )
                # Independently evaluate both supporting planes on CPU.
                direction = r.T @ normal.astype(float)
                if name == "convex":
                    pa = shape_copy.vertices[shape_copy.support(-direction)]
                    pb = shape_copy.vertices[shape_copy.support(direction)]
                else:
                    pa, pb = (
                        shape_copy.support(-direction),
                        shape_copy.support(direction),
                    )
                gap = normal @ (pose[0, :3] + r @ pa - pose[1, :3] - r @ pb)
                assert -2e-7 * scale <= out[0] - gap <= 2e-7 * scale, (
                    name,
                    out[0],
                    gap,
                )
                np.testing.assert_allclose(np.linalg.norm(normal), 1, atol=1e-6, rtol=0)
                np.testing.assert_allclose(
                    out[1:4] - out[4:7], out[0] * normal, atol=2e-6 * scale, rtol=0
                )
                results.append(
                    dict(
                        shape=name,
                        scale=scale,
                        angle=angle,
                        distance=float(out[0]),
                        status=int(status[0]),
                    )
                )
    # Sphere versus triangle interior and a standalone point: analytic oracles.
    sphere = Primitive.sphere(0.02)
    pose = [[0, 0, 0.1, 1, 0, 0, 0]]
    q = [[-1, -1, 0], [1, -1, 0], [0, 1, 0]]
    for right, positions, expected in [(-1, q, 0.08), (-2, [[0, 0, 0]] * 3, 0.08)]:
        out, status, normal = evaluate(kernel, [sphere], pose, right=right, q=positions)
        assert status[0] == 1
        np.testing.assert_allclose(out[0], expected, atol=1e-7)
        np.testing.assert_allclose(out[4:7], [0, 0, 0], atol=1e-7)
        np.testing.assert_allclose(normal, [0, 0, 1], atol=1e-7)
        results.append(
            dict(
                shape="sphere-triangle" if right == -1 else "sphere-point",
                distance=float(out[0]),
                status=int(status[0]),
            )
        )
    # Capsule witnesses cover endpoint/face, parallel/edge and face crossing.
    capsule = Primitive.capsule(0.02, 0.05)
    horizontal = [2**-0.5, 0, 2**-0.5, 0]
    edge_triangle = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    for center, quaternion, triangle, distance, state in (
        ([0, 0, 0.1], [1, 0, 0, 0], q, 0.03, 1),
        ([0, 0, 0.1], horizontal, q, 0.08, 1),
        ([0.4, -0.1, 0.1], horizontal, edge_triangle, np.sqrt(0.02) - 0.02, 1),
        ([0, 0, 0.01], [1, 0, 0, 0], q, 0.0, 2),
    ):
        out, status, normal = evaluate(
            kernel, [capsule], [center + quaternion], right=-1, q=triangle
        )
        assert status[0] == state, (out, status)
        np.testing.assert_allclose(out[0], distance, atol=2e-7, rtol=0)
        if state == 1:
            np.testing.assert_allclose(
                out[1:4] - out[4:7], distance * normal, atol=2e-7, rtol=0
            )
        results.append(
            dict(shape="capsule-triangle", distance=float(out[0]), status=state)
        )
    # Overlap must be reported, not silently presented as a separated witness.
    out, status, normal = evaluate(
        kernel, [sphere, sphere], [[0, 0, 0, 1, 0, 0, 0], [0.01, 0, 0, 1, 0, 0, 0]]
    )
    assert status[0] == 2 and out[0] == 0
    np.testing.assert_array_equal(normal, [0, 0, 0])
    results.append(dict(shape="overlap", status=int(status[0])))
    path = Path("results/primitive-geometry-attempt/geometry.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            dict(scope="geometry only; no runtime integration", cases=results), indent=2
        )
        + "\n"
    )
    print(f"PASS: {len(results)} geometry cases; {path}")


if __name__ == "__main__":
    main()
