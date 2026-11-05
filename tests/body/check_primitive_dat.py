"""Whole-shape DAT bounds against independent swept support evaluation."""

# ruff: noqa: E402, E741
import json
import sys
from pathlib import Path

sys.path[:0] = ["src", "tests/body"]
import numpy as np
import tilelang.language.common as T
from check_primitive_geometry import hull
from check_rigid import box

from vertex_lab.aot.backend import jit
from vertex_lab.common import runtime as rt
from vertex_lab.common.fields import Field
from vertex_lab.common.fields import ShapeField as S
from vertex_lab.contact.data import ContactCandidatesData, DATIterationData
from vertex_lab.contact.dat_refine import DATCandidateDetectionAlgo
from vertex_lab.contact.views import DATPairData
from vertex_lab.model.rigid_data import RigidBodyStateData
from vertex_lab.solver.data import IntegrationData
from vertex_lab.solver.runtime import World
from vertex_lab.model.body_model import rotation
from vertex_lab.model.scene import Model
from vertex_lab.model.primitive import Primitive


def context(I, F, Q, pose, motion, D, curve, factors, previous, next_):
    contact = DATCandidateDetectionAlgo.__new__(DATCandidateDetectionAlgo)
    contact.integration = IntegrationData(scalars=F, positions=Q, displacement=D,
                                          factors=factors)
    contact.candidates = ContactCandidatesData(I, None, None, None, None)
    contact.iteration = DATIterationData()
    contact.iteration.Previous, contact.iteration.Next = previous, next_
    contact.body = RigidBodyStateData.__new__(RigidBodyStateData)
    contact.body.anchor, contact.body.motion, contact.body.curve = pose, motion, curve
    return contact


@jit
def program():
    ni, nf, n, bodies = T.dynamic("ni nf n bodies")

    @T.prim_func
    def main(
        I: T.Tensor((1, ni), "int32"), F: T.Tensor((1, nf), "float32"),
        Q: T.Tensor((1, n, 3), "float32"), Pose: T.Tensor((1, bodies, 7), "float32"),
        Motion: T.Tensor((1, bodies, 6), "float32"), D: T.Tensor((1, n, 3), "float32"),
        Curve: T.Tensor((1, n, 5), "float32"), Normal: T.Tensor((3,), "float32"),
        Output: T.Tensor((9,), "float32"), Factors: T.Tensor((1, n), "float32"), Previous: T.Tensor((1, n + bodies), "float32"),
        Next: T.Tensor((1, n + bodies), "float32"), right: T.int32,
    ):
        contact = context(I, F, Q, Pose, Motion, D, Curve, Factors, Previous, Next)
        with T.Kernel(1, threads=32):
            if T.get_thread_binding() == 0:
                ids = T.alloc_local((4,), "int32")
                owners = T.alloc_local((4,), "int32")
                c = T.alloc_local((4,), "float32")
                gaps = T.alloc_local((4,), "float32")
                valid = T.alloc_local((1,), "bool")
                kind = T.alloc_local((1,), "int32")
                valid[0] = True
                contact.primitive_coefficients(0, 0, right, Normal, ids, owners, c, gaps, valid, kind)
                for h in T.unroll(4):
                    Output[h], Output[4 + h] = gaps[h], c[h]
                Output[8] = T.float32(valid[0])
                changed = T.alloc_local((1,), "bool")
                contact.accept(0, DATPairData(kind[0], c, gaps, owners), changed)
    return main


def exp(v):
    angle = np.linalg.norm(v)
    if angle == 0:
        return np.eye(3)
    axis = v / angle
    return rotation(np.r_[np.cos(angle / 2), np.sin(angle / 2) * axis])


def support(s, d):
    return s.support(d) if isinstance(s, Primitive) else s.vertices[s.support(d)]


def main():
    rng = np.random.default_rng(2941)
    kernel = program()
    cases = 0
    minimum = np.inf
    shapes = [
        Primitive.sphere(0.02),
        Primitive.box([0.02, 0.03, 0.06]),
        Primitive.capsule(0.02, 0.06),
        Primitive.cylinder(0.02, 0.06),
        hull(),
    ]
    for s in shapes:
        for scale in (1.0, 1000.0):
            for triangle in (False, True):
                bs = [box(center=(0, 0, 0)), box(center=(0.25 * scale, 0, 0))]
                for b in bs:
                    if isinstance(s, Primitive):
                        b.primitives = [Primitive(**s.to_dict())]
                    else:
                        b.convex_parts = [type(s)(**s.to_dict())]
                # Construct copies before scaling; do not mutate the test oracle.
                m = Model.mesh(
                    [
                        [0.25 * scale, -0.15 * scale, -0.15 * scale],
                        [0.25 * scale, 0.15 * scale, -0.15 * scale],
                        [0.25 * scale, 0, 0.2 * scale],
                    ],
                    [[0, 1, 2]],
                    bodies=bs,
                )
                for b in m.bodies:
                    for shape in (*b.primitives, *b.convex_parts):
                        shape.rescale(scale)
                n = len(m.rest)
                world = World(m)
                I, F = world.integers.numpy(), world.scalars.numpy()
                F[I[Field.length_scale]] = scale
                F[I[Field.dat_gamma]] = 0.8
                tri_offset = I[Field.surface_tri_indices]
                I[tri_offset:tri_offset + 3] = [0, 1, 2]
                if triangle:
                    I[I[Field.shape_geometry] + S.triangles] = 1
                    I[I[Field.vertex_body]:I[Field.vertex_body] + 3] = -1
                pose = np.array(
                    [[0, 0, 0, 1, 0, 0, 0], [0.25 * scale, 0, 0, 1, 0, 0, 0]],
                    np.float32,
                )
                q = m.rest.numpy().copy()
                q[:3] = (
                    np.array(
                        [[0.25, -0.15, -0.15], [0.25, 0.15, -0.15], [0.25, 0, 0.2]]
                    )
                    * scale
                )
                normal = np.array([-1, 0, 0], np.float32)
                for trial in range(6):
                    motion = rng.normal(size=(2, 6)).astype(np.float32)
                    motion[:, :3] *= 0.4 * scale
                    motion[:, 3:] *= 2
                    d = rng.normal(size=(n, 3)).astype(np.float32) * 0.2 * scale
                    curve = np.zeros((1, n, 5), np.float32)
                    tensors = [
                        rt.tensor(x, device="cuda")
                        for x in (
                            I[None],
                            F[None],
                            q[None],
                            pose[None],
                            motion[None],
                            d[None],
                            curve,
                            normal,
                        )
                    ]
                    out = rt.zeros(9, device="cuda")
                    prev = rt.ones((1, n + 2), device="cuda")
                    next_ = prev.clone()
                    kernel(*tensors, out, rt.ones((1, n)), prev, next_, -1 if triangle else 1)
                    coeff = out.numpy()
                    assert coeff[8] == 1, coeff
                    # Original two passes, with the same body-wide unknowns.
                    prev.copy_(next_)
                    kernel(*tensors, out, rt.ones((1, n)), prev, next_, -1 if triangle else 1)
                    factors = next_.numpy()[0]
                    aa = float(factors[n])
                    bb = float(factors[n + 1])
                    shape = (*m.bodies[0].primitives, *m.bodies[0].convex_parts)[0]
                    for t in np.linspace(0, 1, 51):
                        ra = exp(t * aa * motion[0, 3:])
                        pa = t * aa * motion[0, :3] + ra @ support(
                            shape, ra.T @ (-normal)
                        )
                        if triangle:
                            p = q[:3] + t * factors[:3, None] * d[:3]
                            gap = float(normal @ pa - np.max(p @ normal))
                        else:
                            rb = exp(t * bb * motion[1, 3:])
                            pb = (
                                pose[1, :3]
                                + t * bb * motion[1, :3]
                                + rb @ support(shape, rb.T @ normal)
                            )
                            gap = float(normal @ (pa - pb))
                        minimum = min(minimum, gap / scale)
                        assert gap >= -3e-6 * scale, (
                            getattr(s, "kind", "convex"),
                            triangle,
                            trial,
                            t,
                            gap,
                            coeff,
                            factors,
                        )
                    cases += 1
    result = dict(
        status="pass", cases=cases, samples_per_path=51, minimum_gap_m=minimum
    )
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "build/checks/primitive-dat.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    print(result, flush=True)


if __name__ == "__main__":
    main()
