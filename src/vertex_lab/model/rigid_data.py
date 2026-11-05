"""Rigid body state storage shared by runtime algorithms."""
from __future__ import annotations

from typing import TYPE_CHECKING
from vertex_lab.common import runtime as gpu
from vertex_lab.solver.data import DualStateData

if TYPE_CHECKING:
    from tvm.tirx import Buffer

class RigidBodyStateData(DualStateData[gpu.Tensor]):
    points: gpu.Tensor | Buffer | None
    curve: gpu.Tensor | Buffer | None
    committed: gpu.Tensor | Buffer | None
    prior: gpu.Tensor | Buffer | None
    inertia: gpu.Tensor | Buffer | None
    motion: gpu.Tensor | Buffer | None
    factor: gpu.Tensor | Buffer | None
    basis: gpu.Tensor | Buffer | None
    direction: gpu.Tensor | Buffer | None
    mode: gpu.Tensor | Buffer
    ranges: gpu.Tensor | Buffer
    partial: gpu.Tensor | Buffer
    inverse: gpu.Tensor | Buffer
    mass_matrix: gpu.Tensor | Buffer
    diagonal: gpu.Tensor | Buffer
    rhs: gpu.Tensor | Buffer
    force: gpu.Tensor | Buffer
    chunks: gpu.Tensor | Buffer
    plane_tangent: gpu.Tensor | Buffer
    rdot: gpu.Tensor | Buffer | None
    params: gpu.Tensor | Buffer | None
    parameters: gpu.Tensor | Buffer | None
    initial_pose: gpu.Tensor | Buffer
    initial_twist: gpu.Tensor | Buffer

    @classmethod
    def native(cls, *, anchor, motion=None, curve=None, factor=None, prior=None):
        import tilelang.language as T

        state = cls.__new__(cls)
        state.anchor = T.Tensor(anchor, "float32")
        state.motion = T.Tensor(motion, "float32") if motion is not None else None
        state.curve = T.Tensor(curve, "float32") if curve is not None else None
        state.factor = T.Tensor(factor, "float32") if factor is not None else None
        state.prior = T.Tensor(prior, "float32") if prior is not None else None
        return state

    @classmethod
    def native_pcg(cls, worlds, bodies):
        import tilelang.language as T

        body = cls.__new__(cls)
        body.basis = T.Tensor((worlds, bodies, 12, 12), "float32")
        body.direction = T.Tensor((worlds, bodies, 12), "float32")
        return body

    @classmethod
    def native_pose(
        cls, worlds, bodies, width, *, committed=False, prior=False, trial=False
    ):
        import tilelang.language as T

        body = cls.__new__(cls)
        shape = (worlds, bodies, width)
        if committed:
            body.committed = T.Tensor(shape, "float32")
        if prior:
            body.prior = T.Tensor(shape, "float32")
        if trial:
            body.trial = T.Tensor(shape, "float32")
        return body

    @classmethod
    def native_motion(cls, worlds, bodies, dofs):
        import tilelang.language as T

        body = cls.__new__(cls)
        width = 12 if dofs == 12 else 7
        body.trial = T.Tensor((worlds, bodies, width), "float32")
        body.prior = T.Tensor((worlds, bodies, width), "float32")
        return body
