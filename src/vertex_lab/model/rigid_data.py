"""Rigid body state storage shared by runtime algorithms."""
from __future__ import annotations

from typing import Generic, TypeVar
from cutlass import cute
from vertex_lab.common import runtime as gpu
from vertex_lab.solver.data import DualStateData

RigidTensor = TypeVar("RigidTensor", gpu.Tensor, cute.Tensor)

class RigidBodyStateData(DualStateData[RigidTensor], Generic[RigidTensor]):
    points: RigidTensor
    curve: RigidTensor
    committed: RigidTensor
    prior: RigidTensor
    inertia: RigidTensor
    motion: RigidTensor
    factor: RigidTensor
    basis: RigidTensor
    direction: RigidTensor
    mode: RigidTensor
    ranges: RigidTensor
    partial: RigidTensor
    inverse: RigidTensor
    mass_matrix: RigidTensor
    diagonal: RigidTensor
    rhs: RigidTensor
    force: RigidTensor
    chunks: RigidTensor
    plane_tangent: RigidTensor
    rdot: RigidTensor
    params: RigidTensor
    parameters: RigidTensor
    initial_pose: RigidTensor
    initial_twist: RigidTensor
