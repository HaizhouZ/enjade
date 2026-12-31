"""Rigid body state storage shared by runtime algorithms."""

from __future__ import annotations

from typing import TypeVar

from cutlass import cute

from enjade.backend import runtime as gpu
from enjade.core.data import DualStateData
from enjade.core.state import Lifetime

RigidTensor = TypeVar("RigidTensor", gpu.Tensor, cute.Tensor)


class RigidBodyStateData[RigidTensor: (gpu.Tensor, cute.Tensor)](
    DualStateData[RigidTensor],
    lifetime=Lifetime.SOLVER,
    conditional=(
        "initial_pose initial_twist mass_matrix params rdot basis diagonal direction "
        "parameters rhs"
    ),
):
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
