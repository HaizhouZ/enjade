"""Joint runtime state and constraint dispatch."""

from __future__ import annotations

from typing import TypeVar

from enjade.backend import runtime as gpu
from enjade.core.state import Lifetime, StateRecord

JointTensor = TypeVar("JointTensor")


class JointData[JointTensor](StateRecord, lifetime=Lifetime.SOLVER):
    count: int
    ids: JointTensor
    frames: JointTensor
    params: JointTensor
    control: JointTensor
    values: JointTensor
    multiplier: JointTensor
    cross: JointTensor
    response: JointTensor
    error: JointTensor
    partial: JointTensor
    offsets: JointTensor
    entries: JointTensor

    @classmethod
    def empty_topology(
        cls, bodies: int, rows: int, empty_offsets: gpu.Tensor
    ) -> JointData[gpu.Tensor]:
        joints = JointData[gpu.Tensor]()
        if bodies == 0:
            joints.entries = gpu.empty((0,), dtype=gpu.int32)
            joints.ids = joints.entries.view(0, 3)
            joints.offsets = empty_offsets[:1]
        else:
            joints.ids = gpu.zeros((rows, 3), dtype=gpu.int32)
            joints.offsets = gpu.zeros((bodies + 1,), dtype=gpu.int32)
            joints.entries = gpu.zeros((rows,), dtype=gpu.int32)
        return joints
