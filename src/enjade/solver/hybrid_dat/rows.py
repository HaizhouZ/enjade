from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from enjade.core.layout.joints import JointModel


type JointTables = tuple[
    list[list[int]], list[float | np.float32 | np.float64], NDArray[np.generic]
]


def joint_tables(joints: Sequence[JointModel], *, spatial: bool = True) -> JointTables:
    from enjade.core.layout.body_model import rotation
    from enjade.solver.hybrid_dat.joint_dat import JOINT_ROWS

    descriptors: list[list[int]] = []
    frames: list[float | np.float32 | np.float64] = []
    columns: list[NDArray[np.int64]] = []
    for joint in joints:
        parent, child = joint.parent, joint.child
        slide = joint.kind == "prismatic"
        scalar, rows = JOINT_ROWS[joint.kind]
        descriptors.append([parent, child, int(slide), len(columns), scalar, rows])
        # The world parent has no columns. Its coefficients are zero; using
        # the child as a valid placeholder lets owner packing merge both sides.
        if spatial:
            parent_owner = child if parent < 0 else parent
            cols = np.r_[7 * parent_owner + np.arange(7), 7 * child + np.arange(7)]
            columns.extend([cols] * rows)
        for position, quaternion in (
            (joint.parent_position, joint.parent_quaternion),
            (joint.child_position, joint.child_quaternion),
        ):
            axes = rotation(quaternion, dtype=np.float64, normalize=True)
            frames.extend([*position, *axes.T.ravel()])
    indices = np.asarray(columns)
    return descriptors, frames, indices
