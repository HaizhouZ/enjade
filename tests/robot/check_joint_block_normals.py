# ruff: noqa: E402
"""Near-contact interior EE normals from the first failed live Franka frame."""

from pathlib import Path

import numpy as np

from cutlass import cute
import cuda.bindings.driver as cuda
from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field


def check_case(name, pairs):
    fixture = np.load(Path(__file__).with_name("fixtures") / name)
    points = fixture["points"][0] if fixture["points"].ndim == 3 else fixture["points"]
    capacity = len(pairs)
    worlds = 4
    kind = pairs[0][0]
    header = np.zeros((worlds, 512), np.int32)
    header[:, Field.vertex_count] = 4
    header[:, Field.soft_vertex_count] = 4
    header[:, Field.reference] = 0
    header[:, Field.collision_thickness] = 12
    header[:, Field.dat_gamma] = 16
    header[:, Field.length_scale] = 17
    header[:, Field.dat_eps] = 18
    header[:, Field.dat_candidates] = 256
    header[:, Field.surface_tri_indices] = 128
    header[:, Field.surface_edge_indices] = 160
    queue = np.zeros((worlds, capacity, 2), np.int32)
    if kind == 0:
        header[:, 128:131] = pairs[0][2:5]
        queue[:, 0, :] = (pairs[0][1], 0)
    else:
        header[:, 160:168] = (-1, -1, *pairs[0][1:3], -1, -1, *pairs[0][3:5])
        for index, pair in enumerate(pairs):
            queue[:, capacity - 1 - index, :] = (0, 1) if pair[1:3] == pairs[0][1:3] else (1, 0)
    scalars = np.tile(np.r_[points.ravel(), np.zeros(4), .85, 1, 1e-6].astype(np.float32), (worlds, 1))
    sizes = np.zeros((worlds, 2), np.int32)
    sizes[:, kind] = capacity
    positions = np.broadcast_to(points.astype(np.float32), (worlds, 4, 3)).copy()
    settings = np.zeros((worlds, 2), np.float32)
    settings[:, 1] = 1
    values = dict(
        Anchor=gpu.zeros((worlds, 1, 12)), Motion=gpu.zeros((worlds, 1, 12)),
        I=gpu.tensor(header), F=gpu.tensor(scalars), Positions=gpu.tensor(positions),
        Settings=gpu.tensor(settings), D=gpu.zeros((worlds, 4, 3)),
        Factors=gpu.ones((worlds, 4)), Keys=gpu.zeros((worlds, capacity, 2), dtype="int32"),
        Curve=gpu.zeros((worlds, 1, 5)), Geometry=gpu.zeros((worlds, capacity, 10)),
        Coefficients=gpu.zeros((worlds, capacity, 8)), Previous=gpu.zeros((worlds, 4)),
        Next=gpu.ones((worlds, 4)), Status=gpu.zeros((worlds, 3), dtype="int32"),
        Active=gpu.zeros((worlds, capacity), dtype="int32"), ActiveCount=gpu.zeros((worlds,), dtype="int32"),
        Queue=gpu.tensor(queue), Sizes=gpu.tensor(sizes), SearchMotion=gpu.zeros((worlds, 4)),
    )
    names = ("Anchor", "Curve", "Motion", "Active", "ActiveCount", "Coefficients", "Geometry",
             "I", "D", "Factors", "Keys", "Positions", "F", "Settings", "Status", "Next",
             "Previous", "Queue", "Sizes", "SearchMotion")
    tensors = [cute.runtime.from_dlpack(values[name]).mark_layout_dynamic(
        leading_dim=values[name].ndim - 1) for name in names]
    programs().contact.dat_refine.scan_geometry(kind, False)(
        tensors[0], tensors[1], tensors[2], tensors[3], tensors[4], tensors[5], tensors[6], tensors[7], tensors[8], tensors[9], tensors[10], tensors[11], tensors[12], tensors[13], tensors[14], tensors[15], tensors[16], tensors[17], tensors[18], tensors[19],
        0, cuda.CUstream(gpu.current_stream().cuda_stream),
    )
    status = values["Status"].numpy()
    assert not status[:, 2].any()
    assert np.all(status[:, 0] == capacity)
    repaired = values["Geometry"].numpy()[:, :, :3]
    p = points.astype(float)
    if pairs[0][0] == 1:
        normal = np.cross(p[1] - p[0], p[3] - p[2])
        normal /= np.linalg.norm(normal)
        normal *= np.sign((p[0] - p[2]) @ normal)
        normals = np.stack((normal, -normal))
    else:
        normal = np.cross(p[2] - p[1], p[3] - p[1])
        normal /= np.linalg.norm(normal)
        normal *= np.sign((p[0] - p[1]) @ normal)
        normals = normal[None]
    expected = np.broadcast_to(normals, repaired.shape)
    # Queue publication may reorder the two independent edge pairs.
    for actual_rows, expected_rows in zip(repaired, expected):
        actual_rows = actual_rows[np.lexsort(actual_rows.T[::-1])]
        expected_rows = expected_rows[np.lexsort(expected_rows.T[::-1])]
        np.testing.assert_allclose(actual_rows, expected_rows, atol=2e-6, rtol=0)
    assert np.min(values["Coefficients"].numpy()[:, :, :4]) >= 0
    print(name, "4 worlds; no false separation violation")


def main():
    check_case("joint_block_ee_normals.npz", [[1, 0, 1, 2, 3], [1, 2, 3, 0, 1]])
    check_case("joint_block_vt_normal.npz", [[0, 0, 1, 2, 3]])


if __name__ == "__main__":
    main()
