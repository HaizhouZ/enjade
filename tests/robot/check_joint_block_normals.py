# ruff: noqa: E402
"""Near-contact interior EE normals from the first failed live Franka frame."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "motosim"))
from dat_fixture import prepare_pairs_program

from vertex_lab.aot.backend import jit
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field


def check_case(name, pairs):
    fixture = np.load(Path(__file__).with_name("fixtures") / name)
    points = fixture["points"][0] if fixture["points"].ndim == 3 else fixture["points"]
    capacity = len(pairs)
    worlds = 4
    header = np.zeros((worlds, 512), np.int32)
    header[:, Field.reference] = 0
    header[:, Field.dat_gamma] = 12
    header[:, Field.length_scale] = 13
    header[:, Field.candidate_count] = capacity
    header[:, Field.dat_candidates] = 256
    header[:, 256 : 256 + 5 * capacity] = np.array(pairs).ravel()
    scalars = np.tile(np.r_[points.ravel(), 0.85, 1].astype(np.float32), (worlds, 1))
    geometry = np.zeros((worlds, capacity, 10), np.float32)
    geometry[:, :, :3] = fixture["normal"]
    values = dict(
        I=gpu.tensor(header),
        F=gpu.tensor(scalars),
        D=gpu.zeros((worlds, 4, 3)),
        Curve=gpu.zeros((worlds, 1, 5)),
        Geometry=gpu.tensor(geometry),
        Coefficients=gpu.zeros((worlds, capacity, 8)),
        Previous=gpu.zeros((worlds, 4)),
        Next=gpu.ones((worlds, 4)),
        Status=gpu.zeros((worlds, 3), dtype="int32"),
        Active=gpu.zeros((worlds, capacity), dtype="int32"),
        ActiveCount=gpu.zeros((worlds,), dtype="int32"),
        jobs=1,
    )
    program = jit(prepare_pairs_program)()
    program(
        *(
            values[name]
            for name in (
                "I",
                "F",
                "D",
                "Curve",
                "Geometry",
                "Coefficients",
                "Previous",
                "Next",
                "Status",
                "Active",
                "ActiveCount",
                "jobs",
            )
        )
    )
    assert not values["Status"].numpy().any()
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
    np.testing.assert_allclose(repaired, expected, atol=2e-6, rtol=0)
    assert np.min(values["Coefficients"].numpy()[:, :, :4]) >= 0
    print(name, "4 worlds; no false separation violation")


def main():
    check_case("joint_block_ee_normals.npz", [[1, 0, 1, 2, 3], [1, 2, 3, 0, 1]])
    check_case("joint_block_vt_normal.npz", [[0, 0, 1, 2, 3]])


if __name__ == "__main__":
    main()
