# ruff: noqa: E402
"""Geometric oracles for the isolated Newton DAT adapter."""

import sys

sys.path[:0] = ["/home/harper/Apps/newton", "tests/motosim"]
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from newton_extended_dat import separate, fractions, corners, box_separation


class ExtendedDATGeometryTest(unittest.TestCase):
    def test_triangle_interior_intersection_detected(self):
        # All three vertices are outside: vertex-SDF-only checks would miss this.
        tri = np.array([[[-3.0, -3.0, 0.0], [3.0, -3.0, 0.0], [0.0, 3.0, 0.0]]])
        pose = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        n, hi, lo = separate(tri, pose, np.ones(3))
        self.assertLess(float(lo[0] - hi[0]), 0)

    def test_separating_plane_certifies_both_sides(self):
        rng = np.random.default_rng(18)
        points = np.array(
            [[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)]
        )
        for _ in range(40):
            pose = np.r_[
                rng.normal(size=3), Rotation.random(random_state=rng).as_quat()
            ]
            tri = rng.normal(size=(20, 3, 3)) * 0.1 + pose[:3] + [5.0, 0.0, 0.0]
            n, hi, lo = separate(tri, pose, np.ones(3))
            self.assertTrue(np.all(lo - hi > 0))
            np.testing.assert_allclose(
                (n @ corners(pose, points).T).max(1), hi, atol=1e-12
            )
            np.testing.assert_allclose((tri * n[:, None]).sum(2).min(1), lo, atol=1e-12)
            axis, b0, b1 = box_separation(
                pose, pose + np.array([5, 0, 0, 0, 0, 0, 0]), np.ones(3), np.ones(3)
            )
            self.assertGreater(b1 - b0, 0)

    def test_rotation_bound_for_entire_accepted_curve(self):
        rng = np.random.default_rng(19)
        for _ in range(200):
            r = rng.normal(size=3)
            omega = rng.normal(size=3)
            omega *= min(1.0, np.pi / np.linalg.norm(omega))
            n = rng.normal(size=3)
            n /= np.linalg.norm(n)
            translation = rng.normal(size=3)
            budget = np.array([rng.uniform(0.0, 0.8)])
            linear = np.array([n @ (translation + np.cross(omega, r))])
            quadratic = np.array([0.5 * np.dot(omega, omega) * np.linalg.norm(r)])
            a = fractions(budget, linear, quadratic)[0]
            for t in np.linspace(0, a, 30):
                displacement = (
                    t * translation + Rotation.from_rotvec(t * omega).apply(r) - r
                )
                self.assertLessEqual(n @ displacement, budget[0] + 1e-12)


if __name__ == "__main__":
    unittest.main()
