"""Independent HiGHS oracle and DAT block partition for production tests."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass
class Problem:
    robot: np.ndarray
    other: np.ndarray
    bound: np.ndarray
    reward: np.ndarray
    tolerance: np.ndarray

    @property
    def matrix(self):
        return np.column_stack((self.robot, self.other))

    def optimum(self):
        result = linprog(
            -self.reward,
            A_ub=self.matrix,
            b_ub=self.bound,
            bounds=(0, 1),
            method="highs",
        )
        if not result.success:
            raise ValueError(result.message)
        return result.x


@dataclass
class Block:
    indices: np.ndarray
    rows: np.ndarray
    matrix: np.ndarray
    opening: np.ndarray
    share: np.ndarray


def blocks(matrix, groups):
    """Prepare only local rows; a group is a joint tree or one scalar owner."""
    closing = np.maximum(matrix, 0)
    opening = np.maximum(-matrix, 0)
    total = closing.sum(axis=1)
    seen = np.concatenate(groups)
    if not np.array_equal(np.sort(seen), np.arange(matrix.shape[1])):
        raise ValueError("Every acceptance variable must have exactly one block")
    result = []
    for indices in groups:
        mass = closing[:, indices].sum(axis=1)
        rows = np.flatnonzero(mass > 0)
        share = mass[rows] / total[rows]
        local = closing[rows][:, indices] - share[:, None] * opening[rows][:, indices]
        result.append(Block(indices, rows, local, opening[rows][:, indices], share))
    return result
