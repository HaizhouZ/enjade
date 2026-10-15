"""Explicit-export sparse reference for the active grid BSR."""

import numpy as np
from scipy.sparse import bsr_matrix, diags


def matrix(owner):
    integration = owner.integration
    _, soft, nodes = integration.data.layout.numpy()
    operator = owner.operator
    rows = operator.rows[: 4 * nodes].numpy().reshape(-1, 4)
    count = int(rows[-1, 1])
    metadata = operator.metadata[:count].numpy()
    coefficients = operator.coefficients[: 9 * count].numpy()
    values = np.empty((count, 3, 3))
    for at, reference in enumerate(metadata[:, 1]):
        block = coefficients[(reference >> 2) : (reference >> 2) + 9].reshape(3, 3)
        values[at] = block.T if reference & 1 else block
    offsets = np.r_[rows[:, 0], count]
    result = bsr_matrix((values, metadata[:, 0], offsets), shape=(3 * nodes, 3 * nodes))
    inverse = operator.inverse[: 3 * nodes].numpy()
    free = np.zeros(3 * nodes, bool)
    for row in range(soft):
        free[3 * row : 3 * row + 3] = np.diag(inverse[3 * row : 3 * row + 3, :3]) > 0
    for body in range(owner.bodies):
        first = 3 * soft + 6 * body
        free[first : first + 6] = np.diag(inverse[first : first + 6]) > 0
    mask = diags(free.astype(float))
    return mask @ result @ mask
