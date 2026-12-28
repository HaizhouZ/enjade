"""Host connectivity for topology edits and particle diagnostics."""

import numpy as np


ENERGY_STAGES = (
    "initial", "p2g", "gravity_wall", "diffusion", "tension",
    "projection", "advection", "shifting", "reaction",
)


def component_labels(size, a, b):
    """Label all vertices, including isolated ones, in first-vertex order."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    graph = coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(size, size))
    return connected_components(graph, directed=False)[1]


def components(points, distance):
    """Connected samples and counts for the caller's physical support distance."""
    from scipy.spatial import cKDTree

    a, b = cKDTree(points).query_pairs(distance, output_type="ndarray").T
    labels = component_labels(len(points), a, b)
    return labels, np.bincount(labels)
