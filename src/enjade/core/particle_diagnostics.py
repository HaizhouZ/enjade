"""Host connectivity for particle diagnostics."""

import numpy as np
import numpy.typing as npt

ENERGY_STAGES = (
    "initial",
    "p2g",
    "gravity_wall",
    "diffusion",
    "tension",
    "projection",
    "advection",
    "shifting",
    "reaction",
)


def component_labels(
    size: int, a: npt.NDArray[np.intp], b: npt.NDArray[np.intp]
) -> npt.NDArray[np.int32]:
    """Label all vertices, including isolated ones, in first-vertex order."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    graph = coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(size, size))
    return connected_components(graph, directed=False)[1]


def components(
    points: npt.NDArray[np.generic], distance: float
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.intp]]:
    """Connected samples and counts for the caller's physical support distance."""
    from scipy.spatial import cKDTree

    pairs = cKDTree(np.asarray(points, dtype=np.float64)).query_pairs(
        distance, output_type="ndarray"
    )
    a, b = pairs.T
    labels = component_labels(len(points), a, b)
    return labels, np.bincount(labels)
