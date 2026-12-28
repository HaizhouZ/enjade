"""Material correspondence on two independently subdivided triangle meshes."""

from dataclasses import dataclass

import numpy as np


def _intersection(planes):
    # In parent barycentric coordinates each child coordinate must be
    # nonnegative. Clip the unit simplex against these six half planes.
    polygon = np.eye(3)
    for normal in planes:
        distance = polygon @ normal
        inside = distance >= -1.0e-12
        if inside.all():
            continue
        vertices = []
        for j, keep in enumerate(inside):
            if keep != inside[j - 1]:
                t = distance[j - 1] / (distance[j - 1] - distance[j])
                vertices.append(
                    polygon[j - 1] + np.clip(t, 0, 1) * (polygon[j] - polygon[j - 1])
                )
            if keep:
                vertices.append(polygon[j])
        if len(vertices) < 3:
            return
        polygon = np.array(vertices)
    for j in range(2, len(polygon)):
        piece = polygon[[0, j - 1, j]]
        if np.linalg.det(piece) > 1.0e-13:
            yield piece


@dataclass(frozen=True, eq=False)
class SurfacePairs:
    """Each interface triangle has two traces on the actual FEM faces.

    Geometry is immutable and shared by model clones. The transfer sequence
    describes how to move corner fields even across several edits between
    host steps. No particle or global vertex indices are stored here.
    """

    faces: np.ndarray
    shape: np.ndarray | None = None
    transfers: tuple = ()

    def __deepcopy__(self, memo):
        return self

    def __post_init__(self):
        self.faces.flags.writeable = False
        if self.shape is not None:
            self.shape.flags.writeable = False

    def subdivide(self, parents, basis):
        if np.array_equal(parents, np.arange(len(parents))) and np.all(
            basis == np.eye(3)
        ):
            return self
        children = [[] for _ in range(int(parents.max()) + 1)]
        for child, parent in enumerate(parents):
            children[parent].append(child)
        inverse = np.linalg.inv(basis)
        identity = np.eye(3)
        faces, shapes, source, weights = [], [], [], []
        for k, (a, b) in enumerate(self.faces):
            left, right = (identity, identity) if self.shape is None else self.shape[k]
            if len(children[a]) == len(children[b]) == 1:
                i, j = children[a][0], children[b][0]
                faces.append((i, j))
                shapes.append((left @ inverse[i], right @ inverse[j]))
                source.append(k)
                weights.append(identity)
                continue
            for i in children[a]:
                for j in children[b]:
                    traces = np.stack([left @ inverse[i], right @ inverse[j]])
                    for piece in _intersection(traces.transpose(0, 2, 1).reshape(6, 3)):
                        faces.append((i, j))
                        shapes.append(piece @ traces)
                        source.append(k)
                        weights.append(piece)
        ids = np.asarray(source)
        bary = np.asarray(weights)
        shape = np.asarray(shapes)
        # Preserve the integral of every piecewise linear history field.
        moment = np.zeros((len(self.faces), 3))
        np.add.at(moment, ids, np.linalg.det(bary)[:, None] * bary.sum(axis=1))
        if (
            not np.allclose(moment, 1, atol=1e-10, rtol=0)
            or not np.allclose(shape.sum(-1), 1, atol=1e-10, rtol=0)
            or np.min(shape) < -1.0e-10
        ):
            raise ValueError("Invalid subdivision of paired faces")
        shape = np.maximum(shape, 0)
        shape /= shape.sum(-1, keepdims=True)
        # Keep only changed rows. Ordered child runs let us reconstruct
        # the parent indices without retaining whole meshes across edits.
        changed = np.flatnonzero(
            (bary != identity).any(axis=(1, 2)) | (np.bincount(ids)[ids] > 1)
        )
        source = ids[changed]
        weights = bary[changed]
        changed.flags.writeable = source.flags.writeable = weights.flags.writeable = (
            False
        )
        update = (len(ids), changed, source, weights)
        return SurfacePairs(np.asarray(faces), shape, self.transfers + (update,))

    def refinements_from(self, old):
        start = len(old.transfers)
        if start > len(self.transfers) or any(
            a is not b for a, b in zip(old.transfers, self.transfers)
        ):
            raise ValueError("Expected a refinement of this material surface")
        for count, rows, source, bary in self.transfers[start:]:
            # Unchanged rows visit each parent once. In a split run only
            # the first child advances the parent index.
            step = np.ones(count, dtype=np.intp)
            step[rows[1:][source[1:] == source[:-1]]] = 0
            yield np.cumsum(step) - 1, rows, bary
