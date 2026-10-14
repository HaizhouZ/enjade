"""Exterior membership and allocation must not depend on interior refinement."""

# ruff: noqa: E402
import sys

sys.path[:0] = ["src"]
import numpy as np
from vertex_lab.model.model import Model, cloth
from vertex_lab.common.vertex_ordering import reorder_model

q = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0.2, 0.2, 0.2]], np.float32)
tets = [[0, 2, 1, 4], [0, 1, 3, 4], [0, 3, 2, 4], [1, 2, 3, 4]]
for t in tets:
    if np.linalg.det((q[t[1:]] - q[t[0]]).T) < 0:
        t[0], t[1] = t[1], t[0]
m = Model.mesh(q, tets=tets)
np.testing.assert_array_equal(m.collision_vertex_mask, [1, 1, 1, 1, 0])
coarse = Model.mesh(q[:4], tets=[[0, 1, 2, 3]])
assert coarse.contact_dofs == m.contact_dofs == 12
assert coarse.contact_capacity == m.contact_capacity
m.data["collision_vertex_mask"] = np.array([1, 0, 1, 1, 1], np.int32)
np.testing.assert_array_equal(m.collision_vertex_mask, [1, 0, 1, 1, 0])
reordered, order, inverse = reorder_model(m, "color_spatial")
np.testing.assert_array_equal(
    reordered.collision_vertex_mask[inverse], m.collision_vertex_mask
)
shell = cloth(5)
assert shell.collision_vertex_mask.sum() == 25
m.contact.capacity = 7
assert m.contact_capacity == 7
m.contact.capacity = -1
try:
    m.contact.validate()
except ValueError:
    pass
else:
    raise AssertionError("negative capacity accepted")
print(
    "PASS interior refinement, surface membership, explicit masks, reordering, capacity override"
)
