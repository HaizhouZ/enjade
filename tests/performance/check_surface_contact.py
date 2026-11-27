"""GPU coverage ignores volume interiors; the material DOFs remain present."""

# ruff: noqa: E402, E741
import sys

sys.path[:0] = ["src"]
from vertex_lab.aot.dispatch import programs

sys.path.insert(0, ".")
import numpy as np
from cuda.bindings import driver as cuda
from cutlass import cute

from vertex_lab.common import runtime as rt
from vertex_lab.common.fields import Field
from vertex_lab.model.scene import Model
from vertex_lab.solver.runtime import World
from vertex_lab.solver.data import IntegrationData
from vertex_lab.model.data import TransitionPhase
from vertex_lab.contact.data import SearchData
from vertex_lab.contact.runtime_dat import SearchCoverageAlgo

q = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0.2, 0.2, 0.2]], np.float32)
tets = [[0, 2, 1, 4], [0, 1, 3, 4], [0, 3, 2, 4], [1, 2, 3, 4]]
for t in tets:
    if np.linalg.det((q[t[1:]] - q[t[0]]).T) < 0:
        t[0], t[1] = t[1], t[0]
m = Model.mesh(q, tets=tets)
w = World(m)
I = w.integers.view(1, -1)
Q = w.position_data.view(1, -1, 3)
D = rt.zeros_like(Q)
assert w.n == 5
mask = I[
    0,
    int(w.header[Field.collision_vertex_mask]) : int(
        w.header[Field.collision_vertex_mask]
    )
    + w.n,
]
assert mask.tolist() == [1, 1, 1, 1, 0]
ids = I[
    0,
    int(w.header[Field.collision_vertices]) : int(w.header[Field.collision_vertices])
    + 4,
]
assert ids.tolist() == [0, 1, 2, 3]
settings = w.settings.view(1, 14)
saved = settings.clone()
control = rt.tensor([[0, 0, 1, 0, 0, 0]], device="cuda", dtype=rt.int32)
dirty = rt.zeros((1, 5), device="cuda", dtype=rt.int32)
partial = rt.zeros((1, 1, 2), device="cuda", dtype=rt.int32)
anchor = Q.clone()
delta = rt.zeros_like(Q)
motion = rt.zeros((1, 5), device="cuda")
cached = motion.clone()
curve = rt.zeros((1, 1, 1), device="cuda")
Q[0, 4, 2] = float(Q[0, 4, 2]) - 10
D[0, 4, 2] = -20
data = SearchData()
data.saved_settings, data.control, data.guard_partial = saved, control, partial
data.vertex_dirty, data.search_motion, data.cache_motion = dirty, motion, cached
data.anchor, data.search_delta, data.slack = anchor, delta, 0.001
integration = IntegrationData()
integration.integers, integration.positions = I, Q
integration.displacement, integration.settings = D, settings
integration.scalars = w.scalars.view(1, -1)
data.coverage = rt.zeros((1, 5, 2))
body_anchor = rt.zeros((1, 0, 7))
body_motion = rt.zeros((1, 0, 6))
guard = SearchCoverageAlgo(data, integration=integration)
def k(slack, force, dynamic_radius):
    programs().contact.dat_search.dat_guard_tiles(256, False, False)(
        cute.runtime.from_dlpack(body_anchor).mark_layout_dynamic(leading_dim=2),
        cute.runtime.from_dlpack(body_motion).mark_layout_dynamic(leading_dim=2),
        cute.runtime.from_dlpack(data.anchor).mark_layout_dynamic(leading_dim=2),
        cute.runtime.from_dlpack(data.cache_motion).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(data.control).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(data.coverage).mark_layout_dynamic(leading_dim=2),
        cute.runtime.from_dlpack(data.guard_partial).mark_layout_dynamic(leading_dim=2),
        cute.runtime.from_dlpack(data.saved_settings).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(data.search_delta).mark_layout_dynamic(leading_dim=2),
        cute.runtime.from_dlpack(data.search_motion).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(data.vertex_dirty).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(D).mark_layout_dynamic(leading_dim=2),
        cute.runtime.from_dlpack(I).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(Q).mark_layout_dynamic(leading_dim=2),
        cute.runtime.from_dlpack(integration.scalars).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(settings).mark_layout_dynamic(leading_dim=1),
        slack, force, dynamic_radius, cuda.CUstream(rt.current_stream().cuda_stream))
k(data.slack, guard.force, guard.dynamic_radius)
assert partial[0, 0, 0].item() == 0 and dirty[0, 4].item() == 0
Q[0, 0, 2] = float(Q[0, 0, 2]) - 0.1
k(data.slack, guard.force, guard.dynamic_radius)
assert partial[0, 0, 0].item() == 1 and dirty[0, 0].item() == 1
Q[0, 4, 2] = float(Q[0, 4, 2]) - 10
print("PASS surface query IDs; coverage ignores interior motion", flush=True)

# Surface DAT plane clipping must not constrain the interior material node.

Q.copy_(rt.tensor(q, device="cuda").view(1, 5, 3))
Q[:, :, 2] = Q.numpy()[:, :, 2] + np.float32(1)
F = w.scalars.view(1, -1)
ref = int(w.header[Field.reference])
F[:, ref : ref + 15].copy_(Q.reshape(1, 15))
D.zero_()
D[:, :, 2] = -2
factors = rt.ones((1, 5), device="cuda")
q32 = rt.zeros((5, 1, 4), device="cuda")
trial = rt.tensor(Q.numpy() + D.numpy())
accepted = Q.clone()
velocity = rt.zeros_like(Q)
status = rt.zeros((1, 3), dtype=rt.int32, device="cuda")
diag = rt.zeros_like(status)
table = rt.zeros((1, 1, 22), device="cuda")
table[0, 0, 2] = 1
programs().solver.dual_state_local_pcg.dual_state(TransitionPhase.ANCHOR_ACCEPT.value, 128)(
    cute.runtime.from_dlpack(diag).mark_layout_dynamic(leading_dim=1),
    cute.runtime.from_dlpack(q32).mark_layout_dynamic(leading_dim=2),
    cute.runtime.from_dlpack(anchor).mark_layout_dynamic(leading_dim=2),
    cute.runtime.from_dlpack(D).mark_layout_dynamic(leading_dim=2),
    cute.runtime.from_dlpack(factors).mark_layout_dynamic(leading_dim=1),
    cute.runtime.from_dlpack(I).mark_layout_dynamic(leading_dim=1),
    cute.runtime.from_dlpack(Q).mark_layout_dynamic(leading_dim=2),
    cute.runtime.from_dlpack(F).mark_layout_dynamic(leading_dim=1),
    cute.runtime.from_dlpack(status).mark_layout_dynamic(leading_dim=1),
    cute.runtime.from_dlpack(Q.clone()).mark_layout_dynamic(leading_dim=2),
    cute.runtime.from_dlpack(trial).mark_layout_dynamic(leading_dim=2),
    cute.runtime.from_dlpack(velocity).mark_layout_dynamic(leading_dim=2),
    cute.runtime.from_dlpack(table).mark_layout_dynamic(leading_dim=2),
    cuda.CUstream(rt.current_stream().cuda_stream))
assert Q[0, 4, 2].item() < 0, Q
assert np.all(Q.numpy()[0, :4, 2] >= 0), Q
print(
    "PASS DAT clips exterior plane crossing and leaves interior direction unchanged",
    flush=True,
)
