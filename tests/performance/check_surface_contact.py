"""GPU coverage ignores volume interiors; the material DOFs remain present."""

# ruff: noqa: E402, E741
import sys

sys.path[:0] = ["src"]
from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.common.launch import bind
from vertex_lab.common.fields import Field
import numpy as np
import torch
from vertex_lab.model.model import Model
from vertex_lab.solver.runtime import World

q = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0.2, 0.2, 0.2]], np.float32)
tets = [[0, 2, 1, 4], [0, 1, 3, 4], [0, 3, 2, 4], [1, 2, 3, 4]]
for t in tets:
    if np.linalg.det((q[t[1:]] - q[t[0]]).T) < 0:
        t[0], t[1] = t[1], t[0]
m = Model.mesh(q, tets=tets)
w = World(m, compact_assembly=True, sparse_apply=True)
I = w.args[0].view(1, -1)
Q = w.args[2].view(1, -1, 3)
D = torch.zeros_like(Q)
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
control = torch.tensor([[0, 0, 1, 0, 0, 0]], device="cuda", dtype=torch.int32)
dirty = torch.zeros((1, 5), device="cuda", dtype=torch.int32)
partial = torch.zeros((1, 1, 2), device="cuda", dtype=torch.int32)
anchor = Q.clone()
delta = torch.zeros_like(Q)
motion = torch.zeros((1, 5), device="cuda")
cached = motion.clone()
curve = torch.zeros((1, 1, 1), device="cuda")
Q[0, 4, 2] -= 10
D[0, 4, 2] = -20
k = bind(
    load_kernel("contact.search_guard.dat_guard_tiles_program", 256, False, False),
    views={0: (1, 5, 3), 1: (1, 5, 3), 6: (1, 14)},
    scalars=(0, 1),
)
k(
    Q,
    D,
    delta,
    motion,
    cached,
    anchor,
    settings,
    saved,
    dirty,
    control,
    partial,
    0.001,
    curve,
    I,
)
assert partial[0, 0, 0].item() == 0 and dirty[0, 4].item() == 0
Q[0, 0, 2] -= 0.1
k(
    Q,
    D,
    delta,
    motion,
    cached,
    anchor,
    settings,
    saved,
    dirty,
    control,
    partial,
    0.001,
    curve,
    I,
)
assert partial[0, 0, 0].item() == 1 and dirty[0, 0].item() == 1
Q[0, 4, 2] -= 10
plain = bind(
    load_kernel("contact.search_guard.guard_tiles_program", 128),
    views={0: (1, 5, 3), 2: (1, 14)},
    scalars=(0,),
)
plain(Q, anchor, settings, saved, dirty, control, partial, 0.001, I)
assert partial[0, 0, 0].item() == 0
print(
    "PASS packed surface query IDs; internal large displacement does not invalidate either search cache; exterior motion does",
    flush=True,
)

# Surface DAT plane clipping must not constrain the interior material node.

Q.copy_(torch.as_tensor(q, device="cuda").view(1, 5, 3))
Q[:, :, 2] += 1
F = w.args[1].view(1, -1)
ref = int(w.header[Field.reference])
F[:, ref : ref + 15].copy_(Q.reshape(1, 15))
D.zero_()
D[:, :, 2] = -2
factors = torch.ones((1, 5), device="cuda")
q32 = torch.zeros((5, 1, 4), device="cuda")
trial = Q + D
accepted = Q.clone()
velocity = torch.zeros_like(Q)
status = torch.zeros((1, 3), dtype=torch.int32, device="cuda")
diag = torch.zeros_like(status)
table = torch.zeros((1, 1, 22), device="cuda")
table[0, 0, 2] = 1
accept = bind(
    load_kernel("solver.dual_state.dual_state_program", "anchor_accept", 128),
    scalars=(1,),
)
accept(
    I, F, Q, D, factors, q32, trial, accepted, Q.clone(), velocity, status, diag, table
)
assert Q[0, 4, 2].item() < 0, Q
assert bool(torch.all(Q[0, :4, 2] >= 0)), Q
print(
    "PASS DAT clips exterior plane crossing and leaves interior direction unchanged",
    flush=True,
)
