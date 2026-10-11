"""Run native artifacts at varying sizes with compiler imports/processes forbidden."""

# ruff: noqa: E402
import argparse
import importlib.abc
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, "src")
import torch
from vertex_lab.aot import Library

p = argparse.ArgumentParser(__doc__)
p.add_argument("library", type=Path)
a = p.parse_args()


class NoCompiler(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in ("tilelang", "tvm"):
            raise AssertionError("Runtime imported compiler: " + fullname)


def no_process(*args, **kwargs):
    raise AssertionError("Runtime started a subprocess")


torch.cuda.init()
assert not any(n == "tilelang" or n.startswith("tilelang.") for n in sys.modules)
sys.meta_path.insert(0, NoCompiler())
subprocess.Popen = no_process
library = Library(a.library)
# A second simulator may load the same library in one Python process.
second_library = Library(a.library)
torch.manual_seed(31)
checks = []
from vertex_lab.fields import Field

for worlds, soft, bodies in ((1, 17, 2), (3, 29, 1)):
    n, cap = soft + 3 * bodies, 37
    integer = torch.zeros(worlds, 60 + n, dtype=torch.int32, device="cuda")
    integer[:, Field.vertex_body] = 60
    integer[:, Field.soft_vertex_count] = soft
    integer[:, Field.body_count] = bodies
    integer[:, 60 : 60 + soft] = -1
    integer[:, 60 + soft :] = torch.arange(bodies, device="cuda").repeat_interleave(3)
    q = torch.randn(worlds, n, 3, device="cuda")
    pose = torch.randn(worlds, bodies, 7, device="cuda")
    ids = torch.randint(0, n, (worlds, 4, cap), device="cuda", dtype=torch.int32)
    weights = torch.randn(worlds, 4, cap, device="cuda")
    rows = torch.arange(cap, device="cuda", dtype=torch.int32)[None].repeat(worlds, 1)
    data = torch.randn(worlds, 16, cap, device="cuda")
    response = torch.randn(worlds, 5, cap, device="cuda")
    count = torch.zeros(worlds, 3, device="cuda", dtype=torch.int32)
    count[:, 1] = cap - 3
    direction = torch.randn(soft + 2 * bodies, 3, worlds, device="cuda")
    expected = response.clone()
    packed = ((0, 1, 2), (1, 3, 4), (2, 4, 5))
    for w in range(worlds):
        relative = torch.zeros(cap, 3, device="cuda")
        for h in range(4):
            vertices = ids[w, h].long()
            owners = integer[w, 60 + vertices].long()
            pv = torch.empty(cap, 3, device="cuda")
            mask = owners < 0
            pv[mask] = direction[vertices[mask], :, w]
            b = owners[~mask]
            pv[~mask] = direction[soft + 2 * b, :, w] + torch.cross(
                direction[soft + 2 * b + 1, :, w],
                q[w, vertices[~mask]] - pose[w, b, :3],
                dim=1,
            )
            relative += weights[w, h, :, None] * pv
        for i in range(3):
            value = torch.zeros(cap, device="cuda")
            for j in range(3):
                value += (
                    (i == j) * response[w, 3]
                    + response[w, 4] * data[w, 6 + packed[i][j]]
                ) * relative[:, j]
            expected[w, i, : cap - 3] = value[: cap - 3]
    library.resolve("tile_contact_action.contact_action_program", (False,))(
        integer,
        q.reshape(worlds, -1),
        pose,
        rows,
        ids,
        weights,
        data,
        response,
        count,
        direction,
        4,
    )
    torch.testing.assert_close(response, expected, atol=2e-5, rtol=1e-5)
    checks.append(dict(contact_worlds=worlds, soft=soft, bodies=bodies))
for worlds, planes, nf, offset in ((1, 1, 17, 3), (8, 3, 137, 91)):
    f = torch.ones(worlds, nf, device="cuda")
    f[:, offset] = 0.0125
    plane = torch.randn(worlds, planes, 4, device="cuda")
    settings = torch.randn(worlds, 14, device="cuda")
    previous = torch.randn(worlds, planes, 3, device="cuda")
    table = torch.empty(worlds, planes, 22, device="cuda")
    counts = torch.full((worlds,), 7, device="cuda", dtype=torch.int32)
    library["plane_table"](f, plane, settings, previous, table, counts, offset)
    torch.testing.assert_close(table[:, :, :3], plane[:, :, :3])
    torch.testing.assert_close(table[:, :, 4:7], previous)
    torch.testing.assert_close(
        table[:, :, 9], (settings[:, 12] / 0.0125)[:, None].expand(-1, planes)
    )
    assert (counts == 0).all()
    status = torch.zeros(worlds, 3, device="cuda", dtype=torch.int32)
    counts.fill_(planes)
    second_library["plane_count"](counts, status)
    assert (status[:, 1] == planes).all()
    checks.append(dict(plane_worlds=worlds, planes=planes, nf=nf))
from query_oracle import check_queries

checks.extend(check_queries(library))
from material_oracle import check_materials

checks.extend(check_materials(library))

# Existing independent plane and joint derivative oracles, native kernels only.
sys.path[:0] = ["tests/motosim", "tests/robot"]
from check_plane_dat import check as check_plane
from check_joints import main as check_joints


def dual_factory(worlds, n, ni, nf, layout, mode, planes=0):
    return lambda *args: library[f"dual_{mode}"](*args, planes)


def joint_state_factory(worlds, bodies, joints, nf, layout, mode):
    return lambda *args: library[f"joint_{mode}"](*args, layout[Field.dt])


def joint_contribute_factory(worlds, bodies, joints, soft_n, mode):
    return lambda *args: library[f"joint_contribute_{mode}"](*args, soft_n)


for worlds in (1, 8):
    for bodies in (0, 1):
        for planes in (0, 1, 2):
            check_plane(worlds, bodies, planes, dual_factory)
check_joints(joint_state_factory, joint_contribute_factory)
checks.append(dict(native_plane_and_joint_oracles=True))

print(
    json.dumps(
        dict(
            passed=checks,
            native_artifacts=len(library.functions),
            compiler_imports=0,
            subprocesses=0,
        )
    )
)
