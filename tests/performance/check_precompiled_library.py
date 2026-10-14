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
from vertex_lab.common.fields import Field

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
for worlds, planes, nf, offset in ((1, 1, 17, 3), (8, 3, 137, 91)):
    f = torch.ones(worlds, nf, device="cuda")
    f[:, offset] = 0.0125
    plane = torch.randn(worlds, planes, 4, device="cuda")
    settings = torch.randn(worlds, 14, device="cuda")
    previous = torch.randn(worlds, planes, 3, device="cuda")
    table = torch.empty(worlds, planes, 22, device="cuda")
    counts = torch.full((worlds,), 7, device="cuda", dtype=torch.int32)
    library.select("assembly.plane_store.plane_table_program")(
        f, plane, settings, previous, table, counts, offset
    )
    torch.testing.assert_close(table[:, :, :3], plane[:, :, :3])
    torch.testing.assert_close(table[:, :, 4:7], previous)
    torch.testing.assert_close(
        table[:, :, 9], (settings[:, 12] / 0.0125)[:, None].expand(-1, planes)
    )
    assert (counts == 0).all()
    status = torch.zeros(worlds, 3, device="cuda", dtype=torch.int32)
    counts.fill_(planes)
    second_library.select("assembly.plane_store.plane_count_program")(counts, status)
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
    return lambda *args: library.select("solver.dual_state.dual_state_program", mode)(
        *args, planes
    )


def joint_state_factory(worlds, bodies, joints, nf, layout, mode):
    return lambda *args: library.select("model.joint.joint_state_program", mode)(
        *args, layout[Field.dt]
    )


def joint_contribute_factory(worlds, bodies, joints, soft_n, mode):
    return lambda *args: library.select("model.joint.joint_contribute_program", mode)(
        *args, soft_n
    )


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
