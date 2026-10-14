"""Run native artifacts at varying sizes with compiler imports/processes forbidden."""

# ruff: noqa: E402
import argparse
import importlib.abc
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, "src")

p = argparse.ArgumentParser(__doc__)
p.add_argument("library", type=Path)
a = p.parse_args()


class NoCompiler(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] == "torch":
            # TVM FFI probes for an optional framework; model its absence.
            raise ImportError("Torch is unavailable")
        if fullname.split(".")[0] in ("tilelang", "tvm"):
            raise AssertionError("Runtime imported compiler: " + fullname)


def no_process(*args, **kwargs):
    raise AssertionError("Runtime started a subprocess")


sys.meta_path.insert(0, NoCompiler())
from vertex_lab.common import runtime as rt
import numpy as np
from vertex_lab.aot import Library
from vertex_lab.common.fields import Field

rt.checked(rt.cu.cudaFree(0))
assert not any(n.split(".")[0] in ("torch", "tilelang", "tvm") for n in sys.modules)
subprocess.Popen = no_process
library = Library(a.library)
# A second simulator may load the same library in one Python process.
second_library = Library(a.library)
rng = np.random.default_rng(31)
checks = []
for worlds, planes, nf, offset in ((1, 1, 17, 3), (8, 3, 137, 91)):
    f = rt.ones((worlds, nf), device="cuda")
    f[:, offset] = 0.0125
    plane = rt.tensor(rng.standard_normal(size=(worlds, planes, 4)).astype(np.float32))
    settings = rt.tensor(rng.standard_normal(size=(worlds, 14)).astype(np.float32))
    previous = rt.tensor(
        rng.standard_normal(size=(worlds, planes, 3)).astype(np.float32)
    )
    table = rt.empty((worlds, planes, 22), device="cuda")
    counts = rt.full((worlds,), 7, device="cuda", dtype=rt.int32)
    library.select("assembly.plane_store.plane_table_program")(
        f, plane, settings, previous, table, counts, offset
    )
    np.testing.assert_allclose(
        table[:, :, :3].numpy(), plane[:, :, :3].numpy(), rtol=1.3e-6, atol=1e-5
    )
    np.testing.assert_allclose(
        table[:, :, 4:7].numpy(), previous.numpy(), rtol=1.3e-6, atol=1e-5
    )
    np.testing.assert_allclose(
        table[:, :, 9].numpy(),
        np.broadcast_to((settings.numpy()[:, 12] / 0.0125)[:, None], (worlds, planes)),
        rtol=1.3e-6,
        atol=1e-5,
    )
    assert (counts.numpy() == 0).all()
    status = rt.zeros((worlds, 3), device="cuda", dtype=rt.int32)
    counts.fill_(planes)
    second_library.select("assembly.plane_store.plane_count_program")(counts, status)
    assert (status.numpy()[:, 1] == planes).all()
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

assert not any(n.split(".")[0] in ("torch", "tilelang", "tvm") for n in sys.modules)
