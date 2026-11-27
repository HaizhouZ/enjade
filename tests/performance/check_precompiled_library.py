"""Run native artifacts at varying sizes with compiler imports/processes forbidden."""

# ruff: noqa: E402
import argparse
import importlib.abc
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "src")

p = argparse.ArgumentParser(__doc__)
p.add_argument("library", type=Path)
a = p.parse_args()
os.environ["VERTEX_KERNEL_LIBRARY"] = str(a.library.resolve())


class NoCompiler(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] == "torch":
            # Keep optional framework imports unavailable.
            raise ModuleNotFoundError("Torch is unavailable", name=fullname)
        if fullname.split(".")[0] in ("tilelang", "tvm", "tvm_ffi"):
            raise ModuleNotFoundError("Runtime compiler unavailable: " + fullname, name=fullname)


def no_process(*args, **kwargs):
    raise AssertionError("Runtime started a subprocess")


sys.meta_path.insert(0, NoCompiler())
try:
    __import__("tilelang")
except ModuleNotFoundError:
    pass
else:
    raise AssertionError("Compiler import guard did not reject TileLang")
import numpy as np
import cuda.bindings.driver as cuda
from cutlass import cute

from vertex_lab.aot import Library
from vertex_lab.aot.dispatch import programs, runtime_library
from vertex_lab.common import runtime as rt

rt.device_properties()
assert not any(n.split(".")[0] in ("torch", "tilelang", "tvm", "tvm_ffi") for n in sys.modules)
subprocess.Popen = no_process
cute.compile = no_process
library = runtime_library()
kernels = programs()
# A second simulator may load and bind the same library in one Python process.
second_library = Library(a.library)
second_kernels = sys.modules["vertex_lab.aot._native_programs"].bind(second_library)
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
    kernels.assembly.local.plane_table(
        *(cute.runtime.from_dlpack(value).mark_layout_dynamic(leading_dim=value.ndim - 1) for value in (plane, settings, f, previous, table, counts)),
        offset, cuda.CUstream(rt.current_stream().cuda_stream),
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
    second_kernels.assembly.local.plane_count(
        cute.runtime.from_dlpack(status).mark_layout_dynamic(leading_dim=1), cute.runtime.from_dlpack(counts).mark_layout_dynamic(leading_dim=0),
        cuda.CUstream(rt.current_stream().cuda_stream))
    assert (status.numpy()[:, 1] == planes).all()
    checks.append(dict(plane_worlds=worlds, planes=planes, nf=nf))
from query_oracle import check_queries

checks.extend(check_queries(kernels))
from material_oracle import check_materials

checks.extend(check_materials(kernels))

# The independent CPU oracles call only generated native exports.
from plane_native_oracle import check_plane
from joint_native_oracle import check_joints

for worlds in (1, 8):
    for bodies in (0, 1):
        for planes in (0, 1, 2):
            checks.append(check_plane(kernels, worlds, bodies, planes))
checks.append(check_joints(kernels))

print(
    json.dumps(
        dict(
            passed=checks,
            native_artifacts=len(library.kernels),
            compiler_imports=0,
            subprocesses=0,
        )
    )
)

assert not any(n.split(".")[0] in ("torch", "tilelang", "tvm", "tvm_ffi") for n in sys.modules)
