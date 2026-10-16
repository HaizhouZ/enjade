"""Native storage, alias lifetime, streams and simulation without Torch or DLPack."""

# ruff: noqa: E402
import importlib.abc
import gc
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples")]


class NoFramework(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in ("torch", "tilelang", "tvm", "cuda"):
            raise ImportError("Forbidden runtime dependency: " + fullname)


sys.meta_path.insert(0, NoFramework())
import numpy as np
import tvm_ffi
from vertex_lab.common import runtime as gpu
from vertex_lab.common.packing import snapshot_storages
from vertex_lab.solver.runtime import Simulation
from franka_cloth import build


# The complete regression below must also work without the profiling extra.
with patch.object(gpu, "distribution", side_effect=gpu.PackageNotFoundError):
    with gpu.trace("optional marker"):
        assert gpu._nvtx() is None

properties = gpu.device_properties()
assert properties.max_threads_per_block > 0
assert properties.multi_processor_count > 0
free, total = gpu.memory_info()
assert 0 < free <= total


def no_interop(*args, **kwargs):
    raise AssertionError("DLPack interoperability was used")


tvm_ffi.from_dlpack = no_interop
gpu.Tensor.__dlpack__ = no_interop

# Offline compiler imports can replace FFI's registered Python Tensor class.
# New native storage and views must still expose the simulator's interface.
tvm_ffi.core._set_class_tensor(tvm_ffi.Tensor)
assert isinstance(gpu.zeros(1), gpu.Tensor)
source = np.arange(24, dtype=np.float32).reshape(3, 8)
x = gpu.tensor(source)
try:
    np.asarray(x)
except TypeError as exc:
    assert "explicit" in str(exc)
else:
    raise AssertionError("GPU storage silently downloaded by NumPy")
np.testing.assert_array_equal(gpu.tensor(x).numpy(), source)
address = x.data_ptr()
view = x[:, 2:4]
del x
assert view.allocation.data_ptr() == address
np.testing.assert_array_equal(view.numpy(), source[:, 2:4])
tvm_ffi.core._set_class_tensor(tvm_ffi.Tensor)
assert isinstance(view[0], gpu.Tensor)
assert view[:0].numpy().shape == (0, 2)
view.fill_(-1)
source[:, 2:4] = -1
np.testing.assert_array_equal(view.allocation.numpy(), source)

# Pitched fill preserves surrounding columns and records as one graph operation.
pitched = gpu.Graph()
with pitched.capture():
    view.fill_(13)
pitched.replay()
source[:, 2:4] = 13
np.testing.assert_array_equal(view.allocation.numpy(), source)

copied_view = gpu.empty(view.shape)
copy_graph = gpu.Graph()
with copy_graph.capture():
    assert not gc.isenabled()
    copied_view.copy_(view)
assert gc.isenabled()
copy_graph.replay()
np.testing.assert_array_equal(copied_view.numpy(), source[:, 2:4])
target = gpu.zeros_like(view.allocation)
target[:, 1:3].copy_(copied_view)
expected = np.zeros_like(source)
expected[:, 1:3] = source[:, 2:4]
np.testing.assert_array_equal(target.numpy(), expected)

producer, consumer = gpu.Stream(), gpu.Stream()
with gpu.stream(producer):
    view.allocation.fill_(7)
consumer.wait_stream(producer)
with gpu.stream(consumer):
    copied = view.allocation.clone()
consumer.synchronize()
np.testing.assert_array_equal(copied.numpy(), np.full_like(source, 7))

result = gpu.zeros(source.shape)
graph = gpu.Graph()
with graph.capture():
    result.copy_(view.allocation)
view.allocation.fill_(11)
graph.replay()
np.testing.assert_array_equal(result.numpy(), np.full_like(source, 11))

# TVM owns graph destruction and must discard both parent and conditional bodies
# after a Python exception, preserving the original exception and stream state.
aborted = gpu.Graph()
child = gpu.Stream()
before_abort = result.numpy()
try:
    aborted.replay()
except RuntimeError:
    pass
else:
    raise AssertionError("An uncaptured graph was launched")
try:
    with aborted.capture():
        with gpu.conditional("If", child):
            result.fill_(29)
            raise ValueError("capture aborted by caller")
except ValueError as error:
    assert str(error) == "capture aborted by caller"
else:
    raise AssertionError("Capture swallowed the caller's exception")
assert gc.isenabled()
for candidate in (aborted.stream, child):
    with gpu.stream(candidate):
        assert not gpu.is_current_stream_capturing()
np.testing.assert_array_equal(result.numpy(), before_abort)
with aborted.capture():
    with gpu.conditional("If", child):
        result.fill_(13)
aborted.replay()
np.testing.assert_array_equal(result.numpy(), np.full_like(source, 13))

invalidated = gpu.Graph()
try:
    with invalidated.capture():
        gpu.synchronize()  # Device synchronization is forbidden during capture.
except RuntimeError:
    pass
else:
    raise AssertionError("Invalid capture synchronization was accepted")
with gpu.stream(invalidated.stream):
    assert not gpu.is_current_stream_capturing()
with invalidated.capture():
    result.fill_(17)
invalidated.replay()
np.testing.assert_array_equal(result.numpy(), np.full_like(source, 17))

# A single strided outer row is contiguous; zero-fill must also work for FP64.
wide = gpu.full((2, 8), 0, dtype="float64")
wide[:1, :3].zero_()
np.testing.assert_array_equal(wide.numpy(), np.zeros((2, 8)))

saved = snapshot_storages([view, view.allocation, view.T])
assert len(saved) == 1
view.fill_(0)
for target, old in saved:
    target.copy_(old)
np.testing.assert_array_equal(view.allocation.numpy(), np.full_like(source, 11))

for worlds, concurrent in ((1, False), (3, True)):
    model, _ = build(15)
    sim = Simulation(
        [model.clone() for _ in range(worlds)],
        sweeps=2,
        batch_execution="concurrent" if concurrent else "serial",
    )
    before = [w.positions() for w in sim.worlds]
    sim.enable_graph()
    for w, q in zip(sim.worlds, before):
        np.testing.assert_array_equal(w.positions(), q)
    for _ in range(3):
        sim.step()
    for w in sim.worlds:
        assert np.isfinite(w.positions()).all()
        np.testing.assert_array_equal(w.positions(), sim.worlds[0].positions())
    sim.reset()
    sim.enable_graph()
    sim.step()

assert not any(
    n.split(".")[0] in ("torch", "tilelang", "tvm", "cuda") for n in sys.modules
)
print(
    "PASS: native Tensor, aliases, streams, graph replay, reset, concurrent worlds; no Torch, compiler, CUDA Python bindings or DLPack"
)
