"""Native storage, alias lifetime, streams and simulation without runtime compilation."""

# ruff: noqa: E402
import gc
import argparse
import importlib.abc
import subprocess
import sys
import weakref
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "examples")]
parser = argparse.ArgumentParser(__doc__)
parser.add_argument("--storage-only", action="store_true")
args = parser.parse_args()


class NoFramework(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in ("torch", "tilelang", "tvm", "tvm_ffi"):
            raise ModuleNotFoundError("Forbidden runtime dependency: " + fullname, name=fullname)


sys.meta_path.insert(0, NoFramework())
import numpy as np
from cutlass import cute

from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu
from enjade.solver.runtime import Simulation, SimulationCfg

properties = gpu.device_properties()
assert properties.max_threads_per_block > 0
assert properties.multi_processor_count > 0
free, total = gpu.memory_info()
assert 0 < free <= total


def no_compilation(*args, **kwargs):
    raise AssertionError("Runtime compilation or subprocess")


cute.compile = no_compilation
subprocess.Popen = no_compilation

# Native storage and views retain the simulator's interface across DLPack calls.
assert isinstance(gpu.zeros(1), gpu.Tensor)
source = np.arange(24, dtype=np.float32).reshape(3, 8)
# Reusing descriptors must preserve external ownership without retaining Tensor.
temporary = gpu.tensor(source)
native = temporary.as_cute(1)
assert temporary.as_cute(1) is native
tensor_ref = weakref.ref(temporary)
storage_ref = weakref.ref(temporary._allocation)
del temporary
assert tensor_ref() is None
assert storage_ref() is not None
del native
gc.collect()
assert storage_ref() is None
temporary = gpu.tensor(source)[:, 1:]
pointer = temporary.cute_pointer
storage_ref = weakref.ref(temporary._allocation)
del temporary
assert storage_ref() is not None
copied = gpu.empty((3, 7))
programs().common.storage.copy.float32(
    pointer, copied.cute_pointer, 3, 7, 8, 1, 7, 1, gpu.current_stream().native_handle,
)
np.testing.assert_array_equal(copied.numpy(), source[:, 1:])
del pointer
gc.collect()
assert storage_ref() is None
x = gpu.tensor(source)
try:
    np.asarray(x)
except TypeError as exc:
    assert "explicit" in str(exc)
else:
    raise AssertionError("GPU storage silently downloaded by NumPy")
np.testing.assert_array_equal(gpu.tensor(x).numpy(), source)
address = x.data_ptr()
allocation = x[:]
view = allocation[:, 2:4]
del x
assert allocation.data_ptr() == address
np.testing.assert_array_equal(view.numpy(), source[:, 2:4])
assert isinstance(view[0], gpu.Tensor)
assert view[:0].numpy().shape == (0, 2)
view.fill_(-1)
source[:, 2:4] = -1
np.testing.assert_array_equal(allocation.numpy(), source)

# Pitched fill preserves surrounding columns and records as one graph operation.
pitched = gpu.Graph()
with pitched.capture():
    view.fill_(13)
pitched.replay()
source[:, 2:4] = 13
np.testing.assert_array_equal(allocation.numpy(), source)

copied_view = gpu.empty(view.shape)
copy_graph = gpu.Graph()
with copy_graph.capture():
    assert not gc.isenabled()
    copied_view.copy_(view)
assert gc.isenabled()
copy_graph.replay()
np.testing.assert_array_equal(copied_view.numpy(), source[:, 2:4])
target = gpu.zeros_like(allocation)
target[:, 1:3].copy_(copied_view)
expected = np.zeros_like(source)
expected[:, 1:3] = source[:, 2:4]
np.testing.assert_array_equal(target.numpy(), expected)

producer, consumer = gpu.Stream(), gpu.Stream()
with gpu.stream(producer):
    allocation.fill_(7)
consumer.wait_stream(producer)
with gpu.stream(consumer):
    copied = allocation.clone()
consumer.synchronize()
np.testing.assert_array_equal(copied.numpy(), np.full_like(source, 7))

# Record graphs concurrently and allocate on a different host thread during capture.
def check_thread_capture():
    first, second = gpu.Graph(), gpu.Graph()
    left = gpu.zeros(1)
    shared = gpu.zeros(1, dtype=gpu.int32)
    fill = gpu.BoundLaunch(programs().common.storage.fill.int32,
                           shared.cute_pointer, 1, 1, 1, 1, 23)
    producer.wait_stream(gpu.current_stream())
    active, finish = Event(), Event()
    initially_enabled = gc.isenabled()

    def capture_second():
        with gpu.stream(consumer):
            right = gpu.ones(1)
            with second.capture():
                right.fill_(2)
                fill()
                active.set()
                assert finish.wait(10)
                assert not gc.isenabled()
            second.replay()
            return right.numpy()

    with ThreadPoolExecutor(max_workers=1) as pool, gpu.stream(producer):
        try:
            with first.capture():
                left.fill_(3)
                fill()
                other = pool.submit(capture_second)
                assert active.wait(10)
        finally:
            finish.set()
        np.testing.assert_array_equal(other.result(), [2])
        np.testing.assert_array_equal(shared.numpy(), [23])
        shared.zero_()
        first.replay()
        np.testing.assert_array_equal(shared.numpy(), [23])
        np.testing.assert_array_equal(left.numpy(), [3])
    assert gc.isenabled() == initially_enabled


check_thread_capture()

result = gpu.zeros(source.shape)
graph = gpu.Graph()
with graph.capture():
    result.copy_(allocation)
allocation.fill_(11)
graph.replay()
np.testing.assert_array_equal(result.numpy(), np.full_like(source, 11))

# CUDA owns graph destruction and must discard both parent and conditional bodies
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
        with gpu.conditional(gpu.ConditionalMode.IF, child):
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
    with gpu.conditional(gpu.ConditionalMode.IF, child):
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

assert not {"torch", "tilelang", "tvm", "tvm_ffi"}.intersection(sys.modules)
if args.storage_only:
    print("PASS native storage, aliases, streams and graph lifetime; no runtime compilation")
    sys.exit(0)

from examples.franka_cloth import build

for worlds, concurrent in ((1, False), (3, True)):
    model, _ = build(15)
    sim = Simulation(
        model, num_envs=worlds,
        cfg=SimulationCfg(sweeps=2),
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
    n.split(".")[0] in ("torch", "tilelang", "tvm", "tvm_ffi") for n in sys.modules
)
print(
    "PASS: native Tensor, aliases, streams, graph replay, reset, concurrent worlds; no runtime compilation or Torch/TileLang/TVM"
)
