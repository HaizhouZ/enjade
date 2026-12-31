"""Host input must reach the owner's stream before its first consumer."""

import cuda.bindings.runtime as cudart
import numpy as np
import pytest

from enjade.backend import runtime as gpu
from enjade.interactions.contact.runtime import TreeBuildAlgo


def test_nonblocking_upload_then_immediate_consumer(monkeypatch: pytest.MonkeyPatch):
    rt = gpu.cudart
    handle = gpu.cuda_call(rt.cudaStreamCreateWithFlags, rt.cudaStreamNonBlocking)
    try:
        stream = gpu.Stream(handle=int(handle))
        calls: list[int] = []
        submit = rt.cudaMemcpyAsync

        def capture(
            dst: int,
            src: int,
            size: int,
            kind: cudart.cudaMemcpyKind,
            owner: int | cudart.cudaStream_t,
        ):
            if kind == rt.cudaMemcpyKind.cudaMemcpyHostToDevice:
                calls.append(int(owner))
            return submit(dst, src, size, kind, owner)

        monkeypatch.setattr(rt, "cudaMemcpyAsync", capture)
        with gpu.stream(stream):
            root = gpu.empty(3, dtype=gpu.int32)
            queue = gpu.full((7, 3), -1, dtype=gpu.int32)
            for leaves in (2124, 4932, 7626):
                host = np.array([0, leaves, 0], dtype=np.int32)
                root.copy_(host)
                queue[0].copy_(root)
                host.fill(-1)
                np.testing.assert_array_equal(queue[0].numpy(), [0, leaves, 0])
            assert calls == [int(handle)] * 3
    finally:
        gpu.cuda_call(rt.cudaStreamDestroy, handle)


def test_bvh_build_on_nonblocking_stream():
    rt = gpu.cudart
    handle = gpu.cuda_call(rt.cudaStreamCreateWithFlags, rt.cudaStreamNonBlocking)
    try:
        with gpu.stream(gpu.Stream(handle=int(handle))):
            rng = np.random.default_rng(42)
            positions = gpu.tensor(rng.uniform(size=(1161, 3)).astype(np.float32))
            faces = gpu.tensor(
                np.arange(2124 * 3, dtype=np.int32).reshape(-1, 3) % 1161
            )
            for _ in range(3):
                built = TreeBuildAlgo(positions, faces)
                tree = built.Tree.numpy(expected=np.int32)
                assert tree[0, 2] == len(tree)
                leaves = built.levels[0].numpy(expected=np.int32)
                np.testing.assert_array_equal(
                    np.sort(tree[leaves, 3]), np.arange(len(faces))
                )
    finally:
        gpu.cuda_call(rt.cudaStreamDestroy, handle)


def test_cpu_copy_does_not_synchronize_cuda(monkeypatch: pytest.MonkeyPatch):
    def unexpected():
        raise AssertionError("Host-only copy accessed a CUDA stream")

    monkeypatch.setattr(gpu, "current_stream", unexpected)
    src = gpu.tensor(np.arange(9, dtype=np.int32), device="cpu")
    dst = gpu.empty_like(src)
    dst.copy_(src)
    np.testing.assert_array_equal(dst.numpy(), src.numpy())


def test_conditional_capture_reuses_only_finished_siblings(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("ENJADE_POOL_CAPTURE_STREAMS", "1")
    branches = [gpu.conditional_stream() for _ in range(4)]
    source = gpu.zeros(1, dtype=gpu.int32)
    first, second, result = (gpu.empty_like(source) for _ in range(3))
    graph = gpu.Graph()

    def record_commands():
        with gpu.conditional(gpu.ConditionalMode.IF, branches[0]):
            parent = gpu.current_stream()
            with gpu.conditional(gpu.ConditionalMode.IF, branches[1]):
                child = gpu.current_stream()
                assert child is not parent
                first.copy_(source)
            with gpu.conditional(gpu.ConditionalMode.IF, branches[2]):
                assert gpu.current_stream() is child
                second.copy_(first)
        with gpu.conditional(gpu.ConditionalMode.IF, branches[3]):
            assert gpu.current_stream() is parent
            result.copy_(second)

    graph.capture(record_commands)
    for value in (3, 7):
        source.fill_(value)
        graph.replay()
        np.testing.assert_array_equal(result.numpy(), [value])


def test_successive_graph_forks_keep_both_predecessors():
    # The second fork reads both outputs of the first, with different
    # values on each branch. Changing the inputs detects stale data on replay.
    n = 65536
    source = gpu.zeros((2, n), dtype=gpu.int32)
    root, work, left, right, result = (gpu.empty_like(source) for _ in range(5))
    graph = gpu.Graph()

    def record_commands():
        root.copy_(source)
        gpu.independent(lambda: work[0].copy_(root[0]), lambda: work[1].copy_(root[1]))
        gpu.independent(lambda: left.copy_(work), lambda: right.copy_(work))
        result[0].copy_(left[1])
        result[1].copy_(right[0])

    graph.capture(record_commands)

    for i in (1, 2, 3):
        data = np.arange(2 * n, dtype=np.int32).reshape(2, n) * i
        source.copy_(data)
        graph.replay()
        np.testing.assert_array_equal(result.numpy(), data[::-1])
        np.testing.assert_array_equal(left.numpy(), data)
        np.testing.assert_array_equal(right.numpy(), data)
