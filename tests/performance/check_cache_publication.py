"""Primary/secondary mask publication equals the full candidate vertex union."""

from functools import partial
import numpy as np

from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field
from vertex_lab.contact.runtime_dat import SearchPagesAlgo
from vertex_lab.contact.data import SearchData
from vertex_lab.solver.data import IntegrationData


def main():
    worlds, vertices, groups, pages, capacity = 3, 4097, 4, 8, 32
    triangles = np.array([[0, 1, 4096], [1024, 1025, 1026]], np.int32)
    edges = np.array([[0, 0, 64, 65], [0, 0, 2048, 2049]], np.int32)
    integers = np.zeros((worlds, 256), np.int32)
    integers[:, Field.surface_tri_indices] = 128
    integers[:, Field.surface_edge_indices] = 144
    integers[:, 128:134] = triangles.ravel()
    integers[:, 144:152] = edges.ravel()
    counts = np.array([[3, 0, 20, 1], [0, 2, 1, 17], [1, 1, 0, 0]], np.int32)
    raw = np.zeros((worlds, capacity, 4), np.int32)
    queue = np.zeros((worlds, capacity, 2), np.int32)
    expected = np.zeros((worlds, groups, 32), np.uint32)
    rng = np.random.default_rng(108)
    for w in range(worlds):
        rows = []
        for primary, count in enumerate(counts[w]):
            for ordinal in range(count):
                secondary = (
                    (ordinal * 31 + w) % vertices if primary < 2 else ordinal % 2
                )
                rows.append((primary, ordinal, secondary))
                ids = (
                    [*triangles[primary], secondary]
                    if primary < 2
                    else [*edges[primary - 2, 2:], *edges[secondary, 2:]]
                )
                for v in ids:
                    bucket = int(v) * 1024 // vertices
                    expected[w, primary, bucket // 32] |= np.uint32(1 << (bucket % 32))
        rng.shuffle(rows)
        for row, (primary, ordinal, secondary) in enumerate(rows):
            queue[w, row] = primary, ordinal
            raw[w, row] = primary, ordinal, row, secondary
    control = np.zeros((worlds, 6), np.int32)
    control[:, 0] = 1
    control[:, 1] = counts.sum(1)
    changed = np.ones((worlds, groups), np.int32)
    changed[2, 3] = 0
    expected[2, 3] = np.uint32(0xFFFFFFFF)
    values = dict(
        I=gpu.tensor(integers),
        Dirty=gpu.zeros((worlds, vertices), dtype="int32"),
        Control=gpu.tensor(control),
        Counts=gpu.tensor(counts),
        Heads=gpu.full((worlds, groups), -1, dtype="int32"),
        Lengths=gpu.zeros((worlds, groups), dtype="int32"),
        Changed=gpu.tensor(changed),
        Mask=gpu.full((worlds, groups, 32), -1, dtype="int32"),
        Pages=gpu.zeros((worlds, pages, 3), dtype="int32"),
        Free=gpu.tensor(np.tile(np.arange(pages, dtype=np.int32), (worlds, 1))),
        State=gpu.tensor(np.tile(np.array([pages, 0, 0], np.int32), (worlds, 1))),
        Failure=gpu.zeros((worlds, 3), dtype="int32"),
        Raw=gpu.tensor(raw),
        Queue=gpu.tensor(queue),
        Canonical=gpu.zeros((worlds, pages * 16, 4), dtype="int32"),
        Sizes=gpu.zeros((worlds, 2), dtype="int32"),
        triangles=2,
        capacity=capacity,
        jobs=2,
    )
    owner = SearchPagesAlgo.__new__(SearchPagesAlgo)
    owner.pages = SearchData()
    owner.integration = IntegrationData()
    owner.integration.integers, owner.integration.status = values["I"], values["Failure"]
    owner.integration.positions = gpu.zeros((worlds, vertices, 3))
    owner.jobs = values["jobs"]
    owner.pages.control, owner.pages.vertex_dirty = values["Control"], values["Dirty"]
    owner.pages.triangles, owner.pages.capacity = values["triangles"], values["capacity"]
    owner.pages.Raw, owner.pages.Queue = values["Raw"], values["Queue"]
    owner.pages.Counts, owner.pages.Sizes = values["Counts"], values["Sizes"]
    owner.pages.Canonical, owner.pages.Heads = values["Canonical"], values["Heads"]
    owner.pages.Lengths, owner.pages.Mask = values["Lengths"], values["Mask"]
    owner.pages.Changed, owner.pages.Pages = values["Changed"], values["Pages"]
    owner.pages.Free, owner.pages.State = values["Free"], values["State"]
    owner.pages.DependencyMask = gpu.zeros((worlds, 32), dtype="int32")
    owner.pages.node_dirty = gpu.zeros((worlds, vertices), dtype="int32")
    calls = (
        partial(owner._native_group_prefix_tiles, 256),
        partial(owner._native_group_prefix_offsets, 256, owner.pages.capacity, owner.pages.triangles),
        partial(owner._native_group_scatter, 128, owner.jobs, owner.pages.triangles),
    )
    graph = gpu.Graph()
    with graph.capture():
        for call in calls:
            call()
    graph.replay()
    np.testing.assert_array_equal(values["Failure"].numpy(), 0)
    np.testing.assert_array_equal(values["Mask"].numpy().view(np.uint32), expected)
    heads, page_data = values["Heads"].numpy(), values["Pages"].numpy()
    canonical = values["Canonical"].numpy()
    for w in range(worlds):
        for row in range(control[w, 1]):
            primary, ordinal = queue[w, row]
            page = heads[w, primary]
            for _ in range(ordinal // 16):
                page = page_data[w, page, 0]
            np.testing.assert_array_equal(
                canonical[w, page * 16 + ordinal % 16], raw[w, row]
            )
    print(
        "Cache publication: mixed VT/EE, empty groups, multi-page groups, three worlds pass"
    )


if __name__ == "__main__":
    main()
