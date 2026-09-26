"""CPU metadata checks only; no material evaluation, quantization, or solver."""

import numpy as np
from vertex_lab.storage_plan import build_storage_plan


def fixture(count):
    material = np.zeros((count, 5), np.float32)
    material[:, 0] = np.arange(count, dtype=np.float32)
    return dict(
        tri_materials=material,
        edge_bending_properties=np.zeros((0, 2), np.float32),
        tet_materials=np.zeros((0, 3), np.float32),
        tri_poses=np.zeros((count, 2, 2), np.float32),
        tri_areas=np.ones(count, np.float32),
        edge_rest_length=np.zeros(0, np.float32),
        edge_rest_angle=np.zeros(0, np.float32),
        tet_poses=np.zeros((0, 3, 3), np.float32),
    )


def decode(spec, ids, table, world, count):
    return table[world // 32, : spec.capacities[0] * 3, world % 32].reshape(-1, 3)[
        ids[world // 32, :count, world % 32]
    ]


def main():
    for count, dtype in (
        (0, "uint8"),
        (256, "uint8"),
        (257, "uint16"),
        (65536, "uint16"),
        (65537, "uint32"),
    ):
        p = fixture(count)
        spec, ids, table, _ = build_storage_plan([p])
        assert spec.id_dtype == dtype
        assert np.array_equal(
            decode(spec, ids, table, 0, count).view(np.uint32),
            p["tri_materials"][:, :3].copy().view(np.uint32),
        )
    p, q = fixture(4), fixture(4)
    p["tri_materials"][0, 1] = np.float32(-0.0)
    q["tri_materials"][:, 0] += 10
    spec, ids, table, meta = build_storage_plan([p, q])
    before = decode(spec, ids, table, 0, 4).copy()
    q["tri_materials"][1, 0] = 99
    newer, newids, newtable, newmeta = build_storage_plan([p, q])
    assert meta["input_sha256"] != newmeta["input_sha256"]
    assert np.array_equal(
        before.view(np.uint32), decode(newer, newids, newtable, 0, 4).view(np.uint32)
    )
    assert decode(newer, newids, newtable, 1, 4)[1, 0] == 99
    assert decode(spec, ids, table, 1, 4)[1, 0] == 11
    p["tri_areas"][0] = np.finfo(np.float32).max
    spec, _, _, _ = build_storage_plan([p])
    assert np.isfinite(np.float32(spec.scales[1]))
    p["tri_areas"][0] = np.nan
    try:
        build_storage_plan([p])
    except ValueError:
        pass
    else:
        raise AssertionError("Non-finite rest geometry accepted")
    print(
        "Metadata: exact bit reconstruction, independent edits, 8/16/32-bit IDs, empty fields, finite scales passed. No CPU physics executed."
    )


if __name__ == "__main__":
    main()
