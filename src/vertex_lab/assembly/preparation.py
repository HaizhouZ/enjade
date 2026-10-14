"""Device preparation of the unchanged compact material and BSR input ABI."""

from dataclasses import dataclass
from vertex_lab.aot.dispatch import kernel
from vertex_lab.common import runtime as gpu
from vertex_lab.common import preparation as device


def operation(name, *choices):
    return kernel("assembly.preparation_kernels." + name + "_program", *choices)


@dataclass(frozen=True)
class StorageSpec:
    nt: int
    ne: int
    nz: int


def build_compact_static_plan(payloads, integers, floats):
    counts = tuple(
        len(payloads[0][key]) for key in ("tri_indices", "edge_indices", "tet_indices")
    )
    metadata = gpu.zeros(10, dtype=gpu.int32)
    maxima = gpu.empty(14, dtype="float64")
    geometry_scale = gpu.empty(5)
    material_scale = gpu.empty((3, 6))
    operation("maxima")(
        integers, floats, gpu.tensor(counts, dtype=gpu.int32), maxima, metadata
    )
    operation("scales")(maxima, geometry_scale, material_scale)
    greps, mreps, gi, mi, records = [], [], [], [], []
    for kind, count in enumerate(counts):
        for geometry, representatives, inverses in (
            (True, greps, gi),
            (False, mreps, mi),
        ):
            width = ((5, 2, 9) if geometry else (3, 2, 3))[kind] * len(payloads)
            keys = gpu.empty((count, width), dtype=gpu.uint32)
            if count:
                operation("material_keys", kind, geometry)(
                    integers, floats, geometry_scale, keys
                )
            reps, inv = device.unique(keys, metadata, kind + (0 if geometry else 3))
            representatives.append(reps)
            inverses.append(inv)
        flags = gpu.empty(count, dtype=gpu.int32)
        result = gpu.empty((count, 7), dtype=gpu.int32)
        if count:
            operation("record_flags", kind)(integers[0], flags)
            prefix = device.scan(flags)
            operation("records", kind)(
                integers[0], flags, prefix, gi[kind], mi[kind], result, metadata
            )
        records.append(result)
    # Fixed-size allocation/error metadata only; no material/geometry/index export.
    sizes = metadata.numpy().tolist()
    if sizes[9] & 1:
        raise ValueError("Non-finite material or reference geometry")
    if sizes[9] & 2:
        raise ValueError("Rigid proxy in material")
    return dict(
        spec=StorageSpec(*counts),
        greps=[value[: sizes[k]] for k, value in enumerate(greps)],
        mreps=[value[: sizes[k + 3]] for k, value in enumerate(mreps)],
        gi=gi,
        records=[value[: sizes[k + 6]] for k, value in enumerate(records)],
        geometry_scale=geometry_scale,
        material_scale=material_scale,
        metadata=dict(
            id_dtype="uint16"
            if max(*counts, len(payloads[0]["reference"])) < 65535
            else "uint32"
        ),
    )


def material_plan(local, soft):
    local._run("tables")
    records = local.plan["records"]
    total = sum(len(r) for r in records)
    elements = gpu.empty((total, 17), dtype=gpu.uint32)
    offset = 0
    for kind in range(2):
        count = len(records[kind])
        if count:
            values = local.values
            operation("elements", kind)(
                records[kind],
                values[f"Geo{kind}"],
                values["Geo0Tail"]
                if kind == 0
                else values["Geo1"].view(-1)[: values["Geo1"].shape[0]].view(-1, 1),
                values[f"Mat{kind}"],
                values[f"Mat{kind}Tail"].view(gpu.uint32),
                values["GeometryScale"],
                values["MaterialScale"],
                elements[offset : offset + count],
            )
        offset += count
    corners = gpu.empty((4 * total, 2), dtype=gpu.uint32)
    pair_keys = gpu.empty((10 * total + soft, 2), dtype=gpu.uint32)
    codes = gpu.empty(len(pair_keys), dtype=gpu.int32)
    if total or soft:
        operation("topology_keys")(
            elements.view(gpu.int32), corners, pair_keys, codes, soft
        )
    offsets = gpu.zeros(soft + 1, dtype=gpu.int32)
    incidence = gpu.empty(3 * len(records[0]) + 4 * len(records[1]), dtype=gpu.int32)
    if total:
        operation("csr")(corners, device.order(corners), offsets, incidence)
    meta = gpu.zeros(3, dtype=gpu.int32)
    _, groups = device.unique(pair_keys, meta, 2, exclude_sentinel=True)
    pairs_count = int(meta.numpy()[2])
    pairs = gpu.empty((pairs_count, 2), dtype=gpu.int32)
    contributions = gpu.empty(pairs_count + 1, dtype=gpu.int32)
    sources = gpu.empty(len(pair_keys), dtype=gpu.int32)
    if len(pair_keys):
        permutation = device.order(pair_keys)
        flags = gpu.empty(len(pair_keys), dtype=gpu.int32)
        args = (
            pair_keys,
            permutation,
            codes,
            groups,
            flags,
            pairs,
            contributions,
            sources,
        )
        operation("pair_sources", "flags")(*args)
        prefix = device.scan(flags)
        operation("pair_sources", "publish")(
            pair_keys, permutation, codes, groups, prefix, pairs, contributions, sources
        )
    else:
        contributions.zero_()
    directed = gpu.empty((2 * pairs_count, 2), dtype=gpu.uint32)
    rows = gpu.zeros(soft + 1, dtype=gpu.int32)
    cols = gpu.empty(len(directed), dtype=gpu.int32)
    if pairs_count:
        operation("directed_keys")(pairs, contributions, directed)
        operation("csr")(directed, device.order(directed), rows, cols)
    operation("capacity")(rows, cols, meta)
    cols_count, reserved, _ = meta.numpy().tolist()
    return dict(
        elements=elements.view(gpu.uint8).view(-1),
        records=records,
        offsets=offsets,
        inc=incidence,
        pairs=pairs,
        sources=sources[: 6 * len(records[0]) + 10 * len(records[1])],
        contributions=contributions,
        material_rows=rows,
        material_cols=cols[:cols_count],
        static_capacity=reserved,
    )
