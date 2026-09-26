"""Bounded GPU comparison and timing for independent-world compact storage.

No CPU solver, JIT, or profiling replay. Old packed data remain allocated as the
oracle/preparation input; byte savings reported separately from live allocation.
"""

import argparse
import ctypes as C
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time
import numpy as np
from profile_world_pack_cached import Driver, LOCAL, PREPARE
from check_compact_cached import generated_kernel, upload
from vertex_lab.packing import FLOAT, pack
from vertex_lab.storage_plan import build_storage_plan, MATERIALS
from vertex_lab.world_pack_plan import topology_plan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--profile",
        choices=[
            "original",
            "fp32",
            "fp16",
            "stream-fp32",
            "stream-fp16",
            "direct-fp32",
            "direct-address-fp32",
            "direct-records-fp32",
            "direct-prefetch-fp32",
            "direct-fp16",
            "direct-w16-fp32",
            "direct-w8-fp32",
            "direct-t64-fp32",
            "direct-t256-fp32",
        ],
    )
    parser.add_argument("--streamline", action="store_true")
    parser.add_argument("--direct", choices=["fp32", "fp16", "both"])
    parser.add_argument("--direct-scalar", action="store_true")
    parser.add_argument("--address", action="store_true")
    parser.add_argument("--records", action="store_true")
    parser.add_argument("--prefetch", action="store_true")
    parser.add_argument("--records-only", action="store_true")
    parser.add_argument("--world-tiles", action="store_true")
    parser.add_argument("--thread-tiles", action="store_true")
    parser.add_argument(
        "--active-worlds", type=int, choices=(64, 128, 256), default=256
    )
    parser.add_argument(
        "--positive-tet-damping",
        action="store_true",
        help="Numerical branch check only; modifies the test input, skips timing",
    )
    args = parser.parse_args()
    if args.prefetch and (args.direct != "fp32" or not args.records):
        parser.error("--prefetch requires --direct fp32 --records")
    lean_records = args.prefetch or args.records_only
    if args.records_only and (
        args.direct != "fp32" or not args.records or args.prefetch
    ):
        parser.error(
            "--records-only requires --direct fp32 --records without --prefetch"
        )
    precisions = ("fp32",) if lean_records else ("fp32", "fp16")
    if args.profile and args.profile.startswith("stream-") and not args.streamline:
        parser.error("--profile stream-* requires --streamline")
    direct_precisions = (
        ("fp32", "fp16")
        if args.direct == "both"
        else ((args.direct,) if args.direct else ())
    )
    if args.direct_scalar and "fp32" not in direct_precisions:
        parser.error("--direct-scalar requires --direct fp32 or both")
    if (
        args.profile
        and args.profile.startswith("direct-")
        and args.profile.rsplit("-", 1)[1] not in direct_precisions
    ):
        parser.error("--profile direct-* requires matching --direct")
    if args.world_tiles and "fp32" not in direct_precisions:
        parser.error("--world-tiles requires --direct fp32 or both")
    if args.profile and args.profile.startswith("direct-w") and not args.world_tiles:
        parser.error("--profile direct-w* requires --world-tiles")
    if args.thread_tiles and ("fp32" not in direct_precisions or args.world_tiles):
        parser.error("--thread-tiles requires --direct fp32/both without --world-tiles")
    if args.profile and args.profile.startswith("direct-t") and not args.thread_tiles:
        parser.error("--profile direct-t* requires --thread-tiles")
    if args.address and "fp32" not in direct_precisions:
        parser.error("--address requires --direct fp32 or both")
    if args.profile == "direct-address-fp32" and not args.address:
        parser.error("--profile direct-address-fp32 requires --address")
    if args.records and "fp32" not in direct_precisions:
        parser.error("--records requires --direct fp32 or both")
    if args.profile == "direct-records-fp32" and not args.records:
        parser.error("--profile direct-records-fp32 requires --records")
    active_packs = args.active_worlds // 32
    p = dict(np.load("data/native-probes/probe_110/sweep.npz"))
    if args.positive_tet_damping:
        if args.profile or not args.direct:
            parser.error(
                "Positive damping branch check requires --direct without profiling"
            )
        p["tet_materials"] = p["tet_materials"].copy()
        p["tet_materials"][:, 2] = np.float32(0.125)
    start_setup = time.perf_counter()
    worlds = []
    # Each world owns its coefficients, preserving the fixture's heterogeneous
    # material counts. Powers/rational factors here create a validation input;
    # neither dictionary construction nor kernels assume value equality.
    for world in range(256):
        q = dict(p)
        for name, _ in MATERIALS:
            q[name] = p[name].copy()
            q[name][:, :3] *= np.float32(1 + world / 1024)
        worlds.append(q)
    spec, ids, table, meta = build_storage_plan(worlds)
    if args.prefetch:
        # Permute dictionary addresses only: physical material values are unchanged.
        # Adjacent worlds now exercise distinct packed ID bytes.
        ibase = tbase = 0
        for count, capacity, (_, width) in zip(
            (spec.nt, spec.ne, spec.nz), spec.capacities, MATERIALS
        ):
            for world in range(256):
                wp, lane = divmod(world, 32)
                permutation = np.roll(np.arange(capacity), world % capacity)
                inverse = np.empty(capacity, np.int64)
                inverse[permutation] = np.arange(capacity)
                values = (
                    table[wp, tbase : tbase + capacity * width, lane]
                    .reshape(capacity, width)
                    .copy()
                )
                table[wp, tbase : tbase + capacity * width, lane] = values[
                    permutation
                ].ravel()
                ids[wp, ibase : ibase + count, lane] = inverse[
                    ids[wp, ibase : ibase + count, lane]
                ]
            ibase += count
            tbase += capacity * width
        meta["dictionary_layout"] = (
            "per-kind rows cyclically permuted by world; identical physical coefficients"
        )
    expected = json.loads(Path("results/storage-local-fp32.json").read_text())["spec"]
    if tuple(expected) != spec.constants():
        raise RuntimeError(
            ("Source specialization mismatch", expected, spec.constants())
        )
    build_seconds = time.perf_counter() - start_setup
    i, f = pack(p)
    plan = topology_plan(p)
    d = Driver()
    try:
        d.call("cuStreamCreate", C.byref(d.stream), C.c_uint(1))
        original, prepare = d.kernel(LOCAL), d.kernel(PREPARE)
        kernels, resources = {}, {}
        for precision in precisions:
            kernels[precision], resources[precision] = generated_kernel(
                d, f"results/storage-local-{precision}"
            )
            assert resources[precision]["local_bytes"] == 0
            assert (
                "cp_async_wait<1>"
                in Path(f"results/storage-local-{precision}.cu").read_text()
            )
        smem = {"original": 9216, "fp32": 9216, "fp16": 9216}
        if args.direct:
            for precision in () if lean_records else direct_precisions:
                name = "direct-" + precision
                prefix = f"results/storage-direct-{precision}"
                kernels[name], resources[name] = generated_kernel(d, prefix)
                assert resources[name]["local_bytes"] == 0
                assert resources[name]["static_shared_bytes"] == 0
                source = Path(prefix + ".cu").read_text()
                assert "__syncthreads" not in source and "cp_async" not in source
                smem[name] = 0
            if args.records:
                name = "direct-records-fp32"
                kernels[name], resources[name] = generated_kernel(
                    d, "results/storage-directrecords-fp32"
                )
                assert resources[name]["local_bytes"] == 0
                assert resources[name]["static_shared_bytes"] == 0
                smem[name] = 0
            if args.prefetch:
                import re

                name = "direct-prefetch-fp32"
                prefix = "results/storage-directprefetch-fp32"
                kernels[name], resources[name] = generated_kernel(d, prefix)
                assert resources[name]["local_bytes"] == 0
                tir = Path(prefix + ".tir").read_text()
                allocation = re.search(r"buf_dyn_shmem = T.alloc_buffer\(\((\d+),", tir)
                smem[name] = int(allocation[1]) if allocation else 0
                resources[name]["dynamic_shared_bytes"] = smem[name]
                resident = C.c_int()
                d.call(
                    "cuOccupancyMaxActiveBlocksPerMultiprocessor",
                    C.byref(resident),
                    kernels[name][0],
                    C.c_int(kernels[name][2]),
                    C.c_size_t(smem[name]),
                )
                resources[name]["resident_blocks_per_sm"] = resident.value
                assert "cp_async" in Path(prefix + ".cu").read_text()
            if args.address:
                name = "direct-address-fp32"
                kernels[name], resources[name] = generated_kernel(
                    d, "results/storage-directaddress-fp32"
                )
                assert resources[name]["local_bytes"] == 0
                assert resources[name]["static_shared_bytes"] == 0
                smem[name] = 0
            if args.direct_scalar:
                kernels["direct-scalar-fp32"], resources["direct-scalar-fp32"] = (
                    generated_kernel(d, "results/direct-scalar-fp32")
                )
                assert resources["direct-scalar-fp32"]["local_bytes"] == 0
                smem["direct-scalar-fp32"] = 0
            if args.world_tiles:
                for width in (16, 8):
                    name = f"direct-w{width}-fp32"
                    kernels[name], resources[name] = generated_kernel(
                        d, f"results/storage-directw{width}-fp32"
                    )
                    assert resources[name]["local_bytes"] == 0
                    assert resources[name]["static_shared_bytes"] == 0
                    smem[name] = 0
            if args.thread_tiles:
                for threads in (64, 256):
                    name = f"direct-t{threads}-fp32"
                    kernels[name], resources[name] = generated_kernel(
                        d, f"results/storage-directt{threads}-fp32"
                    )
                    assert resources[name]["local_bytes"] == 0
                    assert resources[name]["static_shared_bytes"] == 0
                    assert resources[name]["threads"] == threads
                    smem[name] = 0
            material_prepare, material_resources = generated_kernel(
                d, "results/storage-material-fp32"
            )
        if args.streamline:
            import re

            for precision in precisions:
                name = "stream-" + precision
                prefix = f"results/storage-streamline-{precision}"
                kernels[name], resources[name] = generated_kernel(d, prefix)
                assert resources[name]["local_bytes"] == 0
                tir = Path(prefix + ".tir").read_text()
                smem[name] = int(
                    re.search(r"buf_dyn_shmem = T.alloc_buffer\(\((\d+),", tir)[1]
                )
                resources[name]["dynamic_shared_bytes"] = smem[name]
                source = Path(prefix + ".cu").read_text()
                assert "cp_async_wait<1>" in source
                assert "[ThreadSync]" not in Path(prefix + "-build.log").read_text()
        compare, _ = generated_kernel(d, "results/storage-compare-fp32")
        factors_compare, _ = generated_kernel(d, "results/storage-factor-fp32")
        dat, _ = generated_kernel(d, "results/storage-dat-fp32")
        apply, _ = generated_kernel(d, "results/storage-apply-fp32")
        a = upload(d, p, plan, ("Jobs", "Ranges", "Entries", "Neighbors"))
        # Replace AllF materials per pack; no host array for all 256 worlds.
        staging = np.repeat(f[:, None], 32, axis=1)
        for wp in range(8):
            for w in range(32):
                for name, _ in MATERIALS:
                    values = worlds[wp * 32 + w][name].ravel()
                    begin = int(i[FLOAT[name]])
                    staging[begin : begin + len(values), w] = values
            d.call(
                "cuMemcpyHtoD_v2",
                C.c_uint64(a["AllF"].value + wp * staging.nbytes),
                C.c_void_p(staging.ctypes.data),
                C.c_size_t(staging.nbytes),
            )
        del staging, worlds
        shared_ids, shared_table = d.upload(ids), d.upload(table)
        direct_setup = {}
        if args.direct:
            from vertex_lab.direct_plan import direct_descriptors

            started = time.perf_counter()
            desc = direct_descriptors(plan, spec)
            descriptor_gpu = d.upload(desc)
            prepared_materials = d.upload(
                np.zeros((sum(spec.capacities), 32, 8), np.float32), 8
            )
            direct_setup.update(
                descriptor_seconds=time.perf_counter() - started,
                descriptor_bytes=desc.nbytes,
                prepared_material_bytes=sum(spec.capacities) * 256 * 8 * 4,
            )
        states = {"original": a}
        encoders = {}
        for precision in precisions:
            b = dict(a)
            b["color"] = C.c_int(0)
            for name, shape, dtype in (
                ("AllQ", (6603 * 3,), np.float32),
                ("AllD", (6603 * 3,), np.float32),
                ("AllFactors", (6603,), np.float32),
                (
                    "Geometry",
                    (max(1, spec.geometry),),
                    np.float16 if precision == "fp16" else np.float32,
                ),
                (
                    "Prior",
                    (max(1, spec.prior),),
                    np.float16 if precision == "fp16" else np.float32,
                ),
                ("Valid", (max(1, spec.ne),), np.uint8),
                ("Volumes", (max(1, spec.nz),), np.float32),
            ):
                b[name] = d.upload(np.zeros((*shape, 32), dtype), 8)
            b["Factors"] = b["AllFactors"]
            b.update(MaterialIds=shared_ids, MaterialTable=shared_table)
            states[precision] = b
            for stage in ("rest", "prior"):
                encoders[precision, stage], _ = generated_kernel(
                    d, f"results/storage-{stage}-{precision}"
                )
        if args.streamline:
            for precision in precisions:
                b = dict(states[precision])
                b["color"] = C.c_int(0)
                for key, count in (
                    ("AllQ", 6603 * 3),
                    ("AllD", 6603 * 3),
                    ("AllFactors", 6603),
                ):
                    b[key] = d.upload(np.zeros((count, 32), np.float32), 8)
                b["Factors"] = b["AllFactors"]
                b["GWords"] = b["Geometry"]
                b["PWords"] = b["Prior"]
                states["stream-" + precision] = b
        grids = {name: (219, active_packs) for name in ("original", *kernels)}
        tile_metadata = {}
        for direct_name in (name for name in kernels if name.startswith("direct-")):
            precision = direct_name.rsplit("-", 1)[1]
            b = dict(states[precision])
            b["color"] = C.c_int(0)
            for key, count in (
                ("AllQ", 6603 * 3),
                ("AllD", 6603 * 3),
                ("AllFactors", 6603),
            ):
                b[key] = d.upload(np.zeros((count, 32), np.float32), 8)
            b["Factors"] = b["AllFactors"]
            b.update(Descriptors=descriptor_gpu, PreparedMaterials=prepared_materials)
            if direct_name == "direct-prefetch-fp32":
                b["IdWords"] = b["MaterialIds"]
                b["ValidWords"] = b["Valid"]
            if direct_name.startswith(("direct-w", "direct-t")):
                width = (
                    int(direct_name.split("-")[1][1:])
                    if direct_name.startswith("direct-w")
                    else 32
                )
                threads = (
                    int(direct_name.split("-")[1][1:])
                    if direct_name.startswith("direct-t")
                    else 128
                )
                started = time.perf_counter()
                tile_plan = topology_plan(p, vertices=threads // width)
                tile_desc = direct_descriptors(tile_plan, spec)
                b["Jobs"] = d.upload(tile_plan[0])
                b["Ranges"] = d.upload(tile_plan[1])
                b["Descriptors"] = d.upload(tile_desc)
                grids[direct_name] = (
                    tile_plan[0].shape[1],
                    active_packs * (32 // width),
                )
                tile_metadata[direct_name] = dict(
                    worlds_per_block=width,
                    vertices_per_block=threads // width,
                    threads=threads,
                    grid=grids[direct_name],
                    descriptor_bytes=tile_desc.nbytes,
                    valid_incidence_slots=int(np.count_nonzero(tile_plan[2] >= 0)),
                    total_incidence_slots=tile_plan[2].size,
                    setup_seconds=time.perf_counter() - started,
                )
            if direct_name in ("direct-records-fp32", "direct-prefetch-fp32"):
                record_desc = np.zeros((len(desc), desc.shape[2], 12), np.int32)
                record_desc[:, :, :10] = desc.transpose(0, 2, 1)
                b["Descriptors"] = d.upload(record_desc)
                direct_setup["record_descriptor_bytes"] = record_desc.nbytes
            states[direct_name] = b
        references = {
            key: (
                key.rsplit("-", 1)[1]
                if key.startswith(("stream-", "direct-"))
                else "original"
            )
            for key in states
        }
        error = d.upload(np.zeros(5, np.float32))
        host_error = np.zeros(5, np.float32)

        def difference(x, y, name, count):
            d.call("cuMemsetD32Async", error, C.c_uint(0), C.c_size_t(5), d.stream)
            d.launch(
                compare if count == 6603 * 3 else factors_compare,
                dict(A=x[name], B=y[name], Error=error),
                (count * 32 + 127) // 128,
                smem=128,
                packs=active_packs,
            )
            d.call("cuCtxSynchronize")
            d.call(
                "cuMemcpyDtoH_v2",
                C.c_void_p(host_error.ctypes.data),
                error,
                C.c_size_t(20),
            )
            return dict(
                max_abs=float(host_error[0]),
                rms=math.sqrt(float(host_error[1]) / (args.active_worlds * count)),
                reference_max_abs=float(host_error[2]),
                nonfinite=int(host_error[3]),
                zero_pattern_differences=int(host_error[4]),
            )

        def reset():
            for state in states.values():
                d.call(
                    "cuMemsetD32Async",
                    state["AllD"],
                    C.c_uint(0),
                    C.c_size_t(256 * 6603 * 3),
                    d.stream,
                )
                # Q can be copied from the captured, unchanged reference in AllF
                # one pack at a time; all worlds initially have the same geometry.
                for wp in range(8):
                    d.call(
                        "cuMemcpyDtoDAsync_v2",
                        C.c_uint64(state["AllQ"].value + wp * 6603 * 3 * 32 * 4),
                        C.c_uint64(
                            a["AllF"].value
                            + (wp * len(f) + int(i[FLOAT["reference"]])) * 32 * 4
                        ),
                        C.c_size_t(6603 * 3 * 32 * 4),
                        d.stream,
                    )

        def local(precision, color):
            state = states[precision]
            state["color"].value = color
            d.launch(
                original if precision == "original" else kernels[precision],
                state,
                grids[precision][0],
                smem[precision],
                packs=grids[precision][1],
            )

        def graph(sequence):
            gr, ex = C.c_void_p(), C.c_void_p()
            d.call("cuStreamBeginCapture_v2", d.stream, C.c_int(0))
            sequence()
            d.call("cuStreamEndCapture", d.stream, C.byref(gr))
            d.call("cuGraphInstantiateWithFlags", C.byref(ex), gr, C.c_uint64(0))
            return gr, ex

        start, end = C.c_void_p(), C.c_void_p()
        d.call("cuEventCreate", C.byref(start), C.c_uint(0))
        d.call("cuEventCreate", C.byref(end), C.c_uint(0))

        def elapsed(action):
            d.call("cuEventRecord", start, d.stream)
            action()
            d.call("cuEventRecord", end, d.stream)
            d.call("cuEventSynchronize", end)
            ms = C.c_float()
            d.call("cuEventElapsedTime", C.byref(ms), start, end)
            return ms.value

        if os.environ.get("VERTEX_GPU_GUARD"):
            print("VERTEX_GPU_EXECUTION_BEGIN", flush=True)
        reset()
        prep_ms = elapsed(lambda: d.launch(prepare, a, 4528))
        if args.direct:
            direct_setup["prepare_ms"] = elapsed(
                lambda: d.launch(
                    material_prepare,
                    dict(
                        MaterialTable=shared_table, PreparedMaterials=prepared_materials
                    ),
                    (sum(spec.capacities) + 3) // 4,
                )
            )
            direct_setup["prepare_resources"] = material_resources
        encode_ms = {}
        for precision in precisions:
            encode_ms[precision] = {}
            for stage, count in (
                ("rest", spec.geometry),
                ("prior", max(spec.prior, spec.ne, spec.nz)),
            ):
                encode_ms[precision][stage] = elapsed(
                    lambda: d.launch(
                        encoders[precision, stage], states[precision], (count + 3) // 4
                    )
                )
        reset()
        if args.prefetch:
            states = {
                key: states[key]
                for key in ("direct-records-fp32", "direct-prefetch-fp32")
            }
            references = {"direct-prefetch-fp32": "direct-records-fp32"}
        if args.records_only:
            states = {"direct-records-fp32": states["direct-records-fp32"]}
            references = {}
        errors = {p: [] for p in states if p != "original" and p in references}
        for color in range(8):
            for precision in states:
                local(precision, color)
            for precision in errors:
                value = difference(
                    states[references[precision]], states[precision], "AllD", 6603 * 3
                )
                errors[precision].append(value)
                if value["nonfinite"] or (
                    (
                        precision == "fp32"
                        or precision.startswith(("stream-", "direct-"))
                    )
                    and value["max_abs"] > 1e-7
                ):
                    raise RuntimeError(
                        ("Local quality failed", precision, color, value)
                    )
        print("STORAGE_FIXED_LOCAL", json.dumps(errors), flush=True)
        if args.profile:
            if args.records_only:
                Path("results/direct-records-cache-input.json").write_text(
                    json.dumps(
                        dict(
                            resource=resources[args.profile],
                            input=meta,
                            worlds=256,
                            scope="verified records binary, original dictionary layout, eight-color local warmup",
                        ),
                        indent=2,
                    )
                    + "\n"
                )
            reset()
            for color in range(8):
                local(args.profile, color)
            d.call("cuCtxSynchronize")
            d.call("cuProfilerStart")
            local(args.profile, 0)
            d.call("cuCtxSynchronize")
            d.call("cuProfilerStop")
            print("VERTEX_GPU_EXECUTION_END", flush=True)
            return
        graphs = {
            precision: graph(
                lambda precision=precision: [local(precision, c) for c in range(8)]
            )
            for precision in states
        }
        for gr, ex in graphs.values():
            d.call("cuGraphLaunch", ex, d.stream)
        d.call("cuCtxSynchronize")
        samples = {precision: [] for precision in states}
        for repeat in range(0 if args.positive_tet_damping else 5):
            for precision in list(states)[:: 1 if repeat % 2 == 0 else -1]:
                reset()
                samples[precision].append(
                    elapsed(
                        lambda: d.call("cuGraphLaunch", graphs[precision][1], d.stream)
                    )
                )
        reset()
        evolving = {
            precision: []
            for precision in states
            if precision != "original" and precision in references
        }
        for color in range(8):
            for precision, state in states.items():
                local(precision, color)
                d.launch(
                    dat, state, (len(p["dat_candidates"]) + 3) // 4, packs=active_packs
                )
            for precision in evolving:
                factor = difference(
                    states[references[precision]], states[precision], "AllFactors", 6603
                )
                evolving[precision].append(dict(color=color, factors=factor))
            for state in states.values():
                d.launch(apply, state, (6603 + 3) // 4, packs=active_packs)
            for precision in evolving:
                position = difference(
                    states[references[precision]], states[precision], "AllQ", 6603 * 3
                )
                evolving[precision][-1]["positions"] = position
                if position["nonfinite"] or (
                    (
                        precision == "fp32"
                        or precision.startswith(("stream-", "direct-"))
                    )
                    and (
                        position["max_abs"] > 1e-7
                        or evolving[precision][-1]["factors"]["max_abs"] > 2e-5
                    )
                ):
                    raise RuntimeError(
                        (
                            "One-sweep quality failed",
                            precision,
                            color,
                            evolving[precision][-1],
                        )
                    )
        print("STORAGE_ONE_SWEEP", json.dumps(evolving), flush=True)
        print("VERTEX_GPU_EXECUTION_END", flush=True)
        old_material = sum(len(p[name]) * width * 4 * 256 for name, width in MATERIALS)
        storage_bytes = {
            precision: dict(
                material=ids.nbytes + table.nbytes,
                geometry=spec.geometry * 256 * (2 if precision == "fp16" else 4),
                prior=spec.prior * 256 * (2 if precision == "fp16" else 4)
                + spec.ne * 256
                + spec.nz * 256 * 4,
            )
            for precision in precisions
        }
        storage_bytes["original"] = dict(
            material=old_material,
            geometry=spec.geometry * 256 * 4,
            prior=(spec.nt * 3 + spec.ne * 2 + spec.nz * 19) * 256 * 4,
        )
        result = dict(
            worlds=args.active_worlds,
            allocated_worlds=256,
            input="native110 geometry/contact; independent per-world materials scaled by 1+w/1024",
            positive_tet_damping_check=args.positive_tet_damping,
            metadata=meta,
            construction_seconds=build_seconds,
            gpu_allocated_bytes=d.bytes,
            resources=resources,
            direct_setup=direct_setup,
            tile_metadata=tile_metadata,
            grid_by_variant=grids,
            original_registers=original[3],
            fixed_local=errors,
            reference_by_variant=references,
            one_sweep=evolving,
            prepare_ms=prep_ms,
            encode_ms=encode_ms,
            bytes=storage_bytes,
            samples_ms=samples,
            median_ms={key: statistics.median(v) for key, v in samples.items() if v},
            implementation_sha256=hashlib.sha256(
                b"".join(
                    Path(x).read_bytes()
                    for x in (
                        "src/vertex_lab/storage_plan.py",
                        "src/vertex_lab/world_pack_storage.py",
                        "src/vertex_lab/world_pack_streamline.py",
                        "src/vertex_lab/world_pack_direct.py",
                        "src/vertex_lab/world_pack_address.py",
                        "src/vertex_lab/world_pack_records.py",
                        "src/vertex_lab/world_pack_prefetch.py",
                        "src/vertex_lab/material_prepare.py",
                        "src/vertex_lab/direct_plan.py",
                        "src/vertex_lab/tile_math.py",
                        "scripts/check_storage_cached.py",
                    )
                )
            ).hexdigest(),
            scope="eight fixed-Q locals timed; one complete local/DAT/apply sweep quality. No collision refresh, dual update, integration, long-run validation or production adoption. Original AllF still allocated for oracle/prepare.",
        )
        Path(
            "results/prefetch-check-256.json"
            if args.prefetch
            else "results/direct-positive-damping-check-256.json"
            if args.positive_tet_damping
            else "results/records-check-256.json"
            if args.records
            else "results/address-check-256.json"
            if args.address
            else f"results/thread-tiles-check-{args.active_worlds}.json"
            if args.thread_tiles
            else "results/world-tiles-check-256.json"
            if args.world_tiles
            else "results/direct-check-256.json"
            if args.direct
            else "results/streamline-check-256.json"
            if args.streamline
            else "results/storage-check-256.json"
        ).write_text(json.dumps(result, indent=2) + "\n")
        print(
            "STORAGE_RESULT",
            json.dumps(
                {
                    key: result[key]
                    for key in (
                        "median_ms",
                        "prepare_ms",
                        "encode_ms",
                        "bytes",
                        "gpu_allocated_bytes",
                        "construction_seconds",
                        "resources",
                    )
                }
            ),
            flush=True,
        )
    finally:
        d.call("cuCtxDestroy_v2", d.context)


if __name__ == "__main__":
    main()
