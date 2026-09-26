"""Paired GPU check/time for true8world storage versus saved32stride direct.

Same16vertex x8world local tile and FP32 math; no per-sweep repacking, no JIT,
no CPU solver. Range profiling executes a continuous50-sweep local graph.
"""

import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import statistics

import numpy as np

from check_compact_cached import generated_kernel
from profile_world_pack_cached import Driver, PREPARE
from vertex_lab.direct_plan import direct_descriptors
from vertex_lab.precompute_plan import precompute_plan
from vertex_lab.fields import Field
from vertex_lab.packing import FLOAT, pack
from vertex_lab.storage_plan import build_storage_plan, MATERIALS
from vertex_lab.world_pack_plan import topology_plan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=("compact", "direct"))
    parser.add_argument("--profile-pc", action="store_true")
    parser.add_argument("--evolve", action="store_true")
    parser.add_argument("--neighborhood", action="store_true")
    args = parser.parse_args()
    result_path = Path(
        "results/precompute-evolving-dual-check.json"
        if args.evolve
        else "results/precompute-check.json"
    )
    if args.profile_pc and args.profile != "compact":
        parser.error("--profile-pc requires --profile pack8")
    if args.neighborhood:
        result_path = Path(
            "results/precompute-neighborhood-evolving.json"
            if args.evolve
            else "results/precompute-neighborhood-check.json"
        )
    shared_bytes = 12288 if args.neighborhood else 6144
    fixture = Path("data/native-probes/probe_110/sweep.npz")
    p = dict(np.load(fixture))
    if args.neighborhood:
        from vertex_lab.compact_plan import locality_order, permute_payload

        p, _ = permute_payload(p, locality_order(p, vertices=16))
    i, f = pack(p)
    n = len(p["reference"])
    worlds = []
    for w in range(8):
        q = dict(p)
        for name, _ in MATERIALS:
            q[name] = p[name].copy()
            q[name][:, :3] *= np.float32(1 + w / 1024)
        worlds.append(q)
    spec, _, _, meta = build_storage_plan(worlds, storage_pack=8)
    plan = topology_plan(p, vertices=16, preserve_order=args.neighborhood)
    desc = direct_descriptors(plan, spec, storage_pack=8)
    if args.neighborhood:
        from vertex_lab.precompute_plan import neighborhood_plan

        pp, plan_stats = neighborhood_plan(plan)
    else:
        pp, plan_stats = precompute_plan(plan)
    baseline = json.loads(Path("results/direct8-check.json").read_text())
    for ext, key in (("cu", "source_sha256"), ("cubin", "cubin_sha256")):
        assert (
            hashlib.sha256(
                Path(f"results/storage-directw8-fp32.{ext}").read_bytes()
            ).hexdigest()
            == baseline["resource"][key]
        )
    d = Driver()
    try:
        d.call("cuStreamCreate", C.byref(d.stream), C.c_uint(1))
        topology = {
            k: d.upload(v)
            for k, v in (("Jobs", plan[0]), ("Ranges", plan[1]), ("Descriptors", desc))
        }
        states, kernels, resources, allocations = {}, {}, {}, {}
        for label, width in (("direct", 8), ("compact", 8)):
            start_bytes = d.bytes
            encoded_spec, ids, table, _ = build_storage_plan(worlds, storage_pack=width)
            assert encoded_spec == spec
            iv = np.repeat(i[:, None], width, axis=1)
            if width > 8:
                iv[
                    int(i[Field.particle_flags]) : int(i[Field.particle_flags]) + n, 8:
                ] = 0
            fv = np.repeat(f[:, None], width, axis=1)
            for w in range(8):
                for name, _ in MATERIALS:
                    values = worlds[w][name].ravel()
                    first = int(i[FLOAT[name]])
                    fv[first : first + len(values), w] = values
            state = dict(
                topology, AllI=d.upload(iv), AllF=d.upload(fv), color=C.c_int(0)
            )
            for name, value in (
                ("AllQ", np.repeat(p["reference"].reshape(-1, 1), width, axis=1)),
                ("AllD", np.zeros((n * 3, width), np.float32)),
                ("Factors", np.ones((n, width), np.float32)),
                ("AllLam", np.repeat(p["contact_lam"].reshape(-1, 1), width, axis=1)),
                ("AllKs", np.repeat(p["contact_params"][:, :1], width, axis=1)),
                ("Geometry", np.zeros((spec.geometry, width), np.float32)),
                ("Prior", np.zeros((spec.prior, width), np.float32)),
                ("Valid", np.zeros((spec.ne, width), np.uint8)),
                ("Volumes", np.zeros((spec.nz, width), np.float32)),
                ("MaterialIds", ids),
                ("MaterialTable", table),
                (
                    "PreparedMaterials",
                    np.zeros((sum(spec.capacities), width, 8), np.float32),
                ),
            ):
                state[name] = d.upload(value)
            if label == "compact":
                for name, value in (
                    ("Ranges", pp[1]),
                    ("Descriptors", pp[2]),
                    ("Windows", pp[3]),
                    ("Neighbors", pp[4]),
                    ("BaseRanges", plan[1]),
                    ("BaseEntries", plan[2]),
                    (
                        "Records",
                        np.zeros(
                            (spec.nt * 9 + spec.ne * 4 + spec.nz * 14, 8), np.float32
                        ),
                    ),
                    (
                        "RecordFlags",
                        np.zeros((spec.nt + spec.ne + spec.nz, 8), np.uint8),
                    ),
                    (
                        "Shear",
                        np.zeros(((spec.nt + spec.ne + spec.nz) * 4, 8), np.float32),
                    ),
                    ("Base", np.zeros((n, 8), np.float32)),
                    (
                        "ContactPrior",
                        np.zeros((len(p["contact_ids"]) * 3, 8), np.float32),
                    ),
                ):
                    state[name] = d.upload(value)
            state["AllFactors"] = state["Factors"]
            states[label] = state
            allocations[label] = d.bytes - start_bytes
            prefix = "results/storage-pack8-" if width == 8 else "results/storage-"
            local_prefix = (
                (
                    "results/precompute-neighborhood-local"
                    if args.neighborhood
                    else "results/precompute-local"
                )
                if label == "compact"
                else prefix + "directw8-fp32"
            )
            local_kernel, resource = generated_kernel(d, local_prefix)
            assert resource["local_bytes"] == 0, resource
            resident = C.c_int()
            d.call(
                "cuOccupancyMaxActiveBlocksPerMultiprocessor",
                C.byref(resident),
                local_kernel[0],
                C.c_int(local_kernel[2]),
                C.c_size_t(shared_bytes if label == "compact" else 0),
            )
            resource["resident_blocks_per_sm"] = resident.value
            resources[label] = resource
            stages = {"local": local_kernel}
            for stage in ("rest", "prior", "material", "dat", "apply", "dual"):
                stages[stage], _ = generated_kernel(d, prefix + stage + "-fp32")
            stages["prepare"] = (
                generated_kernel(d, prefix + "prepare-fp32")[0]
                if width == 8
                else d.kernel(PREPARE)
            )
            if label == "compact":
                stages["compact_prepare"], _ = generated_kernel(
                    d, "results/precompute-prepare"
                )
                stages["base"], _ = generated_kernel(d, "results/precompute-base")
            kernels[label] = stages
        del iv, fv, worlds
        compare, _ = generated_kernel(d, "results/precompute-compare")
        compare_factor, _ = generated_kernel(d, "results/precompute-factor")
        error = d.upload(np.zeros(5, np.float32))
        direct_entry_d = d.upload(np.zeros((n * 3, 8), np.float32))
        host_error = np.zeros(5, np.float32)
        audit_kernel, _ = generated_kernel(d, "results/precompute-audit")
        audit_error = d.upload(np.zeros(6, np.float32))
        audit_host = np.zeros(6, np.float32)

        def audit_contacts():
            d.call(
                "cuMemsetD32Async", audit_error, C.c_uint(0), C.c_size_t(6), d.stream
            )
            d.launch(
                audit_kernel,
                dict(states["compact"], Audit=audit_error),
                (len(p["contact_ids"]) + 15) // 16,
                packs=1,
            )
            d.call("cuStreamSynchronize", d.stream)
            d.call(
                "cuMemcpyDtoH_v2",
                C.c_void_p(audit_host.ctypes.data),
                audit_error,
                C.c_size_t(24),
            )
            result = dict(
                branch_differences=[int(x) for x in audit_host[:4]],
                max_force_abs=float(audit_host[4]),
                max_block_abs=float(audit_host[5]),
            )
            if not np.isfinite(audit_host).all():
                result_path.write_text(
                    json.dumps(
                        dict(failed="contact_branch", result=result, quality=quality),
                        indent=2,
                    )
                    + "\n"
                )
                raise AssertionError(result)
            return result

        def reset(label):
            state = states[label]
            width = 8
            d.call(
                "cuMemsetD32Async",
                state["AllD"],
                C.c_uint(0),
                C.c_size_t(n * 3 * width),
                d.stream,
            )
            d.call(
                "cuMemcpyDtoDAsync_v2",
                state["AllQ"],
                C.c_uint64(
                    state["AllF"].value + int(i[FLOAT["reference"]]) * width * 4
                ),
                C.c_size_t(n * 3 * width * 4),
                d.stream,
            )

        def local(label, color):
            states[label]["color"].value = color
            d.launch(
                kernels[label]["local"],
                states[label],
                plan[0].shape[1],
                packs=1,
                smem=shared_bytes if label == "compact" else 0,
            )

        def difference(field, count, *, check=True):
            d.call("cuMemsetD32Async", error, C.c_uint(0), C.c_size_t(5), d.stream)
            d.launch(
                compare_factor if field == "Factors" else compare,
                dict(
                    A=states["direct"][field], B=states["compact"][field], Error=error
                ),
                (count * 8 + 127) // 128,
                smem=128,
                packs=1,
            )
            d.call("cuStreamSynchronize", d.stream)
            d.call(
                "cuMemcpyDtoH_v2",
                C.c_void_p(host_error.ctypes.data),
                error,
                C.c_size_t(20),
            )
            result = dict(
                max_abs=float(host_error[0]),
                nonfinite=int(host_error[3]),
                zero_pattern_differences=int(host_error[4]),
            )
            limit = 2e-5 if field == "Factors" else 1e-7
            result["exceeds_original_tolerance"] = bool(host_error[0] > limit)
            if check and not (np.isfinite(host_error).all() and host_error[3] == 0):
                failure = dict(
                    field=field,
                    sweep=sweep,
                    color=color,
                    result=result,
                    limit=limit,
                    quality=quality,
                    resources=resources,
                    plan=plan_stats,
                )
                if args.evolve and field == "Factors":
                    snapshot = {}
                    for label in states:
                        for name, size in (
                            ("AllQ", n * 3),
                            ("AllD", n * 3),
                            ("Factors", n),
                        ):
                            values = np.empty((size, 8), np.float32)
                            d.call(
                                "cuMemcpyDtoH_v2",
                                C.c_void_p(values.ctypes.data),
                                states[label][name],
                                C.c_size_t(values.nbytes),
                            )
                            snapshot[label + "_" + name] = values
                    np.savez("results/precompute-failure-state.npz", **snapshot)
                    delta = np.abs(
                        snapshot["direct_Factors"] - snapshot["compact_Factors"]
                    )
                    vertex, world = np.unravel_index(np.argmax(delta), delta.shape)
                    failure["largest_factor_difference"] = dict(
                        vertex=int(vertex),
                        world=int(world),
                        direct=float(snapshot["direct_Factors"][vertex, world]),
                        compact=float(snapshot["compact_Factors"][vertex, world]),
                    )
                    d.call(
                        "cuMemcpyDtoDAsync_v2",
                        states["compact"]["AllQ"],
                        states["direct"]["AllQ"],
                        C.c_size_t(n * 3 * 8 * 4),
                        d.stream,
                    )
                    d.call(
                        "cuMemcpyDtoDAsync_v2",
                        states["compact"]["AllD"],
                        direct_entry_d,
                        C.c_size_t(n * 3 * 8 * 4),
                        d.stream,
                    )
                    local("compact", color)
                    same_proposal = difference("AllD", n * 3, check=False)
                    d.launch(
                        kernels["compact"]["dat"],
                        states["compact"],
                        (len(p["dat_candidates"]) + 3) // 4,
                        packs=1,
                    )
                    failure["same_input_repeat"] = dict(
                        proposal=same_proposal,
                        factors=difference("Factors", n, check=False),
                    )
                result_path.write_text(json.dumps(failure, indent=2) + "\n")
                raise AssertionError(
                    dict(field=field, result=result, saved=str(result_path))
                )
            return result

        print("VERTEX_GPU_EXECUTION_BEGIN", flush=True)
        for label in states:
            for stage, count in (
                ("prepare", max(spec.nt, spec.ne, spec.nz)),
                ("rest", spec.geometry),
                ("prior", max(spec.prior, spec.ne, spec.nz)),
                ("material", sum(spec.capacities)),
            ):
                d.launch(
                    kernels[label][stage], states[label], (count + 3) // 4, packs=1
                )
            if label == "compact":
                d.launch(
                    kernels[label]["compact_prepare"],
                    states[label],
                    (max(spec.nt, spec.ne, spec.nz, len(p["contact_ids"])) + 3) // 4,
                    packs=1,
                )
                d.launch(
                    kernels[label]["base"],
                    states[label],
                    plan[0].shape[0] * plan[0].shape[1],
                    packs=1,
                )
            reset(label)
        quality = []
        if not args.profile:
            for sweep in range(50 if args.evolve else 1):
                for color in range(8):
                    audit = audit_contacts()
                    d.call(
                        "cuMemcpyDtoDAsync_v2",
                        direct_entry_d,
                        states["direct"]["AllD"],
                        C.c_size_t(n * 3 * 8 * 4),
                        d.stream,
                    )
                    for label in states:
                        local(label, color)
                    row = dict(
                        sweep=sweep,
                        color=color,
                        contact_audit=audit,
                        proposals=difference("AllD", n * 3),
                    )
                    for label in states:
                        d.launch(
                            kernels[label]["dat"],
                            states[label],
                            (len(p["dat_candidates"]) + 3) // 4,
                            packs=1,
                        )
                    row["factors"] = difference("Factors", n)
                    for label in states:
                        d.launch(
                            kernels[label]["apply"],
                            states[label],
                            (n + 3) // 4,
                            packs=1,
                        )
                    row["positions"] = difference("AllQ", n * 3)
                    quality.append(row)
                if args.evolve:
                    for label in states:
                        d.launch(
                            kernels[label]["dual"],
                            states[label],
                            (len(p["contact_ids"]) + 3) // 4,
                            packs=1,
                        )
        if args.evolve:
            # Fixed supplied contacts/prior: this times a complete inner solve,
            # not broad phase, refreshed geometry or physical integration.
            initial_lam = d.upload(
                np.repeat(p["contact_lam"].reshape(-1, 1), 8, axis=1)
            )
            initial_ks = d.upload(np.repeat(p["contact_params"][:, :1], 8, axis=1))

            def reset_inner(label):
                reset(label)
                d.call(
                    "cuMemcpyDtoDAsync_v2",
                    states[label]["AllLam"],
                    initial_lam,
                    C.c_size_t(len(p["contact_ids"]) * 3 * 8 * 4),
                    d.stream,
                )
                d.call(
                    "cuMemcpyDtoDAsync_v2",
                    states[label]["AllKs"],
                    initial_ks,
                    C.c_size_t(len(p["contact_ids"]) * 8 * 4),
                    d.stream,
                )

            def preparation(label):
                for stage, count in (
                    ("prepare", max(spec.nt, spec.ne, spec.nz)),
                    ("prior", max(spec.prior, spec.ne, spec.nz)),
                ):
                    d.launch(
                        kernels[label][stage], states[label], (count + 3) // 4, packs=1
                    )
                if label == "compact":
                    d.launch(
                        kernels[label]["compact_prepare"],
                        states[label],
                        (max(spec.nt, spec.ne, spec.nz, len(p["contact_ids"])) + 3)
                        // 4,
                        packs=1,
                    )
                    d.launch(
                        kernels[label]["base"],
                        states[label],
                        plan[0].shape[0] * plan[0].shape[1],
                        packs=1,
                    )

            graphs = {}
            for label in states:
                for mode in ("preparation", "inner"):
                    graph, executable = C.c_void_p(), C.c_void_p()
                    d.call("cuStreamBeginCapture_v2", d.stream, C.c_int(0))
                    if mode == "preparation":
                        for _ in range(50):
                            preparation(label)
                    else:
                        preparation(label)
                        for _ in range(50):
                            for color in range(8):
                                local(label, color)
                                d.launch(
                                    kernels[label]["dat"],
                                    states[label],
                                    (len(p["dat_candidates"]) + 3) // 4,
                                    packs=1,
                                )
                                d.launch(
                                    kernels[label]["apply"],
                                    states[label],
                                    (n + 3) // 4,
                                    packs=1,
                                )
                            d.launch(
                                kernels[label]["dual"],
                                states[label],
                                (len(p["contact_ids"]) + 3) // 4,
                                packs=1,
                            )
                    d.call("cuStreamEndCapture", d.stream, C.byref(graph))
                    d.call(
                        "cuGraphInstantiateWithFlags",
                        C.byref(executable),
                        graph,
                        C.c_uint64(0),
                    )
                    graphs[label, mode] = executable
            begin, end = C.c_void_p(), C.c_void_p()
            d.call("cuEventCreate", C.byref(begin), C.c_uint(0))
            d.call("cuEventCreate", C.byref(end), C.c_uint(0))
            samples = {
                mode: {label: [] for label in states}
                for mode in ("preparation", "inner")
            }
            for mode in samples:
                for repeat in range(3):
                    for label in list(states)[:: 1 if repeat % 2 == 0 else -1]:
                        reset_inner(label)
                        d.call("cuGraphLaunch", graphs[label, mode], d.stream)
                        reset_inner(label)
                        d.call("cuEventRecord", begin, d.stream)
                        d.call("cuGraphLaunch", graphs[label, mode], d.stream)
                        d.call("cuEventRecord", end, d.stream)
                        d.call("cuEventSynchronize", end)
                        ms = C.c_float()
                        d.call("cuEventElapsedTime", C.byref(ms), begin, end)
                        samples[mode][label].append(
                            ms.value / (50 if mode == "preparation" else 1)
                        )
            report = dict(
                scope="50 evolving local/DAT/apply/dual sweeps, fixed supplied contacts and physical prior; excludes detection, refreshed contact geometry and integration",
                quality=quality,
                resources=resources,
                samples_ms=samples,
                median_ms={
                    mode: {
                        label: statistics.median(values)
                        for label, values in by_label.items()
                    }
                    for mode, by_label in samples.items()
                },
            )
            result_path.write_text(json.dumps(report, indent=2) + "\n")
            print(
                "PRECOMPUTE_EVOLVING_RESULT",
                json.dumps(
                    dict(
                        colors=len(quality),
                        median_ms=report["median_ms"],
                        max_errors={
                            field: max(row[field]["max_abs"] for row in quality)
                            for field in ("proposals", "positions", "factors")
                        },
                    )
                ),
                flush=True,
            )
            print("VERTEX_GPU_EXECUTION_END", flush=True)
            return
        graphs = {}
        for label in states:
            reset(label)
            graph, executable = C.c_void_p(), C.c_void_p()
            d.call("cuStreamBeginCapture_v2", d.stream, C.c_int(0))
            for _ in range(50):
                for color in range(8):
                    local(label, color)
            d.call("cuStreamEndCapture", d.stream, C.byref(graph))
            d.call(
                "cuGraphInstantiateWithFlags", C.byref(executable), graph, C.c_uint64(0)
            )
            graphs[label] = executable
        info = dict(
            fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),
            metadata=meta,
            active_worlds=8,
            storage_widths={"direct": 8, "compact": 8},
            plan=plan_stats,
            grid=[plan[0].shape[1], 1],
            resources=resources,
            quality=quality,
            tensor_allocations=allocations,
            total_allocated_bytes=d.bytes,
            shared_topology_bytes=sum(x.nbytes for x in (desc, plan[0], plan[1])),
            scope="Paired fixed-Q50x8local graphs only after GPU quality gate. Original dense8 oracle. No CPU physics, JIT, dual/search/integration timing or runtime default adoption.",
        )
        if args.profile:
            info["profile_variant"] = args.profile
            info["profile_pc"] = args.profile_pc
            suffix = "-pc" if args.profile_pc else ""
            Path(f"results/precompute-{args.profile}{suffix}-input.json").write_text(
                json.dumps(info, indent=2) + "\n"
            )
            d.call("cuGraphLaunch", graphs[args.profile], d.stream)
            d.call("cuStreamSynchronize", d.stream)
            d.call("cuProfilerStart")
            if args.profile_pc:
                for color in range(8):
                    local(args.profile, color)
            else:
                d.call("cuGraphLaunch", graphs[args.profile], d.stream)
            d.call("cuStreamSynchronize", d.stream)
            d.call("cuProfilerStop")
        else:
            begin, end = C.c_void_p(), C.c_void_p()
            d.call("cuEventCreate", C.byref(begin), C.c_uint(0))
            d.call("cuEventCreate", C.byref(end), C.c_uint(0))
            samples = {label: [] for label in states}
            for repeat in range(5):
                for label in list(states)[:: 1 if repeat % 2 == 0 else -1]:
                    reset(label)
                    d.call("cuGraphLaunch", graphs[label], d.stream)
                    d.call("cuEventRecord", begin, d.stream)
                    d.call("cuGraphLaunch", graphs[label], d.stream)
                    d.call("cuEventRecord", end, d.stream)
                    d.call("cuEventSynchronize", end)
                    ms = C.c_float()
                    d.call("cuEventElapsedTime", C.byref(ms), begin, end)
                    samples[label].append(ms.value)
            info["samples_50_local_sweeps_ms"] = samples
            info["median_50_local_sweeps_ms"] = {
                label: statistics.median(values) for label, values in samples.items()
            }
            result_path.write_text(json.dumps(info, indent=2) + "\n")
            print("PRECOMPUTE_RESULT", json.dumps(info), flush=True)
        print("VERTEX_GPU_EXECUTION_END", flush=True)
    finally:
        d.call("cuCtxDestroy_v2", d.context)


if __name__ == "__main__":
    if os.environ.get("VERTEX_GPU_GUARD") != "1":
        raise SystemExit("Run through guard_gpu_check.py")
    main()
