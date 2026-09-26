"""Factored small tables versus direct with the same decoded FP16 geometry.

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
from vertex_lab.small_table_plan import small_table_plan
from vertex_lab.fields import Field
from vertex_lab.packing import FLOAT, pack
from vertex_lab.storage_plan import build_storage_plan, MATERIALS
from vertex_lab.world_pack_plan import topology_plan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--coop-profile", type=int, choices=(128, 2))
    parser.add_argument("--coop-components", type=int, choices=(1, 4), default=1)
    parser.add_argument("--coop-check-only", action="store_true")
    parser.add_argument("--coop-historical", action="store_true")
    parser.add_argument("--coop-saturation", action="store_true")
    parser.add_argument("--double-vertices", action="store_true")
    parser.add_argument(
        "--saturation-profile",
        choices=("baseline1", "baseline2", "baseline4", "resident1", "resident2"),
    )
    parser.add_argument(
        "--historical-profile",
        choices=(
            "old_contact_cache",
            "compact_direct",
            "compact2",
            "compact2_generic_first",
            "direct_local_only",
            "coop2_local_only",
            "scheduling",
        ),
    )
    parser.add_argument("--profile", choices=("table", "global"))
    parser.add_argument("--profile-pc", action="store_true")
    parser.add_argument("--profile-tag", default="")
    parser.add_argument("--block-trace", action="store_true")
    parser.add_argument("--contact-cache", action="store_true")
    parser.add_argument("--index-pipeline", action="store_true")
    parser.add_argument("--compact-static", choices=("uniform-coop",))
    parser.add_argument("--index-control", action="store_true")
    parser.add_argument("--index-profile-evolving", action="store_true")
    parser.add_argument(
        "--index-extension",
        choices=(
            "boundary",
            "contact",
            "full",
            "response",
            "complete",
            "payload",
            "payload-early",
        ),
    )
    parser.add_argument("--index-timing-only", action="store_true")
    parser.add_argument("--fp32-reference", action="store_true")
    args = parser.parse_args()
    if args.fp32_reference and args.profile:
        parser.error("FP32 rounding check is separate from profiling")
    if (
        args.profile_pc
        and args.profile != "table"
        and not (args.contact_cache or args.index_pipeline)
    ):
        parser.error("--profile-pc requires --profile table")
    fixture = Path("data/native-probes/probe_110/sweep.npz")
    p = dict(np.load(fixture))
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
    plan = topology_plan(p, vertices=16)
    desc = direct_descriptors(plan, spec, storage_pack=8)
    table_plan, table_meta = small_table_plan(worlds, plan, spec)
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
        for label, width in (("global", 8), ("table", 8)):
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
            state.update({name: d.upload(value) for name, value in table_plan.items()})
            if label == "table":
                state["Ranges"] = state["TemplateRanges"]
            state["GeometryTable"] = d.upload(
                np.zeros((len(table_plan["GeometryReps"]), 16, 8), np.float16)
            )
            state["MaterialTemplates"] = d.upload(
                np.zeros((len(table_plan["MaterialReps"]), 8, 8), np.float32)
            )
            state["AllFactors"] = state["Factors"]
            states[label] = state
            allocations[label] = d.bytes - start_bytes
            prefix = "results/storage-pack8-" if width == 8 else "results/storage-"
            local_prefix = (
                "results/small-table-local"
                if label == "table"
                else prefix + "directw8-fp32"
            )
            local_kernel, resource = generated_kernel(d, local_prefix)
            assert resource["local_bytes"] == resource["static_shared_bytes"] == 0
            resident = C.c_int()
            d.call(
                "cuOccupancyMaxActiveBlocksPerMultiprocessor",
                C.byref(resident),
                local_kernel[0],
                C.c_int(local_kernel[2]),
                C.c_size_t(20480 if label == "table" else 0),
            )
            resource["resident_blocks_per_sm"] = resident.value
            resources[label] = resource
            stages = {"local": local_kernel}
            for stage in ("rest", "prior", "material", "dat", "apply"):
                stages[stage], _ = generated_kernel(d, prefix + stage + "-fp32")
            stages["prepare"] = (
                generated_kernel(d, prefix + "prepare-fp32")[0]
                if width == 8
                else d.kernel(PREPARE)
            )
            if label == "table":
                stages["static_prepare"], _ = generated_kernel(
                    d, "results/small-table-prepare"
                )
            if label == "global":
                stages["round"], _ = generated_kernel(d, "results/small-table-round")
            kernels[label] = stages
        del iv, fv, worlds
        compare, _ = generated_kernel(d, "results/precompute-compare")
        compare_factor, _ = generated_kernel(d, "results/precompute-factor")
        error = d.upload(np.zeros(5, np.float32))
        host_error = np.zeros(5, np.float32)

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
                smem=20480 if label == "table" else 0,
            )

        def difference(field, count):
            d.call("cuMemsetD32Async", error, C.c_uint(0), C.c_size_t(5), d.stream)
            d.launch(
                compare_factor if field == "Factors" else compare,
                dict(A=states["global"][field], B=states["table"][field], Error=error),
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
            assert (
                np.isfinite(host_error).all()
                and (args.fp32_reference or host_error[0] == 0)
                and host_error[3] == 0
                and (args.fp32_reference or host_error[4] == 0)
            ), (field, result)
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
            if label == "table":
                d.launch(
                    kernels[label]["static_prepare"],
                    states[label],
                    (
                        max(
                            len(table_plan["GeometryReps"]),
                            len(table_plan["MaterialReps"]),
                        )
                        + 15
                    )
                    // 16,
                    packs=1,
                )
            elif not args.fp32_reference and not args.compact_static:
                d.launch(
                    kernels[label]["round"],
                    states[label],
                    (spec.geometry + 15) // 16,
                    packs=1,
                )
            reset(label)
        if args.compact_static:
            from probe_compact_static import run

            run(d, states, kernels, plan, reset, p, i, args)
            return
        if args.index_pipeline:
            from probe_index_pipeline import run

            run(d, states, kernels, plan, reset, p, i, args)
            return
        if args.contact_cache:
            from probe_contact_cache import run

            run(d, states, kernels, plan, reset, p, i, args)
            print("VERTEX_GPU_EXECUTION_END", flush=True)
            return
        if args.block_trace:
            from trace_small_table_blocks import run

            run(d, states, kernels, plan, reset)
            print("VERTEX_GPU_EXECUTION_END", flush=True)
            return
        quality = []
        if not args.profile:
            for color in range(8):
                for label in states:
                    local(label, color)
                row = dict(color=color, proposals=difference("AllD", n * 3))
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
                        kernels[label]["apply"], states[label], (n + 3) // 4, packs=1
                    )
                row["positions"] = difference("AllQ", n * 3)
                quality.append(row)
        if args.fp32_reference:
            Path("results/small-table-fp32-reference.json").write_text(
                json.dumps(
                    dict(
                        quality=quality,
                        geometry_rounding=table_meta["geometry_rounding"],
                        scope="Original FP32 geometry versus factored FP16 geometry, eight evolving colors; error reporting only, not adoption or full dynamics.",
                    ),
                    indent=2,
                )
                + "\n"
            )
            print("SMALL_TABLE_FP32_ROUNDING", json.dumps(quality), flush=True)
            print("VERTEX_GPU_EXECUTION_END", flush=True)
            return
        graphs = {}
        for label in states:
            reset(label)
            graph, executable = C.c_void_p(), C.c_void_p()
            d.call("cuStreamBeginCapture_v2", d.stream, C.c_int(0))
            if label == "table":
                # Conservatively charge one static-table refresh per 50 sweeps.
                d.launch(
                    kernels[label]["static_prepare"],
                    states[label],
                    (
                        max(
                            len(table_plan["GeometryReps"]),
                            len(table_plan["MaterialReps"]),
                        )
                        + 15
                    )
                    // 16,
                    packs=1,
                )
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
            table_metadata=table_meta,
            active_worlds=8,
            storage_widths={"global": 8, "table": 8},
            grid=[plan[0].shape[1], 1],
            resources=resources,
            quality=quality,
            tensor_allocations=allocations,
            total_allocated_bytes=d.bytes,
            shared_topology_bytes=sum(x.nbytes for x in (desc, plan[0], plan[1])),
            scope="Paired fixed-Q50x8local graphs, same decoded FP16 geometry; includes one small-table preparation for compressed variant. One complete local/DAT/apply sweep checked on GPU outside timing. No CPU physics, JIT, per-sweep repacking, dual/search/integration timing or runtime default adoption.",
        )
        if args.profile:
            info["profile_variant"] = args.profile
            info["profile_pc"] = args.profile_pc
            suffix = "-pc" if args.profile_pc else ""
            Path(
                f"results/small-table-{args.profile}{args.profile_tag}{suffix}-input.json"
            ).write_text(json.dumps(info, indent=2) + "\n")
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
            Path("results/small-table-check.json").write_text(
                json.dumps(info, indent=2) + "\n"
            )
            print("SMALL_TABLE_RESULT", json.dumps(info), flush=True)
        print("VERTEX_GPU_EXECUTION_END", flush=True)
    finally:
        d.call("cuCtxDestroy_v2", d.context)


if __name__ == "__main__":
    if os.environ.get("VERTEX_GPU_GUARD") != "1":
        raise SystemExit("Run through guard_gpu_check.py")
    main()
