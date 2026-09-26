"""Bounded GPU-only three-coloring comparison using unchanged contact-cache math."""

import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import statistics
import numpy as np
from check_compact_cached import generated_kernel
from profile_world_pack_cached import Driver
from vertex_lab.packing import FLOAT
from vertex_lab.storage_plan import build_storage_plan, MATERIALS
from vertex_lab.small_table_plan import small_table_plan
from vertex_lab.world_pack_plan import topology_plan
from vertex_lab.direct_plan import direct_descriptors
from vertex_lab.contact_cache_plan import contact_color_jobs
from vertex_lab.dsatur_plan import recolor_fixture


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quality-only", action="store_true")
    args = parser.parse_args()
    original = dict(np.load("data/native-probes/probe_110/sweep.npz"))
    n, cap = len(original["reference"]), len(original["contact_ids"])
    incidences = int(np.sum(original["contact_ids"] >= 0))
    d = Driver()
    try:
        d.call("cuStreamCreate", C.byref(d.stream), C.c_uint(1))
        common = {}
        for stage in ("prepare", "rest", "prior", "material", "dat", "apply"):
            common[stage] = generated_kernel(d, f"results/storage-pack8-{stage}-fp32")[
                0
            ]
        common["table_prepare"] = generated_kernel(d, "results/small-table-prepare")[0]
        common["contact_prepare"] = generated_kernel(
            d, "results/contact-cache-prepare"
        )[0]
        common["compare"] = generated_kernel(d, "results/precompute-compare")[0]
        for line in (
            Path("results/dsatur-original-metrics.sha256").read_text().splitlines()
        ):
            digest, path = line.split()
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
        common["metrics"] = generated_kernel(d, "results/dsatur-original-metrics")[0]
        states, kernels, records = {}, {}, {}
        for name in ("original", "raw", "balanced"):
            p, i, f = recolor_fixture(original, name)
            worlds = []
            for w in range(8):
                q = dict(p)
                for field, _ in MATERIALS:
                    q[field] = p[field].copy()
                    q[field][:, :3] *= np.float32(1 + w / 1024)
                worlds.append(q)
            spec, ids, materials, _ = build_storage_plan(worlds, storage_pack=8)
            plan = topology_plan(p, vertices=16)
            tables, table_meta = small_table_plan(worlds, plan, spec)
            desc = direct_descriptors(plan, spec, storage_pack=8)
            jobs = contact_color_jobs(p)
            iv = np.repeat(i[:, None], 8, axis=1)
            fv = np.repeat(f[:, None], 8, axis=1)
            for w in range(8):
                for field, _ in MATERIALS:
                    start = int(i[FLOAT[field]])
                    fv[start : start + worlds[w][field].size, w] = worlds[w][
                        field
                    ].ravel()
            state = {"AllI": d.upload(iv), "AllF": d.upload(fv), "color": C.c_int(0)}
            for field, value in (
                ("AllQ", np.repeat(p["reference"].reshape(-1, 1), 8, axis=1)),
                ("AllD", np.zeros((n * 3, 8), np.float32)),
                ("Factors", np.ones((n, 8), np.float32)),
                ("AllLam", np.repeat(p["contact_lam"].reshape(-1, 1), 8, axis=1)),
                ("AllKs", np.repeat(p["contact_params"][:, :1], 8, axis=1)),
                ("Geometry", np.zeros((spec.geometry, 8), np.float32)),
                ("Prior", np.zeros((spec.prior, 8), np.float32)),
                ("Valid", np.zeros((spec.ne, 8), np.uint8)),
                ("Volumes", np.zeros((spec.nz, 8), np.float32)),
                ("MaterialIds", ids),
                ("MaterialTable", materials),
                (
                    "PreparedMaterials",
                    np.zeros((sum(spec.capacities), 8, 8), np.float32),
                ),
                ("Jobs", plan[0]),
                ("Descriptors", desc),
                (
                    "GeometryTable",
                    np.zeros((len(tables["GeometryReps"]), 16, 8), np.float16),
                ),
                (
                    "MaterialTemplates",
                    np.zeros((len(tables["MaterialReps"]), 8, 8), np.float32),
                ),
                ("ContactData", np.zeros((cap, 16, 8), np.float32)),
                ("ContactResponse", np.zeros((cap, 5, 8), np.float32)),
                ("ContactH", np.zeros((n, 6, 8), np.float32)),
                ("ContactPrevious", np.zeros((incidences, 2, 8), np.float32)),
                ("ContactBranches", np.zeros((cap, 4, 8), np.int32)),
                ("ContactJobs", jobs),
                ("Stats", np.zeros(8, np.float32)),
            ):
                state[field] = d.upload(value)
            state.update({field: d.upload(value) for field, value in tables.items()})
            state["AllFactors"] = state["Factors"]
            state["Ranges"] = state["TemplateRanges"]
            prefix = (
                "results/contact-cache-"
                if name == "original"
                else f"results/dsatur-{name}-cache-"
            )
            kk, resource = {}, {}
            for stage in ("local", "response"):
                if name != "original":
                    for line in (
                        Path(prefix + stage + ".sha256").read_text().splitlines()
                    ):
                        digest, path = line.split()
                        assert (
                            hashlib.sha256(Path(path).read_bytes()).hexdigest()
                            == digest
                        )
                kk[stage], resource[stage] = generated_kernel(d, prefix + stage)
                assert resource[stage]["local_bytes"] == 0
            states[name], kernels[name] = state, kk
            records[name] = dict(
                colors=plan[0].shape[0],
                blocks=plan[0].shape[1],
                vertex_counts=np.bincount(p["particle_colors"]).tolist(),
                launched_local_blocks=int(plan[0].shape[0] * plan[0].shape[1]),
                occupied_local_blocks=int(sum(np.any(plan[0] >= 0, axis=2).ravel())),
                contact_jobs=jobs.shape[1],
                contact_jobs_per_color=np.sum(jobs >= 0, axis=1).tolist(),
                table_grid=(
                    max(len(tables["GeometryReps"]), len(tables["MaterialReps"])) + 15
                )
                // 16,
                table_plan=table_meta,
                resources=resource,
            )
            print(
                "VERTEX_GPU_EXECUTION_BEGIN", flush=True
            ) if name == "original" else None
            for stage, count in (
                ("prepare", max(spec.nt, spec.ne, spec.nz)),
                ("rest", spec.geometry),
                ("prior", max(spec.prior, spec.ne, spec.nz)),
                ("material", sum(spec.capacities)),
            ):
                d.launch(common[stage], state, (count + 3) // 4, packs=1)

        def reset(name):
            s = states[name]
            d.call(
                "cuMemsetD32Async",
                s["AllD"],
                C.c_uint(0),
                C.c_size_t(n * 3 * 8),
                d.stream,
            )
            d.call(
                "cuMemcpyDtoDAsync_v2",
                s["AllQ"],
                C.c_uint64(s["AllF"].value + int(i[FLOAT["reference"]]) * 8 * 4),
                C.c_size_t(n * 3 * 8 * 4),
                d.stream,
            )

        def refresh(name):
            d.launch(
                common["table_prepare"],
                states[name],
                records[name]["table_grid"],
                packs=1,
            )
            d.launch(
                common["contact_prepare"],
                states[name],
                (max(n, cap, incidences) + 15) // 16,
                packs=1,
            )

        def sweep(name, full):
            s = states[name]
            r = records[name]
            for c in range(r["colors"]):
                s["color"].value = c
                d.launch(
                    kernels[name]["response"],
                    s,
                    (r["contact_jobs"] + 15) // 16,
                    packs=1,
                )
                d.launch(kernels[name]["local"], s, r["blocks"], packs=1, smem=20480)
                if full:
                    d.launch(
                        common["dat"],
                        s,
                        (len(original["dat_candidates"]) + 3) // 4,
                        packs=1,
                    )
                    d.launch(common["apply"], s, (n + 3) // 4, packs=1)

        error = d.upload(np.zeros(5, np.float32))

        def compare(name, field="AllD"):
            d.call("cuMemsetD32Async", error, C.c_uint(0), C.c_size_t(5), d.stream)
            d.launch(
                common["compare"],
                dict(A=states["original"][field], B=states[name][field], Error=error),
                (n * 3 * 8 + 127) // 128,
                packs=1,
                smem=128,
            )
            out = np.zeros(5, np.float32)
            d.call("cuStreamSynchronize", d.stream)
            d.call(
                "cuMemcpyDtoH_v2",
                C.c_void_p(out.ctypes.data),
                error,
                C.c_size_t(out.nbytes),
            )
            return out.tolist()

        # Identical Q: all vertices update once regardless of coloring.
        for name in states:
            reset(name)
            refresh(name)
            sweep(name, False)
        same_state = {name: compare(name) for name in ("raw", "balanced")}
        assert all(r[0] <= 1e-7 and r[3] == 0 for r in same_state.values()), same_state
        print("DSATUR_FIXED_STATE", same_state, flush=True)
        quality = {name: [] for name in states}
        initial = np.zeros(8, np.float32)
        initial[4] = 1e30
        for name in states:
            reset(name)
            refresh(name)
        for step in range(1, 51):
            for name in states:
                sweep(name, True)
                if step in (5, 10, 20, 50):
                    d.call("cuStreamSynchronize", d.stream)
                    d.call(
                        "cuMemcpyHtoD_v2",
                        states[name]["Stats"],
                        C.c_void_p(initial.ctypes.data),
                        C.c_size_t(initial.nbytes),
                    )
                    d.launch(
                        common["metrics"],
                        states[name],
                        (max(n, cap, spec.nz) + 15) // 16,
                        packs=1,
                    )
                    out = np.zeros(8, np.float32)
                    d.call("cuStreamSynchronize", d.stream)
                    d.call(
                        "cuMemcpyDtoH_v2",
                        C.c_void_p(out.ctypes.data),
                        states[name]["Stats"],
                        C.c_size_t(out.nbytes),
                    )
                    assert np.isfinite(out).all() and out[0] == 0 and out[6] <= 1e-7, (
                        name,
                        step,
                        out,
                    )
                    quality[name].append(
                        dict(
                            sweeps=step,
                            nonfinite=int(out[0]),
                            max_motion_m=float(out[1]),
                            rms_motion_m=float(np.sqrt(out[2] / (n * 8))),
                            nonpositive_tets=int(out[3]),
                            min_volume_ratio=float(out[4]),
                            max_frozen_contact_depth_m=float(out[5]),
                            position_displacement_consistency_m=float(out[6]),
                            positive_frozen_contact_depth_count=int(out[7]),
                        )
                    )
            if step in (5, 10, 20, 50):
                for name in ("raw", "balanced"):
                    difference = compare(name, "AllQ")
                    assert difference[3] == 0
                    quality[name][-1]["max_coordinate_difference_from_original_m"] = (
                        difference[0]
                    )
                    quality[name][-1]["rms_coordinate_difference_from_original_m"] = (
                        float(np.sqrt(difference[1] / (n * 3 * 8)))
                    )
        if args.quality_only:
            target = Path("results/dsatur-gpu.json")
            prior = json.loads(target.read_text())
            for name in states:
                assert (
                    prior["metadata"][name]["resources"] == records[name]["resources"]
                )
            prior["quality"] = quality
            prior["same_fixed_state_differences"] = same_state
            target.write_text(json.dumps(prior, indent=2) + "\n")
            print("DSATUR_QUALITY", json.dumps(quality), flush=True)
            print("VERTEX_GPU_EXECUTION_END", flush=True)
            return
        # Both scopes include cache/table refresh; full scope includes every DAT/apply.
        graphs = {}
        for scope, full in (("local_only", False), ("prepared_sweep", True)):
            for name in states:
                graph, exe = C.c_void_p(), C.c_void_p()
                d.call("cuStreamBeginCapture_v2", d.stream, C.c_int(0))
                refresh(name)
                for _ in range(50):
                    sweep(name, full)
                d.call("cuStreamEndCapture", d.stream, C.byref(graph))
                d.call(
                    "cuGraphInstantiateWithFlags", C.byref(exe), graph, C.c_uint64(0)
                )
                graphs[scope, name] = exe
        begin, end = C.c_void_p(), C.c_void_p()
        d.call("cuEventCreate", C.byref(begin), C.c_uint(0))
        d.call("cuEventCreate", C.byref(end), C.c_uint(0))
        timing = {
            scope: {name: [] for name in states}
            for scope in ("local_only", "prepared_sweep")
        }
        for scope in timing:
            for rep in range(5):
                order = list(states)
                order = order[rep % 3 :] + order[: rep % 3]
                for name in order:
                    reset(name)
                    d.call("cuGraphLaunch", graphs[scope, name], d.stream)
                    reset(name)
                    d.call("cuEventRecord", begin, d.stream)
                    d.call("cuGraphLaunch", graphs[scope, name], d.stream)
                    d.call("cuEventRecord", end, d.stream)
                    d.call("cuEventSynchronize", end)
                    ms = C.c_float()
                    d.call("cuEventElapsedTime", C.byref(ms), begin, end)
                    timing[scope][name].append(ms.value)
        result = dict(
            fixture_sha256=hashlib.sha256(
                Path("data/native-probes/probe_110/sweep.npz").read_bytes()
            ).hexdigest(),
            worlds=8,
            vertices_per_world=n,
            metadata=records,
            same_fixed_state_differences=same_state,
            quality=quality,
            samples_50sweeps_ms=timing,
            median_50sweeps_ms={
                scope: {k: statistics.median(v) for k, v in cases.items()}
                for scope, cases in timing.items()
            },
            scope="Frozen captured collision/reference/dual; 50 nonlinear sweeps. Prepared scope includes all per-color DAT/apply, one cache/table refresh. Excludes search, dual, integration and input reset; not full dynamic substep.",
        )
        Path("results/dsatur-gpu.json").write_text(json.dumps(result, indent=2) + "\n")
        print("DSATUR_RESULT", json.dumps(result["median_50sweeps_ms"]), flush=True)
        print("DSATUR_QUALITY", json.dumps(quality), flush=True)
        print("VERTEX_GPU_EXECUTION_END", flush=True)
    finally:
        d.call("cuCtxDestroy_v2", d.context)


if __name__ == "__main__":
    if os.environ.get("VERTEX_GPU_GUARD") != "1":
        raise SystemExit("Run through guard_gpu_check.py")
    main()
