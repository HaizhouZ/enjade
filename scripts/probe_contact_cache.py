"""GPU-only cached contact comparison and inclusive paired timings."""

import ctypes as C
import json
import hashlib
from pathlib import Path
import statistics
import numpy as np
from check_compact_cached import generated_kernel
from vertex_lab.contact_cache_plan import contact_color_jobs


def run(d, states, kernels, plan, reset, p, i, args):
    n = len(p["reference"])
    cap = len(p["contact_ids"])
    ni = int(np.sum(p["contact_ids"] >= 0))
    jobs = contact_color_jobs(p)
    # Original small-table material/geometry path in both states.
    states["global"]["Ranges"] = states["global"]["TemplateRanges"]
    kernels["global"]["local"] = kernels["table"]["local"]
    kernels["global"]["static_prepare"] = kernels["table"]["static_prepare"]
    nb = plan[0].shape[1]
    cached, res = generated_kernel(d, "results/contact-cache-local")
    prepare, prep_res = generated_kernel(d, "results/contact-cache-prepare")
    response, response_res = generated_kernel(d, "results/contact-cache-response")
    allocations = {}
    for label in states:
        start = d.bytes
        for name, value in [
            ("ContactData", np.zeros((cap, 16, 8), np.float32)),
            ("ContactResponse", np.zeros((cap, 5, 8), np.float32)),
            ("ContactH", np.zeros((n, 6, 8), np.float32)),
            ("ContactPrevious", np.zeros((ni, 2, 8), np.float32)),
            ("ContactBranches", np.zeros((cap, 4, 8), np.int32)),
            ("ContactJobs", jobs),
        ]:
            states[label][name] = d.upload(value)
        allocations[label] = d.bytes - start
    # Same geometry table extent as the already uploaded table buffers.
    from vertex_lab.small_table_plan import small_table_plan
    from vertex_lab.storage_plan import build_storage_plan, MATERIALS

    worlds = []
    for w in range(8):
        q = dict(p)
        for name, _ in MATERIALS:
            q[name] = p[name].copy()
            q[name][:, :3] *= np.float32(1 + w / 1024)
        worlds.append(q)
    spec, *_ = build_storage_plan(worlds, storage_pack=8)
    arr, _ = small_table_plan(worlds, plan, spec)
    table_grid = (max(len(arr["GeometryReps"]), len(arr["MaterialReps"])) + 15) // 16
    del arr, worlds
    for label in states:
        d.launch(kernels[label]["static_prepare"], states[label], table_grid, packs=1)
        d.launch(prepare, states[label], (max(cap, n, ni) + 15) // 16, packs=1)
        reset(label)
    kernels["table"]["local"] = cached
    compare, _ = generated_kernel(d, "results/precompute-compare")
    factor_compare, _ = generated_kernel(d, "results/precompute-factor")
    error = d.upload(np.zeros(5, np.float32))
    he = np.zeros(5, np.float32)

    def difference(field, count):
        d.call("cuMemsetD32Async", error, C.c_uint(0), C.c_size_t(5), d.stream)
        d.launch(
            factor_compare if field == "Factors" else compare,
            dict(A=states["global"][field], B=states["table"][field], Error=error),
            (count * 8 + 127) // 128,
            smem=128,
            packs=1,
        )
        d.call("cuStreamSynchronize", d.stream)
        d.call("cuMemcpyDtoH_v2", C.c_void_p(he.ctypes.data), error, C.c_size_t(20))
        assert np.isfinite(he).all() and he[3] == 0, (field, he)
        return dict(
            max_abs=float(he[0]),
            nonfinite=int(he[3]),
            zero_pattern_differences=int(he[4]),
        )

    def local(label, c, trace=False):
        state = states[label]
        state["color"].value = c
        if label == "table":
            d.launch(response, state, (jobs.shape[1] + 15) // 16, packs=1)
        d.launch(kernels[label]["local"], state, nb, packs=1, smem=20480)

    def refresh(label):
        d.launch(kernels[label]["static_prepare"], states[label], table_grid, packs=1)
        if label == "table":
            d.launch(prepare, states[label], (max(cap, n, ni) + 15) // 16, packs=1)

    quality = []
    oracle_values = np.zeros(8, np.float32)
    if not args.profile and not args.block_trace:
        oracle, _ = generated_kernel(d, "results/contact-cache-verify")
        assert "Error" in oracle[1], "Expected verification binary"
        states["table"]["Error"] = d.upload(oracle_values)
        for sweep in range(50):
            # Exercise live stiffness updates without invalidating the cache.
            if sweep in (10, 20):
                bits = np.float32(250 if sweep == 10 else 100).view(np.uint32).item()
                for label in states:
                    d.call(
                        "cuMemsetD32Async",
                        states[label]["AllKs"],
                        C.c_uint(bits),
                        C.c_size_t(cap * 8),
                        d.stream,
                    )
            if sweep == 30:
                # Explicit geometry/history epoch refresh: reset and reconstruct.
                for label in states:
                    d.launch(
                        prepare, states[label], (max(cap, n, ni) + 15) // 16, packs=1
                    )
            for c in range(8):
                for label in states:
                    local(label, c)
                d.launch(oracle, states["table"], (n + 15) // 16, packs=1)
                row = dict(sweep=sweep, color=c, proposals=difference("AllD", n * 3))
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
        d.call("cuStreamSynchronize", d.stream)
        d.call(
            "cuMemcpyDtoH_v2",
            C.c_void_p(oracle_values.ctypes.data),
            states["table"]["Error"],
            C.c_size_t(oracle_values.nbytes),
        )
        Path("results/contact-cache-oracle.json").write_text(
            json.dumps(
                dict(
                    zip(
                        [
                            "force_abs",
                            "force_relative",
                            "H_abs",
                            "H_relative",
                            "branch_mismatches",
                            "active_count",
                            "damping_count",
                            "incidence_count",
                        ],
                        map(float, oracle_values),
                    )
                ),
                indent=2,
            )
            + "\n"
        )
        assert (
            np.isfinite(oracle_values).all()
            and oracle_values[7] > 0
            and oracle_values[4] == 0
            and oracle_values[1] < 1e-4
            and oracle_values[3] < 1e-4
        ), oracle_values
        Path("results/contact-cache-quality.json").write_text(
            json.dumps(quality, indent=2) + "\n"
        )
        print(
            "CONTACT_CACHE_QUALITY",
            json.dumps(
                {
                    f: max(r[f]["max_abs"] for r in quality)
                    for f in ("proposals", "factors", "positions")
                }
            ),
            flush=True,
        )
    # Restore original K outside timing (all original per-contact values retained).
    for label in states:
        ks = np.repeat(p["contact_params"][:, :1], 8, axis=1).copy()
        d.call(
            "cuMemcpyHtoD_v2",
            states[label]["AllKs"],
            C.c_void_p(ks.ctypes.data),
            C.c_size_t(ks.nbytes),
        )
        reset(label)
        refresh(label)
    info = dict(
        fixture_sha256=hashlib.sha256(
            Path("data/native-probes/probe_110/sweep.npz").read_bytes()
        ).hexdigest(),
        resources=dict(local=res, prepare=prep_res, response=response_res),
        extra_allocations=allocations,
        contact_jobs_per_color=np.sum(jobs >= 0, axis=1).tolist(),
        contact_incidences=ni,
        scope="Original small-table vs identical materials plus parallel current-color contact response and incremental vertex LHS. Timed50fixed-Qsweeps include one table/geometry refresh and all400response dispatches. Not a complete physical substep.50evolving local/DAT/apply sweeps tested separately, including stiffness changes and explicit refresh.",
    )
    if args.block_trace:
        from trace_contact_cache import run_trace

        run_trace(
            d,
            states,
            kernels,
            plan,
            reset,
            prepare,
            response,
            refresh,
            local,
            p,
            jobs,
            info,
        )
        return
    graphs = {}
    for label in states:
        graph, exe = C.c_void_p(), C.c_void_p()
        d.call("cuStreamBeginCapture_v2", d.stream, C.c_int(0))
        refresh(label)
        for _ in range(50):
            for c in range(8):
                local(label, c)
        d.call("cuStreamEndCapture", d.stream, C.byref(graph))
        d.call("cuGraphInstantiateWithFlags", C.byref(exe), graph, C.c_uint64(0))
        graphs[label] = exe
    if args.profile:
        Path(
            f"results/contact-cache-{args.profile}{args.profile_tag}-input.json"
        ).write_text(json.dumps(info, indent=2) + "\n")
        d.call("cuGraphLaunch", graphs[args.profile], d.stream)
        d.call("cuStreamSynchronize", d.stream)
        d.call("cuProfilerStart")
        if args.profile_pc:
            for c in range(8):
                local(args.profile, c)
        else:
            d.call("cuGraphLaunch", graphs[args.profile], d.stream)
        d.call("cuStreamSynchronize", d.stream)
        d.call("cuProfilerStop")
    else:
        begin, end = C.c_void_p(), C.c_void_p()
        d.call("cuEventCreate", C.byref(begin), C.c_uint(0))
        d.call("cuEventCreate", C.byref(end), C.c_uint(0))
        samples = {label: [] for label in states}
        for rep in range(5):
            for label in list(states)[:: 1 if rep % 2 == 0 else -1]:
                reset(label)
                d.call("cuGraphLaunch", graphs[label], d.stream)
                d.call("cuEventRecord", begin, d.stream)
                d.call("cuGraphLaunch", graphs[label], d.stream)
                d.call("cuEventRecord", end, d.stream)
                d.call("cuEventSynchronize", end)
                ms = C.c_float()
                d.call("cuEventElapsedTime", C.byref(ms), begin, end)
                samples[label].append(ms.value)
        info["samples_ms"] = samples
        info["median_ms"] = {k: statistics.median(v) for k, v in samples.items()}
        Path("results/contact-cache-check.json").write_text(
            json.dumps(info, indent=2) + "\n"
        )
        print("CONTACT_CACHE_RESULT", json.dumps(info), flush=True)
