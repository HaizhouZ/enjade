"""Stage/warp timestamps in diagnostic CUDA copies, no added synchronization."""

import ctypes as C
import json
from pathlib import Path
import numpy as np
from check_compact_cached import generated_kernel


def emit_sources():
    for label, source in [
        ("reference", "small-table-local"),
        ("cached", "contact-cache-local"),
        ("response", "contact-cache-response"),
    ]:
        text = Path(f"results/{source}.cu").read_text()
        assert text.count("int color)") == 2
        text = text.replace("int color)", "int color, unsigned long long* WarpTrace)")

        def mark(field, active=False, sm=False):
            predicate = (
                "((threadIdx.x & 31) == (__ffs(__activemask()) - 1))"
                if active
                else "((threadIdx.x & 31) == 0)"
            )
            extra = (
                'unsigned int sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); WarpTrace[slot+7]=sm;'
                if sm
                else ""
            )
            return f"""\n if {predicate} {{ unsigned long long stamp; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(stamp)); unsigned int slot=((color*gridDim.x+blockIdx.x)*4+threadIdx.x/32)*8; WarpTrace[slot+{field}]=stamp; {extra} }}\n"""

        begin = text.index(" {", text.index("__launch_bounds__")) + 2
        text = text[:begin] + mark(0, sm=True) + text[begin:]
        if label != "response":
            markers = [
                ("  for (int window =", 1, False),
                ("  for (int window_1 =", 2, False),
                ("  for (int window_2 =", 3, False),
                ("  int vertex_1 = Jobs[", 4, False),
                ("      mass = ", 5, True),
            ]
        else:
            markers = [
                ("      float depth =", 1, True),
                ("      bool active =", 2, True),
            ]
        for token, field, active in markers:
            assert text.count(token) == 1, (label, token)
            text = text.replace(token, mark(field, active) + token)
        end = text.rfind("}")
        text = text[:end] + mark(6) + text[end:]
        Path(f"results/contact-cache-trace-{label}.cu").write_text(text)


def run_trace(
    d, states, kernels, plan, reset, prepare, response, refresh, local, p, jobs, info
):
    nb = plan[0].shape[1]
    rb = (jobs.shape[1] + 15) // 16
    tk = {}
    resources = {}
    for name in ["reference", "cached", "response"]:
        tk[name], resources[name] = generated_kernel(
            d, f"results/contact-cache-trace-{name}"
        )
    traces = {}
    parity = {}
    for label in states:
        name = "reference" if label == "global" else "cached"
        state = states[label]
        raw = np.zeros((8, nb, 4, 8), np.uint64)
        rr = np.zeros((8, rb, 4, 8), np.uint64)
        ptr = d.upload(raw)
        rptr = d.upload(rr)
        original = kernels[label]["local"]

        def invoke(c, instrumented):
            state["color"].value = c
            if label == "table":
                state["WarpTrace"] = rptr
                d.launch(
                    tk["response"] if instrumented else response, state, rb, packs=1
                )
            state["WarpTrace"] = ptr
            d.launch(
                tk[name] if instrumented else original, state, nb, packs=1, smem=20480
            )

        outputs = []
        for instrumented in (False, True):
            reset(label)
            refresh(label)
            for c in range(8):
                invoke(c, instrumented)
            d.call("cuStreamSynchronize", d.stream)
            out = np.empty(len(p["reference"]) * 3 * 8, np.float32)
            d.call(
                "cuMemcpyDtoH_v2",
                C.c_void_p(out.ctypes.data),
                state["AllD"],
                C.c_size_t(out.nbytes),
            )
            outputs.append(out)
        parity[name] = bool(np.array_equal(*outputs))
        assert parity[name], name
        graph, exe = C.c_void_p(), C.c_void_p()
        d.call("cuStreamBeginCapture_v2", d.stream, C.c_int(0))
        for c in range(8):
            invoke(c, True)
        d.call("cuStreamEndCapture", d.stream, C.byref(graph))
        d.call("cuGraphInstantiateWithFlags", C.byref(exe), graph, C.c_uint64(0))
        samples = []
        responses = []
        d.call("cuGraphLaunch", exe, d.stream)
        for _ in range(3):
            d.call("cuGraphLaunch", exe, d.stream)
            d.call("cuStreamSynchronize", d.stream)
            d.call(
                "cuMemcpyDtoH_v2",
                C.c_void_p(raw.ctypes.data),
                ptr,
                C.c_size_t(raw.nbytes),
            )
            assert np.all(raw[..., 0] > 0) and np.all(raw[..., 6] >= raw[..., 0])
            samples.append(raw.copy())
            if label == "table":
                d.call(
                    "cuMemcpyDtoH_v2",
                    C.c_void_p(rr.ctypes.data),
                    rptr,
                    C.c_size_t(rr.nbytes),
                )
                responses.append(rr.copy())
        traces[name] = np.stack(samples)
        if responses:
            traces["response"] = np.stack(responses)
    np.savez(
        "results/contact-cache-stage-trace.npz",
        **traces,
        jobs=plan[0],
        ranges=plan[1],
        contact_jobs=jobs,
    )
    info.update(
        trace_resources=resources,
        trace_gpu_proposal_bitwise_parity=parity,
        trace_scope="Three warm fixed-Q eight-color graphs, per-warp timestamps; local stages initialization/membrane/bending/tet/contact accumulation/inertia+solve. Response stages gather/input/RHS/clamp/output+LHS coefficients. Warp-active leader at divergent scope boundaries; missing samples remain absent. No new barriers; instrumentation overhead and changed compiler resources are separate from original profiling.",
    )
    Path("results/contact-cache-stage-trace.json").write_text(
        json.dumps(info, indent=2) + "\n"
    )
    print("CONTACT_CACHE_TRACE", json.dumps(info), flush=True)


if __name__ == "__main__":
    emit_sources()
