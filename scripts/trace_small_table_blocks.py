"""Diagnostic timestamps only; generated numerical CUDA body is retained verbatim."""

import ctypes as C
import json
from pathlib import Path
import numpy as np
from check_compact_cached import generated_kernel


def emit_sources():
    for label, source in [
        ("global", "storage-pack8-directw8-fp32"),
        ("table", "small-table-local"),
    ]:
        text = Path(f"results/{source}.cu").read_text()
        assert text.count("int color)") == 2
        text = text.replace("int color)", "int color, unsigned long long* WarpTrace)")
        begin = text.index(" {", text.index("__launch_bounds__")) + 2
        start = """
  if ((threadIdx.x & 31) == 0) {
    unsigned long long stamp;
    unsigned int sm;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(stamp));
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    unsigned int slot = ((color * gridDim.x + blockIdx.x) * 4 + threadIdx.x / 32) * 4;
    WarpTrace[slot] = stamp;
    WarpTrace[slot + 2] = sm;
  }
"""
        text = text[:begin] + start + text[begin:]
        marker = "  int vertex_1 = Jobs["
        assert text.count(marker) == 1
        mark = """
  if ((threadIdx.x & 31) == 0) {
    unsigned long long stamp;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(stamp));
    unsigned int slot = ((color * gridDim.x + blockIdx.x) * 4 + threadIdx.x / 32) * 4;
    WarpTrace[slot + 3] = stamp;
  }
"""
        text = text.replace(marker, mark + marker)
        end = text.rfind("}")
        text = (
            text[:end]
            + """
  if ((threadIdx.x & 31) == 0) {
    unsigned long long stamp;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(stamp));
    unsigned int slot = ((color * gridDim.x + blockIdx.x) * 4 + threadIdx.x / 32) * 4;
    WarpTrace[slot + 1] = stamp;
  }
"""
            + text[end:]
        )
        Path(f"results/small-table-blocktrace-{label}.cu").write_text(text)


def run(d, states, kernels, plan, reset):
    traces, resource, parity = {}, {}, {}
    nb = plan[0].shape[1]
    for label in states:
        kernel, resource[label] = generated_kernel(
            d, f"results/small-table-blocktrace-{label}"
        )
        raw = np.zeros((8, nb, 4, 4), np.uint64)
        states[label]["WarpTrace"] = d.upload(raw)
        results = []
        for instrumented in (False, True):
            reset(label)
            for c in range(8):
                states[label]["color"].value = c
                d.launch(
                    kernel if instrumented else kernels[label]["local"],
                    states[label],
                    nb,
                    packs=1,
                    smem=20480 if label == "table" else 0,
                )
            d.call("cuStreamSynchronize", d.stream)
            # Read outputs to compare identical GPU executions; no host physics.
            outputs = {}
            for name, count in [("AllD", 6603 * 3 * 8), ("Factors", 6603 * 8)]:
                out = np.empty(count, np.float32)
                d.call(
                    "cuMemcpyDtoH_v2",
                    C.c_void_p(out.ctypes.data),
                    states[label][name],
                    C.c_size_t(out.nbytes),
                )
                outputs[name] = out
            results.append(outputs)
        parity[label] = {
            name: bool(np.array_equal(results[0][name], results[1][name]))
            for name in results[0]
        }
        assert all(parity[label].values())
        graph, executable = C.c_void_p(), C.c_void_p()
        d.call("cuStreamBeginCapture_v2", d.stream, C.c_int(0))
        for c in range(8):
            states[label]["color"].value = c
            d.launch(
                kernel,
                states[label],
                nb,
                packs=1,
                smem=20480 if label == "table" else 0,
            )
        d.call("cuStreamEndCapture", d.stream, C.byref(graph))
        d.call("cuGraphInstantiateWithFlags", C.byref(executable), graph, C.c_uint64(0))
        # One warm graph and three bounded traces. Each color has a unique slot.
        d.call("cuGraphLaunch", executable, d.stream)
        samples = []
        for _ in range(3):
            d.call("cuGraphLaunch", executable, d.stream)
            d.call("cuStreamSynchronize", d.stream)
            d.call(
                "cuMemcpyDtoH_v2",
                C.c_void_p(raw.ctypes.data),
                states[label]["WarpTrace"],
                C.c_size_t(raw.nbytes),
            )
            np.save(f"results/small-table-blocktrace-{label}-last.npy", raw)
            assert (raw[..., 0] > 0).all()
            assert (raw[..., 1] >= raw[..., 0]).all()
            assert np.all(raw[:, :, 0:1, 2] == raw[:, :, :, 2])
            samples.append(raw.copy())
        traces[label] = np.stack(samples)
    np.savez(
        "results/small-table-blocktrace.npz", **traces, jobs=plan[0], ranges=plan[1]
    )
    info = dict(
        resources=resource,
        parity=parity,
        scope="Independent CUDA timestamp instrumentation of saved TileLang bodies. Per-warp globaltimer entry/exit and SM ID; no extra barriers. Three fixed-Q eight-color graph samples; timing includes instrumentation and is not original Nsight timing.",
    )
    Path("results/small-table-blocktrace.json").write_text(
        json.dumps(info, indent=2) + "\n"
    )
    print("BLOCK_TRACE_RESULT", json.dumps(info), flush=True)


if __name__ == "__main__":
    emit_sources()
