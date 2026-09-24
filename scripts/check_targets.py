"""Source-only portability probe of the actual local solve; no device execution.

DAT, dual and cooperative sweep fusion are deliberately outside this probe.
The source dialect is selected for each backend before constructing TIR.
"""

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import tilelang
from tilelang import tvm
from diagnose_local import variant_source, math_source


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


MINIMAL = """
@T.prim_func
def apply(R: T.Tensor((6603, 3), "float32"), D: T.Tensor((6603, 3), "float32"), Factors: T.Tensor((6603,), "float32"), Q: T.Tensor((6603, 3), "float32")):
    with T.Kernel(T.ceildiv(6603 * 3, 256)) as bx:
        for j in T.Parallel(256):
            index = bx * 256 + j
            if index < 6603 * 3:
                v = index // 3
                k = index % 3
                delta = D[v, k] * Factors[v]
                D[v, k] = delta
                Q[v, k] = R[v, k] + delta

@T.prim_func
def reduce(A: T.Tensor((16, 8), "float32"), B: T.Tensor((16,), "float32")):
    with T.Kernel(1):
        partial = T.alloc_fragment((16, 8), "float32")
        total = T.alloc_fragment((16,), "float32")
        T.copy(A, partial)
        T.reduce_sum(partial, total, dim=1)
        T.copy(total, B)
"""


def run(a):
    a.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for target in a.targets:
        folder = a.output / target
        folder.mkdir()
        dialect = f"tilelang.{target}.language"
        math_name = "vertex_lab._target_math_" + target
        math_path = folder / "math.py"
        math_path.write_text(
            math_source(a.variant).replace(
                "import tilelang.language as T", f"import {dialect} as T"
            )
        )
        load(math_name, math_path)
        path = folder / "local.py"
        path.write_text(
            variant_source(a.variant)
            .replace("import tilelang.language as T", f"import {dialect} as T")
            .replace("from .tile_math import", f"from ._target_math_{target} import")
        )
        module = load("vertex_lab._target_local_" + target, path)
        probe_path = folder / "minimal.py"
        probe_path.write_text(f"import {dialect} as T\n" + MINIMAL)
        probe = load("vertex_lab._target_minimal_" + target, probe_path)
        for stage in ("apply", "reduce", "local"):
            print("SOURCE TARGET", target, stage, flush=True)
            row = {"target": target, "stage": stage, "runtime_tested": False}
            try:
                # Use library-default threads for the small feature probes.
                # Local probe only: 32 vertices keeps this fixed source launch
                # within the target's 256-thread limit, with capacity for inputs.
                with tvm.target.Target(target):
                    prim = (
                        module.make_staged.get_tir(
                            6603, "", blocks=32, vertices=32, mode="direct", fused=False
                        )
                        if stage == "local"
                        else getattr(probe, stage)
                    )
                    (folder / (stage + ".tir")).write_text(prim.script())
                    with tvm.transform.PassContext(
                        config={
                            "tl.disable_safe_memory_legalize": True,
                            "tl.if_stmt_binding_inline_replayable_binds": False,
                        }
                    ):
                        artifact = tilelang.engine.lower(
                            prim, target=target, enable_device_compile=False
                        )
                (folder / (stage + ".txt")).write_text(artifact.kernel_source)
                row.update(
                    source_generated=True, source_bytes=len(artifact.kernel_source)
                )
            except Exception as error:
                (folder / (stage + "-error.txt")).write_text(traceback.format_exc())
                row.update(source_generated=False, error=str(error).splitlines()[-1])
            rows.append(row)
            print(json.dumps(row), flush=True)
    (a.output / "summary.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--targets", nargs="+", default=["metal", "webgpu"])
    p.add_argument("--variant", default="apply-inferred")
    p.add_argument("--output", required=True, type=Path)
    run(p.parse_args())
