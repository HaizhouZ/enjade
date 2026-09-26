"""Generate a tiny GPU-only inverse-permutation error reduction."""

from pathlib import Path
import tilelang
import tilelang.language.common as T
import tvm
from vertex_lab.tile_backend import jit


@jit
def compare(n: int):
    @T.prim_func
    def main(
        A: T.Tensor((8, n * 3, 32), "float32"),
        B: T.Tensor((8, n * 3, 32), "float32"),
        Inverse: T.Tensor((n,), "int32"),
        Error: T.Tensor((1,), "float32"),
    ):
        with T.Kernel(T.ceildiv(n * 96, 128), 8) as (bx, wp):
            diff = T.alloc_fragment((128,), "float32")
            maximum = T.alloc_fragment((1,), "float32")
            for lane in T.Parallel(128):
                item = bx * 128 + lane
                diff[lane] = 0.0
                if item < n * 96:
                    value = T.abs(
                        A[wp, item // 32, item % 32]
                        - B[wp, Inverse[item // 96] * 3 + item // 32 % 3, item % 32]
                    )
                    # NaN/Inf must fail comparison, never disappear in max.
                    diff[lane] = T.if_then_else(value <= 3.402823466e38, value, 1e30)
            T.reduce_max(diff, maximum, dim=0)
            T.atomic_max(Error[0], maximum[0])

    return main


target = {"kind": "cuda", "arch": "sm_89"}
with (
    tvm.transform.PassContext(opt_level=3, config=compare.pass_configs),
    tvm.target.Target(target),
):
    artifact = tilelang.lower(
        compare.get_tir(6603),
        target=target,
        enable_host_codegen=False,
        enable_device_compile=False,
    )
Path("results/world-pack-compact-compare.cu").write_text(artifact.kernel_source)
print("COMPARISON_SOURCE_SAVED", flush=True)
