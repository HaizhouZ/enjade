"""Baseline compilation policy.

Only this module owns the CUDA residency hint.
Numerical macros do not depend on it. Other device runtimes are out of scope.
"""

import tilelang
import tilelang.cuda.language as CUDA


jit = tilelang.jit(
    compile_flags=["--fmad=true", "-lineinfo"],
    pass_configs={
        "tl.disable_safe_memory_legalize": True,
        "tl.disable_warp_specialized": True,
        "tl.if_stmt_binding_inline_replayable_binds": False,
        tilelang.PassConfigKey.TL_PTXAS_REGISTER_USAGE_LEVEL: 10,
    },
)


@CUDA.macro
def compact_local_residency():
    """Selected compact2 CUDA compiler hint; numerical work/layout is unchanged."""
    CUDA.annotate_min_blocks_per_sm(6)
