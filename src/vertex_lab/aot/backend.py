"""Baseline compilation policy.

Only this module owns the CUDA residency hint.
Numerical macros do not depend on it. Other device runtimes are out of scope.
"""

from pathlib import Path
import tilelang
import tilelang.cuda.language as CUDA


_compile_flags = ["--fmad=true", "-lineinfo", "-include", str(Path(__file__).resolve().parents[1] / "contact/contact_identity.cuh")]
_pass_configs = {
    "tl.disable_safe_memory_legalize": True,
    "tl.disable_warp_specialized": True,
    "tl.if_stmt_binding_inline_replayable_binds": False,
    tilelang.PassConfigKey.TL_PTXAS_REGISTER_USAGE_LEVEL: 10,
}
jit = tilelang.jit(
    compile_flags=_compile_flags,
    pass_configs=_pass_configs,
)

# Different worker warps can finish at different times: partial output must
# not overwrite another warp's shared center input before it has read it.
compact_jit = tilelang.jit(
    compile_flags=_compile_flags,
    pass_configs=_pass_configs | {"tl.disable_shared_memory_reuse": True},
)


@CUDA.macro
def compact_local_residency():
    """Selected compact2 CUDA compiler hint; numerical work/layout is unchanged."""
    CUDA.annotate_min_blocks_per_sm(3)


# Page consumers explicitly publish shared primary coordinates with a matching
# warp mask and barrier at the end of each tile. Automatic block barriers cannot
# infer these peer groups from __match_any_sync and must not be hoisted across
# their lane-dependent predicates.
grouped_jit = tilelang.jit(
    compile_flags=_compile_flags,
    pass_configs=_pass_configs | {"tl.disable_thread_storage_sync": True},
)

# The resident solver has explicit block joins at every producer/consumer
# boundary. Its static element ownership and shared aliases are not inferable
# by the automatic sync pass; no buffer lifetime is reused across phases.
resident_jit = tilelang.jit(
    compile_flags=_compile_flags,
    pass_configs=_pass_configs
    | {
        "tl.disable_shared_memory_reuse": True,
        "tl.disable_thread_storage_sync": True,
    },
)
