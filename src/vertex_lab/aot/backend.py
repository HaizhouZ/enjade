"""Baseline compilation policy.

Only this module owns the CUDA residency hint.
Numerical macros do not depend on it. Other device runtimes are out of scope.
"""

from pathlib import Path

import tilelang
import tilelang.language as T


@T.macro
def pcg_residency():
    T.annotate_min_blocks_per_sm(3)


def shared_or(destination, value):
    """Preserve shared address space; upstream int32 atomic_or emits global PTX."""
    T.evaluate(
        T.call_extern(destination.dtype, "atomicOr", T.address_of(destination), value)
    )


_compile_flags = [
    "--fmad=true",
    "-lineinfo",
    "-include",
    str(Path(__file__).resolve().parents[1] / "contact/contact_identity.cuh"),
]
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
