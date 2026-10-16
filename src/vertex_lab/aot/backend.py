"""Compilation policy and device operations missing native TileLang equivalents.

Numerical code uses TileLang arithmetic and vector memory operations. This owner
contains CAS, masked warp OR, a compiler template fix and graph continuation.
"""

from pathlib import Path

import tilelang
import tilelang.language as T


@T.macro
def pcg_residency():
    T.annotate_min_blocks_per_sm(3)


@tilelang.register_cuda_postproc
def shared_atomic_template(source, target):
    """Fix 0.1.14's global-only AtomicOr without modifying the installed package."""
    include = "#include <tl_templates/cuda/atomic.h>"
    if include not in source:
        return source
    header = Path(tilelang.__file__).parent / "src/tl_templates/cuda/atomic.h"
    text = header.read_text()
    start = text.index("TL_DEVICE void AtomicOr(")
    guard = "#if CUDART_VERSION >= 11080\n"
    offset = text.index(guard, start) + len(guard)
    # Preserve memory order and use CTA scope for shared addresses. The compiler
    # resolves __isShared for statically shared pointers; global fast paths stay.
    fix = """  if (__isShared(ref)) {
    if constexpr (std::is_same_v<NT1, int> || std::is_same_v<NT1, unsigned int> ||
                  std::is_same_v<NT1, unsigned long long>) {
      if (memory_order == int(cuda::memory_order_relaxed)) {
        atomicOr(reinterpret_cast<NT1 *>(ref), cuda_cast<NT1>(value));
        return;
      }
    }
    cuda::atomic_ref<NT1, cuda::thread_scope_block> aref(*ref);
    aref.fetch_or(cuda_cast<NT1>(value), cuda::memory_order(memory_order));
    return;
  }
"""
    text = (text[:offset] + fix + text[offset:]).replace("#pragma once\n", "", 1)
    return source.replace(include, text)


def atomic_cas(destination, expected, value):
    """One device CAS; TileLang currently exposes add/min/or but not CAS."""
    function = "vertex_atomic_cas" if destination.dtype == "uint64" else "atomicCAS"
    return T.call_extern(
        destination.dtype, function, T.address_of(destination), expected, value
    )


def warp_bitor(value, mask):
    """Masked reduction; native TileLang warp_reduce_bitor assumes a full warp."""
    return T.call_extern("uint32", "__reduce_or_sync", mask, value)


def set_conditional(handle, active):
    """Device-owned graph continuation; no TileLang graph-control intrinsic."""
    T.evaluate(
        T.call_extern(
            "void", "cudaGraphSetConditional", handle, T.Cast("uint32", active)
        )
    )


_compile_flags = [
    # TileLang caches before postprocessing; bump when the template fix changes.
    "-DVERTEX_ATOMIC_TEMPLATE_REVISION=2",
    "--fmad=true",
    "-lineinfo",
    "-include",
    str(Path(__file__).with_name("atomics.cuh")),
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
