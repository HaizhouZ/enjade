"""Current-device compilation policy and cooperative synchronization.

Only this module opts into the CUDA toolchain/cooperative grid barrier.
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
def grid_barrier():
    CUDA.sync_grid()


@CUDA.macro
def compact_local_residency():
    """Selected compact2 CUDA compiler hint; numerical work/layout is unchanged."""
    CUDA.annotate_min_blocks_per_sm(6)


def component_exchange(value, coordinate, mask):
    """Materialize a collective before any lane-dependent consumer branch."""
    scalar = CUDA.alloc_var(
        value.dtype, init=CUDA.shfl_sync(value, coordinate, width=4, mask=mask)
    )
    return scalar[0]


def kernel_resources(kernel, dynamic_shared_bytes=0):
    """Read actual compiled CUDA residency; never select/tune thread layouts."""
    import ctypes
    import re
    import struct
    import tempfile
    from pathlib import Path
    import torch

    source = kernel.get_kernel_source()
    torch.cuda.init()
    driver = ctypes.CDLL("libcuda.so.1")

    def call(name, *args):
        result = getattr(driver, name)(*args)
        if result:
            raise RuntimeError((name, result))

    call("cuInit", 0)
    context = ctypes.c_void_p()
    torch.empty(0, device="cuda")
    call("cuCtxGetCurrent", ctypes.byref(context))
    if not context.value:
        raise RuntimeError("CUDA context not initialized")
    supported = ctypes.c_int()
    call(
        "cuDeviceGetAttribute", ctypes.byref(supported), 95, torch.cuda.current_device()
    )
    if not supported.value:
        raise RuntimeError("Cooperative launch unsupported by current device")
    library = getattr(kernel.adapter, "libpath", None)
    if library is not None:
        b = Path(library).read_bytes()
    else:
        with tempfile.TemporaryDirectory(prefix="vertex-lab-resource-") as temporary:
            library = str(Path(temporary) / "kernel.so")
            kernel.export_library(library)
            b = Path(library).read_bytes()
    pos = 0
    while True:
        pos = b.find(b"\x7fELF", pos)
        if pos < 0:
            raise ValueError("No embedded CUDA ELF")
        if struct.unpack_from("<H", b, pos + 18)[0] == 190:
            break
        pos += 4
    blob = ctypes.create_string_buffer(b[pos:])
    module = ctypes.c_void_p()
    function = ctypes.c_void_p()
    call("cuModuleLoadData", ctypes.byref(module), ctypes.cast(blob, ctypes.c_void_p))
    call(
        "cuModuleGetFunction",
        ctypes.byref(function),
        module,
        ctypes.c_char_p(b"main_kernel"),
    )
    attrs = {}
    for key, num in [
        ("max_threads_per_block", 0),
        ("shared_bytes", 1),
        ("local_bytes_per_thread", 3),
        ("registers_per_thread", 4),
    ]:
        value = ctypes.c_int()
        call("cuFuncGetAttribute", ctypes.byref(value), num, function)
        attrs[key] = value.value
    threads = int(re.search(r"__launch_bounds__\((\d+)", source).group(1))
    active = ctypes.c_int()
    call(
        "cuOccupancyMaxActiveBlocksPerMultiprocessor",
        ctypes.byref(active),
        function,
        threads,
        ctypes.c_size_t(dynamic_shared_bytes),
    )
    call("cuModuleUnload", module)
    return dict(
        attrs,
        dynamic_shared_bytes=dynamic_shared_bytes,
        compiler_threads_per_block=threads,
        max_resident_blocks_per_SM=active.value,
    )
