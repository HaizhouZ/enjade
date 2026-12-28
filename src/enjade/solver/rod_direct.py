"""Standalone direct section solve, sharing the coupled PCR implementation."""

from dataclasses import dataclass

import cutlass
from cutlass import cute

from enjade.aot.declarations import kernel_exports, kernel_launcher, tensor_arguments, variants
from enjade.common.grid_sync import _grid_sync
from enjade.solver.rod_pcg import factor, solve_levels


@dataclass(frozen=True)
class Direct:
    matrix: cute.Tensor
    work: cute.Tensor
    rod_status: cute.Tensor
    sections: cutlass.Int32
    longest: cutlass.Int32
    workers: cutlass.Int32
    cached: cutlass.Int32


@cute.kernel
def _direct(mixed: cutlass.Constexpr, matrix: cute.Tensor, work: cute.Tensor, status: cute.Tensor,
            sections: cutlass.Int32, longest: cutlass.Int32, workers: cutlass.Int32):
    a = Direct(matrix, work, status, sections, longest, workers, cutlass.Int32(0))
    warp = 4 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0] // 32
    factor(a, warp, 4 * workers, True)
    _grid_sync()
    solve_levels(a)


@variants((False,), (True,))
@kernel_launcher(_direct)
@cute.jit
def direct(*args):
    a = direct.arguments(*args)
    _direct(*args[:-1]).launch(grid=(a.workers, 1, 1), block=(128, 1, 1),
                              cooperative=True, stream=a.stream)


def aot_exports():
    return kernel_exports("solver_rod_direct", direct)


def aot_arguments(function, choices):
    mixed, = choices
    kinds = {"matrix": "d", "work": "f" if mixed else "d", "status": "i"}
    return tensor_arguments(function, choices, lambda name: (1, kinds[name]))
