# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Experimental graph-capturable factor setup for the resident mesh solver."""
import ctypes as ct

from enjade.aot.library import load_runtime
from enjade.common import runtime as gpu


# One cached factor block uses an index and three FP32 values per scalar row.
# Share these slot counts between the native export list and the grid scheduler.
FULL_FACTOR_SLOTS = 24
PAIRED_FACTOR_SLOTS = 12
PAIRED_LAYOUT = (6, 7)  # body width, forward factor width including the diagonal


class Multihop:
    def __init__(self, pcg, radius, neighbors=6):
        a = pcg.assembly
        n = pcg.nodes
        if a.is_mpm or a.rhs.dtype != "float32" or a.body_dofs not in (6, 12):
            raise ValueError("Multihop requires the FP32 mesh solver")
        if not 1 <= radius <= 3:
            raise ValueError("Multihop supports search radii 1 to 3")
        if neighbors not in (6, 9):
            raise ValueError("Multihop requires six or nine neighbors")
        self.width = neighbors + 1
        # Layout matches Row, Mat and the input matrix in multihop.cu.
        self.index = gpu.empty(1 + n * (66 + self.width), dtype=gpu.int32)
        # Factor blocks including the diagonal, followed by (residual, action, history image) per DOF.
        self.values = gpu.empty(n * (9 * self.width + 9))
        # Query the native table and score storage once, before graph capture.
        runtime = load_runtime()[0]
        size = runtime.vertex_multihop_workspace_words
        size.argtypes = [ct.c_int] * 3
        size.restype = ct.c_size_t
        self.workspace = gpu.empty(size(n, radius, neighbors), dtype=gpu.int32)
        self.setup = runtime.vertex_multihop_build
        self.setup.argtypes = [ct.c_int] * 5 + [ct.c_void_p] * 9
        self.shape = n, a.solver_soft, a.body_dofs, radius, neighbors
        self.assembly = a

    def cache_slots(self, blocks, sms):
        if blocks <= sms:
            return FULL_FACTOR_SLOTS
        if blocks <= 2 * sms and (self.assembly.body_dofs, self.width) == PAIRED_LAYOUT:
            return PAIRED_FACTOR_SLOTS
        return 0

    def build(self):
        a = self.assembly
        code = self.setup(
            *self.shape, a.rows.data_ptr(), a.metadata.data_ptr(),
            a.coefficients.data_ptr(), a.inverse.data_ptr(), a.diagnostic.data_ptr(),
            self.index.data_ptr(), self.values.data_ptr(), self.workspace.data_ptr(),
            gpu.current_stream().cuda_stream,
        )
        if code:
            raise RuntimeError(f"Multihop setup failed with CUDA error {code}")
