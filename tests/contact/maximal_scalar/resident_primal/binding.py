"""GPU workspace for the experimental, budgeted primal DAT solver."""
import ctypes as C
from vertex_lab.common import runtime as gpu


class LP(C.Structure):
    # When live_rows is supplied, m is the allocation capacity and each replay
    # reads the current packed row count on device.
    _fields_ = [('m', C.c_int), ('n', C.c_int)] + [
        (name, C.c_void_p) for name in ('owner', 'a', 'b', 'u', 'cost', 'live_rows')
    ]


class Scratch(C.Structure):
    _fields_ = [(name, C.c_void_p) for name in ('indices', 'values', 'x', 'status')]


class Resident:
    def __init__(self, n, m, budget, library):
        if n <= 0 or m < 0 or budget <= 0:
            raise ValueError("Invalid primal workspace dimensions")
        self.n, self.m, self.budget = n, m, budget
        self.lib = library if isinstance(library, C.CDLL) else C.CDLL(str(library))
        self.lib.resident_primal_solve.argtypes = [LP, Scratch, C.c_int, C.c_void_p]
        self.lib.integers.argtypes = [C.c_int, C.c_int]
        self.lib.doubles.argtypes = [C.c_int, C.c_int, C.c_int]
        self.lib.integers.restype = self.lib.doubles.restype = C.c_size_t
        self.indices = gpu.empty(self.lib.integers(n, m), dtype='int32')
        self.values = gpu.empty(self.lib.doubles(n, m, budget), dtype='float64')
        self.x = gpu.empty(n, dtype='float64')
        self.status = gpu.empty(8, dtype='int32')
        buffers = self.indices, self.values, self.x, self.status
        self.workspace = Scratch(*(v.data_ptr() for v in buffers))

    def run(self, q, budget=16, *, unfinished=None):
        if not (0 < q.n <= self.n and 0 <= q.m <= self.m and 0 < budget <= self.budget):
            raise ValueError("LP dimensions or pivot budget exceed the reserved workspace")
        stream = gpu.current_stream().cuda_stream
        if unfinished is None:
            error = self.lib.resident_primal_solve(q, self.workspace, budget, stream)
        else:
            if unfinished.numel() != q.n or unfinished.dtype != "int32":
                raise ValueError("Expected one int32 unfinished flag per LP variable")
            solve = self.lib.resident_primal_solve_pending
            solve.argtypes = [LP, Scratch, C.c_int, C.c_void_p, C.c_void_p]
            error = solve(q, self.workspace, budget, unfinished.data_ptr(), stream)
        if error:
            raise RuntimeError(f"Primal simplex CUDA launch failed ({error})")
