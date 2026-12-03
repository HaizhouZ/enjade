"""Offline readers for pre-retirement CUDA fixtures only."""
import ctypes as C
from vertex_lab.common import runtime as gpu

P = C.c_void_p


class Input(C.Structure):
    _fields_ = [
        (name, P)
        for name in ("raw", "soft", "bound", "caps", "coeff", "ids", "pairs", "active")
    ] + [
        ("stride", C.c_int),
        ("points", C.c_int),
        ("rows", P),
        ("active_count", P),
        ("mixed", C.c_int),
        ("contacts", C.c_int),
        ("gamma", C.c_float),
    ]


class SpatialInput(Input):
    _fields_ = [("coefficient_end", P)]


class DeviceSimplex:
    def __init__(self, library, row_input, max_rows, joint, factors, status, tolerance, coefficient_workspace=None, workspace=None):
        self.lib = C.CDLL(str(library))
        self.q = row_input
        if hasattr(self.lib, "spatial_coefficient_scratch_abi"):
            self.q = SpatialInput()
            C.memmove(C.byref(self.q), C.byref(row_input), C.sizeof(Input))
            if coefficient_workspace is not None:
                assert coefficient_workspace.data_ptr() == row_input.soft
                self.q.coefficient_end = row_input.soft + 8 * coefficient_workspace.numel()
        self.tolerance = tolerance
        warps = (max_rows + 31) // 32
        work_bytes = self.lib.work_bytes()
        if work_bytes <= 0:
            raise RuntimeError(f"CUDA simplex workspace configuration failed ({-work_bytes})")
        sizes = [
            work_bytes // 4,
            self.q.points + 9,
            self.q.points + 9,
            warps,
            1,
            warps,
        ]
        # The kernel initializes each inverse entry or cached score before reading it.
        point_exchange = getattr(self.lib, "point_exchange_bytes", None)
        exchange_bytes = point_exchange(self.q.points) if point_exchange else self.lib.exchange_bytes()
        if workspace is None:
            self.buffers = [gpu.zeros((sz,), dtype="int32") for sz in sizes]
            self.buffers.append(gpu.empty((exchange_bytes // 4,), dtype="int32"))
        else:
            required = [*sizes, exchange_bytes // 4]
            if len(workspace) != len(required) or any(buf.numel() < size for buf, size in zip(workspace, required)):
                raise ValueError("Shared simplex workspace is too small")
            self.buffers = workspace
        self.stats = gpu.zeros((6,), dtype="int32")
        self.args = [buf.data_ptr() for buf in self.buffers] + [
            joint.data_ptr(),
            factors.data_ptr(),
            status.data_ptr(),
            self.stats.data_ptr(),
        ]
        grid = getattr(self.lib, "frontend_grid", None)
        self.frontend = (grid(),) if grid else ()
        if grid and self.frontend[0] <= 0:
            raise RuntimeError(f"CUDA cooperative grid configuration failed ({self.frontend[0]})")
        repair_grid = getattr(self.lib, "repair_grid", None)
        if repair_grid:
            blocks = repair_grid()
            if blocks <= 0:
                raise RuntimeError(f"CUDA repair grid configuration failed ({blocks})")
            self.frontend += (blocks,)
        self.lib.live.argtypes = [type(self.q), *([P] * len(self.args)), C.c_double, P,
                                  *([C.c_int] * len(self.frontend))]

        self.subset_stream = None
        if hasattr(self.lib,"spatial_subset_front"):
            self.subset_stream = gpu.Stream()
            base_types = [type(self.q), *([P] * len(self.args)), C.c_double]
            self.lib.spatial_subset_front.argtypes = [*base_types,C.c_uint64,P]
            self.lib.spatial_subset_finish.argtypes = [*base_types,P]

    def solve(self):
        stream=int(gpu.current_stream().cuda_stream)
        if self.subset_stream is not None and gpu.is_current_stream_capturing():
            def prepare(handle):
                error=self.lib.spatial_subset_front(self.q,*self.args,self.tolerance,handle,stream)
                if error:
                    raise RuntimeError(f"CUDA simplex subset launch failed: {error}")
            with gpu.conditional(gpu.ConditionalMode.IF,self.subset_stream,prepare):
                error=self.lib.spatial_subset_finish(self.q,*self.args,self.tolerance,int(gpu.current_stream().cuda_stream))
        else:
            error=self.lib.live(self.q,*self.args,self.tolerance,stream,*self.frontend)
        if error:
            raise RuntimeError(f"CUDA shared simplex launch failed: {error}")


def pointers(*buffers):
    return [b.data_ptr() for b in buffers]


def kernel(lib, name, types, args):
    launch = getattr(lib, name)
    launch.argtypes = [*types, P]

    def call():
        error = launch(*args, int(gpu.current_stream().cuda_stream))
        if error:
            raise RuntimeError(f"{name}: CUDA error {error}")

    return call


from vertex_lab.common.fields import Field


class Extra(C.Structure):
    _fields_ = [(s,P) for s in ('qa','qt','displacement','softmass','native_caps','inertia','frame_data',
                                'parents','caps_cost','raw','bound','soft','ids','rows','status')] + [
                                    ('stride',C.c_int),('ns',C.c_int)]


class SharedSimplex(DeviceSimplex):
    def __init__(self, j, library):
        assert j.Raw.shape[:2] == (1, 9)
        cand = j.candidates
        header = cand.I.numpy()[0]
        params = j.integration.scalars.numpy()[0]
        tolerance = 8e-7 * float(params[header[Field.length_scale]])
        ns = j.soft_count
        arena = cand.I.data_ptr() + 4 * int(header[Field.dat_candidates])
        row_input = Input(
            *(
                buf.data_ptr()
                for buf in (
                    j.Raw,
                    j.Soft,
                    j.Bound,
                    j.iteration.Caps,
                    cand.Coefficients,
                    j.SoftId,
                )
            ),
            arena,
            cand.Active.data_ptr(),
            j.Raw.shape[-1],
            ns,
            j.Rows.data_ptr(),
            cand.ActiveCount.data_ptr(),
            0,
            0,
            float(params[header[Field.dat_gamma]]),
        )
        max_rows = j.Raw.shape[-1] + 4 * cand.Active.shape[-1]
        super().__init__(library, row_input, max_rows, j.JointPrevious,
                         j.integration.factors, j.integration.status, tolerance)


def recapture_remaining_frames(device):
    """Keep the device frame counter and recorded prefix when switching a solver."""
    import cuda.bindings.driver as cuda

    graph = gpu.Graph()
    with graph.capture():
        with gpu.conditional(
            gpu.ConditionalMode.WHILE,
            device.stream,
            lambda handle: device.call_begin(
                device.state.cute_pointer,
                device.request.cute_pointer,
                device.state.strides[0],
                device.request.strides[0],
                handle,
                device.capacity,
                cuda.CUstream(gpu.current_stream().cuda_stream),
            ),
        ) as handle:
            device._frame()
            device.call_finish(
                device.state.cute_pointer,
                device.state.strides[0],
                handle,
                cuda.CUstream(gpu.current_stream().cuda_stream),
            )
    device.graph = graph
