from vertex_lab.solver._hybrid_dat.simplex import DeviceSimplex, Input, SpatialInput, P, gpu


from vertex_lab.common.fields import Field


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
