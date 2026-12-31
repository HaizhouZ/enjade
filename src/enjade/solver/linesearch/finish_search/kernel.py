"""Select and apply a soft line-search step."""

from cutlass.cute import Boolean, Float, Float32, Int32, Integer
from cutlass.utils import SmemAllocator
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import (
    CuteKernel,
    GMemRead,
    GMemReadWrite,
    GMemWrite,
    LaunchConfig,
    common_kernel,
)
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, F64, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.backend.math.common import dot, sym_index
from enjade.backend.math.spec import LocalTensor
from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import TRIAL_CONTACT_TILES, Field
from enjade.core.geometry.distance.common import transform_point
from enjade.core.geometry.response.common import (
    mesh_soft_contact_width,
    plane_predictor,
    plane_width,
    project_recovered_force,
    projected_force,
)
from enjade.core.layout.body_math.common import quaternion_matrix
from enjade.core.operators.affine.common import (
    joint_work_correction,
    orthogonality_correction,
)
from enjade.solver.linesearch.finish_search.common import accepts_work
from enjade.solver.linesearch.finish_search.components import (
    ScoreComponent,
    TrialIndex,
    TrialRead,
)
from enjade.solver.linesearch.finish_search.spec import FinishSpec, TrialSpec


@aot_kernel("solver_soft_linesearch_finish")
@variants(
    FinishSpec(False, False, False),
    FinishSpec(False, False, True),
    FinishSpec(True, False, False),
    FinishSpec(True, False, True),
    FinishSpec(True, True, False),
    FinishSpec(True, True, True),
)
class FinishKernel(CuteKernel[FinishSpec]):
    @classmethod
    def default_spec(cls) -> FinishSpec:
        return FinishSpec(False, False, False)

    def aot_signature(self) -> AotSpec:
        real = "float32" if self.spec.fp32 else "float64"
        align = 4 if self.spec.fp32 else 8
        return AotSpec(
            name="solver_soft_linesearch_finish",
            tensors=(
                SymbolicTensorSpec(
                    "arg_assembly_displacement",
                    "float32",
                    (SymDim("disp0"), SymDim("disp1"), SymDim("disp2")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.mixed,
                ),
                SymbolicTensorSpec(
                    "arg_direction",
                    "float32",
                    (SymDim("direction0"), SymDim("direction1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_stats",
                    real,
                    (SymDim("stats0"), SymDim("stats1")),
                    align,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_work",
                    real,
                    (SymDim("work0"), SymDim("work1")),
                    align,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_status",
                    "int32",
                    (SymDim("status0"), SymDim("status1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self) -> LaunchConfig:
        return LaunchConfig(grid=(1, 1, 1), block=(320, 1, 1))

    @cute.jit
    def launch(
        self,
        arg_assembly_displacement: Addressable | None,
        arg_direction: CuteTensorLike,
        arg_stats: CuteTensorLike,
        arg_work: CuteTensorLike,
        arg_integration_status: CuteTensorLike,
        solver_soft: Int32,
        adaptive: Int32,
        stream: CuteStreamLike,
    ) -> None:
        nodes = cutlass.Int32(cute.size(arg_direction, mode=[0]))
        arg_assembly_displacement_view: GMemReadWrite[F32] | None = None
        if cutlass.const_expr(self.spec.mixed):
            assert arg_assembly_displacement is not None
            nodes = cutlass.Int32(cute.size(arg_assembly_displacement, mode=[0]))
            arg_assembly_displacement = cute.make_tensor(
                arg_assembly_displacement.iterator,
                cute.make_layout((nodes, 3), stride=(3, 1)),
            )
            arg_assembly_displacement_view = GMemReadWrite(
                arg_assembly_displacement, alignment_bytes=4
            )
        direction: GMemReadWrite[F32] = GMemReadWrite(arg_direction, alignment_bytes=4)
        stats: GMemReadWrite[F32 | F64] = GMemReadWrite(
            arg_stats, alignment_bytes=4 if self.spec.fp32 else 8
        )
        work: GMemRead[F32 | F64] = GMemRead(
            arg_work, alignment_bytes=4 if self.spec.fp32 else 8
        )
        status: GMemRead[I32] = GMemRead(arg_integration_status, alignment_bytes=4)
        score = ScoreComponent(
            self.spec,
            work,
            stats,
            status,
            cutlass.Int32(cute.size(arg_work, mode=[0])),
            adaptive,
        )
        if cutlass.const_expr(self.spec.mixed):
            assert arg_assembly_displacement_view is not None
            self.kernel(
                arg_assembly_displacement_view, direction, score, nodes, solver_soft
            ).launch(grid=(1, 1, 1), block=(320, 1, 1), stream=stream)
        else:
            self.soft_kernel(direction, score, nodes).launch(
                grid=(1, 1, 1), block=(320, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(
        self,
        displacement: GMemReadWrite[F32],
        direction: GMemReadWrite[F32],
        score: ScoreComponent,
        nodes: Int32,
        solver_soft: Int32,
    ) -> None:
        amount = (
            score.integral()
            if cutlass.const_expr(self.spec.integral)
            else score.normalized()
        )
        tid = cute.arch.thread_idx()[0]
        for chunk in cutlass.range(cute.ceil_div(nodes, 320)):
            vertex = chunk * 320 + tid
            if vertex < nodes:
                for k in cutlass.range_constexpr(3):
                    value = displacement.load((vertex, k)) * amount
                    displacement.store(value, (vertex, k))
                    if vertex < solver_soft:
                        direction.store(value, (vertex, k))

    @cute.kernel
    def soft_kernel(
        self, direction: GMemReadWrite[F32], score: ScoreComponent, nodes: Int32
    ) -> None:
        amount = (
            score.integral()
            if cutlass.const_expr(self.spec.integral)
            else score.normalized()
        )
        tid = cute.arch.thread_idx()[0]
        for chunk in cutlass.range(cute.ceil_div(nodes, 320)):
            vertex = chunk * 320 + tid
            if vertex < nodes:
                for k in cutlass.range_constexpr(3):
                    direction.store(direction.load((vertex, k)) * amount, (vertex, k))


@common_kernel
@cute.jit
def prepare_contact(
    x: LocalTensor,
    d: LocalTensor,
    prior: LocalTensor,
    normal: LocalTensor,
    state: LocalTensor,
    friction: Float,
    damping: Float,
    depth_bias: Float,
    initial: LocalTensor,
    hessian: LocalTensor,
    episode: Float,
    output: LocalTensor,
    form: int | Integer,
    compliance: Float,
    tangent_compliance: LocalTensor,
) -> bool | Boolean:
    c = output
    linear = cutlass.Float32(0)
    quadratic = cutlass.Float32(0)
    # Depth, normal motion, soft width, slip, damping and friction, then work and response data.
    c[1], c[2], c[3] = 0.0, 0.0, 0.0
    c[0] = depth_bias
    c[4], c[5] = damping, friction
    for k in cutlass.range_constexpr(3):
        c[0] -= normal[k] * x[k]
        c[1] += normal[k] * d[k]
        c[3] += normal[k] * (x[k] - prior[k])
        linear += cutlass.Float32(initial[k]) * d[k]
        for j in cutlass.range_constexpr(3):
            quadratic += cutlass.Float32(d[k]) * hessian[k, j] * d[j]
    output[9], output[10] = cutlass.Float32(form), compliance
    for k in cutlass.range_constexpr(3):
        output[11 + k], output[14 + k] = normal[k], state[k]
        output[17 + k], output[20 + k] = x[k] - prior[k], d[k]
    for j in cutlass.range_constexpr(2):
        output[23 + j] = tangent_compliance[j]
    output[6], output[7], output[8] = linear, quadratic, episode
    # An unloaded, separating row has zero projected force over the whole
    # segment. Preserve the two subtracted terms even in that case.
    if c[0] <= 0 and c[0] <= c[1] and dot(state, normal) <= 0:
        output[10] = 0.0
    return output[10] > 0 or linear != 0 or quadratic != 0


@common_kernel
@cute.jit
def complementarity_work(
    arg_quadrature: TrialRead, c: LocalTensor, amount: Float, result: LocalTensor
) -> None:
    # Keep the current force-work merit; only its selected normal law changes.
    # Split at zero geometric gap and zero normal slip before existing Gauss 4/8.
    cuts = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
    cuts[0], cuts[3] = 0.0, amount
    cuts[1], cuts[2] = amount, amount
    if abs(c[1]) > 1e-30:
        cuts[1] = max(cutlass.Float32(0), min(amount, c[0] / c[1]))
        cuts[2] = max(cutlass.Float32(0), min(amount, -c[3] / c[1]))
    lo, hi = min(cuts[1], cuts[2]), max(cuts[1], cuts[2])
    cuts[1], cuts[2] = lo, hi
    coarse = cutlass.Float32(0)
    fine = cutlass.Float32(0)
    for interval in range(3):
        width = cuts[interval + 1] - cuts[interval]
        if width > 0 and c[10] > 0:
            for sample in range(12):
                t = cuts[interval] + width * arg_quadrature[sample, 0]
                depth = c[0] - c[1] * t
                slip = c[3] + c[1] * t
                normal_vector = cute.make_rmem_tensor(
                    cute.make_layout((3,)), cutlass.Float32
                )
                physical_history = cute.make_rmem_tensor(
                    cute.make_layout((3,)), cutlass.Float32
                )
                sample_slip = cute.make_rmem_tensor(
                    cute.make_layout((3,)), cutlass.Float32
                )
                sample_force = cute.make_rmem_tensor(
                    cute.make_layout((3,)), cutlass.Float32
                )
                st = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
                for k in cutlass.range_constexpr(3):
                    normal_vector[k], physical_history[k] = c[11 + k], c[14 + k]
                    sample_slip[k] = c[17 + k] + t * c[20 + k]
                st[0], st[1] = c[23], c[24]
                projected_force(
                    normal_vector,
                    sample_slip,
                    physical_history,
                    depth,
                    c[5],
                    sample_force,
                    c[9],
                    c[10],
                    st,
                    soft_width=c[2],
                )
                frozen = (
                    max(dot(normal_vector, physical_history), 0.0)
                    if c[9] < 0
                    else cutlass.Float32(-1.0)
                )
                physical_normal = project_recovered_force(
                    normal_vector, c[5], sample_force, frozen
                )
                value = 0.0
                for k in cutlass.range_constexpr(3):
                    value -= sample_force[k] * c[20 + k]
                if physical_normal > 0 and slip < 0:
                    value += c[4] * slip * c[1]
                weighted = width * arg_quadrature[sample, 1] * value
                if sample < 4:
                    coarse += weighted
                else:
                    fine += weighted
    result[0] = c[8] * fine + amount * c[6] - 0.5 * amount * amount * c[7]
    result[1] = c[8] * abs(fine - coarse)


@common_kernel
@cute.jit
def score_chunk(
    arg_quadrature: TrialRead,
    payload: LocalTensor,
    needed: bool | Boolean,
    parameters: LocalTensor,
    count: LocalTensor,
    accumulator: LocalTensor,
) -> None:
    tid = cute.arch.thread_idx()[0]
    if tid == 0:
        count[0] = count.element_type(0)
    cute.arch.sync_threads()
    mask = cute.arch.vote_ballot_sync(needed)
    base = cutlass.Int32(0)
    if tid % 32 == 0:
        base = cute.arch.atomic_add(
            count.iterator + (0) * cute.get(count.stride, mode=[0]),
            cute.arch.popc(mask),
        )
    base = cute.arch.shuffle_sync(base, 0)
    rank = cute.arch.popc(
        mask & ((cutlass.Uint32(1) << (tid % 32)) - cutlass.Uint32(1))
    )
    if needed:
        for k in cutlass.range_constexpr(25):
            parameters[k, base + rank] = payload[k]
    cute.arch.sync_threads()
    for chunk in range(cute.ceil_div(count[0], 8)):
        row = 8 * chunk + tid // 16
        if row < count[0] and tid % 16 < 9:
            coefficients = cute.make_rmem_tensor(
                cute.make_layout((25,)), cutlass.Float32
            )
            for k in cutlass.range_constexpr(25):
                coefficients[k] = parameters[k, row]
            amount = cutlass.Float32(1) / cutlass.Float32(1 << (tid % 16))
            integral = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
            complementarity_work(arg_quadrature, coefficients, amount, integral)
            accumulator[0] += accumulator.element_type(integral[0])
            accumulator[1] += accumulator.element_type(integral[1])
    cute.arch.sync_threads()


@common_kernel
@cute.jit
def endpoint_work(c: LocalTensor, alpha: Float) -> Float:
    """Contact work correction divided by the positive step length."""
    slope = c[6] - 0.5 * alpha * c[7]
    if c[10] > 0:
        normal, history, slip, force = local_arrays(4)
        compliance = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
        compliance[0], compliance[1] = c[23], c[24]
        for k in cutlass.range_constexpr(3):
            normal[k], history[k] = c[11 + k], c[14 + k]
            slip[k] = c[17 + k] + alpha * c[20 + k]
        projected_force(
            normal,
            slip,
            history,
            c[0] - alpha * c[1],
            c[5],
            force,
            c[9],
            c[10],
            compliance,
            None,
            c[2],
        )
        frozen = max(dot(normal, history), 0.0) if c[9] < 0 else cutlass.Float32(-1.0)
        normal_load = project_recovered_force(normal, c[5], force, frozen)
        value = cutlass.Float32(0)
        for k in cutlass.range_constexpr(3):
            value -= force[k] * c[20 + k]
        normal_slip = c[3] + alpha * c[1]
        if normal_load > 0 and normal_slip < 0:
            value += c[4] * normal_slip * c[1]
        slope += c[8] * value
    return slope


@common_kernel
@cute.jit
def add_contact_work(
    payload: LocalTensor,
    values: LocalTensor,
    group: int | Integer,
    split: bool,
) -> None:
    # A group owns consecutive powers of two. The row order and each
    # candidate's arithmetic within a row are independent of the grouping.
    count = 3 if split else 9
    for choice in cutlass.range_constexpr(count):
        alpha = cutlass.Float32(1.0 / (1 << choice))
        if cutlass.const_expr(split):
            alpha *= cutlass.Float32(1) / cutlass.Float32(1 << (3 * group))
        values[choice] += values.element_type(endpoint_work(payload, alpha))


@common_kernel
@cute.jit
def load_material_point(
    arg_assembly_displacement: TrialRead,
    arg_body_points: TrialRead,
    arg_body_trial: TrialRead,
    vertex: int | Integer,
    result: LocalTensor,
) -> None:
    assert arg_body_points is not None
    nodes = cute.size(arg_assembly_displacement.layout, mode=[0])
    for k in cutlass.range_constexpr(3):
        result[k] = arg_body_points[
            vertex - (nodes - 4 * cute.size(arg_body_trial.layout, mode=[1])), k, 0
        ]


@common_kernel
@cute.jit
def point_direction(
    body_dofs: int,
    arg_assembly_displacement: TrialRead,
    arg_body_direction: TrialRead | None,
    arg_body_trial: TrialRead,
    arg_direction: GMemRead[F32],
    owner: int | Integer,
    vertex: int | Integer,
    point: LocalTensor,
    result: LocalTensor,
    material: LocalTensor | None,
) -> None:
    direction, displacement = arg_direction, arg_assembly_displacement
    for k in cutlass.range_constexpr(3):
        result[k] = result.element_type(0)
        if owner < 0:
            result[k] = direction.load((vertex, k))
        elif cutlass.const_expr(body_dofs == 12):
            assert arg_body_direction is not None
            assert material is not None
            result[k] = arg_body_direction[0, owner, k]
            for j in cutlass.range_constexpr(3):
                result[k] += arg_body_direction[0, owner, 3 + 3 * j + k] * material[j]
        else:
            a, b = (k + 1) % 3, (k + 2) % 3
            node = (
                cute.size(displacement.layout, mode=[0])
                - 2 * cute.size(arg_body_trial.layout, mode=[1])
                + 2 * owner
            )
            result[k] = (
                displacement[node, k, 0]
                + displacement[node + 1, a, 0]
                * (point[b] - arg_body_trial[0, owner, b])
                - displacement[node + 1, b, 0]
                * (point[a] - arg_body_trial[0, owner, a])
            )


@common_kernel
@cute.jit
def reduce_terms(
    values: LocalTensor,
    work: GMemWrite[F32 | F64],
    block: int | Integer,
    offset: int | Integer,
    count: int,
) -> None:
    tid = cute.arch.thread_idx()[0]
    shared = SmemAllocator().allocate_tensor(
        values.element_type, cute.make_ordered_layout((count, 4), order=(1, 0)), 16
    )
    for choice in cutlass.range_constexpr(count):
        value = values[choice]
        for level in cutlass.range_constexpr(5):
            value += cute.arch.shuffle_sync_down(value, 16 >> level)
        if tid % 32 == 0:
            shared[choice, tid // 32] = value
    cute.arch.sync_threads()
    if tid < count:
        work.store(
            shared[tid, 0] + shared[tid, 1] + shared[tid, 2] + shared[tid, 3],
            ((block, offset + tid)),
        )


@common_kernel
@cute.jit
def _contact_tiles(status: TrialIndex, adaptive: Int32) -> Int32:
    tiles = cutlass.Int32(TRIAL_CONTACT_TILES)
    if adaptive != 0:
        rows = status[0, 1]
        tiles = cutlass.Int32(1)
        for level in cutlass.range_constexpr(7):
            if rows > (16 << level):
                tiles = cutlass.Int32(2 << level)
    return tiles


@common_kernel
@cute.jit
def _term_block(
    mixed: bool,
    body_dofs: int,
    has_joints: bool,
    pure_rigid: bool,
    integral: bool,
    split: bool,
    arg_assembly_displacement: TrialRead | None,
    arg_assembly_residual: TrialRead,
    arg_assembly_rhs: GMemRead[F32],
    arg_body_direction: TrialRead | None,
    arg_body_parameters: TrialRead | None,
    arg_body_plane_tangent: TrialRead | None,
    arg_body_points: TrialRead | None,
    arg_body_prior: TrialRead | None,
    arg_body_trial: TrialRead | None,
    arg_contact_area_weight: GMemRead[F32],
    arg_contact_compliance: GMemRead[F32],
    arg_contact_tangent_compliance: GMemRead[F32],
    arg_direction: GMemRead[F32],
    arg_history_data: TrialRead,
    arg_history_rows: TrialIndex,
    arg_history_state: TrialRead,
    arg_inputs: TrialRead,
    arg_integration_integers: TrialIndex,
    arg_integration_scalars: TrialRead,
    arg_integration_status: TrialIndex,
    arg_integration_trial: TrialRead,
    arg_joint_data_control: TrialRead | None,
    arg_joint_data_frames: TrialRead | None,
    arg_joint_data_ids: TrialIndex | None,
    arg_joint_data_params: TrialRead | None,
    arg_joint_data_response: TrialRead | None,
    arg_plane_active: TrialIndex,
    arg_plane_compliance: GMemRead[F32],
    arg_plane_state: TrialRead,
    arg_plane_table: TrialRead,
    arg_plane_tangent_compliance: GMemRead[F32],
    arg_quadrature: TrialRead | None,
    arg_work: GMemWrite[F32 | F64],
    dt: Float32,
    block: Int32,
    contact_blocks: Int32,
) -> None:
    assert arg_plane_compliance is not None
    assert arg_plane_tangent_compliance is not None
    affine = cutlass.const_expr(body_dofs == 12)
    dtype = cutlass.Float32 if affine or pure_rigid else cutlass.Float64
    scalar = cutlass.Float32 if affine or pure_rigid else cutlass.Float64
    n = cute.size(arg_integration_trial.layout, mode=[1])
    cap = cute.size(arg_history_rows.layout, mode=[1])
    planes = cute.size(arg_plane_state.layout, mode=[0])
    pf = cute.size(arg_plane_state.layout, mode=[2])
    fields = cute.size(arg_history_data.layout, mode=[1])
    nodes = (
        cute.size(arg_assembly_displacement.layout, mode=[0])
        if arg_assembly_displacement is not None
        else n
    )
    bodies = (
        cute.size(arg_body_trial.layout, mode=[1]) if arg_body_trial is not None else 0
    )
    joints = (
        cute.size(arg_joint_data_ids.layout, mode=[0])
        if arg_joint_data_ids is not None
        else 0
    )
    vector_blocks = (
        (max(nodes, bodies + joints) + 127) // 128 if affine else (nodes + 127) // 128
    )
    plane_blocks = (planes * n + 31) // 32
    Q = arg_integration_trial.packed((n, 3))
    D = arg_direction
    Rhs = arg_assembly_rhs
    Residual = arg_assembly_residual.packed((3 * nodes,))
    PlaneValues = arg_plane_state.packed((planes, n, pf))
    Active = arg_plane_active.packed((planes, n))
    Table = arg_plane_table.packed((planes, 22))
    Rows = arg_history_rows.packed((cap,))
    Data = arg_history_data.packed((fields, cap))
    State = arg_history_state.packed((cap, 8))
    Inputs = arg_inputs.packed((cap, 20))
    Count = arg_integration_status.packed((3,))
    Prior = arg_integration_scalars.packed(
        (n, 3),
        offset=cutlass.Int32(arg_integration_integers[0, Field.old_q]),
    )
    # Vector blocks supply all nine trials and the initial slope.
    # Only contact blocks split the trials, sharing one logical work row.
    group_id = cutlass.Int32(0)
    if cutlass.const_expr(split):
        block_active = block >= vector_blocks
        if block_active:
            group_id = (block - vector_blocks) % 3
            block = vector_blocks + (block - vector_blocks) // 3
    tid = cute.arch.thread_idx()[0]
    values = cute.make_rmem_tensor(cute.make_layout((10,)), dtype)
    for k in cutlass.range_constexpr(10):
        values[k] = values.element_type(0)
    payload = cute.make_rmem_tensor(cute.make_layout((25,)), cutlass.Float32)
    parameters = count = scratch = accumulator = None
    if cutlass.const_expr(integral):
        parameters = SmemAllocator().allocate_tensor(
            cutlass.Float32, cute.make_ordered_layout((25, 128), order=(1, 0)), 16
        )
        count = SmemAllocator().allocate_tensor(
            cutlass.Int32, cute.make_ordered_layout((1,), order=(0,)), 16
        )
        scratch = SmemAllocator().allocate_tensor(
            dtype, cute.make_ordered_layout((128,), order=(0,)), 16
        )
        accumulator = cute.make_rmem_tensor(cute.make_layout((2,)), dtype)
        accumulator[0], accumulator[1] = (
            accumulator.element_type(0),
            accumulator.element_type(0),
        )
    needed = cutlass.Boolean(False)
    if block < vector_blocks:
        vertex = block * 128 + tid
        if vertex < nodes:
            linear = dtype(0)
            quadratic = dtype(0)
            for k in cutlass.range_constexpr(3):
                row = 3 * vertex + k
                direction = (
                    arg_assembly_displacement.packed((nodes, 3))[vertex, k]
                    if arg_assembly_displacement is not None
                    else D.load((vertex, k))
                )
                linear -= scalar(Rhs.load(row)) * direction
                quadratic += (
                    0.5 * scalar(direction) * (scalar(Rhs.load(row)) - Residual[row])
                )
            for choice in cutlass.range_constexpr(9):
                amount = scalar(1.0 / (1 << choice))
                if cutlass.const_expr(integral):
                    values[choice] = amount * linear + amount * amount * quadratic
                else:
                    values[choice] = linear + amount * quadratic
            values[9] = linear
        if cutlass.const_expr(affine):
            assert arg_body_parameters is not None
            assert arg_body_direction is not None
            assert arg_body_trial is not None
            task = vertex
            if task < bodies:
                polynomial = cute.make_rmem_tensor(
                    cute.make_layout((3,)), cutlass.Float32
                )
                pose, direction = local_arrays(2, (12,))
                for a in cutlass.range_constexpr(12):
                    pose[a] = arg_body_trial.packed(
                        (
                            cute.size(arg_body_trial.layout, mode=[1]),
                            cute.size(arg_body_trial.layout, mode=[2]),
                        ),
                    )[task, a]
                    direction[a] = arg_body_direction.packed((bodies, 12))[task, a]
                orthogonality_correction(
                    pose,
                    direction,
                    arg_body_parameters.packed((bodies, 11))[task, 10],
                    polynomial,
                )
                for choice in cutlass.range_constexpr(9):
                    alpha = cutlass.Float32(1.0 / (1 << choice))
                    if cutlass.const_expr(integral):
                        values[choice] += (
                            alpha
                            * alpha
                            * (
                                polynomial[0]
                                + alpha * (polynomial[1] + alpha * polynomial[2])
                            )
                        )
                    else:
                        values[choice] += alpha * (
                            polynomial[0]
                            + alpha * (polynomial[1] + alpha * polynomial[2])
                        )
            if cutlass.const_expr(has_joints):
                assert arg_joint_data_frames is not None
                assert arg_joint_data_control is not None
                assert arg_joint_data_response is not None
                assert arg_joint_data_ids is not None
                assert arg_joint_data_params is not None
                assert arg_joint_data_ids is not None
                if task >= bodies and task < bodies + joints:
                    joint = task - bodies
                    states, directions = local_arrays(2, (2, 12))
                    frames = cute.make_rmem_tensor(
                        cute.make_layout((2, 7)), cutlass.Float32
                    )
                    for side in cutlass.range_constexpr(2):
                        owner = cutlass.Int32(arg_joint_data_ids[joint, side])
                        for a in cutlass.range_constexpr(12):
                            states[side, a] = (
                                arg_body_trial.packed(
                                    (
                                        cute.size(arg_body_trial.layout, mode=[1]),
                                        cute.size(arg_body_trial.layout, mode=[2]),
                                    ),
                                )[max(owner, 0), a]
                                if owner >= 0
                                else cutlass.Float32(a >= 3 and (a - 3) // 3 == a % 3)
                            )
                            directions[side, a] = (
                                arg_body_direction.packed((bodies, 12))[
                                    max(owner, 0), a
                                ]
                                if owner >= 0
                                else 0.0
                            )
                        for a in cutlass.range_constexpr(7):
                            frames[side, a] = arg_joint_data_frames.packed(
                                (joints, 2, 7)
                            )[joint, side, a]
                    correction = cute.make_rmem_tensor(
                        cute.make_layout((9,)), cutlass.Float32
                    )
                    response = cute.make_rmem_tensor(
                        cute.make_layout((13,)), cutlass.Float32
                    )
                    for r in cutlass.range_constexpr(13):
                        response[r] = arg_joint_data_response.packed((joints, 13))[
                            joint, r
                        ]
                    joint_work_correction(
                        states,
                        directions,
                        frames,
                        arg_joint_data_ids[joint, 2],
                        arg_joint_data_params.packed((joints, 3))[joint, 1],
                        arg_joint_data_control.packed((joints, 5))[joint, 3]
                        + arg_joint_data_control.packed((joints, 5))[joint, 4] / dt,
                        response,
                        correction,
                    )
                    for choice in cutlass.range_constexpr(9):
                        if cutlass.const_expr(integral):
                            values[choice] += correction[choice]
                        else:
                            values[choice] += correction[choice] * (1 << choice)
    else:
        x, d, prior, normal, state, initial = local_arrays(6)
        hessian = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
        if block < vector_blocks + plane_blocks:
            at = (block - vector_blocks) * 32 + tid
            if tid < 32 and at < planes * n:
                p, v = at // n, at % n
                if (Active)[p, v] != 0:
                    depth = cutlass.Float32(
                        (Table)[p, 3]
                        + arg_integration_scalars[
                            0,
                            cutlass.Int32(
                                arg_integration_integers[0, Field.collision_thickness]
                            )
                            + v,
                        ]
                    )
                    for k in cutlass.range_constexpr(3):
                        x[k], d[k], prior[k] = (
                            (Q)[v, k],
                            D.load((v, k)),
                            (Prior)[v, k],
                        )
                        normal[k], state[k] = (
                            (Table)[p, k],
                            (PlaneValues)[p, v, k],
                        )
                    if cutlass.const_expr(mixed):
                        assert arg_body_trial is not None
                        assert arg_body_prior is not None
                        assert arg_assembly_displacement is not None
                        body = arg_integration_integers.packed(
                            (cute.size(arg_integration_integers.layout, mode=[1]),),
                            dtype=cutlass.Int32,
                        )[
                            arg_integration_integers.packed(
                                (cute.size(arg_integration_integers.layout, mode=[1]),),
                                dtype=cutlass.Int32,
                            )[Field.vertex_body]
                            + v
                        ]
                        local = cute.make_rmem_tensor(
                            cute.make_layout((3,)), cutlass.Float32
                        )
                        if cutlass.const_expr(affine):
                            assert arg_body_trial is not None
                            assert arg_body_points is not None
                            assert arg_assembly_displacement is not None
                            body_active = body >= 0
                            if body_active:
                                load_material_point(
                                    arg_assembly_displacement,
                                    arg_body_points,
                                    arg_body_trial,
                                    v,
                                    local,
                                )
                        if body >= 0 and pf == 8:
                            for k in cutlass.range_constexpr(3):
                                local[k] = (PlaneValues)[p, v, 4 + k]
                            transform_point(
                                arg_body_trial.data,
                                0,
                                body,
                                local,
                                x,
                                cute.size(arg_body_trial.layout, mode=[2]),
                            )
                            assert arg_body_prior is not None
                            transform_point(
                                arg_body_prior.data,
                                0,
                                body,
                                local,
                                prior,
                                cute.size(arg_body_prior.layout, mode=[2]),
                            )
                        point_direction(
                            body_dofs,
                            arg_assembly_displacement,
                            arg_body_direction,
                            arg_body_trial,
                            arg_direction,
                            body,
                            v,
                            x,
                            d,
                            local if affine else None,
                        )
                    slip = cute.make_rmem_tensor(
                        cute.make_layout((3,)), cutlass.Float32
                    )
                    for k in cutlass.range_constexpr(3):
                        depth -= normal[k] * x[k]
                        slip[k] = x[k] - prior[k]
                    area = cutlass.Float32(1.0)
                    if (
                        cutlass.Int32(
                            arg_integration_integers[0, Field.contact_area_enabled]
                        )
                        != 0
                    ):
                        area = arg_integration_scalars[
                            0,
                            cutlass.Int32(
                                arg_integration_integers[0, Field.contact_area]
                            )
                            + v,
                        ]
                    st = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
                    for j in cutlass.range_constexpr(2):
                        st[j] = area * cutlass.Float32(
                            arg_plane_tangent_compliance.load((p, v, j, 0))
                        )
                    fn, slipn = projected_force(
                        normal,
                        slip,
                        state,
                        depth,
                        (Table)[p, 8],
                        initial,
                        cutlass.Int32(
                            arg_integration_integers[0, Field.contact_normal_form]
                        ),
                        area * cutlass.Float32(arg_plane_compliance.load((p, v, 0))),
                        st,
                        hessian,
                        plane_width(arg_integration_integers.data, 0, v),
                        plane_predictor(
                            arg_plane_state.data,
                            p,
                            v,
                            0,
                            cute.size(arg_plane_state.layout, mode=[2]),
                        ),
                    )
                    for k in cutlass.range_constexpr(3):
                        initial[k] -= normal[k] * (
                            (Table)[p, 9] * slipn
                            if fn > 0 and slipn < 0
                            else cutlass.Float32(0)
                        )
                        for j in cutlass.range_constexpr(3):
                            hessian[k, j] = area * (
                                hessian[k, j]
                                + (
                                    (Table)[p, 9] * normal[k] * normal[j]
                                    if fn > 0 and slipn < 0
                                    else cutlass.Float32(0)
                                )
                            )
                        initial[k] *= area
                    if cutlass.const_expr(mixed):
                        assert arg_body_plane_tangent is not None
                        body = cutlass.Int32(
                            arg_integration_integers[
                                0,
                                cutlass.Int32(
                                    arg_integration_integers[0, Field.vertex_body]
                                )
                                + v,
                            ]
                        )
                        if body >= 0:
                            soft = nodes - (body_dofs // 3) * bodies
                            for k in cutlass.range_constexpr(3):
                                for j in cutlass.range_constexpr(3):
                                    if pf == 8:
                                        hessian[k, j] = arg_body_plane_tangent.packed(
                                            (
                                                cute.size(
                                                    arg_body_plane_tangent.layout,
                                                    mode=[1],
                                                ),
                                                cute.size(
                                                    arg_body_plane_tangent.layout,
                                                    mode=[2],
                                                ),
                                            ),
                                        )[v - soft, 6 * p + sym_index(k, j, 3)]
                    needed = prepare_contact(
                        x,
                        d,
                        prior,
                        normal,
                        state,
                        (Table)[p, 8],
                        (Table)[p, 9],
                        (
                            (Table)[p, 3]
                            + arg_integration_scalars[
                                0,
                                cutlass.Int32(
                                    arg_integration_integers[
                                        0, Field.collision_thickness
                                    ]
                                )
                                + v,
                            ]
                        ),
                        initial,
                        hessian,
                        area,
                        payload,
                        cutlass.Int32(
                            arg_integration_integers[0, Field.contact_normal_form]
                        ),
                        area * cutlass.Float32(arg_plane_compliance.load((p, v, 0))),
                        st,
                    )
                    payload[2] = plane_width(arg_integration_integers.data, 0, v)
            if cutlass.const_expr(integral):
                assert arg_quadrature is not None
                assert parameters is not None
                assert count is not None
                assert accumulator is not None
                score_chunk(
                    arg_quadrature, payload, needed, parameters, count, accumulator
                )
            else:
                if needed:
                    add_contact_work(payload, values, group_id, split)
        else:
            # Spread short contact lists over more blocks. Grow the tile in
            # groups of 16 so dense lists amortize coefficient preparation.
            groups = cute.ceil_div(Count[1], 16 * contact_blocks)
            batch = 16 * max(1, groups) if groups <= 4 else 128
            for step in range(cute.ceil_div((Count)[1], contact_blocks * batch)):
                at = (
                    step * contact_blocks + block - vector_blocks - plane_blocks
                ) * batch + tid
                needed = False
                if tid < batch and at < (Count)[1]:
                    slot = (Rows)[at]
                    for k in cutlass.range_constexpr(3):
                        x[k], d[k] = x.element_type(0), d.element_type(0)
                        prior[k], normal[k], state[k] = (
                            (Data)[k, slot],
                            (State)[slot, k + 4],
                            (State)[slot, k],
                        )
                        initial[k] = (Inputs)[slot, 8 + k]
                    ids = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
                    weights = cute.make_rmem_tensor(
                        cute.make_layout((4,)), cutlass.Float32
                    )
                    for corner in cutlass.range_constexpr(4):
                        vertex = ((Inputs)[slot, corner]).bitcast(cutlass.Int32)
                        weight = (Inputs)[slot, 4 + corner]
                        ids[corner], weights[corner] = vertex, weight
                        if vertex >= 0 and weight != 0:
                            point, velocity = local_arrays(2)
                            for k in cutlass.range_constexpr(3):
                                point[k] = (Q)[vertex, k]
                                velocity[k] = D.load((vertex, k))
                            if cutlass.const_expr(mixed):
                                assert arg_body_trial is not None
                                assert arg_assembly_displacement is not None
                                body = arg_integration_integers.packed(
                                    (
                                        cute.size(
                                            arg_integration_integers.layout, mode=[1]
                                        ),
                                    ),
                                    dtype=cutlass.Int32,
                                )[
                                    arg_integration_integers.packed(
                                        (
                                            cute.size(
                                                arg_integration_integers.layout,
                                                mode=[1],
                                            ),
                                        ),
                                        dtype=cutlass.Int32,
                                    )[Field.vertex_body]
                                    + vertex
                                ]
                                local = cute.make_rmem_tensor(
                                    cute.make_layout((3,)), cutlass.Float32
                                )
                                if cutlass.const_expr(affine):
                                    assert arg_body_trial is not None
                                    assert arg_body_points is not None
                                    assert arg_assembly_displacement is not None
                                    body_active = body >= 0
                                    if body_active:
                                        load_material_point(
                                            arg_assembly_displacement,
                                            arg_body_points,
                                            arg_body_trial,
                                            vertex,
                                            local,
                                        )
                                if fields > 16:
                                    shape_body = (
                                        cutlass.Int32((Data)[16 + corner, slot]) - 1
                                    )
                                    if shape_body >= 0:
                                        for k in cutlass.range_constexpr(3):
                                            local[k] = (Data)[20 + 3 * corner + k, slot]
                                        transform_point(
                                            arg_body_trial.data,
                                            0,
                                            shape_body,
                                            local,
                                            point,
                                            cute.size(arg_body_trial.layout, mode=[2]),
                                        )
                                point_direction(
                                    body_dofs,
                                    arg_assembly_displacement,
                                    arg_body_direction,
                                    arg_body_trial,
                                    arg_direction,
                                    body,
                                    vertex,
                                    point,
                                    velocity,
                                    local if affine else None,
                                )
                            for k in cutlass.range_constexpr(3):
                                x[k] += weight * point[k]
                                d[k] += weight * velocity[k]
                    for k in cutlass.range_constexpr(3):
                        for j in cutlass.range_constexpr(3):
                            hessian[k, j] = Inputs[slot, 11 + sym_index(k, j, 3)]
                    st = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
                    area = cutlass.Float32(1.0)
                    if (
                        cutlass.Int32(
                            arg_integration_integers[0, Field.contact_area_enabled]
                        )
                        != 0
                    ):
                        area = arg_contact_area_weight.load((0, slot))
                    for j in cutlass.range_constexpr(2):
                        st[j] = arg_contact_tangent_compliance.load((0, slot, j))
                    needed = prepare_contact(
                        x,
                        d,
                        prior,
                        normal,
                        state,
                        (Data)[12, slot],
                        (Data)[13, slot],
                        (Data)[15, slot],
                        initial,
                        hessian,
                        area * (State)[slot, 7],
                        payload,
                        cutlass.Int32(
                            arg_integration_integers[0, Field.contact_normal_form]
                        ),
                        arg_contact_compliance.load((0, slot)),
                        st,
                    )
                    payload[2] = mesh_soft_contact_width(
                        arg_integration_integers.data,
                        0,
                        ids,
                        weights,
                    )
                if cutlass.const_expr(integral):
                    assert arg_quadrature is not None
                    assert parameters is not None
                    assert count is not None
                    assert accumulator is not None
                    score_chunk(
                        arg_quadrature, payload, needed, parameters, count, accumulator
                    )
                else:
                    if needed:
                        add_contact_work(payload, values, group_id, split)
    if cutlass.const_expr(integral):
        assert accumulator is not None
        assert scratch is not None
        if block < vector_blocks:
            reduce_terms(values, arg_work, block, 0, 10)
        else:
            scratch[tid] = accumulator[0]
            cute.arch.sync_threads()
            if tid < 10:
                value = dtype(0)
                if tid < 9:
                    for group in cutlass.range_constexpr(8):
                        value += scratch[16 * group + tid]
                arg_work.store(value, ((block, tid)))
        cute.arch.sync_threads()
        scratch[tid] = accumulator[1]
        cute.arch.sync_threads()
        if tid < 9:
            error = dtype(0)
            for group in cutlass.range_constexpr(8):
                error += scratch[16 * group + tid]
            arg_work.store(error, ((block, 10 + tid)))
    elif cutlass.const_expr(split):
        if block < vector_blocks:
            reduce_terms(values, arg_work, block, 0, 10)
        else:
            reduce_terms(values, arg_work, block, 3 * group_id, 3)
            if group_id == 0 and tid == 0:
                arg_work.store(dtype(0), ((block, 9)))
    else:
        reduce_terms(values, arg_work, block, 0, 10)


@common_kernel
@cute.jit
def rotate_increment(
    v: LocalTensor,
    omega: LocalTensor,
    amount: Float,
    result: LocalTensor,
    velocity: LocalTensor,
    dtype: type[Float] = cutlass.Float64,
    difference: bool = False,
) -> None:
    square = dtype(0)
    cross, twice = local_arrays(2, (3,), dtype)
    for k in cutlass.range_constexpr(3):
        square += omega[k] * omega[k]
        cross[k] = (
            omega[(k + 1) % 3] * v[(k + 2) % 3] - omega[(k + 2) % 3] * v[(k + 1) % 3]
        )
    for k in cutlass.range_constexpr(3):
        twice[k] = (
            omega[(k + 1) % 3] * cross[(k + 2) % 3]
            - omega[(k + 2) % 3] * cross[(k + 1) % 3]
        )
    angle = cute.math.sqrt(square)
    s = amount if square < 1e-12 else cute.math.sin(angle * amount) / max(angle, 1e-30)
    c = (
        0.5 * amount * amount
        if square < 1e-12
        else 2
        * cute.math.sin(0.5 * angle * amount)
        * cute.math.sin(0.5 * angle * amount)
        / max(square, 1e-30)
    )
    for k in cutlass.range_constexpr(3):
        result[k] = (dtype(0) if difference else v[k]) + s * cross[k] + c * twice[k]
        velocity[k] = cute.math.cos(angle * amount) * cross[k] + s * twice[k]


@common_kernel
@cute.jit
def sum_terms(terms: LocalTensor, tid: int | Integer) -> None:
    for level in cutlass.range_constexpr(8):
        if tid < (128 >> level):
            terms[tid, 0] += terms[tid + (128 >> level), 0]
            terms[tid, 1] += terms[tid + (128 >> level), 1]
        cute.arch.sync_threads()


@aot_kernel("terms")
@variants(
    TrialSpec(False, 6, False, False, False, False),
    TrialSpec(False, 6, False, False, True, False),
    TrialSpec(True, 6, False, False, False, False),
    TrialSpec(True, 6, False, False, True, False),
    TrialSpec(True, 6, False, True, False, False),
    TrialSpec(True, 6, False, True, True, False),
    TrialSpec(True, 12, False, False, False, False),
    TrialSpec(True, 12, False, False, True, False),
    TrialSpec(True, 12, True, False, False, False),
    TrialSpec(True, 12, True, False, True, False),
    TrialSpec(False, 6, False, False, False, True),
)
class TrialKernel(CuteKernel[TrialSpec]):
    @classmethod
    def default_spec(cls) -> TrialSpec:
        return TrialSpec(False, 6, False, False, False, False)

    def aot_signature(self) -> AotSpec:
        align = 4 if self.spec.body_dofs == 12 or self.spec.pure_rigid else 8
        real = "float32" if align == 4 else "float64"
        return AotSpec(
            name="terms",
            tensors=(
                SymbolicTensorSpec(
                    "arg_assembly_displacement",
                    "float32",
                    (
                        SymDim("arg_assembly_displacement0"),
                        SymDim("arg_assembly_displacement1"),
                        SymDim("arg_assembly_displacement2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.mixed,
                ),
                SymbolicTensorSpec(
                    "arg_assembly_residual",
                    "float32",
                    (
                        SymDim("arg_assembly_residual0"),
                        SymDim("arg_assembly_residual1"),
                        SymDim("arg_assembly_residual2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_assembly_rhs",
                    "float32",
                    (SymDim("arg_assembly_rhs0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_body_direction",
                    "float32",
                    (
                        SymDim("arg_body_direction0"),
                        SymDim("arg_body_direction1"),
                        SymDim("arg_body_direction2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.body_dofs == 12,
                ),
                SymbolicTensorSpec(
                    "arg_body_parameters",
                    "float32",
                    (
                        SymDim("arg_body_parameters0"),
                        SymDim("arg_body_parameters1"),
                        SymDim("arg_body_parameters2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.body_dofs == 12,
                ),
                SymbolicTensorSpec(
                    "arg_body_plane_tangent",
                    "float32",
                    (
                        SymDim("arg_body_plane_tangent0"),
                        SymDim("arg_body_plane_tangent1"),
                        SymDim("arg_body_plane_tangent2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.mixed,
                ),
                SymbolicTensorSpec(
                    "arg_body_points",
                    "float32",
                    (
                        SymDim("arg_body_points0"),
                        SymDim("arg_body_points1"),
                        SymDim("arg_body_points2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.body_dofs == 12,
                ),
                SymbolicTensorSpec(
                    "arg_body_prior",
                    "float32",
                    (
                        SymDim("arg_body_prior0"),
                        SymDim("arg_body_prior1"),
                        SymDim("arg_body_prior2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.mixed,
                ),
                SymbolicTensorSpec(
                    "arg_body_trial",
                    "float32",
                    (
                        SymDim("arg_body_trial0"),
                        SymDim("arg_body_trial1"),
                        SymDim("arg_body_trial2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.mixed,
                ),
                SymbolicTensorSpec(
                    "arg_contact_area_weight",
                    "float32",
                    (
                        SymDim("arg_contact_area_weight0"),
                        SymDim("arg_contact_area_weight1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_contact_compliance",
                    "float32",
                    (
                        SymDim("arg_contact_compliance0"),
                        SymDim("arg_contact_compliance1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_contact_tangent_compliance",
                    "float32",
                    (
                        SymDim("arg_contact_tangent_compliance0"),
                        SymDim("arg_contact_tangent_compliance1"),
                        SymDim("arg_contact_tangent_compliance2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_direction",
                    "float32",
                    (
                        SymDim("arg_direction0"),
                        SymDim("arg_direction1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_data",
                    "float32",
                    (
                        SymDim("arg_history_data0"),
                        SymDim("arg_history_data1"),
                        SymDim("arg_history_data2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_rows",
                    "int32",
                    (
                        SymDim("arg_history_rows0"),
                        SymDim("arg_history_rows1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_state",
                    "float32",
                    (
                        SymDim("arg_history_state0"),
                        SymDim("arg_history_state1"),
                        SymDim("arg_history_state2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_inputs",
                    "float32",
                    (
                        SymDim("arg_inputs0"),
                        SymDim("arg_inputs1"),
                        SymDim("arg_inputs2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_integers",
                    "int32",
                    (
                        SymDim("arg_integration_integers0"),
                        SymDim("arg_integration_integers1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_scalars",
                    "float32",
                    (
                        SymDim("arg_integration_scalars0"),
                        SymDim("arg_integration_scalars1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_status",
                    "int32",
                    (
                        SymDim("arg_integration_status0"),
                        SymDim("arg_integration_status1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_trial",
                    "float32",
                    (
                        SymDim("arg_integration_trial0"),
                        SymDim("arg_integration_trial1"),
                        SymDim("arg_integration_trial2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_joint_data_control",
                    "float32",
                    (
                        SymDim("arg_joint_data_control0"),
                        SymDim("arg_joint_data_control1"),
                        SymDim("arg_joint_data_control2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.has_joints,
                ),
                SymbolicTensorSpec(
                    "arg_joint_data_frames",
                    "float32",
                    (
                        SymDim("arg_joint_data_frames0"),
                        SymDim("arg_joint_data_frames1"),
                        SymDim("arg_joint_data_frames2"),
                        SymDim("arg_joint_data_frames3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.has_joints,
                ),
                SymbolicTensorSpec(
                    "arg_joint_data_ids",
                    "int32",
                    (
                        SymDim("arg_joint_data_ids0"),
                        SymDim("arg_joint_data_ids1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.has_joints,
                ),
                SymbolicTensorSpec(
                    "arg_joint_data_params",
                    "float32",
                    (
                        SymDim("arg_joint_data_params0"),
                        SymDim("arg_joint_data_params1"),
                        SymDim("arg_joint_data_params2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.has_joints,
                ),
                SymbolicTensorSpec(
                    "arg_joint_data_response",
                    "float32",
                    (
                        SymDim("arg_joint_data_response0"),
                        SymDim("arg_joint_data_response1"),
                        SymDim("arg_joint_data_response2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.has_joints,
                ),
                SymbolicTensorSpec(
                    "arg_plane_active",
                    "int32",
                    (
                        SymDim("arg_plane_active0"),
                        SymDim("arg_plane_active1"),
                        SymDim("arg_plane_active2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_plane_compliance",
                    "float32",
                    (
                        SymDim("arg_plane_compliance0"),
                        SymDim("arg_plane_compliance1"),
                        SymDim("arg_plane_compliance2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_plane_state",
                    "float32",
                    (
                        SymDim("arg_plane_state0"),
                        SymDim("arg_plane_state1"),
                        SymDim("arg_plane_state2"),
                        SymDim("arg_plane_state3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_plane_table",
                    "float32",
                    (
                        SymDim("arg_plane_table0"),
                        SymDim("arg_plane_table1"),
                        SymDim("arg_plane_table2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_plane_tangent_compliance",
                    "float32",
                    (
                        SymDim("arg_plane_tangent_compliance0"),
                        SymDim("arg_plane_tangent_compliance1"),
                        SymDim("arg_plane_tangent_compliance2"),
                        SymDim("arg_plane_tangent_compliance3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_quadrature",
                    "float32",
                    (
                        SymDim("arg_quadrature0"),
                        SymDim("arg_quadrature1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.integral,
                ),
                SymbolicTensorSpec(
                    "arg_work",
                    real,
                    (
                        SymDim("arg_work0"),
                        SymDim("arg_work1"),
                    ),
                    align,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, blocks: int) -> LaunchConfig:
        return LaunchConfig(grid=(blocks, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        arg_assembly_displacement: Addressable | None,
        arg_assembly_residual: Addressable,
        arg_assembly_rhs: Addressable,
        arg_body_direction: Addressable | None,
        arg_body_parameters: Addressable | None,
        arg_body_plane_tangent: Addressable | None,
        arg_body_points: Addressable | None,
        arg_body_prior: Addressable | None,
        arg_body_trial: Addressable | None,
        arg_contact_area_weight: Addressable,
        arg_contact_compliance: Addressable,
        arg_contact_tangent_compliance: Addressable,
        arg_direction: Addressable,
        arg_history_data: Addressable,
        arg_history_rows: Addressable,
        arg_history_state: Addressable,
        arg_inputs: Addressable,
        arg_integration_integers: Addressable,
        arg_integration_scalars: Addressable,
        arg_integration_status: Addressable,
        arg_integration_trial: Addressable,
        arg_joint_data_control: Addressable | None,
        arg_joint_data_frames: Addressable | None,
        arg_joint_data_ids: Addressable | None,
        arg_joint_data_params: Addressable | None,
        arg_joint_data_response: Addressable | None,
        arg_plane_active: Addressable,
        arg_plane_compliance: Addressable,
        arg_plane_state: Addressable,
        arg_plane_table: Addressable,
        arg_plane_tangent_compliance: Addressable,
        arg_quadrature: Addressable | None,
        arg_work: Addressable,
        dt: Float32,
        adaptive: Int32,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        align = 4 if self.spec.body_dofs == 12 or self.spec.pure_rigid else 8
        arg_assembly_displacement_packed: TrialRead | None = None
        arg_assembly_displacement_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.mixed):
            assert arg_assembly_displacement is not None
            arg_assembly_displacement_view = GMemRead(
                arg_assembly_displacement, alignment_bytes=4
            )
            arg_assembly_displacement_packed = TrialRead(
                self.spec,
                arg_assembly_displacement_view,
                arg_assembly_displacement.iterator,
                arg_assembly_displacement.layout,
            )
        arg_assembly_residual_view: GMemRead[F32] = GMemRead(
            arg_assembly_residual, alignment_bytes=4
        )
        arg_assembly_rhs_view: GMemRead[F32] = GMemRead(
            arg_assembly_rhs, alignment_bytes=4
        )
        arg_body_direction_packed: TrialRead | None = None
        arg_body_direction_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.body_dofs == 12):
            assert arg_body_direction is not None
            arg_body_direction_view = GMemRead(arg_body_direction, alignment_bytes=4)
            arg_body_direction_packed = TrialRead(
                self.spec,
                arg_body_direction_view,
                arg_body_direction.iterator,
                arg_body_direction.layout,
            )
        arg_body_parameters_packed: TrialRead | None = None
        arg_body_parameters_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.body_dofs == 12):
            assert arg_body_parameters is not None
            arg_body_parameters_view = GMemRead(arg_body_parameters, alignment_bytes=4)
            arg_body_parameters_packed = TrialRead(
                self.spec,
                arg_body_parameters_view,
                arg_body_parameters.iterator,
                arg_body_parameters.layout,
            )
        arg_body_plane_tangent_packed: TrialRead | None = None
        arg_body_plane_tangent_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.mixed):
            assert arg_body_plane_tangent is not None
            arg_body_plane_tangent_view = GMemRead(
                arg_body_plane_tangent, alignment_bytes=4
            )
            arg_body_plane_tangent_packed = TrialRead(
                self.spec,
                arg_body_plane_tangent_view,
                arg_body_plane_tangent.iterator,
                arg_body_plane_tangent.layout,
            )
        arg_body_points_packed: TrialRead | None = None
        arg_body_points_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.body_dofs == 12):
            assert arg_body_points is not None
            arg_body_points_view = GMemRead(arg_body_points, alignment_bytes=4)
            arg_body_points_packed = TrialRead(
                self.spec,
                arg_body_points_view,
                arg_body_points.iterator,
                arg_body_points.layout,
            )
        arg_body_prior_packed: TrialRead | None = None
        arg_body_prior_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.mixed):
            assert arg_body_prior is not None
            arg_body_prior_view = GMemRead(arg_body_prior, alignment_bytes=4)
            arg_body_prior_packed = TrialRead(
                self.spec,
                arg_body_prior_view,
                arg_body_prior.iterator,
                arg_body_prior.layout,
            )
        arg_body_trial_packed: TrialRead | None = None
        arg_body_trial_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.mixed):
            assert arg_body_trial is not None
            arg_body_trial_view = GMemRead(arg_body_trial, alignment_bytes=4)
            arg_body_trial_packed = TrialRead(
                self.spec,
                arg_body_trial_view,
                arg_body_trial.iterator,
                arg_body_trial.layout,
            )
        arg_contact_area_weight_view: GMemRead[F32] = GMemRead(
            arg_contact_area_weight, alignment_bytes=4
        )
        arg_contact_compliance_view: GMemRead[F32] = GMemRead(
            arg_contact_compliance, alignment_bytes=4
        )
        arg_contact_tangent_compliance_view: GMemRead[F32] = GMemRead(
            arg_contact_tangent_compliance, alignment_bytes=4
        )
        arg_direction_view: GMemRead[F32] = GMemRead(arg_direction, alignment_bytes=4)
        arg_history_data_view: GMemRead[F32] = GMemRead(
            arg_history_data, alignment_bytes=4
        )
        arg_history_rows_view: GMemRead[I32] = GMemRead(
            arg_history_rows, alignment_bytes=4
        )
        arg_history_state_view: GMemRead[F32] = GMemRead(
            arg_history_state, alignment_bytes=4
        )
        arg_inputs_view: GMemRead[F32] = GMemRead(arg_inputs, alignment_bytes=4)
        arg_integration_integers_view: GMemRead[I32] = GMemRead(
            arg_integration_integers, alignment_bytes=4
        )
        arg_integration_scalars_view: GMemRead[F32] = GMemRead(
            arg_integration_scalars, alignment_bytes=4
        )
        arg_integration_status_view: GMemRead[I32] = GMemRead(
            arg_integration_status, alignment_bytes=4
        )
        arg_integration_trial_view: GMemRead[F32] = GMemRead(
            arg_integration_trial, alignment_bytes=4
        )
        arg_joint_data_control_packed: TrialRead | None = None
        arg_joint_data_control_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.has_joints):
            assert arg_joint_data_control is not None
            arg_joint_data_control_view = GMemRead(
                arg_joint_data_control, alignment_bytes=4
            )
            arg_joint_data_control_packed = TrialRead(
                self.spec,
                arg_joint_data_control_view,
                arg_joint_data_control.iterator,
                arg_joint_data_control.layout,
            )
        arg_joint_data_frames_packed: TrialRead | None = None
        arg_joint_data_frames_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.has_joints):
            assert arg_joint_data_frames is not None
            arg_joint_data_frames_view = GMemRead(
                arg_joint_data_frames, alignment_bytes=4
            )
            arg_joint_data_frames_packed = TrialRead(
                self.spec,
                arg_joint_data_frames_view,
                arg_joint_data_frames.iterator,
                arg_joint_data_frames.layout,
            )
        arg_joint_data_ids_packed: TrialIndex | None = None
        arg_joint_data_ids_view: GMemRead[I32] | None = None
        if cutlass.const_expr(self.spec.has_joints):
            assert arg_joint_data_ids is not None
            arg_joint_data_ids_view = GMemRead(arg_joint_data_ids, alignment_bytes=4)
            arg_joint_data_ids_packed = TrialIndex(
                self.spec,
                arg_joint_data_ids_view,
                arg_joint_data_ids.iterator,
                arg_joint_data_ids.layout,
            )
        arg_joint_data_params_packed: TrialRead | None = None
        arg_joint_data_params_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.has_joints):
            assert arg_joint_data_params is not None
            arg_joint_data_params_view = GMemRead(
                arg_joint_data_params, alignment_bytes=4
            )
            arg_joint_data_params_packed = TrialRead(
                self.spec,
                arg_joint_data_params_view,
                arg_joint_data_params.iterator,
                arg_joint_data_params.layout,
            )
        arg_joint_data_response_packed: TrialRead | None = None
        arg_joint_data_response_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.has_joints):
            assert arg_joint_data_response is not None
            arg_joint_data_response_view = GMemRead(
                arg_joint_data_response, alignment_bytes=4
            )
            arg_joint_data_response_packed = TrialRead(
                self.spec,
                arg_joint_data_response_view,
                arg_joint_data_response.iterator,
                arg_joint_data_response.layout,
            )
        arg_plane_active_view: GMemRead[I32] = GMemRead(
            arg_plane_active, alignment_bytes=4
        )
        arg_plane_compliance_view: GMemRead[F32] = GMemRead(
            arg_plane_compliance, alignment_bytes=4
        )
        arg_plane_state_view: GMemRead[F32] = GMemRead(
            arg_plane_state, alignment_bytes=4
        )
        arg_plane_table_view: GMemRead[F32] = GMemRead(
            arg_plane_table, alignment_bytes=4
        )
        arg_plane_tangent_compliance_view: GMemRead[F32] = GMemRead(
            arg_plane_tangent_compliance, alignment_bytes=4
        )
        arg_quadrature_packed: TrialRead | None = None
        arg_quadrature_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.integral):
            assert arg_quadrature is not None
            arg_quadrature_view = GMemRead(arg_quadrature, alignment_bytes=4)
            arg_quadrature_packed = TrialRead(
                self.spec,
                arg_quadrature_view,
                arg_quadrature.iterator,
                arg_quadrature.layout,
            )
        arg_work_view: GMemWrite[F32 | F64] = GMemWrite(arg_work, alignment_bytes=align)
        self.kernel(
            arg_assembly_displacement_packed,
            TrialRead(
                self.spec,
                arg_assembly_residual_view,
                arg_assembly_residual.iterator,
                arg_assembly_residual.layout,
            ),
            arg_assembly_rhs_view,
            arg_body_direction_packed,
            arg_body_parameters_packed,
            arg_body_plane_tangent_packed,
            arg_body_points_packed,
            arg_body_prior_packed,
            arg_body_trial_packed,
            arg_contact_area_weight_view,
            arg_contact_compliance_view,
            arg_contact_tangent_compliance_view,
            arg_direction_view,
            TrialRead(
                self.spec,
                arg_history_data_view,
                arg_history_data.iterator,
                arg_history_data.layout,
            ),
            TrialIndex(
                self.spec,
                arg_history_rows_view,
                arg_history_rows.iterator,
                arg_history_rows.layout,
            ),
            TrialRead(
                self.spec,
                arg_history_state_view,
                arg_history_state.iterator,
                arg_history_state.layout,
            ),
            TrialRead(
                self.spec, arg_inputs_view, arg_inputs.iterator, arg_inputs.layout
            ),
            TrialIndex(
                self.spec,
                arg_integration_integers_view,
                arg_integration_integers.iterator,
                arg_integration_integers.layout,
            ),
            TrialRead(
                self.spec,
                arg_integration_scalars_view,
                arg_integration_scalars.iterator,
                arg_integration_scalars.layout,
            ),
            TrialIndex(
                self.spec,
                arg_integration_status_view,
                arg_integration_status.iterator,
                arg_integration_status.layout,
            ),
            TrialRead(
                self.spec,
                arg_integration_trial_view,
                arg_integration_trial.iterator,
                arg_integration_trial.layout,
            ),
            arg_joint_data_control_packed,
            arg_joint_data_frames_packed,
            arg_joint_data_ids_packed,
            arg_joint_data_params_packed,
            arg_joint_data_response_packed,
            TrialIndex(
                self.spec,
                arg_plane_active_view,
                arg_plane_active.iterator,
                arg_plane_active.layout,
            ),
            arg_plane_compliance_view,
            TrialRead(
                self.spec,
                arg_plane_state_view,
                arg_plane_state.iterator,
                arg_plane_state.layout,
            ),
            TrialRead(
                self.spec,
                arg_plane_table_view,
                arg_plane_table.iterator,
                arg_plane_table.layout,
            ),
            arg_plane_tangent_compliance_view,
            arg_quadrature_packed,
            arg_work_view,
            dt,
            adaptive,
            workers,
            cutlass.Int32(cute.size(arg_work, mode=[0])),
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        arg_assembly_displacement: TrialRead | None,
        arg_assembly_residual: TrialRead,
        arg_assembly_rhs: GMemRead[F32],
        arg_body_direction: TrialRead | None,
        arg_body_parameters: TrialRead | None,
        arg_body_plane_tangent: TrialRead | None,
        arg_body_points: TrialRead | None,
        arg_body_prior: TrialRead | None,
        arg_body_trial: TrialRead | None,
        arg_contact_area_weight: GMemRead[F32],
        arg_contact_compliance: GMemRead[F32],
        arg_contact_tangent_compliance: GMemRead[F32],
        arg_direction: GMemRead[F32],
        arg_history_data: TrialRead,
        arg_history_rows: TrialIndex,
        arg_history_state: TrialRead,
        arg_inputs: TrialRead,
        arg_integration_integers: TrialIndex,
        arg_integration_scalars: TrialRead,
        arg_integration_status: TrialIndex,
        arg_integration_trial: TrialRead,
        arg_joint_data_control: TrialRead | None,
        arg_joint_data_frames: TrialRead | None,
        arg_joint_data_ids: TrialIndex | None,
        arg_joint_data_params: TrialRead | None,
        arg_joint_data_response: TrialRead | None,
        arg_plane_active: TrialIndex,
        arg_plane_compliance: GMemRead[F32],
        arg_plane_state: TrialRead,
        arg_plane_table: TrialRead,
        arg_plane_tangent_compliance: GMemRead[F32],
        arg_quadrature: TrialRead | None,
        arg_work: GMemWrite[F32 | F64],
        dt: Float32,
        adaptive: Int32,
        workers: Int32,
        work_rows: Int32,
    ) -> None:
        mixed = self.spec.mixed
        body_dofs = self.spec.body_dofs
        has_joints = self.spec.has_joints
        pure_rigid = self.spec.pure_rigid
        integral = self.spec.integral
        split = self.spec.split
        tiles = _contact_tiles(arg_integration_status, adaptive)
        jobs = work_rows - TRIAL_CONTACT_TILES + tiles
        if cutlass.const_expr(split):
            vectors = cute.ceil_div(
                cute.size(arg_integration_trial.layout, mode=[1]), 128
            )
            jobs = vectors + 3 * (jobs - vectors)
        for job in cutlass.range(cute.arch.block_idx()[0], jobs, workers):
            _term_block(
                mixed,
                body_dofs,
                has_joints,
                pure_rigid,
                integral,
                split,
                arg_assembly_displacement,
                arg_assembly_residual,
                arg_assembly_rhs,
                arg_body_direction,
                arg_body_parameters,
                arg_body_plane_tangent,
                arg_body_points,
                arg_body_prior,
                arg_body_trial,
                arg_contact_area_weight,
                arg_contact_compliance,
                arg_contact_tangent_compliance,
                arg_direction,
                arg_history_data,
                arg_history_rows,
                arg_history_state,
                arg_inputs,
                arg_integration_integers,
                arg_integration_scalars,
                arg_integration_status,
                arg_integration_trial,
                arg_joint_data_control,
                arg_joint_data_frames,
                arg_joint_data_ids,
                arg_joint_data_params,
                arg_joint_data_response,
                arg_plane_active,
                arg_plane_compliance,
                arg_plane_state,
                arg_plane_table,
                arg_plane_tangent_compliance,
                arg_quadrature,
                arg_work,
                dt,
                job,
                tiles,
            )
            # All warps must finish reading reduction scratch before the next tile.
            cute.arch.sync_threads()


@aot_kernel("rigid_linesearch")
class RigidSearchKernel(CuteKernel[TrialSpec]):
    @classmethod
    def default_spec(cls) -> TrialSpec:
        return TrialSpec()

    def aot_signature(self) -> AotSpec:

        return AotSpec(
            name="rigid_linesearch",
            tensors=(
                SymbolicTensorSpec(
                    "arg_assembly_displacement",
                    "float32",
                    (
                        SymDim("arg_assembly_displacement0"),
                        SymDim("arg_assembly_displacement1"),
                        SymDim("arg_assembly_displacement2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_assembly_rhs",
                    "float32",
                    (SymDim("arg_assembly_rhs0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_body_inertia",
                    "float32",
                    (
                        SymDim("arg_body_inertia0"),
                        SymDim("arg_body_inertia1"),
                        SymDim("arg_body_inertia2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_body_params",
                    "float32",
                    (
                        SymDim("arg_body_params0"),
                        SymDim("arg_body_params1"),
                        SymDim("arg_body_params2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_body_prior",
                    "float32",
                    (
                        SymDim("arg_body_prior0"),
                        SymDim("arg_body_prior1"),
                        SymDim("arg_body_prior2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_body_trial",
                    "float32",
                    (
                        SymDim("arg_body_trial0"),
                        SymDim("arg_body_trial1"),
                        SymDim("arg_body_trial2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_integers",
                    "int32",
                    (
                        SymDim("arg_integration_integers0"),
                        SymDim("arg_integration_integers1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_scalars",
                    "float32",
                    (
                        SymDim("arg_integration_scalars0"),
                        SymDim("arg_integration_scalars1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_joint_data_control",
                    "float32",
                    (
                        SymDim("arg_joint_data_control0"),
                        SymDim("arg_joint_data_control1"),
                        SymDim("arg_joint_data_control2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_joint_data_frames",
                    "float32",
                    (
                        SymDim("arg_joint_data_frames0"),
                        SymDim("arg_joint_data_frames1"),
                        SymDim("arg_joint_data_frames2"),
                        SymDim("arg_joint_data_frames3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_joint_data_ids",
                    "int32",
                    (
                        SymDim("arg_joint_data_ids0"),
                        SymDim("arg_joint_data_ids1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_joint_data_params",
                    "float32",
                    (
                        SymDim("arg_joint_data_params0"),
                        SymDim("arg_joint_data_params1"),
                        SymDim("arg_joint_data_params2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_joint_data_response",
                    "float32",
                    (
                        SymDim("arg_joint_data_response0"),
                        SymDim("arg_joint_data_response1"),
                        SymDim("arg_joint_data_response2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_plane_active",
                    "int32",
                    (
                        SymDim("arg_plane_active0"),
                        SymDim("arg_plane_active1"),
                        SymDim("arg_plane_active2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_plane_compliance",
                    "float32",
                    (
                        SymDim("arg_plane_compliance0"),
                        SymDim("arg_plane_compliance1"),
                        SymDim("arg_plane_compliance2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_plane_state",
                    "float32",
                    (
                        SymDim("arg_plane_state0"),
                        SymDim("arg_plane_state1"),
                        SymDim("arg_plane_state2"),
                        SymDim("arg_plane_state3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_plane_table",
                    "float32",
                    (
                        SymDim("arg_plane_table0"),
                        SymDim("arg_plane_table1"),
                        SymDim("arg_plane_table2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_plane_tangent_compliance",
                    "float32",
                    (
                        SymDim("arg_plane_tangent_compliance0"),
                        SymDim("arg_plane_tangent_compliance1"),
                        SymDim("arg_plane_tangent_compliance2"),
                        SymDim("arg_plane_tangent_compliance3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_quadrature",
                    "float32",
                    (
                        SymDim("arg_quadrature0"),
                        SymDim("arg_quadrature1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_stats",
                    "float32",
                    (
                        SymDim("arg_stats0"),
                        SymDim("arg_stats1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, blocks: int) -> LaunchConfig:
        return LaunchConfig(grid=(blocks, 1, 1), block=(256, 1, 1))

    @cute.jit
    def launch(
        self,
        arg_assembly_displacement: Addressable,
        arg_assembly_rhs: Addressable,
        arg_body_inertia: Addressable,
        arg_body_params: Addressable,
        arg_body_prior: Addressable,
        arg_body_trial: Addressable,
        arg_integration_integers: Addressable,
        arg_integration_scalars: Addressable,
        arg_joint_data_control: Addressable,
        arg_joint_data_frames: Addressable,
        arg_joint_data_ids: Addressable,
        arg_joint_data_params: Addressable,
        arg_joint_data_response: Addressable,
        arg_plane_active: Addressable,
        arg_plane_compliance: Addressable,
        arg_plane_state: Addressable,
        arg_plane_table: Addressable,
        arg_plane_tangent_compliance: Addressable,
        arg_quadrature: Addressable,
        arg_stats: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        arg_assembly_displacement_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_assembly_displacement, alignment_bytes=4
        )
        arg_assembly_rhs_view: GMemRead[F32] = GMemRead(
            arg_assembly_rhs, alignment_bytes=4
        )
        arg_body_inertia_view: GMemRead[F32] = GMemRead(
            arg_body_inertia, alignment_bytes=4
        )
        arg_body_params_view: GMemRead[F32] = GMemRead(
            arg_body_params, alignment_bytes=4
        )
        arg_body_prior_view: GMemRead[F32] = GMemRead(arg_body_prior, alignment_bytes=4)
        arg_body_trial_view: GMemRead[F32] = GMemRead(arg_body_trial, alignment_bytes=4)
        arg_integration_integers_view: GMemRead[I32] = GMemRead(
            arg_integration_integers, alignment_bytes=4
        )
        arg_integration_scalars_view: GMemRead[F32] = GMemRead(
            arg_integration_scalars, alignment_bytes=4
        )
        arg_joint_data_control_view: GMemRead[F32] = GMemRead(
            arg_joint_data_control, alignment_bytes=4
        )
        arg_joint_data_frames_view: GMemRead[F32] = GMemRead(
            arg_joint_data_frames, alignment_bytes=4
        )
        arg_joint_data_ids_view: GMemRead[I32] = GMemRead(
            arg_joint_data_ids, alignment_bytes=4
        )
        arg_joint_data_params_view: GMemRead[F32] = GMemRead(
            arg_joint_data_params, alignment_bytes=4
        )
        arg_joint_data_response_view: GMemRead[F32] = GMemRead(
            arg_joint_data_response, alignment_bytes=4
        )
        arg_plane_active_view: GMemRead[I32] = GMemRead(
            arg_plane_active, alignment_bytes=4
        )
        arg_plane_compliance_view: GMemRead[F32] = GMemRead(
            arg_plane_compliance, alignment_bytes=4
        )
        arg_plane_state_view: GMemRead[F32] = GMemRead(
            arg_plane_state, alignment_bytes=4
        )
        arg_plane_table_view: GMemRead[F32] = GMemRead(
            arg_plane_table, alignment_bytes=4
        )
        arg_plane_tangent_compliance_view: GMemRead[F32] = GMemRead(
            arg_plane_tangent_compliance, alignment_bytes=4
        )
        arg_quadrature_view: GMemRead[F32] = GMemRead(arg_quadrature, alignment_bytes=4)
        arg_stats_view: GMemReadWrite[F32] = GMemReadWrite(arg_stats, alignment_bytes=4)
        self.kernel(
            arg_assembly_displacement_view,
            arg_assembly_rhs_view,
            arg_body_inertia_view,
            arg_body_params_view,
            TrialRead(
                self.spec,
                arg_body_prior_view,
                arg_body_prior.iterator,
                arg_body_prior.layout,
            ),
            TrialRead(
                self.spec,
                arg_body_trial_view,
                arg_body_trial.iterator,
                arg_body_trial.layout,
            ),
            TrialIndex(
                self.spec,
                arg_integration_integers_view,
                arg_integration_integers.iterator,
                arg_integration_integers.layout,
            ),
            TrialRead(
                self.spec,
                arg_integration_scalars_view,
                arg_integration_scalars.iterator,
                arg_integration_scalars.layout,
            ),
            TrialRead(
                self.spec,
                arg_joint_data_control_view,
                arg_joint_data_control.iterator,
                arg_joint_data_control.layout,
            ),
            TrialRead(
                self.spec,
                arg_joint_data_frames_view,
                arg_joint_data_frames.iterator,
                arg_joint_data_frames.layout,
            ),
            TrialIndex(
                self.spec,
                arg_joint_data_ids_view,
                arg_joint_data_ids.iterator,
                arg_joint_data_ids.layout,
            ),
            TrialRead(
                self.spec,
                arg_joint_data_params_view,
                arg_joint_data_params.iterator,
                arg_joint_data_params.layout,
            ),
            TrialRead(
                self.spec,
                arg_joint_data_response_view,
                arg_joint_data_response.iterator,
                arg_joint_data_response.layout,
            ),
            TrialIndex(
                self.spec,
                arg_plane_active_view,
                arg_plane_active.iterator,
                arg_plane_active.layout,
            ),
            arg_plane_compliance_view,
            TrialRead(
                self.spec,
                arg_plane_state_view,
                arg_plane_state.iterator,
                arg_plane_state.layout,
            ),
            TrialRead(
                self.spec,
                arg_plane_table_view,
                arg_plane_table.iterator,
                arg_plane_table.layout,
            ),
            arg_plane_tangent_compliance_view,
            TrialRead(
                self.spec,
                arg_quadrature_view,
                arg_quadrature.iterator,
                arg_quadrature.layout,
            ),
            arg_stats_view,
        ).launch(
            grid=(cute.size(arg_body_trial, mode=[0]), 1, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        arg_assembly_displacement: GMemReadWrite[F32],
        arg_assembly_rhs: GMemRead[F32],
        arg_body_inertia: GMemRead[F32],
        arg_body_params: GMemRead[F32],
        arg_body_prior: TrialRead,
        arg_body_trial: TrialRead,
        arg_integration_integers: TrialIndex,
        arg_integration_scalars: TrialRead,
        arg_joint_data_control: TrialRead,
        arg_joint_data_frames: TrialRead,
        arg_joint_data_ids: TrialIndex,
        arg_joint_data_params: TrialRead,
        arg_joint_data_response: TrialRead,
        arg_plane_active: TrialIndex,
        arg_plane_compliance: GMemRead[F32],
        arg_plane_state: TrialRead,
        arg_plane_table: TrialRead,
        arg_plane_tangent_compliance: GMemRead[F32],
        arg_quadrature: TrialRead,
        arg_stats: GMemReadWrite[F32],
    ) -> None:

        assert arg_body_prior is not None
        assert arg_plane_compliance is not None
        assert arg_plane_tangent_compliance is not None
        worlds, bodies = (
            cute.size(arg_body_trial.layout, mode=[0]),
            cute.size(arg_body_trial.layout, mode=[1]),
        )
        joints = cute.size(arg_joint_data_ids.layout, mode=[0])
        n = cute.size(arg_plane_state.layout, mode=[1])
        w = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        R0 = SmemAllocator().allocate_tensor(
            cutlass.Float32, cute.make_ordered_layout((32, 3, 3), order=(2, 1, 0)), 16
        )
        R = SmemAllocator().allocate_tensor(
            cutlass.Float32, cute.make_ordered_layout((32, 3, 3), order=(2, 1, 0)), 16
        )
        terms = SmemAllocator().allocate_tensor(
            cutlass.Float32, cute.make_ordered_layout((256, 3), order=(1, 0)), 16
        )
        control = SmemAllocator().allocate_tensor(
            cutlass.Float32, cute.make_ordered_layout((4,), order=(0,)), 16
        )
        contact_work = SmemAllocator().allocate_tensor(
            cutlass.Float32, cute.make_ordered_layout((64, 3), order=(1, 0)), 16
        )
        omega, v, out, vel = local_arrays(4)
        value = cutlass.Float32(0)
        error = cutlass.Float32(0)
        amount = cutlass.Float32(0)
        attempts = cutlass.Int32(0)
        q = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
        rotation = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
        if tid < bodies:
            for k in cutlass.range_constexpr(4):
                q[k] = (arg_body_trial)[w, tid, k + 3]
            quaternion_matrix(q, rotation)
            for i in cutlass.range_constexpr(3):
                for j in cutlass.range_constexpr(3):
                    R0[tid, i, j] = rotation[i, j]
        value = cutlass.Float32(0)
        if tid < bodies:
            for k in cutlass.range_constexpr(6):
                value -= cutlass.Float32(
                    arg_assembly_rhs.load((tid * 6 + k) * worlds + w)
                ) * cutlass.Float32(
                    arg_assembly_displacement.load((2 * tid + k // 3, k % 3, w))
                )
        terms[tid, 0] = value
        terms[tid, 1] = terms.element_type(0)
        cute.arch.sync_threads()
        sum_terms(terms, tid)
        if tid == 0:
            control[0] = control.element_type(1)
            control[1] = control.element_type(0)
            control[2] = terms[0, 0]
        cute.arch.sync_threads()
        while (
            attempts < 16
            and cutlass.Float32(control[1]) == 0
            and cutlass.Float32(control[2]) < 0
        ):
            amount = cutlass.Float32(control[0])
            # Each body computes its candidate rotation once for all joint lanes.
            if tid < bodies:
                for k in cutlass.range_constexpr(3):
                    omega[k] = cutlass.Float32(
                        arg_assembly_displacement.load((2 * tid + 1, k, w))
                    )
                for j in cutlass.range_constexpr(3):
                    for k in cutlass.range_constexpr(3):
                        v[k] = R0[tid, k, j]
                    rotate_increment(
                        v,
                        omega,
                        cutlass.Float32(amount),
                        out,
                        vel,
                        dtype=cutlass.Float32,
                        difference=True,
                    )
                    for k in cutlass.range_constexpr(3):
                        R[tid, k, j] = out[k]
            cute.arch.sync_threads()
            value = cutlass.Float32(0)
            error = cutlass.Float32(0)
            if tid < bodies:
                # Stable difference, not subtraction of two large energies.
                for k in cutlass.range_constexpr(3):
                    delta = cutlass.Float32(amount) * cutlass.Float32(
                        arg_assembly_displacement.load((2 * tid, k, w))
                    )
                    value += (
                        cutlass.Float32(arg_body_params.load((w, tid, 0)))
                        * delta
                        * (
                            cutlass.Float32((arg_body_trial)[w, tid, k])
                            - cutlass.Float32(arg_body_inertia.load((w, tid, k)))
                            + 0.5 * delta
                        )
                    )
                trace = cutlass.Float32(
                    arg_body_params.load((w, tid, 1))
                    + cutlass.Float32(arg_body_params.load((w, tid, 5)))
                    + cutlass.Float32(arg_body_params.load((w, tid, 9)))
                )
                for i in cutlass.range_constexpr(3):
                    for j in cutlass.range_constexpr(3):
                        for k in cutlass.range_constexpr(3):
                            shape = (0.5 * trace if j == k else 0.0) - cutlass.Float32(
                                arg_body_params.load((w, tid, 1 + 3 * j + k))
                            )
                            value += (
                                R[tid, i, j]
                                * shape
                                * (
                                    R0[tid, i, k]
                                    - cutlass.Float32(
                                        arg_body_inertia.load((w, tid, 3 + 3 * i + k))
                                    )
                                    + 0.5 * R[tid, i, k]
                                )
                            )
                value /= cutlass.Float32(
                    arg_integration_scalars[
                        w, cutlass.Int32(arg_integration_integers[w, Field.dt])
                    ]
                ) * cutlass.Float32(
                    arg_integration_scalars[
                        w, cutlass.Int32(arg_integration_integers[w, Field.dt])
                    ]
                )
            elif tid < bodies + joints:
                j = tid - bodies
                a, b = (
                    cutlass.Int32(arg_joint_data_ids[j, 0]),
                    cutlass.Int32(arg_joint_data_ids[j, 1]),
                )
                ell = cutlass.Float32((arg_joint_data_params)[w, j, 0])
                stiffness = cutlass.Float32((arg_joint_data_params)[w, j, 1])
                change = cute.make_rmem_tensor(cute.make_layout((6,)), cutlass.Float32)
                for k in cutlass.range_constexpr(3):
                    change[k] = cutlass.Float32(amount) * (
                        cutlass.Float32(arg_assembly_displacement.load((2 * b, k, w)))
                        - cutlass.Float32(arg_assembly_displacement.load((2 * a, k, w)))
                    )
                    change[k + 3] = change.element_type(0)
                for side in cutlass.range_constexpr(2):
                    owner = a if side == 0 else b
                    sign = -1.0 if side == 0 else 1.0
                    for k in cutlass.range_constexpr(4):
                        q[k] = cutlass.Float32(
                            (arg_joint_data_frames)[w, j, side, 3 + k]
                        )
                    quaternion_matrix(q, rotation)
                    for i in cutlass.range_constexpr(3):
                        for k in cutlass.range_constexpr(3):
                            change[i] += (
                                sign
                                * R[owner, i, k]
                                * cutlass.Float32(
                                    (arg_joint_data_frames)[w, j, side, k]
                                )
                            )
                            change[i + 3] += (
                                sign * ell * R[owner, i, k] * rotation[k, 2]
                            )
                for k in cutlass.range_constexpr(6):
                    index = k if k < 3 else k + 6
                    value += change[k] * (
                        -cutlass.Float32(arg_joint_data_response[w, j, index])
                        + 0.5 * stiffness * change[k]
                    )
                axes = cute.make_rmem_tensor(
                    cute.make_layout((2, 3, 2)), cutlass.Float32
                )
                axes0 = cute.make_rmem_tensor(
                    cute.make_layout((2, 3, 2)), cutlass.Float32
                )
                for side in cutlass.range_constexpr(2):
                    owner = a if side == 0 else b
                    for k in cutlass.range_constexpr(4):
                        q[k] = (arg_joint_data_frames)[w, j, side, 3 + k]
                    quaternion_matrix(q, rotation)
                    for i in cutlass.range_constexpr(3):
                        for axis in cutlass.range_constexpr(2):
                            initial = cutlass.Float32(0)
                            delta = cutlass.Float32(0)
                            for k in cutlass.range_constexpr(3):
                                initial += R0[owner, i, k] * rotation[k, axis]
                                delta += R[owner, i, k] * rotation[k, axis]
                            axes0[side, i, axis] = initial
                            axes[side, i, axis] = delta
                x0 = cutlass.Float32(0)
                y0 = cutlass.Float32(0)
                x1 = cutlass.Float32(0)
                y1 = cutlass.Float32(0)
                for i in cutlass.range_constexpr(3):
                    x0 += axes0[0, i, 0] * axes0[1, i, 0]
                    y0 += axes0[0, i, 1] * axes0[1, i, 0]
                    x1 += (
                        axes[0, i, 0] * axes0[1, i, 0]
                        + axes0[0, i, 0] * axes[1, i, 0]
                        + axes[0, i, 0] * axes[1, i, 0]
                    )
                    y1 += (
                        axes[0, i, 1] * axes0[1, i, 0]
                        + axes0[0, i, 1] * axes[1, i, 0]
                        + axes[0, i, 1] * axes[1, i, 0]
                    )
                angle_change = cute.math.atan2(
                    y1 * x0 - x1 * y0,
                    x0 * x0 + y0 * y0 + x1 * x0 + y1 * y0,
                )
                x1 += x0
                y1 += y0
                dt = cutlass.Float32(
                    arg_integration_scalars[
                        w, cutlass.Int32(arg_integration_integers[w, Field.dt])
                    ]
                )
                drive_stiffness = (arg_joint_data_control)[w, j, 3] + (
                    arg_joint_data_control
                )[w, j, 4] / dt
                value += angle_change * (
                    -cutlass.Float32(arg_joint_data_response[w, j, 12])
                    + 0.5 * drive_stiffness * angle_change
                )
                if x0 * x0 + y0 * y0 < 1e-10 or x1 * x1 + y1 * y1 < 1e-10:
                    value = cutlass.Float32(float("inf"))
            elif tid < bodies + joints + 3 * n:
                vertex = (tid - bodies - joints) % n
                cohort = (tid - bodies - joints) // n
                contact_work[vertex, cohort] = contact_work.element_type(0)
                if (arg_plane_active)[0, vertex, w] != 0:
                    owner = cutlass.Int32(
                        arg_integration_integers[
                            w,
                            cutlass.Int32(
                                arg_integration_integers[w, Field.vertex_body]
                            )
                            + vertex,
                        ]
                    )
                    normal, local, previous, lever, slip = local_arrays(5)
                    contact_omega = cute.make_rmem_tensor(
                        cute.make_layout((3,)), cutlass.Float32
                    )
                    contact_q = cute.make_rmem_tensor(
                        cute.make_layout((4,)), cutlass.Float32
                    )
                    contact_rotation = cute.make_rmem_tensor(
                        cute.make_layout((3, 3)), cutlass.Float32
                    )
                    point, tangent_velocity = local_arrays(2)
                    for k in cutlass.range_constexpr(3):
                        normal[k] = cutlass.Float32((arg_plane_table)[w, 0, k])
                        local[k] = cutlass.Float32(
                            (arg_plane_state)[0, vertex, 4 + k, w]
                        )
                        contact_omega[k] = cutlass.Float32(
                            arg_assembly_displacement.load((2 * owner + 1, k, w))
                        )
                    for k in cutlass.range_constexpr(4):
                        contact_q[k] = cutlass.Float32(
                            (arg_body_prior)[w, owner, 3 + k]
                        )
                    quaternion_matrix(contact_q, contact_rotation)
                    for i in cutlass.range_constexpr(3):
                        lever[i] = lever.element_type(0)
                        previous[i] = cutlass.Float32((arg_body_prior)[w, owner, i])
                        for k in cutlass.range_constexpr(3):
                            lever[i] += R0[owner, i, k] * local[k]
                            previous[i] += contact_rotation[i, k] * local[k]
                    mu = cutlass.Float32((arg_plane_table)[w, 0, 8])
                    coarse_work = cutlass.Float32(0)
                    fine_work = cutlass.Float32(0)
                    for offset in cutlass.range(4):
                        sample = cohort * 4 + offset
                        t = cutlass.Float32(amount * arg_quadrature[sample, 0])
                        rotate_increment(
                            lever,
                            contact_omega,
                            t,
                            point,
                            tangent_velocity,
                            dtype=cutlass.Float32,
                        )
                        depth = cutlass.Float32(
                            cutlass.Float32(
                                (arg_plane_table)[w, 0, 3]
                                + cutlass.Float32(
                                    arg_integration_scalars[
                                        w,
                                        cutlass.Int32(
                                            arg_integration_integers[
                                                w, Field.collision_thickness
                                            ]
                                        )
                                        + vertex,
                                    ]
                                )
                            )
                        )
                        ns = cutlass.Float32(0)
                        for k in cutlass.range_constexpr(3):
                            point[k] += cutlass.Float32(
                                (arg_body_trial)[w, owner, k]
                            ) + t * cutlass.Float32(
                                arg_assembly_displacement.load((2 * owner, k, w))
                            )
                            tangent_velocity[k] += cutlass.Float32(
                                arg_assembly_displacement.load((2 * owner, k, w))
                            )
                            depth -= normal[k] * point[k]
                            slip[k] = point[k] - previous[k]
                            ns += normal[k] * slip[k]
                        form = cutlass.Int32(
                            arg_integration_integers[w, Field.contact_normal_form]
                        )
                        history_force = cute.make_rmem_tensor(
                            cute.make_layout((3,)), cutlass.Float32
                        )
                        fb_force = cute.make_rmem_tensor(
                            cute.make_layout((3,)), cutlass.Float32
                        )
                        st = cute.make_rmem_tensor(
                            cute.make_layout((2,)), cutlass.Float32
                        )
                        for k in cutlass.range_constexpr(3):
                            history_force[k] = cutlass.Float32(
                                arg_plane_state[0, vertex, k, w]
                            )
                        for j in cutlass.range_constexpr(2):
                            st[j] = cutlass.Float32(
                                arg_plane_tangent_compliance.load((0, vertex, j, w))
                            )
                        projected_force(
                            normal,
                            slip,
                            history_force,
                            depth,
                            mu,
                            fb_force,
                            form,
                            cutlass.Float32(arg_plane_compliance.load((0, vertex, w))),
                            st,
                            None,
                            plane_width(
                                arg_integration_integers.data,
                                w,
                                vertex,
                            ),
                        )
                        frozen = (
                            max(dot(normal, history_force), 0.0)
                            if form < 0
                            else cutlass.Float32(-1.0)
                        )
                        recovered = project_recovered_force(
                            normal, mu, fb_force, frozen
                        )
                        work = 0.0
                        for k in cutlass.range_constexpr(3):
                            work -= (
                                fb_force[k]
                                + (
                                    -cutlass.Float32(arg_plane_table[w, 0, 9])
                                    * ns
                                    * normal[k]
                                    if recovered > 0 and ns < 0
                                    else cutlass.Float32(0)
                                )
                            ) * tangent_velocity[k]
                        if sample < 4:
                            coarse_work += amount * arg_quadrature[sample, 1] * work
                        else:
                            fine_work += amount * arg_quadrature[sample, 1] * work
                    contact_work[vertex, cohort] = coarse_work + fine_work
            cute.arch.sync_threads()
            if tid >= bodies + joints and tid < bodies + joints + n:
                vertex = tid - bodies - joints
                value = contact_work[vertex, 1] + contact_work[vertex, 2]
                error = abs(value - contact_work[vertex, 0])
            terms[tid, 0] = value
            terms[tid, 1] = error
            cute.arch.sync_threads()
            sum_terms(terms, tid)
            if tid == 0:
                if accepts_work(
                    terms[0, 0], cutlass.Float32(control[2]), amount, terms[0, 1]
                ):
                    control[1] = control.element_type(1)
                else:
                    control[0] *= 0.5
            cute.arch.sync_threads()
            attempts += 1
        amount = (
            cutlass.Float32(control[0])
            if cutlass.Float32(control[1]) > 0
            else cutlass.Float32(0)
        )
        if tid < bodies:
            for k in cutlass.range_constexpr(6):
                arg_assembly_displacement.store(
                    arg_assembly_displacement.load((2 * tid + k // 3, k % 3, w))
                    * (cutlass.Float32(amount)),
                    ((2 * tid + k // 3, k % 3, w)),
                )
        if tid == 0:
            arg_stats.store(amount, ((w, 0)))
            arg_stats.store(cutlass.Float32(control[2]), ((w, 1)))
            arg_stats.store(terms[0, 0], ((w, 2)))
            arg_stats.store(terms[0, 1], ((w, 3)))
            arg_stats.store(cutlass.Float32(attempts), ((w, 4)))
            arg_stats.store(cutlass.Float32(arg_stats.load((w, 5))) + 1, ((w, 5)))
            arg_stats.store(
                arg_stats.load((w, 6)) + (cutlass.Float32(amount < 1)), ((w, 6))
            )
            arg_stats.store(
                arg_stats.load((w, 7))
                + (cutlass.Float32(amount == 0 and cutlass.Float32(control[2]) != 0)),
                ((w, 7)),
            )
