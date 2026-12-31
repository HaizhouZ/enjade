"""Field boundary sampling kernel."""

from __future__ import annotations

from cutlass.cute import Float32, Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, U64, CuteStreamLike, CuteTensorLike

from enjade.backend.math.common import dot
from enjade.backend.views.common import local_arrays
from enjade.core.operators.mpm_stencil.common import lattice
from enjade.domains.mpm.mpm_boundary.common import (
    interpolate_boundary,
    section_distance,
)
from enjade.domains.mpm.mpm_boundary.spec import BoundarySpec


@aot_kernel("solver_mpm_assembly_field_boundary")
class FieldBoundaryKernel(CuteKernel[BoundarySpec]):
    @classmethod
    def default_spec(cls) -> BoundarySpec:
        return BoundarySpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="field_boundary",
            tensors=(
                SymbolicTensorSpec("x", "float32", (SymDim("x0"),), 4, "read"),
                SymbolicTensorSpec("radii", "float32", (SymDim("radii0"),), 4, "read"),
                SymbolicTensorSpec(
                    "offsets", "int32", (SymDim("offsets0"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "mapping", "int32", (SymDim("mapping0"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "centers", "float32", (SymDim("centers0"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "section", "float32", (SymDim("section0"),), 4, "read"
                ),
                SymbolicTensorSpec("probes", "uint64", (SymDim("probes0"),), 8, "read"),
                SymbolicTensorSpec(
                    "patches", "float32", (SymDim("patches0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("count", "int32", (SymDim("count0"),), 4, "read"),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        workers: Int32,
        fields: Int32,
        n: Int32,
        h: Float32,
        x: CuteTensorLike,
        radii: CuteTensorLike,
        offsets: CuteTensorLike,
        mapping: CuteTensorLike,
        centers: CuteTensorLike,
        section: CuteTensorLike,
        probes: CuteTensorLike,
        patches: CuteTensorLike,
        count: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        x_view: GMemRead[F32] = GMemRead(x, alignment_bytes=4)
        radii_view: GMemRead[F32] = GMemRead(radii, alignment_bytes=4)
        offsets_view: GMemRead[I32] = GMemRead(offsets, alignment_bytes=4)
        mapping_view: GMemRead[I32] = GMemRead(mapping, alignment_bytes=4)
        centers_view: GMemRead[F32] = GMemRead(centers, alignment_bytes=4)
        section_view: GMemRead[F32] = GMemRead(section, alignment_bytes=4)
        probes_view: GMemRead[U64] = GMemRead(probes, alignment_bytes=8)
        patches_view: GMemReadWrite[F32] = GMemReadWrite(patches, alignment_bytes=4)
        count_view: GMemRead[I32] = GMemRead(count, alignment_bytes=4)
        self.kernel(
            workers,
            fields,
            n,
            h,
            x_view,
            radii_view,
            offsets_view,
            mapping_view,
            centers_view,
            section_view,
            probes_view,
            patches_view,
            count_view,
            cute.size(patches, mode=[0]),
            cute.size(radii, mode=[0]),
            cute.size(section, mode=[0]),
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        workers: Int32,
        fields: Int32,
        n: Int32,
        h: Float32,
        x: GMemRead[F32],
        radii: GMemRead[F32],
        offsets: GMemRead[I32],
        mapping: GMemRead[I32],
        centers: GMemRead[F32],
        section: GMemRead[F32],
        probes: GMemRead[U64],
        patches: GMemReadWrite[F32],
        count: GMemRead[I32],
        patches_extent0: Int32,
        radii_extent0: Int32,
        section_extent0: Int32,
    ) -> None:
        tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        for idx in cutlass.range(
            tid, min(count.load(0), patches_extent0 // 14), workers * 128
        ):
            t = 14 * idx
            i = patches.load(t).bitcast(cutlass.Int32)
            j = patches.load(t + 1).bitcast(cutlass.Int32)
            (impulse,) = local_arrays(1)
            for axis in cutlass.range_constexpr(3):
                impulse[axis] = patches.load(t + 6 + axis)
            if (
                offsets.load(i) != offsets.load(j)
                and patches.load(t + 2) > 0.0
                and (dot(impulse, impulse) == 0.0)
            ):
                best = patches.load(t + 2)
                for side in cutlass.range(2):
                    p, other = (i if side == 0 else j, j if side == 0 else i)
                    (q,) = local_arrays(1)
                    for axis in cutlass.range_constexpr(3):
                        q[axis] = x.load(3 * p + axis)
                    r, normal = local_arrays(2)
                    base, valid = lattice(q, n - 1, h, 0.5, r)
                    key = probes.load(
                        offsets.load(other) // (n * n * n) * radii_extent0 + p
                    )
                    if valid and cutlass.Uint32(key) == ~cutlass.Uint32(other):
                        (info,) = local_arrays(1, (8,))
                        mass, fill = interpolate_boundary(
                            fields,
                            n,
                            h,
                            base,
                            r,
                            offsets.load(other),
                            info,
                            normal,
                            mapping,
                            centers,
                            section,
                            section_extent0,
                        )
                        gap = cutlass.Float32(2.0) * h
                        if info[7] > 0.0 and mass > 0.0:
                            gap = section_distance(q, info, mass, h, normal)
                        elif fill > 0.0:
                            length = cute.math.sqrt(dot(normal, normal))
                            if length > 1e-06:
                                gap = h * (0.5 - fill) / length
                                for k in cutlass.range_constexpr(3):
                                    normal[k] /= length
                        facing = cutlass.Float32(0.0)
                        for k in cutlass.range_constexpr(3):
                            facing += normal[k] * (q[k] - x.load(3 * other + k))
                        if (
                            facing > 0.0
                            and gap < 2.0 * h
                            and (gap - radii.load(p) < best)
                        ):
                            best = max(0.0, gap - radii.load(p))
                            patches.store(best, t + 2)
                            for k in cutlass.range_constexpr(3):
                                patches.store(
                                    -normal[k] if side == 0 else normal[k], t + 3 + k
                                )
