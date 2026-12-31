"""Cosserat rod operator kernels."""

from __future__ import annotations

from cutlass.cute import Boolean, Float64, Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, F64, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.components import AtomicFlags
from enjade.backend.device.spec import Addressable
from enjade.backend.math.common import dot
from enjade.core.operators.rod_pcg.common import section_sum
from enjade.domains.fem.rod_kernels.common import (
    add,
    cross_vec,
    edge,
    expmap,
    frame,
    jinv,
    logmap,
    mag,
    mat,
    mm,
    mv,
    read,
    rod_hypot,
    rotation,
    scale_vec,
    segment,
    strand_id,
    transpose,
    vec,
    write,
    write32,
    write_rotation,
)
from enjade.domains.fem.rod_kernels.spec import AssembleSpec, RetractSpec, ThreadSpec


@aot_kernel("solver_rod_kernels_section_load")
class SectionLoadKernel(CuteKernel[ThreadSpec]):
    @classmethod
    def default_spec(cls) -> ThreadSpec:
        return ThreadSpec(128)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="section_load",
            tensors=(
                SymbolicTensorSpec(
                    "commands", "float64", (SymDim("commands0"),), 8, "read"
                ),
                SymbolicTensorSpec("props", "float64", (SymDim("props0"),), 8, "read"),
                SymbolicTensorSpec("load", "float64", (SymDim("load0"),), 8, "write"),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        commands: CuteTensorLike,
        props: CuteTensorLike,
        load: CuteTensorLike,
        gx: Float64,
        gy: Float64,
        gz: Float64,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        commands_view: GMemRead[F64] = GMemRead(commands, alignment_bytes=8)
        props_view: GMemRead[F64] = GMemRead(props, alignment_bytes=8)
        load_view: GMemWrite[F64] = GMemWrite(load, alignment_bytes=8)
        self.kernel(
            commands_view,
            props_view,
            load_view,
            gx,
            gy,
            gz,
            workers,
            cute.size(load, mode=[0]),
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        commands: GMemRead[F64],
        props: GMemRead[F64],
        load: GMemWrite[F64],
        gx: Float64,
        gy: Float64,
        gz: Float64,
        workers: Int32,
        load_extent0: Int32,
    ) -> None:
        tid = 128 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0]
        for i in cutlass.range(tid, load_extent0 // 6, workers * 128):
            for j in cutlass.range_constexpr(3):
                load.store(
                    commands.load(6 * i + j) + props.load(15 * i) * (gx, gy, gz)[j],
                    6 * i + j,
                )
                load.store(commands.load(6 * i + 3 + j), 6 * i + 3 + j)


@aot_kernel("solver_rod_kernels_caps")
class CapsKernel(CuteKernel[ThreadSpec]):
    @classmethod
    def default_spec(cls) -> ThreadSpec:
        return ThreadSpec(64)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="caps",
            tensors=(
                SymbolicTensorSpec("cap", "float32", (SymDim("cap0"),), 4, "readwrite"),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(64, 1, 1))

    @cute.jit
    def launch(
        self,
        cap: CuteTensorLike,
        offset: Int32,
        n: Int32,
        k: Int32,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        cap_view: GMemReadWrite[F32] = GMemReadWrite(cap, alignment_bytes=4)
        self.kernel(cap_view, offset, n, k, workers).launch(
            grid=(workers, 1, 1), block=(64, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self, cap: GMemReadWrite[F32], offset: Int32, n: Int32, k: Int32, workers: Int32
    ) -> None:
        tid = 64 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0]
        for i in cutlass.range(tid, n, 64 * workers):
            bound = cutlass.Float32(1)
            for j in cutlass.range(k):
                bound = min(bound, cap.load(offset + i * k + j))
            for j in cutlass.range(k):
                cap.store(bound, offset + i * k + j)


@aot_kernel("solver_rod_kernels_rows")
class RowsKernel(CuteKernel[ThreadSpec]):
    @classmethod
    def default_spec(cls) -> ThreadSpec:
        return ThreadSpec(64)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="rows",
            tensors=(
                SymbolicTensorSpec("count", "int32", (SymDim("count0"),), 4, "read"),
                SymbolicTensorSpec(
                    "columns", "int32", (SymDim("columns0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "values", "float64", (SymDim("values0"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "packed", "float32", (SymDim("packed0"),), 4, "readwrite"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(64, 1, 1))

    @cute.jit
    def launch(
        self,
        count: CuteTensorLike,
        columns: CuteTensorLike,
        values: CuteTensorLike,
        packed: CuteTensorLike,
        cols: Int32,
        stride: Int32,
        offset: Int32,
        n: Int32,
        k: Int32,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        count_view: GMemRead[I32] = GMemRead(count, alignment_bytes=4)
        columns_view: GMemReadWrite[I32] = GMemReadWrite(columns, alignment_bytes=4)
        values_view: GMemReadWrite[F64] = GMemReadWrite(values, alignment_bytes=8)
        packed_view: GMemReadWrite[F32] = GMemReadWrite(packed, alignment_bytes=4)
        self.kernel(
            count_view,
            columns_view,
            values_view,
            packed_view,
            cols,
            stride,
            offset,
            n,
            k,
            workers,
        ).launch(grid=(workers, 1, 1), block=(64, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        count: GMemRead[I32],
        columns: GMemReadWrite[I32],
        values: GMemReadWrite[F64],
        packed: GMemReadWrite[F32],
        cols: Int32,
        stride: Int32,
        offset: Int32,
        n: Int32,
        k: Int32,
        workers: Int32,
    ) -> None:
        tid = 64 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0]
        for i in cutlass.range(tid, n, 64 * workers):
            base = cols + 9 + stride * (offset + i * k)
            total = cutlass.Float32(0)
            for j in cutlass.range(k):
                total += packed.load(base + stride * j)
                packed.store(cutlass.Float32(0), base + stride * j)
            packed.store(total, base)
        rows = count.load(0)
        first, last = (stride * offset, stride * (offset + n * k))
        for r in cutlass.range(tid, rows, 64 * workers):
            a, b = (columns.load(2 * r), columns.load(2 * r + 1))
            if a < 0 and b == a - 7:
                base = ~a
                for j in cutlass.range(14):
                    c = columns.load(base + j)
                    if c >= first and c < last and (values.load(j * rows + r) != 0):
                        c -= (c - first) % (stride * k)
                        columns.store(c, base + j)
                        l = cutlass.Int32(0)
                        while l < j:
                            if columns.load(base + l) == c:
                                values.store(
                                    values.load(l * rows + r)
                                    + values.load(j * rows + r),
                                    l * rows + r,
                                )
                                values.store(cutlass.Float64(0), j * rows + r)
                                l = j
                            l += 1
            else:
                if a >= first and a < last:
                    a -= (a - first) % (stride * k)
                    columns.store(a, 2 * r)
                if b >= first and b < last:
                    b -= (b - first) % (stride * k)
                    columns.store(b, 2 * r + 1)
                if a == b and a >= first and (a < last):
                    values.store(values.load(r) + values.load(7 * rows + r), r)
                    values.store(cutlass.Float64(0), 7 * rows + r)


@aot_kernel("solver_rod_kernels_pair_rows")
class PairRowsKernel(CuteKernel[ThreadSpec]):
    @classmethod
    def default_spec(cls) -> ThreadSpec:
        return ThreadSpec(64)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="pair_rows",
            tensors=(
                SymbolicTensorSpec("count", "int32", (SymDim("count0"),), 4, "read"),
                SymbolicTensorSpec(
                    "columns", "int32", (SymDim("columns0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "coeffs", "float32", (SymDim("coeffs0"),), 4, "readwrite"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(64, 1, 1))

    @cute.jit
    def launch(
        self,
        count: CuteTensorLike,
        columns: CuteTensorLike,
        coeffs: CuteTensorLike,
        offset: Int32,
        n: Int32,
        k: Int32,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        count_view: GMemRead[I32] = GMemRead(count, alignment_bytes=4)
        columns_view: GMemReadWrite[I32] = GMemReadWrite(columns, alignment_bytes=4)
        coeffs_view: GMemReadWrite[F32] = GMemReadWrite(coeffs, alignment_bytes=4)
        self.kernel(
            count_view, columns_view, coeffs_view, offset, n, k, workers
        ).launch(grid=(workers, 1, 1), block=(64, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        count: GMemRead[I32],
        columns: GMemReadWrite[I32],
        coeffs: GMemReadWrite[F32],
        offset: Int32,
        n: Int32,
        k: Int32,
        workers: Int32,
    ) -> None:
        "Fold both signed pair endpoints onto the section before LP normalization."
        tid = 64 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0]
        for r in cutlass.range(tid, count.load(0), 64 * workers):
            for h in cutlass.range_constexpr(2):
                j = 2 * r + h
                c = columns.load(j)
                if offset <= c < offset + n * k:
                    columns.store(c - (c - offset) % k, j)
            if columns.load(2 * r) == columns.load(2 * r + 1):
                coeffs.store(coeffs.load(2 * r) + coeffs.load(2 * r + 1), 2 * r)
                coeffs.store(cutlass.Float32(0), 2 * r + 1)


@aot_kernel("solver_rod_kernels_accept")
class AcceptKernel(CuteKernel[ThreadSpec]):
    @classmethod
    def default_spec(cls) -> ThreadSpec:
        return ThreadSpec(64)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="accept",
            tensors=(
                SymbolicTensorSpec(
                    "unit", "float32", (SymDim("unit0"),), 4, "readwrite"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(64, 1, 1))

    @cute.jit
    def launch(
        self,
        unit: CuteTensorLike,
        stride: Int32,
        offset: Int32,
        n: Int32,
        k: Int32,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        unit_view: GMemReadWrite[F32] = GMemReadWrite(unit, alignment_bytes=4)
        self.kernel(unit_view, stride, offset, n, k, workers).launch(
            grid=(workers, 1, 1), block=(64, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        unit: GMemReadWrite[F32],
        stride: Int32,
        offset: Int32,
        n: Int32,
        k: Int32,
        workers: Int32,
    ) -> None:
        tid = 64 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0]
        for i in cutlass.range(tid, n, 64 * workers):
            for j in cutlass.range(1, k):
                unit.store(
                    unit.load(stride * (offset + i * k)), stride * (offset + i * k + j)
                )


@aot_kernel("solver_rod_kernels_tube")
class TubeKernel(CuteKernel[ThreadSpec]):
    @classmethod
    def default_spec(cls) -> ThreadSpec:
        return ThreadSpec(128)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="tube",
            tensors=(
                SymbolicTensorSpec(
                    "limits", "float64", (SymDim("limits0"),), 8, "read"
                ),
                SymbolicTensorSpec("props", "float64", (SymDim("props0"),), 8, "read"),
                SymbolicTensorSpec("basis", "float64", (SymDim("basis0"),), 8, "read"),
                SymbolicTensorSpec("ring", "float64", (SymDim("ring0"),), 8, "write"),
                SymbolicTensorSpec("faces", "int32", (SymDim("faces0"),), 4, "write"),
                SymbolicTensorSpec(
                    "masses", "float32", (SymDim("masses0"),), 4, "write"
                ),
                SymbolicTensorSpec("flags", "int32", (SymDim("flags0"),), 4, "write"),
                SymbolicTensorSpec(
                    "thickness", "float32", (SymDim("thickness0"),), 4, "write"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        limits: CuteTensorLike,
        props: CuteTensorLike,
        basis: CuteTensorLike,
        ring: CuteTensorLike,
        faces: CuteTensorLike,
        masses: CuteTensorLike,
        flags: CuteTensorLike,
        thickness: CuteTensorLike,
        k: Int32,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        limits_view: GMemRead[F64] = GMemRead(limits, alignment_bytes=8)
        props_view: GMemRead[F64] = GMemRead(props, alignment_bytes=8)
        basis_view: GMemRead[F64] = GMemRead(basis, alignment_bytes=8)
        ring_view: GMemWrite[F64] = GMemWrite(ring, alignment_bytes=8)
        faces_view: GMemWrite[I32] = GMemWrite(faces, alignment_bytes=4)
        masses_view: GMemWrite[F32] = GMemWrite(masses, alignment_bytes=4)
        flags_view: GMemWrite[I32] = GMemWrite(flags, alignment_bytes=4)
        thickness_view: GMemWrite[F32] = GMemWrite(thickness, alignment_bytes=4)
        self.kernel(
            limits_view,
            props_view,
            basis_view,
            ring_view,
            faces_view,
            masses_view,
            flags_view,
            thickness_view,
            k,
            workers,
            cute.size(masses, mode=[0]),
            cute.size(limits, mode=[0]),
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        limits: GMemRead[F64],
        props: GMemRead[F64],
        basis: GMemRead[F64],
        ring: GMemWrite[F64],
        faces: GMemWrite[I32],
        masses: GMemWrite[F32],
        flags: GMemWrite[I32],
        thickness: GMemWrite[F32],
        k: Int32,
        workers: Int32,
        masses_extent0: Int32,
        limits_extent0: Int32,
    ) -> None:
        "Generate the initial closed contact tubes."
        tid = 128 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0]
        for v in cutlass.range(tid, masses_extent0, workers * 128):
            i, j = (v // k, v % k)
            s = strand_id(limits, i, limits_extent0)
            start, end = (
                cutlass.Int32(limits.load(3 * s)) * k,
                (cutlass.Int32(limits.load(3 * s + 1)) - 1) * k,
            )
            radius = limits.load(3 * s + 2)
            for axis in cutlass.range_constexpr(3):
                ring.store(0.98 * radius * basis.load(3 * j + axis), 3 * v + axis)
            masses.store(cutlass.Float32(props.load(15 * i) / cutlass.Float64(k)), v)
            flags.store(cutlass.Int32(props.load(15 * i + 5) == 0.0), v)
            thickness.store(cutlass.Float32(0.02 * radius), v)
            row = 6 * (v - 2 * s)
            if v < end:
                b = i * k + (j + 1) % k
                faces.store(v, row)
                faces.store(b, row + 1)
                faces.store(b + k, row + 2)
                faces.store(v, row + 3)
                faces.store(b + k, row + 4)
                faces.store(v + k, row + 5)
            elif j < k - 2:
                faces.store(start, row)
                faces.store(start + j + 2, row + 1)
                faces.store(start + j + 1, row + 2)
                faces.store(end, row + 3)
                faces.store(end + j + 1, row + 4)
                faces.store(end + j + 2, row + 5)


@aot_kernel("solver_rod_kernels_predict")
class PredictKernel(CuteKernel[ThreadSpec]):
    @classmethod
    def default_spec(cls) -> ThreadSpec:
        return ThreadSpec(128)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="predict",
            tensors=(
                SymbolicTensorSpec("props", "float64", (SymDim("props0"),), 8, "read"),
                SymbolicTensorSpec("nodes", "float64", (SymDim("nodes0"),), 8, "read"),
                SymbolicTensorSpec("load", "float64", (SymDim("load0"),), 8, "read"),
                SymbolicTensorSpec("ring", "float64", (SymDim("ring0"),), 8, "read"),
                SymbolicTensorSpec("q", "float32", (SymDim("q0"),), 4, "read"),
                SymbolicTensorSpec(
                    "velocity", "float32", (SymDim("velocity0"),), 4, "write"
                ),
                SymbolicTensorSpec(
                    "gravity", "float32", (SymDim("gravity0"),), 4, "read"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        props: CuteTensorLike,
        nodes: CuteTensorLike,
        load: CuteTensorLike,
        ring: CuteTensorLike,
        q: CuteTensorLike,
        velocity: CuteTensorLike,
        gravity: CuteTensorLike,
        dt: Float64,
        n: Int32,
        k: Int32,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        props_view: GMemRead[F64] = GMemRead(props, alignment_bytes=8)
        nodes_view: GMemRead[F64] = GMemRead(nodes, alignment_bytes=8)
        load_view: GMemRead[F64] = GMemRead(load, alignment_bytes=8)
        ring_view: GMemRead[F64] = GMemRead(ring, alignment_bytes=8)
        q_view: GMemRead[F32] = GMemRead(q, alignment_bytes=4)
        velocity_view: GMemWrite[F32] = GMemWrite(velocity, alignment_bytes=4)
        gravity_view: GMemRead[F32] = GMemRead(gravity, alignment_bytes=4)
        self.kernel(
            props_view,
            nodes_view,
            load_view,
            ring_view,
            q_view,
            velocity_view,
            gravity_view,
            dt,
            n,
            k,
            workers,
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        props: GMemRead[F64],
        nodes: GMemRead[F64],
        load: GMemRead[F64],
        ring: GMemRead[F64],
        q: GMemRead[F32],
        velocity: GMemWrite[F32],
        gravity: GMemRead[F32],
        dt: Float64,
        n: Int32,
        k: Int32,
        workers: Int32,
    ) -> None:
        tid = 128 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0]
        for i in cutlass.range(tid, n * k, 128 * workers):
            a = i // k
            pos = read(nodes, 18 * a)
            rot = rotation(nodes, 18 * a + 3)
            if props.load(15 * a + 5) == 0:
                pos = add(
                    add(pos, scale_vec(read(nodes, 18 * a + 12), dt)),
                    scale_vec(read(load, 6 * a), dt * dt / props.load(15 * a)),
                )
                rot = mm(expmap(scale_vec(read(nodes, 18 * a + 15), dt)), rot)
            marker = add(pos, mv(rot, read(ring, 3 * i)))
            v = scale_vec(add(marker, read(q, 3 * i), -1), cutlass.Float64(1) / dt)
            write32(velocity, 3 * i, add(v, scale_vec(read(gravity, 0), dt), -1))


@aot_kernel("solver_rod_kernels_retract")
@variants(RetractSpec(False), RetractSpec(True))
class RetractKernel(CuteKernel[RetractSpec]):
    @classmethod
    def default_spec(cls) -> RetractSpec:
        return RetractSpec(False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="retract",
            tensors=(
                SymbolicTensorSpec("props", "float64", (SymDim("props0"),), 8, "read"),
                SymbolicTensorSpec(
                    "trial", "float64", (SymDim("trial0"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "work",
                    "float32" if self.spec.mixed else "float64",
                    (SymDim("work0"),),
                    8,
                    "read",
                ),
                SymbolicTensorSpec("status", "int32", (SymDim("status0"),), 4, "write"),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(64, 1, 1))

    @cute.jit
    def launch(
        self,
        props: CuteTensorLike,
        trial: CuteTensorLike,
        work: CuteTensorLike,
        n: Int32,
        workers: Int32,
        status: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        props_view: GMemRead[F64] = GMemRead(props, alignment_bytes=8)
        trial_view: GMemReadWrite[F64] = GMemReadWrite(trial, alignment_bytes=8)
        work_view: GMemRead[F32 | F64] = GMemRead(work, alignment_bytes=4)
        status_view: GMemWrite[I32] = GMemWrite(
            AtomicFlags(self.spec, status.iterator), alignment_bytes=4
        )
        self.kernel(props_view, trial_view, work_view, n, workers, status_view).launch(
            grid=(workers, 1, 1), block=(64, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        props: GMemRead[F64],
        trial: GMemReadWrite[F64],
        work: GMemRead[F32 | F64],
        n: Int32,
        workers: Int32,
        status: GMemWrite[I32],
    ) -> None:
        tid = 64 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0]
        for i in cutlass.range(tid, n, 64 * workers):
            if props.load(15 * i + 5) == 0:
                dx, dw = (vec(), vec())
                for j in cutlass.range_constexpr(3):
                    dx[j] = cutlass.Float64(work.load(114 * i + 19 * j + 12))
                    dw[j] = cutlass.Float64(work.load(114 * i + 19 * (j + 3) + 12))
                scale = cutlass.Float64(0.5) / max(cutlass.Float64(0.5), mag(dw))
                pos = add(read(trial, 18 * i), scale_vec(dx, scale))
                rot = mm(expmap(scale_vec(dw, scale)), rotation(trial, 18 * i + 3))
                write(trial, 18 * i, pos)
                write_rotation(trial, 18 * i + 3, rot)
                if not cute.math.isfinite(dot(pos, pos) + dot(dw, dw)):
                    status.store(cutlass.Int32(4), 0)


@aot_kernel("solver_rod_kernels_fit")
class FitKernel(CuteKernel[ThreadSpec]):
    @classmethod
    def default_spec(cls) -> ThreadSpec:
        return ThreadSpec(64)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="fit",
            tensors=(
                SymbolicTensorSpec("props", "float64", (SymDim("props0"),), 8, "read"),
                SymbolicTensorSpec("trial", "float64", (SymDim("trial0"),), 8, "write"),
                SymbolicTensorSpec("ring", "float64", (SymDim("ring0"),), 8, "read"),
                SymbolicTensorSpec("q", "float32", (SymDim("q0"),), 4, "read"),
                SymbolicTensorSpec("status", "int32", (SymDim("status0"),), 4, "write"),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(64, 1, 1))

    @cute.jit
    def launch(
        self,
        props: CuteTensorLike,
        trial: CuteTensorLike,
        ring: CuteTensorLike,
        q: CuteTensorLike,
        n: Int32,
        k: Int32,
        workers: Int32,
        status: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        props_view: GMemRead[F64] = GMemRead(props, alignment_bytes=8)
        trial_view: GMemWrite[F64] = GMemWrite(trial, alignment_bytes=8)
        ring_view: GMemRead[F64] = GMemRead(ring, alignment_bytes=8)
        q_view: GMemRead[F32] = GMemRead(q, alignment_bytes=4)
        status_view: GMemWrite[I32] = GMemWrite(
            AtomicFlags(self.spec, status.iterator), alignment_bytes=4
        )
        self.kernel(
            props_view, trial_view, ring_view, q_view, n, k, workers, status_view
        ).launch(grid=(workers, 1, 1), block=(64, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        props: GMemRead[F64],
        trial: GMemWrite[F64],
        ring: GMemRead[F64],
        q: GMemRead[F32],
        n: Int32,
        k: Int32,
        workers: Int32,
        status: GMemWrite[I32],
    ) -> None:
        tid = 64 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0]
        for i in cutlass.range(tid, n, 64 * workers):
            if props.load(15 * i + 5) == 0:
                center, rot = frame(i, k, ring, q, q, 0, status, False)
                write(trial, 18 * i, center)
                write_rotation(trial, 18 * i + 3, rot)


@aot_kernel("solver_rod_kernels_commit")
class CommitKernel(CuteKernel[ThreadSpec]):
    @classmethod
    def default_spec(cls) -> ThreadSpec:
        return ThreadSpec(64)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="commit",
            tensors=(
                SymbolicTensorSpec("props", "float64", (SymDim("props0"),), 8, "read"),
                SymbolicTensorSpec(
                    "nodes", "float64", (SymDim("nodes0"),), 8, "readwrite"
                ),
                SymbolicTensorSpec("trial", "float64", (SymDim("trial0"),), 8, "read"),
                SymbolicTensorSpec(
                    "rest", "float64", (SymDim("rest0"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "contact", "int32", (SymDim("contact0"),), 4, "read"
                ),
                SymbolicTensorSpec("status", "int32", (SymDim("status0"),), 4, "write"),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(64, 1, 1))

    @cute.jit
    def launch(
        self,
        props: CuteTensorLike,
        nodes: CuteTensorLike,
        trial: CuteTensorLike,
        rest: CuteTensorLike,
        contact: CuteTensorLike,
        coupled: Boolean,
        dt: Float64,
        n: Int32,
        workers: Int32,
        status: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        props_view: GMemRead[F64] = GMemRead(props, alignment_bytes=8)
        nodes_view: GMemReadWrite[F64] = GMemReadWrite(nodes, alignment_bytes=8)
        trial_view: GMemRead[F64] = GMemRead(trial, alignment_bytes=8)
        rest_view: GMemReadWrite[F64] = GMemReadWrite(rest, alignment_bytes=8)
        contact_view: GMemRead[I32] = GMemRead(contact, alignment_bytes=4)
        status_view: GMemWrite[I32] = GMemWrite(
            AtomicFlags(self.spec, status.iterator), alignment_bytes=4
        )
        self.kernel(
            props_view,
            nodes_view,
            trial_view,
            rest_view,
            contact_view,
            coupled,
            dt,
            n,
            workers,
            status_view,
        ).launch(grid=(workers, 1, 1), block=(64, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        props: GMemRead[F64],
        nodes: GMemReadWrite[F64],
        trial: GMemRead[F64],
        rest: GMemReadWrite[F64],
        contact: GMemRead[I32],
        coupled: Boolean,
        dt: Float64,
        n: Int32,
        workers: Int32,
        status: GMemWrite[I32],
    ) -> None:
        tid = 64 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0]
        for i in cutlass.range(tid, n, 64 * workers):
            accepted = cutlass.Boolean(True)
            if coupled:
                accepted = contact.load(2) == 0
            if accepted:
                dx = add(read(trial, 18 * i), read(nodes, 18 * i), -1)
                dw = logmap(
                    mm(
                        rotation(trial, 18 * i + 3),
                        transpose(rotation(nodes, 18 * i + 3)),
                    ),
                    status,
                )
                for j in cutlass.range_constexpr(12):
                    nodes.store(trial.load(18 * i + j), 18 * i + j)
                write(nodes, 18 * i + 12, scale_vec(dx, cutlass.Float64(1) / dt))
                write(nodes, 18 * i + 15, scale_vec(dw, cutlass.Float64(1) / dt))
                length = props.load(15 * i + 4)
                if length > 0:
                    _, v, u, mid = segment(trial, i, status)
                    shear = scale_vec(mv(mid, v), cutlass.Float64(1) / length)
                    bend = scale_vec(u, cutlass.Float64(1) / length)
                    limit = read(props, 15 * i + 12)
                    z = shear[2] - rest.load(6 * i + 2)
                    if limit[0] > 0:
                        rest.store(
                            rest.load(6 * i + 2)
                            + (z - min(limit[0], max(-limit[0], z))),
                            6 * i + 2,
                        )
                    b = add(bend, read(rest, 6 * i + 3), -1)
                    norm = rod_hypot(b[0], b[1])
                    if limit[1] > 0 and norm > limit[1]:
                        for j in cutlass.range_constexpr(2):
                            rest.store(
                                rest.load(6 * i + 3 + j)
                                + b[j] * (1.0 - limit[1] / norm),
                                6 * i + 3 + j,
                            )
                    if limit[2] > 0:
                        rest.store(
                            rest.load(6 * i + 5)
                            + (b[2] - min(limit[2], max(-limit[2], b[2]))),
                            6 * i + 5,
                        )


@aot_kernel("solver_rod_kernels_latch")
class LatchKernel(CuteKernel[ThreadSpec]):
    @classmethod
    def default_spec(cls) -> ThreadSpec:
        return ThreadSpec(1)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="latch",
            tensors=(
                SymbolicTensorSpec("status", "int32", (SymDim("status0"),), 4, "read"),
                SymbolicTensorSpec(
                    "contact", "int32", (SymDim("contact0"),), 4, "write"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(1, 1, 1))

    @cute.jit
    def launch(
        self,
        status: CuteTensorLike,
        workers: Int32,
        contact: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        status_view: GMemRead[I32] = GMemRead(status, alignment_bytes=4)
        contact_view: GMemWrite[I32] = GMemWrite(
            AtomicFlags(self.spec, contact.iterator), alignment_bytes=4
        )
        self.kernel(status_view, workers, contact_view).launch(
            grid=(workers, 1, 1), block=(1, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self, status: GMemRead[I32], workers: Int32, contact: GMemWrite[I32]
    ) -> None:
        if status.load(0) != 0:
            contact.store(cutlass.Int32(128), 2)


@aot_kernel("solver_rod_kernels_motion")
class MotionKernel(CuteKernel[ThreadSpec]):
    @classmethod
    def default_spec(cls) -> ThreadSpec:
        return ThreadSpec(64)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="motion",
            tensors=(
                SymbolicTensorSpec("ring", "float64", (SymDim("ring0"),), 8, "read"),
                SymbolicTensorSpec(
                    "anchor", "float32", (SymDim("anchor0"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "delta", "float32", (SymDim("delta0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("status", "int32", (SymDim("status0"),), 4, "write"),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(64, 1, 1))

    @cute.jit
    def launch(
        self,
        ring: CuteTensorLike,
        anchor: CuteTensorLike,
        delta: CuteTensorLike,
        offset: Int32,
        n: Int32,
        k: Int32,
        workers: Int32,
        status: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        ring_view: GMemRead[F64] = GMemRead(ring, alignment_bytes=8)
        anchor_view: GMemRead[F32] = GMemRead(anchor, alignment_bytes=4)
        delta_view: GMemReadWrite[F32] = GMemReadWrite(delta, alignment_bytes=4)
        status_view: GMemWrite[I32] = GMemWrite(
            AtomicFlags(self.spec, status.iterator), alignment_bytes=4
        )
        self.kernel(
            ring_view, anchor_view, delta_view, offset, n, k, workers, status_view
        ).launch(grid=(workers, 1, 1), block=(64, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        ring: GMemRead[F64],
        anchor: GMemRead[F32],
        delta: GMemReadWrite[F32],
        offset: Int32,
        n: Int32,
        k: Int32,
        workers: Int32,
        status: GMemWrite[I32],
    ) -> None:
        tid = 64 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0]
        for i in cutlass.range(tid, n, 64 * workers):
            center, rot = frame(i, k, ring, anchor, delta, offset, status, True)
            for j in cutlass.range(i * k, (i + 1) * k):
                xyz = 3 * (offset + j)
                p = add(center, mv(rot, read(ring, 3 * j)))
                write32(delta, xyz, add(p, read(anchor, xyz), -1))


@aot_kernel("solver_rod_kernels_feedback")
class FeedbackKernel(CuteKernel[ThreadSpec]):
    @classmethod
    def default_spec(cls) -> ThreadSpec:
        return ThreadSpec(128)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="feedback",
            tensors=(
                SymbolicTensorSpec("force", "float32", (SymDim("force0"),), 4, "read"),
                SymbolicTensorSpec(
                    "nodes", "float64", (SymDim("nodes0"),), 8, "readwrite"
                ),
                SymbolicTensorSpec("q", "float32", (SymDim("q0"),), 4, "read"),
                SymbolicTensorSpec("props", "float64", (SymDim("props0"),), 8, "read"),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        force: CuteTensorLike,
        nodes: CuteTensorLike,
        q: CuteTensorLike,
        props: CuteTensorLike,
        n: Int32,
        k: Int32,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        force_view: GMemRead[F32] = GMemRead(force, alignment_bytes=4)
        nodes_view: GMemReadWrite[F64] = GMemReadWrite(nodes, alignment_bytes=8)
        q_view: GMemRead[F32] = GMemRead(q, alignment_bytes=4)
        props_view: GMemRead[F64] = GMemRead(props, alignment_bytes=8)
        self.kernel(force_view, nodes_view, q_view, props_view, n, k, workers).launch(
            grid=(workers, 1, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        force: GMemRead[F32],
        nodes: GMemReadWrite[F64],
        q: GMemRead[F32],
        props: GMemRead[F64],
        n: Int32,
        k: Int32,
        workers: Int32,
    ) -> None:
        tid = 128 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0]
        for i in cutlass.range(tid, n, 128 * workers):
            if props.load(15 * i + 5) == 0:
                impulse, torque = (vec(), vec())
                for a in cutlass.range(i * k, (i + 1) * k):
                    f = read(force, 3 * a)
                    t = cross_vec(add(read(q, 3 * a), read(nodes, 18 * i), -1), f)
                    for j in cutlass.range_constexpr(3):
                        impulse[j] += f[j]
                        torque[j] += t[j]
                rot = rotation(nodes, 18 * i + 3)
                angular = mv(transpose(rot), torque)
                for j in cutlass.range_constexpr(3):
                    angular[j] /= props.load(15 * i + 1 + j)
                    nodes.store(
                        nodes.load(18 * i + 12 + j)
                        + impulse[j] * (cutlass.Float64(1) / props.load(15 * i)),
                        18 * i + 12 + j,
                    )
                write(
                    nodes, 18 * i + 15, add(read(nodes, 18 * i + 15), mv(rot, angular))
                )


@aot_kernel("solver_rod_kernels_assemble")
@variants(AssembleSpec(False), AssembleSpec(True))
class AssembleKernel(CuteKernel[AssembleSpec]):
    @classmethod
    def default_spec(cls) -> AssembleSpec:
        return AssembleSpec(False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="assemble",
            tensors=(
                SymbolicTensorSpec(
                    "matrix", "float64", (SymDim("matrix0"),), 8, "write"
                ),
                SymbolicTensorSpec("props", "float64", (SymDim("props0"),), 8, "read"),
                SymbolicTensorSpec("nodes", "float64", (SymDim("nodes0"),), 8, "read"),
                SymbolicTensorSpec("trial", "float64", (SymDim("trial0"),), 8, "read"),
                SymbolicTensorSpec("rest", "float64", (SymDim("rest0"),), 8, "read"),
                SymbolicTensorSpec("load", "float64", (SymDim("load0"),), 8, "read"),
                SymbolicTensorSpec(
                    "ring",
                    "float64",
                    (SymDim("ring0"),),
                    8,
                    "read",
                    optional=True,
                    enabled=self.spec.coupled,
                ),
                SymbolicTensorSpec(
                    "lever",
                    "float64",
                    (SymDim("lever0"),),
                    8,
                    "write",
                    optional=True,
                    enabled=self.spec.coupled,
                ),
                SymbolicTensorSpec(
                    "q",
                    "float32",
                    (SymDim("q0"),),
                    4,
                    "read",
                    optional=True,
                    enabled=self.spec.coupled,
                ),
                SymbolicTensorSpec(
                    "target",
                    "float32",
                    (SymDim("target0"),),
                    4,
                    "read",
                    optional=True,
                    enabled=self.spec.coupled,
                ),
                SymbolicTensorSpec(
                    "force",
                    "float32",
                    (SymDim("force0"),),
                    4,
                    "read",
                    optional=True,
                    enabled=self.spec.coupled,
                ),
                SymbolicTensorSpec(
                    "layout",
                    "int32",
                    (SymDim("layout0"),),
                    4,
                    "read",
                    optional=True,
                    enabled=self.spec.coupled,
                ),
                SymbolicTensorSpec("status", "int32", (SymDim("status0"),), 4, "write"),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(64, 1, 1))

    @cute.jit
    def launch(
        self,
        matrix: CuteTensorLike,
        props: CuteTensorLike,
        nodes: CuteTensorLike,
        trial: CuteTensorLike,
        rest: CuteTensorLike,
        load: CuteTensorLike,
        ring: CuteTensorLike | None,
        lever: CuteTensorLike | None,
        q: CuteTensorLike | None,
        target: CuteTensorLike | None,
        force: CuteTensorLike | None,
        layout: CuteTensorLike | None,
        grid: Boolean,
        dt: Float64,
        n: Int32,
        k: Int32,
        workers: Int32,
        status: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        matrix_view: GMemWrite[F64] = GMemWrite(matrix, alignment_bytes=8)
        props_view: GMemRead[F64] = GMemRead(props, alignment_bytes=8)
        nodes_view: GMemRead[F64] = GMemRead(nodes, alignment_bytes=8)
        trial_view: GMemRead[F64] = GMemRead(trial, alignment_bytes=8)
        rest_view: GMemRead[F64] = GMemRead(rest, alignment_bytes=8)
        load_view: GMemRead[F64] = GMemRead(load, alignment_bytes=8)
        ring_view: GMemRead[F64] | None = (
            GMemRead(ring, alignment_bytes=8) if ring is not None else None
        )
        lever_view: GMemWrite[F64] | None = (
            GMemWrite(lever, alignment_bytes=8) if lever is not None else None
        )
        q_view: GMemRead[F32] | None = (
            GMemRead(q, alignment_bytes=4) if q is not None else None
        )
        target_view: GMemRead[F32] | None = (
            GMemRead(target, alignment_bytes=4) if target is not None else None
        )
        force_view: GMemRead[F32] | None = (
            GMemRead(force, alignment_bytes=4) if force is not None else None
        )
        layout_view: GMemRead[I32] | None = (
            GMemRead(layout, alignment_bytes=4) if layout is not None else None
        )
        status_view: GMemWrite[I32] = GMemWrite(
            AtomicFlags(self.spec, status.iterator), alignment_bytes=4
        )
        if cutlass.const_expr(self.spec.coupled):
            assert (
                ring_view is not None
                and lever_view is not None
                and q_view is not None
                and target_view is not None
                and force_view is not None
                and layout_view is not None
            )
            self.kernel_coupled(
                matrix_view,
                props_view,
                nodes_view,
                trial_view,
                rest_view,
                load_view,
                ring_view,
                lever_view,
                q_view,
                target_view,
                force_view,
                layout_view,
                grid,
                dt,
                n,
                k,
                workers,
                status_view,
            ).launch(grid=(workers, 1, 1), block=(64, 1, 1), stream=stream)
        else:
            self.kernel(
                matrix_view,
                props_view,
                nodes_view,
                trial_view,
                rest_view,
                load_view,
                grid,
                dt,
                n,
                k,
                workers,
                status_view,
            ).launch(grid=(workers, 1, 1), block=(64, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        matrix: GMemWrite[F64],
        props: GMemRead[F64],
        nodes: GMemRead[F64],
        trial: GMemRead[F64],
        rest: GMemRead[F64],
        load: GMemRead[F64],
        grid: Boolean,
        dt: Float64,
        n: Int32,
        k: Int32,
        workers: Int32,
        status: GMemWrite[I32],
    ) -> None:
        lane = cute.arch.thread_idx()[0] % 32
        for i in cutlass.range(
            2 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0] // 32,
            n,
            2 * workers,
        ):
            col = cute.make_rmem_tensor(cute.make_layout((6,)), cutlass.Float64)
            col.fill(0)
            pin = props.load(15 * i + 5) != 0
            y = rotation(trial, 18 * i + 3)
            if pin:
                for j in cutlass.range_constexpr(6):
                    col[j] = cutlass.Float64(cutlass.Int32(lane == j))
            else:
                m = props.load(15 * i) / (dt * dt)
                r = rotation(nodes, 18 * i + 3)
                inertia = read(props, 15 * i + 1)
                weighted = mat()
                for j in cutlass.range_constexpr(3):
                    for c in cutlass.range_constexpr(3):
                        weighted[j, c] = r[j, c] * inertia[c]
                w = mm(weighted, transpose(r))
                omega = read(nodes, 18 * i + 15)
                torque = add(read(load, 6 * i + 3), cross_vec(omega, mv(w, omega)), -1)
                alpha = mv(transpose(r), torque)
                for j in cutlass.range_constexpr(3):
                    alpha[j] /= inertia[j]
                phi = logmap(mm(y, transpose(r)), status)
                dx = add(read(nodes, 18 * i), read(trial, 18 * i), -1)
                dx = add(
                    scale_vec(add(dx, scale_vec(read(nodes, 18 * i + 12), dt)), m),
                    read(load, 6 * i),
                )
                dw = add(
                    scale_vec(add(omega, scale_vec(mv(r, alpha), dt)), dt), phi, -1
                )
                jac = jinv(phi)
                a = mm(transpose(jac), w)
                for j in cutlass.range_constexpr(3):
                    for c in cutlass.range_constexpr(3):
                        a[j, c] *= cutlass.Float64(1) / (dt * dt)
                drot, rhs = (mm(a, jac), mv(a, dw))
                for j in cutlass.range_constexpr(3):
                    col[j] = (
                        dx[j] if lane == 18 else m if lane == j else cutlass.Float64(0)
                    )
                    if lane == 18:
                        col[3 + j] = rhs[j]
                    for c in cutlass.range_constexpr(3):
                        if lane == 3 + c:
                            col[3 + j] = drot[j, c]
                for side in cutlass.range(2):
                    e = i + side - 1
                    if e >= 0 and e + 1 < n:
                        length = props.load(15 * e + 4)
                        if length > 0:
                            edge(
                                col,
                                trial,
                                props,
                                rest,
                                status,
                                i,
                                e,
                                side,
                                lane,
                                length,
                            )
            if lane < 19:
                for j in cutlass.range_constexpr(6):
                    matrix.store(col[j], 121 * i + 19 * j + lane)

    @cute.kernel
    def kernel_coupled(
        self,
        matrix: GMemWrite[F64],
        props: GMemRead[F64],
        nodes: GMemRead[F64],
        trial: GMemRead[F64],
        rest: GMemRead[F64],
        load: GMemRead[F64],
        ring: GMemRead[F64],
        lever: GMemWrite[F64],
        q: GMemRead[F32],
        target: GMemRead[F32],
        force: GMemRead[F32],
        layout: GMemRead[I32],
        grid: Boolean,
        dt: Float64,
        n: Int32,
        k: Int32,
        workers: Int32,
        status: GMemWrite[I32],
    ) -> None:
        lane = cute.arch.thread_idx()[0] % 32
        for i in cutlass.range(
            2 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0] // 32,
            n,
            2 * workers,
        ):
            col = cute.make_rmem_tensor(cute.make_layout((6,)), cutlass.Float64)
            col.fill(0)
            pin = props.load(15 * i + 5) != 0
            y = rotation(trial, 18 * i + 3)
            if pin:
                for j in cutlass.range_constexpr(6):
                    col[j] = cutlass.Float64(cutlass.Int32(lane == j))
            else:
                m = props.load(15 * i) / (dt * dt)
                r = rotation(nodes, 18 * i + 3)
                inertia = read(props, 15 * i + 1)
                weighted = mat()
                for j in cutlass.range_constexpr(3):
                    for c in cutlass.range_constexpr(3):
                        weighted[j, c] = r[j, c] * inertia[c]
                w = mm(weighted, transpose(r))
                omega = read(nodes, 18 * i + 15)
                torque = add(read(load, 6 * i + 3), cross_vec(omega, mv(w, omega)), -1)
                alpha = mv(transpose(r), torque)
                for j in cutlass.range_constexpr(3):
                    alpha[j] /= inertia[j]
                phi = logmap(mm(y, transpose(r)), status)
                dx = add(read(nodes, 18 * i), read(trial, 18 * i), -1)
                dx = add(
                    scale_vec(add(dx, scale_vec(read(nodes, 18 * i + 12), dt)), m),
                    read(load, 6 * i),
                )
                dw = add(
                    scale_vec(add(omega, scale_vec(mv(r, alpha), dt)), dt), phi, -1
                )
                jac = jinv(phi)
                a = mm(transpose(jac), w)
                for j in cutlass.range_constexpr(3):
                    for c in cutlass.range_constexpr(3):
                        a[j, c] *= cutlass.Float64(1) / (dt * dt)
                drot, rhs = (mm(a, jac), mv(a, dw))
                base = layout.load(0) if grid else 0
                total, moment = (vec(), vec())
                for j in cutlass.range(i * k + lane, (i + 1) * k, 32):
                    v = read(force, 3 * (base + j))
                    for c in cutlass.range_constexpr(3):
                        v[c] -= cutlass.Float64(
                            target.load(3 * j + c) - q.load(3 * j + c)
                        ) * (m / cutlass.Float64(k))
                    torque = cross_vec(mv(y, read(ring, 3 * j)), v)
                    for c in cutlass.range_constexpr(3):
                        total[c] += v[c]
                        moment[c] += torque[c]
                for j in cutlass.range_constexpr(3):
                    dx[j] += section_sum(total[j])
                    rhs[j] += section_sum(moment[j])
                for j in cutlass.range_constexpr(3):
                    col[j] = (
                        dx[j] if lane == 18 else m if lane == j else cutlass.Float64(0)
                    )
                    if lane == 18:
                        col[3 + j] = rhs[j]
                    for c in cutlass.range_constexpr(3):
                        if lane == 3 + c:
                            col[3 + j] = drot[j, c]
                for side in cutlass.range(2):
                    e = i + side - 1
                    if e >= 0 and e + 1 < n:
                        length = props.load(15 * e + 4)
                        if length > 0:
                            edge(
                                col,
                                trial,
                                props,
                                rest,
                                status,
                                i,
                                e,
                                side,
                                lane,
                                length,
                            )
            if lane == 0:
                matrix.store(
                    cutlass.Float64(0)
                    if pin
                    else props.load(15 * i) / (dt * dt * cutlass.Float64(k)),
                    121 * i + 114,
                )
            for j in cutlass.range(i * k + lane, (i + 1) * k, 32):
                write(lever, 3 * j, mv(y, read(ring, 3 * j)))
            if lane < 19:
                for j in cutlass.range_constexpr(6):
                    matrix.store(col[j], 121 * i + 19 * j + lane)
