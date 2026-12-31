"""MPM sliding contact kernels."""

from __future__ import annotations

from math import sqrt

from cutlass.cute import Float32, Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, U32, U64, CuteStreamLike, CuteTensorLike

from enjade.backend.device.components import AtomicFlags
from enjade.backend.device.spec import Addressable
from enjade.backend.math.common import dot
from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import Field
from enjade.core.geometry.response.common import contact_frame, normal_response
from enjade.core.operators.mpm_stencil.common import (
    cell_node,
    lattice,
    lattice_pos,
    offset3,
    shape,
    stencil_node,
)
from enjade.domains.mpm.mpm_limits.components import AlphaMinimum
from enjade.domains.mpm.mpm_slide.common import (
    particle_position,
    particle_row,
    separate,
    sweep,
)
from enjade.domains.mpm.mpm_slide.components import (
    AddFloat,
    AddInt,
    Exchange,
    MaxInt,
    MaxUint64,
    Reserve,
)
from enjade.domains.mpm.mpm_slide.spec import PatchesSpec, SlideSpec


@aot_kernel("solver_mpm_slide_publish")
class PublishKernel(CuteKernel[SlideSpec]):
    @classmethod
    def default_spec(cls) -> SlideSpec:
        return SlideSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="publish",
            tensors=(
                SymbolicTensorSpec(
                    "inputs", "float32", (SymDim("inputs0"),), 4, "read"
                ),
                SymbolicTensorSpec("cells", "int32", (SymDim("cells0"),), 4, "read"),
                SymbolicTensorSpec("ids", "int32", (SymDim("ids0"),), 4, "read"),
                SymbolicTensorSpec(
                    "mapped", "int32", (SymDim("mapped0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "weights", "float32", (SymDim("weights0"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "velocity", "float32", (SymDim("velocity0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "layout", "int32", (SymDim("layout0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("extra", "int32", (SymDim("extra0"),), 4, "read"),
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
        inputs: CuteTensorLike,
        cells: CuteTensorLike,
        ids: CuteTensorLike,
        mapped: CuteTensorLike,
        weights: CuteTensorLike,
        velocity: CuteTensorLike,
        layout: CuteTensorLike,
        extra: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        inputs_view: GMemRead[F32] = GMemRead(inputs, alignment_bytes=4)
        cells_view: GMemRead[I32] = GMemRead(cells, alignment_bytes=4)
        ids_view: GMemRead[I32] = GMemRead(ids, alignment_bytes=4)
        mapped_view: GMemReadWrite[I32] = GMemReadWrite(mapped, alignment_bytes=4)
        weights_view: GMemRead[F32] = GMemRead(weights, alignment_bytes=4)
        velocity_view: GMemReadWrite[F32] = GMemReadWrite(velocity, alignment_bytes=4)
        layout_view: GMemReadWrite[I32] = GMemReadWrite(layout, alignment_bytes=4)
        extra_view: GMemRead[I32] = GMemRead(extra, alignment_bytes=4)
        self.kernel(
            workers,
            inputs_view,
            cells_view,
            ids_view,
            mapped_view,
            weights_view,
            velocity_view,
            layout_view,
            extra_view,
            cute.size(ids, mode=[0]),
            cute.size(inputs, mode=[0]),
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        workers: Int32,
        inputs: GMemRead[F32],
        cells: GMemRead[I32],
        ids: GMemRead[I32],
        mapped: GMemReadWrite[I32],
        weights: GMemRead[F32],
        velocity: GMemReadWrite[F32],
        layout: GMemReadWrite[I32],
        extra: GMemRead[I32],
        ids_extent0: Int32,
        inputs_extent0: Int32,
    ) -> None:
        tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if tid == 0:
            added = min(extra.load(0), ids_extent0 - layout.load(0))
            for k in cutlass.range_constexpr(3):
                layout.store(layout.load(k) + added, k)
        for p in cutlass.range(tid, inputs_extent0 // 4, workers * 128):
            sample = inputs.load(4 * p + 1).bitcast(cutlass.Int32)
            (vel,) = local_arrays(1)
            vel.fill(0.0)
            for k in cutlass.range(27):
                row = cells.load(32 * p + k)
                if row >= 0:
                    owner = ids.load(row) if ids.load(row) >= 0 else -2 - ids.load(row)
                    for j in cutlass.range_constexpr(4):
                        at = 4 * sample + j
                        old = mapped.load(at)
                        if old >= 0 and ids.load(max(0, old)) == owner:
                            mapped.store(row, at)
                            for axis in cutlass.range_constexpr(3):
                                vel[axis] += weights.load(at) * velocity.load(
                                    3 * row + axis
                                )
            for k in cutlass.range_constexpr(3):
                velocity.store(vel[k], 3 * (ids_extent0 + sample) + k)


@aot_kernel("solver_mpm_slide_bin_nodes")
class BinNodesKernel(CuteKernel[SlideSpec]):
    @classmethod
    def default_spec(cls) -> SlideSpec:
        return SlideSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="bin_nodes",
            tensors=(
                SymbolicTensorSpec("x", "float32", (SymDim("x0"),), 4, "read"),
                SymbolicTensorSpec(
                    "inputs", "float32", (SymDim("inputs0"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "offsets", "int32", (SymDim("offsets0"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "mapping", "int32", (SymDim("mapping0"),), 4, "read"
                ),
                SymbolicTensorSpec("links", "int32", (SymDim("links0"),), 4, "write"),
                SymbolicTensorSpec(
                    "weights", "float32", (SymDim("weights0"),), 4, "write"
                ),
                SymbolicTensorSpec("cells", "int32", (SymDim("cells0"),), 4, "write"),
                SymbolicTensorSpec("mass", "float32", (SymDim("mass0"),), 4, "read"),
                SymbolicTensorSpec("frame", "float32", (SymDim("frame0"),), 4, "read"),
                SymbolicTensorSpec(
                    "heads", "int32", (SymDim("heads0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "section", "float32", (SymDim("section0"),), 4, "write"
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
        workers: Int32,
        fields: Int32,
        n: Int32,
        h: Float32,
        x: CuteTensorLike,
        inputs: CuteTensorLike,
        offsets: CuteTensorLike,
        mapping: CuteTensorLike,
        links: CuteTensorLike,
        weights: CuteTensorLike,
        cells: CuteTensorLike,
        mass: CuteTensorLike,
        frame: CuteTensorLike,
        heads: Addressable,
        section: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        x_view: GMemRead[F32] = GMemRead(x, alignment_bytes=4)
        inputs_view: GMemRead[F32] = GMemRead(inputs, alignment_bytes=4)
        offsets_view: GMemRead[I32] = GMemRead(offsets, alignment_bytes=4)
        mapping_view: GMemRead[I32] = GMemRead(mapping, alignment_bytes=4)
        links_view: GMemWrite[I32] = GMemWrite(links, alignment_bytes=4)
        weights_view: GMemWrite[F32] = GMemWrite(weights, alignment_bytes=4)
        cells_view: GMemWrite[I32] = GMemWrite(cells, alignment_bytes=4)
        mass_view: GMemRead[F32] = GMemRead(mass, alignment_bytes=4)
        frame_view: GMemRead[F32] = GMemRead(frame, alignment_bytes=4)
        heads_view: GMemReadWrite[I32] = GMemReadWrite(
            Exchange(self.spec, heads.iterator), alignment_bytes=4
        )
        section_view: GMemWrite[F32] = GMemWrite(
            AddFloat(self.spec, section.iterator), alignment_bytes=4
        )
        self.kernel(
            workers,
            fields,
            n,
            h,
            x_view,
            inputs_view,
            offsets_view,
            mapping_view,
            links_view,
            weights_view,
            cells_view,
            mass_view,
            frame_view,
            heads_view,
            section_view,
            cute.size(links, mode=[0]),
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
        inputs: GMemRead[F32],
        offsets: GMemRead[I32],
        mapping: GMemRead[I32],
        links: GMemWrite[I32],
        weights: GMemWrite[F32],
        cells: GMemWrite[I32],
        mass: GMemRead[F32],
        frame: GMemRead[F32],
        heads: GMemReadWrite[I32],
        section: GMemWrite[F32],
        links_extent0: Int32,
        section_extent0: Int32,
    ) -> None:
        tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        for at in cutlass.range(tid, links_extent0, workers * 128):
            q, lane = (at // 32, at % 32)
            p = inputs.load(4 * q).bitcast(cutlass.Int32)
            (r,) = local_arrays(1)
            m = n - 1
            base, valid = lattice(particle_position(x, p), m, h, 0.5, r)
            row = cutlass.Int32(-1)
            if valid and lane < 27:
                w = cutlass.Float32(0.125)
                for j in cutlass.range_constexpr(3):
                    i = cutlass.Int32(lane // (9, 3, 1)[j] % 3)
                    if i != 1:
                        w *= r[j] if i == 2 else 1 - r[j]
                if w > 0:
                    row = mapping.load(offsets.load(p) + stencil_node(base, n, lane))
                    if row >= 0:
                        weights.store(w, at)
                        links.store(heads.load((row, at)), at)
            cells.store(row, at)
            if valid and lane < 8 and (section_extent0 > 0):
                cell = base + offset3(lane, m)
                if fields > 1:
                    cell = mapping.load(offsets.load(p) + cell_node(cell, n))
                if cell >= 0:
                    w = mass.load(p) * shape(r, lane)
                    for k in cutlass.range_constexpr(3):
                        section.store(w * x.load(3 * p + k), 8 * cell + k)
                        section.store(
                            w * frame.load(9 * p + 3 * k + 2), 8 * cell + 3 + k
                        )
                    section.store(w * inputs.load(4 * q + 2), 8 * cell + 6)
                    section.store(w * inputs.load(4 * q + 3), 8 * cell + 7)


@aot_kernel("solver_mpm_slide_response")
class ResponseKernel(CuteKernel[SlideSpec]):
    @classmethod
    def default_spec(cls) -> SlideSpec:
        return SlideSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="response",
            tensors=(
                SymbolicTensorSpec("x", "float32", (SymDim("x0"),), 4, "read"),
                SymbolicTensorSpec("pos", "float32", (SymDim("pos0"),), 4, "read"),
                SymbolicTensorSpec("ids", "int32", (SymDim("ids0"),), 4, "read"),
                SymbolicTensorSpec("mapped", "int32", (SymDim("mapped0"),), 4, "read"),
                SymbolicTensorSpec(
                    "weights", "float32", (SymDim("weights0"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "settings", "float32", (SymDim("settings0"),), 4, "read"
                ),
                SymbolicTensorSpec("ints", "int32", (SymDim("ints0"),), 4, "read"),
                SymbolicTensorSpec(
                    "patches", "float32", (SymDim("patches0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("count", "int32", (SymDim("count0"),), 4, "read"),
                SymbolicTensorSpec("status", "int32", (SymDim("status0"),), 4, "read"),
                SymbolicTensorSpec(
                    "diagonal", "float32", (SymDim("diagonal0"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "pressure", "float32", (SymDim("pressure0"),), 4, "write"
                ),
                SymbolicTensorSpec(
                    "offsets", "int32", (SymDim("offsets0"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "active", "int32", (SymDim("active0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "loaded_fields", "int32", (SymDim("loaded_fields0"),), 4, "write"
                ),
                SymbolicTensorSpec("rhs", "float32", (SymDim("rhs0"),), 4, "write"),
                SymbolicTensorSpec("inv", "float32", (SymDim("inv0"),), 4, "write"),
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
        width: Int32,
        n: Int32,
        h: Float32,
        x: CuteTensorLike,
        pos: CuteTensorLike,
        ids: CuteTensorLike,
        mapped: CuteTensorLike,
        weights: CuteTensorLike,
        settings: CuteTensorLike,
        ints: CuteTensorLike,
        patches: CuteTensorLike,
        count: CuteTensorLike,
        status: CuteTensorLike,
        diagonal: CuteTensorLike,
        pressure: CuteTensorLike,
        offsets: CuteTensorLike,
        active: Addressable,
        loaded_fields: Addressable,
        rhs: Addressable,
        inv: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        x_view: GMemRead[F32] = GMemRead(x, alignment_bytes=4)
        pos_view: GMemRead[F32] = GMemRead(pos, alignment_bytes=4)
        ids_view: GMemRead[I32] = GMemRead(ids, alignment_bytes=4)
        mapped_view: GMemRead[I32] = GMemRead(mapped, alignment_bytes=4)
        weights_view: GMemRead[F32] = GMemRead(weights, alignment_bytes=4)
        settings_view: GMemRead[F32] = GMemRead(settings, alignment_bytes=4)
        ints_view: GMemRead[I32] = GMemRead(ints, alignment_bytes=4)
        patches_view: GMemReadWrite[F32] = GMemReadWrite(patches, alignment_bytes=4)
        count_view: GMemRead[I32] = GMemRead(count, alignment_bytes=4)
        status_view: GMemRead[I32] = GMemRead(status, alignment_bytes=4)
        diagonal_view: GMemRead[F32] = GMemRead(diagonal, alignment_bytes=4)
        pressure_view: GMemWrite[F32] = GMemWrite(pressure, alignment_bytes=4)
        offsets_view: GMemRead[I32] = GMemRead(offsets, alignment_bytes=4)
        active_view: GMemReadWrite[I32] = GMemReadWrite(
            Reserve(self.spec, active.iterator), alignment_bytes=4
        )
        loaded_fields_view: GMemWrite[I32] = GMemWrite(
            AtomicFlags(self.spec, loaded_fields.iterator), alignment_bytes=4
        )
        rhs_view: GMemWrite[F32] = GMemWrite(
            AddFloat(self.spec, rhs.iterator), alignment_bytes=4
        )
        inv_view: GMemWrite[F32] = GMemWrite(
            AddFloat(self.spec, inv.iterator), alignment_bytes=4
        )
        self.kernel(
            workers,
            width,
            n,
            h,
            x_view,
            pos_view,
            ids_view,
            mapped_view,
            weights_view,
            settings_view,
            ints_view,
            patches_view,
            count_view,
            status_view,
            diagonal_view,
            pressure_view,
            offsets_view,
            active_view,
            loaded_fields_view,
            rhs_view,
            inv_view,
            cute.size(patches, mode=[0]),
            cute.size(loaded_fields, mode=[0]),
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        workers: Int32,
        width: Int32,
        n: Int32,
        h: Float32,
        x: GMemRead[F32],
        pos: GMemRead[F32],
        ids: GMemRead[I32],
        mapped: GMemRead[I32],
        weights: GMemRead[F32],
        settings: GMemRead[F32],
        ints: GMemRead[I32],
        patches: GMemReadWrite[F32],
        count: GMemRead[I32],
        status: GMemRead[I32],
        diagonal: GMemRead[F32],
        pressure: GMemWrite[F32],
        offsets: GMemRead[I32],
        active: GMemReadWrite[I32],
        loaded_fields: GMemWrite[I32],
        rhs: GMemWrite[F32],
        inv: GMemWrite[F32],
        patches_extent0: Int32,
        loaded_fields_extent0: Int32,
    ) -> None:
        tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        for i in cutlass.range(
            tid, min(count.load(0), patches_extent0 // 14), workers * 128
        ):
            a = patches.load(14 * i).bitcast(cutlass.Int32)
            b = patches.load(14 * i + 1).bitcast(cutlass.Int32)
            normal, predicted, history = local_arrays(3)
            for axis in cutlass.range_constexpr(3):
                normal[axis] = patches.load(14 * i + 3 + axis)
                predicted[axis] = patches.load(14 * i + 11 + axis)
                history[axis] = patches.load(14 * i + 6 + axis)
            slip, force, ref = local_arrays(3)
            slip.fill(0.0)
            scale = cutlass.Float32(0.0)
            for k in cutlass.range_constexpr(3):
                scale += abs(normal[k]) * (
                    abs(x.load(3 * b + k)) + abs(x.load(3 * a + k))
                )
            compliance = cutlass.Float32(0.0)
            for j in cutlass.range(8):
                at = 4 * (a if j < 4 else b) + j % 4
                node = mapped.load(at)
                if node >= 0:
                    idx = ids.load(node)
                    physical = idx if idx >= 0 else -2 - idx
                    lattice_pos(physical % (n * n * n), n, h, ref)
                    for k in cutlass.range_constexpr(3):
                        slip[k] += (
                            weights.load(at)
                            * (-1.0 if j < 4 else 1.0)
                            * (pos.load(3 * node + k) - ref[k])
                        )
                        d = diagonal.load(3 * node + k)
                        if d > 0.0:
                            compliance += weights.load(at) ** 2 * normal[k] ** 2 / d
            if compliance > 0.0 and status.load(0) == 0:
                ds = dot(slip, normal)
                last = dot(history, normal)
                depth = -patches.load(14 * i + 2) - ds
                if abs(depth) <= 8 * 2 ** (-23) * scale:
                    depth = 0.0
                prior = max(
                    0.0,
                    last
                    + patches.load(14 * i + 9) * (depth - patches.load(14 * i + 10)),
                )
                load, stiffness = normal_response(
                    depth,
                    prior,
                    compliance,
                    abs(ints.load(Field.contact_normal_form)),
                    0.0,
                )
                patches.store(stiffness, 14 * i + 9)
                patches.store(depth, 14 * i + 10)
                load = max(0.0, load)
                kt = (
                    1.0 / compliance if settings.load(2) > 0.0 else cutlass.Float32(0.0)
                )
                for k in cutlass.range_constexpr(3):
                    force[k] = (
                        history[k] - last * normal[k] - kt * (slip[k] - ds * normal[k])
                    )
                bound = prior if ints.load(Field.contact_normal_form) < 0 else load
                ratio = min(
                    1.0,
                    settings.load(2)
                    * bound
                    / max(cute.math.sqrt(dot(force, force)), 1e-30),
                )
                kt *= ratio
                for k in cutlass.range_constexpr(3):
                    force[k] = load * normal[k] + ratio * force[k]
                    history[k] = force[k]
                    patches.store(force[k], 14 * i + 6 + k)
                if load > 0.0 or dot(predicted, predicted) > 0.0:
                    if loaded_fields_extent0 > 0 and offsets.load(a) != offsets.load(b):
                        loaded_fields.store(
                            cutlass.Int32(1), offsets.load(a) // (n * n * n)
                        )
                        loaded_fields.store(
                            cutlass.Int32(1), offsets.load(b) // (n * n * n)
                        )
                    (basis,) = local_arrays(1, (3, 3))
                    contact_frame(normal, basis)
                    modes = cutlass.Int32(3) if kt > 0.0 else cutlass.Int32(1)
                    start = active.load(modes)
                    for j in cutlass.range(12):
                        node = cutlass.Int32(-1)
                        w = cutlass.Float32(0.0)
                        if j < 8:
                            at = 4 * (a if j < 4 else b) + j % 4
                            node = mapped.load(at)
                            w = weights.load(at) * (-1.0 if j < 4 else 1.0)
                        for mode in cutlass.range(modes):
                            row = 48 * (start + mode) + 4 * j
                            pressure.store(node.bitcast(cutlass.Float32), row)
                            if node >= 0:
                                for k in cutlass.range_constexpr(3):
                                    pressure.store(
                                        w
                                        * cute.math.sqrt(stiffness if mode == 0 else kt)
                                        * basis[mode, k],
                                        row + 1 + k,
                                    )
                        if node >= 0:
                            for k in cutlass.range_constexpr(3):
                                rhs.store(w * (force[k] - predicted[k]), 3 * node + k)
                                for l in cutlass.range_constexpr(3):
                                    block = (stiffness - kt) * normal[k] * normal[
                                        l
                                    ] + kt * cutlass.Float32(k == l)
                                    inv.store(
                                        w * w * block, width * (3 * node + k) + 3 + l
                                    )


@aot_kernel("solver_mpm_slide_split")
class SplitKernel(CuteKernel[SlideSpec]):
    @classmethod
    def default_spec(cls) -> SlideSpec:
        return SlideSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="split",
            tensors=(
                SymbolicTensorSpec(
                    "inputs", "float32", (SymDim("inputs0"),), 4, "read"
                ),
                SymbolicTensorSpec("arc", "float32", (SymDim("arc0"),), 4, "read"),
                SymbolicTensorSpec("rest", "float32", (SymDim("rest0"),), 4, "read"),
                SymbolicTensorSpec("x", "float32", (SymDim("x0"),), 4, "read"),
                SymbolicTensorSpec("v", "float32", (SymDim("v0"),), 4, "read"),
                SymbolicTensorSpec("G", "float32", (SymDim("G0"),), 4, "read"),
                SymbolicTensorSpec("mass", "float32", (SymDim("mass0"),), 4, "read"),
                SymbolicTensorSpec("heads", "int32", (SymDim("heads0"),), 4, "read"),
                SymbolicTensorSpec("links", "int32", (SymDim("links0"),), 4, "read"),
                SymbolicTensorSpec(
                    "weights", "float32", (SymDim("weights0"),), 4, "read"
                ),
                SymbolicTensorSpec("cells", "int32", (SymDim("cells0"),), 4, "write"),
                SymbolicTensorSpec("ids", "int32", (SymDim("ids0"),), 4, "readwrite"),
                SymbolicTensorSpec(
                    "mapping", "int32", (SymDim("mapping0"),), 4, "write"
                ),
                SymbolicTensorSpec("layout", "int32", (SymDim("layout0"),), 4, "read"),
                SymbolicTensorSpec("pos", "float32", (SymDim("pos0"),), 4, "readwrite"),
                SymbolicTensorSpec(
                    "velocity", "float32", (SymDim("velocity0"),), 4, "write"
                ),
                SymbolicTensorSpec(
                    "target", "float32", (SymDim("target0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("ints", "int32", (SymDim("ints0"),), 4, "readwrite"),
                SymbolicTensorSpec(
                    "scalars", "float32", (SymDim("scalars0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "extra", "int32", (SymDim("extra0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("status", "int32", (SymDim("status0"),), 4, "write"),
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
        h: Float32,
        inputs: CuteTensorLike,
        arc: CuteTensorLike,
        rest: CuteTensorLike,
        x: CuteTensorLike,
        v: CuteTensorLike,
        G: CuteTensorLike,
        mass: CuteTensorLike,
        heads: CuteTensorLike,
        links: CuteTensorLike,
        weights: CuteTensorLike,
        cells: CuteTensorLike,
        ids: CuteTensorLike,
        mapping: CuteTensorLike,
        layout: CuteTensorLike,
        pos: CuteTensorLike,
        velocity: CuteTensorLike,
        target: CuteTensorLike,
        ints: CuteTensorLike,
        scalars: CuteTensorLike,
        extra: Addressable,
        status: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        inputs_view: GMemRead[F32] = GMemRead(inputs, alignment_bytes=4)
        arc_view: GMemRead[F32] = GMemRead(arc, alignment_bytes=4)
        rest_view: GMemRead[F32] = GMemRead(rest, alignment_bytes=4)
        x_view: GMemRead[F32] = GMemRead(x, alignment_bytes=4)
        v_view: GMemRead[F32] = GMemRead(v, alignment_bytes=4)
        G_view: GMemRead[F32] = GMemRead(G, alignment_bytes=4)
        mass_view: GMemRead[F32] = GMemRead(mass, alignment_bytes=4)
        heads_view: GMemRead[I32] = GMemRead(heads, alignment_bytes=4)
        links_view: GMemRead[I32] = GMemRead(links, alignment_bytes=4)
        weights_view: GMemRead[F32] = GMemRead(weights, alignment_bytes=4)
        cells_view: GMemWrite[I32] = GMemWrite(cells, alignment_bytes=4)
        ids_view: GMemReadWrite[I32] = GMemReadWrite(ids, alignment_bytes=4)
        mapping_view: GMemWrite[I32] = GMemWrite(mapping, alignment_bytes=4)
        layout_view: GMemRead[I32] = GMemRead(layout, alignment_bytes=4)
        pos_view: GMemReadWrite[F32] = GMemReadWrite(pos, alignment_bytes=4)
        velocity_view: GMemWrite[F32] = GMemWrite(velocity, alignment_bytes=4)
        target_view: GMemReadWrite[F32] = GMemReadWrite(target, alignment_bytes=4)
        ints_view: GMemReadWrite[I32] = GMemReadWrite(ints, alignment_bytes=4)
        scalars_view: GMemReadWrite[F32] = GMemReadWrite(scalars, alignment_bytes=4)
        extra_view: GMemReadWrite[I32] = GMemReadWrite(
            Reserve(self.spec, extra.iterator), alignment_bytes=4
        )
        status_view: GMemWrite[I32] = GMemWrite(
            AtomicFlags(self.spec, status.iterator), alignment_bytes=4
        )
        self.kernel(
            workers,
            h,
            inputs_view,
            arc_view,
            rest_view,
            x_view,
            v_view,
            G_view,
            mass_view,
            heads_view,
            links_view,
            weights_view,
            cells_view,
            ids_view,
            mapping_view,
            layout_view,
            pos_view,
            velocity_view,
            target_view,
            ints_view,
            scalars_view,
            extra_view,
            status_view,
            cute.size(ids, mode=[0]),
            cute.size(mapping, mode=[0]),
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        workers: Int32,
        h: Float32,
        inputs: GMemRead[F32],
        arc: GMemRead[F32],
        rest: GMemRead[F32],
        x: GMemRead[F32],
        v: GMemRead[F32],
        G: GMemRead[F32],
        mass: GMemRead[F32],
        heads: GMemRead[I32],
        links: GMemRead[I32],
        weights: GMemRead[F32],
        cells: GMemWrite[I32],
        ids: GMemReadWrite[I32],
        mapping: GMemWrite[I32],
        layout: GMemRead[I32],
        pos: GMemReadWrite[F32],
        velocity: GMemWrite[F32],
        target: GMemReadWrite[F32],
        ints: GMemReadWrite[I32],
        scalars: GMemReadWrite[F32],
        extra: GMemReadWrite[I32],
        status: GMemWrite[I32],
        ids_extent0: Int32,
        mapping_extent0: Int32,
    ) -> None:
        tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        flags, masses = (
            ints.load(Field.particle_flags),
            ints.load(Field.particle_mass),
        )
        for i in cutlass.range(tid, layout.load(0), workers * 128):
            at = heads.load(i)
            low, high = local_arrays(2)
            low.fill(1e30)
            high.fill(-1e30)
            while at >= 0:
                p = inputs.load(4 * (at // 32)).bitcast(cutlass.Int32)
                for k in cutlass.range_constexpr(3):
                    s = arc.load(p) if arc.load(p) >= 0.0 else rest.load(3 * p + k)
                    low[k], high[k] = (min(low[k], s), max(high[k], s))
                at = links.load(at)
            axis = cutlass.Int32(0)
            for k in cutlass.range_constexpr(1, 3):
                if high[k] - low[k] > high[axis] - low[axis]:
                    axis = cutlass.Int32(k)
            lo, hi = (low[axis], high[axis])
            diameter = 3 * sqrt(3.0) * h
            if hi - lo > diameter and ints.load(flags + i) & 1 != 0:
                mid = 0.5 * (lo + hi)
                A, B, d = local_arrays(3)
                A.fill(0.0)
                B.fill(0.0)
                ma, mb = (cutlass.Float32(0), cutlass.Float32(0))
                end_a, start_b = (lo, hi)
                at = heads.load(i)
                while at >= 0:
                    p = inputs.load(4 * (at // 32)).bitcast(cutlass.Int32)
                    s = arc.load(p) if arc.load(p) >= 0.0 else rest.load(3 * p + axis)
                    first = s < mid
                    if first:
                        end_a = max(end_a, s)
                    else:
                        start_b = min(start_b, s)
                    wm = weights.load(at) * mass.load(p)
                    for k in cutlass.range_constexpr(3):
                        d[k] = pos.load(3 * i + k) - x.load(3 * p + k)
                    a = wm if first else cutlass.Float32(0.0)
                    b = wm - a
                    ma += a
                    mb += b
                    for k in cutlass.range_constexpr(3):
                        u = v.load(3 * p + k) + dot(particle_row(G, p, k), d)
                        A[k] += a * u
                        B[k] += b * u
                    at = links.load(at)
                if (
                    ma > 0
                    and mb > 0
                    and (start_b - end_a > diameter)
                    and (abs(ma + mb - scalars.load(masses + i)) < 1e-05 * (ma + mb))
                ):
                    row = layout.load(0) + extra.load(cutlass.Int32(1))
                    if row >= ids_extent0:
                        status.store(cutlass.Int32(512), 0)
                    else:
                        ids.store(-2 - ids.load(i), row)
                        mapping.store(row, mapping_extent0 - ids_extent0 + i)
                        ints.store(ints.load(flags + i), flags + row)
                        scalars.store(ma, masses + i)
                        scalars.store(mb, masses + row)
                        for k in cutlass.range_constexpr(3):
                            velocity.store(A[k] / ma, 3 * i + k)
                            velocity.store(B[k] / mb, 3 * row + k)
                            pos.store(pos.load(3 * i + k), 3 * row + k)
                            target.store(target.load(3 * i + k), 3 * row + k)
                        at = heads.load(i)
                        while at >= 0:
                            p = inputs.load(4 * (at // 32)).bitcast(cutlass.Int32)
                            s = (
                                arc.load(p)
                                if arc.load(p) >= 0.0
                                else rest.load(3 * p + axis)
                            )
                            if s >= mid:
                                cells.store(row, at)
                            at = links.load(at)


@aot_kernel("solver_mpm_slide_patches")
@variants(
    PatchesSpec(0), PatchesSpec(1), PatchesSpec(2), PatchesSpec(3), PatchesSpec(4)
)
class PatchesKernel(CuteKernel[PatchesSpec]):
    @classmethod
    def default_spec(cls) -> PatchesSpec:
        return PatchesSpec(0)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="patches",
            tensors=(
                SymbolicTensorSpec(
                    "offsets", "int32", (SymDim("offsets0"),), 4, "read"
                ),
                SymbolicTensorSpec("rest", "float32", (SymDim("rest0"),), 4, "read"),
                SymbolicTensorSpec("arc", "float32", (SymDim("arc0"),), 4, "read"),
                SymbolicTensorSpec("x", "float32", (SymDim("x0"),), 4, "read"),
                SymbolicTensorSpec("v", "float32", (SymDim("v0"),), 4, "readwrite"),
                SymbolicTensorSpec("radii", "float32", (SymDim("radii0"),), 4, "read"),
                SymbolicTensorSpec("mass", "float32", (SymDim("mass0"),), 4, "read"),
                SymbolicTensorSpec(
                    "settings", "float32", (SymDim("settings0"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "heads", "int32", (SymDim("heads0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "links", "int32", (SymDim("links0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "degree", "int32", (SymDim("degree0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "reach", "int32", (SymDim("reach0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "motion", "float32", (SymDim("motion0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "patches", "float32", (SymDim("patches0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "count", "int32", (SymDim("count0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("mapped", "int32", (SymDim("mapped0"),), 4, "read"),
                SymbolicTensorSpec("w", "float32", (SymDim("w0"),), 4, "read"),
                SymbolicTensorSpec("delta", "float32", (SymDim("delta0"),), 4, "read"),
                SymbolicTensorSpec(
                    "owners", "uint64", (SymDim("owners0"),), 8, "write"
                ),
                SymbolicTensorSpec("alpha", "uint32", (SymDim("alpha0"),), 4, "write"),
                SymbolicTensorSpec("status", "int32", (SymDim("status0"),), 4, "write"),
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
        n: Int32,
        offsets: CuteTensorLike,
        rest: CuteTensorLike,
        arc: CuteTensorLike,
        h: Float32,
        dt: Float32,
        gamma: Float32,
        x: CuteTensorLike,
        v: CuteTensorLike,
        radii: CuteTensorLike,
        mass: CuteTensorLike,
        settings: CuteTensorLike,
        heads: Addressable,
        links: CuteTensorLike,
        degree: Addressable,
        reach: Addressable,
        motion: CuteTensorLike,
        patches: CuteTensorLike,
        count: Addressable,
        mapped: CuteTensorLike,
        w: CuteTensorLike,
        delta: CuteTensorLike,
        owners: Addressable,
        alpha: Addressable,
        status: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        offsets_view: GMemRead[I32] = GMemRead(offsets, alignment_bytes=4)
        rest_view: GMemRead[F32] = GMemRead(rest, alignment_bytes=4)
        arc_view: GMemRead[F32] = GMemRead(arc, alignment_bytes=4)
        x_view: GMemRead[F32] = GMemRead(x, alignment_bytes=4)
        v_view: GMemReadWrite[F32] = GMemReadWrite(v, alignment_bytes=4)
        radii_view: GMemRead[F32] = GMemRead(radii, alignment_bytes=4)
        mass_view: GMemRead[F32] = GMemRead(mass, alignment_bytes=4)
        settings_view: GMemRead[F32] = GMemRead(settings, alignment_bytes=4)
        heads_view: GMemReadWrite[I32] = GMemReadWrite(heads, alignment_bytes=4)
        links_view: GMemReadWrite[I32] = GMemReadWrite(links, alignment_bytes=4)
        degree_view: GMemReadWrite[I32] = GMemReadWrite(degree, alignment_bytes=4)
        reach_view: GMemReadWrite[I32] = GMemReadWrite(reach, alignment_bytes=4)
        motion_view: GMemReadWrite[F32] = GMemReadWrite(motion, alignment_bytes=4)
        patches_view: GMemReadWrite[F32] = GMemReadWrite(patches, alignment_bytes=4)
        count_view: GMemReadWrite[I32] = GMemReadWrite(count, alignment_bytes=4)
        mapped_view: GMemRead[I32] = GMemRead(mapped, alignment_bytes=4)
        w_view: GMemRead[F32] = GMemRead(w, alignment_bytes=4)
        delta_view: GMemRead[F32] = GMemRead(delta, alignment_bytes=4)
        owners_view: GMemWrite[U64] = GMemWrite(
            MaxUint64(self.spec, owners.iterator), alignment_bytes=8
        )
        alpha_view: GMemWrite[U32] = GMemWrite(
            AlphaMinimum(self.spec, alpha.iterator), alignment_bytes=4
        )
        status_view: GMemWrite[I32] = GMemWrite(
            AtomicFlags(self.spec, status.iterator), alignment_bytes=4
        )
        heads_component = Exchange(self.spec, heads.iterator)
        reach_component = MaxInt(self.spec, reach.iterator)
        degree_component = AddInt(self.spec, degree.iterator)
        count_component = Reserve(self.spec, count.iterator)
        self.kernel(
            workers,
            n,
            offsets_view,
            rest_view,
            arc_view,
            h,
            dt,
            gamma,
            x_view,
            v_view,
            radii_view,
            mass_view,
            settings_view,
            heads_view,
            links_view,
            degree_view,
            reach_view,
            motion_view,
            patches_view,
            count_view,
            mapped_view,
            w_view,
            delta_view,
            owners_view,
            alpha_view,
            status_view,
            cute.size(mass, mode=[0]),
            cute.size(patches, mode=[0]),
            cute.size(arc, mode=[0]),
            cute.size(owners, mode=[0]),
            heads_component,
            reach_component,
            degree_component,
            count_component,
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        workers: Int32,
        n: Int32,
        offsets: GMemRead[I32],
        rest: GMemRead[F32],
        arc: GMemRead[F32],
        h: Float32,
        dt: Float32,
        gamma: Float32,
        x: GMemRead[F32],
        v: GMemReadWrite[F32],
        radii: GMemRead[F32],
        mass: GMemRead[F32],
        settings: GMemRead[F32],
        heads: GMemReadWrite[I32],
        links: GMemReadWrite[I32],
        degree: GMemReadWrite[I32],
        reach: GMemReadWrite[I32],
        motion: GMemReadWrite[F32],
        patches: GMemReadWrite[F32],
        count: GMemReadWrite[I32],
        mapped: GMemRead[I32],
        w: GMemRead[F32],
        delta: GMemRead[F32],
        owners: GMemWrite[U64],
        alpha: GMemWrite[U32],
        status: GMemWrite[I32],
        mass_extent0: Int32,
        patches_extent0: Int32,
        arc_extent0: Int32,
        owners_extent0: Int32,
        heads_component: Exchange[PatchesSpec],
        reach_component: MaxInt[PatchesSpec],
        degree_component: AddInt[PatchesSpec],
        count_component: Reserve[PatchesSpec],
    ) -> None:
        heads_atomic: GMemReadWrite[I32] = GMemReadWrite(
            heads_component, alignment_bytes=4
        )
        reach_atomic: GMemWrite[I32] = GMemWrite(reach_component, alignment_bytes=4)
        degree_atomic: GMemWrite[I32] = GMemWrite(degree_component, alignment_bytes=4)
        count_atomic: GMemReadWrite[I32] = GMemReadWrite(
            count_component, alignment_bytes=4
        )
        tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        size = mass_extent0
        if cutlass.const_expr(self.spec.stage == 2):
            for i in cutlass.range(
                tid, min(count.load(0), patches_extent0 // 14), workers * 128
            ):
                t = 14 * i
                p = patches.load(t).bitcast(cutlass.Int32)
                q = patches.load(t + 1).bitcast(cutlass.Int32)
                for k in cutlass.range_constexpr(3):
                    force = patches.load(t + 6 + k)
                    if degree.load(p) != 1 or degree.load(q) != 1:
                        force = 0.0
                    patches.store(force, t + 11 + k)
                    if force != 0.0:
                        v.store(
                            v.load(3 * p + k) - dt * force / mass.load(p), 3 * p + k
                        )
                        v.store(
                            v.load(3 * q + k) + dt * force / mass.load(q), 3 * q + k
                        )
        else:
            for i in cutlass.range(tid, size, workers * 128):
                if cutlass.const_expr(self.spec.stage == 0 or self.spec.stage == 3):
                    cell = cutlass.Int32(0)
                    for k in cutlass.range_constexpr(3):
                        d = cutlass.Float32(0.0)
                        if cutlass.const_expr(self.spec.stage == 3):
                            for l in cutlass.range_constexpr(4):
                                row = mapped.load(4 * i + l)
                                if row >= 0:
                                    d += abs(
                                        w.load(4 * i + l) * delta.load(3 * row + k)
                                    )
                        else:
                            d = dt * v.load(3 * i + k)
                        motion.store(d, 3 * i + k)
                        bound = abs(d) + radii.load(i)
                        reach_atomic.store(bound.bitcast(cutlass.Int32), k)
                        cell = cell * n + max(
                            0, min(n - 1, cutlass.Int32(x.load(3 * i + k) / h))
                        )
                    links.store(heads_atomic.load((cell, i)), i)
                    if cutlass.const_expr(self.spec.stage == 0):
                        degree.store(0, i)
                else:
                    lo, hi = local_arrays(2, (3,), cutlass.Int32)
                    for k in cutlass.range_constexpr(3):
                        r = radii.load(i) + reach.load(k).bitcast(cutlass.Float32)
                        if cutlass.const_expr(self.spec.stage == 1):
                            r += h
                        start = x.load(3 * i + k)
                        end = start + motion.load(3 * i + k)
                        if cutlass.const_expr(self.spec.stage == 4):
                            start -= motion.load(3 * i + k)
                        lo[k] = max(
                            0, min(n - 1, cutlass.Int32((min(start, end) - r) / h))
                        )
                        hi[k] = max(
                            0, min(n - 1, cutlass.Int32((max(start, end) + r) / h))
                        )
                    for u in cutlass.range(lo[0], hi[0] + 1):
                        for b in cutlass.range(lo[1], hi[1] + 1):
                            for c in cutlass.range(lo[2], hi[2] + 1):
                                j = heads.load((u * n + b) * n + c)
                                while j >= 0:
                                    if j > i and separate(
                                        i, j, offsets, rest, arc, h, arc_extent0
                                    ):
                                        if cutlass.const_expr(self.spec.stage == 1):
                                            sweep(
                                                i,
                                                j,
                                                False,
                                                n,
                                                h,
                                                dt,
                                                gamma,
                                                x,
                                                motion,
                                                radii,
                                                mass,
                                                settings,
                                                offsets,
                                                mapped,
                                                w,
                                                delta,
                                                alpha,
                                                patches,
                                                count_atomic,
                                                status,
                                                degree_atomic,
                                                owners,
                                                owners_extent0,
                                                mass_extent0,
                                                patches_extent0,
                                            )
                                        else:
                                            sweep(
                                                i,
                                                j,
                                                True,
                                                n,
                                                h,
                                                dt,
                                                gamma,
                                                x,
                                                motion,
                                                radii,
                                                mass,
                                                settings,
                                                offsets,
                                                mapped,
                                                w,
                                                delta,
                                                alpha,
                                                patches,
                                                count_atomic,
                                                status,
                                                degree_atomic,
                                                owners,
                                                owners_extent0,
                                                mass_extent0,
                                                patches_extent0,
                                            )
                                    j = links.load(j)
