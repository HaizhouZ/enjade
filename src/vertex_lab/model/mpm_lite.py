"""MPM particle and transfer operators."""
from typing import Optional
import cutlass
from cutlass import cute
from cutlass.runtime import make_fake_stream
import cuda.bindings.driver as cuda
from vertex_lab.aot.declarations import variants
from vertex_lab.common.math import determinant as determinant3, nextafter
from vertex_lab.common.views import local_arrays

@cute.jit
def eig3(A, U):
    for i in cutlass.range(3):
        for j in cutlass.range(3):
            U[i, j] = cutlass.Float32(i == j)
    for sweep in cutlass.range(8):
        for pair in cutlass.range(3):
            p = 0 if pair < 2 else 1
            q = 1 if pair == 0 else 2
            if abs(A[p, q]) > 1e-7 * (1 + abs(A[p, p]) + abs(A[q, q])):
                theta = (A[q, q] - A[p, p]) / (2 * A[p, q])
                t = cute.math.copysign(
                    1.0 / (abs(theta) + cute.math.sqrt(1 + theta * theta)), theta
                )
                c = 1 / cute.math.sqrt(1 + t * t)
                s = t * c
                apq = A[p, q]
                A[p, p] -= t * apq
                A[q, q] += t * apq
                A[p, q] = cutlass.Float32(0)
                A[q, p] = cutlass.Float32(0)
                for k in cutlass.range(3):
                    if k != p and k != q:
                        ap = A[k, p]
                        aq = A[k, q]
                        A[k, p] = c * ap - s * aq
                        A[p, k] = A[k, p]
                        A[k, q] = s * ap + c * aq
                        A[q, k] = A[k, q]
                    up = U[k, p]
                    uq = U[k, q]
                    U[k, p] = c * up - s * uq
                    U[k, q] = s * up + c * uq


@cute.jit
def particle_cell(x, particle, base, fraction, *, mpm_spacing: cutlass.Float32):
    for k in cutlass.range_constexpr(3):
        coordinate = cutlass.Float32(x[particle, k]) / mpm_spacing - 0.5
        base[k] = cutlass.Int32(cute.math.floor(coordinate))
        fraction[k] = coordinate - base[k]


@cute.kernel
def _embedding(positions: cute.Tensor, ids: cute.Tensor, weights: cute.Tensor, status: cute.Tensor, mpm_nodes: cutlass.Int32, mpm_spacing: cutlass.Float32):
    _block = cute.arch.block_idx()[0]
    for _lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        sample = _block * 128 + _lane
        if sample < cute.size(positions, mode=[0]):
            base = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Int32)
            frac = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
            axis = cutlass.Int32(0)
            distance = cutlass.Float32(1)
            valid = cutlass.Boolean(True)
            for k in cutlass.range_constexpr(3):
                base[k] = cutlass.Int32(
                    cute.math.floor(
                        positions[sample, k] / mpm_spacing
                    )
                )
                frac[k] = (
                    positions[sample, k] / mpm_spacing
                    - base[k]
                )
                gap = min(frac[k], 1 - frac[k])
                if gap < distance:
                    axis = k
                    distance = gap
                valid = (
                    valid
                    & (base[k] >= 0)
                    & (base[k] + 1 < mpm_nodes)
                )
            if not valid:
                cute.arch.atomic_or(status.iterator, cutlass.Int32(32))
            for corner in cutlass.range_constexpr(4):
                node = cutlass.Int32(0)
                weight = cutlass.Float32(1)
                tangent = cutlass.Int32(0)
                for k in cutlass.range_constexpr(3):
                    bit = cutlass.Int32(0)
                    if k == axis:
                        bit = cutlass.Int32(frac[k] > 0.5)
                    else:
                        bit = corner // 2 if tangent == 0 else corner % 2
                        weight *= (1 - frac[k] if bit == 0 else frac[k])
                        tangent += 1
                    node = node * mpm_nodes + base[k] + bit
                ids[sample, corner] = (node if valid else 0)
                weights[sample, corner] = weight if valid else 0.0


@cute.kernel
def _relax_material(F: cute.Tensor, parameters: cute.Tensor, plastic_volume: cute.Tensor, status: cute.Tensor):
    _block = cute.arch.block_idx()[0]
    for _lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        p = _block * 128 + _lane
        if p < cute.size(F, mode=[0]):
            f, B, U = local_arrays(3, (3, 3))
            e, tau = local_arrays(2)
            for i in cutlass.range_constexpr(3):
                for j in cutlass.range_constexpr(3):
                    f[i, j] = cutlass.Float32(F[p, 3 * i + j])
            J = determinant3(f)
            if J > 0 and J < 1e10:
                for i in cutlass.range_constexpr(3):
                    for j in cutlass.range_constexpr(3):
                        B[i, j] = cutlass.Float32(0)
                        for k in cutlass.range_constexpr(3):
                            B[i, j] += f[i, k] * f[j, k]
                eig3(B, U)
                mean = cute.math.log(J) / 3
                for i in cutlass.range_constexpr(3):
                    e[i] = 0.5 * cute.math.log(max(B[i, i], 1e-20))
                lo = cutlass.Float32(0)
                hi = cutlass.Float32(1)
                a = cutlass.Float32(0)
                if mean < 0:
                    for it in range(25):
                        a = (1.0 if it == 0 else 0.5 * (lo + hi))
                        for i in cutlass.range_constexpr(3):
                            tau[i] = (
                                cutlass.Float32(parameters[0])
                                * (cute.math.exp(2 * (mean + a * (e[i] - mean))) - 1)
                                + cutlass.Float32(parameters[1]) * 3 * mean
                            )
                        tm = (tau[0] + tau[1] + tau[2]) / 3
                        norm = cute.math.sqrt(
                            (tau[0] - tm) * (tau[0] - tm)
                            + (tau[1] - tm) * (tau[1] - tm)
                            + (tau[2] - tm) * (tau[2] - tm)
                        )
                        if norm + cutlass.Float32(parameters[2]) * 3 * tm <= 0:
                            lo = a
                        else:
                            hi = a
                    a = lo
                else:
                    a = cutlass.Float32(0)
                for i in cutlass.range_constexpr(3):
                    for j in cutlass.range_constexpr(3):
                        value = cutlass.Float32(0)
                        for k in cutlass.range_constexpr(3):
                            scale = cute.math.exp(
                                (mean + a * (e[k] - mean) if mean < 0 else 0.0)
                                - e[k]
                            )
                            for row in cutlass.range_constexpr(3):
                                value += U[i, k] * scale * U[row, k] * f[row, j]
                        F[p, 3 * i + j] = value
                if mean >= 0:
                    plastic_volume[p] *= J
            else:
                cute.arch.atomic_or(status.iterator, cutlass.Int32(4))


@cute.kernel
def _unload_particles(x: cute.Tensor, v: cute.Tensor, F: cute.Tensor, G: cute.Tensor, mass: cute.Tensor, volume: cute.Tensor, parameters: cute.Tensor, centers: cute.Tensor, status: cute.Tensor, mpm_nodes: cutlass.Int32, mpm_spacing: cutlass.Float32):
    _block = cute.arch.block_idx()[0]
    for _lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        p = _block * 128 + _lane
        if p < cute.size(x, mode=[0]):
            base = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Int32)
            frac = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
            f, tau = local_arrays(2, (3, 3))
            particle_cell(x, p, base, frac, mpm_spacing=mpm_spacing)
            for i in cutlass.range_constexpr(3):
                for j in cutlass.range_constexpr(3):
                    f[i, j] = cutlass.Float32(F[p, 3 * i + j])
            J = determinant3(f)
            valid = cutlass.Boolean((J > 0) & (J < 1e10))
            for k in cutlass.range_constexpr(3):
                valid = (
                    valid
                    & (base[k] >= 0)
                    & (base[k] + 1 < (mpm_nodes - 1))
                )
            if valid:
                for i in cutlass.range_constexpr(3):
                    for j in cutlass.range_constexpr(3):
                        tau[i, j] = (cutlass.Float32(parameters[1]) * cute.math.log(J) - cutlass.Float32(parameters[0])
                                     if i == j else 0.0)
                        for k in cutlass.range_constexpr(3):
                            tau[i, j] += cutlass.Float32(parameters[0]) * f[i, k] * f[j, k]
                for corner in cutlass.range_constexpr(8):
                    bits = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Int32)
                    bits[0], bits[1], bits[2] = (
                        corner // 4,
                        corner // 2 % 2,
                        corner % 2,
                    )
                    w = cutlass.Float32(1.0)
                    d = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                    for k in cutlass.range_constexpr(3):
                        w *= (1 - frac[k] if bits[k] == 0 else frac[k])
                        d[k] = (
                            base[k] + bits[k] + 0.5
                        ) * mpm_spacing - cutlass.Float32(x[p, k])
                    c = (
                        (
                            (base[0] + bits[0]) * (mpm_nodes - 1)
                            + base[1]
                            + bits[1]
                        )
                        * (mpm_nodes - 1)
                        + base[2]
                        + bits[2]
                    )
                    cute.arch.atomic_add(centers.iterator + c * cute.get(centers.stride, mode=[0]) + 0 * cute.get(centers.stride, mode=[1]), w * cutlass.Float32(mass[p]))
                    cute.arch.atomic_add(centers.iterator + c * cute.get(centers.stride, mode=[0]) + 1 * cute.get(centers.stride, mode=[1]), w * cutlass.Float32(volume[p]))
                    for i in cutlass.range_constexpr(3):
                        velocity = cutlass.Float32(v[p, i])
                        for j in cutlass.range_constexpr(3):
                            velocity += cutlass.Float32(G[p, 3 * i + j]) * d[j]
                            cute.arch.atomic_add(centers.iterator + c * cute.get(centers.stride, mode=[0]) + (5 + 3 * i + j) * cute.get(centers.stride, mode=[1]),
                                w * cutlass.Float32(mass[p]) * cutlass.Float32(G[p, 3 * i + j]),
                            )
                            cute.arch.atomic_add(centers.iterator + c * cute.get(centers.stride, mode=[0]) + (14 + 3 * i + j) * cute.get(centers.stride, mode=[1]),
                                w * cutlass.Float32(volume[p]) * tau[i, j],
                            )
                        cute.arch.atomic_add(centers.iterator + c * cute.get(centers.stride, mode=[0]) + (2 + i) * cute.get(centers.stride, mode=[1]),
                            w * cutlass.Float32(mass[p]) * velocity,
                        )
            else:
                cute.arch.atomic_or(status.iterator, cutlass.Int32(1))


@cute.kernel
def _update_centers(centers: cute.Tensor, stretch: cute.Tensor, parameters: cute.Tensor):
    _block = cute.arch.block_idx()[0]
    for _lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        c = _block * 128 + _lane
        if c < cute.size(centers, mode=[0]):
            for i in cutlass.range_constexpr(3):
                for j in cutlass.range_constexpr(3):
                    stretch[c, 3 * i + j] = cutlass.Float32(i == j)
            if cutlass.Float32(centers[c, 0]) > 0:
                for k in cutlass.range_constexpr(12):
                    centers[c, 2 + k] = cutlass.Float32(centers[c, 2 + k]) / cutlass.Float32(centers[c, 0])
                if cutlass.Float32(parameters[0]) == 0:
                    mean_stress = (
                        cutlass.Float32(centers[c, 14])
                        + cutlass.Float32(centers[c, 18])
                        + cutlass.Float32(centers[c, 22])
                    ) / (3 * cutlass.Float32(centers[c, 1]))
                    stretch_value = cute.math.exp(mean_stress / (3 * cutlass.Float32(parameters[1])))
                    for k in cutlass.range_constexpr(3):
                        stretch[c, 4 * k] = stretch_value
                else:
                    A, U = local_arrays(2, (3, 3))
                    for i in cutlass.range_constexpr(3):
                        for j in cutlass.range_constexpr(3):
                            A[i, j] = (
                                cutlass.Float32(centers[c, 14 + 3 * i + j])
                                / cutlass.Float32(centers[c, 1])
                            )
                    eig3(A, U)
                    high = cutlass.Float32(min(A[0, 0], min(A[1, 1], A[2, 2]))
                        + cutlass.Float32(parameters[0]),
                    )
                    low = cutlass.Float32(-max(
                            abs(A[0, 0]),
                            max(abs(A[1, 1]), abs(A[2, 2])),
                        )
                        - cutlass.Float32(parameters[0])
                        - cutlass.Float32(parameters[1]),
                    )
                    z = cutlass.Float32(0.0)
                    for iteration in range(40):
                        z = (low + high) * 0.5
                        value = cutlass.Float32(-2 * z / cutlass.Float32(parameters[1])
                        )
                        for k in cutlass.range_constexpr(3):
                            value += cute.math.log(
                                max(
                                    (A[k, k] + cutlass.Float32(parameters[0]) - z)
                                    / cutlass.Float32(parameters[0]),
                                    1e-30,
                                )
                            )
                        if value > 0:
                            low = z
                        else:
                            high = z
                    for i in cutlass.range_constexpr(3):
                        for j in cutlass.range_constexpr(3):
                            value = cutlass.Float32(0.0)
                            for k in cutlass.range_constexpr(3):
                                value += (
                                    U[i, k]
                                    * cute.math.sqrt(
                                        max(
                                            (A[k, k] + cutlass.Float32(parameters[0]) - z)
                                            / cutlass.Float32(parameters[0]),
                                            1e-30,
                                        )
                                    )
                                    * U[j, k]
                                )
                            stretch[c, 3 * i + j] = value


@cute.kernel
def _update_nodes(centers: cute.Tensor, grid_mass: cute.Tensor, target: cute.Tensor, grid_v: cute.Tensor, mpm_nodes: cutlass.Int32, mpm_spacing: cutlass.Float32, mpm_dt: cutlass.Float32, mpm_boundary: cutlass.Int32, mpm_gravity_x: cutlass.Float32, mpm_gravity_y: cutlass.Float32, mpm_gravity_z: cutlass.Float32):
    nc = mpm_nodes - 1
    block = cute.arch.block_idx()[0]
    for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        node = block * 128 + lane
        if node < cute.size(grid_mass, mode=[0]):
            x, y, z = (
                node // (mpm_nodes * mpm_nodes),
                node // mpm_nodes % mpm_nodes,
                node % mpm_nodes,
            )
            mass = cutlass.Float32(0.0)
            momentum = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
            for i in cutlass.range_constexpr(3):
                momentum[i] = cutlass.Float32(0)
            for corner in cutlass.range_constexpr(8):
                bx, by, bz = corner // 4, corner // 2 % 2, corner % 2
                cx, cy, cz = x - bx, y - by, z - bz
                if (
                    cx >= 0
                    and cy >= 0
                    and cz >= 0
                    and cx < nc
                    and cy < nc
                    and cz < nc
                ):
                    c = (cx * nc + cy) * nc + cz
                    mass += cutlass.Float32(centers[c, 0]) / 8
                    for i in cutlass.range_constexpr(3):
                        speed = centers[
                            c, 2 + i
                        ] + mpm_spacing * (
                            cutlass.Float32(centers[c, 5 + 3 * i]) * (bx - 0.5)
                            + cutlass.Float32(centers[c, 6 + 3 * i]) * (by - 0.5)
                            + cutlass.Float32(centers[c, 7 + 3 * i]) * (bz - 0.5)
                        )
                        momentum[i] += cutlass.Float32(centers[c, 0]) * speed / 8
            grid_mass[node] = mass
            fixed = (
                x < mpm_boundary
                or y < mpm_boundary
                or z < mpm_boundary
                or x >= mpm_nodes - mpm_boundary
                or y >= mpm_nodes - mpm_boundary
                or z >= mpm_nodes - mpm_boundary
            )
            for i in cutlass.range_constexpr(3):
                speed = (momentum[i] / max(mass, 1e-30) + mpm_dt
                         * (mpm_gravity_x if i == 0 else
                            mpm_gravity_y if i == 1 else mpm_gravity_z)
                         if mass > 0 else 0.0)
                target[node, i] = speed
                grid_v[node, i] = (0.0 if fixed else speed)


@cute.kernel
def _load_grid_centers(grid_v: cute.Tensor, loaded: cute.Tensor, mpm_nodes: cutlass.Int32, mpm_spacing: cutlass.Float32):
    nc = mpm_nodes - 1
    block = cute.arch.block_idx()[0]
    for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        c = block * 128 + lane
        if c < cute.size(loaded, mode=[0]):
            x, y, z = c // (nc * nc), c // nc % nc, c % nc
            for k in cutlass.range_constexpr(12):
                loaded[c, k] = cutlass.Float32(0)
            for corner in cutlass.range_constexpr(8):
                bx, by, bz = corner // 4, corner // 2 % 2, corner % 2
                node = (
                    ((x + bx) * mpm_nodes + y + by)
                    * mpm_nodes
                    + z
                    + bz
                )
                for i in cutlass.range_constexpr(3):
                    loaded[c, i] = cutlass.Float32(loaded[c, i]) + cutlass.Float32(grid_v[node, i]) / 8
                    loaded[c, 3 + 3 * i] += (
                        cutlass.Float32(grid_v[node, i])
                        * (2 * bx - 1)
                        / (4 * mpm_spacing)
                    )
                    loaded[c, 4 + 3 * i] += (
                        cutlass.Float32(grid_v[node, i])
                        * (2 * by - 1)
                        / (4 * mpm_spacing)
                    )
                    loaded[c, 5 + 3 * i] += (
                        cutlass.Float32(grid_v[node, i])
                        * (2 * bz - 1)
                        / (4 * mpm_spacing)
                    )


@cute.kernel
def _load_particles(particle_contacts: cutlass.Constexpr, x: cute.Tensor, v: cute.Tensor, F: cute.Tensor, G: cute.Tensor, loaded: cute.Tensor, status: cute.Tensor, embedding_positions: Optional[cute.Tensor], volume_only: cutlass.Boolean, mpm_nodes: cutlass.Int32, mpm_spacing: cutlass.Float32, mpm_dt: cutlass.Float32):
    block = cute.arch.block_idx()[0]
    for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        p = block * 128 + lane
        if p < cute.size(x, mode=[0]):
            base = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Int32)
            frac = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
            valid = cutlass.Int32(1)
            particle_cell(x, p, base, frac, mpm_spacing=mpm_spacing)
            for k in cutlass.range_constexpr(3):
                if base[k] < 0 or base[k] + 1 >= (mpm_nodes - 1):
                    valid = 0
            if valid != 0:
                values = cute.make_rmem_tensor(cute.make_layout((12,)), cutlass.Float32)
                newF = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
                for k in cutlass.range_constexpr(12):
                    values[k] = cutlass.Float32(0)
                for corner in cutlass.range_constexpr(8):
                    bx, by, bz = corner // 4, corner // 2 % 2, corner % 2
                    c = (
                        (
                            (base[0] + bx) * (mpm_nodes - 1)
                            + base[1]
                            + by
                        )
                        * (mpm_nodes - 1)
                        + base[2]
                        + bz
                    )
                    w = (
                        (1 - frac[0] if bx == 0 else frac[0])
                        * (1 - frac[1] if by == 0 else frac[1])
                        * (1 - frac[2] if bz == 0 else frac[2])
                    )
                    for k in cutlass.range_constexpr(12):
                        values[k] += w * cutlass.Float32(loaded[c, k])
                for i in cutlass.range_constexpr(3):
                    for j in cutlass.range_constexpr(3):
                        newF[i, j] = cutlass.Float32(F[p, 3 * i + j])
                        for k in cutlass.range_constexpr(3):
                            newF[i, j] += (
                                mpm_dt
                                * values[3 + 3 * i + k]
                                * cutlass.Float32(F[p, 3 * k + j])
                            )
                J = determinant3(newF)
                if J > 0 and J < 1e10:
                    for i in cutlass.range_constexpr(3):
                        if cutlass.const_expr(particle_contacts):
                            assert embedding_positions is not None
                            v[p, i] = (
                                cutlass.Float32(embedding_positions[p, i])
                                - cutlass.Float32(x[p, i])
                            ) / mpm_dt
                            x[p, i] = cutlass.Float32(embedding_positions[p, i])
                        else:
                            v[p, i] = values[i]
                            x[p, i] += mpm_dt * values[i]
                        if (
                            cutlass.Float32(x[p, i]) < 0.5 * mpm_spacing
                            or cutlass.Float32(x[p, i])
                            >= ((mpm_nodes - 1) - 0.5)
                            * mpm_spacing
                        ):
                            cute.arch.atomic_or(status.iterator, cutlass.Int32(2))
                        for j in cutlass.range_constexpr(3):
                            if volume_only:
                                F[p, 3 * i + j] = cute.math.pow(J, 1.0 / 3.0) if i == j else 0.0
                            else:
                                F[p, 3 * i + j] = newF[i, j]
                            G[p, 3 * i + j] = values[3 + 3 * i + j]
                else:
                    cute.arch.atomic_or(status.iterator, cutlass.Int32(4))
            else:
                cute.arch.atomic_or(status.iterator, cutlass.Int32(1))


@cute.kernel
def _update_particles(plastic: cutlass.Constexpr, x: cute.Tensor, v: cute.Tensor, F: cute.Tensor, G: cute.Tensor, volume: cute.Tensor, mass: cute.Tensor, raw_material: cute.Tensor, status: cute.Tensor, plastic_volume: Optional[cute.Tensor], determinant: cute.Tensor, report: cutlass.Boolean, mpm_nodes: cutlass.Int32, mpm_spacing: cutlass.Float64):
    n = cute.size(x, mode=[0])
    h = mpm_spacing
    nn = mpm_nodes
    block = cute.arch.block_idx()[0]
    index = block * 128 + cute.arch.thread_idx()[0]
    if index < n:
        valid = cutlass.Boolean(True)
        f = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
        for k in cutlass.range_constexpr(3):
            coordinate = cutlass.Float32(x[index, k])
            valid = valid and cute.math.isfinite(coordinate) and cute.math.isfinite(cutlass.Float32(v[index, k]))
            if not report:
                upper = nextafter(
                    cutlass.Float32((nn - cutlass.Float64(1.5)) * h),
                    -cutlass.Float32(float("inf")),
                )
                valid = (
                    valid and coordinate >= cutlass.Float32(cutlass.Float64(0.5) * h) and coordinate <= upper
                )
            for j in cutlass.range_constexpr(3):
                if report:
                    f[k, j] = cutlass.Float32(F[index, 3 * k + j])
                    valid = valid and cute.math.isfinite(f[k, j])
                else:
                    F[index, 3 * k + j] = cutlass.Float32(k == j)
                    G[index, 3 * k + j] = cutlass.Float32(0)
        if report:
            value = cutlass.Float32(determinant3(f))
            if cutlass.const_expr(plastic):
                assert plastic_volume is not None
                value *= cutlass.Float32(plastic_volume[index])
            determinant[index] = value
        else:
            particle_volume = cutlass.Float32(volume[index])
            valid = valid and cute.math.isfinite(particle_volume) and particle_volume > 0
            mass[index] = particle_volume * cutlass.Float32(cutlass.Float64(raw_material[2]))
        if not valid:
            cute.arch.atomic_or(status.iterator, cutlass.Int32(1024))


@variants(())
@cute.jit
def embedding(
    positions: cute.Tensor,
    ids: cute.Tensor,
    weights: cute.Tensor,
    status: cute.Tensor,
    mpm_nodes: cutlass.Int32,
    mpm_spacing: cutlass.Float32,
    stream: cuda.CUstream,
):
    if cute.size(positions, mode=[0]) > 0:
        _embedding(positions, ids, weights, status, mpm_nodes, mpm_spacing).launch(grid=(cute.ceil_div(cute.size(positions, mode=[0]), 128), 1, 1), block=(128, 1, 1), stream=stream)


@variants(())
@cute.jit
def relax_material(
    F: cute.Tensor,
    parameters: cute.Tensor,
    plastic_volume: cute.Tensor,
    status: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(F, mode=[0]) > 0:
        _relax_material(F, parameters, plastic_volume, status).launch(grid=(cute.ceil_div(cute.size(F, mode=[0]), 128), 1, 1), block=(128, 1, 1), stream=stream)


@variants(())
@cute.jit
def unload_particles(
    x: cute.Tensor,
    v: cute.Tensor,
    F: cute.Tensor,
    G: cute.Tensor,
    mass: cute.Tensor,
    volume: cute.Tensor,
    parameters: cute.Tensor,
    centers: cute.Tensor,
    status: cute.Tensor,
    mpm_nodes: cutlass.Int32,
    mpm_spacing: cutlass.Float32,
    stream: cuda.CUstream,
):
    if cute.size(x, mode=[0]) > 0:
        _unload_particles(x, v, F, G, mass, volume, parameters, centers, status, mpm_nodes, mpm_spacing).launch(grid=(cute.ceil_div(cute.size(x, mode=[0]), 128), 1, 1), block=(128, 1, 1), stream=stream)


@variants(())
@cute.jit
def update_centers(
    centers: cute.Tensor,
    stretch: cute.Tensor,
    parameters: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(centers, mode=[0]) > 0:
        _update_centers(centers, stretch, parameters).launch(grid=(cute.ceil_div(cute.size(centers, mode=[0]), 128), 1, 1), block=(128, 1, 1), stream=stream)


@variants(())
@cute.jit
def update_nodes(
    centers: cute.Tensor,
    grid_mass: cute.Tensor,
    target: cute.Tensor,
    grid_v: cute.Tensor,
    mpm_nodes: cutlass.Int32,
    mpm_spacing: cutlass.Float32,
    mpm_dt: cutlass.Float32,
    mpm_boundary: cutlass.Int32,
    mpm_gravity_x: cutlass.Float32,
    mpm_gravity_y: cutlass.Float32,
    mpm_gravity_z: cutlass.Float32,
    stream: cuda.CUstream,
):
    if cute.size(grid_mass, mode=[0]) > 0:
        _update_nodes(centers, grid_mass, target, grid_v, mpm_nodes, mpm_spacing, mpm_dt, mpm_boundary, mpm_gravity_x, mpm_gravity_y, mpm_gravity_z).launch(grid=(cute.ceil_div(cute.size(grid_mass, mode=[0]), 128), 1, 1), block=(128, 1, 1), stream=stream)


@variants(())
@cute.jit
def load_grid_centers(
    grid_v: cute.Tensor,
    loaded: cute.Tensor,
    mpm_nodes: cutlass.Int32,
    mpm_spacing: cutlass.Float32,
    stream: cuda.CUstream,
):
    if cute.size(loaded, mode=[0]) > 0:
        _load_grid_centers(grid_v, loaded, mpm_nodes, mpm_spacing).launch(grid=(cute.ceil_div(cute.size(loaded, mode=[0]), 128), 1, 1), block=(128, 1, 1), stream=stream)


@variants((False,), (True,))
@cute.jit
def load_particles(
    particle_contacts: cutlass.Constexpr,
    x: cute.Tensor,
    v: cute.Tensor,
    F: cute.Tensor,
    G: cute.Tensor,
    loaded: cute.Tensor,
    status: cute.Tensor,
    embedding_positions: Optional[cute.Tensor],
    volume_only: cutlass.Boolean,
    mpm_nodes: cutlass.Int32,
    mpm_spacing: cutlass.Float32,
    mpm_dt: cutlass.Float32,
    stream: cuda.CUstream,
):
    if cute.size(x, mode=[0]) > 0:
        _load_particles(particle_contacts, x, v, F, G, loaded, status, embedding_positions, volume_only, mpm_nodes, mpm_spacing, mpm_dt).launch(grid=(cute.ceil_div(cute.size(x, mode=[0]), 128), 1, 1), block=(128, 1, 1), stream=stream)


@variants((False,), (True,))
@cute.jit
def update_particles(
    plastic: cutlass.Constexpr,
    x: cute.Tensor,
    v: cute.Tensor,
    F: cute.Tensor,
    G: cute.Tensor,
    volume: cute.Tensor,
    mass: cute.Tensor,
    raw_material: cute.Tensor,
    status: cute.Tensor,
    plastic_volume: Optional[cute.Tensor],
    determinant: cute.Tensor,
    report: cutlass.Boolean,
    mpm_nodes: cutlass.Int32,
    mpm_spacing: cutlass.Float64,
    stream: cuda.CUstream,
):
    if cute.size(x, mode=[0]) > 0:
        _update_particles(plastic, x, v, F, G, volume, mass, raw_material, status, plastic_volume, determinant, report, mpm_nodes, mpm_spacing).launch(grid=(cute.ceil_div(cute.size(x, mode=[0]), 128), 1, 1), block=(128, 1, 1), stream=stream)


@cute.kernel
def _initialize_material(raw_material: cute.Tensor, parameters: cute.Tensor,
                         kind: cutlass.Int32, mpm_spacing: cutlass.Float64):
    if cute.arch.thread_idx()[0] == 0:
        young = cutlass.Float64(raw_material[0])
        poisson = cutlass.Float64(raw_material[1])
        density = cutlass.Float64(raw_material[2])
        angle = cutlass.Float64(raw_material[3])
        if kind == 1:
            parameters[0], parameters[1] = cutlass.Float32(0), cutlass.Float32(young)
        else:
            parameters[0] = cutlass.Float32(young / (2 * (1 + poisson)))
            parameters[1] = cutlass.Float32(young * poisson / ((1 + poisson) * (1 - 2 * poisson)))
        sine = cute.math.sin(angle * cutlass.Float64(3.141592653589793 / 180))
        parameters[2] = cutlass.Float32(cute.math.sqrt(cutlass.Float64(2 / 3)) * 2 * sine / (3 - sine))
        parameters[3] = cutlass.Float32(density * mpm_spacing * mpm_spacing * mpm_spacing / 8)


@variants(())
@cute.jit
def initialize_material(raw_material: cute.Tensor, parameters: cute.Tensor,
                        kind: cutlass.Int32, mpm_spacing: cutlass.Float64,
                        stream: cuda.CUstream):
    _initialize_material(raw_material, parameters, kind, mpm_spacing).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=stream)


def aot_exports():
    for function in (embedding, relax_material, unload_particles, update_centers, update_nodes, load_grid_centers, load_particles, update_particles, initialize_material):
        for choices in function.aot_choices:
            suffix = "_" + "_".join(str(choice).lower() for choice in choices) if choices else ""
            yield function, choices, "model_mpm_lite_" + function.__name__ + suffix


def aot_arguments(function, choices):
    stream = make_fake_stream()
    if function is embedding:
        args = (cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Int32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Int32, (cute.sym_int32(),), (1,)), cutlass.Int32(0), cutlass.Float32(0), stream,)
    elif function is relax_material:
        args = (cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(),), (1,)), cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(),), (1,)), cute.runtime.make_fake_tensor(cutlass.Int32, (cute.sym_int32(),), (1,)), stream,)
    elif function is unload_particles:
        args = (cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(),), (1,)), cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(),), (1,)), cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(),), (1,)), cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Int32, (cute.sym_int32(),), (1,)), cutlass.Int32(0), cutlass.Float32(0), stream,)
    elif function is update_centers:
        args = (cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(),), (1,)), stream,)
    elif function is update_nodes:
        args = (cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(),), (1,)), cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cutlass.Int32(0), cutlass.Float32(0), cutlass.Float32(0), cutlass.Int32(0), cutlass.Float32(0), cutlass.Float32(0), cutlass.Float32(0), stream,)
    elif function is load_grid_centers:
        args = (cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cutlass.Int32(0), cutlass.Float32(0), stream,)
    elif function is load_particles:
        args = (*choices, cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Int32, (cute.sym_int32(),), (1,)), (cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)) if choices[0] else None), cutlass.Boolean(0), cutlass.Int32(0), cutlass.Float32(0), cutlass.Float32(0), stream,)
    elif function is update_particles:
        args = (*choices, cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(),), (1,)), cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(),), (1,)), cute.runtime.make_fake_tensor(cutlass.Float64, (cute.sym_int32(),), (1,)), cute.runtime.make_fake_tensor(cutlass.Int32, (cute.sym_int32(),), (1,)), (cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(),), (1,)) if choices[0] else None), cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(),), (1,)), cutlass.Boolean(0), cutlass.Int32(0), cutlass.Float64(0), stream,)
    elif function is initialize_material:
        args = (cute.runtime.make_fake_tensor(cutlass.Float64, (cute.sym_int32(),), (1,)),
                cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(),), (1,)),
                cutlass.Int32(0), cutlass.Float64(0), stream)
    else:
        raise ValueError("Unknown MPM export")
    return args
