"""Restore the common tangential displacement after scalar DAT acceptance."""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
from cutlass import cute
from cutlass.runtime import make_fake_stream

from vertex_lab.aot.declarations import variants
from vertex_lab.common.fields import Field
from vertex_lab.common.math import cross, dot
from vertex_lab.common.views import local_arrays


@cute.kernel
def _clear(heads: cute.Tensor):
    block, w = cute.arch.block_idx()[:2]
    v = block * 128 + cute.arch.thread_idx()[0]
    if v < cute.size(heads, mode=[1]):
        heads[w, v] = -1


@cute.kernel
def _incidence(header: cute.Tensor, heads: cute.Tensor, links: cute.Tensor, status: cute.Tensor):
    block, w = cute.arch.block_idx()[:2]
    lane = cute.arch.thread_idx()[0]
    count = header[w, Field.candidate_count]
    capacity = cute.size(links, mode=[1])
    if block == 0 and lane == 0 and (count < 0 or count > capacity):
        cute.arch.atomic_or(status.iterator + w * status.stride[0] + 2, cutlass.Int32(32))
    for pair in cutlass.range(block * 128 + lane, min(count, capacity), cute.arch.grid_dim()[0] * 128):
        for h in cutlass.range_constexpr(4):
            v = header[w, header[w, Field.dat_candidates] + 5 * pair + 1 + h]
            if v >= 0 and v < cute.size(heads, mode=[1]):
                links[w, pair, h] = cute.arch.atomic_exch(
                    heads.iterator + w * heads.stride[0] + v, cutlass.Int32(4 * pair + h))


@cute.jit
def _greater(a, b):
    return (a[0] > b[0] or (a[0] == b[0] and
            (a[1] > b[1] or (a[1] == b[1] and a[2] > b[2]))))


@cute.kernel
def _project(header: cute.Tensor, geometry: cute.Tensor, table: cute.Tensor, heads: cute.Tensor,
             links: cute.Tensor, delta: cute.Tensor, factors: cute.Tensor, caps: cute.Tensor,
             status: cute.Tensor, tolerance: cutlass.Float32):
    block, w = cute.arch.block_idx()[:2]
    v = block * 128 + cute.arch.thread_idx()[0]
    if v < cute.size(delta, mode=[1]):
        alpha = min(factors[w, v], caps[w, v])
        factors[w, v] = alpha
        if not cute.math.isfinite(alpha) or alpha < 0 or alpha > 1:
            cute.arch.atomic_or(status.iterator + w * status.stride[0] + 2, cutlass.Int32(32))
        elif alpha < 1:
            seed, tangent, normal, direction, d, extra = local_arrays(6, (3,), cutlass.Float32)
            for k in cutlass.range_constexpr(3):
                seed[k], tangent[k], extra[k] = 0., 0., 0.
                d[k] = delta[w, v, k]
            mask = header[w, Field.collision_vertex_mask]
            planes = cute.size(table, mode=[1])
            if mask != 0:
                if header[w, mask + v] == 0:
                    planes = 0
            rank = cutlass.Int32(0)
            valid = cutlass.Boolean(True)
            best = cutlass.Float32(0)
            # Deterministic seed and widest cross product, regardless of the
            # order in which incident mesh candidates entered the list.
            for phase in cutlass.range_constexpr(3):
                link = heads[w, v]
                plane = cutlass.Int32(0)
                while link >= 0 or plane < planes:
                    if link >= 0:
                        pair, h = link // 4, link % 4
                        for k in cutlass.range_constexpr(3):
                            normal[k] = geometry[w, pair, k]
                        link = links[w, pair, h]
                    else:
                        for k in cutlass.range_constexpr(3):
                            normal[k] = table[w, plane, k]
                        plane += 1
                    length2 = dot(normal, normal)
                    if length2 <= 0 or not cute.math.isfinite(length2):
                        valid = False
                    else:
                        length = cute.math.sqrt(length2)
                        for k in cutlass.range_constexpr(3):
                            normal[k] /= length
                        if cutlass.const_expr(phase == 0):
                            if rank == 0 or _greater(normal, seed):
                                for k in cutlass.range_constexpr(3):
                                    seed[k] = normal[k]
                                rank = 1
                        elif cutlass.const_expr(phase == 1):
                            cross(seed, normal, direction)
                            score = dot(direction, direction)
                            if score > best or (score == best and _greater(direction, tangent)):
                                best = score
                                for k in cutlass.range_constexpr(3):
                                    tangent[k] = direction[k]
                        else:
                            if rank == 2 and abs(dot(normal, tangent)) > 8 * 1.1920929e-7:
                                rank = 3
                            # This point may alter a two-end row. Reserve half
                            # its roundoff allowance for the other endpoint.
                            if abs(dot(normal, extra)) * length > tolerance * .5:
                                rank = 3
                if cutlass.const_expr(phase == 1):
                    if best > (8 * 1.1920929e-7) ** 2:
                        rank = 2
                        for k in cutlass.range_constexpr(3):
                            tangent[k] /= cute.math.sqrt(best)
                    component = dot(d, seed) if rank == 1 else dot(d, tangent)
                    for k in cutlass.range_constexpr(3):
                        free = d[k]
                        if rank == 1:
                            free -= component * seed[k]
                        elif rank == 2:
                            free = component * tangent[k]
                        extra[k] = (1.0 - alpha) * free
            if not valid:
                cute.arch.atomic_or(status.iterator + w * status.stride[0] + 2, cutlass.Int32(32))
            elif rank < 3:
                for k in cutlass.range_constexpr(3):
                    delta[w, v, k] = d[k] if rank == 0 else cute.math.fma(alpha, d[k], extra[k])
                factors[w, v] = 1.0


@variants(())
@cute.jit
def project(header: cute.Tensor, geometry: cute.Tensor, table: cute.Tensor, heads: cute.Tensor,
            links: cute.Tensor, delta: cute.Tensor, factors: cute.Tensor, caps: cute.Tensor,
            status: cute.Tensor, tolerance: cutlass.Float32, stream: cuda.CUstream):
    worlds = cute.size(heads, mode=[0])
    points = [cute.ceil_div(cute.size(heads, mode=[1]), 128), worlds, 1]
    pairs = [min(128, max(1, cute.ceil_div(cute.size(links, mode=[1]), 128))), worlds, 1]
    _clear(heads).launch(grid=points, block=[128, 1, 1], stream=stream)
    _incidence(header, heads, links, status).launch(grid=pairs, block=[128, 1, 1], stream=stream)
    _project(header, geometry, table, heads, links, delta, factors, caps, status, tolerance).launch(
        grid=points, block=[128, 1, 1], stream=stream)


@cute.kernel
def _coverage(delta: cute.Tensor, bounds: cute.Tensor, ns: cutlass.Int32):
    block, w = cute.arch.block_idx()[:2]
    v = block * 128 + cute.arch.thread_idx()[0]
    if v < ns:
        norm2 = cutlass.Float32(0)
        for k in cutlass.range_constexpr(3):
            norm2 = cute.math.fma(delta[w, v, k], delta[w, v, k], norm2,
                                  rounding=cute.math.RoundingMode.UP)
        radius = cute.math.sqrt(norm2, rounding=cute.math.RoundingMode.UP)
        bounds[w, v, 3] = 8.0 * radius
        bounds[w, v, 4] = radius


@variants(())
@cute.jit
def coverage(delta: cute.Tensor, bounds: cute.Tensor, ns: cutlass.Int32, stream: cuda.CUstream):
    _coverage(delta, bounds, ns).launch(grid=[cute.ceil_div(ns, 128), cute.size(delta, mode=[0]), 1],
                                        block=[128, 1, 1], stream=stream)


def aot_exports():
    for function in (project, coverage):
        yield function, (), "point_normal_dat_" + function.__name__


def aot_arguments(function, choices):
    def tensor(dtype, rank):
        return cute.runtime.make_fake_tensor(dtype, tuple(cute.sym_int32() for _ in range(rank)),
            tuple(cute.sym_int64() for _ in range(rank - 1)) + (1,))
    f, i = cutlass.Float32, cutlass.Int32
    if function is coverage:
        return (tensor(f, 3), tensor(f, 3), i(1), make_fake_stream())
    return (tensor(i, 2), tensor(f, 3), tensor(f, 3), tensor(i, 2), tensor(i, 3),
            tensor(f, 3), tensor(f, 2), tensor(f, 2), tensor(i, 2), f(0), make_fake_stream())
