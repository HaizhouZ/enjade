"""GPU incidence and attribute updates for local mesh edits."""

import cutlass
from cutlass import cute

from enjade.aot.declarations import kernel_exports, tensor_arguments, worker_kernel


@cute.kernel
def _proxy_index(ranges: cute.Tensor, ids: cute.Tensor, rows: cute.Tensor, status: cute.Tensor,
                 particles: cutlass.Int32, workers: cutlass.Int32):
    """Validate the ordered particle partition and invert the exposed prefix once per layout."""
    I = cutlass.Int32
    tid = 128*cute.arch.block_idx()[0]+cute.arch.thread_idx()[0]
    for g in range(tid, cute.size(ranges)//3, workers*128):
        a, b, n = ranges[3*g], ranges[3*g+1], ranges[3*g+2]
        last = I(0)
        if g > 0:
            last = ranges[3*g-2]
        if a < last or a >= b or b > particles or n <= 0:
            cute.arch.atomic_or(status.iterator, I(1))
        else:
            cute.arch.atomic_add(status.iterator+1, b-a)
            old = cute.arch.atomic_add(status.iterator+2, n)
            if old > 2147483647-n:
                cute.arch.atomic_or(status.iterator, I(1))
    for i in range(tid, cute.size(ids), workers*128):
        p = ids[i]
        prior = I(-1)
        if i > 0:
            prior = ids[i-1]
        if p <= prior or p < 0 or p >= particles:
            cute.arch.atomic_or(status.iterator, I(2))
        else:
            lo, hi = I(0), cute.size(ranges)//3
            while lo < hi:
                k = (lo+hi)//2
                if ranges[3*k+1] <= p:
                    lo = k+1
                else:
                    hi = k
            if lo < cute.size(ranges)//3:
                if ranges[3*lo] <= p:
                    cute.arch.atomic_or(status.iterator, I(4))
            rows[p] = i


@cute.kernel
def _copies(labels: cute.Tensor, counts: cute.Tensor, pairs: cute.Tensor, workers: cutlass.Int32):
    """Sum squared multiplicities without downloading the material chart."""
    tid = 128*cute.arch.block_idx()[0]+cute.arch.thread_idx()[0]
    total = cutlass.Float64(0)
    for i in range(tid, cute.size(labels), workers*128):
        before = cute.arch.atomic_add(counts.iterator+labels[i], cutlass.Int32(1))
        total += 2.0*cutlass.Float64(before)+1.0
    if total > 0:
        cute.arch.atomic_add(pairs.iterator, total)


@cute.kernel
def _partition(queue: cute.Tensor, sides: cute.Tensor, cells: cute.Tensor, local: cute.Tensor,
               offsets: cute.Tensor, stops: cute.Tensor, entries: cute.Tensor, weights: cute.Tensor,
               events: cute.Tensor, count: cute.Tensor, changed: cute.Tensor, fractions: cute.Tensor,
               first: cutlass.Int32, width: cutlass.Int32, workers: cutlass.Int32):
    """Each queued vertex owns a disjoint interval. A child consumes at least one corner."""
    I, D = cutlass.Int32, cutlass.Float64
    tid = 128*cute.arch.block_idx()[0]+cute.arch.thread_idx()[0]
    for i in range(tid, queue[0], 128*workers):
        v = queue[1+i]
        lo, hi = offsets[v], stops[v]
        left, right = D(0), D(0)
        for j in range(lo, hi):
            corner = entries[j]
            if sides[corner] != 0:
                right += weights[corner//width]
            else:
                left += weights[corner//width]
        if left > 0.0 and right > 0.0:
            slot = cute.arch.atomic_add(events.iterator, I(1))
            child = events[1]+slot
            events[2+slot] = v
            cute.arch.atomic_add(count.iterator, I(1))
            fractions[v] = cutlass.Float32(right/(left+right))
            boundary = lo
            for j in range(lo, hi):
                corner = entries[j]
                if sides[corner] != 0:
                    cells[corner] = first+child
                    if first != 0:
                        local[corner] = child
                else:
                    entries[j] = entries[boundary]
                    entries[boundary] = corner
                    boundary += 1
            stops[v], offsets[child], stops[child] = boundary, boundary, hi
            changed[v], changed[child] = I(1), I(1)


@cute.kernel
def _descendants(events: cute.Tensor, mask: cute.Tensor, start: cutlass.Int32, stop: cutlass.Int32,
                 workers: cutlass.Int32):
    """Filter only published children at an explicit named read."""
    tid = 128*cute.arch.block_idx()[0]+cute.arch.thread_idx()[0]
    for i in range(tid, cute.size(mask), 128*workers):
        parent = events[i+2]
        while parent >= events[1]:
            parent = events[parent-events[1]+2]
        mask[i] = cutlass.Int32(parent >= start and parent < stop)


@cute.kernel
def _inherit(events: cute.Tensor, count: cute.Tensor, flags: cute.Tensor, mass: cute.Tensor,
             thickness: cute.Tensor, position: cute.Tensor, velocity: cute.Tensor,
             target: cute.Tensor, force: cute.Tensor, mask: cute.Tensor, fractions: cute.Tensor,
             anchor: cute.Tensor, trial: cute.Tensor, area: cute.Tensor, groups: cute.Tensor,
             starts: cute.Tensor, inc: cute.Tensor, offsets: cute.Tensor, entries: cute.Tensor,
             changed: cute.Tensor, tri_start: cutlass.Int32, workers: cutlass.Int32):
    """Preserve intensive attributes and split extensive quantities by rest measure."""
    tid = 128*cute.arch.block_idx()[0]+cute.arch.thread_idx()[0]
    for slot in range(events[0]-count[0]+tid, events[0], 128*workers):
        v, child = events[2+slot], events[1]+slot
        w = fractions[v]
        if cute.size(area) > 0:
            area[child] = w*area[v]
            area[v] -= area[child]
            groups[child] = groups[v]
            for h in cutlass.range_constexpr(2):
                u = v if h == 0 else child
                start = offsets[u]+tri_start
                starts[u] = start
                inc[start] = entries[offsets[u]]+tri_start
        mass[child] = w*mass[v]
        mass[v] -= mass[child]
        flags[child] = flags[v]
        thickness[child] = thickness[v]
        mask[child] = mask[v]
        for a in cutlass.range_constexpr(3):
            i, j = 3*v+a, 3*child+a
            position[j] = position[i]
            anchor[j], trial[j] = anchor[i], trial[i]
            velocity[j] = velocity[i]
            target[j] = target[i]
            force[j] = w*force[i]
            force[i] -= force[j]
        changed[v], changed[child] = cutlass.Int32(0), cutlass.Int32(0)


@cute.kernel
def _expose(cells: cute.Tensor, offsets: cute.Tensor, stops: cute.Tensor, entries: cute.Tensor,
            events: cute.Tensor, count: cute.Tensor, changed: cute.Tensor, corners: cute.Tensor,
            stencil: cute.Tensor, faces: cute.Tensor, mask: cute.Tensor, dirty: cute.Tensor, queue: cute.Tensor,
            elements: cute.Tensor, triangles: cute.Tensor, fluid: cute.Tensor,
            cache: cute.Tensor,
            first: cutlass.Int32, width: cutlass.Int32, workers: cutlass.Int32):
    """Visit the two stars of each split. The first changed corner owns its cell."""
    I = cutlass.Int32
    tid = 128*cute.arch.block_idx()[0]+cute.arch.thread_idx()[0]
    nf = I(4) if width == 4 else I(1)
    ne = I(6) if width == 4 else I(3)
    for k in range(tid, 2*count[0], 128*workers):
        slot = events[0]-count[0]+k//2
        v = events[slot+2] if k%2 == 0 else events[1]+slot
        for j in range(offsets[v], stops[v]):
            r = entries[j]
            cell = r//width
            owner = cutlass.Boolean(True)
            for h in range(width*cell, r):
                owner = owner and changed[cells[h]-first] == 0
            if owner:
                for h in range(width):
                    c = width*cell+h
                    elements[17*cell+h] = cells[c]
                start = (nf+ne)*cell
                for h in range(nf):
                    i = stencil[start+h]
                    exposed = cutlass.Boolean(True)
                    if width == 4:
                        exposed = corners[6*i+3] < 0
                        for p in cutlass.range_constexpr(3):
                            peer = corners[6*i+3+p]
                            if peer >= 0:
                                exposed = exposed or cells[peer] != cells[corners[6*i+p]]
                    if exposed:
                        for p in cutlass.range_constexpr(3):
                            c = 3*i+p
                            if width == 4:
                                c = corners[6*i+p]
                            u = cells[c]
                            if cute.size(cache) > 0:
                                cute.arch.atomic_exch(cache.iterator+u-first, I(-1))
                            faces[3*i+p] = u
                            if cute.size(triangles) > 0:
                                triangles[3*i+p] = u
                            if cute.size(fluid) > 0:
                                fluid[3*i+p] = u
                            if width == 4:
                                cute.arch.atomic_exch(mask.iterator+u-first, I(1))
                for h in range(ne):
                    e = stencil[start+nf+h]
                    if cute.arch.atomic_exch(dirty.iterator+e, I(1)) == 0:
                        pos = cute.arch.atomic_add(queue.iterator, I(1))
                        queue[1+pos] = e


@cute.kernel
def _surface(faces: cute.Tensor, edges: cute.Tensor, order: cute.Tensor, starts: cute.Tensor,
             slots: cute.Tensor, features: cute.Tensor, changed: cute.Tensor,
             queue: cute.Tensor, dirty: cute.Tensor, public: cute.Tensor,
             first: cutlass.Int32, edge_base: cutlass.Int32, workers: cutlass.Int32):
    """One thread owns the descendants of an original edge. Only splits can add edges."""
    I = cutlass.Int32
    tid = 128*cute.arch.block_idx()[0]+cute.arch.thread_idx()[0]
    for idx in range(tid, queue[0], workers*128):
        i = queue[idx+1]
        dirty[i] = I(0)
        lo, hi = starts[i], starts[i+1]
        # A tet contributes two half-edges per material edge, a shell one.
        copies = cute.size(order)//cute.size(slots)
        start, end = lo//copies, hi//copies
        # Descendants from earlier splits can still carry live contacts.
        # Free only the slots whose endpoints split in this update.
        for k in range(start, end):
            e = slots[k]
            a, b = edges[4*e+2], edges[4*e+3]
            if changed[a-first] != 0 or changed[b-first] != 0:
                edges[4*e+2], edges[4*e+3] = first, first
            edges[4*e], edges[4*e+1] = I(-1), I(-1)
        for j in range(lo, hi):
            r = order[j]
            base = 3*(r//3)
            u, v = faces[r], faces[base+(r+1)%3]
            if u != v:
                opposite = base+(r+2)%3
                e, free = I(-1), I(-1)
                for k in range(start, end):
                    slot = slots[k]
                    a, b = edges[4*slot+2], edges[4*slot+3]
                    if a == b and free < 0:
                        free = slot
                    if (a == u and b == v) or (b == u and a == v):
                        e = slot
                if e < 0:
                    e = free
                    edges[4*e+2], edges[4*e+3] = u, v
                side = I(edges[4*e+2] != u)
                edges[4*e+side] = faces[opposite]
                features[opposite] = edge_base+e
        if cute.size(public) > 0:
            for k in range(start, end):
                e = slots[k]
                for h in cutlass.range_constexpr(4):
                    public[4*e+h] = edges[4*e+h]


@cute.kernel
def _hinge(cells: cute.Tensor, corners: cute.Tensor, elements: cute.Tensor, indices: cute.Tensor,
           queue: cute.Tensor, ids: cute.Tensor, workers: cutlass.Int32):
    """A bending stencil only exists while both triangles share its edge."""
    tid = 128*cute.arch.block_idx()[0]+cute.arch.thread_idx()[0]
    for idx in range(tid, queue[0], workers*128):
        i = ids[queue[1+idx]]
        if i >= 0:
            row = 17*i
            e = elements[row+5]
            if cells[corners[6*i+2]] == cells[corners[6*i+4]] and cells[corners[6*i+3]] == cells[corners[6*i+5]]:
                for j in cutlass.range_constexpr(4):
                    v = cells[corners[6*i+j]]
                    indices[4*e+j], elements[row+j] = v, v
            else:
                elements[row+6] = cutlass.Int32(0)


partition = worker_kernel(_partition, 128)
inherit = worker_kernel(_inherit, 128)
descendants = worker_kernel(_descendants, 128)
expose = worker_kernel(_expose, 128)
surface = worker_kernel(_surface, 128)
hinge = worker_kernel(_hinge, 128)
proxy_index = worker_kernel(_proxy_index, 128)
copies = worker_kernel(_copies, 128)


def aot_exports():
    return kernel_exports("topology", partition, inherit, descendants, expose, surface, hinge, proxy_index, copies)


def aot_arguments(function, choices):
    def layout(name):
        if function is inherit and name in ("mass", "velocity", "force", "target", "thickness",
                                             "position", "anchor", "trial", "area"):
            return 1, "f"
        if name == "fractions":
            return 1, "f"
        return 1, "d" if name in ("weights", "pairs") else "i"
    return tensor_arguments(function, choices, layout)
