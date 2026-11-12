"""GPU sparse primal operator and RF-PCG for isolated contact comparisons.

B stays in 3x3 BSR storage. J stores only each contact's nonzero 3x3
support blocks. No global matrix, Jacobian, or bulk inverse is materialized.
The CPU reference adapter is not used by this module.
"""
from dataclasses import dataclass

import warp as wp

Mat6 = wp.types.matrix(shape=(6, 6), dtype=wp.float32)
Vec6 = wp.types.vector(length=6, dtype=wp.float32)


@wp.func
def nonzero(h: wp.mat33) -> bool:
    active = bool(False)
    for i in range(3):
        for j in range(3):
            if h[i,j] != 0.0: active = True
    return active


@wp.kernel
def bsr_action(offsets: wp.array(dtype=wp.int32), columns: wp.array(dtype=wp.int32),
               blocks: wp.array(dtype=wp.mat33), x: wp.array(dtype=wp.vec3),
               y: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    value = wp.vec3(0.0)
    for k in range(offsets[i], offsets[i + 1]):
        value += blocks[k] * x[columns[k]]
    y[i] = value


@wp.kernel
def contact_action(offsets: wp.array(dtype=wp.int32), columns: wp.array(dtype=wp.int32),
                   jacobian: wp.array(dtype=wp.mat33), curvature: wp.array(dtype=wp.mat33),
                   x: wp.array(dtype=wp.vec3), y: wp.array(dtype=wp.vec3)):
    row = wp.tid()
    if not nonzero(curvature[row]):return
    delta = wp.vec3(0.0)
    for k in range(offsets[row], offsets[row + 1]):
        delta += jacobian[k] * x[columns[k]]
    force = curvature[row] * delta
    for k in range(offsets[row], offsets[row + 1]):
        wp.atomic_add(y, columns[k], wp.transpose(jacobian[k]) * force)


@wp.kernel
def contact_rhs(offsets: wp.array(dtype=wp.int32), columns: wp.array(dtype=wp.int32),
                jacobian: wp.array(dtype=wp.mat33), force: wp.array(dtype=wp.vec3),
                rhs: wp.array(dtype=wp.vec3)):
    row = wp.tid()
    f=force[row]
    if f[0]==0.0 and f[1]==0.0 and f[2]==0.0:return
    for k in range(offsets[row], offsets[row + 1]):
        wp.atomic_add(rhs, columns[k], wp.transpose(jacobian[k]) * force[row])


def unit_kernels(body_dofs):
    width = wp.constant(body_dofs)
    body_blocks = wp.constant(body_dofs // 3)
    Matrix = wp.types.matrix(shape=(body_dofs, body_dofs), dtype=wp.float32)
    Vector = wp.types.vector(length=body_dofs, dtype=wp.float32)
    @wp.kernel
    def unit_diagonal(offsets: wp.array(dtype=wp.int32), columns: wp.array(dtype=wp.int32),
                      blocks: wp.array(dtype=wp.mat33), soft: int,
                      diagonal: wp.array(dtype=Matrix)):
        unit = wp.tid()
        start = unit
        count = int(1)
        if unit >= soft:
            start = soft + body_blocks * (unit - soft)
            count = body_blocks
        d = Matrix(0.0)
        for i in range(width):
            if i >= 3 * count:
                d[i, i] = 1.0
        for a in range(count):
            for k in range(offsets[start + a], offsets[start + a + 1]):
                b = columns[k] - start
                if b >= 0 and b < count:
                    for i in range(3):
                        for j in range(3):
                            d[3*a+i, 3*b+j] += blocks[k][i, j]
        diagonal[unit] = d


    @wp.kernel
    def contact_diagonal(offsets: wp.array(dtype=wp.int32), columns: wp.array(dtype=wp.int32),
                         jacobian: wp.array(dtype=wp.mat33), curvature: wp.array(dtype=wp.mat33),
                         soft: int, diagonal: wp.array3d(dtype=wp.float32)):
        row = wp.tid()
        if not nonzero(curvature[row]):return
        for a in range(offsets[row], offsets[row + 1]):
            ca = columns[a]
            ua = ca
            ia = int(0)
            if ca >= soft:
                ua = soft + (ca-soft)//body_blocks
                ia = (ca-soft)%body_blocks
            for b in range(offsets[row], offsets[row + 1]):
                cb = columns[b]
                ub = cb
                ib = int(0)
                if cb >= soft:
                    ub = soft + (cb-soft)//body_blocks
                    ib = (cb-soft)%body_blocks
                if ua == ub:
                    block = wp.transpose(jacobian[a]) * curvature[row] * jacobian[b]
                    for i in range(3):
                        for j in range(3):
                            wp.atomic_add(diagonal, ua, 3*ia+i, 3*ib+j, block[i,j])


    @wp.kernel
    def factor_units(diagonal: wp.array(dtype=Matrix), factors: wp.array(dtype=Matrix),
                     error: wp.array(dtype=wp.int32), soft: int):
        unit = wp.tid()
        a = diagonal[unit]
        l = Matrix(0.0)
        valid = bool(True)
        active = int(width)
        if unit < soft: active = 3
        magnitude=float(0.0)
        for i in range(active):
            for j in range(active):magnitude+=wp.abs(a[i,j])
        if magnitude==0.0:
            factors[unit]=l
            return
        for i in range(width): l[i,i]=1.0
        for i in range(active):
            for j in range(i + 1):
                v = a[i, j]
                for k in range(j):
                    v -= l[i, k] * l[j, k]
                if i == j:
                    if v <= 0.0 or not wp.isfinite(v):
                        valid = False
                    l[i, j] = wp.sqrt(wp.max(v, 1.0e-30))
                else:
                    l[i, j] = v / l[j, j]
        factors[unit] = l
        if not valid:
            wp.atomic_add(error, 0, 1)


    @wp.kernel
    def condition(factors: wp.array(dtype=Matrix), soft: int, r: wp.array(dtype=wp.vec3),
                  z: wp.array(dtype=wp.vec3)):
        unit = wp.tid()
        start = unit
        count = int(1)
        if unit >= soft:
            start = soft + body_blocks*(unit-soft)
            count = body_blocks
        l = factors[unit]
        if l[0,0]==0.0:
            for b in range(count):z[start+b]=wp.vec3(0.0)
            return
        v = Vector(0.0)
        for i in range(3*count):
            v[i] = r[start+i//3][i%3]
        for i in range(3*count):
            for j in range(i):
                v[i] -= l[i, j]*v[j]
            v[i] /= l[i, i]
        for k in range(3*count):
            i = 3*count-1-k
            for j in range(i+1, 3*count):
                v[i] -= l[j, i]*v[j]
            v[i] /= l[i, i]
        for b in range(count):
            z[start+b] = wp.vec3(v[3*b], v[3*b+1], v[3*b+2])


    return Matrix, unit_diagonal, contact_diagonal, factor_units, condition


UNIT_KERNELS = {d: unit_kernels(d) for d in (6, 12)}
_, unit_diagonal, contact_diagonal, factor_units, condition = UNIT_KERNELS[6]


@wp.kernel
def dot(a: wp.array(dtype=wp.vec3), b: wp.array(dtype=wp.vec3),
        sums: wp.array(dtype=wp.float32), index: int):
    i = wp.tid()
    wp.atomic_add(sums, index, wp.dot(a[i], b[i]))


@wp.kernel
def seed(sums: wp.array(dtype=wp.float32), h: wp.array(dtype=wp.vec3),
         ah: wp.array(dtype=wp.vec3), b: wp.array(dtype=wp.vec3),
         x: wp.array(dtype=wp.vec3), r: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    scale = float(0.0)
    if sums[0] > 0.0:
        scale = sums[1]/sums[0]
    x[i] = scale*h[i]
    r[i] = b[i]-scale*ah[i]


@wp.kernel
def start_direction(sums: wp.array(dtype=wp.float32), body_count: int,
                    z: wp.array(dtype=wp.vec3), h: wp.array(dtype=wp.vec3),
                    p: wp.array(dtype=wp.vec3), scalars: wp.array(dtype=wp.float32)):
    i = wp.tid()
    threshold = float(0.0)
    if body_count > 0:
        threshold = sums[2]*9.094947017729282e-13
    rho = sums[3]
    if rho <= threshold:
        rho = 0.0
    gamma = float(0.0)
    if sums[0] > 0.0 and rho > 0.0:
        gamma = sums[4]/sums[0]
    p[i] = z[i]-gamma*h[i]
    if i == 0:
        scalars[0] = rho
        scalars[1] = threshold
        scalars[2] = gamma
        scalars[3] = 0.0


@wp.kernel
def direction_action(az: wp.array(dtype=wp.vec3), ah: wp.array(dtype=wp.vec3),
                     ap: wp.array(dtype=wp.vec3), scalars: wp.array(dtype=wp.float32)):
    i = wp.tid()
    value = az[i]+scalars[3]*ap[i]-scalars[2]*ah[i]
    if scalars[0] <= 0.0:
        value = wp.vec3(0.0)
    ap[i] = value


@wp.kernel
def iterate(sums: wp.array(dtype=wp.float32), scalars: wp.array(dtype=wp.float32),
            p: wp.array(dtype=wp.vec3), ap: wp.array(dtype=wp.vec3),
            x: wp.array(dtype=wp.vec3), r: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    alpha = float(0.0)
    if scalars[0] > 0.0 and sums[5] > 0.0:
        alpha = scalars[0]/sums[5]
    x[i] += alpha*p[i]
    r[i] -= alpha*ap[i]


@wp.kernel
def next_direction(sums: wp.array(dtype=wp.float32), scalars: wp.array(dtype=wp.float32),
                   z: wp.array(dtype=wp.vec3), h: wp.array(dtype=wp.vec3),
                   p: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    rho = sums[6]
    if rho <= scalars[1]:
        rho = 0.0
    beta = float(0.0)
    if scalars[0] > 0.0 and sums[5] > 0.0:
        beta = rho/scalars[0]
    gamma = float(0.0)
    if sums[0] > 0.0 and rho > 0.0 and sums[5] > 0.0:
        gamma = (sums[7]+beta*sums[8])/sums[0]
    value = z[i]+beta*p[i]-gamma*h[i]
    if rho <= 0.0:
        value = wp.vec3(0.0)
    p[i] = value


@wp.kernel
def next_scalars(sums: wp.array(dtype=wp.float32), scalars: wp.array(dtype=wp.float32)):
    rho = sums[6]
    if rho <= scalars[1]:
        rho = 0.0
    beta = float(0.0)
    if scalars[0] > 0.0 and sums[5] > 0.0:
        beta = rho/scalars[0]
    gamma = float(0.0)
    if sums[0] > 0.0 and rho > 0.0 and sums[5] > 0.0:
        gamma = (sums[7]+beta*sums[8])/sums[0]
    scalars[0] = rho
    scalars[2] = gamma
    scalars[3] = beta


@wp.kernel
def save_history(p: wp.array(dtype=wp.vec3), scalars: wp.array(dtype=wp.float32),
                 history: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    value = p[i]
    if scalars[0] > 0.0:
        value *=  (1.0 / wp.sqrt(scalars[0]))
    history[i] = value


@wp.kernel
def recover(offsets: wp.array(dtype=wp.int32), columns: wp.array(dtype=wp.int32),
            jacobian: wp.array(dtype=wp.mat33), x: wp.array(dtype=wp.vec3),
            omega: wp.array(dtype=wp.vec3), diagonal: wp.array(dtype=wp.vec3),
            target: wp.array(dtype=wp.vec3), dual: wp.array(dtype=wp.vec3)):
    row = wp.tid()
    delta = wp.vec3(0.0)
    for k in range(offsets[row], offsets[row+1]):
        delta += jacobian[k]*x[columns[k]]
    dual[row] = wp.cw_div(target[row]-wp.cw_mul(omega[row], delta), diagonal[row])


@dataclass
class BlockRows:
    offsets: wp.array
    columns: wp.array
    values: wp.array

    @property
    def count(self):
        return self.offsets.size-1


def matrix_view(array, width):
    return wp.array(ptr=array.ptr,shape=(array.size,width,width),dtype=wp.float32,device=array.device,copy=False)


class PrimalPCG:
    """Fixed-budget RF-PCG. All mutable data and reductions remain on GPU.

    RF uses the native direction/history recurrence and consumes one of the
    iteration slots. A graph captures the fixed launch schedule, not data.
    The caller owns frame resets and contact projection/lifetime semantics.
    """
    def __init__(self, bulk, contacts, curvature, soft, bodies, iterations=10,
                 residual_forwarding=True, stream=None, extra_terms=(), body_dofs=6):
        self.bulk, self.contacts, self.curvature = bulk, contacts, curvature
        self.terms = ((contacts,curvature),)+extra_terms
        self.soft, self.bodies = soft, bodies
        self.n = soft+(body_dofs//3)*bodies
        self.matrix_type, self.unit_diagonal, self.contact_diagonal, self.factor_units, self.condition = UNIT_KERNELS[body_dofs]
        if self.n != bulk.count or iterations < 1:
            raise ValueError('Invalid primal dimensions or iteration budget')
        self.iterations, self.rf = iterations, residual_forwarding
        self.stream = stream or wp.get_stream(bulk.values.device)
        device = bulk.values.device
        self.rhs = wp.zeros(self.n, dtype=wp.vec3, device=device)
        self.x = wp.zeros_like(self.rhs)
        self.r = wp.zeros_like(self.rhs)
        self.z = wp.zeros_like(self.rhs)
        self.p = wp.zeros_like(self.rhs)
        self.az = wp.zeros_like(self.rhs)
        self.ap = wp.zeros_like(self.rhs)
        self.history = wp.zeros_like(self.rhs)
        self.ah = wp.zeros_like(self.rhs)
        self.diagonal = wp.zeros(soft+bodies, dtype=self.matrix_type, device=device)
        self.diagonal_values = matrix_view(self.diagonal,body_dofs)
        self.factors = wp.empty_like(self.diagonal)
        self.error = wp.zeros(1, dtype=wp.int32, device=device)
        self.sums = wp.zeros(9, device=device)
        self.scalars = wp.zeros(4, device=device)
        self.graph = None

    def launch(self, kernel, count, *args):
        if count:
            wp.launch(kernel, count, inputs=list(args), stream=self.stream)

    def action(self, x, y):
        b = self.bulk
        self.launch(bsr_action, self.n, b.offsets, b.columns, b.values, x, y)
        for c,h in self.terms:
            self.launch(contact_action, c.count, c.offsets, c.columns, c.values,h,x,y)

    def precondition(self):
        self.launch(self.condition, self.soft+self.bodies, self.factors, self.soft, self.r, self.z)

    def reduction(self, a, b, index):
        self.sums[index:index+1].zero_()
        self.launch(dot, self.n, a, b, self.sums, index)

    def enqueue(self):
        b = self.bulk
        self.launch(self.unit_diagonal, self.soft+self.bodies, b.offsets, b.columns, b.values,
                    self.soft, self.diagonal)
        for c,h in self.terms:
            self.launch(self.contact_diagonal,c.count,c.offsets,c.columns,c.values,h,self.soft,self.diagonal_values)
        self.launch(self.factor_units, self.soft+self.bodies, self.diagonal, self.factors, self.error, self.soft)
        if not self.rf:
            self.history.zero_()
        self.action(self.history, self.ah)
        wp.copy(self.r, self.rhs, stream=self.stream)
        self.precondition()
        self.reduction(self.history, self.ah, 0)
        self.reduction(self.history, self.rhs, 1)
        self.reduction(self.r, self.z, 2)
        self.launch(seed, self.n, self.sums, self.history, self.ah, self.rhs, self.x, self.r)
        self.precondition()
        self.reduction(self.r, self.z, 3)
        self.reduction(self.ah, self.z, 4)
        self.launch(start_direction, self.n, self.sums, self.bodies, self.z,
                    self.history, self.p, self.scalars)
        self.ap.zero_()
        for _ in range(self.iterations-int(self.rf)):
            self.action(self.z, self.az)
            self.launch(direction_action, self.n, self.az, self.ah, self.ap, self.scalars)
            self.reduction(self.p, self.ap, 5)
            self.launch(iterate, self.n, self.sums, self.scalars, self.p, self.ap, self.x, self.r)
            self.precondition()
            self.reduction(self.r, self.z, 6)
            self.reduction(self.ah, self.z, 7)
            self.reduction(self.ah, self.p, 8)
            self.launch(next_direction, self.n, self.sums, self.scalars, self.z, self.history, self.p)
            self.launch(next_scalars, 1, self.sums, self.scalars)
        self.launch(save_history, self.n, self.p, self.scalars, self.history)

    def solve(self):
        if self.graph is None:
            # A CUDA graph cannot be captured on Vertex's default stream.
            # Capture has no executions; replay still uses the caller's stream.
            wp.load_module(module=__name__, device=self.bulk.values.device)
            execution_stream = self.stream
            capture_stream = wp.Stream(self.bulk.values.device)
            try:
                self.stream = capture_stream
                with wp.ScopedStream(capture_stream):
                    with wp.ScopedCapture(stream=capture_stream) as capture:
                        self.enqueue()
                self.graph = capture.graph
            finally:
                self.stream = execution_stream
        with wp.ScopedStream(self.stream):
            wp.capture_launch(self.graph, stream=self.stream)
