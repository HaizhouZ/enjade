__device__ void scaled_corner(Input q, Work *w, int t, int stride) {
    for (int i = t; i < q.rows(); i += stride) {
        NativeRow row(q, i);
        double residual = -row.bound, scale = 0.;
        for (int h = 0; h < row.len; h++) {
            int j;
            double a = row.term(q, h, j);
            residual += a;
            scale = fmax(scale, fabs(a));
        }
        if (!isfinite(residual))
            atomicExch(&w->status, 4);
        if (residual > 1e-10 * scale)
            atomicExch(&w->tight, 1);
    }
}
// The candidate uses an optimum for each affine body followed by independent
// point optima. Nonnegative multipliers give a global upper bound even for
// omitted point-point or body-body rows. Only a closed gap can publish.
constexpr int MaxLocalGroups = N / 3, GroupRows = 192;
struct MeshCertificate {
    int count[MaxLocalGroups], rows[MaxLocalGroups][GroupRows], bad;
    double value[N], reduced[N], rhs, gap;
    int rigid_basis[N];
    double rigid_inverse[N][7], rigid_scale[N];
};
static_assert(sizeof(MeshCertificate) <= 2ull * N * N * sizeof(double));
__host__ __device__ size_t mesh_exchange_bytes(int points) {
    int columns = points < N - 9 ? points + 9 : N;
    size_t inverse_bytes = 2ull * columns * columns * sizeof(double);
    return inverse_bytes > sizeof(MeshCertificate) ? inverse_bytes : sizeof(MeshCertificate);
}
__device__ double mesh_cost(Input q, int j) { return double(q.caps[q.points + 9 + j]) * q.unit_scale[j]; }

__device__ void add_multiplier(Input q, MeshCertificate *cert, int raw, double lambda) {
    if (lambda == 0.)
        return;
    NativeRow row(q, raw);
    atomicAdd(&cert->rhs, lambda * row.bound);
    for (int k = 0; k < row.len; k++) {
        int j;
        double a = row.term(q, k, j);
        if (a)
            atomicAdd(cert->reduced + j - 9, -lambda * a);
    }
}
template <int D>
__device__ double projected_row(Input q, MeshCertificate *cert, int raw, int start, double (&a)[D], double &h) {
    NativeRow row(q, raw);
    h = row.bound;
    for (int k = 0; k < row.len; k++) {
        int j;
        double coeff = row.term(q, k, j);
        if (!coeff)
            continue;
        j -= 9;
        if (j >= start && j < start + D)
            a[j - start] += coeff;
        else
            h -= coeff * cert->value[j];
    }
    double norm = 0.;
#pragma unroll
    for (int j = 0; j < D; j++)
        norm = fmax(norm, fabs(a[j]));
    return norm;
}

template <int D> __device__ void mesh_local(Input q, MeshCertificate *cert, int group, int start) {
    constexpr int slots = GroupRows / 32;
    int lane = threadIdx.x % 32;
    int count = cert->count[group];
    if (!count) return; // Its initialized upper corner and zero multipliers already solve this group.
    if (count > GroupRows) {
        if (!lane)
            atomicExch(&cert->bad, 1);
        return;
    }
    double A[slots][D], h[slots], scale[slots];
    int ids[slots];
#pragma unroll
    for (int k = 0; k < slots; k++) {
        int pos = 32 * k + lane;
        ids[k] = pos < count ? cert->rows[group][pos] : -1;
#pragma unroll
        for (int j = 0; j < D; j++)
            A[k][j] = 0.;
        scale[k] = ids[k] >= 0 ? projected_row(q, cert, ids[k], start, A[k], h[k]) : 0.;
    }
    double x[D], inv[D], cost = lane < D ? mesh_cost(q, start + lane) : 0.;
    int basis = q.rows() + start + lane, raw_basis = -1;
    double basis_scale = 1.;
#pragma unroll
    for (int j = 0; j < D; j++) {
        x[j] = 1.;
        inv[j] = double(j == lane);
    }
    bool done = false;
    for (int it = 0; it < 32; it++) {
        Candidate choice = {1.e-10, INT_MAX, -1};
#pragma unroll
        for (int k = 0; k < slots; k++)
            if (ids[k] >= 0 && scale[k] > 0.) {
                double residual = -h[k];
#pragma unroll
                for (int j = 0; j < D; j++)
                    residual += A[k][j] * x[j];
                double score = residual / scale[k];
                if (score > 1.e-10)
                    choice = choose<false>(choice, {score, ids[k], 32 * k + lane});
            }
        if (lane < D) {
            if (x[lane] > 1. + 1.e-10)
                choice = choose<false>(choice, {x[lane] - 1., q.rows() + start + lane, 0});
            if (x[lane] < -1.e-10)
                choice = choose<false>(choice, {-x[lane], q.rows() + q.points + start + lane, 0});
        }
        choice = warp_best<false>(choice);
        if (choice.id == INT_MAX) {
            done = true;
            break;
        }
        double a[D]{}, norm = 1.;
        if (choice.id < q.rows()) {
            // Every projected row already lives in its pricing lane. Keep its
            // source slot static to avoid indexing the register arrays dynamically.
            double picked_norm = 1.;
#pragma unroll
            for (int k = 0; k < slots; ++k) {
                if (choice.owner / 32 == k) {
                    picked_norm = scale[k];
#pragma unroll
                    for (int j = 0; j < D; ++j)
                        a[j] = A[k][j];
                }
            }
            norm = __shfl_sync(~0u, picked_norm, choice.owner % 32);
#pragma unroll
            for (int j = 0; j < D; j++)
                a[j] = __shfl_sync(~0u, a[j], choice.owner % 32) / norm;
        } else {
            int j = choice.id - q.rows();
            a[(j % q.points) - start] = j < q.points ? 1. : -1.;
        }
        double dir = 0.;
#pragma unroll
        for (int j = 0; j < D; j++)
            dir += inv[j] * a[j];
        Candidate ratio = {1.e300, INT_MAX, -1};
        if (lane < D && dir > 1.e-10)
            ratio = {fmax(0., cost) / dir, basis, lane};
        ratio = warp_best<true>(ratio);
        int l = ratio.owner;
        if (l < 0)
            break;
        double denom = __shfl_sync(~0u, dir, l), step = __shfl_sync(~0u, cost, l) / denom;
#pragma unroll
        for (int j = 0; j < D; j++) {
            double t = __shfl_sync(~0u, inv[j], l) / denom;
            inv[j] = lane == l ? t : inv[j] - dir * t;
            x[j] -= choice.value * t;
        }
        if (lane == l) {
            cost = step;
            basis = choice.id;
            raw_basis = choice.id < q.rows() ? choice.id : -1;
            basis_scale = norm;
        } else
            cost -= step * dir;
    }
    if (!done) {
        if (!lane)
            atomicExch(&cert->bad, 1);
        return;
    }
    if (lane < D) {
        int j = start + lane;
        if (!isfinite(x[lane]) || x[lane] < -1.e-9 || x[lane] > 1. + 1.e-9) {
            atomicExch(&cert->bad, 1);
            return;
        }
        cert->value[j] = fmin(1., fmax(0., x[lane]));
        if constexpr (D == 7) {
            cert->rigid_basis[j] = raw_basis;
            cert->rigid_scale[j] = basis_scale;
#pragma unroll
            for (int k = 0; k < 7; k++)
                cert->rigid_inverse[j][k] = inv[k];
        } else if (raw_basis >= 0)
            add_multiplier(q, cert, raw_basis, fmax(0., cost) / basis_scale);
    }
}
__device__ void mesh_certificate(Input q, Work *w, Compact c, float *x, const unsigned *masks, double *buffer) {
    if (!w->n || w->status)
        return;
    q.resolve();
    int nb = (q.points - 3 * q.ns) / 7, groups = q.ns + nb;
    if (q.points > N || groups > MaxLocalGroups || *c.kept == 0)
        return;
    auto *cert = reinterpret_cast<MeshCertificate *>(buffer);
    int t = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
    auto grid = cg::this_grid();
    if (!t) {
        cert->bad = 0;
        cert->rhs = cert->gap = 0.;
    }
    for (int j = t; j < q.points; j += stride) {
        cert->value[j] = 1.;
        cert->reduced[j] = mesh_cost(q, j);
        cert->rigid_basis[j] = -1;
        cert->rigid_scale[j] = 1.;
    }
    for (int j = t; j < groups; j += stride)
        cert->count[j] = 0;
    grid.sync();
    for (int r = t; r < q.rows(); r += stride) {
        if (!(masks[r / 32] & (1u << (r % 32))))
            continue;
        NativeRow row(q, r);
        int soft = -1, body = -1;
        bool cross_point = false, cross_body = false;
        for (int k = 0; k < row.len; k++) {
            int j;
            if (!row.term(q, k, j))
                continue;
            j -= 9;
            if (j < 3 * q.ns) {
                int v = j / 3;
                cross_point |= soft >= 0 && soft != v;
                soft = v;
            } else {
                int b = (j - 3 * q.ns) / 7;
                cross_body |= body >= 0 && body != b;
                body = b;
            }
        }
        int g = soft >= 0 ? (cross_point ? -1 : soft) : body >= 0 && !cross_body ? q.ns + body : -1;
        if (g >= 0) {
            int k = atomicAdd(cert->count + g, 1);
            if (k < GroupRows)
                cert->rows[g][k] = r;
        }
    }
    grid.sync();
    for (int b = t / 32; b < nb; b += stride / 32)
        mesh_local<7>(q, cert, q.ns + b, 3 * q.ns + 7 * b);
    grid.sync();
    for (int v = t / 32; v < q.ns; v += stride / 32)
        mesh_local<3>(q, cert, v, 3 * v);
    grid.sync();
    // Read all conditional rigid costs before applying any rigid multipliers.
    for (int j = 3 * q.ns + t; j < q.points; j += stride) {
        if (cert->rigid_basis[j] < 0)
            continue;
        int start = 3 * q.ns + 7 * ((j - 3 * q.ns) / 7);
        double v = 0.;
        for (int k = 0; k < 7; k++)
            v += cert->rigid_inverse[j][k] * cert->reduced[start + k];
        cert->rigid_scale[j] = fmax(0., v) / cert->rigid_scale[j];
    }
    grid.sync();
    for (int j = 3 * q.ns + t; j < q.points; j += stride)
        if (cert->rigid_basis[j] >= 0)
            add_multiplier(q, cert, cert->rigid_basis[j], cert->rigid_scale[j]);
    for (int r = t; r < q.rows(); r += stride) {
        NativeRow row(q, r);
        double d = -row.bound, scale = 0.;
        for (int k = 0; k < row.len; k++) {
            int j;
            double a = row.term(q, k, j);
            if (a) {
                d += a * cert->value[j - 9];
                scale = fmax(scale, fabs(a));
            }
        }
        if (!isfinite(d) || d > 1.e-10 * scale)
            atomicExch(&cert->bad, 1);
    }
    grid.sync();
    double gap = 0.;
    for (int j = t; j < q.points; j += stride)
        gap += fmax(0., cert->reduced[j]) - mesh_cost(q, j) * cert->value[j];
    for (int off = 16; off; off /= 2)
        gap += __shfl_down_sync(~0u, gap, off);
    if (!(threadIdx.x % 32))
        atomicAdd(&cert->gap, gap);
    grid.sync();
    if (cert->bad || !(fabs(cert->gap + cert->rhs) <= 1.e-9))
        return;
    for (int j = t; j < q.points; j += stride)
        x[9 + j] = float(cert->value[j]);
    if (!t)
        w->stop = 1;
}
