// Experimental bounded admission for the native two-direction spatial LP.
#pragma once
namespace dat_admission {
enum Decision { working_set, full_batch, certified, measure_groups };
// Compose upper bounds x_j <= gain*x_k + bias by pointer doubling. Any
// subset of valid bounds is safe; publication requires ALL original rows.
__device__ bool certified_corner(Input q, float *output, const float *cap, double tolerance, int capacity,
                                 int &passes) {
    const int m = *q.mixed_count, n = q.points, t = threadIdx.x;
    if (m > 1024 || m <= 0 || m > capacity || n < 1 || n > 4096)
        return false;
    __shared__ int leader[4096], parent[1024];
    __shared__ double upper[1024], gain[1024], bias[1024];
    const float *cost = cap + n + 9;
    bool bad = false, miss = false;
    for (int j = t; j < n; j += blockDim.x) {
        leader[j] = INT_MAX;
        bad |= !(cap[j] >= 0 && isfinite(cap[j]) && cost[j] >= 0 && isfinite(cost[j]));
    }
    __syncthreads();
    int pred[4];
    for (int k = 0; k < 4; k++) {
        int i = t + 256 * k;
        pred[k] = -1;
        if (i >= m)
            continue;
        int j = -1, p = -1, positive = 0, negative = 0;
        double a = 0., b = 0., rhs = q.bound[i], excess = -rhs;
        bad |= !isfinite(rhs);
        for (int h = 0; h < 14; h++) {
            double v = q.soft[h * m + i];
            if (v == 0.)
                continue;
            int c = q.spatial_column(i, h);
            bad |= c < 0 || c >= n || !isfinite(v);
            if (c >= 0 && c < n)
                excess = __dadd_ru(excess, __dmul_ru(v, double(cap[c])));
            if (v > 0) {
                positive++;
                a = v;
                j = c;
            } else {
                negative++;
                b = -v;
                p = c;
            }
        }
        miss |= !(excess <= tolerance);
        upper[i] = bias[i] = gain[i] = 0.;
        parent[i] = -1;
        if (positive != 1 || negative > 1 || j < 0 || j >= n || p >= n || p == j)
            continue;
        atomicMin(leader + j, i);
        bias[i] = __ddiv_ru(rhs, a);
        gain[i] = __ddiv_ru(b, a);
        bad |= !isfinite(gain[i]) || !isfinite(bias[i]);
        upper[i] = fmin(double(cap[j]), __fma_ru(gain[i], p >= 0 ? double(cap[p]) : 0., bias[i]));
        pred[k] = p;
    }
    if (__syncthreads_or(bad))
        return false;
    if (!__syncthreads_or(miss)) {
        passes = 0;
        for (int j = t; j < n; j += blockDim.x)
            output[j] = cap[j];
        return true;
    }
    for (int k = 0; k < 4; k++) {
        int i = t + 256 * k, p = pred[k];
        if (i < m && p >= 0 && leader[p] != INT_MAX)
            parent[i] = leader[p];
    }
    __syncthreads();
    passes = 0;
    for (int span = 1; span < m; span *= 2) {
        double hi[4], a[4], b[4];
        int next[4];
        bool active = false;
        for (int k = 0; k < 4; k++) {
            int i = t + 256 * k, p = i < m ? parent[i] : -1;
            next[k] = -2;
            if (p < 0)
                continue;
            active = true;
            hi[k] = fmin(upper[i], __fma_ru(gain[i], upper[p], bias[i]));
            b[k] = __fma_ru(gain[i], bias[p], bias[i]);
            a[k] = __dmul_ru(gain[i], gain[p]);
            next[k] = parent[p];
            bad |= !isfinite(hi[k]) || !isfinite(a[k]) || !isfinite(b[k]) || hi[k] < 0.;
        }
        if (!__syncthreads_or(active))
            break;
        for (int k = 0; k < 4; k++)
            if (next[k] != -2) {
                int i = t + 256 * k;
                upper[i] = hi[k];
                gain[i] = a[k];
                bias[i] = b[k];
                parent[i] = next[k];
            }
        __syncthreads();
        ++passes;
    }
    for (int i = t; i < m; i += blockDim.x) {
        double excess = -q.bound[i];
        for (int h = 0; h < 14; h++) {
            double v = q.soft[h * m + i];
            if (!v)
                continue;
            int j = q.spatial_column(i, h), l = leader[j];
            float x = l == INT_MAX ? cap[j] : __double2float_ru(upper[l]);
            bad |= !(x >= 0. && x <= cap[j]);
            excess = __dadd_ru(excess, __dmul_ru(v, double(x)));
        }
        bad |= !(excess <= tolerance);
    }
    if (__syncthreads_or(bad))
        return false;
    for (int j = t; j < n; j += blockDim.x)
        output[j] = leader[j] == INT_MAX ? cap[j] : __double2float_ru(upper[leader[j]]);
    return true;
}

// Each row may tighten several coordinates at once, with outward rounding.
__global__ void propagate(const int *rows, int n, const int *base, const double *a, const double *b,
                          const float *previous, float *next) {
    int m = *rows;
    for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < m; i += blockDim.x * gridDim.x) {
        double budget = b[i];
        unsigned pos = 0;
        for (int k = 0; k < 14; k++) {
            double z = a[k * m + i];
            if (z > 0)
                pos |= 1u << k;
            if (z < 0) {
                int j = base[2 * i + k / 7] + (k % 7);
                budget = __dadd_ru(budget, __dmul_ru(-z, previous[j]));
            }
        }
        if (!(budget >= 0.))
            continue;
        for (; pos; pos &= pos - 1) {
            int k = __ffs(pos) - 1, j = base[2 * i + k / 7] + k % 7;
            double z = a[k * m + i];
            if (__dmul_rd(z, previous[j]) > budget) {
                float cap = __double2float_ru(__ddiv_ru(budget, z));
                if (cap >= 0 && cap < previous[j])
                    atomicMin(reinterpret_cast<unsigned *>(next + j), __float_as_uint(fmaxf(0.f, cap)));
            }
        }
    }
}

// Positive columns of an already violated row must be marked by the native
// movable-column closure. Their connected components lower-bound final width.
__global__ void reset(int n, int *p, int *count) {
    for (int j = threadIdx.x + blockIdx.x * blockDim.x; j < n; j += blockDim.x * gridDim.x) {
        p[j] = j;
        count[j] = 0;
    }
}
__global__ void positive_edges(int n, const int *live, const int *bases, const double *matrix,
                               const double *rhs, const float *cap, int *p) {
    int m = *live;
    for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < m; i += blockDim.x * gridDim.x) {
        double lower = -rhs[i];
        unsigned bits = 0;
        for (int k = 0; k < 14; k++) {
            double a = matrix[k * m + i];
            if (!a)
                continue;
            int j = bases[2 * i + k / 7] + k % 7;
            lower = __dadd_rd(lower, __dmul_rd(a, double(cap[j])));
            if (a > 0. && cap[j] > 0.f)
                bits |= 1u << k;
        }
        if (lower <= 0. || !bits)
            continue;
        int k = __ffs(bits) - 1, first = bases[2 * i + k / 7] + k % 7;
        for (bits &= bits - 1; bits; bits &= bits - 1) {
            int k = __ffs(bits) - 1, a = first, b = bases[2 * i + k / 7] + k % 7;
            while (a != b) {
                int hi = max(a, b), lo = min(a, b), previous = atomicMin(p + hi, lo);
                if (previous == hi)
                    break;
                a = previous;
                b = lo;
            }
        }
    }
}
__global__ void count_roots(int n, const int *p, int *count) {
    for (int j = threadIdx.x + blockIdx.x * blockDim.x; j < n; j += gridDim.x * blockDim.x) {
        int root = j;
        while (p[root] != root)
            root = p[root];
        atomicAdd(count + root, 1);
    }
}
__global__ void check_width(int n, const int *count, int threshold, int *state) {
    int w = 0;
    for (int j = threadIdx.x; j < n; j += blockDim.x)
        w = max(w, count[j]);
    __shared__ int largest;
    if (!threadIdx.x)
        largest = 0;
    __syncthreads();
    atomicMax(&largest, w);
    __syncthreads();
    if (!threadIdx.x) {
        state[4] = largest;
        state[0] = largest > threshold ? working_set : measure_groups;
    }
}

__global__ void initialize_batch(Work *w, int *map, int n) {
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += gridDim.x * blockDim.x)
        map[j] = 0;
    if (!threadIdx.x && !blockIdx.x) {
        w->n = w->steps = w->stop = w->status = w->tight = 0;
    }
}
__global__ void classify_batch(Work *w, Compact c, double *backing, int maximum, int *decision) {
    // Record the width that would be sent to the pivot kernel, including
    // its ordinary single-component path when component tables are absent.
    auto header = reinterpret_cast<SpatialGroups *>(backing);
    int peak = 0;
    if (!w->stop && w->n && *c.kept) {
        if (header->enabled) {
            SpatialRows r(backing, w->n, *c.kept);
            for (int g = threadIdx.x; g < header->groups; g += blockDim.x)
                peak = max(peak, r.widths[g]);
        } else
            peak = w->n;
    }
    __shared__ int all;
    if (!threadIdx.x)
        all = 0;
    __syncthreads();
    atomicMax(&all, peak);
    __syncthreads();
    if (!threadIdx.x) {
        decision[0] = !w->status && all <= maximum ? full_batch : working_set;
        decision[1] = all;
        decision[2] = *c.kept;
    }
}
extern "C" int dat_prepare_batch(Input q, Work *w, int *map, float *x, int *offset, int *kept,
                                 unsigned *masks, double *backing, int maximum, int *decision,
                                 cudaStream_t stream) {
    Compact c = {offset, kept};
    initialize_batch<<<32, 128, 0, stream>>>(w, map, q.points + 9);
    void *args[] = {&q, &w, &map, &x, &c, &masks, &backing};
    auto e = cudaLaunchCooperativeKernel((const void *)full_prepare, Groups, Width, args, 24576, stream);
    if (e != cudaSuccess)
        return e;
    classify_batch<<<1, 128, 0, stream>>>(w, c, backing, maximum, decision);
    return cudaPeekAtLastError();
}

__global__ void enter(Input q, float *x, float *joint, const int *status, const float *source, int capacity, double tol, int *state,
                      cudaGraphConditionalHandle h) {
    int rows = *q.mixed_count, passes = 0;
    bool packed = !status[2] && q.owner_bases && !*q.active_count && q.stride == 14 && rows >= 0 && rows <= capacity;
    bool corner =
        packed && q.points <= 4096 && rows <= 1024 && certified_corner(q, x, source, tol, capacity, passes);
    if (corner && threadIdx.x < 9) {
        joint[threadIdx.x] = 1.f;
        if (q.precise)
            q.precise[threadIdx.x] = 1.;
    }
    if (corner && q.precise)
        for (int j = threadIdx.x; j < q.points; j += blockDim.x)
            q.precise[9 + j] = x[j];
    if (!threadIdx.x) {
        state[0] = corner ? certified : working_set;
        state[1] = state[2] = state[4] = 0;
        state[3] = passes;
        cudaGraphSetConditional(h, packed && rows >= 4096);
    }
}
extern "C" int dat_enter_batch(Input q, float *output, float *joint, const int *status, const float *source, int capacity, double tolerance,
                               int *state, cudaGraphConditionalHandle h, cudaStream_t stream) {
    enter<<<1, q.points <= 4096 ? 256 : 1, 0, stream>>>(q, output, joint, status, source, capacity, tolerance, state, h);
    return cudaPeekAtLastError();
}
extern "C" int dat_screen_batch(Input q, const float *source, float *working, int *parents, int *counts,
                                int limit, int *state, cudaStream_t stream) {
    int n = q.points;
    propagate<<<128, 128, 0, stream>>>(q.mixed_count, n, q.owner_bases, q.soft, q.bound, source, working);
    reset<<<32, 128, 0, stream>>>(n, parents, counts);
    positive_edges<<<128, 128, 0, stream>>>(n, q.mixed_count, q.owner_bases, q.soft, q.bound, working,
                                            parents);
    count_roots<<<32, 128, 0, stream>>>(n, parents, counts);
    check_width<<<1, 128, 0, stream>>>(n, counts, limit, state);
    return cudaPeekAtLastError();
}
__global__ void state_gate(const int *state, int expected, cudaGraphConditionalHandle h) {
    if (!threadIdx.x)
        cudaGraphSetConditional(h, state[0] == expected);
}
extern "C" int dat_batch_gate(const int *state, int expected, cudaGraphConditionalHandle h,
                              cudaStream_t stream) {
    state_gate<<<1, 1, 0, stream>>>(state, expected, h);
    return cudaPeekAtLastError();
}

} // namespace dat_admission
