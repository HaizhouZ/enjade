#pragma once
// Compose upper bounds x_j <= gain*x_k + bias by pointer doubling. Any
// subset of valid bounds is safe; publication requires ALL original rows.
template<class Rows>
__device__ bool eliminate_upper_corner(Rows rows, double tolerance, int capacity, int &passes, bool &eliminated) {
    const int m = rows.count(), n = rows.columns(), t = threadIdx.x;
    if (m > 1024 || m <= 0 || m > capacity || n < 1 || n > 4096)
        return false;
    __shared__ int leader[4096], parent[1024];
    __shared__ double upper[1024], gain[1024], bias[1024];
    bool bad = false, miss = false, shrinks = false;
    for (int j = t; j < n; j += blockDim.x) {
        leader[j] = INT_MAX;
        bad |= !(rows.cap(j) >= 0 && isfinite(rows.cap(j)) && rows.cost(j) >= 0 && isfinite(rows.cost(j)));
    }
    __syncthreads();
    int pred[4];
    for (int k = 0; k < 4; k++) {
        int i = t + 256 * k;
        pred[k] = -1;
        if (i >= m)
            continue;
        int j = -1, p = -1, positive = 0, negative = 0;
        auto row = rows.read(i);
        double a = 0., b = 0., rhs = row.bound, excess = -rhs;
        bad |= !isfinite(rhs);
        for (int h = 0; h < row.size; h++) {
            double v = row.val[h];
            if (v == 0.)
                continue;
            int c = row.col[h];
            bad |= c < 0 || c >= n || !isfinite(v);
            if (c >= 0 && c < n)
                excess = __dadd_ru(excess, __dmul_ru(v, double(rows.cap(c))));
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
        upper[i] = fmin(double(rows.cap(j)), __fma_ru(gain[i], p >= 0 ? double(rows.cap(p)) : 0., bias[i]));
        shrinks |= upper[i] < rows.cap(j);
        pred[k] = p;
    }
    if (__syncthreads_or(bad))
        return false;
    if (!__syncthreads_or(miss)) {
        passes = 0;
        for (int j = t; j < n; j += blockDim.x)
            rows.publish(j, rows.cap(j));
        return true;
    }
    // At a fixed point of every selected bound, composition cannot change the corner.
    if (!__syncthreads_or(shrinks))
        return false;
    eliminated = true;
    for (int k = 0; k < 4; k++) {
        int i = t + 256 * k, p = pred[k];
        if (i < m && p >= 0 && leader[p] != INT_MAX)
            parent[i] = leader[p];
    }
    __syncthreads();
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
        auto row = rows.read(i);
        double excess = -row.bound;
        for (int h = 0; h < row.size; h++) {
            double v = row.val[h];
            if (!v)
                continue;
            int j = row.col[h], l = leader[j];
            float x = l == INT_MAX ? rows.cap(j) : __double2float_ru(upper[l]);
            bad |= !(x >= 0. && x <= rows.cap(j));
            excess = __dadd_ru(excess, __dmul_ru(v, double(x)));
        }
        bad |= !(excess <= tolerance);
    }
    if (__syncthreads_or(bad))
        return false;
    for (int j = t; j < n; j += blockDim.x)
        rows.publish(j, leader[j] == INT_MAX ? rows.cap(j) : __double2float_ru(upper[leader[j]]));
    return true;
}
