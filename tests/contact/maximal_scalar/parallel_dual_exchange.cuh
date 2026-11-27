// Wide-component pivot pass, included inside component_simplex.
// Each warp projects one direction. Ballots record its nonzero rows.
// Compute the support intersections during the axis ratio scan.
Candidate entering[3] = {pick, alt, third};
double *directions[3] = {dir, second, second - 256};
int width = (third.id != INT_MAX && iter + 2 <= pivot_limit) ? 3 : 2;
Candidate axis[3];
const int lane = t % 32, warp = t / 32;
const int side = width == 2 ? warp / 2 : min(warp, 2);
const int warp_in_side = width == 2 ? warp % 2 : (warp == 3);
const int warps_per_side = width == 2 || side == 2 ? 2 : 1;
const int r = entering[side].owner, len = r < 0 ? 1 : rows.count[r];
const double factor = r < 0 ? 1. : rows.scale[r];
int col_base = 0;
double weight = 0.;
if (lane < len) {
    int k = lane * rows.pitch + r, j = r < 0 ? -1 - r : rows.cols[k], slot = sub.slot[j];
    col_base = slot < 0                    ? -1 - j
               : slot < sub.shared_columns ? -257 - slot * d
                                           : (sub.offset ? sub.offset[slot] : (slot - sub.shared_columns) * d);
    weight = r < 0 ? (entering[side].id >= q.rows() + n ? -1. : 1.) : rows.values[k];
}
Candidate ratio = {1e300, INT_MAX, -1};
int tiles = (d + 31) / 32;
for (int tile = warp_in_side; tile < tiles; tile += warps_per_side) {
    int a = tile * 32 + lane;
    double v = 0.;
    for (int h = 0; h < len; ++h) {
        int k = __shfl_sync(~0u, col_base, h);
        double w = __shfl_sync(~0u, weight, h);
        if (a < d) {
            double e = k <= -257 ? sub.resident[-257 - k + a]
                       : k < 0   ? double(a == -1 - k)
                                 : sub.overflow[k + a];
            v = fma(e, w, v);
        }
    }
    if (a < d) {
        v *= factor;
        directions[side][a] = v;
        if (v > 1e-10)
            ratio = choose<true>(ratio, {fmax(0., basic[a]) / v, basis[a], a});
    }
    unsigned bits = __ballot_sync(~0u, v != 0.);
    if (!lane)
        roots[side * 8 + tile] = bits;
}
ratio = warp_best<true>(ratio);
if (!lane)
    nominees[warp] = ratio;
__syncthreads();
axis[0] = width == 2 ? choose<true>(nominees[0], nominees[1]) : nominees[0];
axis[1] = width == 2 ? choose<true>(nominees[2], nominees[3]) : nominees[1];
axis[2] = choose<true>(nominees[2], nominees[3]);
int h = lane % 8, j = lane / 8;
bool intersect = h < tiles && j < width && j > 0 && (roots[8 * j + h] & roots[h]);
unsigned hits = __ballot_sync(~0u, intersect);
unsigned overlap = (hits & 0xff00 ? 1u << 3 : 0) | (hits & 0xff0000 ? 1u << 6 : 0);
if (__any_sync(~0u, width == 3 && lane < tiles && (roots[8 + lane] & roots[16 + lane])))
    overlap |= 2u << 6;
leave = axis[0];
other = axis[1];
// Disjoint row supports certify that the existing step and the new
// axis step can be added. A coupled seed can keep its native factor.
if (leave.id != INT_MAX && other.id != INT_MAX) {
    int chosen[3], rank = 0;
    unsigned accepted = 0;
    int coupled0 = -1, coupled1 = -1, seed_rank = 0;
    // Save the native pair decision once when the two projected
    // supports intersect. A singleton can still accept another axis.
    if (overlap & (1u << 3)) {
        PivotStep step = select_exchange(d, dir, second, basic, pick, alt, leave, other, nominees);
        retained = true;
        if (step.first >= 0) {
            coupled0 = step.first;
            coupled1 = step.second;
            chosen[rank++] = 0;
            chosen[rank++] = 1;
            accepted = 3;
        } else {
            int j = step.prefer_alternate ? 1 : 0;
            chosen[rank++] = j;
            accepted = 1u << j;
        }
        seed_rank = rank;
    }
    {
#pragma unroll
        for (int j = 0; j < 3; ++j)
            if (j < width && (!retained || j >= 2)) {
                if (axis[j].id == INT_MAX || axis[j].value * entering[j].value <= 1e-12 ||
                    (accepted & (overlap >> (3 * j))))
                    continue;
                chosen[rank++] = j;
                accepted |= 1u << j;
            }
    }
    if (retained && rank == 1 && chosen[0] == 1) {
        pick = alt;
        leave = other;
        for (int a = t; a < d; a += Width)
            dir[a] = second[a];
    }
    if (coupled0 >= 0 && rank == seed_rank) {
        // A rejected extension leaves the saved native pivot intact.
        next_slot = coupled1;
        leave = {0., basis[coupled0], coupled0};
        ++paired;
    }
    if (rank >= 2 && next_slot < 0) {
        // Express the accepted pair in coordinates normalized
        // on its two blocking rows. Subsequent independent axes
        // leave this factor untouched (block-diagonal exchange).
        double off01 = 0., off10 = 0.;
        if (coupled0 >= 0) {
            axis[0].owner = coupled0;
            axis[1].owner = coupled1;
        }
        int face[3], new_slot[3], nadd = 0;
        double scale[3], distance[3];
#pragma unroll
        for (int i = 0; i < 3; ++i)
            if (i < rank) {
                int j = chosen[i];
                face[i] = axis[j].owner;
                if (coupled0 < 0 || i >= 2) {
                    scale[i] = 1. / directions[j][face[i]];
                    distance[i] = basic[face[i]] * scale[i];
                }
                new_slot[i] = sub.slot[face[i]] < 0 ? used + nadd++ : -1;
            }
        if (coupled0 >= 0) {
            int l = coupled0, r = coupled1;
            double det = fma(dir[l], second[r], -second[l] * dir[r]);
            off01 = -second[l] / det;
            off10 = -dir[r] / det;
            scale[0] = second[r] / det;
            scale[1] = dir[l] / det;
            distance[0] = fma(scale[0], basic[l], off01 * basic[r]);
            distance[1] = fma(off10, basic[l], scale[1] * basic[r]);
        }
        if (nadd && sub.offset) {
            if (!t) {
                int start = atomicAdd(&s->inverse_used, nadd * d);
                for (int i = 0; i < nadd; ++i)
                    sub.offset[used + i] = start + i * d;
            }
            __syncthreads();
            if (size_t(sub.offset[used]) + nadd * d > inverse_capacity) {
                if (!t)
                    atomicCAS(&s->failed, 0, 1);
                break;
            }
        }
        // Pack affected columns before writing the inverse. Keep
        // the row union and the last contributing axis for each row.
        if (!t) {
            mapped[0] = 0;
            mapped[1] = 0;
        }
        __syncthreads();
        for (int j = t; j < d; j += Width) {
            int slot = sub.slot[j], owner = -1;
            double value = basic[j], gain = 0.;
            bool touched = false;
#pragma unroll
            for (int i = 0; i < 3; ++i)
                if (i < rank) {
                    int v = chosen[i], f = face[i];
                    double u = sub.read(f, j) * scale[i];
                    if (coupled0 >= 0 && i < 2)
                        u = fma(i == 0 ? off01 : off10, sub.read(face[1 - i], j), u);
                    touched |= u != 0.;
                    gain = fma(entering[v].value, u, gain);
                    if (directions[v][j] != 0.) {
                        owner = i;
                        pivot[j] = directions[v][j];
                        value = fma(-pivot[j], distance[i], value);
                    }
                    if (j == f)
                        basis[j] = entering[v].id;
                }
            for (int i = 0; i < rank; ++i)
                if (j == face[i])
                    value = distance[i];
            if (owner >= 0)
                roots[atomicAdd(mapped, 1)] = (owner << 8) | j;
            if (slot >= 0 && touched)
                valid[atomicAdd(mapped + 1, 1)] = slot;
            loss[j] += gain;
            basic[j] = value;
        }
        __syncthreads();
        int cols = mapped[1], rows = mapped[0];
        for (int ix = t / 32; ix < cols + nadd; ix += Width / 32) {
            bool add = ix >= cols;
            int k = add ? used + ix - cols : valid[ix];
            int j = add ? -1 : sub.original[k];
#pragma unroll
            for (int i = 0; i < 3; ++i)
                if (i < rank)
                    if (new_slot[i] == k)
                        j = face[i];
            double value = t % 32 < rank ? sub.read(face[t % 32], j) * scale[t % 32] : 0.;
            if (coupled0 >= 0 && t % 32 < 2) {
                int i = t % 32;
                value = fma(i == 0 ? off01 : off10, sub.read(face[1 - i], j), value);
            }
            double u0 = __shfl_sync(~0u, value, 0), u1 = __shfl_sync(~0u, value, 1),
                   u2 = __shfl_sync(~0u, value, 2);
            if (add) {
                for (int a = t % 32; a < d; a += 32)
                    sub.stored(a, k) = double(a == j);
                __syncwarp();
            }
            for (int h = t % 32; h < rows; h += 32) {
                int entry = roots[h], a = entry & 255, i = entry >> 8;
                double u = i == 0 ? u0 : i == 1 ? u1 : u2;
                if (coupled0 >= 0 && i < 2) {
                    sub.stored(a, k) = a == coupled0 ? u0
                                       : a == coupled1
                                           ? u1
                                           : fma(-dir[a], u0, fma(-second[a], u1, sub.stored(a, k)));
                } else if (u != 0. || a == face[i])
                    sub.stored(a, k) = a == face[i] ? u : fma(-pivot[a], u, sub.stored(a, k));
            }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 3; ++i)
            if (i < rank)
                if (!t && new_slot[i] >= 0) {
                    sub.slot[face[i]] = new_slot[i];
                    sub.original[new_slot[i]] = face[i];
                }
        used += nadd;
        iter += rank - 1;
        paired += rank == 2;
        triples += rank == 3;
        reconstruction_passes = 0;
        __syncthreads();
        continue;
    }
}
__syncthreads();
