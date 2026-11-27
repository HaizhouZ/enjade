#include <cfloat>

// Each warp owns a fixed number of constraint rows. The entries stay in the owning lanes
// throughout the solve. Only local candidate pivot rows cross block boundaries.
constexpr int TableColumns = 224, MaxTableBlocks = 24, TableWidth = 256;
constexpr int Chunks = TableColumns / 32, RowsPerWarp = 5;
// Keep every lane's tableau row at a compile-time index, including across pivot loops.
template <int Count, int I = 0, class F> __device__ __forceinline__ void for_table_index(F &&fn) {
    if constexpr (I < Count) {
        fn(std::integral_constant<int, I>{});
        for_table_index<Count, I + 1>(fn);
    }
}

// Weights only rank rows that already passed the FP64 violation test.
__device__ float updated_weight(float weight, double factor, float entering_weight) {
    return fmaxf(weight, fminf(FLT_MAX, fabsf(float(factor)) * entering_weight));
}

struct TablePivot {
    double value, violation;
    float weight;
    int id;
    double direction[TableColumns];
};
constexpr int LocalN = 35;
struct Seed {
    double inverse[TableColumns][LocalN], offset[TableColumns], weight[TableColumns];
    static constexpr int MaxRows = MaxTableBlocks * (TableWidth / 32) * RowsPerWarp;
    // Bit 0 marks a row that can cut the unit box. Bit 1 marks a violated upper corner.
    unsigned char row_flags[MaxRows];
    int kept, source[MaxRows];
    int basis[TableColumns], pivots[MaxTableBlocks], flag[2 * MaxTableBlocks];
};
__device__ Seed *seed_at(double *backing) {
    return reinterpret_cast<Seed *>(reinterpret_cast<TablePivot *>(backing) + 2 * MaxTableBlocks);
}
// Four lanes share a row, consecutive lanes own consecutive basis columns.
__device__ void local_solve(Input q, double *backing, Work *w, float *x, const int *layout) {
    q.resolve();
    constexpr int RowLanes = 4, RowsPerSlot = TableWidth / RowLanes, ColumnChunks = (LocalN + RowLanes - 1) / RowLanes;
    static_assert(TableWidth % RowLanes == 0 && 32 % RowLanes == 0);
    int t = threadIdx.x, b = blockIdx.x, lane = t % RowLanes, ng = layout[0], n = q.points;
    if (b >= ng)
        return;
    auto seed = seed_at(backing);
    auto index = layout + 1 + n;
    auto columns = index + n + LocalN * b;
    auto offsets = index + n + LocalN * ng;
    auto rows = offsets + ng + 1;
    int nr = offsets[b + 1] - offsets[b];
    int id[RowLanes];
    double slack[RowLanes], table[RowLanes][ColumnChunks];
    bool corner_cut = false;
    for_table_index<RowLanes>([&](auto slot) {
        constexpr int i = decltype(slot)::value;
        int r = i * RowsPerSlot + t / RowLanes, j = r - nr;
        id[i] = r < nr ? rows[offsets[b] + r] : j < LocalN && columns[j] >= 0 ? q.rows() + columns[j] : INT_MAX;
        if (r < nr) {
            unsigned flag = seed->row_flags[id[i]];
            corner_cut |= bool(flag & 2);
            if (!flag)
                id[i] = INT_MAX;
        }
    });
    if (!__syncthreads_or(corner_cut)) {
        if (t < LocalN && columns[t] >= 0) {
            int j = columns[t];
            seed->offset[j] = 0.;
            seed->weight[j] = q.caps[n + 9 + j];
            seed->basis[j] = q.rows() + j;
        }
        if (!t)
            seed->pivots[b] = 0;
        return;
    }
    for_table_index<RowLanes>([&](auto slot) {
        constexpr int i = decltype(slot)::value;
        int r = i * RowsPerSlot + t / RowLanes;
        for_table_index<ColumnChunks>([&](auto part) {
            constexpr int k = decltype(part)::value;
            table[i][k] = double(r - nr == k * RowLanes + lane);
        });
        slack[i] = 0.;
        if (r < nr && id[i] != INT_MAX) {
            NativeRow row(q, id[i]);
            double s = -row.bound, scale = 0.;
            for (int h = 0; h < row.len; h++) {
                int j;
                double a = row.term(q, h, j);
                if (a == 0.)
                    continue;
                s += a * q.cap(j);
                scale = fmax(scale, fabs(a));
                for_table_index<ColumnChunks>([&](auto part) {
                    constexpr int k = decltype(part)::value;
                    if (index[j - 9] == k * RowLanes + lane)
                        table[i][k] += a;
                });
            }
            double inv = scale ? 1. / scale : 0.;
            slack[i] = s * inv;
            for_table_index<ColumnChunks>([&](auto part) {
                constexpr int k = decltype(part)::value;
                table[i][k] *= inv;
            });
        }
    });
    __shared__ double basic[LocalN], dir[LocalN], gain, divide, step;
    __shared__ int basis[LocalN], l;
    __shared__ Candidate winners[8], pick;
    if (t < LocalN && columns[t] >= 0) {
        basic[t] = q.caps[n + 9 + columns[t]];
        basis[t] = q.rows() + columns[t];
    }
    int iter = 0;
    for (; iter < 1024; iter++) {
        Candidate choice = {1.e-10, INT_MAX, -1};
        for_table_index<RowLanes>([&](auto slot) {
            constexpr int i = decltype(slot)::value;
            int r = i * RowsPerSlot + t / RowLanes;
            // Each lane has the same slack. Split the four candidate rows across the group.
            if (lane == i && id[i] != INT_MAX) {
                if (slack[i] > 1.e-10)
                    choice = choose<false>(choice, {slack[i], id[i], r});
                if (r >= nr && -1. - slack[i] > 1.e-10)
                    choice = choose<false>(choice, {-1. - slack[i], id[i] + n, r});
            }
        });
        choice = ranked_warp<false>(choice);
        if (!(t % 32))
            winners[t / 32] = choice;
        __syncthreads();
        if (t < 32) {
            choice = ranked_warp<false>(t < 8 ? winners[t] : Candidate{-1., INT_MAX, -1});
            if (!t) {
                pick = choice;
                gain = choice.value;
            }
        }
        __syncthreads();
        if (pick.id == INT_MAX)
            break;
        for_table_index<RowLanes>([&](auto slot) {
            constexpr int i = decltype(slot)::value;
            if (i * RowsPerSlot + t / RowLanes == pick.owner) {
                double sign = pick.id >= q.rows() + n ? -1. : 1.;
                for_table_index<ColumnChunks>([&](auto part) {
                    constexpr int k = decltype(part)::value;
                    int j = k * RowLanes + lane;
                    if (j < LocalN)
                        dir[j] = sign * table[i][k];
                });
            }
        });
        __syncthreads();
        if (t < 32) {
            Candidate leave = {1.e300, INT_MAX, -1};
            for (int j = t; j < LocalN; j += 32)
                if (columns[j] >= 0 && dir[j] > 1.e-10)
                    leave = choose<true>(leave, {fmax(0., basic[j]) / dir[j], basis[j], j});
            leave = ranked_warp<true>(leave);
            if (!t) {
                l = leave.owner;
                if (l >= 0) {
                    divide = 1. / dir[l];
                    step = basic[l] * divide;
                }
            }
        }
        __syncthreads();
        if (l < 0) {
            if (!t)
                atomicCAS(&w->status, 0, 2);
            return;
        }
        if (t < LocalN && columns[t] >= 0) {
            if (t == l) {
                basis[t] = pick.id;
                basic[t] = step;
            } else
                basic[t] -= step * dir[t];
        }
        // The four lanes hold different columns. Only the leaving column needs a broadcast.
        for_table_index<RowLanes>([&](auto slot) {
            constexpr int i = decltype(slot)::value;
            double a = 0.;
            for_table_index<ColumnChunks>([&](auto part) {
                constexpr int k = decltype(part)::value;
                if (l / RowLanes == k)
                    a = table[i][k];
            });
            double f = __shfl_sync(~0u, a, l % RowLanes, RowLanes) * divide;
            if (f != 0. && id[i] != INT_MAX) {
                slack[i] -= gain * f;
                for_table_index<ColumnChunks>([&](auto part) {
                    constexpr int k = decltype(part)::value;
                    int j = k * RowLanes + lane;
                    if (j < LocalN)
                        table[i][k] = j == l ? f : table[i][k] - f * dir[j];
                });
            }
        });
        // The next candidate reduction synchronizes the block before shared pivot state is reused.
        if (iter == 1023 && !t)
            atomicCAS(&w->status, 0, 3);
    }
    if (iter == 1024)
        __syncthreads();  // The capped exit skips the final candidate reduction before export.
    if (!t)
        seed->pivots[b] = iter;
    for_table_index<RowLanes>([&](auto slot) {
        constexpr int i = decltype(slot)::value;
        int box_column = i * RowsPerSlot + t / RowLanes - nr;
        if (box_column >= 0 && box_column < LocalN && columns[box_column] >= 0) {
            int j = columns[box_column];
            if (!lane) {
                x[j + 9] = float(fmin(1., fmax(0., 1. + slack[i])));
                seed->offset[j] = slack[i];
                seed->weight[j] = basic[box_column];
                seed->basis[j] = basis[box_column];
            }
            for_table_index<ColumnChunks>([&](auto part) {
                constexpr int k = decltype(part)::value;
                int col = k * RowLanes + lane;
                if (col < LocalN)
                    seed->inverse[j][col] = table[i][k];
            });
        }
    });
}

static_assert(2 * MaxTableBlocks * sizeof(TablePivot) + sizeof(Seed) <= 2ull * N * N * sizeof(double));
// True means the published box corner already passed every original row and box check.
__device__ bool table_solve(Input q, Work *w, float *x, double *backing, const int *layout, double tolerance) {
    q.resolve();
    int n = q.points;
    if (!blockIdx.x && !threadIdx.x)
        w->n = w->steps = w->stop = w->status = w->tight = 0;
    if (!n)
        return false;
    int blocks = gridDim.x;
    auto seed = seed_at(backing);
    auto groups = layout + 1;
    auto index = groups + n;
    int m = q.rows();

    int t = threadIdx.x, warp = t / 32, lane = t % 32, b = blockIdx.x;

    // Flag banks are independent: no block can clear a decision still being read elsewhere.
    auto flags = seed->flag;
    bool tight = false;
    for (int j = b * TableWidth + t; j < n + 9; j += gridDim.x * TableWidth) {
        x[j] = q.cap(j);
        tight |= !(x[j] >= 0.f && isfinite(x[j]));
    }
    for (int r = b * TableWidth + t; r < m; r += gridDim.x * TableWidth) {
        NativeRow row(q, r);
        double v = -row.bound, upper = -row.bound;
        for (int h = 0; h < row.len; h++) {
            int j;
            double a = row.term(q, h, j);
            double term = a * q.cap(j);
            v += term;
            upper = __dadd_ru(upper, fmax(0., term));
        }
        seed->row_flags[r] = (upper > 0.) | (unsigned(v > 0.) << 1);
        tight |= !(v <= 0. && v <= tolerance && isfinite(v));
    }
    tight = __syncthreads_or(tight);
    if (!t)
        flags[b] = tight;
    auto collective = cg::this_grid();
    collective.sync();
    bool any = false;
    for (int k = 0; k < blocks; k++)
        any |= bool(flags[k]);
    if (!any)
        return true;
    if (!b && !t)
        w->n = n;
    if (b == blocks - 1) {
        // Build the global repair row order while the subtree blocks solve their LPs.
        constexpr int items = (Seed::MaxRows + TableWidth - 1) / TableWidth;
        int count = 0, base, total;
#pragma unroll
        for (int i = 0; i < items; i++) {
            int row = items * t + i;
            count += row < m && seed->row_flags[row];
        }
        using Scan = cub::BlockScan<int, TableWidth>;
        __shared__ typename Scan::TempStorage temp;
        Scan(temp).ExclusiveSum(count, base, total);
#pragma unroll
        for (int i = 0; i < items; i++) {
            int row = items * t + i;
            if (row < m && seed->row_flags[row])
                seed->source[base++] = row;
        }
        if (!t)
            seed->kept = total;
    }
    local_solve(q, backing, w, x, layout);
    collective.sync();
    if (!b && !t && !w->status) {
        int total = 0;
        for (int g = 0; g < layout[0]; g++)
            total += seed->pivots[g];
        w->steps = total;
        if (total >= 1024)
            w->status = 3;
    }
    collective.sync();
    if (w->status)
        return false;
    int seeded = w->steps;
    tight = false;
    for (int r = b * TableWidth + t; r < m; r += gridDim.x * TableWidth) {
        if (!seed->row_flags[r])
            continue;
        NativeRow row(q, r);
        double v = -row.bound, lim = 0.;
        for (int h = 0; h < row.len; h++) {
            int j;
            double a = row.term(q, h, j);
            if (a) {
                v += a * (1. + seed->offset[j - 9]);
                lim = fmax(lim, fabs(a));
            }
        }
        tight |= v > 1e-10 * lim;
    }
    tight = __syncthreads_or(tight);
    if (!t)
        flags[blocks + b] = tight;
    collective.sync();
    any = false;
    for (int k = 0; k < blocks; k++)
        any |= bool(flags[blocks + k]);
    if (!any)
        return false;
    auto packets = reinterpret_cast<TablePivot *>(backing);
    __shared__ float pivot_weight;
    __shared__ double dir[TableColumns], gain, inverse_pivot, dual_step;
    __shared__ int owner, enter;
    double cost = t < n ? seed->weight[t] : 0.;
    int basis_id = t < n ? seed->basis[t] : INT_MAX;
    __shared__ Candidate nominees[TableWidth / 32], winner;
    double table[RowsPerWarp][Chunks], slack[RowsPerWarp], cap[RowsPerWarp];
    float row_weight[RowsPerWarp];
    int raw[RowsPerWarp];
    for_table_index<RowsPerWarp>([&](auto slot) {
        constexpr int r = decltype(slot)::value;
        row_weight[r] = 1.f;
        int row = (b + blocks * r) * (TableWidth / 32) + warp;
        int box = row - seed->kept;
        raw[r] = box < 0 ? seed->source[row] : box < n ? m + box : INT_MAX;
        slack[r] = (box >= 0 && box < n) ? seed->offset[box] : 0.;
        cap[r] = box >= 0 && box < n ? q.cap(9 + box) : 0.;
        for_table_index<Chunks>([&](auto chunk) {
            constexpr int k = decltype(chunk)::value;
            table[r][k] = (box >= 0 && box < n && k * 32 + lane < n && groups[box] == groups[k * 32 + lane])
                              ? (seed->pivots[groups[box]] ? seed->inverse[box][index[k * 32 + lane]]
                                                           : double(box == k * 32 + lane))
                              : 0.;
        });
        if (box < 0) {
            NativeRow src(q, raw[r]);
            double rhs = -src.bound, scale = 0.;
            for (int h = 0; h < src.len; h++) {
                int j;
                double a = src.term(q, h, j);
                if (a == 0.)
                    continue;
                rhs += a * (q.cap(j) + seed->offset[j - 9]);
                int col = j - 9;
                scale = fmax(scale, fabs(a));
                for_table_index<Chunks>([&](auto chunk) {
                    constexpr int k = decltype(chunk)::value;
                    if (k * 32 + lane < n && groups[col] == groups[k * 32 + lane])
                        table[r][k] += a * (seed->pivots[groups[col]] ? seed->inverse[col][index[k * 32 + lane]]
                                                                      : double(col == k * 32 + lane));
                });
            }
            double inv = scale ? 1. / scale : 0.;
            slack[r] = rhs * inv;
            for_table_index<Chunks>([&](auto chunk) {
                constexpr int k = decltype(chunk)::value;
                table[r][k] *= inv;
            });
        }
    });
    auto grid = cg::this_grid();
    int iter = 0;
    for (int batch = 0; iter + seeded < 1024; batch++) {
        Candidate local = {-1., INT_MAX, -1};
        for_table_index<RowsPerWarp>([&](auto slot) {
            constexpr int r = decltype(slot)::value;
            int id = raw[r];
            if (id == INT_MAX)
                return;
            if (slack[r] > 1.e-10)
                local = choose<false>(
                    local, {__fdividef(float(slack[r]), row_weight[r]), id, warp + (TableWidth / 32) * r});
            if (id >= q.rows() && -slack[r] - cap[r] > 1.e-10)
                local = choose<false>(local, {__fdividef(float(-slack[r] - cap[r]), row_weight[r]), id + n,
                                              warp + (TableWidth / 32) * r});
        });
        if (!lane)
            nominees[warp] = local;
        __syncthreads();
        if (!warp) {
            Candidate best =
                ranked_warp<false, true>(lane < TableWidth / 32 ? nominees[lane] : Candidate{-1., INT_MAX, -1});
            if (!lane) {
                winner = best;
                auto &p = packets[(batch % 2) * blocks + b];
                p.value = best.value;
                p.id = best.id;
            }
        }
        __syncthreads();
        if (winner.id != INT_MAX && (winner.owner % (TableWidth / 32)) == warp) {
            auto &dst = packets[(batch % 2) * blocks + b];
            for_table_index<RowsPerWarp>([&](auto slot) {
                constexpr int r = decltype(slot)::value;
                if (r == winner.owner / (TableWidth / 32)) {
                    double sign = winner.id >= q.rows() + n ? -1. : 1.;
                    if (!lane) {
                        dst.violation = sign > 0. ? slack[r] : -slack[r] - cap[r];
                        dst.weight = row_weight[r];
                    }
                    for_table_index<Chunks>([&](auto chunk) {
                        constexpr int k = decltype(chunk)::value;
                        dst.direction[k * 32 + lane] = sign * table[r][k];
                    });
                }
            });
        }
        grid.sync();
        // One nominee per block is now visible. A second pivot can use this same
        // bank after transforming its row and violation through the first pivot.
        int previous_owner = -1, previous_leave = -1;
        double previous_gain = 0., previous_inverse = 0.;
        float previous_weight = 1.f;
        for (int pass = 0; pass < 2 && iter + seeded < 1024; pass++) {
            auto bank = packets + (batch % 2) * blocks;
            if (!warp) {
                Candidate best = {-1., INT_MAX, -1};
                for (int k = lane; k < blocks; k += 32) {
                    auto &p = bank[k];
                    if (p.id == INT_MAX || k == previous_owner)
                        continue;
                    double score = p.value;
                    if (pass) {
                        double factor = p.direction[previous_leave] * previous_inverse;
                        double excess = p.violation - previous_gain * factor;
                        if (excess <= 1.e-10)
                            continue;
                        float weight = updated_weight(p.weight, factor, previous_weight);
                        score = __fdividef(float(excess), weight);
                    }
                    best = choose<false>(best, {score, p.id, k});
                }
                best = ranked_warp<false, true>(best);
                if (!lane) {
                    owner = best.owner;
                    enter = best.id;
                    if (owner >= 0) {
                        double factor = pass ? bank[owner].direction[previous_leave] * previous_inverse : 0.;
                        gain = bank[owner].violation - previous_gain * factor;
                        pivot_weight = updated_weight(bank[owner].weight, factor, previous_weight);
                    }
                }
            }
            __syncthreads();
            if (enter == INT_MAX)
                break;
            Candidate ratio = {1.e300, INT_MAX, -1};
            for (int j = t; j < n; j += TableWidth) {
                double a = bank[owner].direction[j];
                if (pass) {
                    double factor = bank[owner].direction[previous_leave] * previous_inverse;
                    a = j == previous_leave ? factor : a - factor * dir[j];
                }
                dir[j] = a;
                if (a > 1.e-10)
                    ratio = choose<true>(ratio, {fmax(0., cost) / a, basis_id, j});
            }
            ratio = ranked_warp<true>(ratio);
            if (!lane)
                nominees[warp] = ratio;
            __syncthreads();
            if (!warp) {
                ratio =
                    ranked_warp<true>(lane < TableWidth / 32 ? nominees[lane] : Candidate{1.e300, INT_MAX, -1});
                if (!lane)
                    winner = ratio;
            }
            __syncthreads();
            int l = winner.owner;
            if (l < 0) {
                if (!b && !t)
                    w->status = 2;
                return false;
            }
            if (t == l) {
                inverse_pivot = 1. / dir[l];
                dual_step = cost / dir[l];
            }
            __syncthreads();
            if (t < n) {
                if (t == l) {
                    cost = dual_step;
                    basis_id = enter;
                } else {
                    cost -= dual_step * dir[t];
                }
            }
            for_table_index<RowsPerWarp>([&](auto slot) {
                constexpr int r = decltype(slot)::value;
                if (raw[r] == INT_MAX)
                    return;
                double a = 0.;
                for_table_index<Chunks>([&](auto chunk) {
                    constexpr int k = decltype(chunk)::value;
                    if (l / 32 == k)
                        a = table[r][k];
                });
                a = __shfl_sync(~0u, a, l % 32);
                if (a == 0.)
                    return;
                double f = a * inverse_pivot;
                row_weight[r] = updated_weight(row_weight[r], f, pivot_weight);
                slack[r] -= gain * f;
                for_table_index<Chunks>([&](auto chunk) {
                    constexpr int k = decltype(chunk)::value;
                    int j = k * 32 + lane;
                    if (j < n)
                        table[r][k] = j == l ? f : table[r][k] - f * dir[j];
                });
            });
            previous_owner = owner;
            previous_leave = l;
            previous_gain = gain;
            previous_inverse = inverse_pivot;
            previous_weight = pivot_weight;
            ++iter;
            __syncthreads();
        }
        if (previous_owner < 0)
            break;
    }
    if (!b && !t) {
        w->stop = 1;
        w->steps = seeded + iter;
        if (iter + seeded == 1024)
            w->status = 3;
    }
    if (!lane) {
        for_table_index<RowsPerWarp>([&](auto slot) {
            constexpr int r = decltype(slot)::value;
            if (raw[r] != INT_MAX && raw[r] >= q.rows()) {
                double u = cap[r], v = u + slack[r];
                int j = 9 + raw[r] - q.rows();
                if (!isfinite(v) || v < -box_publish_tol || v > u + box_publish_tol)
                    atomicCAS(&w->status, 0, 5);
                x[j] = float(fmin(u, fmax(0., v)));
            }
        });
    }
    return false;
}
