#pragma once

using PriceFlag = cuda::atomic_ref<int, cuda::thread_scope_device>;

// Helpers keep the original lane ownership, including the row-id tie break.
__device__ inline Candidate scan_price_rows(const SpatialRows &rows, const int *order, int count,
                                             const double *loss, int rank, int blocks) {
    Candidate best = {1.e-10, INT_MAX, -1};
    for (int i = rank * Width + threadIdx.x; i < count; i += blocks * Width) {
        int row = order[i];
        double v = rows.rhs[row];
        for (int k = 0; k < rows.count[row]; ++k) {
            int j = k * rows.pitch + row;
            v -= rows.values[j] * loss[rows.cols[j]];
        }
        v *= rows.scale[row];
        if (v > 1.e-10) best = choose<false>(best, {v, rows.raw[row], row});
    }
    return best;
}

__device__ inline int pricing_blocks(int rows, int width, int groups, int group) {
    if (width > PricingWorkspace::columns || groups >= gridDim.x) return 1;
    int available = (int(gridDim.x) - 1 - group) / groups + 1;
    return min(available, 1 + (rows - 1) / 2048);
}

// Partition has finished writing row order. Use its resident blocks to price the cold corner.
__device__ inline void prepare_prices(PricingWorkspace &work, const SpatialRows &rows, int groups, bool cold) {
    if (groups >= gridDim.x) return;
    int b = blockIdx.x, t = threadIdx.x, g = b % groups, rank = b / groups;
    if (!t) { work.request[b] = 0; work.completed[b] = 0; }
    if (!cold) return;
    cg::this_grid().sync();
    int blocks = pricing_blocks(rows.counts[g], rows.widths[g], groups, g);
    if (blocks == 1 || rank >= blocks) return;
    Candidate best = {1.e-10, INT_MAX, -1};
    for (int i = rank * Width + t; i < rows.counts[g]; i += blocks * Width) {
        int row = rows.order[rows.row_begin[g] + i];
        double v = rows.rhs[row] * rows.scale[row];
        if (v > 1.e-10) best = choose<false>(best, {v, rows.raw[row], row});
    }
    work.value[b][t] = best.value;
    work.row[b][t] = best.owner;
}

__device__ inline Candidate merge_price(const PricingWorkspace &work, const SpatialRows &rows,
                                        Candidate best, int g, int groups, int blocks, int first) {
    for (int rank = first; rank < blocks; ++rank) {
        int b = g + rank * groups, row = work.row[b][threadIdx.x];
        if (row >= 0) best = choose<false>(best, {work.value[b][threadIdx.x], rows.raw[row], row});
    }
    __syncthreads();
    return best;
}

__device__ inline void serve_price_rows(PricingWorkspace &work, const SpatialRows &rows,
                                        int g, int rank, int blocks) {
    __shared__ int command;
    __shared__ double loss[PricingWorkspace::columns];
    int epoch = 0, t = threadIdx.x;
    for (;;) {
        if (!t) {
            int value;
            do { value = PriceFlag(work.request[g]).load(cuda::memory_order_acquire); } while (value == epoch);
            command = value;
        }
        __syncthreads();
        epoch = command;
        if (epoch < 0) return;
        if (t < rows.widths[g]) loss[t] = work.loss[g][t];
        __syncthreads();
        auto best = scan_price_rows(rows, rows.order + rows.row_begin[g], rows.counts[g], loss, rank, blocks);
        work.value[blockIdx.x][t] = best.value;
        work.row[blockIdx.x][t] = best.owner;
        __syncthreads();
        if (!t) PriceFlag(work.completed[blockIdx.x]).store(epoch, cuda::memory_order_release);
        __syncthreads();
    }
}

__device__ inline Candidate cooperative_price(PricingWorkspace &work, const SpatialRows &rows,
                                              int g, int groups, const double *loss, int blocks, int epoch) {
    int t = threadIdx.x;
    if (t < rows.widths[g]) work.loss[g][t] = loss[t];
    __syncthreads();
    if (!t) PriceFlag(work.request[g]).store(epoch, cuda::memory_order_release);
    auto best = scan_price_rows(rows, rows.order + rows.row_begin[g], rows.counts[g], loss, 0, blocks);
    if (!t) {
        for (int rank = 1; rank < blocks; ++rank)
            while (PriceFlag(work.completed[g + rank * groups]).load(cuda::memory_order_acquire) != epoch) {}
    }
    __syncthreads();
    return merge_price(work, rows, best, g, groups, blocks, 1);
}
