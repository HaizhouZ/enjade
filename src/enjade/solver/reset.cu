// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// A segment describes one disjoint region of an environment's live state.
// Initial values come from an immutable device buffer or an integer progression.
#include <cuda_runtime.h>
#include <cstdint>

namespace {
struct Segment {
    uint32_t* dst;
    uint32_t* src;
    int64_t count, world, first, increment, stride;
};
static_assert(sizeof(Segment) == 7 * sizeof(int64_t));

template <class Mask, bool Save = false>
__global__ void reset_episodes(const Segment* segments, const Mask* mask) {
    const Segment& s = segments[blockIdx.x];
    if (!Save && !mask[s.world]) return;
    for (int64_t i = threadIdx.x; i < s.count; i += blockDim.x) {
        if constexpr (Save)
            s.src[i] = s.dst[i * s.stride];
        else
            s.dst[i * s.stride] = s.src ? s.src[i] : uint32_t(s.first + i * s.increment);
    }
}
}  // namespace

extern "C" int vertex_reset_episodes(const void* table, int count, const void* mask,
                                     int width, cudaStream_t stream) {
    auto segments = static_cast<const Segment*>(table);
    if (width == 4)
        reset_episodes<<<count, 128, 0, stream>>>(segments, static_cast<const int32_t*>(mask));
    else if (width == 1)
        reset_episodes<<<count, 128, 0, stream>>>(segments, static_cast<const uint8_t*>(mask));
    else
        return int(cudaErrorInvalidValue);
    return int(cudaGetLastError());
}

// Only checkpoint tables supply writable scratch for every source.
extern "C" int vertex_save_segments(const void* table, int count, cudaStream_t stream) {
    reset_episodes<int, true><<<count, 128, 0, stream>>>(static_cast<const Segment*>(table), nullptr);
    return int(cudaGetLastError());
}
