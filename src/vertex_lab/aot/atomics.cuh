// TileLang 0.1.14 has no compare-and-swap intrinsic. Preserve one 64-bit CAS.
#pragma once
#include <stdint.h>
__device__ __forceinline__ uint64_t vertex_atomic_cas(uint64_t* address, uint64_t expected, uint64_t value) {
    return atomicCAS(reinterpret_cast<unsigned long long*>(address),
                     static_cast<unsigned long long>(expected),
                     static_cast<unsigned long long>(value));
}
