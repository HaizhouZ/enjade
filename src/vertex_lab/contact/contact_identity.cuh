#include <stdint.h>
#include <cuda_runtime.h>

#ifndef VERTEX_CONTACT_IDENTITY_ATOMICS
#define VERTEX_CONTACT_IDENTITY_ATOMICS
__device__ __forceinline__ uint64_t contact_key_cas(uint64_t* p, uint64_t expected, uint64_t value) {
 return atomicCAS(reinterpret_cast<unsigned long long*>(p),static_cast<unsigned long long>(expected),static_cast<unsigned long long>(value));
}
__device__ __forceinline__ uint64_t contact_support_min(uint64_t* p, uint64_t value) {
 return atomicMin(reinterpret_cast<unsigned long long*>(p),static_cast<unsigned long long>(value));
}
#endif

#ifndef VERTEX_CONTACT_PACKET_ACCESS
#define VERTEX_CONTACT_PACKET_ACCESS
__device__ __forceinline__ void contact_load4(float* out, const float* in) {
    float a,b,c,d;
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(a), "=f"(b), "=f"(c), "=f"(d) : "l"(in));
    out[0]=a; out[1]=b; out[2]=c; out[3]=d;
}
__device__ __forceinline__ void contact_store4(float* out, const float* in) {
    asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};"
                 : : "l"(out), "f"(in[0]), "f"(in[1]), "f"(in[2]), "f"(in[3]));
}
#endif
