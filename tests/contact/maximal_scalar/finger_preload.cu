#include <cuda_runtime.h>

__global__ void apply_preload(float *left, float *right, float preload) {
    float *command = threadIdx.x == 0 ? left : right;
    float closure = fminf(1.f, fmaxf(0.f, (0.025f - command[0]) / (0.025f - 0.0003f)));
    command[2] -= preload * closure;
}

extern "C" int finger_preload(float *left, float *right, float preload, cudaStream_t stream) {
    apply_preload<<<1, 2, 0, stream>>>(left, right, preload);
    return cudaGetLastError();
}
