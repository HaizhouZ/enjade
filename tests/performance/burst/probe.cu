#include <cuda_runtime.h>
__global__ void basis(float* p,int* it,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)p[i]=(i==*it);}
__global__ void record(const float* a,float* h,int* it,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)h[(long long)*it*n+i]=a[i];}
__global__ void advance(int* it){++*it;}
extern "C" int probe_begin(float*p,int*it,int n,void*s){basis<<<(n+255)/256,256,0,(cudaStream_t)s>>>(p,it,n);return cudaGetLastError();}
extern "C" int probe_end(float*a,float*h,int*it,int n,void*s){record<<<(n+255)/256,256,0,(cudaStream_t)s>>>(a,h,it,n);advance<<<1,1,0,(cudaStream_t)s>>>(it);return cudaGetLastError();}
