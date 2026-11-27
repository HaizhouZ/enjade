// Prepare coordinate bounds and objective, then publish the jointly certified solution.
#include <cuda_runtime.h>
__global__ void prepare(const float *delta, const float *caps, int soft, int vertices,
                        int bodies, float *box, float *weight) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < soft) {
        double norm = 0.;
        for (int k = 0; k < 3; ++k) {
            double d = delta[3 * v + k];
            norm += d * d;
        }
        for (int k = 0; k < 3; ++k) {
            double d = delta[3 * v + k];
            box[3 * v + k] = k == 2 ? caps[v] : 1.f;
            weight[3 * v + k] = norm ? float(d * d / norm) : 0.f;
        }
    } else if (v < soft + bodies) {
#ifdef VERTEX_BODY_XYZ
        for(int k=0;k<3;++k)box[3*v+k]=k==2?caps[vertices+v-soft]:1.f;
#else
        box[3 * soft + v - soft] = caps[vertices + v - soft];
        weight[3 * soft + v - soft] = 1.f;
#endif
    }
}
extern "C" int prepare_points(const float *delta, const float *caps, int soft, int vertices,
                              int bodies, float *box, float *weight, cudaStream_t stream) {
    prepare<<<(soft+bodies+127)/128,128,0,stream>>>(delta,caps,soft,vertices,bodies,box,weight);
    return cudaGetLastError();
}
__global__ void accept(float *delta, float *next, const float *alpha,
                       int soft, int vertices, int bodies, const int *status) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (status[2]) return;
    if (v < soft) {
        for (int k = 0; k < 3; ++k)
            delta[3*v+k] *= alpha[3*v+k];
        next[v] = 1.f;
    } else if (v < soft+bodies) {
        #ifdef VERTEX_BODY_XYZ
        next[vertices+v-soft] = 1.f;
#else
        next[vertices+v-soft] = alpha[3*soft+v-soft];
#endif
    }
}
extern "C" int publish_points(float *delta, float *next, const float *alpha, int soft,
                              int vertices, int bodies, const int *status, cudaStream_t stream) {
    accept<<<(soft+bodies+127)/128,128,0,stream>>>(delta,next,alpha,soft,vertices,bodies,status);
    return cudaGetLastError();
}

// Captured while-loop replays the same node with a decreasing sweep counter.
__global__ void trace_fraction(float *trace,float *alpha,const int *remaining,int n,int outer_count,bool record,unsigned long long *times){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int outer=outer_count?1+outer_count-*remaining:0;
    if(i==0 && times){
        unsigned long long now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        times[2*outer+(n!=0)]=now;
    }
    if(i<n){
        if(record)trace[outer*n+i]=alpha[i];
        else alpha[i]=trace[outer*n+i];
    }
}
extern "C" int trace_points(float *trace,float *alpha,const int *remaining,int n,int outer_count,int record,unsigned long long *times,cudaStream_t stream){
    trace_fraction<<<n?(n+127)/128:1,n?128:1,0,stream>>>(trace,alpha,remaining,n,outer_count,record,times);
    return cudaGetLastError();
}

#ifdef VERTEX_BODY_XYZ
__global__ void scale_body_motion(float *motion,const float *alpha,int ns,int nb,const int *status){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<12*nb && !status[2])motion[i]*=alpha[3*(ns+i/12)+i%3];
}
extern "C" int accept_body_motion(float *motion,const float *alpha,int ns,int nb,const int *status,cudaStream_t stream){
    scale_body_motion<<<(12*nb+127)/128,128,0,stream>>>(motion,alpha,ns,nb,status);
    return cudaGetLastError();
}
#endif
