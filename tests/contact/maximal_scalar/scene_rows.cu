// Scene-specific assembly for the existing uniform shared-simplex row ABI.
#include <cmath>
#include <cuda_runtime.h>

__device__ double coord(const float *q, const double *r, int axis, bool point) {
  return (point ? double(q[axis]) : 0.) + q[3 + axis] * r[0] +
         q[6 + axis] * r[1] + q[9 + axis] * r[2];
}
__device__ double floor_gap(const float *q, const double *r) {
  double x = q[5], y = q[8], z = q[11];
  return coord(q, r, 2, true) - r[3] * sqrt(x * x + y * y + z * z);
}

template<int Components>
__global__ void assemble(const float *anchor, const float *trial,
                         const int *joint, const double *frame, int nj,
                         const int *body, const double *support, int ns,
                         double gamma, double push, int *ids, float *values,
                         float *bound) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= 12 * nj + ns)
    return;
  constexpr int Slots = Components==4?4:2;
  if constexpr(Components==4){
    for(int j=0;j<Slots;++j){ids[Slots*i+j]=0;values[Slots*i+j]=0.f;}
  }
  if (i >= 12 * nj) {
    int k = i - 12 * nj, b = body[k];
    double g = floor_gap(anchor + 12 * b, support + 4 * k);
    ids[Slots*i]=ids[Slots*i+1]=Components*b + 2%Components;
    double closure=g-floor_gap(trial+12*b,support+4*k);
    if constexpr(Components==4){
      double dz=double(trial[12*b+2])-anchor[12*b+2];
      values[Slots*i]=__double2float_ru(-dz);
      ids[Slots*i+1]=4*b+3;values[Slots*i+1]=__double2float_ru(closure+dz);
    }else{
      values[Slots*i]=float(closure);values[Slots*i+1]=0.f;
    }
    double budget=fmax(0., gamma*fmax(0.,g-8e-7)-push);
    bound[i] = Components==4?__double2float_rd(budget):float(budget);
    return;
  }
  int j = i / 12, component = i % 6, k = component % 3;
  int parent = joint[2 * j], child = joint[2 * j + 1];
  bool point = component < 3;
  const double *p = frame + 12 * j + (point ? 0 : 3), *c = p + 6;
  double a = coord(anchor + 12 * parent, p, k, point),
         b = coord(anchor + 12 * child, c, k, point);
  double s = (i % 12 < 6) ? 1. : -1.;
  double r = b - a, limit = fmax((point ? .0001 : .01) / sqrt(3.), fabs(r));
  const double dp=s*(a-coord(trial+12*parent,p,k,point));
  const double dc=s*(coord(trial+12*child,c,k,point)-b);
  if constexpr(Components==4){
    double tp=point?-s*(double(trial[12*parent+k])-anchor[12*parent+k]):0.;
    double tc=point?s*(double(trial[12*child+k])-anchor[12*child+k]):0.;
    ids[4*i]=4*parent+k;values[4*i]=__double2float_ru(tp);
    ids[4*i+1]=4*parent+3;values[4*i+1]=__double2float_ru(dp-tp);
    ids[4*i+2]=4*child+k;values[4*i+2]=__double2float_ru(tc);
    ids[4*i+3]=4*child+3;values[4*i+3]=__double2float_ru(dc-tc);
  }else{
    ids[2*i]=Components*parent + k%Components; values[2*i]=float(dp);
    ids[2*i+1]=Components*child + k%Components; values[2*i+1]=float(dc);
  }
  bound[i] = Components==4?__double2float_rd(limit-s*r):float(limit-s*r);
}

extern "C" int revolute_ground(const float *anchor, const float *trial,
                               const int *joint, const double *frame, int nj,
                               const int *body, const double *supports, int ns,
                               double gamma, double push, int *ids,
                               float *values, float *bound,
                               cudaStream_t stream) {
  assemble<1><<<(12 * nj + ns + 127) / 128, 128, 0, stream>>>(
      anchor, trial, joint, frame, nj, body, supports, ns, gamma, push, ids,
      values, bound);
  return cudaGetLastError();
}

extern "C" int revolute_ground_xyz(const float *anchor, const float *trial,
                               const int *joint, const double *frame, int nj,
                               const int *body, const double *supports, int ns,
                               double gamma, double push, int *ids,
                               float *values, float *bound,
                               cudaStream_t stream) {
  assemble<3><<<(12 * nj + ns + 127) / 128, 128, 0, stream>>>(
      anchor, trial, joint, frame, nj, body, supports, ns, gamma, push, ids,
      values, bound);
  return cudaGetLastError();
}

extern "C" int revolute_ground_common(const float *anchor, const float *trial,
                               const int *joint, const double *frame, int nj,
                               const int *body, const double *supports, int ns,
                               double gamma, double push, int *ids,
                               float *values, float *bound,
                               cudaStream_t stream) {
  assemble<4><<<(12 * nj + ns + 127) / 128, 128, 0, stream>>>(
      anchor, trial, joint, frame, nj, body, supports, ns, gamma, push, ids,
      values, bound);
  return cudaGetLastError();
}

template<int Components>
__global__ void apply(float *anchor, const float *trial, const float *factor,
                      int n, const int *status) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < n * 12 && !status[2]) {
    double a = anchor[k];
    anchor[k] = float(a + factor[Components*(k/12) + (Components==4 && k%12>=3?3:k%3%Components)] * (double(trial[k]) - a));
  }
}
extern "C" int apply_body(float *anchor, const float *trial,
                          const float *factor, int n, const int *status,
                          cudaStream_t stream) {
  apply<1><<<(12 * n + 127) / 128, 128, 0, stream>>>(anchor, trial, factor, n,
                                                  status);
  return cudaGetLastError();
}

extern "C" int apply_body_xyz(float *anchor, const float *trial,
                          const float *factor, int n, const int *status,
                          cudaStream_t stream) {
  apply<3><<<(12 * n + 127) / 128, 128, 0, stream>>>(anchor, trial, factor, n,
                                                  status);
  return cudaGetLastError();
}

extern "C" int apply_body_common(float *anchor, const float *trial,
                          const float *factor, int n, const int *status,
                          cudaStream_t stream) {
  apply<4><<<(12 * n + 127) / 128, 128, 0, stream>>>(anchor, trial, factor, n,
                                                  status);
  return cudaGetLastError();
}

// Coefficients and gaps stay in the detection arena; only endpoint IDs change.
__global__ void map_pairs(const int *pairs, const int *count, int capacity,
                          const int *owner, int *mapped) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < min(*count, capacity);
       i += gridDim.x * blockDim.x) {
    mapped[5 * i] = pairs[5 * i];
    for (int k = 1; k <= 4; ++k)
      mapped[5 * i + k] = owner[pairs[5 * i + k]];
  }
}
extern "C" int remap_pairs(const int *pairs, const int *count, int capacity,
                           const int *owner, int *mapped, cudaStream_t stream) {
  map_pairs<<<32, 128, 0, stream>>>(pairs, count, capacity, owner, mapped);
  return cudaGetLastError();
}

// Each body's three progress weights sum to one, matching the scalar objective
// on the diagonal. Material second moments use the same ordering as the oracle.
template<int Components>
__global__ void axis_weights(const float *anchor,const float *trial,const double *moments,
                             int bodies,float *weights){
    int b=blockIdx.x*blockDim.x+threadIdx.x;
    if(b>=bodies)return;
    double energy[Components]{}, total=0.;
    const double *m=moments+10*b;
    for(int k=0;k<3;++k){
        int col=12*b+k;
        double v=double(trial[col])-anchor[col], a[3];
        for(int i=0;i<3;++i)a[i]=double(trial[col+3*(1+i)])-anchor[col+3*(1+i)];
        double e=m[0]*v*v;
        for(int i=0;i<3;++i)for(int j=0;j<3;++j)e+=a[i]*m[1+3*i+j]*a[j];
        if constexpr(Components==4){
            energy[k]=m[0]*v*v;energy[3]+=e-energy[k];
        }else energy[k]=e;
    }
    for(int k=0;k<Components;++k){energy[k]=fmax(0.,energy[k]);total+=energy[k];}
    for(int k=0;k<Components;++k)weights[Components*b+k]=total?float(energy[k]/total):1.f/Components;
}
extern "C" int body_progress(const float *anchor,const float *trial,const double *moments,
                             int bodies,float *weights,cudaStream_t stream){
    axis_weights<3><<<(bodies+127)/128,128,0,stream>>>(anchor,trial,moments,bodies,weights);
    return cudaGetLastError();
}
extern "C" int body_progress_common(const float *anchor,const float *trial,const double *moments,
                             int bodies,float *weights,cudaStream_t stream){
    axis_weights<4><<<(bodies+127)/128,128,0,stream>>>(anchor,trial,moments,bodies,weights);
    return cudaGetLastError();
}
#include "velocity.cuh"
