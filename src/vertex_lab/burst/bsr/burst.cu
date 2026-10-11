#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cmath>
namespace cg=cooperative_groups;
#ifndef THREAD_COUNT
#define THREAD_COUNT 320
#endif
constexpr int THREADS=THREAD_COUNT, WARPS=THREADS/32;
template<int K>
__device__ __forceinline__ void sums(cg::grid_group grid,float a,float b,float c,float d,float f,
                    float* scratch,float* work,float* out,int &generation){
 work+=(generation++%2)*gridDim.x*5;
 float v[5]={a,b,c,d,f};int lane=threadIdx.x%32,warp=threadIdx.x/32;
 #pragma unroll
 for(int k=0;k<K;k++){
  for(int off=16;off;off/=2)v[k]+=__shfl_down_sync(0xffffffff,v[k],off);
  if(lane==0)scratch[k*WARPS+warp]=v[k];
 }
 __syncthreads();
 if(warp<K){
  float x=lane<WARPS?scratch[warp*WARPS+lane]:0;
  for(int off=16;off;off/=2)x+=__shfl_down_sync(0xffffffff,x,off);
  if(lane==0)work[warp*gridDim.x+blockIdx.x]=x;
 }
 grid.sync();
 if(warp<K){
  float x=0;
  for(int block=lane;block<gridDim.x;block+=32)x+=work[warp*gridDim.x+block];
  for(int off=16;off;off/=2)x+=__shfl_down_sync(0xffffffff,x,off);
  if(lane==0)out[warp]=x;
 }
 __syncthreads();
}
__global__ void burst(const int* rp,const unsigned short* col,const float* val,const int* bounds,
 const int* refs,const int* tile_offsets,const int* tile_ids,const unsigned short* local_refs,const float* inverse,const int* unit_start,const int* unit_size,
 const float* rhs,const float* history,float* exchange,float* work,float* out,
 float* result,float* history_out,float* residual_out,int n,int iterations,
 float* native_result,float* soft_result,float* native_history,float* native_residual,int soft){
 auto grid=cg::this_grid();int t=threadIdx.x,lo=bounds[blockIdx.x],hi=bounds[blockIdx.x+1];
 int row=lo+t,nr=hi-lo,base=rp[lo/3],nz=rp[hi/3]-base;
 int unique_base=tile_offsets[blockIdx.x],unique_count=tile_offsets[blockIdx.x+1]-unique_base;
 extern __shared__ unsigned char storage[];
 float* values=(float*)storage;
 unsigned short* columns=(unsigned short*)(values+unique_count*9);
 unsigned short* shared_refs=columns+nz;
 float* rr=(float*)(storage+unique_count*36+nz*4);float* scratch=rr+nr;out=scratch+5*WARPS;int generation=0;
 int begin=row<hi?rp[row/3]-base:0,end=row<hi?rp[row/3+1]-base:0;
 for(int j=t;j<unique_count*9;j+=THREADS)values[j]=val[tile_ids[unique_base+j/9]*9+j%9];
 for(int j=t;j<nz;j+=THREADS){columns[j]=col[base+j];shared_refs[j]=local_refs[base+j];}
 float r=0,e=0,img=0,x=0,p=0,z=0,inv[6];int first=0,count=0;
 bool active=row<hi;
 if(active){r=rhs[row];e=history[row];first=unit_start[row]-lo;count=unit_size[row];}
 #pragma unroll
 for(int j=0;j<6;j++)inv[j]=active?inverse[row*6+j]:0;
 if(active)rr[t]=r;__syncthreads();
 float diag[3]={inv[3],inv[4],inv[5]};
 float origz=0;
 for(int j=0;j<count;j++)origz+=inv[j]*rr[first+j];
 float rhsnorm=r*origz;
 if(active)for(int j=begin;j<end;j++){int ref=shared_refs[j],pos=(ref>>1)*9,axis=row%3;for(int a=0;a<3;a++)img+=values[pos+((ref&1)?a*3+axis:axis*3+a)]*history[columns[j]*3+a];}
 if(active&&count==3)for(int j=0;j<3;j++)img+=diag[j]*history[unit_start[row]+j];
 sums<4>(grid,e*e,e*img,e*r,rhsnorm,0,scratch,work,out,generation);
 float h=out[1];bool valid=isfinite(out[0])&&isfinite(h)&&isfinite(out[2])&&(out[0]==0||h>0);
 float seed=valid&&out[0]>0?out[2]/h:0,threshold=out[3]*0x1p-40f;
 x=seed*e;r-=seed*img;if(active)rr[t]=r;__syncthreads();
 for(int j=0;j<count;j++)z+=inv[j]*rr[first+j];
 if(active)exchange[row]=z;
 sums<2>(grid,r*z,img*z,0,0,0,scratch,work,out,generation);
 float rho=out[0]<=threshold?0:out[0];
 if(!isfinite(out[0])||out[0]<0||!isfinite(out[1])||!valid)rho=0;
 float gamma=valid&&h>0&&rho>0?out[1]/h:0;
 p=z-gamma*e;float previous_action=0,beta_image=0;bool zero_direction=false;
 for(int it=0;it<iterations;it++){
  float action=0;if(active)for(int j=begin;j<end;j++){int ref=shared_refs[j],pos=(ref>>1)*9,axis=row%3;for(int a=0;a<3;a++)action+=values[pos+((ref&1)?a*3+axis:axis*3+a)]*exchange[columns[j]*3+a];}
  if(active&&count==3)for(int j=0;j<3;j++)action+=diag[j]*exchange[unit_start[row]+j];
  action=zero_direction?0:action+beta_image*previous_action-gamma*img;
  previous_action=action;
  sums<1>(grid,p*action,0,0,0,0,scratch,work,out,generation);
  float curvature=out[0];float alpha=rho>0&&curvature>0?rho/curvature:0;
  r-=alpha*action;x+=alpha*p;if(active)rr[t]=r;__syncthreads();
  z=0;for(int j=0;j<count;j++)z+=inv[j]*rr[first+j];
  if(active)exchange[row]=z;
  sums<3>(grid,r*z,img*z,img*p,0,0,scratch,work,out,generation);
  float newrho=out[0]<=threshold?0:out[0];float beta=rho>0&&curvature>0?newrho/rho:0;
  float numerator=curvature>0&&valid?out[1]+beta*out[2]:0;
  if(!isfinite(numerator)||!isfinite(out[0]))valid=false;
  gamma=valid&&h>0&&newrho>0?numerator/h:0;
  p=z+beta*p-gamma*e;if(newrho<=0)p=0;rho=newrho;
  beta_image=beta;zero_direction=newrho<=0;
 }
 if(active){result[row]=x;history_out[row]=rho>0?p*rsqrtf(rho):p;residual_out[row]=r;
 if(native_result){native_result[row]=x;if(row<soft*3)soft_result[row]=x;native_history[row]=history_out[row];native_residual[row]=r;}}
}
extern "C" int launch(void** args,int blocks,int shared,void* stream){
 cudaError_t e=cudaFuncSetAttribute(burst,cudaFuncAttributeMaxDynamicSharedMemorySize,shared);if(e)return e;
 return cudaLaunchCooperativeKernel((void*)burst,blocks,THREADS,args,shared,(cudaStream_t)stream);
}
extern "C" int resources(int shared,int* out){
 cudaFuncAttributes a;cudaError_t e=cudaFuncGetAttributes(&a,burst);if(e)return e;
 out[0]=a.numRegs;out[1]=a.localSizeBytes;out[2]=a.sharedSizeBytes;
 e=cudaFuncSetAttribute(burst,cudaFuncAttributeMaxDynamicSharedMemorySize,shared);if(e)return e;
 return cudaOccupancyMaxActiveBlocksPerMultiprocessor(out+3,burst,THREADS,shared);
}
