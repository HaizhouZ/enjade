#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cmath>
#include "common/assemble.cuh"
#include "common/element_device.cuh"
#include "common/factor_consumer.cuh"
namespace cg=cooperative_groups;
constexpr int THREADS=320;
__global__ void body_rows(const int*rp,const unsigned short*col,float*val,const __grid_constant__ Assembly spec_value,int n,int bodies){
 const Assembly*spec=&spec_value;
 int body=blockIdx.y;extern __shared__ int peers[];
 for(int j=threadIdx.x;j<bodies;j+=blockDim.x)peers[j]=0;
 __syncthreads();
 for(int v=spec->soft+spec->body_ranges[body]+threadIdx.x;v<spec->soft+spec->body_ranges[body+1];v+=blockDim.x){
  for(int pos=spec->coff[v];pos<spec->coff[v+1];pos++){
   int slot=spec->cinc[pos]/4;
   for(int h=0;h<4;h++){int u=spec->ids[h*spec->cap+slot];if(u>=0){int peer=spec->I[spec->body_offset+u];if(peer>=0)atomicExch(peers+peer,1);}}
  }
 }
 __syncthreads();
 int start=rp[spec->soft*3+body*6],end=rp[spec->soft*3+(body+1)*6];
 for(int at=start+blockIdx.x*128+threadIdx.x;at<end;at+=gridDim.x*128)val[at]=body_coefficient(*spec,spec->entry_rows[at],col[at],peers);
}
__device__ void sums(cg::grid_group grid,float a,float b,float c,float d,float f,
                    float* scratch,float* work,float* out){
 float v[5]={a,b,c,d,f};int lane=threadIdx.x%32,warp=threadIdx.x/32;
 #pragma unroll
 for(int k=0;k<5;k++){
  for(int off=16;off;off/=2)v[k]+=__shfl_down_sync(0xffffffff,v[k],off);
  if(lane==0)scratch[k*10+warp]=v[k];
 }
 __syncthreads();
 if(threadIdx.x<5){float x=0;for(int w=0;w<10;w++)x+=scratch[threadIdx.x*10+w];work[blockIdx.x*5+threadIdx.x]=x;}
 grid.sync();
 if(blockIdx.x==0&&threadIdx.x<5){float x=0;for(int b=0;b<gridDim.x;b++)x+=work[b*5+threadIdx.x];out[threadIdx.x]=x;}
 grid.sync();
}
__global__ __launch_bounds__(320,1) void burst(const int* rp,const unsigned short* col,const float* val,const int* bounds,
 const float* inverse,const int* unit_start,const int* unit_size,
 const float* rhs,const float* history,float* exchange,float* work,float* out,
 float* result,float* history_out,float* residual_out,int n,int iterations,const __grid_constant__ Assembly spec_value,float* validation,int debug){
 const Assembly*spec=&spec_value;
 auto grid=cg::this_grid();int t=threadIdx.x,lo=bounds[blockIdx.x],hi=bounds[blockIdx.x+1];
 int row=lo+t,nr=hi-lo,base=rp[lo],nz=rp[hi]-base;
 extern __shared__ unsigned char storage[];
 float* values=(float*)storage;
 unsigned short* columns=(unsigned short*)(values+nz);
 int* rows=(int*)(storage+((nz*6+3)&~3));
 float* rr=(float*)(rows+nr+1);float* scratch=rr+THREADS;
 for(int j=t;j<nz;j+=THREADS){values[j]=debug==16?validation[base+j]:val[base+j];columns[j]=col[base+j];}
 __syncthreads();
 for(int j=t;j<=nr;j+=THREADS)rows[j]=rp[lo+j]-base;
 float* block_values=scratch+50;
 float* block_forces=block_values+192*32;
 float r=0,e=0,img=0,x=0,p=0,z=0,inv[6];int first=0,count=0;
 bool active=row<hi;
 __syncthreads();

 if(debug!=16){
 for(int chunk=spec->resident_offsets[blockIdx.x];chunk<spec->resident_offsets[blockIdx.x+1];chunk+=192){
  if(t<192 && chunk+t<spec->resident_offsets[blockIdx.x+1]){
   int element=spec->resident_elements[chunk+t];const unsigned long long* a=spec->native_args;
   if(element<spec->membrane_elements){
    element_device0(block_values,spec->F,block_forces,(const float*)a[1],(const float*)a[4],(const float*)a[5],spec->I,(const float*)a[2],(const float*)a[6],(const float*)a[7],(const float*)a[8],(const float*)a[0],(const int*)a[3]+element*7,192,1,192,t,spec->native_nf,spec->native_ni,t,1);
    const Element&el=spec->elements[element];
    block_values[6*192+t]=el.rest[0];block_values[7*192+t]=el.rest[1];
    block_values[8*192+t]=el.rest[2];block_values[15*192+t]=el.rest[3];
    block_values[16*192+t]=el.c[3];block_values[17*192+t]=el.measure;
    block_values[18*192+t]=(el.flags&2)?2*el.c[2]/spec->dt:0;
    block_values[19*192+t]=(el.flags&1)?1:0;
   }else
    element_device1(block_values,spec->F,block_forces,(const float*)a[1],(const float*)a[10],spec->I,(const float*)a[2],(const float*)a[11],(const uint*)a[12],(const float*)a[13],(const float*)a[0],(const int*)a[9]+(element-spec->membrane_elements)*7,192,1,192,t,spec->native_nf,spec->native_ni,t,1);
  }
  __syncthreads();
  if(debug!=12&&active&&row<spec->soft*3){
   int vertex=row/3,axis=row%3;
   for(int item=spec->offsets[vertex];item<spec->offsets[vertex+1];item++){
    int code=spec->resident_inc[item],local=code/4-(chunk-spec->resident_offsets[blockIdx.x]);
    if(local>=0&&local<192){
     int corner=code%4,element=spec->resident_elements[chunk+local],arity=element<spec->membrane_elements?3:4;
     r+=block_forces[(corner*3+axis)*192+local];

    }
   }
  }
  if(debug!=12){
   int chunk_id=spec->coefficient_offsets[blockIdx.x]+(chunk-spec->resident_offsets[blockIdx.x])/192;
   for(int at=spec->block_bounds[chunk_id]+t;at<spec->block_bounds[chunk_id+1];at+=THREADS){
    float accum[9]={0,0,0,0,0,0,0,0,0};
    for(int k=spec->block_offsets[at];k<spec->block_offsets[at+1];k++){
     int code=spec->block_sources[k],element_local=code/16,local=element_local-(chunk-spec->resident_offsets[blockIdx.x]);
     if(local>=0&&local<192){
      int element=spec->resident_elements[chunk+local];
      shared_block_add(*spec,element,(code%16)/4,code%4,block_values,local,accum);
     }
    }
    #pragma unroll
    for(int a=0;a<3;a++)for(int b=0;b<3;b++){values[spec->block_targets[at*6+a]-base+b]+=accum[a*3+b];
     if(spec->block_targets[at*6+3+b]>=0)values[spec->block_targets[at*6+3+b]-base+a]+=accum[a*3+b];}
   }
  }
  __syncthreads();
 }
 if(debug==12||debug==13)return;
 if(active&&row<spec->soft*3)r+=soft_contact_row_add(*spec,row,values,columns,rows[t],rows[t+1]);
 if(debug==14)return;
 __syncthreads();
 if(active&&row<spec->soft*3){
  r+=contact_row(*spec,row/3,row%3,values,columns,rows[t],rows[t+1]);
 }
 __syncthreads();
 }
 if(debug==15)return;
 if(debug==16&&active)r=validation[rp[n]+row];
 if(debug==1||debug==2){for(int j=t;j<nz;j+=THREADS)validation[base+j]=values[j];}

 if(active){if(row>=spec->soft*3&&debug!=16)r=rhs[row];e=history[row];first=unit_start[row]-lo;count=unit_size[row];}
 #pragma unroll
 for(int j=0;j<6;j++)inv[j]=(active&&row>=spec->soft*3)?spec->body_inverse[(row-spec->soft*3)*6+j]:0;
 if(active&&row<spec->soft*3){
  float hh[9];int vr=row-row%3;
  #pragma unroll
  for(int a=0;a<3;a++)for(int b=0;b<3;b++)hh[a*3+b]=readentry(values,columns,rows,vr-lo+a,vr+b);
  float det=hh[0]*(hh[4]*hh[8]-hh[5]*hh[7])-hh[1]*(hh[3]*hh[8]-hh[5]*hh[6])+hh[2]*(hh[3]*hh[7]-hh[4]*hh[6]);
  int i=row%3;
  #pragma unroll
  for(int j=0;j<3;j++){int a=(i+1)%3,b=(i+2)%3,c=(j+1)%3,d=(j+2)%3;inv[j]=det>0?(hh[c*3+a]*hh[d*3+b]-hh[c*3+b]*hh[d*3+a])/det:0;}
 }
 if((debug==1||debug==2)&&active){validation[rp[n]+row]=r;for(int j=0;j<6;j++)validation[rp[n]+n+row*6+j]=inv[j];}

 if(debug==10)return;
 rr[t]=r;__syncthreads();
 float origz=0;
 for(int j=0;j<count;j++)origz+=inv[j]*rr[first+j];
 float rhsnorm=r*origz;
 if(active)for(int j=rows[t];j<rows[t+1];j++)img+=values[j]*history[columns[j]];
 sums(grid,e*e,e*img,e*r,rhsnorm,0,scratch,work,out);
 float h=out[1];bool valid=isfinite(out[0])&&isfinite(h)&&isfinite(out[2])&&(out[0]==0||h>0);
 float seed=valid&&out[0]>0?out[2]/h:0,threshold=out[3]*0x1p-40f;
 x=seed*e;r-=seed*img;rr[t]=r;__syncthreads();
 for(int j=0;j<count;j++)z+=inv[j]*rr[first+j];
 sums(grid,r*z,img*z,0,0,0,scratch,work,out);
 float rho=out[0]<=threshold?0:out[0];
 if(!isfinite(out[0])||out[0]<0||!isfinite(out[1])||!valid)rho=0;
 float gamma=valid&&h>0&&rho>0?out[1]/h:0;
 p=z-gamma*e;if(active)exchange[row]=p;grid.sync();
 for(int it=0;it<iterations;it++){
  float action=0;if(active)for(int j=rows[t];j<rows[t+1];j++)action+=values[j]*exchange[columns[j]];
  sums(grid,p*action,0,0,0,0,scratch,work,out);
  float curvature=out[0];float alpha=rho>0&&curvature>0?rho/curvature:0;
  r-=alpha*action;x+=alpha*p;rr[t]=r;__syncthreads();
  z=0;for(int j=0;j<count;j++)z+=inv[j]*rr[first+j];
  sums(grid,r*z,img*z,img*p,0,0,scratch,work,out);
  float newrho=out[0]<=threshold?0:out[0];float beta=rho>0&&curvature>0?newrho/rho:0;
  float numerator=curvature>0&&valid?out[1]+beta*out[2]:0;
  if(!isfinite(numerator)||!isfinite(out[0]))valid=false;
  gamma=valid&&h>0&&newrho>0?numerator/h:0;
  p=z+beta*p-gamma*e;if(newrho<=0)p=0;rho=newrho;
  if(active)exchange[row]=p;
  if(it+1<iterations)grid.sync();
 }
 if(active){result[row]=x;history_out[row]=rho>0?p*rsqrtf(rho):p;residual_out[row]=r;}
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

extern "C" int prepare_body(const int*rp,const unsigned short*col,float*val,const Assembly*spec,int n,int bodies,void*stream){body_rows<<<dim3(4,bodies),128,bodies*4,(cudaStream_t)stream>>>(rp,col,val,*spec,n,bodies);return cudaGetLastError();}
