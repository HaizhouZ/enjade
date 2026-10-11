#define NEIGHBORHOOD_MATERIAL
#include "../bsr/assemble.cu"
#include "paired-raw-element.cuh"
__device__ __forceinline__ void raw_add(const Assembly&s,int type,int a,int b,const float*f,float*h){
 if(type==0){constexpr int local=0,count=1;float*result=h;
  if(f[19*count+local]==0)return;
  float m0=f[6*count+local]*((a==1)-(a==0))+f[8*count+local]*((a==2)-(a==0));
  float m1=f[7*count+local]*((a==1)-(a==0))+f[15*count+local]*((a==2)-(a==0));
  float n0=f[6*count+local]*((b==1)-(b==0))+f[8*count+local]*((b==2)-(b==0));
  float n1=f[7*count+local]*((b==1)-(b==0))+f[15*count+local]*((b==2)-(b==0));
  float dp=m0*n0+m1*n1;
  float nc=m0*(f[27*count+local]*n0+f[28*count+local]*n1)+m1*(f[28*count+local]*n0+f[29*count+local]*n1);
  float cc=f[31*count+local]*(m1*n0-m0*n1),diagonal=f[30*count+local]*dp;
  float f0[3],f1[3],ga[3],gb[3],normal[3],fa[3],fb[3];
  #pragma unroll
  for(int i=0;i<3;i++){
   f0[i]=f[i*count+local];f1[i]=f[(3+i)*count+local];normal[i]=f[(24+i)*count+local];
   ga[i]=m0*f[(9+i)*count+local]+m1*f[(12+i)*count+local];
   gb[i]=n0*f[(9+i)*count+local]+n1*f[(12+i)*count+local];
   fa[i]=m0*f0[i]+m1*f1[i];fb[i]=n0*f0[i]+n1*f1[i];
  }
  float damping=f[18*count+local];
  #pragma unroll
  for(int i=0;i<3;i++)_Pragma("unroll") for(int j=0;j<3;j++){
   float v=f[16*count+local]*ga[i]*gb[j]+diagonal*(i==j)-normal[i]*normal[j]*nc;
   v+=cc*((j==(i+2)%3)*normal[(i+1)%3]-(j==(i+1)%3)*normal[(i+2)%3]);
   v+=damping*(dp*(f0[i]*f0[j]+f1[i]*f1[j])+fb[i]*fa[j]);
   result[i*3+j]+=v*f[17*count+local];
  }
 }
 else {
  #pragma unroll
  for(int i=0;i<3;i++){
   float ai=a==0?f[i]:a==1?f[3+i]:a==2?f[6+i]:f[9+i];
   #pragma unroll
   for(int j=0;j<3;j++){
    float bj=b==0?f[j]:b==1?f[3+j]:b==2?f[6+j]:f[9+j];
    h[i*3+j]+=f[12]*ai*bj;
   }
  }
 }
}

__device__ __forceinline__ void publish_owner(const Assembly&s,int k,int d,const int*dst,float*out,float*rout,float*val,float*inverse,float*rhs){
 if(d<0){
  int v=(-d-1)/3;bool contact=s.coff[v]!=s.coff[v+1];
  if(contact){int*active=(int*)s.resident_offsets;active[1+atomicAdd(active,1)]=v;}
  #pragma unroll
  for(int a=0;a<3;a++){
   if(!contact){float3 row=make_float3(out[a*3],out[a*3+1],out[a*3+2]);rout[a]+=plane_diagonal(s,v,a,row);out[a*3]=row.x;out[a*3+1]=row.y;out[a*3+2]=row.z;}
   rhs[v*3+a]=rout[a];
  }
  float det=out[0]*(out[4]*out[8]-out[5]*out[7])-out[1]*(out[3]*out[8]-out[5]*out[6])+out[2]*(out[3]*out[7]-out[4]*out[6]);
  #pragma unroll
  for(int i=0;i<3;i++){
   #pragma unroll
   for(int j=0;j<3;j++){
    inverse[(v*3+i)*6+3+j]=out[i*3+j];
    if(!contact){int aa=(i+1)%3,b=(i+2)%3,c=(j+1)%3,e=(j+2)%3;inverse[(v*3+i)*6+j]=det>0?(out[c*3+aa]*out[e*3+b]-out[c*3+b]*out[e*3+aa])/det:0;}
   }
  }
 }else{
  #pragma unroll
  for(int i=0;i<3;i++){
   #pragma unroll
   for(int j=0;j<3;j++)val[dst[k*6+i]+j]=out[i*3+j];
  }
 }
}

__global__ __launch_bounds__(128) void indexed_owner_material(const __grid_constant__ Assembly s,
 int tasks,const int*dst,const int*ofs,const int*ids0,const int*ids1,const int*src,const int*membranes,float*val,float*inverse,float*rhs){
 int lane=blockIdx.x*blockDim.x+threadIdx.x;if(lane>=tasks)return;
 int k=ids0[lane],k1=ids1[lane],d=dst[k*6];float out[9]={},out1[9]={},rout[3]={};
 const auto*na=s.native_args;const float*gs=(const float*)na[1];const float*ms=(const float*)na[2];
 float dt=s.F[s.I[48]],scale=s.F[s.I[54]];
 #pragma unroll
 for(int type=0;type<2;type++){
  int base=ofs[2*(lane>>5)+type]+(lane&31),last=membranes[2*lane+type];
  for(int slot=0;slot<last;slot++){
   int at=base+slot*256,code=src[at],a=(code>>6)&3,b0=(code>>4)&3,b1=(code>>2)&3,mask=code&3;
   int record[7];
   #pragma unroll
   for(int j=0;j<7;j++)record[j]=src[at+(j+1)*32];
   float factors[32],forces[3]={};int fc=d<0&&(mask&1)?a:-1;
   if(type==0){
    paired_element0(factors,nullptr,forces,gs,(const float*)na[4],(const float*)na[5],nullptr,ms,(const float*)na[6],(const float*)na[7],(const float*)na[8],(const float*)na[0],record,dt,scale,fc,a,(1<<b0)|(1<<b1),1,1,1,0,0,0,0,1);
    if(mask&1)raw_add(s,0,a,b0,factors,out);
    if(mask&2)raw_add(s,0,a,b1,factors,out1);
   }else{
    paired_element1(factors,nullptr,forces,gs,(const float*)na[10],nullptr,ms,(const float*)na[11],(const unsigned*)na[12],(const float*)na[13],(const float*)na[0],record,dt,scale,fc,a,(1<<b0)|(1<<b1),1,1,1,0,0,0,0,1);
    if(mask&1)raw_add(s,1,a,b0,factors,out);
    if(mask&2)raw_add(s,1,a,b1,factors,out1);
   }
   if(fc>=0){
    #pragma unroll
    for(int i=0;i<3;i++)rout[i]+=forces[i];
   }
  }
 }
 publish_owner(s,k,d,dst,out,rout,val,inverse,rhs);
 if(k1>=0){
  #pragma unroll
  for(int i=0;i<3;i++)_Pragma("unroll") for(int j=0;j<3;j++)val[dst[k1*6+i]+j]=out1[i*3+j];
 }
}
__global__ void raw_owner_reset(int*counter){if(threadIdx.x==0)*counter=0;}
extern "C" int direct_owner(const Assembly*spec,int nt,int tasks,const int*dst,const int*ofs,const int*src,const int*rp,const unsigned short*col,float*val,float*inverse,float*rhs,int n,const int*entry_rows,const float*native_rhs,int*coverage,void*stream,
 int pairs,const int*pair_offsets,const int*ids0,const int*ids1,const int*pair_sources,const int*membranes){
 cudaStream_t st=(cudaStream_t)stream;const Assembly&s=*spec;
 raw_owner_reset<<<1,32,0,st>>>((int*)s.resident_offsets);
 if(pairs>0)indexed_owner_material<<<(pairs+127)/128,128,0,st>>>(s,pairs,dst,pair_offsets,ids0,ids1,pair_sources,membranes,val,inverse,rhs);
 contact_bsr_finish<<<32,256,0,st>>>(s,nt,rp,col,val,inverse,rhs,coverage);
 int bodies=(n-s.soft*3)/6;
 if(bodies>0)body_bsr<<<bodies,128,bodies*4,st>>>(rp,col,val,s,n,bodies,entry_rows,inverse,rhs,native_rhs);
 return cudaGetLastError();
}
extern "C" int resources(int*out){cudaFuncAttributes a;auto e=cudaFuncGetAttributes(&a,indexed_owner_material);if(e)return e;out[0]=a.numRegs;out[1]=a.localSizeBytes;out[2]=0;return cudaOccupancyMaxActiveBlocksPerMultiprocessor(out+3,indexed_owner_material,128,0);}
