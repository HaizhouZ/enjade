#include <cuda_runtime.h>
#include <cmath>
#include "../common/assemble.cuh"
#include "../common/element_device.cuh"
__device__ __forceinline__ void factor_add(const Assembly&s,int element,int a,int b,
 const float*f,int local,int count,float*result){
 if(element<s.membrane_elements){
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
 }else{
  #pragma unroll
  for(int i=0;i<3;i++)_Pragma("unroll") for(int j=0;j<3;j++)result[i*3+j]+=f[12*count+local]*f[(a*3+i)*count+local]*f[(b*3+j)*count+local];
 }
}

__device__ __forceinline__ void factor_add_layout(const Assembly&s,int element,int a,int b,const float*f,int nt,float*h){
 factor_add(s,element,a,b,f,element,nt,h);
}

__global__ void material_factors_bsr(const __grid_constant__ Assembly s,int count){
 int element=blockIdx.x*128+threadIdx.x;
 if(element==0)((int*)s.resident_offsets)[0]=0;
 if(element>=count)return;
 int local=element-s.membrane_elements;
 float* factors=(float*)s.resident_elements;float* forces=(float*)s.resident_inc;
 const unsigned long long*a=s.native_args;
 if(element<s.membrane_elements){
  element_device0(factors,s.F,forces,(const float*)a[1],(const float*)a[4],(const float*)a[5],s.I,(const float*)a[2],(const float*)a[6],(const float*)a[7],(const float*)a[8],(const float*)a[0],(const int*)a[3]+element*7,count,1,count,element,s.native_nf,s.native_ni,element,1);
  const Element&e=s.elements[element];
  factors[6*count+element]=e.rest[0];factors[7*count+element]=e.rest[1];factors[8*count+element]=e.rest[2];factors[15*count+element]=e.rest[3];
  factors[16*count+element]=e.c[3];factors[17*count+element]=e.measure;factors[18*count+element]=(e.flags&2)?2*e.c[2]/s.dt:0;factors[19*count+element]=(e.flags&1)?1:0;
 }else element_device1(factors,s.F,forces,(const float*)a[1],(const float*)a[10],s.I,(const float*)a[2],(const float*)a[11],(const uint*)a[12],(const float*)a[13],(const float*)a[0],(const int*)a[9]+local*7,count,1,count,element,s.native_nf,s.native_ni,element,1);
}
__device__ float plane_diagonal(const Assembly&,int,int,float3&);
__device__ void finish_vertex(const Assembly&s,int nt,int v,float*h,float*inverse,float*rhs,const float*contact){
 for(int a=0;a<3;a++){
  float r=0;
  for(int at=s.offsets[v];at<s.offsets[v+1];at++){int code=s.inc[at];r+=((const float*)s.resident_inc)[((code%4)*3+a)*nt+code/4];}
  if(contact)r+=contact[a];
  float3 d=make_float3(h[a*3],h[a*3+1],h[a*3+2]);r+=plane_diagonal(s,v,a,d);
  h[a*3]=d.x;h[a*3+1]=d.y;h[a*3+2]=d.z;rhs[v*3+a]=r;
 }
 float det=h[0]*(h[4]*h[8]-h[5]*h[7])-h[1]*(h[3]*h[8]-h[5]*h[6])+h[2]*(h[3]*h[7]-h[4]*h[6]);
 for(int a=0;a<3;a++)for(int j=0;j<3;j++){
  inverse[(v*3+a)*6+3+j]=h[a*3+j];
  int aa=(a+1)%3,b=(a+2)%3,c=(j+1)%3,e=(j+2)%3;
  inverse[(v*3+a)*6+j]=det>0?(h[c*3+aa]*h[e*3+b]-h[c*3+b]*h[e*3+aa])/det:0;
 }
}
__global__ void material_bsr(const __grid_constant__ Assembly s,int nt,int tasks,const int*dst,const int*ofs,const int*src,float*val,float*inverse,float*rhs,const int*error=nullptr){
 if(error&&error[0])return;
 int k=blockIdx.x*128+threadIdx.x;if(k>=tasks)return;
 float h[9]={0,0,0,0,0,0,0,0,0};
 for(int j=ofs[k];j<ofs[k+1];j++){int code=src[j];factor_add_layout(s,code/16,(code%16)/4,code%4,(const float*)s.resident_elements,nt,h);}
 int d=dst[k*6];
 if(d<0){
  int v=(-d-1)/3;
  if(s.coff[v]==contact_end(s,v)){finish_vertex(s,nt,v,h,inverse,rhs,nullptr);return;}
  int*list=(int*)s.resident_offsets;list[1+atomicAdd(list,1)]=v;
 }
 for(int a=0;a<3;a++)for(int b=0;b<3;b++){
  int at=dst[k*6+a];if(at>=0)val[at+b]=h[a*3+b];else inverse[(-at-1)*6+3+b]=h[a*3+b];
 }
}
__device__ __forceinline__ float plane_diagonal(const Assembly&s,int vertex,int axis,float3 &diagonal){
 float force=0;
 float area=s.area_offset?s.F[s.area_offset+vertex]:1;
 for(int p=0;p<s.planes;p++)if(s.plane_active[p*s.geometry_n+vertex]){ // replaced with runtime geometry count below
  const float*tab=s.plane_table+p*22;const float*st=s.plane_state+(p*s.geometry_n+vertex)*plane_fields;
  float3 normal=point(tab,0),q=point(s.q,vertex),slip=minus3(q,point(s.F+s.old_offset,vertex)),lam=point(st,0);
  float depth=tab[3]-dot3(normal,q),kn=st[3],eff=depth<0?depth:depth-tab[10]*s.plane_depth[p*s.geometry_n+vertex];
  float oldn=dot3(lam,normal),fn=fmaxf(0,oldn+kn*eff),ns=dot3(normal,slip);
  float3 tangent=minus3(minus3(lam,times(normal,oldn)),times(minus3(slip,times(normal,ns)),kn));float len=sqrtf(dot3(tangent,tangent)),limit=tab[8]*fn;if(len>limit&&len>0)tangent=times(tangent,limit/len);
  float3 fc=plus(times(normal,fn),tangent);bool active=dot3(fc,normal)>0;float alpha=active&&tab[8]>0?kn:0,beta=active?((tab[8]>0?0:kn)+(ns<0?tab[9]:0)):0;
  force+=area*(component(fc,axis)+(active&&ns<0?-tab[9]*ns*component(normal,axis):0));
  diagonal.x+=area*(alpha*(axis==0)+beta*tab[16+sym(axis,0)]);diagonal.y+=area*(alpha*(axis==1)+beta*tab[16+sym(axis,1)]);diagonal.z+=area*(alpha*(axis==2)+beta*tab[16+sym(axis,2)]);
 }
 float mass=s.F[s.mass_offset+vertex]/(s.dt*s.dt);if(axis==0)diagonal.x+=mass;else if(axis==1)diagonal.y+=mass;else diagonal.z+=mass;
 force+=mass*(s.F[s.inertia_offset+vertex*3+axis]-s.q[vertex*3+axis]);return force;
}
