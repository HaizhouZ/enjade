#include <cuda_runtime.h>
#include <cmath>
#include "common/assemble.cuh"
#include "common/element_device.cuh"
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

template<int KIND> __global__ void material_factors(const __grid_constant__ Assembly s,int count){
 int local=blockIdx.x*128+threadIdx.x,element=local+(KIND?s.membrane_elements:0);
 if(local>=(KIND?count-s.membrane_elements:s.membrane_elements))return;
 float* factors=(float*)s.resident_elements;float* forces=(float*)s.resident_inc;
 const unsigned long long*a=s.native_args;
 if constexpr(KIND==0){
  element_device0(factors,s.F,forces,(const float*)a[1],(const float*)a[4],(const float*)a[5],s.I,(const float*)a[2],(const float*)a[6],(const float*)a[7],(const float*)a[8],(const float*)a[0],(const int*)a[3]+element*7,count,1,count,element,s.native_nf,s.native_ni,element,1);
  const Element&e=s.elements[element];
  factors[6*count+element]=e.rest[0];factors[7*count+element]=e.rest[1];factors[8*count+element]=e.rest[2];factors[15*count+element]=e.rest[3];
  factors[16*count+element]=e.c[3];factors[17*count+element]=e.measure;factors[18*count+element]=(e.flags&2)?2*e.c[2]/s.dt:0;factors[19*count+element]=(e.flags&1)?1:0;
 }else element_device1(factors,s.F,forces,(const float*)a[1],(const float*)a[10],s.I,(const float*)a[2],(const float*)a[11],(const uint*)a[12],(const float*)a[13],(const float*)a[0],(const int*)a[9]+local*7,count,1,count,element,s.native_nf,s.native_ni,element,1);
}
// One owner for each symmetric 3x3 pair; destinations are packed scalar CSR.
__global__ void material_csr(const __grid_constant__ Assembly s,int nt,int tasks,const int*dst,const int*ofs,const int*src,float*val,float*inverse){
 int k=blockIdx.x*128+threadIdx.x;if(k>=tasks)return;
 float h[9]={0,0,0,0,0,0,0,0,0};
 for(int j=ofs[k];j<ofs[k+1];j++){
  int code=src[j];factor_add(s,code/16,(code%16)/4,code%4,(const float*)s.resident_elements,code/16,nt,h);
 }
 #pragma unroll
 for(int a=0;a<3;a++)for(int b=0;b<3;b++){
  int d=dst[k*6+a];
  if(d>=0)val[d+b]=h[a*3+b];else inverse[(-d-1)*6+3+b]=h[a*3+b];
  int tr=dst[k*6+3+b];if(tr>=0)val[tr+a]=h[a*3+b];
 }
}
__device__ __forceinline__ float plane_diagonal(const Assembly&s,int vertex,int axis,float3 &diagonal){
 float force=0;
 float area=s.area_offset?s.F[s.area_offset+vertex]:1;
 for(int p=0;p<s.planes;p++)if(s.plane_active[p*s.geometry_n+vertex]){ // replaced with runtime geometry count below
  const float*tab=s.plane_table+p*22;const float*st=s.plane_state+(p*s.geometry_n+vertex)*4;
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



__global__ void active_contact_rows(const __grid_constant__ Assembly s){
 int t=threadIdx.x,lane=t%32,warp=t/32;int*list=(int*)s.resident_offsets;
 __shared__ int counts[8],total;
 if(t==0)total=0;
 __syncthreads();
 for(int start=0;start<s.soft;start+=256){
  int v=start+t;bool active=v<s.soft&&s.coff[v]!=s.coff[v+1];
  unsigned mask=__ballot_sync(0xffffffff,active);
  if(lane==0)counts[warp]=__popc(mask);
  __syncthreads();
  int offset=total;for(int w=0;w<warp;w++)offset+=counts[w];
  if(active)list[1+offset+__popc(mask&((1u<<lane)-1))]=v;
  __syncthreads();
  if(t==0)for(int w=0;w<8;w++)total+=counts[w];
  __syncthreads();
 }
 if(t==0)list[0]=total;
}
// One contact warp; deterministic row owners consume eight contacts at a time.
__global__ void contact_rows(const __grid_constant__ Assembly s,int nt,const int*rp,const unsigned short*col,float*val,float*inverse,float*rhs,int*coverage){
 const int*list=s.resident_offsets;
 for(int task=blockIdx.x;task<list[0];task+=gridDim.x){
 int v=list[task+1],t=threadIdx.x,warp=t/32,lane=t%32,h=lane/8,j=lane%8;
 int degree=rp[v*3+1]-rp[v*3],count=s.coff[v+1]-s.coff[v];
 int width=degree+3,axis=t/width,k=t%width;
 bool owned=axis<3;int row=v*3+axis;
 int column=owned?(k<degree?col[rp[row]+k]:v*3+k-degree):-1;
 float accum=owned?(k<degree?val[rp[row]+k]:inverse[row*6+3+k-degree]):0;
 float force=0;
 __shared__ int targets[8*4];
 __shared__ float coefficients[8*4*18],forces[8*3];
 for(int start=0;start<count;start+=8){
  int pos=start+warp,slot=-1;float wa=0;
  if(pos<count){int code=s.cinc[s.coff[v]+pos];slot=code/4;wa=s.weights[(code%4)*s.cap+slot];}
  if(lane<3)forces[warp*3+lane]=slot>=0?wa*s.response[lane*s.cap+slot]:0;
  int u=slot>=0?s.ids[h*s.cap+slot]:-1,body=u>=0?s.I[s.body_offset+u]:-1;
  bool first=u>=0;
  if(body>=0)for(int z=0;z<h;z++){int u0=s.ids[z*s.cap+slot];if(u0>=0&&s.I[s.body_offset+u0]==body)first=false;}
  int target=first?(body<0?u*3:s.soft*3+body*6):-1;
  if(j==0){
   targets[warp*4+h]=target;
   if(target>=0&&target!=v*3){int dst=findcol(col,rp[v*3],rp[v*3+1],target),len=body<0?3:6;if(dst+len>rp[v*3+1]||col[dst]!=target)atomicAdd(coverage,1);}
  }
  float weight=0;float3 lever=make_float3(0,0,0);
  if(first&&body>=0)for(int z=h;z<4;z++){int u0=s.ids[z*s.cap+slot];if(u0>=0&&s.I[s.body_offset+u0]==body){float w=s.weights[z*s.cap+slot];weight+=w;lever=plus(lever,times(minus3(point(s.q,u0),point(s.pose+body*7,0)),w));}}
  if(j<6)for(int a=0;a<3;a++){
   float value=0;
   if(first){
    if(body<0&&j<3){float K=(a==j?s.response[3*s.cap+slot]:0)+s.response[4*s.cap+slot]*s.data[(6+sym(a,j))*s.cap+slot];value=(wa*s.weights[h*s.cap+slot])*K;}
    else if(body>=0){
     _Pragma("unroll") for(int b=0;b<3;b++){float K=(a==b?s.response[3*s.cap+slot]:0)+s.response[4*s.cap+slot]*s.data[(6+sym(a,b))*s.cap+slot];value+=wa*K*(j<3?weight*(j==b):jac(lever,b,j));}
    }
   }
   coefficients[(warp*4+h)*18+a*6+j]=value;
  }
  __syncthreads();
  for(int p=0;p<min(8,count-start);p++){
   if(t<3)force+=forces[p*3+t];
   if(owned)for(int z=0;z<4;z++){
    int dst=targets[p*4+z],c=column-dst,len=dst>=s.soft*3?6:3;
    if(dst>=0&&c>=0&&c<len)accum+=coefficients[(p*4+z)*18+axis*6+c];
   }
  }
  __syncthreads();
 }
 if(owned){if(k<degree)val[rp[row]+k]=accum;else inverse[row*6+3+k-degree]=accum;}
 if(t<3)rhs[v*3+t]=force;
 __syncthreads();
 }
}
// Four lanes per vertex; the three Cartesian rows own all their contact writes.
__global__ void contact_finish(const __grid_constant__ Assembly s,int nt,const int*rp,const unsigned short*col,float*val,float*inverse,float*rhs,int*coverage){
 int v=(blockIdx.x*128+threadIdx.x)/4,axis=threadIdx.x%4,l=threadIdx.x/4;
 __shared__ float diagonals[32*9];
 bool active=v<s.soft&&axis<3;
 float d[3]={0,0,0},r=0;
 int row=v*3+axis;
 if(active){
  _Pragma("unroll") for(int j=0;j<3;j++)d[j]=inverse[row*6+3+j];
  for(int at=s.offsets[v];at<s.offsets[v+1];at++){int code=s.inc[at];r+=((const float*)s.resident_inc)[((code%4)*3+axis)*nt+code/4];}
  if(s.coff[v]!=s.coff[v+1])r+=rhs[row];
  float3 diagonal=make_float3(d[0],d[1],d[2]);
  r+=plane_diagonal(s,v,axis,diagonal);d[0]=diagonal.x;d[1]=diagonal.y;d[2]=diagonal.z;
  _Pragma("unroll") for(int j=0;j<3;j++){diagonals[l*9+axis*3+j]=d[j];inverse[row*6+3+j]=d[j];}
  rhs[row]=r;
 }
 __syncthreads();
 if(active){
  const float*h=diagonals+l*9;
  float det=h[0]*(h[4]*h[8]-h[5]*h[7])-h[1]*(h[3]*h[8]-h[5]*h[6])+h[2]*(h[3]*h[7]-h[4]*h[6]);
  _Pragma("unroll") for(int j=0;j<3;j++){int a=(axis+1)%3,b=(axis+2)%3,c=(j+1)%3,e=(j+2)%3;inverse[row*6+j]=det>0?(h[c*3+a]*h[e*3+b]-h[c*3+b]*h[e*3+a])/det:0;}
 }
}
__global__ void body_csr(const int*rp,const unsigned short*col,float*val,const __grid_constant__ Assembly s,int n,int bodies,const int*entry_rows,float*inverse,float*rhs,const float*native_rhs){
 int body=blockIdx.y;extern __shared__ int peers[];
 for(int j=threadIdx.x;j<bodies;j+=128)peers[j]=0;
 __syncthreads();
 for(int v=s.soft+s.body_ranges[body]+threadIdx.x;v<s.soft+s.body_ranges[body+1];v+=128)
  for(int pos=s.coff[v];pos<s.coff[v+1];pos++)for(int h=0;h<4;h++){
   int u=s.ids[h*s.cap+s.cinc[pos]/4];if(u>=0){int b=s.I[s.body_offset+u];if(b>=0)atomicExch(peers+b,1);}
  }
 __syncthreads();
 for(int at=rp[s.soft*3+body*6]+blockIdx.x*128+threadIdx.x;at<rp[s.soft*3+(body+1)*6];at+=gridDim.x*128){
  int row=entry_rows[at],c=col[at];
  if(c<s.soft*3){int src=findcol(col,rp[c],rp[c+1],row);val[at]=s.body_mode[body]==0&&src<rp[c+1]&&col[src]==row?val[src]:0;}
  else val[at]=body_coefficient(s,row,c,peers);
 }
 if(blockIdx.x==0&&threadIdx.x<36){int j=threadIdx.x,row=s.soft*3+body*6+j/6;inverse[row*6+j%6]=s.body_inverse[body*36+j];if(j%6==0)rhs[row]=native_rhs[row];}
}
extern "C" int direct(const Assembly*spec,int nt,int tasks,const int*dst,const int*ofs,const int*src,const int*rp,const unsigned short*col,float*val,float*inverse,float*rhs,int n,const int*entry_rows,const float*native_rhs,int*coverage,void*stream){
 cudaStream_t st=(cudaStream_t)stream;const Assembly&s=*spec;
 material_factors<0><<<(s.membrane_elements+127)/128,128,0,st>>>(s,nt);
 material_factors<1><<<(nt-s.membrane_elements+127)/128,128,0,st>>>(s,nt);
 material_csr<<<(tasks+127)/128,128,0,st>>>(s,nt,tasks,dst,ofs,src,val,inverse);
 active_contact_rows<<<1,256,0,st>>>(s);
 contact_rows<<<32,256,0,st>>>(s,nt,rp,col,val,inverse,rhs,coverage);
 contact_finish<<<(s.soft*4+127)/128,128,0,st>>>(s,nt,rp,col,val,inverse,rhs,coverage);
 int bodies=(n-s.soft*3)/6;
 body_csr<<<dim3(4,bodies),128,bodies*4,st>>>(rp,col,val,s,n,bodies,entry_rows,inverse,rhs,native_rhs);
 return cudaGetLastError();
}
