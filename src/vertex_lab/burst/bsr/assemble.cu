#include <cuda_runtime.h>
#include <cmath>
#include "../common/assemble.cuh"
#include "../common/element_device.cuh"
#ifdef PACKED_FACTOR_GROUP
static_assert(PACKED_FACTOR_GROUP==1||PACKED_FACTOR_GROUP==2||PACKED_FACTOR_GROUP==4);
__device__ __forceinline__ int factor_vector_offset(int e,int vector){
 return (e/PACKED_FACTOR_GROUP)*(32*PACKED_FACTOR_GROUP)+vector*(4*PACKED_FACTOR_GROUP)+(e%PACKED_FACTOR_GROUP)*4;
}
#endif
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
#ifdef PACKED_FACTOR_GROUP
 if(element<s.membrane_elements){
  alignas(16) float local[32];
  #pragma unroll
  for(int j=0;j<8;j++)if(j!=5)*(float4*)(local+j*4)=*(const float4*)(f+factor_vector_offset(element,j));
  factor_add(s,element,a,b,local,0,1,h);
 }else{
  float4 ga=*(const float4*)(f+factor_vector_offset(element,a));
  float4 gb=a==b?ga:*(const float4*)(f+factor_vector_offset(element,b));
  float av[3]={ga.x,ga.y,ga.z},bv[3]={gb.x,gb.y,gb.z};
  #pragma unroll
  for(int i=0;i<3;i++)_Pragma("unroll") for(int j=0;j<3;j++)h[i*3+j]+=ga.w*av[i]*bv[j];
 }
#else
 factor_add(s,element,a,b,f,element,nt,h);
#endif
}

__global__ void material_factors_bsr(const __grid_constant__ Assembly s,int count){
 int element=blockIdx.x*128+threadIdx.x;
 if(element==0)((int*)s.resident_offsets)[0]=0;
 if(element>=count)return;
 int local=element-s.membrane_elements;
 float* factors=(float*)s.resident_elements;float* forces=(float*)s.resident_inc;
 const unsigned long long*a=s.native_args;
#ifdef PACKED_FACTOR_GROUP
 alignas(16) float local_factors[32];
 if(element<s.membrane_elements){
  element_device0(local_factors,s.F,forces,(const float*)a[1],(const float*)a[4],(const float*)a[5],s.I,(const float*)a[2],(const float*)a[6],(const float*)a[7],(const float*)a[8],(const float*)a[0],(const int*)a[3]+element*7,1,1,count,element,s.native_nf,s.native_ni,0,1);
  const Element&e=s.elements[element];
  local_factors[6]=e.rest[0];local_factors[7]=e.rest[1];local_factors[8]=e.rest[2];local_factors[15]=e.rest[3];
  local_factors[16]=e.c[3];local_factors[17]=e.measure;local_factors[18]=(e.flags&2)?2*e.c[2]/s.dt:0;local_factors[19]=(e.flags&1)?1:0;
  #pragma unroll
  for(int j=0;j<8;j++)if(j!=5)*(float4*)(factors+factor_vector_offset(element,j))=*(const float4*)(local_factors+j*4);
 }else{
  element_device1(local_factors,s.F,forces,(const float*)a[1],(const float*)a[10],s.I,(const float*)a[2],(const float*)a[11],(const uint*)a[12],(const float*)a[13],(const float*)a[0],(const int*)a[9]+local*7,1,1,count,element,s.native_nf,s.native_ni,0,1);
  #pragma unroll
  for(int j=0;j<4;j++)*(float4*)(factors+factor_vector_offset(element,j))=make_float4(local_factors[j*3],local_factors[j*3+1],local_factors[j*3+2],local_factors[12]);
 }
#else
 if(element<s.membrane_elements){
  element_device0(factors,s.F,forces,(const float*)a[1],(const float*)a[4],(const float*)a[5],s.I,(const float*)a[2],(const float*)a[6],(const float*)a[7],(const float*)a[8],(const float*)a[0],(const int*)a[3]+element*7,count,1,count,element,s.native_nf,s.native_ni,element,1);
  const Element&e=s.elements[element];
  factors[6*count+element]=e.rest[0];factors[7*count+element]=e.rest[1];factors[8*count+element]=e.rest[2];factors[15*count+element]=e.rest[3];
  factors[16*count+element]=e.c[3];factors[17*count+element]=e.measure;factors[18*count+element]=(e.flags&2)?2*e.c[2]/s.dt:0;factors[19*count+element]=(e.flags&1)?1:0;
 }else element_device1(factors,s.F,forces,(const float*)a[1],(const float*)a[10],s.I,(const float*)a[2],(const float*)a[11],(const uint*)a[12],(const float*)a[13],(const float*)a[0],(const int*)a[9]+local*7,count,1,count,element,s.native_nf,s.native_ni,element,1);
#endif
}
// One owner for each symmetric 3x3 pair; destinations are packed scalar CSR.
__device__ __forceinline__ int bsr_at(const Assembly&s,const int*rp,int row,int at){
 int ref=s.block_sources[s.block_targets[row/3]+(at-rp[row])/3];
 int a=row%3,b=(at-rp[row])%3;
 return (ref>>1)*9+((ref&1)?b*3+a:a*3+b);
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
__global__ void material_bsr(const __grid_constant__ Assembly s,int nt,int tasks,const int*dst,const int*ofs,const int*src,float*val,float*inverse,float*rhs){
 int k=blockIdx.x*128+threadIdx.x;if(k>=tasks)return;
 float h[9]={0,0,0,0,0,0,0,0,0};
 for(int j=ofs[k];j<ofs[k+1];j++){int code=src[j];factor_add_layout(s,code/16,(code%16)/4,code%4,(const float*)s.resident_elements,nt,h);}
 int d=dst[k*6];
 if(d<0){
  int v=(-d-1)/3;
  if(s.coff[v]==s.coff[v+1]){finish_vertex(s,nt,v,h,inverse,rhs,nullptr);return;}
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



__global__ void contact_bsr_finish(const __grid_constant__ Assembly s,int nt,const int*rp,const unsigned short*col,float*val,float*inverse,float*rhs,int*coverage){
 const int*list=s.resident_offsets;
 for(int task=blockIdx.x;task<list[0];task+=gridDim.x){
 int v=list[task+1],t=threadIdx.x,warp=t/32,lane=t%32,h=lane/8,j=lane%8;
 int degree=rp[v*3+1]-rp[v*3],count=s.coff[v+1]-s.coff[v];
 int width=degree+3,axis=t/width,k=t%width;
 bool owned=axis<3;int row=v*3+axis;
 int column=owned?(k<degree?col[rp[row]+k]:v*3+k-degree):-1;
 if(owned&&k<degree&&column<v*3)owned=false;
 float accum=owned?(k<degree?val[bsr_at(s,rp,row,rp[row]+k)]:inverse[row*6+3+k-degree]):0;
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
 if(owned){if(k<degree)val[bsr_at(s,rp,row,rp[row]+k)]=accum;else inverse[row*6+3+k-degree]=accum;}
 __shared__ float diagonals[9];
 __syncthreads();
 if(t<3){
#ifdef NEIGHBORHOOD_MATERIAL
  float r=rhs[v*3+t];
#else
  float r=0;
  for(int at=s.offsets[v];at<s.offsets[v+1];at++){int code=s.inc[at];r+=((const float*)s.resident_inc)[((code%4)*3+t)*nt+code/4];}
#endif
  r+=force;
  float3 d=make_float3(inverse[(v*3+t)*6+3],inverse[(v*3+t)*6+4],inverse[(v*3+t)*6+5]);
  r+=plane_diagonal(s,v,t,d);rhs[v*3+t]=r;
  diagonals[t*3]=d.x;diagonals[t*3+1]=d.y;diagonals[t*3+2]=d.z;
  inverse[(v*3+t)*6+3]=d.x;inverse[(v*3+t)*6+4]=d.y;inverse[(v*3+t)*6+5]=d.z;
 }
 __syncthreads();
 if(t<3){const float*h=diagonals;float det=h[0]*(h[4]*h[8]-h[5]*h[7])-h[1]*(h[3]*h[8]-h[5]*h[6])+h[2]*(h[3]*h[7]-h[4]*h[6]);
  for(int j=0;j<3;j++){int a=(t+1)%3,b=(t+2)%3,c=(j+1)%3,e=(j+2)%3;inverse[(v*3+t)*6+j]=det>0?(h[c*3+a]*h[e*3+b]-h[c*3+b]*h[e*3+a])/det:0;}
 }
 __syncthreads();
 }
}
__global__ void body_bsr(const int*rp,const unsigned short*col,float*val,const __grid_constant__ Assembly s,int n,int bodies,const int*entry_rows,float*inverse,float*rhs,const float*native_rhs){
 int body=blockIdx.x;extern __shared__ int peers[];
 for(int j=threadIdx.x;j<bodies;j+=128)peers[j]=0;
 __syncthreads();
 for(int v=s.soft+s.body_ranges[body]+threadIdx.x;v<s.soft+s.body_ranges[body+1];v+=128)
  for(int pos=s.coff[v];pos<s.coff[v+1];pos++)for(int h=0;h<4;h++){
   int u=s.ids[h*s.cap+s.cinc[pos]/4];if(u>=0){int b=s.I[s.body_offset+u];if(b>=0)atomicExch(peers+b,1);}
  }
 __syncthreads();
 for(int at=rp[s.soft*3+body*6]+threadIdx.x;at<rp[s.soft*3+(body+1)*6];at+=128){
  int row=entry_rows[at],c=col[at];
  if(c/3<row/3)continue;
  val[bsr_at(s,rp,row,at)]=body_coefficient(s,row,c,peers);
 }
 if(threadIdx.x<36){int j=threadIdx.x,row=s.soft*3+body*6+j/6;inverse[row*6+j%6]=s.body_inverse[body*36+j];if(j%6==0)rhs[row]=native_rhs[row];}
}
extern "C" int direct(const Assembly*spec,int nt,int tasks,const int*dst,const int*ofs,const int*src,const int*rp,const unsigned short*col,float*val,float*inverse,float*rhs,int n,const int*entry_rows,const float*native_rhs,int*coverage,void*stream){
 cudaStream_t st=(cudaStream_t)stream;const Assembly&s=*spec;
 material_factors_bsr<<<(nt+127)/128,128,0,st>>>(s,nt);
 material_bsr<<<(tasks+127)/128,128,0,st>>>(s,nt,tasks,dst,ofs,src,val,inverse,rhs);
 contact_bsr_finish<<<32,256,0,st>>>(s,nt,rp,col,val,inverse,rhs,coverage);
 int bodies=(n-s.soft*3)/6;
 body_bsr<<<bodies,128,bodies*4,st>>>(rp,col,val,s,n,bodies,entry_rows,inverse,rhs,native_rhs);
 return cudaGetLastError();
}
// Diagnostic entry points; not used by the simulator execution path.
extern "C" int layout_prepare_check(const Assembly*spec,int nt,void*stream){
 material_factors_bsr<<<(nt+127)/128,128,0,(cudaStream_t)stream>>>(*spec,nt);
 return cudaGetLastError();
}
extern "C" int layout_resources(int*out){
 cudaFuncAttributes a,b;cudaError_t e=cudaFuncGetAttributes(&a,material_factors_bsr);if(e)return e;
 e=cudaFuncGetAttributes(&b,material_bsr);if(e)return e;
 out[0]=a.numRegs;out[1]=a.localSizeBytes;out[2]=a.sharedSizeBytes;
 out[3]=b.numRegs;out[4]=b.localSizeBytes;out[5]=b.sharedSizeBytes;return 0;
}
