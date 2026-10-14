// Runtime symbolic support and block sources emitted directly from live contacts.
// Numeric and RF formulas are shared with the existing BSR implementation.
#include <cuda_runtime.h>
#include <cmath>
// Shared production assembly geometry. Formulas follow common/math.py and contact/contact_slots.py.
struct Element { int v[4],kind,prior,flags; float rest[4],c[5],measure; };
struct Assembly {
 const Element* elements; const int *offsets,*inc,*dest;
 const float *q,*prior0,*prior1,*F;
 const int *I,*coff,*cinc,*ids; const float *weights,*response,*data,*pose;
 const float *plane_state; const int* plane_active; const float *plane_depth,*plane_table;
 const float *body_mass; const int *body_mode; const float *body_plane; const int *joint_ids; const float *joint_jac,*joint_weight,*body_inverse;
 const int *coefficient_offsets,*coefficient_sources,*force_offsets,*force_sources;
 const float *element_blocks,*contact_inputs;
 const int *slot_rows,*body_ranges,*joint_offsets,*joint_entries;
 const float *body_partial,*joint_partial;
 const int *block_targets,*block_bounds,*block_offsets,*block_sources;
 const unsigned long long *native_args;
 const int *resident_offsets,*resident_elements,*resident_inc;
 const int *contact_sources,*contact_ends;
 int membrane_elements,native_nf,native_ni;
 int element_block_count;
 int joints;
 int soft,cap,body_offset,mass_offset,inertia_offset,old_offset,area_offset,planes,geometry_n;
 float dt,length_scale;
};
__device__ __forceinline__ const int* contact_sources(const Assembly&s){
 return s.contact_sources ? s.contact_sources : s.cinc;
}
__device__ __forceinline__ int contact_end(const Assembly&s,int vertex){
 return s.contact_ends ? s.contact_ends[vertex] : s.coff[vertex+1];
}
__device__ float dot3(float3 a,float3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ float3 plus(float3 a,float3 b){return make_float3(a.x+b.x,a.y+b.y,a.z+b.z);}
__device__ float3 minus3(float3 a,float3 b){return make_float3(a.x-b.x,a.y-b.y,a.z-b.z);}
__device__ float3 times(float3 a,float b){return make_float3(a.x*b,a.y*b,a.z*b);}
__device__ float3 cross3(float3 a,float3 b){return make_float3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
__device__ float component(float3 a,int i){return i==0?a.x:i==1?a.y:a.z;}
__device__ float3 point(const float* q,int v){return make_float3(q[3*v],q[3*v+1],q[3*v+2]);}
#ifndef VERTEX_ANALYTIC_CONTACT
#define VERTEX_ANALYTIC_CONTACT 0
#endif
constexpr int plane_fields = VERTEX_ANALYTIC_CONTACT ? 8 : 4;
__device__ __forceinline__ float3 contact_point(const Assembly&s,int slot,int corner,int vertex){
#if VERTEX_ANALYTIC_CONTACT
 int body=int(s.data[(16+corner)*s.cap+slot])-1;
 if(body>=0){
  const float*q=s.pose+7*body;
  float3 p=make_float3(s.data[(20+3*corner)*s.cap+slot],s.data[(21+3*corner)*s.cap+slot],s.data[(22+3*corner)*s.cap+slot]);
  float3 v=make_float3(q[4],q[5],q[6]);
  // Same scalar-first quaternion rotation used by the rigid point Jacobian.
  return plus(point(q,0),plus(p,times(plus(times(cross3(v,p),q[3]),cross3(v,cross3(v,p))),2)));
 }
#endif
 return point(s.q,vertex);
}
__device__ int sym(int a,int b){int l=min(a,b),h=max(a,b);return l*3-l*(l+1)/2+h;}
__device__ float jac(float3 lever,int i,int a){return a<3?float(i==a):a==3+(i+1)%3?component(lever,(i+2)%3):a==3+(i+2)%3?-component(lever,(i+1)%3):0;}

// Native prepared contact tangent; one sparse coefficient per worker.
__device__ float soft_contact_coefficient(const Assembly&s,int row,int col){
 int v=row/3,a=row%3;float result=0;
 for(int pos=s.coff[v];pos<contact_end(s,v);pos++){
  int code=contact_sources(s)[pos],slot=code/4;float wa=s.weights[(code%4)*s.cap+slot];
  float3 gj=make_float3(0,0,0);
  if(col<s.soft*3){
   float w=0;for(int h=0;h<4;h++)if(s.ids[h*s.cap+slot]==col/3)w+=s.weights[h*s.cap+slot];
   int j=col%3;float K=s.contact_inputs[slot*20+11+sym(a,j)];
   result+=wa*w*K;
  }else{
   int body=(col-s.soft*3)/6,b=(col-s.soft*3)%6;float weight=0;float3 lever=make_float3(0,0,0);
   for(int h=0;h<4;h++){int u=s.ids[h*s.cap+slot];if(u>=0&&s.I[s.body_offset+u]==body){float w=s.weights[h*s.cap+slot];weight+=w;lever=plus(lever,times(minus3(contact_point(s,slot,h,u),point(s.pose+body*7,0)),w));}}
   for(int j=0;j<3;j++){float K=s.contact_inputs[slot*20+11+sym(a,j)];result+=wa*K*(b<3?weight*(j==b):jac(lever,j,b));}
  }
 }
 return result;
}
__device__ float body_coefficient(const Assembly&s,int row,int col,const int* contact_peers){
 int body=(row-s.soft*3)/6,a=(row-s.soft*3)%6;if(s.body_mode[body]!=0)return 0;
 if(col<s.soft*3)return soft_contact_coefficient(s,col,row);
 int peer=(col-s.soft*3)/6,b=(col-s.soft*3)%6;float value=0;
 if(body==peer){
  value=a<3?float(a==b)*s.body_mass[body*10]:(b<3?0:s.body_mass[body*10+1+(a-3)*3+b-3]);
  int l=min(a,b),h=max(a,b),channel=6+l*6-l*(l+1)/2+h;
  for(int k=s.body_ranges[body];k<s.body_ranges[body+1];k++)value+=s.body_partial[k*27+channel];
  for(int k=s.joint_offsets[body];k<s.joint_offsets[body+1];k++)value+=s.joint_partial[s.joint_entries[k]*27+channel];
  return value;
 }
 for(int k=s.joint_offsets[body];k<s.joint_offsets[body+1];k++){
  int entry=s.joint_entries[k],joint=entry/2,side=entry%2;
  if(s.joint_ids[joint*3+1-side]==peer)
   for(int t=0;t<13;t++)value+=s.joint_jac[joint*156+t*12+side*6+a]*s.joint_weight[joint*13+t]*s.joint_jac[joint*156+t*12+(1-side)*6+b];
 }
 if(!contact_peers[peer])return value;
 // Cross-body contacts only; native partials already cover the diagonal.
 for(int v=s.soft+s.body_ranges[body];v<s.soft+s.body_ranges[body+1];v++){
  for(int pos=s.coff[v];pos<contact_end(s,v);pos++){
   int code=contact_sources(s)[pos],slot=code/4,first=4;bool relevant=false;
   for(int h=0;h<4;h++){int u=s.ids[h*s.cap+slot];if(u>=0&&s.I[s.body_offset+u]==peer)relevant=true;}
   if(!relevant)continue;
   float wa=0,wb=0;float3 la=make_float3(0,0,0),lb=la;
   for(int h=0;h<4;h++){int u=s.ids[h*s.cap+slot];if(u<0)continue;int owner=s.I[s.body_offset+u];float w=s.weights[h*s.cap+slot];
    if(owner==body){first=min(first,h);wa+=w;la=plus(la,times(minus3(contact_point(s,slot,h,u),point(s.pose+body*7,0)),w));}
    if(owner==peer){wb+=w;lb=plus(lb,times(minus3(contact_point(s,slot,h,u),point(s.pose+peer*7,0)),w));}
   }
   if(code%4!=first)continue;
   for(int i=0;i<3;i++)for(int j=0;j<3;j++){
    float K=s.contact_inputs[slot*20+11+sym(i,j)];
    value+=(a<3?wa*(i==a):jac(la,i,a))*K*(b<3?wb*(j==b):jac(lb,j,b));
   }
  }
 }
 return value;
}
#include "../../model/fem_device.cuh"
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
#include <cub/block/block_scan.cuh>
#include "contact_index.cuh"

__device__ int live_find_column(const int*cols,int a,int b,int c){
 while(a<b){int m=(a+b)/2;if(cols[2*m]<c)a=m+1;else b=m;}return a;
}
// Contact-only soft blocks are symmetric; material and rigid blocks are full.
__device__ float packed_read(const float*values,int ref,int a,int b){
 if(ref&1){int tmp=a;a=b;b=tmp;}
 return values[(ref>>2)+((ref&2)?sym(a,b):a*3+b)];
}
__global__ void live_prefix(int*degree,int*rp,int nodes,int pool,int*error,const int*control,
 signed char*arena,const int*counts){
 if(counts[2]){if(threadIdx.x==0)atomicAdd(error,1);return;}
 if(!contact_dirty(control)&&control[0]>1)return;
 int t=threadIdx.x,unit=min(8,pool);
 bool grow=false;
 // The other existing boundaries consume these flags only after allocation ends.
 for(int row=t;row<nodes;row+=blockDim.x){
  bool dirty=degree[row]<0||control[0]<=1;rp[4*row+3]=dirty?1:0;
  if(degree[row]<0)degree[row]=~degree[row];
  grow|=degree[row]>rp[4*row+2];rp[4*row+1]=rp[4*row]+degree[row];
 }
 if(!__syncthreads_or(grow))return;
 if(t<32){
  for(int first=0;first<nodes;first+=32){
   int row=first+t,count=row<nodes?degree[row]:0,cap=row<nodes?rp[4*row+2]:0;
   unsigned pending=__ballot_sync(0xffffffff,row<nodes&&count>cap);
   while(pending){int lane=__ffs(pending)-1;pending&=pending-1;
    int r=__shfl_sync(0xffffffff,row,lane),size=__shfl_sync(0xffffffff,count,lane),old=__shfl_sync(0xffffffff,cap,lane);
    if(t==0){
     if(old)arena_release(arena,pool,unit,rp[4*r],old);
     int base=size?arena_take(arena,pool,unit,size):0;
     if(base<0)atomicAdd(error,1);
     else {rp[4*r]=base;rp[4*r+2]=size?unit<<arena_order((size+unit-1)/unit):0;}
    }
   }
   __syncwarp();
   if(row<nodes)rp[4*row+1]=rp[4*row]+count;
  }
 }
}

__global__ void live_columns(const __grid_constant__ Assembly s,const unsigned int*bits,const int*rp,
 int*cols,int*refs,int nodes,int words,int capacity,int tasks,const int*control,const int*error){
 if(error[0])return;
 if(!contact_dirty(control)&&control[0]>1)return;
 int row=blockIdx.x,t=threadIdx.x;if(!(rp[4*row+3]&1))return;using Scan=cub::BlockScan<int,128>;
 __shared__ Scan::TempStorage temp;__shared__ int carry;
 if(t==0)carry=rp[4*row];__syncthreads();

 int material=tasks,rigid=nodes-s.soft,full_floats=(9*(material+nodes*rigid)+1)&~1;
 for(int base=0;base<words;base+=128){
  unsigned word=base+t<words?bits[row*words+base+t]:0;int out,total;
  Scan(temp).ExclusiveSum(__popc(word),out,total);int at=carry+out;
  while(word){int column=(base+t)*32+__ffs(word)-1;word&=word-1;cols[2*at]=column;
   if(row<s.soft&&column>row&&column<s.soft)atomicOr((int*)rp+4*column+3,2);
   if(column>=row){
    int offset;bool full=column>=s.soft;
    if(full)offset=9*(material+row*rigid+column-s.soft);
    else offset=full_floats+at*6;
    refs[2*at]=(offset<<2)|(full?0:2);

   }
   at++;
  }
  __syncthreads();if(t==0)carry+=total;__syncthreads();
 }


}
__global__ void live_refs(const __grid_constant__ Assembly s,const int*rp,const int*cols,int*refs,int nodes,int capacity,int*error,const int*control){
 if(!contact_dirty(control)&&control[0]>1)return;
 int row=blockIdx.x;if(error[0]||!(rp[4*row+3]&3))return;
 for(int at=rp[4*row]+threadIdx.x;at<rp[4*row+1];at+=128){
  int col=cols[2*at];
  if(col<row){int dst=live_find_column(cols,rp[4*col],rp[4*col+1],row);
   if(dst==rp[4*col+1]||cols[2*dst]!=row){atomicAdd(error,1);refs[2*at]=0;}
   else refs[2*at]=refs[2*dst]|1;
  }
 }
}
__global__ void live_material_dest(const int*pairs,int tasks,const int*rp,const int*cols,int*refs,int*dst,int*error,const int*control){
 if(!contact_dirty(control)&&control[0]>1)return;
 if(error[0])return;
 int k=blockIdx.x*128+threadIdx.x;if(k>=tasks)return;
 int v=pairs[k*2],u=pairs[k*2+1];if(!(rp[4*v+3]&1))return;int at=v==u?-1:live_find_column(cols,rp[4*v],rp[4*v+1],u);
 if(v!=u&&(at==rp[4*v+1]||cols[2*at]!=u)){atomicAdd(error,1);return;}
 if(v!=u)refs[2*at]=(k*9)<<2;
 for(int a=0;a<3;a++){dst[k*6+a]=v==u?-(v*3+a)-1:(refs[2*at]>>2)+a*3;dst[k*6+a+3]=-1;}
}
__global__ void live_contact_finish(const __grid_constant__ Assembly s,int nt,
 const int*rp,const int*col,float*val,float*inverse,float*rhs,int*coverage){
 if(coverage[0])return;
 const int*list=s.resident_offsets;int task=blockIdx.x,t=threadIdx.x;
 if(task>=list[0])return;
 int v=list[task+1],degree=rp[4*v+1]-rp[4*v];
 __shared__ int tile_ids[4][64],owner_columns[64],tile_slots[64];
 __shared__ unsigned masks[64][2];
 __shared__ float tile_weights[4][64],tile_response[3][64],tile_data[6][64],tile_wa[64];
 float force=0;
 int corner_begin=s.coff[v],corner_end=contact_end(s,v);
 for(int base=0;base<degree+1;base+=blockDim.x){
  int k=base+t,column=k<degree?col[2*(rp[4*v]+k)]:v;bool owns=k<=degree&&column>=v;
  float h[9];
  for(int a=0;a<3;a++)for(int j=0;j<3;j++)
   h[a*3+j]=owns?(k<degree?(((s.block_sources[2*(rp[4*v]+k)]&2)||column>=s.soft)?0:packed_read(val,s.block_sources[2*(rp[4*v]+k)],a,j)):inverse[(v*3+a)*6+3+j]):0;
  if(t<64)owner_columns[t]=k<degree?column:2147483647;
  for(int start=corner_begin;start<corner_end;start+=64){
   if(t<64){masks[t][0]=0;masks[t][1]=0;}


   if(start+t<corner_end){
    int code=contact_sources(s)[start+t],slot=code/4;const float*src=s.contact_inputs+slot*20;
    int4 ids=__ldg((const int4*)src);
    tile_ids[0][t]=ids.x;tile_ids[1][t]=ids.y;tile_ids[2][t]=ids.z;tile_ids[3][t]=ids.w;
    float4 weights=__ldg((const float4*)(src+4));
    tile_weights[0][t]=weights.x;tile_weights[1][t]=weights.y;tile_weights[2][t]=weights.z;tile_weights[3][t]=weights.w;
    tile_wa[t]=code%4==0?weights.x:code%4==1?weights.y:code%4==2?weights.z:weights.w;
    float4 force=__ldg((const float4*)(src+8));
    tile_response[0][t]=force.x;tile_response[1][t]=force.y;tile_response[2][t]=force.z;tile_data[0][t]=force.w;
    float4 stiffness=__ldg((const float4*)(src+12));
    tile_data[1][t]=stiffness.x;tile_data[2][t]=stiffness.y;tile_data[3][t]=stiffness.z;tile_data[4][t]=stiffness.w;
    tile_data[5][t]=src[16];tile_slots[t]=slot;
   }
   __syncthreads();
   if(t<64&&start+t<corner_end){
    for(int h=0;h<4;h++){
     int u=tile_ids[h][t];if(u<0)continue;
     int body=s.I[s.body_offset+u];
     for(int part=0;part<(body<0?1:2);part++){
      int target=body<0?u:s.soft+2*body+part;if(target<=v)continue;
      int lo=0,hi=max(0,min(64,degree-base));
      while(lo<hi){int mid=(lo+hi)/2;if(owner_columns[mid]<target)lo=mid+1;else hi=mid;}
      if(lo<max(0,min(64,degree-base))&&owner_columns[lo]==target)atomicOr(&masks[lo][t/32],1u<<(t%32));
     }
    }
   }
   __syncthreads();
   if(base==0&&t<3)for(int j=0;j<min(64,corner_end-start);j++)force+=tile_wa[j]*tile_response[t][j];
   if(owns)for(int word=0;word<2;word++){
    int count=max(0,min(32,corner_end-start-32*word));
    unsigned bits=k<degree?masks[t][word]:(count==32?0xffffffffu:(1u<<count)-1);
    while(bits){
     int local=32*word+__ffs(bits)-1;bits&=bits-1;
     int slot=tile_slots[local];float wa=tile_wa[local];
   if(column<s.soft){
    float weight=0;for(int corner=0;corner<4;corner++)
     if(tile_ids[corner][local]==column)weight+=tile_weights[corner][local];
    if(weight!=0){
     float c=wa*weight;
     _Pragma("unroll") for(int a=0;a<3;a++)_Pragma("unroll") for(int j=0;j<3;j++)
      h[a*3+j]+=c*tile_data[sym(a,j)][local];
    }
   }else{
    int body=(column-s.soft)/2,part=(column-s.soft)%2;
    float weight=0;float3 lever=make_float3(0,0,0);bool present=false;
    for(int corner=0;corner<4;corner++){
     int u=tile_ids[corner][local];
     if(u>=0&&s.I[s.body_offset+u]==body){float w=tile_weights[corner][local];present=true;weight+=w;lever=plus(lever,times(minus3(contact_point(s,slot,corner,u),point(s.pose+body*7,0)),w));}
    }
    if(present){
     _Pragma("unroll") for(int a=0;a<3;a++)_Pragma("unroll") for(int j=0;j<3;j++){
      float value=0;
      _Pragma("unroll") for(int b=0;b<3;b++){
       float K=tile_data[sym(a,b)][local];
       value+=wa*K*(part==0?weight*(j==b):jac(lever,b,j+3));
      }
      h[a*3+j]+=value;
     }
    }
   }
    }
   }
   __syncthreads();
  }
  if(owns)for(int a=0;a<3;a++)for(int j=0;j<3;j++){
   if(k<degree){int ref=s.block_sources[2*(rp[4*v]+k)];if(!(ref&2)||a<=j)val[(ref>>2)+((ref&2)?sym(a,j):a*3+j)]=h[a*3+j];}
   else inverse[(v*3+a)*6+3+j]=h[a*3+j];
  }
 }
 __syncthreads();
 __shared__ float diagonal[9];
 if(t<3){
  float r=0;
  for(int at=s.offsets[v];at<s.offsets[v+1];at++){
   int code=s.inc[at];r+=((const float*)s.resident_inc)[((code%4)*3+t)*nt+code/4];
  }
  r+=force;
  float3 d=make_float3(inverse[(v*3+t)*6+3],inverse[(v*3+t)*6+4],inverse[(v*3+t)*6+5]);
  r+=plane_diagonal(s,v,t,d);rhs[v*3+t]=r;
  diagonal[t*3]=d.x;diagonal[t*3+1]=d.y;diagonal[t*3+2]=d.z;
  inverse[(v*3+t)*6+3]=d.x;inverse[(v*3+t)*6+4]=d.y;inverse[(v*3+t)*6+5]=d.z;
 }
 __syncthreads();
 if(t<3){const float*h=diagonal;
  float det=h[0]*(h[4]*h[8]-h[5]*h[7])-h[1]*(h[3]*h[8]-h[5]*h[6])+h[2]*(h[3]*h[7]-h[4]*h[6]);
  for(int j=0;j<3;j++){int a=(t+1)%3,b=(t+2)%3,c=(j+1)%3,e=(j+2)%3;
   inverse[(v*3+t)*6+j]=det>0?(h[c*3+a]*h[e*3+b]-h[c*3+b]*h[e*3+a])/det:0;
  }
 }
}

__global__ void live_body(const int*rp,const int*cols,float*val,const __grid_constant__ Assembly s,
 int bodies,float*inverse,float*rhs,const float*native_rhs,const int*error){
 if(error[0])return;
 int body=blockIdx.x;extern __shared__ int peers[];
 for(int j=threadIdx.x;j<bodies;j+=128)peers[j]=0;__syncthreads();
 for(int v=s.soft+s.body_ranges[body]+threadIdx.x;v<s.soft+s.body_ranges[body+1];v+=128)
  for(int pos=s.coff[v];pos<contact_end(s,v);pos++)for(int h=0;h<4;h++){
   int u=s.ids[h*s.cap+contact_sources(s)[pos]/4];if(u>=0){int b=s.I[s.body_offset+u];if(b>=0)atomicExch(peers+b,1);}
  }
 __syncthreads();
 for(int node=s.soft+body*2;node<s.soft+body*2+2;node++)
  for(int j=threadIdx.x;j<(rp[4*node+1]-rp[4*node])*9;j+=128){
   int at=rp[4*node]+j/9,col=cols[2*at];if(col<node)continue;
   val[(s.block_sources[2*at]>>2)+j%9]=body_coefficient(s,node*3+(j%9)/3,col*3+j%3,peers);
  }
 if(threadIdx.x<36){int j=threadIdx.x,row=s.soft*3+body*6+j/6;inverse[row*6+j%6]=s.body_inverse[body*36+j];if(j%6==0)rhs[row]=native_rhs[row];}
}
// Publish the current assembled force for outer stopping; prescribed rows are
// excluded from the free operator, while their known motion stays in the force law.
__global__ void live_publish(const __grid_constant__ Assembly s,float*inverse,float*rhs,
 float*residual,int nodes,int*error){
 if(error[0])return;
 int row=blockIdx.x*128+threadIdx.x;if(row>=nodes*3)return;
 bool fixed=row<s.soft*3&&(!(s.I[s.I[4]+row/3]&1)||s.F[s.mass_offset+row/3]<=0);
 if(fixed){rhs[row]=0;for(int j=0;j<6;j++)inverse[row*6+j]=0;}
 bool valid=isfinite(rhs[row]);
 for(int j=0;j<6;j++)valid=valid&&isfinite(inverse[row*6+j]);
 if(row<s.soft*3&&!fixed&&inverse[row*6+row%3]<=0)valid=false;
 if(!valid)atomicAdd(error,1);
 residual[row]=rhs[row];
}
extern "C" int live_assemble(const Assembly*spec,int nt,int tasks,const int*pairs,const int*ofs,const int*src,
 const int*mrp,const int*mc,unsigned int*bits,int*degree,int*rp,int*cols,int*refs,int*dst,
 float*val,float*inverse,float*rhs,int nodes,int capacity,float*native_rhs,int*error,const int*control,signed char*arena,const int*counts,void*stream){
 cudaStream_t st=(cudaStream_t)stream;const Assembly&s=*spec;int words=(nodes+31)/32;
 cudaMemsetAsync((void*)s.resident_offsets,0,sizeof(int),st);
 live_prefix<<<1,256,0,st>>>(degree,rp,nodes,capacity,error,control,arena,counts);
 live_columns<<<nodes,128,0,st>>>(s,bits,rp,cols,refs,nodes,words,capacity,tasks,control,error);
 if(tasks)live_material_dest<<<(tasks+127)/128,128,0,st>>>(pairs,tasks,rp,cols,refs,dst,error,control);
 live_refs<<<nodes,128,0,st>>>(s,rp,cols,refs,nodes,capacity,error,control);
 if(nt)material_factors_bsr<<<(nt+127)/128,128,0,st>>>(s,nt);
 if(tasks)material_bsr<<<(tasks+127)/128,128,0,st>>>(s,nt,tasks,dst,ofs,src,val,inverse,rhs,error);
 if(s.soft)live_contact_finish<<<s.soft,64,0,st>>>(s,nt,rp,cols,val,inverse,rhs,error);
 int bodies=(nodes-s.soft)/2;
 if(bodies)live_body<<<bodies,128,bodies*4,st>>>(rp,cols,val,s,bodies,inverse,rhs,native_rhs,error);
 live_publish<<<(nodes*3+127)/128,128,0,st>>>(s,inverse,rhs,native_rhs,nodes,error);
 return cudaGetLastError();
}
