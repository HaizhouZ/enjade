// Shared production assembly geometry. Formulas follow tile_math and tile_contact_slots.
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
