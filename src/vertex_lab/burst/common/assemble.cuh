// Isolated direct soft-row assembly. Formulas follow tile_math and tile_contact_slots.
struct Element { int v[4],kind,prior,flags; float rest[4],c[5],measure; };
struct Assembly {
 const Element* elements; const int *offsets,*inc,*dest;
 const float *q,*prior0,*prior1,*F;
 const int *I,*coff,*cinc,*ids; const float *weights,*response,*data,*pose;
 const float *plane_state; const int* plane_active; const float *plane_depth,*plane_table;
 const float *body_mass; const int *body_mode; const float *body_plane; const int *joint_ids; const float *joint_jac,*joint_weight,*body_inverse;
 const int *coefficient_offsets,*coefficient_sources,*force_offsets,*force_sources;
 const float *element_blocks,*element_forces;
 const int *entry_rows,*body_ranges,*joint_offsets,*joint_entries;
 const float *body_partial,*joint_partial;
 const int *block_targets,*block_bounds,*block_offsets,*block_sources;
 const unsigned long long *native_args;
 const int *resident_offsets,*resident_elements,*resident_inc;
 int membrane_elements,native_nf,native_ni;
 int element_block_count;
 int joints;
 int soft,cap,body_offset,mass_offset,inertia_offset,old_offset,area_offset,planes,geometry_n;
 float dt,length_scale;
};
__device__ float dot3(float3 a,float3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ float3 plus(float3 a,float3 b){return make_float3(a.x+b.x,a.y+b.y,a.z+b.z);}
__device__ float3 minus3(float3 a,float3 b){return make_float3(a.x-b.x,a.y-b.y,a.z-b.z);}
__device__ float3 times(float3 a,float b){return make_float3(a.x*b,a.y*b,a.z*b);}
__device__ float3 cross3(float3 a,float3 b){return make_float3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
__device__ float component(float3 a,int i){return i==0?a.x:i==1?a.y:a.z;}
__device__ float3 point(const float* q,int v){return make_float3(q[3*v],q[3*v+1],q[3*v+2]);}
__device__ int sym(int a,int b){int l=min(a,b),h=max(a,b);return l*3-l*(l+1)/2+h;}
__device__ int findcol(const unsigned short* cols,int a,int b,int c){while(a<b){int m=(a+b)/2;if(cols[m]<c)a=m+1;else b=m;}return a;}
__device__ void add(float* vals,const unsigned short* cols,int begin,int end,int col,float v){int j=findcol(cols,begin,end,col);if(j<end&&cols[j]==col)vals[j]+=v;}
__device__ float readentry(const float*vals,const unsigned short*cols,const int*rows,int row,int col){int j=findcol(cols,rows[row],rows[row+1],col);return j<rows[row+1]&&cols[j]==col?vals[j]:0;}
__device__ float contact_row(const Assembly&s,int vertex,int axis,float*vals,const unsigned short*cols,int begin,int end){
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
  for(int j=0;j<3;j++)add(vals,cols,begin,end,vertex*3+j,area*(alpha*(axis==j)+beta*tab[16+sym(axis,j)]));
 }
 float mass=s.F[s.mass_offset+vertex]/(s.dt*s.dt);add(vals,cols,begin,end,vertex*3+axis,mass);
 force+=mass*(s.F[s.inertia_offset+vertex*3+axis]-s.q[vertex*3+axis]);return force;
}
__device__ float jac(float3 lever,int i,int a){return a<3?float(i==a):a==3+(i+1)%3?component(lever,(i+2)%3):a==3+(i+2)%3?-component(lever,(i+1)%3):0;}

// Row ownership permits direct shared accumulation without atomics or a merge pass.
__device__ float soft_contact_row_add(const Assembly&s,int row,float*values,const unsigned short*columns,int begin,int end){
 int vertex=row/3,axis=row%3;float force=0;
 for(int pos=s.coff[vertex];pos<s.coff[vertex+1];pos++){
  int code=s.cinc[pos],slot=code/4;float wa=s.weights[(code%4)*s.cap+slot];
  force+=wa*s.response[axis*s.cap+slot];
  float K[3];for(int j=0;j<3;j++)K[j]=(axis==j?s.response[3*s.cap+slot]:0)+s.response[4*s.cap+slot]*s.data[(6+sym(axis,j))*s.cap+slot];
  for(int h=0;h<4;h++){
   int u=s.ids[h*s.cap+slot];if(u<0)continue;int body=s.I[s.body_offset+u];
   if(body<0){
    int dst=findcol(columns,begin,end,u*3);float w=wa*s.weights[h*s.cap+slot];
    for(int j=0;j<3;j++)values[dst+j]+=w*K[j];
   }else{
    bool first=true;for(int k=0;k<h;k++){int v=s.ids[k*s.cap+slot];if(v>=0&&s.I[s.body_offset+v]==body)first=false;}
    if(!first)continue;
    float weight=0;float3 lever=make_float3(0,0,0);
    for(int k=h;k<4;k++){int v=s.ids[k*s.cap+slot];if(v>=0&&s.I[s.body_offset+v]==body){float w=s.weights[k*s.cap+slot];weight+=w;lever=plus(lever,times(minus3(point(s.q,v),point(s.pose+body*7,0)),w));}}
    int dst=findcol(columns,begin,end,s.soft*3+body*6);
    for(int b=0;b<6;b++){float value=0;for(int j=0;j<3;j++)value+=wa*K[j]*(b<3?weight*(j==b):jac(lever,j,b));values[dst+b]+=value;}
   }
  }
 }
 return force;
}
// Native prepared contact tangent; one sparse coefficient per worker.
__device__ float soft_contact_coefficient(const Assembly&s,int row,int col){
 int v=row/3,a=row%3;float result=0;
 for(int pos=s.coff[v];pos<s.coff[v+1];pos++){
  int code=s.cinc[pos],slot=code/4;float wa=s.weights[(code%4)*s.cap+slot];
  float3 gj=make_float3(0,0,0);
  if(col<s.soft*3){
   float w=0;for(int h=0;h<4;h++)if(s.ids[h*s.cap+slot]==col/3)w+=s.weights[h*s.cap+slot];
   int j=col%3;float K=(a==j?s.response[3*s.cap+slot]:0)+s.response[4*s.cap+slot]*s.data[(6+sym(a,j))*s.cap+slot];
   result+=wa*w*K;
  }else{
   int body=(col-s.soft*3)/6,b=(col-s.soft*3)%6;float weight=0;float3 lever=make_float3(0,0,0);
   for(int h=0;h<4;h++){int u=s.ids[h*s.cap+slot];if(u>=0&&s.I[s.body_offset+u]==body){float w=s.weights[h*s.cap+slot];weight+=w;lever=plus(lever,times(minus3(point(s.q,u),point(s.pose+body*7,0)),w));}}
   for(int j=0;j<3;j++){float K=(a==j?s.response[3*s.cap+slot]:0)+s.response[4*s.cap+slot]*s.data[(6+sym(a,j))*s.cap+slot];result+=wa*K*(b<3?weight*(j==b):jac(lever,j,b));}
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
  for(int pos=s.coff[v];pos<s.coff[v+1];pos++){
   int code=s.cinc[pos],slot=code/4,first=4;bool relevant=false;
   for(int h=0;h<4;h++){int u=s.ids[h*s.cap+slot];if(u>=0&&s.I[s.body_offset+u]==peer)relevant=true;}
   if(!relevant)continue;
   float wa=0,wb=0;float3 la=make_float3(0,0,0),lb=la;
   for(int h=0;h<4;h++){int u=s.ids[h*s.cap+slot];if(u<0)continue;int owner=s.I[s.body_offset+u];float w=s.weights[h*s.cap+slot];
    if(owner==body){first=min(first,h);wa+=w;la=plus(la,times(minus3(point(s.q,u),point(s.pose+body*7,0)),w));}
    if(owner==peer){wb+=w;lb=plus(lb,times(minus3(point(s.q,u),point(s.pose+peer*7,0)),w));}
   }
   if(code%4!=first)continue;
   for(int i=0;i<3;i++)for(int j=0;j<3;j++){
    float K=(i==j?s.response[3*s.cap+slot]:0)+s.response[4*s.cap+slot]*s.data[(6+sym(i,j))*s.cap+slot];
    value+=(a<3?wa*(i==a):jac(la,i,a))*K*(b<3?wb*(j==b):jac(lb,j,b));
   }
  }
 }
 return value;
}
