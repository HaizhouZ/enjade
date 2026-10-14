// Runtime symbolic support and block sources emitted directly from live contacts.
// Numeric and RF formulas are shared with the existing BSR implementation.
#include "assemble.cu"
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
