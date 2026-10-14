#include "row_arena.cuh"
// Direct contact support publication within the existing four refresh boundaries.
struct ContactIndex {
 const int *keys,*rows,*counts,*control,*seen,*plane_counts,*corner_counts;
 int *free,*free_count;const int *previous;
 int *rank,*cursor,*corner_work,*old_offsets;
 unsigned int* bits;int*degrees;
 const int *material_rows,*material_cols;
 int *reserve; signed char*arena;
 int nodes,words,pool;
};
__device__ bool contact_dirty(const int*c){return c[3]!=0||c[0]==1;}
__device__ bool source_less(int a,int b,const int*keys,int cap){
 int sa=a/4,sb=b/4;
 for(int k=0;k<2;k++){int x=keys[k*cap+sa],y=keys[k*cap+sb];if(x!=y)return x<y;}
 return a%4<b%4;
}
// Parallel stable merge passes for newly born corners.
__device__ void order_sources(int*values,int*work,int begin,int end,const int*keys,int cap,int lane){
 int*src=values;int*dst=work;
 for(int width=1;width<end-begin;width*=2){
  for(int at=begin+lane;at<end;at+=128){
   int relative=at-begin,base=(relative/(2*width))*2*width;
   bool right=relative-base>=width;
   int lo=begin+base+(right?0:width),hi=min(lo+width,end),start=lo;
   int value=src[at];
   while(lo<hi){int m=(lo+hi)/2;int other=src[m];
    bool before=source_less(other,value,keys,cap);
    if(before)lo=m+1;else hi=m;
   }
   dst[begin+base+(relative-base)%width+lo-start]=value;
  }
  __syncthreads();
  int*tmp=src;src=dst;dst=tmp;
 }
 if(src!=values)for(int at=begin+lane;at<end;at+=128)values[at]=src[at];
 __syncthreads();
}
// Rebuild a changed soft row from the contact IDs already ordered by this block.
__device__ void contact_row_targets(const Assembly&s,int slot,int row,unsigned*bits){
 for(int h=0;h<4;h++){
  int v=s.ids[h*s.cap+slot];if(v<0)continue;
  int body=s.I[s.body_offset+v];
  if(body<0){if(v!=row)atomicOr(bits+v/32,1u<<(v%32));}
  else if(row<s.soft)for(int part=0;part<2;part++){
   int col=s.soft+2*body+part;atomicOr(bits+col/32,1u<<(col%32));
  }
 }
}
__global__ void contact_support_reset(const __grid_constant__ Assembly s,
 const __grid_constant__ ContactIndex c){
 if(!contact_dirty(c.control))return;
 int at=blockIdx.x*blockDim.x+threadIdx.x;
 if(at<s.geometry_n){
  c.cursor[at]=0;c.old_offsets[at]=s.coff[at];
  c.old_offsets[at+s.geometry_n]=s.contact_ends[at];
 }
 // The rigid clique is a fixed contiguous bit range; each word has one writer.
 if(at<(c.nodes-s.soft)*c.words){
  int word=at%c.words,lo=max(0,min(32,s.soft-word*32)),hi=max(0,min(32,c.nodes-word*32));
  unsigned low=lo==32?0xffffffffu:(1u<<lo)-1;
  unsigned high=hi==32?0xffffffffu:(1u<<hi)-1;
  c.bits[s.soft*c.words+at]=high&~low;
 }
}
__global__ void contact_support_counts(const __grid_constant__ Assembly s,
 const __grid_constant__ ContactIndex c){
 if(threadIdx.x==0){
  int*I=(int*)s.I;I[2]=min(c.counts[0],s.cap);I[3]=min(c.counts[1],s.cap);
  if(c.counts[1]+c.plane_counts[0]>s.cap)atomicOr((int*)c.counts+2,1);
 }
 if(!contact_dirty(c.control)||c.counts[2])return;
 int t=threadIdx.x,n=s.geometry_n;
 using Scan=cub::BlockScan<int,256>;__shared__ Scan::TempStorage temp;
 __shared__ int carry,requests;
 if(t==0){carry=0;requests=0;}__syncthreads();
 for(int first=0;first<n;first+=256){
  int v=first+t,value=v<n?c.corner_counts[v+1]:0,out,total;
  Scan(temp).ExclusiveSum(value,out,total);
  if(v<n){c.reserve[3*n+v]=carry+out;((int*)s.contact_ends)[v]=s.coff[v]+value;}
  bool resize=v<n&&(c.reserve[2*n+v]>0||value>c.reserve[v]);
  unsigned mask=__ballot_sync(0xffffffff,resize);int start=0;
  if(t%32==0&&mask)start=atomicAdd(&requests,__popc(mask));
  start=__shfl_sync(0xffffffff,start,0);
  if(resize){int at=start+__popc(mask&((1u<<(t%32))-1));
   if(at<8*s.cap)c.corner_work[at]=v;else atomicOr((int*)c.counts+2,1);
  }
  __syncthreads();if(t==0)carry+=total;__syncthreads();
 }
 if(t==0){((int*)s.coff)[n]=carry;if(carry>4*s.cap)atomicOr((int*)c.counts+2,1);}
 __syncthreads();if(c.counts[2])return;
 // Retired intervals are reclaimed only after the preceding order finished reading.
 if(t<32){
  for(int first=0;first<requests;first+=32){
   int v=first+t<requests?c.corner_work[first+t]:n,size=v<n?c.reserve[2*n+v]:0;
   unsigned pending=__ballot_sync(0xffffffff,size>0);
   while(pending){int lane=__ffs(pending)-1;pending&=pending-1;
    int base=__shfl_sync(0xffffffff,v<n?c.reserve[n+v]:0,lane);
    int count=__shfl_sync(0xffffffff,size,lane);
    if(t==0)arena_release(c.arena,c.pool,8,base,count);
   }
   if(size)c.reserve[2*n+v]=0;
  }
  for(int first=0;first<requests;first+=32){
   int v=first+t<requests?c.corner_work[first+t]:n,length=v<n?c.corner_counts[v+1]:0;
   int capacity=v<n?c.reserve[v]:0;
   bool resize=v<n&&length>capacity;
   unsigned pending=__ballot_sync(0xffffffff,resize);
   while(pending){int lane=__ffs(pending)-1;pending&=pending-1;
    int requested=__shfl_sync(0xffffffff,length,lane),base=0;
    if(t==0&&requested)base=arena_take(c.arena,c.pool,8,requested);
    base=__shfl_sync(0xffffffff,base,0);
    if(t==lane){
     if(base<0)atomicOr((int*)c.counts+2,1);
     else {
      c.reserve[n+v]=s.coff[v];c.reserve[2*n+v]=capacity;
      c.reserve[v]=requested?8<<arena_order((requested+7)/8):0;
      ((int*)s.coff)[v]=base;
     }
    }
   }
   if(v<n)((int*)s.contact_ends)[v]=s.coff[v]+length;
  }
 }

}
__global__ void contact_support_emit(const __grid_constant__ Assembly s,
 const __grid_constant__ ContactIndex c){
 if(!contact_dirty(c.control)||c.counts[2])return;
 for(int row=blockIdx.x*128+threadIdx.x;row<min(c.counts[1],s.cap);row+=gridDim.x*128){
  int slot=c.rows[row];if(slot<0)continue;
  // Unchanged all-soft contacts need neither corner publication nor rigid support.
  int ids[4];bool rigid=false;
  #pragma unroll
  for(int a=0;a<4;a++){ids[a]=s.ids[a*s.cap+slot];rigid|=ids[a]>=s.soft;}
  bool fresh=c.rank[slot*4]<0;
  if(!fresh&&!rigid)continue;
  int nodes[8],nn=0;
  #pragma unroll
  for(int a=0;a<4;a++){
   int v=ids[a];if(v<0)continue;
   int code=slot*4+a;
   if(fresh&&c.rank[code]<0){int at=c.reserve[3*s.geometry_n+v]+atomicAdd(c.cursor+v,1);((int*)s.cinc)[at]=code;}
   if(rigid){
    int body=v<s.soft?-1:s.I[s.body_offset+v];
    nodes[nn++]=body<0?v:s.soft+2*body;
    if(body>=0)nodes[nn++]=s.soft+2*body+1;
   }
  }
  for(int a=0;a<nn;a++){
   int node=nodes[a];if(node<s.soft)continue;bool duplicate=false;
   for(int k=0;k<a;k++)duplicate|=nodes[k]==node;
   if(duplicate)continue;
   for(int b=0;b<nn;b++){
    int col=nodes[b],word=col/32;
    if(col==node||(node>=s.soft&&col>=s.soft))continue;
    bool prior=false;
    for(int k=0;k<b;k++)prior|=nodes[k]/32==word&&nodes[k]!=node&&!(node>=s.soft&&nodes[k]>=s.soft);
    if(prior)continue;
    unsigned bits=0;
    for(int k=b;k<nn;k++)if(nodes[k]/32==word&&nodes[k]!=node&&!(node>=s.soft&&nodes[k]>=s.soft))bits|=1u<<(nodes[k]%32);
    atomicOr(c.bits+node*c.words+word,bits);
   }
  }

 }
}
__global__ void contact_support_order(const __grid_constant__ Assembly s,
 const __grid_constant__ ContactIndex c){
 if(!contact_dirty(c.control)||c.counts[2])return;
 int row=blockIdx.x,t=threadIdx.x;
 bool changed=row<s.geometry_n&&(c.control[0]<=1||c.cursor[row]>0||
  s.contact_ends[row]-s.coff[row]!=c.old_offsets[row+s.geometry_n]-c.old_offsets[row]);
 bool rebuild=row<s.soft&&changed;
 extern __shared__ unsigned bits[];
 if(changed){
  int begin=s.coff[row],births=c.cursor[row],old_begin=c.old_offsets[row],old_end=c.old_offsets[row+s.geometry_n];
  int tmp=c.reserve[3*s.geometry_n+row];int*values=(int*)s.cinc;
  int*arena=(int*)s.contact_sources;int*survivors=c.corner_work+4*s.cap;
  using Scan=cub::BlockScan<int,128>;__shared__ Scan::TempStorage temp;__shared__ int kept;
  if(t==0)kept=0;__syncthreads();
  for(int base=old_begin;base<old_end;base+=128){
   int code=base+t<old_end?arena[base+t]:-1,pos,total;
   Scan(temp).ExclusiveSum(int(code>=0),pos,total);
   if(code>=0)survivors[tmp+kept+pos]=code;
   __syncthreads();if(t==0)kept+=total;__syncthreads();
  }
  if(births>0)order_sources(values,c.corner_work,tmp,tmp+births,c.keys,s.cap,t);
  for(int j=t;j<kept+births;j+=128){
   bool old=j<kept;int own=old?j:j-kept;
   int code=old?survivors[tmp+own]:values[tmp+own];
   const int*other=old?values:survivors;int lo=0,hi=old?births:kept;
   while(lo<hi){int mid=(lo+hi)/2;if(source_less(other[tmp+mid],code,c.keys,s.cap))lo=mid+1;else hi=mid;}
   int at=begin+own+lo;arena[at]=code;c.rank[code]=at;
  }
 }
 if(rebuild){
  for(int word=t;word<c.words;word+=128)bits[word]=0;
  __syncthreads();
  for(int j=c.material_rows[row]+t;j<c.material_rows[row+1];j+=128){
   int col=c.material_cols[j];if(col!=row)atomicOr(bits+col/32,1u<<(col%32));
  }
  for(int at=s.coff[row]+t;at<s.contact_ends[row];at+=128)
   contact_row_targets(s,s.contact_sources[at]/4,row,bits);
  __syncthreads();
  for(int word=t;word<c.words;word+=128)c.bits[row*c.words+word]=bits[word];
 }
 if(rebuild||(row>=s.soft&&row<c.nodes)){
  int count=0;for(int w=t;w<c.words;w+=128)count+=__popc(c.bits[row*c.words+w]);
  for(int delta=16;delta;delta/=2)count+=__shfl_down_sync(0xffffffff,count,delta);
  __shared__ int sums[4];if(t%32==0)sums[t/32]=count;__syncthreads();
  if(t==0)c.degrees[row]=~(sums[0]+sums[1]+sums[2]+sums[3]);
 }
}
// Retire before birth, invalidating only dead old corners while ranks are valid.
__global__ void contact_retire(const __grid_constant__ Assembly s,
 const __grid_constant__ ContactIndex c){
 int* old=(int*)contact_sources(s);
 for(int row=blockIdx.x*128+threadIdx.x;row<c.control[1];row+=gridDim.x*128){
  int slot=c.previous[row];
  if(c.seen[slot]!=c.control[0]){
   bool rekey=c.seen[slot]==-c.control[0];
   for(int h=0;h<4;h++){int at=c.rank[slot*4+h];if(at>=0)old[at]=-1;c.rank[slot*4+h]=-1;}
   if(rekey)((int*)c.seen)[slot]=c.control[0];
   else {
    int at=atomicAdd(c.free_count,1);
    if(at<s.cap)c.free[at]=slot;else atomicOr((int*)c.counts+2,1);
   }
   atomicOr((int*)c.control+3,1);
  }
 }
}
extern "C" int live_contact_refresh(const Assembly*spec,const ContactIndex*index,int stage,void*stream){
 cudaStream_t st=(cudaStream_t)stream;int rows=max(index->nodes,spec->geometry_n);
 if(stage==4)contact_retire<<<min(128,(spec->cap+127)/128),128,0,st>>>(*spec,*index);
 if(stage==0)contact_support_reset<<<(max(spec->geometry_n,(index->nodes-spec->soft)*index->words)+127)/128,128,0,st>>>(*spec,*index);
 if(stage==1)contact_support_counts<<<1,256,0,st>>>(*spec,*index);
 if(stage==2)contact_support_emit<<<128,128,0,st>>>(*spec,*index);
 if(stage==3)contact_support_order<<<rows,128,index->words*sizeof(unsigned),st>>>(*spec,*index);
 return cudaGetLastError();
}
