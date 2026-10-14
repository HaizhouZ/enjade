// Bounded row intervals. One warp owns allocator updates at an existing boundary.
// Each node stores the largest free power-of-two block below it; -1 means full.
__device__ int arena_order(int size){return size<=1?0:32-__clz(unsigned(size-1));}
__device__ int arena_take(signed char*tree,int pool,int unit,int length){
 int want=arena_order((length+unit-1)/unit),height=arena_order(pool/unit);
 if(tree[1]<want)return -1;
 int node=1,base=0,span=pool;
 while(height>want){
  if(tree[node]==height){tree[node*2]=height-1;tree[node*2+1]=height-1;}
  span/=2;height--;
  if(tree[node*2]>=want)node*=2;
  else {node=node*2+1;base+=span;}
 }
 tree[node]=-1;
 while(node>1){node/=2;tree[node]=max(int(tree[node*2]),int(tree[node*2+1]));}
 return base;
}
__device__ void arena_release(signed char*tree,int pool,int unit,int base,int size){
 int node=pool/size+base/size,height=arena_order(size/unit);tree[node]=height;
 while(node>1){
  node/=2;height++;
  int a=tree[node*2],b=tree[node*2+1];
  tree[node]=(a==height-1&&b==height-1)?height:max(a,b);
 }
}
