#pragma once

// CUDA dictionary operations used by both resident simplex formulations.
// Width is the number of threads in a pivot block.
struct Candidate {
    double value;
    int id, owner;
};
template <bool Min> __device__ Candidate choose(Candidate a, Candidate b) {
    bool prefer = Min ? b.value < a.value : b.value > a.value;
    return prefer || (b.value == a.value && b.id < a.id) ? b : a;
}
#if defined(VERTEX_VELOCITY_DAT) || defined(VERTEX_RESIDENT_TABLEAU) || defined(VERTEX_SPATIAL_ROWS)
// Rank nonnegative FP64 candidates lexicographically by the two IEEE words,
// then by original constraint id. Inactive lanes use the reduction identity.
template <bool Min, bool FloatScore = false> __device__ Candidate ranked_warp(Candidate c) {
    unsigned tied = __ballot_sync(~0u, c.id != INT_MAX);
    if (!tied)
        return {Min ? 1.e300 : -1., INT_MAX, -1};
    if (tied & (tied - 1)) {
        unsigned bit = 1u << (threadIdx.x % 32);
        constexpr unsigned identity = Min ? UINT_MAX : 0;
        unsigned high = FloatScore ? __float_as_uint(float(c.value)) : __double2hiint(c.value);
        unsigned key = c.id != INT_MAX ? high & 0x7fffffffu : identity;
        unsigned best = Min ? __reduce_min_sync(~0u, key) : __reduce_max_sync(~0u, key);
        tied = __ballot_sync(~0u, (tied & bit) && key == best);
        if constexpr (!FloatScore) {
            if (tied & (tied - 1)) {
                key = tied & bit ? __double2loint(c.value) : identity;
                best = Min ? __reduce_min_sync(~0u, key) : __reduce_max_sync(~0u, key);
                tied = __ballot_sync(~0u, (tied & bit) && key == best);
            }
        }
        if (tied & (tied - 1)) {
            int best_id = __reduce_min_sync(~0u, tied & bit ? c.id : INT_MAX);
            tied = __ballot_sync(~0u, (tied & bit) && c.id == best_id);
        }
    }
    int lane = __ffs(tied) - 1;
    return {__shfl_sync(~0u, c.value, lane), __shfl_sync(~0u, c.id, lane), __shfl_sync(~0u, c.owner, lane)};
}

#endif
#if defined(VERTEX_VELOCITY_DAT) || defined(VERTEX_SPATIAL_ROWS)
template <bool Min> __device__ Candidate warp_best(Candidate c) {
    return ranked_warp<Min>(c);
}
#else
template <bool Min> __device__ Candidate warp_best(Candidate c) {
    for (int off = 16; off; off /= 2) {
        Candidate other = {__shfl_down_sync(~0u, c.value, off), __shfl_down_sync(~0u, c.id, off),
                           __shfl_down_sync(~0u, c.owner, off)};
        c = choose<Min>(c, other);
    }
    return {__shfl_sync(~0u, c.value, 0), __shfl_sync(~0u, c.id, 0), __shfl_sync(~0u, c.owner, 0)};
}
#endif
template<bool Min> __device__ Candidate group_best(Candidate c,Candidate *choices){
    int t=threadIdx.x;
    c=warp_best<Min>(c);
    if(!(t%32))choices[t/32]=c;
    __syncthreads();
    c=choices[0];
    for(int h=1;h<Width/32;++h)c=choose<Min>(c,choices[h]);
    return c;
}
struct SubsetInverse {
    int dimension, shared_columns;
    int *slot, *original;
    int *offset;
    double *resident, *overflow;
    __device__ double &stored(int row,int k) const {
        return k<shared_columns ? resident[k*dimension+row] : overflow[(offset ? offset[k] : (k-shared_columns)*dimension)+row];
    }
    __device__ double read(int row,int column) const {
        int k=slot[column];
        return k<0 ? double(row==column) : stored(row,k);
    }
};
__device__ __forceinline__ int group_root(int *parent,int i) {
    int next;
    // Parent updates only link to smaller indices. Traversal needs an atomic read.
    while ((next=cuda::atomic_ref<int,cuda::thread_scope_device>(parent[i]).load(cuda::memory_order_relaxed))!=i)
        i=next;
    return i;
}

// Reduced costs are measured in the current dictionary. Caller maps the
// selected blocking faces back to its own basis and primal/dual variables.
__device__ __forceinline__ Candidate improving_vertex(
        int d, const double *dir, const double *second, const double *basic,
        Candidate pick, Candidate alt, Candidate leave, Candidate other, Candidate *nominees) {
    const int t=threadIdx.x;
    Candidate vertex={-1.,INT_MAX,-1};
    double x=leave.value,y=0.;
    int face=leave.owner;
    // Try the two axis blockers first. Feasibility plus nonnegative
    // objective multipliers certify the optimum without an edge walk.
    int f0=leave.owner,f1=other.owner;
    double aa=dir[f0],ab=second[f0],ba=dir[f1],bb=second[f1];
    double det=aa*bb-ab*ba;
    double cx=0.,cy=0.;bool cert=false;
    if(f0!=f1 && det>1.e-10 && bb*pick.value>=ba*alt.value && aa*alt.value>=ab*pick.value){
        cx=(basic[f0]*bb-ab*basic[f1])/det;
        cy=(aa*basic[f1]-ba*basic[f0])/det;
        bool bad=cx<=1.e-12 || cy<=1.e-12;
        for(int a=t;a<d;a+=Width)
            bad|=(dir[a]*cx+second[a]*cy-basic[a]>2.e-13);
        cert=!__syncthreads_or(bad);
        if(cert){
            if(fabs(ba)>fabs(aa)){int tmp=f0;f0=f1;f1=tmp;}
            vertex={cx*pick.value+cy*alt.value,f0*d+f1,f0};
        }
    }
    for(int hop=0;!cert && hop<=d;hop++){
        double dx=-second[face]/dir[face];
        if(pick.value*dx+alt.value<=0.)break;
        Candidate hit={1e300,INT_MAX,-1};
        for(int a=t;a<d+1;a+=Width){
            if(a==face)continue;
            double u=a<d?dir[a]:-1.,v=a<d?second[a]:0.;
            double den=u*dx+v;
            if(den<=1.e-12)continue;
            double rem=(a<d?basic[a]:0.)-u*x-v*y;
            hit=choose<true>(hit,{fmax(0.,rem)/den,a,a});
        }
        hit=group_best<true>(hit,nominees);
        __syncthreads();
        if(hit.id==INT_MAX || hit.owner==d)break;
        x+=dx*hit.value;y+=hit.value;
        int h=hit.owner,first=face,last=h;
        if(fabs(dir[last])>fabs(dir[first])){int tmp=last;last=first;first=tmp;}
        if(x>1.e-12 && y>1.e-12 && fabs(dir[first])>1.e-10 &&
           fabs(second[last]-dir[last]*second[first]/dir[first])>1.e-10)
            vertex=choose<false>(vertex,{x*pick.value+y*alt.value,first*d+last,first});
        if(dir[h]<=1.e-10)break;
        face=h;
    }
    return vertex;
}

struct PivotStep {
    int first, second;
    bool prefer_alternate;
};

// Select the same rank-one or rank-two exchange in either dictionary.
__device__ __forceinline__ PivotStep select_exchange(int d, const double *dir,
        const double *second, const double *basic, Candidate pick, Candidate alt,
        Candidate leave, Candidate other, Candidate *nominees) {
    Candidate vertex=improving_vertex(d,dir,second,basic,pick,alt,leave,other,nominees);
    double gain1=leave.value*pick.value,gain2=other.value*alt.value;
    if(vertex.id!=INT_MAX && vertex.value>fmax(gain1,gain2)+1.e-12)
        return {vertex.owner,vertex.id%d,gain2>gain1};
    return {-1,-1,gain2>gain1};
}

// The inverse correction is the sum of one or two outer products.
// The primal dictionary stores the transpose, so the two factors exchange roles.
__device__ __forceinline__ double inverse_rank_two(double old,double d1,double d2,double p1,double p2){
    return fma(-d1,p1,fma(-d2,p2,old));
}

struct InverseColumn {
    int slot, original;
    bool fresh;
    double first, second;
};

// An implicit inverse starts at identity. Newly materialized columns need all
// rows; existing columns may supply their exact support. Row and column views
// specialize at compile time for the two dictionary orientations.
struct WriteInverseEntry {
    __device__ bool operator()(int,bool) const {return true;}
};
template<class ColumnAt,class RowAt,class Update,class Write=WriteInverseEntry>
__device__ __forceinline__ void exchange_columns(SubsetInverse &inverse,int dimension,
        int column_count,int supported_rows,ColumnAt column_at,RowAt row_at,Update update,Write write={}) {
    const int lane=threadIdx.x%32;
    for(int ix=threadIdx.x/32;ix<column_count;ix+=Width/32){
        InverseColumn col=column_at(ix);
        if(col.slot<0)continue;
        int count=col.fresh?dimension:supported_rows;
        for(int j=lane;j<count;j+=32){
            int row=col.fresh?j:row_at(j);
            if(!write(row,col.fresh))continue;
            double old=col.fresh?double(row==col.original):inverse.stored(row,col.slot);
            inverse.stored(row,col.slot)=update(row,col,old);
        }
    }
}

template<class Layout>
__device__ __forceinline__ void component_ids(Layout &r,int n,unsigned short *groups,
        unsigned short *index,unsigned short *widths,int &ng){
    const int tid=threadIdx.x;
    for(int j=tid;j<n;j+=Width){groups[j]=r.group[j];widths[j]=0;}
    __syncthreads();
    if(tid<32){
        int total=0;
        for(int first=0;first<n;first+=32){
            int j=first+tid;bool root=j<n && groups[j]==j;
            unsigned mask=__ballot_sync(~0u,root);
            if(root)index[j]=total+__popc(mask&((1u<<tid)-1));
            total+=__popc(mask);
        }
        if(!tid)ng=total;
    }
    __syncthreads();
    for(int j=tid;j<n;j+=Width)groups[j]=index[groups[j]];
    __syncthreads();
}

template<class Layout>
__device__ __forceinline__ void component_ranks(Layout &r,int n,unsigned short *groups,
        unsigned short *index,unsigned short *widths,int ng){
    const int tid=threadIdx.x;
    for(int k=tid;k<4*ng;k+=Width)widths[k]=0;
    __syncthreads();
    int warp=tid/32,lane=tid%32;
    int tiles=(n+31)/32;
    int start=(tiles*warp/4)*32,end=(tiles*(warp+1)/4)*32;
    for(int base=start;base<end;base+=32){
        int j=base+lane,g=j<n?groups[j]:ng;
        unsigned peers=__match_any_sync(~0u,g);
        int leader=__ffs(peers)-1,prior=0;
        if(g<ng && lane==leader){prior=widths[4*g+warp];widths[4*g+warp]=prior+__popc(peers);}
        prior=__shfl_sync(~0u,prior,leader);
        if(j<n)index[j]=prior+__popc(peers&((1u<<lane)-1));
        __syncwarp();
    }
    __syncthreads();
    for(int g=tid;g<ng;g+=Width){
        int total=0;
        for(int k=0;k<4;k++){int at=4*g+k,x=widths[at];widths[at]=total;total+=x;}
        r.widths[g]=total;
    }
    __syncthreads();
    for(int j=start+lane;j<min(n,end);j+=32){
        int g=groups[j];r.group[j]=g;r.index[j]=index[j]+widths[4*g+warp];
    }
}

// Both dictionaries scatter the original rows in the same stable order.
template<int Blocks,class Layout,class Emit>
__device__ __forceinline__ void scatter_component_rows(Layout &r,int n,int m,int ng,Emit emit){
    int t=blockIdx.x*Width+threadIdx.x,stride=Width*gridDim.x;
    auto grid=cooperative_groups::this_grid();
    for(int j=t;j<n;j+=stride)r.columns[r.col_begin[r.group[j]]+r.index[j]]=j;
    const int segments=Blocks*(Width/32), segment=t/32, lane=t%32;
    for(int i=t;i<segments*ng;i+=stride)r.offsets[i]=0;
    grid.sync();
    const int start=m*segment/segments, end=m*(segment+1)/segments;
    for(int i=start+lane;i-lane<end;i+=32){
        int g=i<end?r.group[r.cols[i]]:ng;
        unsigned match=__match_any_sync(~0u,g);
        if(g<ng && lane==__ffs(match)-1)r.offsets[g*segments+segment]+=__popc(match);
    }
    grid.sync();
    for(int g=segment;g<ng;g+=segments){
        int total=0;
        for(int z=0;z<segments;z+=32){
            int &out=r.offsets[g*segments+z+lane];int cnt=out,sum=cnt;
            for(int delta=1;delta<32;delta*=2){int v=__shfl_up_sync(~0u,sum,delta);if(lane>=delta)sum+=v;}
            out=total+sum-cnt;total+=__shfl_sync(~0u,sum,31);
        }
        if(!lane)r.counts[g]=total;
    }
    grid.sync();
    if(segment==0){
        int total=0;
        for(int base=0;base<ng;base+=32){
            int g=base+lane,cnt=g<ng?r.counts[g]:0,sum=cnt;
            for(int delta=1;delta<32;delta*=2){int v=__shfl_up_sync(~0u,sum,delta);if(lane>=delta)sum+=v;}
            if(g<ng)r.row_begin[g]=total+sum-cnt;
            total+=__shfl_sync(~0u,sum,31);
        }
    }
    grid.sync();
    for(int i=start+lane;i-lane<end;i+=32){
        int g=i<end?r.group[r.cols[i]]:ng;
        unsigned match=__match_any_sync(~0u,g);
        int leader=__ffs(match)-1, base=0;
        if(g<ng && lane==leader){
            int &offset=r.offsets[g*segments+segment];base=r.row_begin[g]+offset;offset+=__popc(match);
        }
        base=__shfl_sync(~0u,base,leader);
        if(i<end){
            int position=base+__popc(match&((1u<<lane)-1));r.order[position]=i;
            emit(i,position);
        }
    }
}

__device__ __forceinline__ int join_component(int *parent,int a,int b){
    for(;;){
        a=group_root(parent,a);b=group_root(parent,b);
        if(a==b)return a;
        int hi=max(a,b),lo=min(a,b);
        if(atomicCAS(parent+hi,hi,lo)==hi)return lo;
    }
}
