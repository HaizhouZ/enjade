// Exact connected factors of the compact LP. Fixed columns retain their upper bounds.
// Fixed variables stay at their upper bounds. Rows join all remaining columns
// on which they depend, so distinct connected components have independent LPs.
struct SpatialGroups {
    int groups, enabled, failed, steps, inverse_used;
};
struct SpatialRows {
    static constexpr size_t words = 2ull*N*N;
    int *parent, *group, *index, *widths, *counts, *col_begin, *row_begin, *inverse_begin, *columns, *variable;
    double *vector_work, *inverse, *values, *rhs, *scale;
    unsigned short *cols;
    int *count, *raw, *order, *offsets;
    int pitch;
    size_t inverse_words;
    __device__ static size_t table_words(int n,int m) {
        size_t pitch=(size_t(m)+31)&~size_t(31);
        return (pitch*(TERMS*(sizeof(double)+sizeof(unsigned short))+2*sizeof(double)+3*sizeof(int))
                +size_t(Groups)*(Width/32)*n*sizeof(int)+7)/8;
    }
    __device__ static size_t header_words(int n) {
        return (sizeof(SpatialGroups)+size_t(n)*(9+(n>N))*sizeof(int)+7)/8;
    }
    __device__ static bool fits(int n,int m) {
        return n<=65535 && header_words(n)+(n>N?5ull*n:0)+table_words(n,m)<=words;
    }
    // The input uses the first TERMS*mixed coefficients. On a wide LP the
    // compact table can occupy the far end of the remaining allocation.
    __device__ static double *spill_table(Input q,int n,int m) {
        if(!q.coefficient_end || n>65535 || header_words(n)+(n>N?5ull*n:0)>words)
            return nullptr;
        const double *live_end=q.soft+size_t(TERMS)*q.mixed;
        size_t required=table_words(n,m);
        if(q.coefficient_end<live_end || size_t(q.coefficient_end-live_end)<required)
            return nullptr;
        return q.coefficient_end-required;
    }
    __device__ SpatialRows(double *buffer,int n,int m,double *external=nullptr) {
        parent=reinterpret_cast<int*>(reinterpret_cast<SpatialGroups*>(buffer)+1);
        group=parent+n;index=group+n;widths=index+n;counts=widths+n;
        col_begin=counts+n;row_begin=col_begin+n;inverse_begin=row_begin+n;columns=inverse_begin+n;
        variable=columns+n;
        vector_work=buffer+header_words(n);
        inverse=vector_work+(n>N?5ull*n:0);
        pitch=(m+31)&~31;
        values=external?external:buffer+words-table_words(n,m);
        inverse_words=(external?buffer+words:values)-inverse;
        rhs=values+TERMS*pitch;scale=rhs+pitch;
        cols=reinterpret_cast<unsigned short*>(scale+pitch);
        count=reinterpret_cast<int*>(cols+TERMS*pitch);raw=count+pitch;order=raw+pitch;offsets=order+pitch;
    }
};
#include "component_pricing.cuh"
struct ComponentSink {
    SpatialRows &r; int i;
    __device__ void put(int k,int j,double a) {r.cols[k*r.pitch+i]=j;r.values[k*r.pitch+i]=a;}
};
__device__ int group_root(int *parent,int i) {
    int next;
    // Parent updates only link to smaller indices. Traversal needs an atomic read.
    while ((next=cuda::atomic_ref<int,cuda::thread_scope_device>(parent[i]).load(cuda::memory_order_relaxed))!=i)
        i=next;
    return i;
}
__device__ void partition_spatial(Input q,Work *w,const int *map,Compact c,const unsigned *masks,double *backing,double *external){
    q.resolve();
    int t=blockIdx.x*Width+threadIdx.x,stride=Width*gridDim.x,n=w->n,m=*c.kept;
    auto s=reinterpret_cast<SpatialGroups*>(backing);
    if(!t)s->enabled=s->steps=s->failed=s->inverse_used=0;
    if(n<2 || w->status || !m || (!external && !SpatialRows::fits(n,m)))return;
    SpatialRows r(backing,n,m,external);
    for(int j=t;j<n;j+=stride){r.parent[j]=j;r.widths[j]=r.counts[j]=0;}
    if(n>N)for(int j=t;j<q.points+9;j+=stride)if(map[j]>=0)r.variable[map[j]]=j;
    auto grid=cg::this_grid();
    grid.sync();
    for(int i=t;i<m;i+=stride){
        int raw=raw_index(i,(q.rows()+31)/32,c.warp_offset,masks);r.raw[i]=raw;
        decode_to(q,raw,map,ComponentSink{r,i},r.count[i],r.rhs[i],r.scale[i]);
        int a=r.cols[i];
        for(int k=1;k<r.count[i];++k){
            int b=r.cols[k*r.pitch+i];
            for(;;){
                a=group_root(r.parent,a);b=group_root(r.parent,b);
                if(a==b)break;
                int hi=max(a,b),lo=min(a,b);
                if(atomicCAS(r.parent+hi,hi,lo)==hi){a=lo;break;}
            }
        }
    }
    grid.sync();
    for(int j=t;j<n;j+=stride)r.group[j]=group_root(r.parent,j);
    grid.sync();
    if(!t){
        int ng=0,cols=0; size_t inv=0;
        for(int j=0;j<n;++j)if(r.group[j]==j)r.parent[j]=ng++;
        for(int j=0;j<n;++j){int g=r.parent[r.group[j]];r.group[j]=g;r.index[j]=r.widths[g]++;}
        for(int g=0;g<ng;++g){r.col_begin[g]=cols;cols+=r.widths[g];r.inverse_begin[g]=int(min(inv,SpatialRows::words));inv+=size_t(r.widths[g])*r.widths[g];}
        s->groups=ng;
        const size_t available=r.inverse_words;
        if(ng>1 || n>N) {
            if(inv<=available) s->enabled=1;
            else if(n>N) {
                // Each wide group draws columns from the same remaining space.
                for(int g=0;g<ng;++g)r.inverse_begin[g]=0;
                s->enabled=2;
            }
        }
    }
    grid.sync();
    if(!s->enabled)return;
    for(int j=t;j<n;j+=stride)r.columns[r.col_begin[r.group[j]]+r.index[j]]=j;
    const int segments=Groups*(Width/32), segment=t/32, lane=t%32, ng=s->groups;
    for(int i=t;i<segments*ng;i+=stride)r.offsets[i]=0;
    grid.sync();
    const int start=m*segment/segments, end=m*(segment+1)/segments;
    for(int i=start+lane;i-lane<end;i+=32){
        int g=i<end?r.group[r.cols[i]]:ng;
        unsigned match=__match_any_sync(~0u,g);
        if(g<ng && lane==__ffs(match)-1)r.offsets[g*segments+segment]+=__popc(match);
    }
    grid.sync();
    for(int g=t;g<ng;g+=stride){
        int total=0;
        for(int k=0;k<segments;k++){int &address=r.offsets[g*segments+k];int count=address;address=total;total+=count;}
        r.counts[g]=total;
    }
    grid.sync();
    if(!t){int start=0;for(int g=0;g<ng;++g){r.row_begin[g]=start;start+=r.counts[g];}}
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
            r.order[base+__popc(match&((1u<<lane)-1))]=i;
            for(int k=0;k<r.count[i];++k){auto &col=r.cols[k*r.pitch+i];col=r.index[col];}
        }
    }
#ifndef VERTEX_PIVOT_TEAM
    prepare_prices(w->pricing, r, s->groups, true);
#endif
}
// The caller finishes reading the winner before the next block barrier reuses choices.
template<bool Min> __device__ Candidate group_best(Candidate c,Candidate *choices){
    int t=threadIdx.x;
    c=warp_best<Min>(c);
    if(!(t%32))choices[t/32]=c;
    __syncthreads();
    c=choices[0];
    for(int h=1;h<Width/32;++h)c=choose<Min>(c,choices[h]);
    return c;
}
// A pivot at basis position l modifies only columns supported by inverse row l.
// Starting from identity, these are previous leaving positions and l itself.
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
__device__ int spatial_local_column(const int *columns,int size,int compact){
    int lo=0,hi=size;
    while(lo<hi){int mid=(lo+hi)/2;if(columns[mid]<compact)lo=mid+1;else hi=mid;}
    return lo;
}
// In B^T u = a, a homogeneous scalar equation with one unknown forces it to zero.
// Repeat using only proven zeros; all unclassified directions retain the ratio test.
__device__ void clear_structural_zeros(Input q, const SpatialRows &rows, const int *map,
        const int *columns, int *basis, int n, int d, int entering, double *direction,
        double *scratch) {
    int t=threadIdx.x;
    int *degree=reinterpret_cast<int*>(scratch), *owner=degree+d;
    auto add=[&](int compact,int row){
        int local=spatial_local_column(columns,d,compact);
        atomicAdd(degree+local,1);
        atomicExch(owner+local,row);
    };
    bool found;
    do {
        for(int j=t;j<d;j+=Width)degree[j]=0;
        __syncthreads();
        // Protect all supported RHS columns, including repeated nonzero terms.
        if(entering<0){if(!t)atomicAdd(degree+(-1-entering),2);}
        else if(t<rows.count[entering])atomicAdd(degree+rows.cols[t*rows.pitch+entering],2);
        for(int a=t;a<d;a+=Width){
            int id=basis[a];
            if(id<0)continue;
            if(id>=q.rows())add((id-q.rows())%n,a);
            else {
                NativeRow row(q,id);
                for(int k=0;k<row.len;k++){
                    int j; double val=row.term(q,k,j);
                    if(val!=0. && map[j]>=0)add(map[j],a);
                }
            }
        }
        __syncthreads();
        found=false;
        for(int j=t;j<d;j+=Width)if(degree[j]==1){
            // A row may be forced to zero by several columns in this pass.
            atomicOr(basis+owner[j],INT_MIN);
            found=true;
        }
        found=__syncthreads_or(found);
    } while(found);
    for(int a=t;a<d;a+=Width)if(basis[a]<0){
        basis[a]&=INT_MAX;
        direction[a]=0.;
    }
}
template<bool SaveLoss=false> __device__ void component_simplex(Input q,Work *w,const int *map,float *x,Compact c,double *backing,double *external=nullptr) {
    auto s=reinterpret_cast<SpatialGroups*>(backing);
    if(!s->enabled)return;
    q.resolve();int t=threadIdx.x,n=w->n;
    SpatialRows rows(backing,n,*c.kept,external);
    const int *variable=n>N?rows.variable:w->variable;
    constexpr int limit=64;
    // The two layouts reuse the same CTA allocation.
    constexpr int entries=SaveLoss ? 3072 : limit*(limit+1)+5*limit;
    __shared__ double storage[entries];
    static_assert(SaveLoss || sizeof(storage)>=N*(4*sizeof(double)+sizeof(int)));

    __shared__ Candidate nominees[Width/32];
#ifdef VERTEX_SPARSE_SPATIAL_INVERSE
    constexpr bool sparse_inverse=true;
#else
    constexpr bool sparse_inverse=false;
#endif
    constexpr int support_capacity=256;
    __shared__ int support[!SaveLoss && sparse_inverse ? support_capacity : 1],support_count;
    constexpr int pivot_capacity=2048;
    __shared__ int changed_columns[!SaveLoss && sparse_inverse ? pivot_capacity : 1],changed_count;

    __shared__ double chosen_values[TERMS], chosen_scale;
    __shared__ int chosen_cols[TERMS], chosen_count;
    int blocks = 1;
#ifndef VERTEX_PIVOT_TEAM
    if constexpr (!SaveLoss) {
        if (s->groups < gridDim.x) {
            int group = blockIdx.x % s->groups, rank = blockIdx.x / s->groups;
            blocks = pricing_blocks(rows.counts[group], rows.widths[group], s->groups, group);
            if (rank) {
                if (rank < blocks) serve_price_rows(w->pricing, rows, group, rank, blocks);
                return;
            }
        }
    }
#endif
    for(int g=blockIdx.x;g<s->groups;g+=gridDim.x){
        int d=rows.widths[g],m=rows.counts[g];
        const int *col=rows.columns+rows.col_begin[g],*order=rows.order+rows.row_begin[g];
#ifdef VERTEX_PIVOT_TEAM
        const bool team_enabled=!SaveLoss && d>1024 && n>N && w->team.blocks>=2 &&
            w->team.blocks<=8 && s->groups+w->team.blocks-1<=gridDim.x && g==w->team.leader;
#endif
        bool local=d<=limit;int width=SaveLoss?d:(local?limit:d), pitch=local?limit+1:d;
        double *loss=size_t(d)*(4*sizeof(double)+sizeof(int))<=sizeof(storage) ? storage : rows.vector_work+5*rows.col_begin[g];
        double *basic=loss+width, *dir=basic+width, *pivot=dir+width;
        int *basis=reinterpret_cast<int*>(pivot+width);
        // Large components spill their vector workspace. Keep the most frequently
        // reused vectors in the CTA allocation that would otherwise sit idle.
        if (sparse_inverse && !SaveLoss && loss != storage && d <= entries) {
            dir = storage;
            if (2*d <= entries) loss = storage+d;
        }
        double *inv=local?storage+5*limit:rows.inverse+rows.inverse_begin[g];
        SubsetInverse sub{};
        const bool implicit=SaveLoss || (!local && (sparse_inverse || s->enabled==2));
        // Packing uses exactly TERMS*mixed coefficients. Until the next pack,
        // the unused suffix can hold inverse columns without another allocation.
        size_t inverse_capacity=rows.inverse_words;
        double *inverse_columns=rows.inverse;
        if(!SaveLoss && implicit && q.coefficient_end){
            double *tail=const_cast<double*>(q.soft)+size_t(TERMS)*q.mixed;
            double *end=external?external:q.coefficient_end;
            if(end>=tail && size_t(end-tail)>inverse_capacity){
                inverse_columns=tail;
                inverse_capacity=end-tail;
            }
        }
        int used=0;
        if constexpr(SaveLoss) {
            // pack_subset reserves d*d global entries for this one-group solve.
            sub={d,(entries-6*d)/d,basis+d,basis+2*d,nullptr,storage+6*d,rows.inverse};
        } else if(implicit) {
            // Union-find and the compact numbering are dead after partition.
            // The group vector slice has four doubles and two ints per column.
            int start=rows.col_begin[g];
            int *offset=reinterpret_cast<int*>(rows.vector_work+5*start+4*d)+d;
            sub={d,0,rows.parent+start,rows.index+start,
                 (!sparse_inverse || s->enabled==2)?offset:nullptr,nullptr,
                 (!sparse_inverse || s->enabled==2)?inverse_columns:inv};
        }
        for(int a=t;a<d;a+=Width){
            if(implicit)sub.slot[a]=-1;
            loss[a]=0.;basic[a]=q.caps[q.points+variable[col[a]]];basis[a]=q.rows()+col[a];
        }
        if(!implicit)
            for(int i=t;i<d*d;i+=Width)inv[(i/d)*pitch+i%d]=double(i/d==i%d);
        auto inverse_entry=[&](int a,int j) {
            if(implicit)return sub.read(a,j);
            else return inv[a*pitch+j];
        };
        __syncthreads();
        int iter=0,reconstruction_passes=0;
        // Each lane nominates one violated original row. Repeated pivots on these
        // rows preserve dual feasibility. Termination requires a full pricing pass.
        bool first_price = blocks > 1 && true;
        int pricing_epoch=0;
        bool refill=true;
        int cached=-1, cached_id=INT_MAX, count=0, columns[TERMS];
        double unit_cap=0.;
        if constexpr(SaveLoss)if(t<d)unit_cap=q.cap(variable[t]);
        double values[TERMS],rhs=0.,scale=0.;
        // The refill selects at most one nominee per lane. If the entire subset
        // fits, keep its immutable row in registers, including across refills.
        bool one_row=SaveLoss && m<=Width, eligible=true;
        auto load_row=[&](int row) {
            count=rows.count[row];rhs=rows.rhs[row];scale=rows.scale[row];
#pragma unroll
            for(int h=0;h<TERMS;++h)if(h<count){int k=h*rows.pitch+row;
                columns[h]=rows.cols[k];values[h]=rows.values[k];}
        };
        if(one_row && t<m){cached=t;cached_id=rows.raw[t];load_row(t);}
        const int pivot_limit=max(1024,2*d);
        for(;iter<pivot_limit;){
            Candidate pick={1.e-10,INT_MAX,-1};
            if(refill && !one_row){
                if (first_price) {
                    pick = merge_price(w->pricing, rows, pick, g, s->groups, blocks, 0);
                    first_price = false;
                } else if (blocks > 1) {
                    pick = cooperative_price(w->pricing, rows, g, s->groups, loss, blocks, ++pricing_epoch);
                } else for(int i=t;i<m;i+=Width){
                    int row=order[i];double v=rows.rhs[row];
                    for(int h=0;h<rows.count[row];++h){int k=h*rows.pitch+row;v-=rows.values[k]*loss[rows.cols[k]];}
                    v*=rows.scale[row];
                    if(v>1e-10)pick=choose<false>(pick,{v,rows.raw[row],row});
                }
                cached=pick.owner;cached_id=pick.id;
                if(cached>=0)load_row(cached);
            }else if(cached>=0 && (eligible || refill)){
                double v=rhs;
#pragma unroll
                for(int h=0;h<TERMS;++h)if(h<count)v-=values[h]*loss[columns[h]];
                v*=scale;
                if(one_row && refill)eligible=v>1.e-10;
                if(v>1.e-10)pick={v,cached_id,cached};
            }
            for(int a=t;a<d;a+=Width){
                int j=SaveLoss?a:col[a];double lo=-loss[a],hi=loss[a]-(SaveLoss?unit_cap:q.cap(variable[j]));
                if(lo>box_pricing_tol)pick=choose<false>(pick,{lo,q.rows()+j,-1-a});
                if(hi>box_pricing_tol)pick=choose<false>(pick,{hi,q.rows()+n+j,-1-a});
            }
            pick=group_best<false>(pick,nominees);
            if constexpr(SaveLoss) {
                if(cached>=0 && cached==pick.owner) {
                    chosen_count=count;chosen_scale=scale;
#pragma unroll
                    for(int h=0;h<TERMS;h++)if(h<count){chosen_cols[h]=columns[h];chosen_values[h]=values[h];}
                }
            }
            __syncthreads();
            if(pick.id==INT_MAX){if(refill)break;refill=true;continue;}
            refill=false;++iter;
            const bool list_support=sparse_inverse && !SaveLoss && implicit && d>1024;
            Candidate leave={1e300,INT_MAX,-1};
            int peak_word=0;
            for(int a=t;a<d;a+=Width){
                int i=pick.owner;
                double v=0.;
                if(i<0)v=(pick.id>=q.rows()+n?-1.:1.)*inverse_entry(a,-1-i);
                else if constexpr(SaveLoss) {
                    for(int h=0;h<chosen_count;h++)v+=inverse_entry(a,chosen_cols[h])*chosen_values[h];
                    v*=chosen_scale;
                } else{
                    for(int h=0;h<rows.count[i];++h){int k=h*rows.pitch+i;v+=inverse_entry(a,rows.cols[k])*rows.values[k];}
                    v*=rows.scale[i];
                }
                dir[a]=v;
                if(list_support)peak_word=max(peak_word,__double2hiint(fabs(v)));
                if(v>1e-10)leave=choose<true>(leave,{fmax(0.,basic[a])/v,basis[a],a});
            }
            if(list_support){
                peak_word=__reduce_max_sync(~0u,peak_word);
                if(t%32==0)support[t/32]=peak_word;
            }
            leave=group_best<true>(leave,nominees);
            if(list_support && leave.id!=INT_MAX){
                for(int k=0;k<Width/32;k++)peak_word=max(peak_word,support[k]);
                // Eight FP64 epsilons only triggers verification. A true small
                // pivot not certified as zero remains eligible.
                if(dir[leave.owner]<=0x1p-49*__hiloint2double(peak_word+1,0)){
                    clear_structural_zeros(q,rows,map,col,basis,n,d,pick.owner,dir,pivot);
                    Candidate checked={1e300,INT_MAX,-1};
                    for(int a=t;a<d;a+=Width)if(dir[a]>1e-10)
                        checked=choose<true>(checked,{fmax(0.,basic[a])/dir[a],basis[a],a});
                    leave=group_best<true>(checked,nominees);
                }
            }
            if(list_support && !t)support_count=0;
            __syncthreads();
            // Verify a nearly zero violation if its ratio would amplify it into
            // a significant dual objective change. Neither pricing tolerance changes.
            constexpr double verification_scale=0x1p-26; // sqrt(FP64 epsilon)
            bool verify_pick=list_support && reconstruction_passes<2 &&
                pick.value<=verification_scale && pick.value*leave.value>verification_scale;
            if(leave.id==INT_MAX || verify_pick){
                if(reconstruction_passes<(list_support?2:1)){
                    bool refine=reconstruction_passes!=0;
                    // Recompute alpha from the original basis RHS, avoiding
                    // cancellation between nearly equal incremental losses.
                    for(int a=t;a<d;a+=Width){
                        int id=basis[a];
                        double b=0.;
                        if(id>=q.rows()){
                            int j=(id-q.rows())%n;
                            if(refine){
                                double current_loss=loss[spatial_local_column(col,d,j)];
                                b=id<q.rows()+n?current_loss:q.cap(variable[j])-current_loss;
                            }else if(id<q.rows()+n)b=q.cap(variable[j]);
                        }else{
                            NativeRow row(q,id);
                            b=row.bound;
                            double scale=0.;
                            for(int h=0;h<row.len;++h){
                                int j;double v=row.term(q,h,j);
                                if(!v)continue;
                                if(map[j]<0)b=fma(-v,q.cap(j),b);
                                else {
                                    scale=fmax(scale,fabs(v));
                                    if(refine)b=fma(-v,q.cap(j)-loss[spatial_local_column(col,d,map[j])],b);
                                }
                            }
                            b/=scale;
                        }
                        dir[a]=b;
                    }
                    __syncthreads();
                    for(int j=t;j<d;j+=Width){
                        double v=0.;
                        for(int a=0;a<d;++a)v=fma(inverse_entry(a,j),dir[a],v);
                        // On the second pass v corrects position using B^{-1}(b-Bx).
                        loss[j]=refine?loss[j]-v:q.cap(variable[col[j]])-v;
                    }
                    __syncthreads();
                    ++reconstruction_passes;refill=true;eligible=true;--iter;
                    continue;
                }
                if(!t)atomicCAS(&s->failed,0,2);
                break;
            }
            reconstruction_passes=0;
            int l=leave.owner;double denom=dir[l],step=SaveLoss && basic[l]>0.?leave.value:basic[l]/denom;
            if(implicit) {
                bool fresh=sub.slot[l]<0;
                if(!SaveLoss && fresh && (!sparse_inverse || sub.offset)) {
                    if(!t)sub.offset[used]=atomicAdd(&s->inverse_used,d);
                    __syncthreads();
                    if(size_t(sub.offset[used])+d>inverse_capacity){
                        if(!t)atomicCAS(&s->failed,0,1);
                        break;
                    }
                }
                if(list_support){
                    int lane=t%32;
                    for(int j=t;j-lane<d;j+=Width){
                        bool live=j<d && dir[j]!=0.;
                        unsigned mask=__ballot_sync(~0u,live);
                        int start=0;
                        if(!lane && mask)start=atomicAdd(&support_count,__popc(mask));
                        start=__shfl_sync(~0u,start,0)+__popc(mask&((1u<<lane)-1));
                        if(live && start<support_capacity)support[start]=j;
                    }
                }
                if(sparse_inverse && !SaveLoss && d>1024){
                    // Unmaterialized columns are identity columns. Visit stored columns
                    // in allocation order and publish the row in logical column order.
                    for(int j=t;j<d;j+=Width)
                        pivot[j]=fresh && j==l ? 1./denom : 0.;
                    __syncthreads();
                    for(int k=t;k<used;k+=Width)
                        pivot[sub.original[k]]=sub.stored(l,k)/denom;
                }else{
                    for(int j=t;j<d;j+=Width)
                        pivot[j]=sub.slot[j]>=0 || j==l ? sub.read(l,j)/denom : 0.;
                }
                __syncthreads();
                if constexpr(!SaveLoss && sparse_inverse){
                    if(!local && used<=pivot_capacity){
                        if(!t)changed_count=0;
                        __syncthreads();
                        int lane=t%32;
                        for(int k=t;k-lane<used;k+=Width){
                            bool live=k<used && pivot[sub.original[k]]!=0.;
                            unsigned mask=__ballot_sync(~0u,live);
                            int begin=0;
                            if(!lane && mask)begin=atomicAdd(&changed_count,__popc(mask));
                            begin=__shfl_sync(~0u,begin,0)+__popc(mask&((1u<<lane)-1));
                            if(live)changed_columns[begin]=k;
                        }
                        __syncthreads();
#ifdef VERTEX_PIVOT_TEAM
                        int affected=list_support && support_count<=support_capacity && support_count*4<d ? support_count : d;
                        if(team_enabled && changed_count*affected+int(fresh)*d>=w->team.minimum_work){
                            auto &job=w->team;
                            double *direction=rows.vector_work+5*rows.col_begin[g]+2*d;
                            double *pivot_copy=rows.vector_work+5*rows.col_begin[g]+3*d;
                            for(int a=t;a<d;a+=Width) {
                                if(direction!=dir)direction[a]=dir[a];
                                if(pivot_copy!=pivot)pivot_copy[a]=pivot[a];
                            }
                            for(int k=t;k<changed_count;k+=Width)job.columns[k]=changed_columns[k];
                            if(affected!=d)for(int k=t;k<affected;k+=Width)job.support[k]=support[k];
                            if(!t){
                                job.count=changed_count;job.dimension=d;job.leaving=l;job.used=used;
                                job.support_size=affected;job.fresh=fresh;job.inverse=sub.overflow;
                                job.offsets=sub.offset;job.original=sub.original;
                                job.direction=direction;job.pivot=pivot_copy;
                            }
                            __syncthreads();
                            if(!t)PivotFlag(job.epoch).fetch_add(1,cuda::memory_order_release);
                            apply_pivot_part(job,0);
                            if(!t){
                                int epoch=PivotFlag(job.epoch).load(cuda::memory_order_relaxed);
                                for(int h=1;h<job.blocks;h++)
                                    while(PivotFlag(job.completed[h]).load(cuda::memory_order_acquire)!=epoch){}
                            }
                            __syncthreads();
                        }else {
#endif
                        for(int z=t/32;z<changed_count+int(fresh);z+=Width/32){
                            bool added=z==changed_count;
                            int k=added?used:changed_columns[z];
                            int j=added?l:sub.original[k];
                            double v=pivot[j];
                            if(list_support && !added && support_count<=support_capacity && support_count*4<d){
                                for(int i=t%32;i<support_count;i+=32){
                                    int a=support[i];
                                    double prior=sub.stored(a,k);
                                    sub.stored(a,k)=a==l?v:prior-dir[a]*v;
                                }
                            }else for(int a=t%32;a<d;a+=32){
                                if(added || dir[a]!=0. || a==l){
                                    double prior=added ? double(a==j) : sub.stored(a,k);
                                    sub.stored(a,k)=a==l?v:prior-dir[a]*v;
                                }
                            }
                        }
                        // Each unchanged column still has its pivot entry written.
                        for(int k=t;k<used;k+=Width){
                            int j=sub.original[k];
                            if(pivot[j]==0.)sub.stored(l,k)=pivot[j];
                        }
#ifdef VERTEX_PIVOT_TEAM
                        }
#endif
                    }else{
                for(int k=t/32;k<used+int(fresh);k+=Width/32) {
                    bool added=k==used;
                    int j=added?l:sub.original[k];
                    double v=pivot[j];
                    if(!added && v==0.) {
                        // A zero pivot-row entry leaves the entire materialized
                        // column unchanged except for its assigned pivot position.
                        if(t%32==0)sub.stored(l,k)=v;
                        continue;
                    }
                    if(list_support && !added && support_count<=support_capacity && support_count*4<d){
                        for(int z=t%32;z<support_count;z+=32){
                            int a=support[z];
                            double prior=sub.stored(a,k);
                            sub.stored(a,k)=a==l?v:prior-dir[a]*v;
                        }
                        continue;
                    }
                    for(int a=t%32;a<d;a+=32) {
                        if(added || dir[a]!=0. || a==l) {
                            double prior=added ? double(a==j) : sub.stored(a,k);
                            sub.stored(a,k)=a==l?v:prior-dir[a]*v;
                        }
                    }
                }
                    }
                }else{
                for(int k=t/32;k<used+int(fresh);k+=Width/32) {
                    bool added=k==used;
                    int j=added?l:sub.original[k];
                    double v=pivot[j];
                    if(!added && v==0.) {
                        // A zero pivot-row entry leaves the entire materialized
                        // column unchanged except for its assigned pivot position.
                        if(t%32==0)sub.stored(l,k)=v;
                        continue;
                    }
                    if(list_support && !added && support_count<=support_capacity && support_count*4<d){
                        for(int z=t%32;z<support_count;z+=32){
                            int a=support[z];
                            double prior=sub.stored(a,k);
                            sub.stored(a,k)=a==l?v:prior-dir[a]*v;
                        }
                        continue;
                    }
                    for(int a=t%32;a<d;a+=32) {
                        if(added || dir[a]!=0. || a==l) {
                            double prior=added ? double(a==j) : sub.stored(a,k);
                            sub.stored(a,k)=a==l?v:prior-dir[a]*v;
                        }
                    }
                }
                }
                if(fresh) {
                    if(!t){sub.slot[l]=used;sub.original[used]=l;}
                    ++used;
                }
            } else {
                for(int j=t;j<d;j+=Width)pivot[j]=inv[l*pitch+j]/denom;
                __syncthreads();
                // Short, shared-memory inverse rows can be updated concurrently.
                // Keep a full warp on each long row in global memory.
                int lanes = local ? 4 : 32;
                for(int a=t/lanes;a<d;a+=Width/lanes)if(dir[a]!=0. || a==l){
                    for(int j=t%lanes;j<d;j+=lanes)inv[a*pitch+j]=a==l?pivot[j]:inv[a*pitch+j]-dir[a]*pivot[j];
                }
            }
            for(int a=t;a<d;a+=Width){
                basic[a]=a==l?step:basic[a]-step*dir[a];
                if(a==l)basis[a]=pick.id;
                loss[a]+=pick.value*pivot[a];
            }
            __syncthreads();
        }
        if(!t){
            if (blocks > 1) PriceFlag(w->pricing.request[g]).store(-1, cuda::memory_order_release);
            atomicAdd(&s->steps,iter);
            if(iter==pivot_limit)atomicCAS(&s->failed,0,3);
        }
        for(int a=t;a<d;a+=Width){
            double cap=q.cap(variable[col[a]]),v=cap-loss[a];
            if(!isfinite(v)||v< -box_publish_tol||v>cap+box_publish_tol)atomicCAS(&s->failed,0,5);
            x[variable[col[a]]]=float(fmax(0.,fmin(cap,v)));
            // The one-group subset has finished its pivots. Its inverse storage
            // can hold the FP64 losses until every omitted row has been checked.
            if constexpr(SaveLoss)rows.inverse[a]=loss[a];
        }
        __syncthreads();
    }
}

// For a small compact LP, test the first dual-simplex pivot before building the
// component tables. The single-row relaxation bounds the full optimum. Its
// solution is optimal for the full LP if it satisfies every remaining row.
__device__ bool spatial_first_pivot(Input q, Work *w, const int *map, float *x,
                                    const unsigned *masks) {
    q.resolve();
    int row=blockIdx.x*Width+threadIdx.x, lane=threadIdx.x%32;
    if (q.contacts || q.rows()>gridDim.x*Width || !w->n || w->status) return false;
    bool live=row<q.rows() && (masks[row/32] & (1u<<lane));
    double rhs=0., scale=0.;
    if(live) {
        rhs=-q.bound[row];
        for(int k=0;k<q.stride;++k) {
            int j=9+q.spatial_column(row,k); double a=q.soft[k*q.rows()+row];
            rhs+=a*q.cap(j);
            if(map[j]>=0)scale=fmax(scale,fabs(a));
        }
    }
    scale=scale?1./scale:0.;
    double violation=rhs*scale;
    Candidate best=violation>1.e-10?Candidate{violation,row,row}:Candidate{-1.,INT_MAX,-1};
    __shared__ Candidate scratch[Width/32];
    best=group_best<false>(best,scratch);
    __syncthreads();
    if(!threadIdx.x){w->best[0][blockIdx.x]=best.value; w->candidate[0][blockIdx.x]=best.id;}
    auto grid=cg::this_grid();
    grid.sync();
    if(!row){
        Candidate first={-1.,INT_MAX,-1};
        for(int b=0;b<Groups;++b)
            first=choose<false>(first,{w->best[0][b],w->candidate[0][b],0});
        int column=-1; double loss=0.;
        if(first.id!=INT_MAX){
            double mag=0.;
            for(int k=0;k<q.stride;++k) {
                int at=k*q.rows()+first.id,j=9+q.spatial_column(first.id,k);
                if(map[j]>=0)mag=fmax(mag,fabs(q.soft[at]));
            }
            double inv=1./mag;
            Candidate leave={1e300,INT_MAX,-1};
            for(int k=0;k<q.stride;++k) {
                int at=k*q.rows()+first.id, j=9+q.spatial_column(first.id,k);
                double v=q.soft[at]*inv;
                if(map[j]>=0 && v>1.e-10)
                    leave=choose<true>(leave,{q.caps[q.points+j]/v,j,k});
            }
            column=leave.id;
            if(column!=INT_MAX){
                double pivot=1./(q.soft[leave.owner*q.rows()+first.id]*inv);
                loss=first.value*pivot;
                if(!isfinite(loss) || loss<0. || loss>q.cap(column))column=INT_MAX;
            }
        }
        w->candidate[1][0]=column;w->best[1][0]=loss;
    }
    grid.sync();
    int column=w->candidate[1][0];double loss=w->best[1][0];
    if(column==INT_MAX)return false;
    if(column>=0 && live){
        double a=0.;
        for(int k=0;k<q.stride;++k){
            int at=k*q.rows()+row;
            if(9+q.spatial_column(row,k)==column)a+=q.soft[at];
        }
        violation=(rhs-a*loss)*scale;
    }
    int failed=__syncthreads_or(!isfinite(violation)||violation>1.e-10);
    if(!threadIdx.x)w->candidate[0][blockIdx.x]=failed;
    grid.sync();
    if(__any_sync(~0u,lane<Groups && w->candidate[0][lane]))return false;
    if(!row){
        if(column>=0)x[column]=float(q.cap(column)-loss);
        w->steps=column>=0;w->stop=1;
    }
    return true;
}

__global__ void solve_spatial_groups(Input q, Work *w, int *map, float *x, Compact c,
                                     unsigned *masks, double *backing) {
    if(w->stop)return;
#ifdef VERTEX_PIVOT_TEAM
    if (!blockIdx.x && !threadIdx.x && w->team.blocks==0) {
        w->team.blocks=4;
        w->team.minimum_work=1;
    }
#endif
    if (!blockIdx.x) scan_masks(q,w,masks,c,map);
    auto grid=cg::this_grid();
    grid.sync();
    if(spatial_first_pivot(q,w,map,x,masks))return;
    q.resolve();
    double *external=SpatialRows::fits(w->n,*c.kept)?nullptr:SpatialRows::spill_table(q,w->n,*c.kept);
    partition_spatial(q,w,map,c,masks,backing,external);
    grid.sync();
    auto *s=reinterpret_cast<SpatialGroups*>(backing);
    if (!s->enabled) {
        if (w->n>N && !blockIdx.x && !threadIdx.x) {
            if (!*c.kept) w->stop=1;
            else w->status=1;
        }
        return;
    }
#ifdef VERTEX_PIVOT_TEAM
    const int blocks=w->team.blocks;
    if(blocks>=2 && blocks<=8 && s->groups+blocks-1<=gridDim.x){
        SpatialRows rows(backing,w->n,*c.kept,external);
        if(!blockIdx.x && !threadIdx.x){
            int largest=0;
            for(int g=1;g<s->groups;g++)if(rows.widths[g]>rows.widths[largest])largest=g;
            w->team.epoch=0;
            for(int h=1;h<blocks;h++)w->team.completed[h]=0;
            w->team.leader=largest;
        }
        grid.sync();
    }
    bool participate=blocks>=2 && blocks<=8 && s->groups+blocks-1<=gridDim.x && w->n>N;
    if(participate){
        SpatialRows rows(backing,w->n,*c.kept,external);
        participate=rows.widths[w->team.leader]>1024;
    }
    int rank=int(blockIdx.x)-int(gridDim.x)+blocks;
    if(participate && rank>0)serve_pivot_team(w->team,rank);
    else
#endif
    {
        component_simplex(q,w,map,x,c,backing,external);
#ifdef VERTEX_PIVOT_TEAM
        if(participate && blockIdx.x==w->team.leader && !threadIdx.x)
            PivotFlag(w->team.epoch).store(-1,cuda::memory_order_release);
#endif
    }
    grid.sync();
    if (!blockIdx.x && !threadIdx.x) {
        if (!s->failed) {
            w->steps=s->steps;
            w->stop=1;
        } else if (w->n>N) w->status=s->failed?s->failed:3;
    }
}

// Pack the selected rows in their original order as one small LP. Closure has
// assigned contiguous columns; neither component sorting nor a second map is needed.
__device__ bool pack_subset(Input q,Work *w,const int *map,Compact c,const unsigned *masks,double *backing) {
    int n=w->n,m=*c.kept,t=blockIdx.x*Width+threadIdx.x,stride=gridDim.x*Width;
    if(!n)return true;
    if(n>Width || !SpatialRows::fits(n,m))return false;
    SpatialRows r(backing,n,m);
    if(size_t(n)*n>size_t(r.values-r.inverse))return false;
    auto s=reinterpret_cast<SpatialGroups*>(backing);
    if(!t){
        s->groups=s->enabled=1;s->failed=s->steps=0;
        r.col_begin[0]=r.row_begin[0]=r.inverse_begin[0]=0;
        r.widths[0]=n;r.counts[0]=m;
    }
    for(int j=t;j<n;j+=stride)r.columns[j]=j;
    for(int raw=t;raw<q.rows();raw+=stride){
        unsigned bits=masks[raw/32],bit=1u<<(raw%32);
        if(!(bits&bit))continue;
        int i=c.warp_offset[raw/32]+__popc(bits&(bit-1));
        r.raw[i]=raw;r.order[i]=i;
        decode_to(q,raw,map,ComponentSink{r,i},r.count[i],r.rhs[i],r.scale[i]);
    }
    return true;
}

// The maximum of a row subset bounds the full LP from above. Check all original
// rows on the published FP32 candidate and add missed rows for one more solve.
__device__ void spatial_subset(Input q, Work *w, int *map, float *x, Compact c,
                                   unsigned *masks, double *backing, double tolerance) {
    q.resolve();
    int t=blockIdx.x*Width+threadIdx.x, stride=gridDim.x*Width, lane=t%32;
    if(!q.owner_bases || q.contacts || q.rows()>2*stride)return;
    auto grid=cg::this_grid();
    auto s=reinterpret_cast<SpatialGroups*>(backing);
    for(int pass=0;pass<2;++pass){
        for(int raw=t;raw<((q.rows()+31)/32)*32;raw+=stride){
            bool keep=false;
            if(raw<q.rows()){
                NativeRow row(q,raw);
                if(!pass){
                    double v=-row.bound,scale=0.;
                    for(int h=0;h<row.len;++h){
                        int j;double a=row.term(q,h,j);
                        v+=a;scale=fmax(scale,fabs(a));
                    }
                    keep=v>1.e-10*scale;
                }else keep=masks[raw/32]&(1u<<lane);
                if(keep)for(int h=0;h<row.len;++h){
                    int j;if(row.term(q,h,j)>0.)atomicOr(map+j,2);
                }
            }
            unsigned bits=__ballot_sync(~0u,keep);
            if(!pass && !lane)masks[raw/32]=bits;
        }
        grid.sync();
        number_relaxed_columns(q,w,map,x);
        grid.sync();
        if(!blockIdx.x)scan_masks(q,w,masks,c,map);
        grid.sync();
        if(!pack_subset(q,w,map,c,masks,backing))break;
        grid.sync();
        if(w->n)component_simplex<true>(q,w,map,x,c,backing);
        grid.sync();
        if(w->n && (s->failed || s->steps>=1024))break;
        bool failed=false;
        SpatialRows subset(backing,w->n,*c.kept);
        for(int raw=t;raw<((q.rows()+31)/32)*32;raw+=stride){
            bool violated=false;
            if(raw<q.rows()){
                NativeRow row(q,raw);
                bool omitted=!(masks[raw/32]&(1u<<lane));
                double published=-row.bound, upper=-row.bound, change=0., scale=0.;
                for(int h=0;h<row.len;++h){
                    int j;double a=row.term(q,h,j);
                    if(a==0.)continue;
                    published+=a*x[j];
                    if(omitted) {
                        upper+=a;scale=fmax(scale,fabs(a));
                        int active=map[j];
                        if(active>=0)change+=a*subset.inverse[active];
                    }
                }
                violated=!isfinite(published) || published>tolerance ||
                         (omitted && upper-change>1.e-10*scale);
            }
            unsigned missing=__ballot_sync(~0u,violated);
            if(missing){
                failed=true;
                if(!lane)masks[raw/32]|=missing;
            }
        }
        int bad=__syncthreads_or(failed);
        if(!threadIdx.x)w->candidate[0][blockIdx.x]=bad;
        grid.sync();
        if(!__any_sync(~0u,lane<Groups && w->candidate[0][lane])){
            if(!t){w->steps=w->n?s->steps:0;w->stop=2;}
            return;
        }
        if(!pass) {
            for(int j=t;j<q.points+9;j+=stride)map[j]=0;
            grid.sync();
        }
    }
    // The full path enumerates w->n again. Keep this header stable while
    // other CTAs may still be checking the subset capacity before their exit.
    for(int j=t;j<q.points+9;j+=stride)map[j]=0;
}

__global__ void try_spatial_subset(Input q,Work *w,int *map,float *x,Compact c,unsigned *masks,double *backing,double tolerance) {
    spatial_subset(q,w,map,x,c,masks,backing,tolerance);
}
