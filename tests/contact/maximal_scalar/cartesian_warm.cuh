// Product-form updates to the transpose inverse of the assembled point basis.
// Rigid bound rows can have dense inverse rows through the point Jacobians.
constexpr int warm_limit=32, warm_pool=256;
struct WarmState {
    double x[N], dual[N], scale[N], reduced[N];
#ifdef VERTEX_WARM_RESIDENT
    int leaving[warm_limit];
#else
    double projection[warm_limit];
#endif
    int basis[N], count, pool[warm_pool], bad;
    double gap, rigid_sign[2], rigid_cap[2];
    Candidate group[RepairBlocks];
};

__device__ Row warm_row(Input q,int id,const WarmState *s){
    if(id<q.rows())return load(q,id);
    int index=id-q.rows(), j=index%q.points;
    Row row;
    row.add(j+9,index<q.points?1.:-1.);
    row.bound=index<q.points?(j>=q.points-2?s->rigid_cap[j-q.points+2]:q.caps[j]):0.;
    return row;
}

__device__ double start_entry(const LocalBasis *points,const WarmState *s,int soft,int j,int k){
    if(j<soft)
        return j/3==k/3 ? points[j/3].inverse[j%3][k%3]:0.;
    if(k>=soft)return j==k?s->rigid_sign[j-soft]:0.;
    const auto &p=points[k/3];
    double a=0.;
    for(int h=0;h<3;++h)if(p.body[h]==j-soft)a+=p.body_column[h]*p.inverse[h][k%3];
    return -s->rigid_sign[j-soft]*a;
}

template<bool Min>
__device__ Candidate warm_choose(Candidate a,WarmState *s,int work_items){
#ifdef VERTEX_WARM_RESIDENT
    const int blocks=min(int(gridDim.x),(work_items+Width-1)/Width);
#else
    const int blocks=Groups;
#endif
    auto grid=cg::this_grid();
    __shared__ Candidate warps[Width/32];
    if(blockIdx.x<blocks){
        a=warp_best<Min>(a);
        if(threadIdx.x%32==0)warps[threadIdx.x/32]=a;
        __syncthreads();
        if(threadIdx.x<32){
            Candidate empty={Min?1.e300:1.e-10,INT_MAX,-1};
            a=warp_best<Min>(threadIdx.x<Width/32?warps[threadIdx.x]:empty);
            if(!threadIdx.x)s->group[blockIdx.x]=a;
        }
    }
    grid.sync();
    int lane=threadIdx.x%32;
    Candidate empty={Min?1.e300:1.e-10,INT_MAX,-1};
    a=empty;
    for(int i=lane;i<blocks;i+=32)a=choose<Min>(a,s->group[i]);
    return warp_best<Min>(a);
}

__device__ bool repair_point_basis(Input q,Work *w,double *backing,float *out,double tol,int corner){
    q.resolve();
    const int n=q.points, soft=n-2, tid=blockIdx.x*Width+threadIdx.x, stride=gridDim.x*Width;
    if(warm_id_bytes(q)+point_header_bytes(q)+sizeof(WarmState)+2ull*warm_limit*n*sizeof(double)>cartesian_exchange_bytes(n))return false;
    auto grid=cg::this_grid();
    auto lp=block_lp(backing);
    auto points=reinterpret_cast<const LocalBasis*>(lp+1)+(corner%saved_corners)*q.soft_points;
    auto s=reinterpret_cast<WarmState*>(point_rows(q,backing));
    double *eta=reinterpret_cast<double*>(s+1), *pivot=eta+warm_limit*n;
    if(!tid){s->bad=0;s->count=0;s->gap=0.;w->warm_result=-1;}
    grid.sync();
#ifdef VERTEX_REPAIR_FORCE_COLD
    return false;
#endif
    for(int j=tid;j<n;j+=stride){
        if(j<soft){
            const auto &p=points[j/3];int h=j%3;
            s->x[j]=p.initial[h];s->dual[j]=p.multiplier[h];
            s->basis[j]=p.row[h];s->scale[j]=p.scale[h];
        }else{
            double g=q.weight[j];
            for(int v=0;v<q.soft_points;++v)g+=lp->slope[corner][v][j-soft];
            double sign=-1.;
#ifdef VERTEX_WARM_REBASE
            if(g>0.)sign=1.;
#endif
#ifdef VERTEX_WARM_REBASE
            s->rigid_cap[j-soft]=__longlong_as_double(lp->upper[j-soft]);
#else
            s->rigid_cap[j-soft]=q.caps[j];
#endif
            s->rigid_sign[j-soft]=sign;
            s->x[j]=sign>0?s->rigid_cap[j-soft]:0.;s->dual[j]=sign*g;
            s->basis[j]=q.rows()+(sign>0?0:n)+j;s->scale[j]=1.;
        }
        if(!(s->dual[j]>=-1.e-10) || !isfinite(s->dual[j]))atomicExch(&s->bad,1);
    }
    grid.sync();
    if(s->bad)return false;
#ifdef VERTEX_WARM_REBASE
    for(int k=tid;k<soft;k+=stride){
        const auto &p=points[k/3];
        for(int h=0;h<3;++h)s->x[k]-=p.inverse[h][k%3]*p.body_column[h]*(s->x[soft+p.body[h]]-body_corner(lp,corner,p.body[h]));
    }
    grid.sync();
#endif
    const int *all_ids=nullptr;
    int row_count=q.rows();
#ifdef VERTEX_WARM_REBASE
    if(!q.mixed && lp->potentially_active<=warm_id_bytes(q)/sizeof(int)){
        all_ids=warm_row_ids(q,backing);
        row_count=lp->potentially_active;
    }
#endif
    bool full=true;
    for(int step=0;;){
        if(full){
            if(!tid)s->count=0;
            grid.sync();
        }
        Candidate best={1.e-10,INT_MAX,-1};
        int m=full?row_count:min(s->count,warm_pool);
#ifdef VERTEX_WARM_RESIDENT
        // Both bounds share one coordinate and at most one can be violated.
        for(int j=tid;j<n;j+=stride){
            double x=s->x[j], upper=j<soft?q.caps[j]:s->rigid_cap[j-soft];
            if(x-upper>box_pricing_tol)best=choose<false>(best,{x-upper,q.rows()+j,-1});
            if(-x>box_pricing_tol)best=choose<false>(best,{-x,q.rows()+n+j,-1});
        }
        const int priced=m;
#else
        const int priced=m+2*n;
#endif
        for(int i=tid;i<priced;i+=stride){
            int id=i<m?(full?(all_ids?all_ids[i]:i):s->pool[i]):q.rows()+i-m;
            Row r=warm_row(q,id,s);double d=-r.bound,scale=0.;
            for(int h=0;h<r.size;++h){
                d+=r.val[h]*s->x[r.col[h]-9];
                scale=fmax(scale,fabs(r.val[h]));
            }
            if(!scale)continue;
            d/=scale;
            if(d>(id<q.rows()?1.e-10:box_pricing_tol)){
                best=choose<false>(best,{d,id,-1});
                if(full && i<m){
                    int pos=atomicAdd(&s->count,1);
                    if(pos<warm_pool)s->pool[pos]=id;
                }
            }
        }
        best=warm_choose<false>(best,s,max(n,priced));
        if(best.id==INT_MAX){
            if(full)break;
            full=true;
            continue;
        }
        if(step==warm_limit)return false;
        Candidate leave={1.e300,INT_MAX,-1};
        double scale=0.;
#ifdef VERTEX_WARM_RESIDENT
        __shared__ double projection[warm_limit];
        if(blockIdx.x*Width<n){
#else
        double *projection=s->projection;
        {
#endif
            Row row=warm_row(q,best.id,s);
            for(int h=0;h<row.size;++h)scale=fmax(scale,fabs(row.val[h]));
#ifdef VERTEX_WARM_RESIDENT
            for(int i=threadIdx.x;i<step;i+=Width){
#else
            for(int i=tid;i<step;i+=stride){
#endif
                double d=0.;
                for(int h=0;h<row.size;++h)d+=pivot[i*n+row.col[h]-9]*(row.val[h]/scale);
                projection[i]=d;
            }
#ifdef VERTEX_WARM_RESIDENT
            __syncthreads();
#else
            grid.sync();
#endif
            for(int j=tid;j<n;j+=stride){
                double d=0.;
                for(int h=0;h<row.size;++h)d+=start_entry(points,s,soft,j,row.col[h]-9)*(row.val[h]/scale);
                for(int i=0;i<step;++i){
                    double factor=eta[i*n+j];
#ifdef VERTEX_WARM_RESIDENT
                    if(s->leaving[i]==j)factor-=1.;
#endif
                    d-=factor*projection[i];
                }
                eta[step*n+j]=d;
                if(d>1.e-10)leave=choose<true>(leave,{fmax(0.,s->dual[j])/d,s->basis[j],j});
            }
        }
        leave=warm_choose<true>(leave,s,n);
        if(leave.owner<0)return false;
        int l=leave.owner;
        double divisor=eta[step*n+l];
        for(int k=tid;k<n;k+=stride){
            double a=start_entry(points,s,soft,l,k);
            for(int i=0;i<step;++i){
                double factor=eta[i*n+l];
#ifdef VERTEX_WARM_RESIDENT
                if(s->leaving[i]==l)factor-=1.;
#endif
                a-=factor*pivot[i*n+k];
            }
            pivot[step*n+k]=a/divisor;
            s->x[k]-=best.value*(a/divisor);
            s->dual[k]=k==l?leave.value:s->dual[k]-leave.value*eta[step*n+k];
        }
#ifndef VERTEX_WARM_RESIDENT
        grid.sync();
#endif
        if(!tid){
#ifdef VERTEX_WARM_RESIDENT
            s->leaving[step]=l;
#else
            eta[step*n+l]-=1.;
#endif
            s->basis[l]=best.id;s->scale[l]=scale;
            w->warm_steps=step+1;
        }
        ++step;full=false;
        grid.sync();
    }
    // Explicit dual bound for the published FP32 solution. All original rows
    // are certified for the rounded endpoint, including rows outside the pricing pool.
    for(int j=tid;j<n;j+=stride){
        s->x[j]=float(fmin(double(q.caps[j]),fmax(0.,s->x[j])));
        s->reduced[j]=q.weight[j];
    }
    grid.sync();
    double gap=0.;
    for(int j=tid;j<n;j+=stride){
        double lambda=fmax(0.,s->dual[j])/s->scale[j];
        Row row=warm_row(q,s->basis[j],s);
        double slack=row.bound;
        for(int h=0;h<row.size;++h){
            int k=row.col[h]-9;
            atomicAdd(s->reduced+k,-lambda*row.val[h]);
            slack-=row.val[h]*s->x[k];
        }
        gap+=lambda*slack;
    }
    grid.sync();
    for(int j=tid;j<n;j+=stride)
        gap+=s->reduced[j]*((s->reduced[j]>0?q.caps[j]:0.)-s->x[j]);
    if(gap!=0.)atomicAdd(&s->gap,gap);
#ifdef VERTEX_WARM_RESIDENT
    const int certify_rows=row_count;
    const int *certify_ids=all_ids;
#else
    const int certify_rows=q.rows();
    const int *certify_ids=nullptr;
#endif
    for(int i=tid;i<certify_rows;i+=stride){
        Row row=load(q,certify_ids?certify_ids[i]:i);double d=-row.bound;
        for(int h=0;h<row.size;++h)d+=row.val[h]*s->x[row.col[h]-9];
        if(!(d<=tol))atomicExch(&s->bad,1);
    }
    grid.sync();
    if(s->bad || !isfinite(s->gap) || fabs(s->gap)>1.e-5)return false;
    for(int j=tid;j<n;j+=stride)out[j]=s->x[j];
    if(!tid)w->warm_result=1;
    return true;
}
