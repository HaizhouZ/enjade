// A local basis at fixed rigid fractions gives an affine dual upper bound on
// the full LP. Publish only after checking this bound and all omitted rows.
#ifdef VERTEX_CARTESIAN_DIRECT
constexpr bool try_point_solve=false;
#else
constexpr bool try_point_solve=true;
#endif
constexpr int BodyCorners=4;
#ifdef VERTEX_WARM_REBASE
constexpr int saved_corners=4;
#else
constexpr int saved_corners=1;
#endif
struct PointRow {
    float a[3], body_a;
    double bound;
    int body, raw;
};
struct BlockLP {
    int count[N/3], invalid[BodyCorners];
#ifdef VERTEX_WARM_REBASE
    double upper_objective[BodyCorners];
    int potentially_active;
#endif
    unsigned long long upper[2];
    double slope[BodyCorners][N/3][3], solution[BodyCorners][N];
};
static_assert(sizeof(BlockLP)<=65536);
__device__ BlockLP *block_lp(double *backing){return reinterpret_cast<BlockLP*>(backing);}
__device__ size_t point_header_bytes(Input q){
#ifdef VERTEX_POINT_WARM
    return sizeof(BlockLP)+saved_corners*q.soft_points*sizeof(LocalBasis);
#else
    return sizeof(BlockLP);
#endif
}
__device__ PointRow *point_rows(Input q,double *backing){
    return reinterpret_cast<PointRow*>(reinterpret_cast<char*>(backing)+point_header_bytes(q));
}
// Both uses share the exchange allocation. Keep row IDs above the point and
// inverse work areas; overflow restores pricing over the original row set.
__device__ size_t warm_id_bytes(Input q){
#ifdef VERTEX_WARM_REBASE
    return ((cartesian_exchange_bytes(q.points)-point_header_bytes(q))/16)&~size_t(7);
#else
    return 0;
#endif
}
__device__ int *warm_row_ids(Input q,double *backing){
    return reinterpret_cast<int*>(reinterpret_cast<char*>(backing)+cartesian_exchange_bytes(q.points)-warm_id_bytes(q));
}
__device__ int point_capacity(Input q) {
    return int((cartesian_exchange_bytes(q.points)-point_header_bytes(q)-warm_id_bytes(q))/sizeof(PointRow)/max(q.soft_points,1));
}
__device__ bool supports_blocks(Input q){return q.soft_points>0 && q.points==3*q.soft_points+2 && q.points<=N && point_header_bytes(q)<cartesian_exchange_bytes(q.points);}
__device__ double body_corner(const BlockLP *lp,int c,int body) {
    return (c&(1<<body))?0.:__longlong_as_double(lp->upper[body]);
}
__device__ bool needs_global(const Work *w) {
    return __any_sync(~0u,w->needs_solve[threadIdx.x%32]);
}
__device__ void partition_points(Input q, const Work *w,int *map,double *backing){
    if(!needs_global(w)||!supports_blocks(q))return;
    q.resolve();
    auto *lp=block_lp(backing);
    const int ns=q.soft_points, capacity=point_capacity(q);
    for(int index=blockIdx.x*blockDim.x+threadIdx.x;index<q.contacts;index+=blockDim.x*gridDim.x){
        int e=q.active[index];
        const int *pair=q.pairs+5*e;const float *c=q.coeff+8*e;
        int id[4];float val[4][3];double hi[4]{},lo[4]{};
        bool edge=pair[0]!=0;
        for(int h=0;h<4;++h){
            int v=pair[h+1];bool soft=v<ns;
            id[h]=soft?v:ns+q.owner[v];
            float sign=(edge?h<2:h==0)?-1.f:1.f;
            for(int k=0;k<3;++k){
                val[h][k]=soft?__fmul_ru(sign*q.normal[e*q.geometry_stride+k],q.delta[3*v+k]):(k==0?-c[4+h]:0.f);
                double d=double(val[h][k])*q.caps[soft?3*v+k:2*ns+id[h]];
                lo[h]=__dadd_rd(lo[h],fmin(0.,d));hi[h]=__dadd_ru(hi[h],fmax(0.,d));
                if(val[h][k]>0)atomicOr(map+9+(soft?3*v+k:2*ns+id[h]),1);
            }
        }
        for(int h=0;h<(edge?4:3);++h){
            int a=edge?h/2:0,b=edge?2+h%2:h+1;
            double budget=double(q.gamma)*c[h];
            if(__dadd_ru(hi[a],hi[b])<=budget)continue;
#ifdef VERTEX_WARM_REBASE
            int slot=atomicAdd(&lp->potentially_active,1);
            if(slot<warm_id_bytes(q)/sizeof(int))warm_row_ids(q,backing)[slot]=4*index+h;
#endif
            // Reuse the decoded primitive to seed globally implied box bounds.
            double room=budget;
            for(int h:{a,b})for(int k=0;k<3;++k){
                int j=id[h]<ns?3*id[h]+k:2*ns+id[h];
                room=__dsub_ru(room,fmin(0.,double(val[h][k])*q.caps[j]));
            }
            for(int h:{a,b})for(int k=0;k<3;++k){
                int j=id[h]<ns?3*id[h]+k:2*ns+id[h];double coeff=val[h][k];
                if(coeff>0 && room<coeff*q.caps[j]){
                    float cap=__double2float_ru(__ddiv_ru(fmax(0.,room),coeff));
                    atomicMin(reinterpret_cast<unsigned*>(q.presolved_caps+j),__float_as_uint(cap));
                }
            }
            if(!try_point_solve)continue;
            for(int side=0;side<2;++side){
                int r=side?a:b,s=side?b:a;
                if(id[r]<ns || id[r]==id[s])continue;
                if(val[r][0]>0){
                    double cap=__ddiv_ru(__dsub_ru(budget,lo[s]),double(val[r][0]));
                    atomicMin(lp->upper+id[r]-ns,static_cast<unsigned long long>(__double_as_longlong(fmax(0.,cap))));
                }
                if(id[s]>=ns)continue;
                int pos=atomicAdd(lp->count+id[s],1);
                if(pos<capacity){
                    PointRow &row=point_rows(q,backing)[id[s]*capacity+pos];
                    for(int k=0;k<3;++k)row.a[k]=val[s][k];
                    row.body_a=val[r][0];row.body=id[r]-ns;row.raw=4*e+h;row.bound=budget;
                }
            }
        }
    }
}

__device__ void solve_point(Input q,int corner,int v,double *backing){
    int lane=threadIdx.x%32;
    if(v>=q.soft_points)return;
    auto *lp=block_lp(backing);
    int nr=lp->count[v],capacity=point_capacity(q);
    if(nr>capacity){if(!lane)atomicExch(lp->invalid+corner,1);return;}
    const auto *rows=point_rows(q,backing)+capacity*v;
    double u[3], x[3], cost[3], inv[3][3]{}, beta[2];
    int active_mesh[3]={-1,-1,-1};double row_scale[3]{};
    int basis[3]={INT_MAX-6,INT_MAX-5,INT_MAX-4};
    for(int k=0;k<2;++k) beta[k]=body_corner(lp,corner,k);
    for(int k=0;k<3;++k) {u[k]=x[k]=q.caps[3*v+k];cost[k]=q.weight[3*v+k];inv[k][k]=1.;}
    bool done=false;
    for(int iter=0;iter<32;++iter){
        Candidate best={1.e-10,INT_MAX,-1};
        for(int r=lane;r<nr;r+=32){
            const auto &row=rows[r];
            double d=-row.bound+row.body_a*beta[row.body],scale=0.;
            for(int k=0;k<3;++k){d+=double(row.a[k])*x[k];scale=fmax(scale,fabs(double(row.a[k])));}
            if(d>0 && scale>0){
                double score=d/scale;
                if(score>1.e-10)best=choose<false>(best,{score,row.raw,r});
            }else if(d>0 && !scale)best={1.e300,row.raw,r};
        }
        if(lane<3){
            double lo=-x[lane],hi=x[lane]-u[lane];
            if(lo>box_pricing_tol)best=choose<false>(best,{lo,INT_MAX-3+lane,-4-lane});
            if(hi>box_pricing_tol)best=choose<false>(best,{hi,INT_MAX-6+lane,-1-lane});
        }
        best=warp_best<false>(best);
        if(best.id==INT_MAX){done=true;break;}
        double a[3]{},scale=1.;
        if(best.owner<0){
            int h=-1-best.owner;
            a[h%3]=h<3?1.:-1.;
        }else{
            const auto &row=rows[best.owner];
            scale=fmax(fabs(double(row.a[0])),fmax(fabs(double(row.a[1])),fabs(double(row.a[2]))));
            if(!scale)break;
            for(int k=0;k<3;++k)a[k]=row.a[k]/scale;
        }
        double dir[3]{},ratio=1.e300;int l=-1;
        for(int j=0;j<3;++j){
            for(int k=0;k<3;++k)dir[j]+=inv[j][k]*a[k];
            if(dir[j]>1.e-10){
                double t=fmax(0.,cost[j])/dir[j];
                if(t<ratio || (t==ratio && (l<0 || basis[j]<basis[l]))){l=j;ratio=t;}
            }
        }
        if(l<0)break;
        active_mesh[l]=best.owner;row_scale[l]=scale;
        double step=cost[l]/dir[l]; cost[l]=step; basis[l]=best.id;
        for(int k=0;k<3;++k){inv[l][k]/=dir[l];x[k]-=best.value*inv[l][k];}
        for(int j=0;j<3;++j)if(j!=l){
            cost[j]-=step*dir[j];
            for(int k=0;k<3;++k)inv[j][k]-=dir[j]*inv[l][k];
        }
    }
#ifdef VERTEX_POINT_WARM
    if((saved_corners==4 || corner==3) && !lane && done){
        auto &point=reinterpret_cast<LocalBasis*>(lp+1)[(corner%saved_corners)*q.soft_points+v];
        for(int j=0;j<3;++j){
            point.initial[j]=x[j];
            point.multiplier[j]=cost[j];
            for(int k=0;k<3;++k)point.inverse[j][k]=inv[j][k];
            if(active_mesh[j]>=0){
                const auto &row=rows[active_mesh[j]];
                point.row[j]=row.raw;
                point.scale[j]=row_scale[j];
                point.body[j]=row.body;
                point.body_column[j]=row.body_a/row_scale[j];
            }else{
                int bound=basis[j]-(INT_MAX-6);
                point.row[j]=q.rows()+(bound>=3?q.points:0)+3*v+bound%3;
                point.scale[j]=1.;
                point.body[j]=0;
                point.body_column[j]=0.;
            }
        }
    }
#endif
    // At an almost flat objective, prefer the full step if it also satisfies
    // the local half-spaces to the simplex pricing precision.
    if(done)for(int axis=0;axis<3;++axis){
        if(q.weight[3*v+axis]<=0 || q.weight[3*v+axis]>=1.e-10 || x[axis]>=u[axis]-1.e-8)continue;
        bool valid=true;
        for(int r=lane;r<nr;r+=32){
            const auto &row=rows[r];double d=row.body_a*beta[row.body]-row.bound, scale=fabs(double(row.body_a));
            for(int k=0;k<3;++k){d+=row.a[k]*(axis==k?u[k]:x[k]);scale=fmax(scale,fabs(double(row.a[k])));}
            valid &= d<=1.e-10*scale;
        }
        if(__all_sync(~0u,valid))x[axis]=u[axis];
    }
    if(!lane){
        double g[2]{},reduced[3],local_gap=0.;
        for(int k=0;k<3;++k)reduced[k]=q.weight[3*v+k];
        int reason=0;
        for(int k=0;k<3;++k){
            done &= isfinite(x[k]) && x[k]>=-box_publish_tol && x[k]<=u[k]+box_publish_tol && cost[k]>=-1.e-10;

            lp->solution[corner][3*v+k]=fmin(u[k],fmax(0.,x[k]));
            local_gap-=double(q.weight[3*v+k])*lp->solution[corner][3*v+k];
            if(active_mesh[k]>=0){
                const auto &row=rows[active_mesh[k]];
                double lambda=fmax(0.,cost[k])/row_scale[k];
                local_gap+=lambda*(row.bound-row.body_a*beta[row.body]);
                g[row.body]-=lambda*row.body_a;
                for(int h=0;h<3;++h)reduced[h]-=lambda*row.a[h];
            }
        }
        for(int k=0;k<2;++k)lp->slope[corner][v][k]=g[k];
        for(int k=0;k<3;++k)local_gap+=fmax(0.,reduced[k])*u[k];
        lp->slope[corner][v][2]=local_gap;
        if(!done)reason|=1;
        if(reason)atomicOr(lp->invalid+corner,reason);
    }
}
__device__ void dual_certificate(Input q,int corner,double *backing){
    int t=threadIdx.x;auto *lp=block_lp(backing);
    if(lp->invalid[corner])return;
    typedef cub::BlockReduce<double,Width> Reduce;
    __shared__ typename Reduce::TempStorage tmp;
    double gap=0.;
    for(int k=0;k<2;++k){
        double g=0.;for(int v=t;v<q.soft_points;v+=Width)g+=lp->slope[corner][v][k];
        double sum=Reduce(tmp).Sum(g);
        if(!t){
            sum+=q.weight[3*q.soft_points+k];double beta=body_corner(lp,corner,k);
            gap+=sum*((sum>0?__longlong_as_double(lp->upper[k]):0.)-beta);
            lp->solution[corner][3*q.soft_points+k]=beta;
        }
        __syncthreads();
    }
    double residual=0.;
    for(int v=t;v<q.soft_points;v+=Width)residual+=lp->slope[corner][v][2];
    double dual_gap=Reduce(tmp).Sum(residual);
#ifdef VERTEX_WARM_REBASE
    __syncthreads();
    double objective=0.;
    for(int j=t;j<q.points;j+=Width)objective+=q.weight[j]*lp->solution[corner][j];
    double total=Reduce(tmp).Sum(objective);
    if(!t)lp->upper_objective[corner]=total+gap+dual_gap;
#endif
    if(!t && !(gap+dual_gap<=1.e-8))lp->invalid[corner]=4;
}
__device__ void primal_certificate(Input q,int corner,double *backing,double tolerance){
    q.resolve(); auto *lp=block_lp(backing);
    int rejected=0;
    if(threadIdx.x%32==0)rejected=atomicAdd(lp->invalid+corner,0);
    if(__shfl_sync(~0u,rejected,0))return;
    const double *x=lp->solution[corner];bool bad=false;
    int count=q.rows();
    const int *ids=nullptr;
#ifdef VERTEX_WARM_RESIDENT
    // Rows whose outward-rounded maximum fits the budget hold for every
    // point in the original box, including its rounded FP32 endpoint.
    if(!q.mixed && lp->potentially_active<=warm_id_bytes(q)/sizeof(int)){
        count=lp->potentially_active;
        ids=warm_row_ids(q,backing);
    }
#endif
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=blockDim.x*gridDim.x){
        Row r=load(q,ids?ids[i]:i);double d=-r.bound,published=-r.bound,scale=0.;
        for(int k=0;k<r.size;++k){
            double a=x[r.col[k]-9];
            d+=r.val[k]*a;published+=r.val[k]*float(a);scale=fmax(scale,fabs(r.val[k]));
        }
        bad|=!(d<=1.e-9*fmax(1.e-20,scale) && published<=tolerance);
    }
    if(__any_sync(~0u,bad) && threadIdx.x%32==0)atomicOr(lp->invalid+corner,8);
}

__device__ bool accept_certificate(Input q,Work *w,double *backing,float *soft,int *kept){
    if(!supports_blocks(q))return false;
    auto *lp=block_lp(backing);int winner=-1;
    for(int c=0;c<BodyCorners && winner<0;++c)if(!lp->invalid[c])winner=c;
    if(!blockIdx.x && threadIdx.x<4)w->cert_reason[threadIdx.x]=lp->invalid[threadIdx.x];
    if(winner<0)return false;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<q.points;i+=blockDim.x*gridDim.x)soft[i]=float(lp->solution[winner][i]);
    if(!blockIdx.x && !threadIdx.x){*kept=0;w->tight=0;}
    return true;
}
