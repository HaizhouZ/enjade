// Same outward-rounded box bound as bounded admission, in physical coordinates.
__global__ void bounds(LP q,const double *old,double *next){
    if(!q.resolve())return;
    for(int i=blockIdx.x*T+threadIdx.x;i<q.m;i+=gridDim.x*T){
        double slack=q.b[i];unsigned positive=0;
        for(int k=0;k<14;k++){
            double a=q.a[k*q.m+i];
            if(a<0)slack=__fma_ru(-a,old[col(q,i,k)],slack);
            if(a>0)positive|=1u<<k;
        }
        if(slack<0)continue;
        // Repeated owner ranges can name the same column. Mixed signs are
        // accounted for in slack, so this remains a necessary upper bound.
        for(;positive;positive&=positive-1){
            int k=__ffs(positive)-1,j=col(q,i,k);double hi=__ddiv_ru(slack,q.a[k*q.m+i]);
            if(hi<old[j])atomicMin((unsigned long long*)(next+j),__double_as_longlong(fmax(0.,hi)));
        }
    }
}
// Close the same movable-column set used by the dual preprocessing. All rows
// outside the closure are satisfied over the entire remaining coordinate box.
__global__ void closure(LP q,Scratch w){
    if(!q.resolve()){if(!threadIdx.x)atomicOr(&w.s->failed,8);return;}
    Rows r(q,w.i,w.v);auto grid=cooperative_groups::this_grid();
    int tid=blockIdx.x*T+threadIdx.x,stride=gridDim.x*T;
    for(;;){
        if(!tid)w.s->maxsteps=0;grid.sync();bool change=false;
        for(int i=tid;i<q.m;i+=stride){
            double worst=0.;unsigned bits=0;
            for(int k=0;k<14;k++){
                double a=q.a[k*q.m+i];if(!a)continue;int j=col(q,i,k);
                bool movable=cuda::atomic_ref<int,cuda::thread_scope_device>(r.parent[j]).load(cuda::memory_order_relaxed);
                if((movable?a>0:q.cost[j]>0))worst=__fma_ru(a,q.u[j],worst);
                if(!movable && q.u[j]>0 && (q.cost[j]>0?a>0:a<0))bits|=1u<<k;
            }
            bool miss=worst>q.b[i];r.count[i]=miss;
            if(miss)for(;bits;bits&=bits-1){int j=col(q,i,__ffs(bits)-1);change|=!atomicExch(r.parent+j,1);}
        }
        if(__syncthreads_or(change) && !threadIdx.x)atomicExch(&w.s->maxsteps,1);
        grid.sync();int repeat=w.s->maxsteps;grid.sync();if(!repeat)break;
    }
}
