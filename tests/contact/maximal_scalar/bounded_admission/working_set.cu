#include <cuda_runtime.h>
#include <cub/device/device_select.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <cstdint>
struct Selection {
    const int* bases; const double *matrix, *rhs; const float *x;
    uint64_t *best; uint64_t *keys; unsigned char *keep;
    int *rows, *count, *missing, *out_bases; double *out_matrix, *out_rhs;
    int m, n; int *pair_keys; int component_limit;
};
__device__ int column(const Selection& s,int i,int k){
    return s.bases[2*i+(k>=7)]+(k%7);
}
__global__ void restrict_components(Selection s){
    extern __shared__ unsigned short work[];
    auto parent=work, size=work+s.n;
    for(int j=threadIdx.x;j<s.n;j+=blockDim.x){parent[j]=j;size[j]=1;}
    __syncthreads();
    __shared__ int aa[128],bb[128],tags[128];
    int count=*s.count;
    // Previously retained rows always join, irrespective of the size cap.
    // Form that same partition first, then preserve row order for new edges.
    int *parents=reinterpret_cast<int*>(work+2*s.n);
    if(s.n<=6144){
        for(int j=threadIdx.x;j<s.n;j+=blockDim.x)parents[j]=j;
        __syncthreads();
        for(int k=threadIdx.x;k<count;k+=blockDim.x){
            if(s.keep[s.rows[k]]!=1)continue;
            int2 edge=reinterpret_cast<int2*>(s.pair_keys)[k];
            int a=edge.x,b=edge.y;
            while(a>=0 && b>=0 && a!=b){
                int hi=max(a,b),lo=min(a,b);
                int prev=atomicMin(parents+hi,lo);
                if(prev==hi)break;
                a=prev;b=lo;
            }
        }
        __syncthreads();
        for(int j=threadIdx.x;j<s.n;j+=blockDim.x){
            int root=j;while(parents[root]!=root)root=parents[root];
            parent[j]=root;
        }
        __syncthreads();
        for(int j=threadIdx.x;j<s.n;j+=blockDim.x)parents[j]=0;
        __syncthreads();
        for(int j=threadIdx.x;j<s.n;j+=blockDim.x)atomicAdd(parents+parent[j],1);
        __syncthreads();
        for(int j=threadIdx.x;j<s.n;j+=blockDim.x)size[j]=parents[j];
        __syncthreads();
    }
    int dest=0;
    __shared__ int lengths[4];
    for(int pass=s.n<=6144?2:1;pass<=2;++pass){
        for(int first=0;first<count;first+=blockDim.x){
            int k=first+threadIdx.x;
            int row=k<count?s.rows[k]:0;
            int2 v=k<count?reinterpret_cast<int2*>(s.pair_keys)[k]:make_int2(-1,-1);
            aa[threadIdx.x]=v.x;bb[threadIdx.x]=v.y;
            tags[threadIdx.x]=k<count ? s.keep[row] : 0;
            __syncthreads();
            // Within a tile, prior joins only increase component sizes.
            // Skip already joined edges and reject oversized joins in parallel.
            bool join=false;
            if(tags[threadIdx.x]==pass && v.x>=0 && v.y>=0 && v.x!=v.y){
                int a=v.x,b=v.y;
                while(parent[a]!=a)a=parent[a];
                while(parent[b]!=b)b=parent[b];
                if(a!=b){
                    if(pass==2 && size[a]+size[b]>s.component_limit)tags[threadIdx.x]=-1;
                    else {aa[threadIdx.x]=a;bb[threadIdx.x]=b;join=true;}
                }
            }
            __shared__ unsigned edge_bits[4];
            unsigned work_mask=__ballot_sync(~0u,join);
            if(threadIdx.x%32==0)edge_bits[threadIdx.x/32]=work_mask;
            __syncthreads();
            if(!threadIdx.x){
                for(int w=0;w<4;w++)for(unsigned mask=edge_bits[w];mask;mask&=mask-1){
                    int i=32*w+__ffs(mask)-1,a=aa[i],b=bb[i];
                    while(parent[a]!=a){parent[a]=parent[parent[a]];a=parent[a];}
                    while(parent[b]!=b){parent[b]=parent[parent[b]];b=parent[b];}
                    if(a==b)continue;
                    int total=size[a]+size[b];
                    if(pass==2 && total>s.component_limit){tags[i]=-1;continue;}
                    if(size[a]<size[b]){int tmp=a;a=b;b=tmp;}
                    parent[b]=a;size[a]=total;
                }
            }
            __syncthreads();
            if(pass==2){
                if(k<count && tags[threadIdx.x]<0)s.keep[row]=0;
                unsigned mask=__ballot_sync(~0u,k<count && tags[threadIdx.x]>0);
                int warp=threadIdx.x/32,lane=threadIdx.x%32;
                if(!lane)lengths[warp]=__popc(mask);
                __syncthreads();
                int prefix=0,total=0;
                for(int w=0;w<4;w++){if(w<warp)prefix+=lengths[w];total+=lengths[w];}
                if(mask&(1u<<lane))s.rows[dest+prefix+__popc(mask&((1u<<lane)-1))]=row;
                dest+=total;
            }
            __syncthreads();
        }
    }
    if(!threadIdx.x)*s.count=dest;
}



struct Predictor {
    float *inverse_scale,*sigma,*dual,*degree,*grad,*x,*lookahead;
    const float *cost; unsigned *pattern; double *scale,*endpoint; unsigned *subset_mask;int *seed;
};

__device__ float upper_bound(Selection s,Predictor p,int j){return (p.cost-s.n-9)[j];}

__global__ void setup_rows(Selection s,const int *count,Predictor p) {
    int m=*count;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<m;i+=gridDim.x*blockDim.x){
        double scale=0.;
        float a[14];unsigned mask=0,pos=0;double endpoint=-s.rhs[i];
        for(int k=0;k<14;k++){
            double v=s.matrix[k*m+i];scale=fmax(scale,fabs(v));a[k]=float(v);if(v!=0.){mask|=1u<<k;pos|=unsigned(v>0.)<<k;endpoint=fma(v,double(upper_bound(s,p,column(s,i,k))),endpoint);}
        }
        float inv=scale>1.e-30 ? float(1./scale) : 0.f;
        float l1=0.f;
        for(int k=0;k<14;k++){
            float mag=fabsf(a[k])*inv;
            if(mag>0.f){l1+=mag;atomicAdd(p.degree+column(s,i,k),mag);}
        }
        p.pattern[i]=mask|(pos<<16);p.scale[i]=scale;p.endpoint[i]=endpoint;
        p.inverse_scale[i]=inv;p.sigma[i]=l1>0.f?.99f/l1:0.f;p.dual[i]=0.f;
    }
}

__global__ void dual_sweep(Selection s,const int *count,Predictor p){
    int m=*count;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<m;i+=gridDim.x*blockDim.x){
        float inv=p.inverse_scale[i];
        float residual=-float(s.rhs[i])*inv;
        float coeff[14];
        for(int k=0;k<14;k++) {
            float a=float(s.matrix[k*m+i])*inv;coeff[k]=a;
            if(a!=0.f)residual=fmaf(a,p.lookahead[column(s,i,k)],residual);
        }
        float y=fmaxf(0.f,p.dual[i]+p.sigma[i]*residual);p.dual[i]=y;
        if(y>0.f)for(int k=0;k<14;k++)
            if(coeff[k]!=0.f)atomicAdd(p.grad+column(s,i,k),y*coeff[k]);
    }
}

__global__ void primal_sweep(Selection s,Predictor p){
    for(int j=blockIdx.x*blockDim.x+threadIdx.x;j<s.n;j+=blockDim.x*gridDim.x){
        float old=p.x[j], next=fminf(upper_bound(s,p,j),fmaxf(0.f,old+.99f*(p.cost[j]-p.grad[j])/fmaxf(p.degree[j],1.e-10f)));
        p.x[j]=next;p.lookahead[j]=2.f*next-old;p.grad[j]=0.f;
    }
}
__global__ void start_vars(Selection s,Predictor p){
    for(int j=blockIdx.x*blockDim.x+threadIdx.x;j<s.n;j+=blockDim.x*gridDim.x){
        p.x[j]=p.lookahead[j]=upper_bound(s,p,j);p.degree[j]=p.grad[j]=0.f;
    }
}
extern "C" int predict_face(Selection s,const int* count,Predictor p,int sweeps,cudaStream_t stream){
    start_vars<<<32,128,0,stream>>>(s,p);
    setup_rows<<<192,128,0,stream>>>(s,count,p);
    for(int t=0;t<sweeps;t++){
        dual_sweep<<<192,128,0,stream>>>(s,count,p);
        primal_sweep<<<32,128,0,stream>>>(s,p);
    }
    return cudaPeekAtLastError();
}

#include <math_constants.h>
#include <cuda/atomic>

struct RunRows {
    Selection s;
    const int *live;
    int *round, *status, *temp_status, *stats;
    int maximum;
    double tolerance;
    const double *precise;
    Predictor pred;
};
__global__ void live_price(RunRows r){
    Selection s=r.s; s.m=*r.live;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<s.m;i+=gridDim.x*blockDim.x){
        if(!isfinite(s.rhs[i]))atomicExch(r.status,1);
        double before_rounding=-s.rhs[i],gap=-s.rhs[i], scale=0., roundoff=0.;
        unsigned packed=r.pred.pattern[i],pattern=packed&0x3fffu,pos=packed>>16;
        bool seed=*r.round==0,retained=s.keep[i]!=0;
        scale=r.pred.scale[i];
        if(seed)gap=before_rounding=r.pred.endpoint[i];
        else
        for(unsigned bits=pattern;bits;bits&=bits-1){
            int k=__ffs(bits)-1;double v=s.matrix[k*s.m+i];
            float x=s.x[column(s,i,k)];
            if(!retained){double y=r.precise[9+column(s,i,k)];if(float(y)!=x)y=double(x);before_rounding=fma(v,y,before_rounding);}
            gap=fma(v,double(x),gap);
            if(retained && x>0.f && x<upper_bound(s,r.pred,column(s,i,k)))roundoff+=fabs(v)*(nextafterf(x,CUDART_INF_F)-x);
        }
        if(!isfinite(gap)||(s.keep[i] && gap>r.tolerance))atomicExch(r.status,1);
        bool retain=s.keep[i] && gap>=-fmax(1.e-10*scale,2.*roundoff);
        bool miss=!s.keep[i] && (before_rounding>1.e-10*scale || gap>r.tolerance);
        // Spend the latter half of the fixed refinement budget on monotone
        // completion. A linking row deferred by the component cap must enter.
        bool complete=*r.round>=12;
        s.keep[i]=complete ? bool(s.keep[i] || miss) : retain;
        uint64_t key=0;
        if((seed && r.pred.dual[i]>0.f || miss) && scale>0.){
            if(miss)atomicAdd(s.missing,1);
            if(complete){s.keys[i]=0;continue;}
            key=(uint64_t(__float_as_uint((seed?r.pred.dual[i]:float(fmax(before_rounding,gap>r.tolerance?gap:0.)/scale))))<<32)|uint32_t(~i);
            if(seed && !r.pred.dual[i]){s.keys[i]=0;continue;}
            for(unsigned bits=pattern;bits;bits&=bits-1){
                int k=__ffs(bits)-1;bool positive=pos&(1u<<k);
                int j=column(s,i,k);float x=seed?r.pred.x[j]:s.x[j];
                if(((positive && x>0.f)||(!positive && x<upper_bound(s,r.pred,j))) && key>cuda::atomic_ref<uint64_t,cuda::thread_scope_device>(s.best[j]).load(cuda::memory_order_relaxed))
                    atomicMax(reinterpret_cast<unsigned long long*>(s.best+j),(unsigned long long)key);
            }
        }
        s.keys[i]=key;
    }
}
__global__ void live_nominate(RunRows r){
    Selection s=r.s;s.m=*r.live;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<s.m;i+=gridDim.x*blockDim.x){
        if(!s.keys[i])continue;
        for(unsigned bits=r.pred.pattern[i]&0x3fffu;bits;bits&=bits-1){
            if(s.best[column(s,i,__ffs(bits)-1)]==s.keys[i]){s.keep[i]=2;break;}
        }
    }
}
__global__ void live_pairs(RunRows r){
    Selection s=r.s;s.m=*r.live;
    for(int p=blockIdx.x*blockDim.x+threadIdx.x;p<*s.count;p+=gridDim.x*blockDim.x){
        int i=s.rows[p];
        for(int side=0;side<2;++side){
            bool used=(r.pred.pattern[i]&(127u<<(7*side)))!=0;
            s.pair_keys[2*p+side]=used?s.bases[2*i+side]:-1;
        }
    }
}
__global__ void live_pack(RunRows r){
    Selection s=r.s;s.m=*r.live;int m=*s.count;
    if(m>r.maximum)return;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<m;i+=gridDim.x*blockDim.x){
        int j=s.rows[i];s.out_bases[2*i]=s.bases[2*j];s.out_bases[2*i+1]=s.bases[2*j+1];
        s.out_rhs[i]=s.rhs[j];
        unsigned packed=r.pred.pattern[j],pattern=packed&0x3fffu;
        r.pred.subset_mask[i]=packed;
        for(int h=0;h<14;++h)s.out_matrix[h*m+i]=s.matrix[h*s.m+j];
        if(r.pred.endpoint[j]>1.e-10*r.pred.scale[j]){
            const float *caps=r.pred.cost-s.n-9;bool unit=true;
            for(unsigned bits=pattern;bits;bits&=bits-1) unit&=caps[column(s,j,__ffs(bits)-1)]==1.f;
            if(unit){
                int added=0;
                for(unsigned bits=packed>>16;bits;bits&=bits-1){
                    int col=column(s,j,__ffs(bits)-1);
                    added+=!atomicOr(r.pred.seed+9+col,2);
                }
                if(added)atomicAdd(r.pred.seed+9+s.n,added);
            }
        }
    }
}
__global__ void input_gate(RunRows r,cudaGraphConditionalHandle h){
    int m=*r.live; bool enabled=m>=4096 && m<=r.s.m;
    *r.status=!enabled; *r.round=0;
    cudaGraphSetConditional(h,enabled);
}
__global__ void next_subset(RunRows r,cudaGraphConditionalHandle h){
    int k=*r.s.missing;
    bool bad=*r.temp_status || *r.status || *r.s.count>r.maximum ||
             (k && (!*r.s.count || *r.round>=24));
    *r.status=bad;
    bool again=k&&!bad;
    if(again)++*r.round;
    cudaGraphSetConditional(h,again);
}
__global__ void fallback_gate(RunRows r,cudaGraphConditionalHandle h){
    atomicAdd(r.stats+0,1);
    atomicAdd(r.stats+1,*r.status!=0);atomicAdd(r.stats+2,*r.round);
    cudaGraphSetConditional(h,*r.status!=0);
}
extern "C" int live_gate(RunRows r,unsigned long long h,int op,cudaStream_t stream){
    if(op==0)input_gate<<<1,1,0,stream>>>(r,h);
    if(op==1)next_subset<<<1,1,0,stream>>>(r,h);
    if(op==2)fallback_gate<<<1,1,0,stream>>>(r,h);
    return cudaPeekAtLastError();
}
extern "C" int live_select(RunRows r,void* scratch,size_t* bytes,cudaStream_t stream){
    Selection s=r.s;thrust::counting_iterator<int> sequence(0);
    if(!scratch)return cub::DeviceSelect::Flagged(nullptr,*bytes,sequence,s.keep,s.rows,s.count,s.m,stream);
    cudaMemsetAsync(s.best,0,8*s.n,stream);
    cudaMemsetAsync(s.missing,0,4,stream);
    live_price<<<192,128,0,stream>>>(r);
    live_nominate<<<192,128,0,stream>>>(r);
    auto err=cub::DeviceSelect::Flagged(scratch,*bytes,sequence,s.keep,s.rows,s.count,s.m,stream);
    if(err!=cudaSuccess)return err;
    live_pairs<<<32,128,0,stream>>>(r);
    restrict_components<<<1,128,(s.n<=6144?8:4)*s.n,stream>>>(s);
    cudaMemsetAsync(r.pred.seed,0,(10+s.n)*sizeof(int),stream);
    live_pack<<<64,128,0,stream>>>(r);
    return cudaPeekAtLastError();
}
