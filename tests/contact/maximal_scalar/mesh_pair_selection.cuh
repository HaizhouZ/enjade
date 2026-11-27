// Each mask covers eight consecutive candidate pairs in their original order.
static __device__ __forceinline__ void flag_velocity_pairs(int n,int b,int blocks,const int *pairs,const float *normal,
    const float *coeff,const float *delta,const double *modes,int ns,int stride,double gamma,
    unsigned *flags,int *offsets,int *totals){
    int chunks=(n+7)/8;
    int t=threadIdx.x,lane=t%32,e=lane%4;
    int begin=chunks*b/blocks,end=chunks*(b+1)/blocks;
    for(int w=begin+t/32;w<end;w+=blockDim.x/32){
        int i=8*w+lane/4;double upper=0.;bool edge=false;
        if(i<n){
            const int *row=pairs+5*i;edge=row[0]!=0;
            int v=row[1+e];double sign=(edge?e<2:e==0)?-1.:1.;
            for(int k=0;k<3;k++){
                double d=v<ns?double(delta[3*v+k]):modes[24*(v-ns)+21+k];
                upper=__dadd_ru(upper,fmax(0.,__dmul_ru(sign*normal[i*stride+k],d)));
            }
        }
        double u=__shfl_sync(~0u,upper,edge?e/2:0,4);
        double v=__shfl_sync(~0u,upper,edge?2+e%2:(e+1)%4,4);
        bool hit=i<n && (edge||e<3) && __dadd_ru(u,v)>=gamma*coeff[8*i+e];
        unsigned hits=__ballot_sync(~0u,hit);
        unsigned mask=__ballot_sync(~0u,!e && ((hits>>(lane-e))&15u));
        if(!lane)flags[w]=mask;
    }
    __syncthreads();
    if(!t){
        int total=0;
        for(int w=begin;w<end;w++){offsets[w]=total;total+=__popc(flags[w]);}
        totals[b]=total;
    }
}

static __device__ __forceinline__ void scatter_velocity_pairs(int n,int b,int blocks,int base,int *ids,const unsigned *flags,const int *offsets){
    int t=threadIdx.x,lane=t%32,chunks=(n+7)/8;
    int begin=chunks*b/blocks,end=chunks*(b+1)/blocks;
    for(int w=begin+t/32;w<end;w+=blockDim.x/32){
        unsigned mask=flags[w];
        if(mask & (1u<<lane))ids[base+offsets[w]+__popc(mask&((1u<<lane)-1))]=8*w+lane/4;
    }
}
