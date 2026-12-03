// Experimental one-pass box contraction on the two existing native row layouts.
#include "acceptance.cu"

extern "C" int append_local_joints(Extra d,cudaStream_t stream) {
    add_joints<<<9,32,0,stream>>>(d,nullptr);
    return cudaGetLastError();
}

__device__ void contract_term(float *out, int j, double a, double budget) {
    if (a > 0.) {
        float cap = __double2float_ru(__ddiv_ru(fmax(0., budget), a));
        atomicMin(reinterpret_cast<unsigned *>(out + j), __float_as_uint(cap));
    }
}

__global__ void tighten_scalar(Input q, float *upper) {
    q.resolve();
    if (q.mixed > q.stride) return;
    for (int i=blockIdx.x*blockDim.x+threadIdx.x; i<q.rows(); i+=gridDim.x*blockDim.x) {
        Row row=load(q,i);
        double budget=row.bound;
        for (int h=0; h<row.size; ++h)
            if (row.val[h]<0.) budget=__fma_ru(-row.val[h],q.cap(row.col[h]),budget);
        for (int h=0; h<row.size; ++h)
            contract_term(upper,row.col[h],row.val[h],budget);
    }
}

// Reconstruct native Jacobi's local row and initial gap share for appended
// maximal-coordinate joint bounds. These rows have no cloth coefficients.
__global__ void joint_local_rows(Extra d, const int *original, const float *upper,
                                 float *local, float *scale, float *budget) {
    __shared__ int base, first, total;
    unsigned lane = threadIdx.x;
    if (lane < 32) {
        unsigned mask = __ballot_sync(0xffffffff, lane < 9 && upper[lane] < 1.f);
        if (lane == 0) {
            first = *original;
            base = *d.rows;
            total = base + __popc(mask);
            if (total > d.stride) atomicOr(d.status + 2, 1);
        }
        __syncwarp();
        if ((mask & (1u << lane)) && total <= d.stride && first <= base) {
            int r = base + __popc(mask & ((1u << lane) - 1));
            d.bound[r] = upper[lane];
            for (int c=0; c<9; ++c) d.raw[c*d.stride+r] = float(c==lane);
            d.soft[2*r] = d.soft[2*r+1] = 0.f;
            d.ids[2*r] = d.ids[2*r+1] = 0;
        }
    }
    __syncthreads();
    if (total > d.stride || first > base) return;
    for (int r=first+threadIdx.x; r<total; r+=blockDim.x) {
        float norm=1e-30f, closing=0.f;
        for(int c=0;c<9;++c) {
            float a=d.raw[c*d.stride+r];
            norm=fmaxf(norm,fabsf(a)); closing+=fmaxf(0.f,a);
        }
        for(int c=0;c<9;++c) local[c*d.stride+r]=d.raw[c*d.stride+r]/norm;
        scale[2*r]=1.f/norm; scale[2*r+1]=closing; budget[r]=d.bound[r]/norm;
    }
    if (!threadIdx.x) *d.rows=total;
}

extern "C" int prepare_jacobi_box(Input q,Extra d,const int *original,float *upper,
        float *local,float *scale,float *budget,cudaStream_t stream) {
    tighten_scalar<<<32,128,0,stream>>>(q,upper);
    joint_local_rows<<<1,128,0,stream>>>(d,original,upper,local,scale,budget);
    return cudaGetLastError();
}

__global__ void tighten_final(const int *count,const int *owners,const double *values,
                             const double *rhs,const float *caps,float *next) {
    int m=*count;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<m;i+=gridDim.x*blockDim.x) {
        double budget=rhs[i];
        for(int k=0;k<14;++k) {
            double a=values[k*m+i];
            if(a<0.) budget=__fma_ru(-a,double(caps[owners[2*i+k/7]+k%7]),budget);
        }
        for(int k=0;k<14;++k) {
            double a=values[k*m+i];
            if(a>0.) contract_term(next,owners[2*i+k/7]+k%7,a,budget);
        }
    }
}
extern "C" int final_box(const int *count,const int *owners,const double *values,
        const double *rhs,const float *caps,float *next,cudaStream_t stream) {
    tighten_final<<<32,128,0,stream>>>(count,owners,values,rhs,caps,next);
    return cudaGetLastError();
}
