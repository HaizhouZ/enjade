// Per-solver mailbox for idle blocks of the cooperative grid.
struct PivotTeam {
    int blocks, minimum_work, epoch, leader, completed[8];
    int count, dimension, leaving, used, support_size;
    bool fresh;
    double *inverse, *direction, *pivot;
    int *offsets, *original;
    int columns[2048], support[256];
};

__device__ void apply_pivot_part(const PivotTeam &job, int rank) {
    const int d=job.dimension, l=job.leaving;
    const int t=rank*blockDim.x+threadIdx.x, stride=job.blocks*blockDim.x;
    // All lanes share long columns; small supports use one lane per changed entry.
    for (int h=t; h<job.count*job.support_size; h+=stride) {
        const int k=job.columns[h/job.support_size];
        const int a=job.support_size==d ? h%d : job.support[h%job.support_size];
        const double direction=job.direction[a], v=job.pivot[job.original[k]];
        if (a==l || direction!=0.) {
            double &entry=job.inverse[(job.offsets?job.offsets[k]:k*d)+a];
            entry=a==l ? v : entry-direction*v;
        }
    }
    for (int k=t;k<job.used;k+=stride) {
        const double v=job.pivot[job.original[k]];
        if(v==0.)job.inverse[(job.offsets?job.offsets[k]:k*d)+l]=v;
    }
    if (job.fresh) {
        double *column=job.inverse+(job.offsets?job.offsets[job.used]:job.used*d);
        const double v=job.pivot[l];
        for (int a=t; a<d; a+=stride)
            column[a]=a==l ? v : double(a==l)-job.direction[a]*v;
    }
}

using PivotFlag=cuda::atomic_ref<int,cuda::thread_scope_device>;
__device__ void serve_pivot_team(PivotTeam &job, int rank) {
    __shared__ int next;
    int previous=0;
    while (true) {
        if (!threadIdx.x) {
            do { next=PivotFlag(job.epoch).load(cuda::memory_order_acquire); }
            while (next==previous);
        }
        __syncthreads();
        previous=next;
        if (previous<0) return;
        apply_pivot_part(job,rank);
        __syncthreads();
        if (!threadIdx.x) PivotFlag(job.completed[rank]).store(previous,cuda::memory_order_release);
        __syncthreads();
    }
}
