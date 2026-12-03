// Experimental Franka GPU DAT acceptance. The frame graph supplies live row counts.
#include <climits>
#ifdef VERTEX_SPATIAL_ROWS
#include <cuda/atomic>
#endif
#include <cmath>
#include <cooperative_groups.h>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>
namespace cg = cooperative_groups;
constexpr int N = 768, Groups = 16, Width = 128;
#ifdef VERTEX_VELOCITY_DAT
constexpr int CacheSlots = 1;
#else
constexpr int CacheSlots = 5;
#endif
#ifdef VERTEX_SPATIAL_ROWS
using RowScalar = double;
constexpr int TERMS = 14;  // Up to seven coordinates for each of two rigid owners.
#elif defined(VERTEX_VELOCITY_DAT)
using RowScalar = double;
constexpr int TERMS = 14;
#else
using RowScalar = float;
constexpr int TERMS = 11;
#endif
// Cartesian boxes are published in FP32. Snap an inverse-update roundoff
// within one FP32 unit roundoff to the box, then certify every original row.
#ifdef VERTEX_CARTESIAN_DAT
constexpr double box_pricing_tol = 0x1p-24, box_publish_tol = box_pricing_tol;
#else
constexpr double box_pricing_tol = 1.e-10, box_publish_tol = 1.e-9;
#endif
struct Input {
#ifdef VERTEX_SPATIAL_ROWS
    // Spatial inputs use either two owner bases per row or explicit column IDs.
    const int *owner_bases;
    __device__ int spatial_column(int row, int slot) const {
        return owner_bases ? owner_bases[2 * row + slot / 7] + slot % 7 : ids[slot * mixed + row];
    }
#else
    const float *raw;
#endif
    const RowScalar *soft, *bound;
    const float *caps, *coeff;
    const int *ids, *pairs, *active;
    int stride, points;
    const int *mixed_count, *active_count;
    int mixed, contacts;
    __device__ void resolve() {
        mixed = *mixed_count;
        contacts = *active_count;
    }
    float gamma;
#ifdef VERTEX_SPATIAL_ROWS
    double *coefficient_end; // Optional end of the writable packed coefficient allocation.
#endif
#ifdef VERTEX_CARTESIAN_DAT
    const float *normal, *delta, *weight;
    const int *owner;
    int soft_points, geometry_stride;
    float *presolved_caps;
#endif
#ifdef VERTEX_VELOCITY_DAT
    const float *normal, *delta;
    const double *point_modes;
    const int *owner;
    int ns, normal_stride;
    float *unit_scale;
#endif
    __host__ __device__ int rows() const { return mixed + 4 * contacts; }
    __device__ double cap(int j) const {
#ifdef VERTEX_VELOCITY_DAT
        return 1.;
#else
        return j < 9 ? 1. : caps[j - 9];
#endif
    }
};
#ifdef VERTEX_CARTESIAN_DAT
// Compaction can retain at most one column per input coordinate.
__host__ __device__ size_t cartesian_exchange_bytes(int points) {
    int n = points < N - 9 ? points + 9 : N;
    // The partition header is also stored here for very small scenes.
    size_t bytes = 2ull*n*n*sizeof(double);
    return bytes < 65536 ? 65536 : bytes;
}
#endif
struct Row {
    int col[TERMS], size = 0;
    double val[TERMS], bound = 0.;
    __device__ void add(int j, double a) {
        if (a != 0) {
            col[size] = j;
            val[size++] = a;
        }
    }
};
// Decode directly from the native arrays, with no per-thread materialized Row.
struct NativeRow {
    int id, contact, first, second, len;
#ifdef VERTEX_VELOCITY_DAT
    int first_vertex, second_vertex, first_terms;
#endif
    double bound;
    __device__ NativeRow(Input q, int id) : id(id), contact(0), first(0), second(0) {
        if (id < q.mixed) {
#ifdef VERTEX_OWNER_ROWS
            len = q.stride;
#else
            len = 11;
#endif
            bound = q.bound[id];
        } else {
            int h = (id - q.mixed) % 4;
            contact = q.active[(id - q.mixed) / 4];
            bool edge = q.pairs[contact * 5] != 0;
            first = edge ? h / 2 : 0;
            second = edge ? 2 + h % 2 : h + 1;
#ifdef VERTEX_CARTESIAN_DAT
            len = 6;
#elif defined(VERTEX_VELOCITY_DAT)
            // A cloth endpoint has only its three spatial columns.
            if (!edge && h == 3) {
                len = 0;
            } else {
                first_vertex = q.pairs[5 * contact + first + 1];
                second_vertex = q.pairs[5 * contact + second + 1];
                first_terms = first_vertex < q.ns ? 3 : 7;
                len = first_terms + (second_vertex < q.ns ? 3 : 7);
            }
#else
            len = 2;
#endif
            if ((!edge && h == 3) || first == second)
                len = 0;
            bound = double(q.gamma) * q.coeff[8 * contact + h];
        }
    }
    __device__ RowScalar raw_term(Input q, int k, int &j) const {
        if (id < q.mixed) {
#ifdef VERTEX_OWNER_ROWS
#ifdef VERTEX_SPATIAL_ROWS
            const int offset = k*q.mixed+id;
            j=9+q.spatial_column(id,k);
#else
            const int offset = q.stride*id+k;
            j=9+q.ids[offset];
#endif
            return q.soft[offset];
#else
            if (k < 9) {
                j = k;
                return q.raw[k * q.stride + id];
            }
            j = 9 + q.ids[2 * id + k - 9];
            return q.soft[2 * id + k - 9];
#endif
        }
#ifdef VERTEX_CARTESIAN_DAT
        int end = k < 3 ? first : second;
        int axis = k % 3;
        int vertex = q.pairs[contact * 5 + end + 1];
#ifdef VERTEX_BODY_XYZ
        {
            int owner=vertex<q.soft_points?vertex:q.soft_points+q.owner[vertex];
            j=9+3*owner+axis;
#else
        if (vertex < q.soft_points) {
            j = 9 + 3 * vertex + axis;
#endif
            float sign = end == first ? -1.f : 1.f;
            return __fmul_ru(sign * q.normal[contact * q.geometry_stride + axis], q.delta[3 * vertex + axis]);
        }
        j = 9 + 3 * q.soft_points + q.owner[vertex];
        return axis == 0 ? -q.coeff[8 * contact + 4 + end] : 0.f;
#else
#ifdef VERTEX_VELOCITY_DAT
        bool at_first = k < first_terms;
        int v = at_first ? first_vertex : second_vertex, m = at_first ? k : k - first_terms;
        const float *n=q.normal+contact*q.normal_stride;
        double sign=at_first?-1.:1.;
        if(v<q.ns){
            j=9+3*v+m;
            return sign*n[m]*q.delta[3*v+m];
        }
        j=9+3*q.ns+7*q.owner[v]+m;
        const double *mode=q.point_modes+24*(v-q.ns)+3*m;
        return sign*(n[0]*mode[0]+n[1]*mode[1]+n[2]*mode[2]);
#else
        int end = k == 0 ? first : second;
        j = 9 + q.pairs[contact * 5 + end + 1];
        return -q.coeff[8 * contact + 4 + end];
#endif
#endif
    }
    __device__ RowScalar term(Input q,int k,int &j) const {
        RowScalar value=raw_term(q,k,j);
#ifdef VERTEX_VELOCITY_DAT
        return value*q.unit_scale[j-9];
#else
        return value;
#endif
    }

};
#ifdef VERTEX_VELOCITY_DAT
// A necessary cap follows by placing all other terms at their minimum.
__device__ void tighten_velocity_caps(Input q,const float *previous,float *next,int t,int stride){
    for(int i=t;i<q.rows();i+=stride){
        NativeRow row(q,i);
        double budget=row.bound;
        for(int k=0;k<row.len;++k){
            int j;double a=row.raw_term(q,k,j);
            if(a<0.) budget=__dadd_ru(budget,__dmul_ru(-a,previous[j-9]));
        }
        for(int k=0;k<row.len;++k){
            int j;double a=row.raw_term(q,k,j);
            if(a>0. && __dmul_rd(a,previous[j-9])>budget)
                atomicMin(reinterpret_cast<unsigned*>(next+j-9),
                    __float_as_uint(__double2float_ru(__ddiv_ru(fmax(0.,budget),a))));
        }
    }
}
#endif
__device__ Row load(Input q, int i) {
    NativeRow source(q, i);
    Row row;
    row.bound = source.len ? source.bound : 0.;
    for (int k = 0; k < source.len; ++k) {
        int j;
        RowScalar value = source.term(q, k, j);
        if (value != 0 && j >= 9 + q.points)
            return Row{};
        row.add(j, value);
    }
    return row;
}
#ifdef VERTEX_WARM_RESIDENT
constexpr int ResidentColumns = 32, ResidentRows = 32;
#elif defined(VERTEX_VELOCITY_DAT)
constexpr int ResidentColumns = 48, ResidentRows = 48;
#else
constexpr int ResidentColumns = 64, ResidentRows = 64;
#endif
struct EnteringRow {
    double scale;
    int count;
    RowScalar value[TERMS];
    unsigned short col[TERMS];
};
#ifdef VERTEX_POINT_WARM
struct LocalBasis {
    double inverse[3][3], body_column[3], initial[3], multiplier[3], scale[3];
    int row[3], body[3];
};
#endif
#ifdef VERTEX_WARM_RESIDENT
constexpr int RepairBlocks=48;
#else
constexpr int RepairBlocks=Groups;
#endif
#ifdef VERTEX_PIVOT_TEAM
#include "maximal_scalar/pivot_team.cuh"
#endif
#ifdef VERTEX_SPATIAL_ROWS
#include "maximal_scalar/pricing_workspace.cuh"
#endif
struct Work {
#ifdef VERTEX_POINT_WARM
    int warm_steps, warm_result;
#endif
    int n, steps, stop, status, tight;
    int variable[N], candidate[2][Groups];
    double best[2][Groups];
    EnteringRow packets[2][Groups];
#ifdef VERTEX_PIVOT_TEAM
    PivotTeam team;
#endif
#ifdef VERTEX_CARTESIAN_DAT
    unsigned long long stage_time[10];
    int cert_reason[4];
    int needs_solve[32], seed_owner[N];
    union { unsigned long long proposal[N]; double cold_loss[N]; };
    int seed_rows, seed_pivots, seed_col[N], seed_basis[N], seed_live[N], seed_slot[N];
    double seed_loss[N], seed_basic[N], seed_inverse[N];
#endif
#ifdef VERTEX_SPATIAL_ROWS
    PricingWorkspace pricing;
#endif
};
#if defined(VERTEX_CARTESIAN_DAT) || defined(VERTEX_VELOCITY_DAT)
#define SIMPLEX_STAGE __device__ __forceinline__
#else
#define SIMPLEX_STAGE __global__
#endif
#ifdef VERTEX_VELOCITY_DAT
__device__ void velocity_endpoint(Input q,Work *w,int *map,int t,int stride){
    for(int i=t;i<q.rows();i+=stride){
        NativeRow row(q,i);
        double residual=-row.bound;
        for(int k=0;k<row.len;++k){
            int j;double a=row.raw_term(q,k,j);
            if(a>0.) atomicExch(map+j,1);
            residual+=a*q.caps[j-9];
        }
        if(!isfinite(residual)) atomicExch(&w->status,4);
        if(residual>0.) atomicExch(&w->candidate[0][0],1);
    }
}
#endif
SIMPLEX_STAGE void mark(Input q, Work *w, int *map) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    q.resolve();
    for (; i < q.rows(); i += gridDim.x * blockDim.x) {
        Row r = load(q, i);
        double d = -r.bound;
        for (int k = 0; k < r.size; k++) {
            int j = r.col[k];
            d += r.val[k] * q.cap(j);
            if (r.val[k] > 0)
                atomicExch(map + j, 1);
        }
#ifdef VERTEX_CARTESIAN_DAT
        double budget = r.bound;
        for (int k = 0; k < r.size; ++k)
            budget = __dsub_ru(budget, fmin(0., r.val[k] * q.cap(r.col[k])));
        for (int k = 0; k < r.size; ++k) {
            int col = r.col[k];
            if (r.val[k] > 0 && budget < r.val[k]*q.cap(col)) {
                float limit = __double2float_ru(__ddiv_ru(fmax(0.,budget),r.val[k]));
                atomicMin(reinterpret_cast<unsigned *>(q.presolved_caps + col-9), __float_as_uint(limit));
            }
        }
#endif
        if (d > 0)
            atomicExch(&w->tight, 1);
    }
}
#ifdef VERTEX_CARTESIAN_DAT
__device__ bool possibly_binding(Input q, const Row &r) {
    double max_value = -r.bound, budget=r.bound;
    for (int k=0;k<r.size;++k) {
        int j=r.col[k];
        max_value=__dadd_ru(max_value,fmax(0.,r.val[k]*q.presolved_caps[j-9]));
        budget=__dsub_ru(budget,fmin(0.,r.val[k]*q.cap(j)));
    }
    if(max_value>0) return true;
    for(int k=0;k<r.size;++k) {
        int j=r.col[k]; double a=r.val[k];
        if(a>0 && q.presolved_caps[j-9]<q.cap(j) &&
           __double2float_ru(__ddiv_ru(fmax(0.,budget),a))==q.presolved_caps[j-9]) return true;
    }
    return false;
}
#endif
// A row whose maximum over the remaining box is within its bound cannot
// restrict the optimum. Its positive columns do not need to enter the basis.
#ifdef VERTEX_CARTESIAN_DAT
__device__ void relevant(Input q,Work *w,int *map,unsigned *masks){
    q.resolve();
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<((q.rows()+31)/32)*32;i+=gridDim.x*blockDim.x){
        bool keep=false;
        if(i<q.rows()){
            Row r=load(q,i);
            if(possibly_binding(q,r)){
                double high=-r.bound;
                for(int k=0;k<r.size;++k){
                    int j=r.col[k];double v=r.val[k]*q.cap(j);
                    high+=((atomicAdd(map+j,0)&1)?fmax(0.,v):v);
                }
                keep=high>0;
                if(keep)for(int k=0;k<r.size;++k)
                    if(r.val[k]>0 && q.cap(r.col[k])>0)atomicOr(map+r.col[k],2);
            }
        }
        unsigned mask=__ballot_sync(~0u,keep);
        if(!(threadIdx.x%32))masks[i/32]=mask;
    }
}
#else
SIMPLEX_STAGE void relevant(Input q, Work *w, int *map) {
    if (!w->tight)
        return;
    q.resolve();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < q.rows(); i += gridDim.x * blockDim.x) {
        Row r = load(q, i);
        double high = -r.bound;
        for (int k = 0; k < r.size; k++) {
            int j = r.col[k];
            double v = r.val[k] * q.cap(j);
            high += ((atomicAdd(map + j, 0) & 1) ? fmax(0., v) : v);
        }
        if (high > 0)
            for (int k = 0; k < r.size; k++) {
                int j = r.col[k];
                if (r.val[k] > 0 && q.cap(j) > 0)
                    atomicOr(map + j, 2);
            }
    }
}
#endif
#ifdef VERTEX_SPATIAL_ROWS
// Inactive columns sit at their upper bounds. Grow the movable set until
// every row that can bind has all of its positive columns in the set.
__device__ void number_relaxed_columns(Input q, Work *w, int *map, float *x) {
    auto grid=cg::this_grid();
    int lane=threadIdx.x%32;
    constexpr int warps=Width/32;
    __shared__ int counts[warps];
    int warp=threadIdx.x/32, segment=blockIdx.x*warps+warp;
    int n=q.points+9, words=(n+31)/32, segments=gridDim.x*warps;
    int start=words*segment/segments, end=words*(segment+1)/segments, total=0;
    for(int word=start;word<end;++word) {
        int j=32*word+lane;
        unsigned keep=__ballot_sync(~0u,j<n && (map[j]&2));
        if(j<n) {
            x[j]=q.cap(j);
            map[j]=(keep & (1u<<lane)) ? total+__popc(keep&((1u<<lane)-1)) : -1;
        }
        total+=__popc(keep);
    }
    if(!lane)counts[warp]=total;
    __syncthreads();
    if(!threadIdx.x) {
        int size=0;
        for(int i=0;i<warps;++i){int count=counts[i];counts[i]=size;size+=count;}
        w->best[0][blockIdx.x]=size;
    }
    grid.sync();
    int prefix=counts[warp];
    for(int b=0;b<blockIdx.x;++b)prefix+=int(w->best[0][b]);
    for(int word=start;word<end;++word) {
        int j=32*word+lane;
        if(j<n && map[j]>=0) {
            int id=map[j]+prefix;
            map[j]=id;
            if(id<N)w->variable[id]=j;
        }
    }
    if(blockIdx.x==gridDim.x-1 && !threadIdx.x)w->n=prefix+int(w->best[0][blockIdx.x]);
}
__global__ void close_movable_columns(Input q, Work *w, int *map) {
    if(w->stop)return;
    q.resolve();
    auto grid = cg::this_grid();
    int lane = threadIdx.x % 32;
    for (int pass = 0; ; ++pass) {
        bool changed = false;
        for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < q.rows(); r += gridDim.x * blockDim.x) {
            NativeRow row(q, r);
            double high = -row.bound;
            for (int h = 0; h < row.len; ++h) {
                int j;
                double a = row.term(q, h, j);
                if (a != 0. && (a > 0. || !atomicAdd(map+j, 0)))
                    high = __dadd_ru(high, __dmul_ru(a, q.cap(j)));
            }
            if (high <= 0.) continue;
            for (int h = 0; h < row.len; ++h) {
                int j;
                double a = row.term(q, h, j);
                if (a > 0. && q.cap(j) > 0. && !atomicOr(map+j, 2)) changed = true;
            }
        }
        int any = __syncthreads_or(changed);
        if (!threadIdx.x) w->candidate[pass & 1][blockIdx.x] = any;
        grid.sync();
        any = __any_sync(~0u, lane < Groups && w->candidate[pass & 1][lane]);
        if (!any) break;
        if (!blockIdx.x && !threadIdx.x) w->tight = 1;
    }
}
#endif
SIMPLEX_STAGE void number(Input q, Work *w, int *map, float *x) {
#ifdef VERTEX_SPATIAL_ROWS
    if(w->stop)return;
#endif
    // A single block enumerates columns in a fixed order.
    __shared__ int total;
    int t = threadIdx.x;
    if (t == 0)
        total = 0;
    __syncthreads();
    for (int base = 0; base < q.points + 9; base += blockDim.x) {
        int j = base + t;
        bool keep = j < q.points + 9 && w->tight && (map[j] & 2);
        if (j < q.points + 9)
            x[j] = q.cap(j);
        __shared__ int counts[4], offset;
        unsigned mask = __ballot_sync(~0u, keep);
        if ((t % 32) == 0)
            counts[t / 32] = __popc(mask);
        __syncthreads();
        if (t == 0) {
            offset = total;
            for (int k = 0; k < 4; k++) {
                int s = counts[k];
                counts[k] = total - offset;
                total += s;
            }
        }
        __syncthreads();
        if (j < q.points + 9) {
            int id = offset + counts[t / 32] + __popc(mask & ((1u << (t % 32)) - 1));
            map[j] = keep ? id : -1;
            if (keep && id < N)
                w->variable[id] = j;
        }
        __syncthreads();
    }
    if (t == 0) {
        w->n = total;
#ifndef VERTEX_SPATIAL_ROWS
        if (total > N)
            w->status = 1;
#endif
    }
}
struct Compact {
    int *warp_offset, *kept;
};
SIMPLEX_STAGE void select_rows(Input q, Work *w, const int *map, unsigned *masks) {
#ifdef VERTEX_SPATIAL_ROWS
    if(w->stop)return;
#endif
    q.resolve();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!w->n || w->status)
        return;
    for (; i < ((q.rows() + 31) / 32) * 32; i += gridDim.x * blockDim.x) {
        bool keep = false;
#ifdef VERTEX_CARTESIAN_DAT
        if (masks[i/32] & (1u<<(i%32))) {
#else
        if (i < q.rows()) {
#endif
            Row r = load(q, i);
            double maximum = -r.bound;
            bool live = false;
            for (int k = 0; k < r.size; ++k) {
                int j = r.col[k];
                double full = r.val[k] * q.cap(j);
                if (map[j] >= 0) {
                    maximum += fmax(0., full);
                    live = true;
                } else {
                    maximum += full;
                }
            }
            keep = live && maximum > 0.;
#ifdef VERTEX_CARTESIAN_DAT
            if (keep) {
                int pivot = -1;
                double rhs = -r.bound, scale = 0., ratio = 1.e300;
                for (int k = 0; k < r.size; ++k) {
                    int col = r.col[k];
                    double a = r.val[k];
                    rhs += a * q.cap(col);
                    if (map[col] < 0) continue;
                    scale = fmax(scale, fabs(a));
                    if (a > 0 && q.weight[col-9] / a < ratio) {
                        pivot = map[col]; ratio = q.weight[col-9] / a;
                    }
                }
                if (pivot >= 0 && q.weight[w->variable[pivot]-9] > 1.e-10 && rhs > 1.e-10 * scale) {
                    unsigned long long key = ((unsigned long long)__float_as_uint(float(rhs/scale)) << 32) | (UINT_MAX-unsigned(i));
                    atomicMax(w->proposal+pivot,key);
                }
            }
#endif
        }
        unsigned mask = __ballot_sync(~0u, keep);
        if (threadIdx.x % 32 == 0 && i < q.rows())
            masks[i / 32] = mask;
    }
}

#ifdef VERTEX_CARTESIAN_DAT
// Each selected row changes only its own reduced columns at the initial box basis.
__device__ void seed_basis(Input q, Work *w, const int *map) {
    int *owner=w->seed_owner; __shared__ int row_head, pivot_head;
    int t=threadIdx.x, n=w->n;
    if (!t) row_head=pivot_head=0;
    for(int j=t;j<n;j+=blockDim.x) owner[j]=INT_MAX;
    __syncthreads();
    for(int j=t;j<n;j+=blockDim.x) if(w->proposal[j]) {
        Row row=load(q,int(UINT_MAX-unsigned(w->proposal[j])));
        for(int k=0;k<row.size;++k)
            if(map[row.col[k]]>=0) atomicMin(owner+map[row.col[k]],j);
    }
    __syncthreads();
    // Scan in column order to make the seed basis independent of scheduling.
    using Scan=cub::BlockScan<int,Width>;
    __shared__ typename Scan::TempStorage tmp;
    for(int base=0;base<n;base+=Width) {
        int j=base+t, raw=-1, cnt=0, p=-1;
        Row row;
        double scale=0., rhs=0.;
        bool ok=j<n && w->proposal[j];
        if(ok) {
            raw=int(UINT_MAX-unsigned(w->proposal[j])); row=load(q,raw); rhs=-row.bound;
            for(int k=0;k<row.size;++k){
                int col=map[row.col[k]]; rhs+=row.val[k]*q.cap(row.col[k]);
                if(col<0) continue;
                if(col==j) p=k;
                for(int h=0;h<k;++h) if(row.col[k]==row.col[h]) ok=false;
                ok &= owner[col]==j; ++cnt; scale=fmax(scale,fabs(row.val[k]));
            }
            ok &= p>=0;
            if(ok) ok = row.val[p]>1.e-10*scale;
        }
        int r,slot,rr,ss;
        Scan(tmp).ExclusiveSum(ok?cnt:0,r,rr);
        __syncthreads();
        Scan(tmp).ExclusiveSum(int(ok),slot,ss);
        __syncthreads();
        r+=row_head; slot+=pivot_head;
        if(ok) {
            double inv=scale/row.val[p], step=q.weight[row.col[p]-9]*inv;
            w->seed_col[slot]=j; w->seed_loss[slot]=rhs/row.val[p];
            for(int k=0;k<row.size;++k){
                int col=map[row.col[k]]; if(col<0) continue;
                w->seed_live[r]=col; w->seed_slot[r]=slot;
                w->seed_basis[r]=k==p?raw:q.rows()+col;
                w->seed_basic[r]=k==p?step:q.weight[row.col[k]-9]-step*(row.val[k]/scale);
                w->seed_inverse[r]=k==p?inv:-row.val[k]/row.val[p]; ++r;
            }
        }
        __syncthreads();
        if(!t){row_head+=rr;pivot_head+=ss;}
        __syncthreads();
    }
    if(!t){w->seed_rows=row_head;w->seed_pivots=pivot_head;}
}
#endif
#ifdef VERTEX_SPATIAL_ROWS
__device__ void scan_masks(
#else
SIMPLEX_STAGE void scan_masks(
#endif
Input q, Work *w, const unsigned *masks, Compact c, const int *map) {
    q.resolve();
    int warps = (q.rows() + 31) / 32;
    using Scan = cub::BlockScan<int, Width>;
    __shared__ typename Scan::TempStorage temp;
    int total = 0;
    if (w->n && !w->status) {
        for (int base = 0; base < warps; base += blockDim.x) {
            int i = base + threadIdx.x;
            int count = i < warps ? __popc(masks[i]) : 0;
            int offset, sum;
            Scan(temp).ExclusiveSum(count, offset, sum);
            if (i < warps)
                c.warp_offset[i] = total + offset;
            total += sum;
            __syncthreads();
        }
    }
    if (threadIdx.x == 0)
        *c.kept = total;
#ifdef VERTEX_CARTESIAN_DAT
    if(w->n && !w->status) seed_basis(q,w,map);
#endif
}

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
// FP64 spatial rows occupy twice the coefficient storage. Keep the first two
// warps resident and decode other rows directly from the original input.
#ifdef VERTEX_VELOCITY_DAT
constexpr int RowCacheThreads = Width;
#else
constexpr int RowCacheThreads = sizeof(RowScalar)==sizeof(double) ? Width/2 : Width;
#endif
template <int Width> struct RowCache {
    RowScalar value[TERMS][Width];
    unsigned short column[TERMS][Width];
};
constexpr size_t simplex_dynamic_bytes = ResidentRows * (ResidentColumns + 1) * sizeof(double)
#ifdef VERTEX_VELOCITY_DAT
    + sizeof(RowCache<RowCacheThreads>)
#endif
    ;
// Map a compact rank to its original input without storing a row index per constraint.
__device__ int raw_index(int rank, int warps, const int *offset, const unsigned *masks) {
    int lo = 0, hi = warps;
    while (lo + 1 < hi) {
        int mid = (lo + hi) / 2;
        if (offset[mid] <= rank)
            lo = mid;
        else
            hi = mid;
    }
    int skip = rank - offset[lo];
    unsigned bits = masks[lo];
    for (int k = 0; k < skip; ++k)
        bits &= bits - 1;
    return 32 * lo + __ffs(bits) - 1;
}

struct WritePacket {
    EnteringRow *row;
    __device__ void put(int k, int col, RowScalar a) {
        row->col[k] = col;
        row->value[k] = a;
    }
};
template <class Sink>
__device__ __forceinline__ void decode_to(Input q, int raw, const int *map, Sink sink, int &count,
                                          double &rhs, double &scale) {
    NativeRow row(q, raw);
    rhs = -row.bound;
    scale = 0.;
    count = 0;
    for (int k = 0; k < row.len; k++) {
        int j;
        RowScalar a = row.term(q, k, j);
        if (a == 0)
            continue;
        rhs += double(a) * q.cap(j);
        int col = map[j];
        if (col >= 0) {
            sink.put(count++, col, a);
            scale = fmax(scale, fabs(double(a)));
        }
    }
    scale = scale ? 1. / scale : 0.;
}
__device__ __forceinline__ double price_overflow(Input q, int raw, const int *map, const double *loss) {
    NativeRow row(q, raw);
    double d = -row.bound, scale = 0.;
    for (int k = 0; k < row.len; k++) {
        int j;
        RowScalar a = row.term(q, k, j);
        if (a != 0)
            d += double(a) * q.cap(j);
    }
    for (int k = 0; k < row.len; k++) {
        int j;
        RowScalar a = row.term(q, k, j);
        if (a != 0 && map[j] >= 0) {
            d -= double(a) * loss[map[j]];
            scale = fmax(scale, fabs(double(a)));
        }
    }
    return d * (scale ? 1. / scale : 0.);
}

#ifdef VERTEX_CARTESIAN_DAT
struct PricedRow {
    double rhs, scale;
    float value[6];
    unsigned short col[6];
    int count, raw;
    __device__ void put(int k,int j,float a){ col[k]=j;value[k]=a; }
    __device__ double score(const double *loss)const{
        double z=rhs;
        for(int k=0;k<count;++k) z-=double(value[k])*loss[col[k]];
        return z*scale;
    }
};
struct StorePriced {
    PricedRow *row;
    __device__ void put(int k,int j,float a){row->put(k,j,a);}
};
__device__ PricedRow decode_priced(Input q,int raw,const int *map){
    PricedRow row{};row.raw=raw;
    decode_to(q,raw,map,StorePriced{&row},row.count,row.rhs,row.scale);
    return row;
}
__device__ PricedRow* packed_rows(Input q,double *backing,int n,int m){
    size_t remaining=cartesian_exchange_bytes(q.points)-2ull*n*n*sizeof(double);
    return m*sizeof(PricedRow)<=remaining ? reinterpret_cast<PricedRow*>(backing+2*n*n):nullptr;
}
__device__ void pack_working_rows(Input q,Work *w,Compact c,const int *map,const unsigned *masks,double *backing){
    q.resolve();
    if(!w->n || w->status)return;
    auto rows=packed_rows(q,backing,w->n,*c.kept);
    if(!rows)return;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<*c.kept;i+=gridDim.x*blockDim.x){
        int raw=raw_index(i,(q.rows()+31)/32,c.warp_offset,masks);
        rows[i]=decode_priced(q,raw,map);
    }
}
#endif
struct ShortRow {
#ifdef VERTEX_SPATIAL_ROWS
    unsigned signature;
#endif
    unsigned short col[2];
    RowScalar a[2];
    int raw, count;
    double rhs, scale, value;
};
struct Scatter {
    ShortRow &row;
    RowCache<RowCacheThreads> &full;
    int thread;
    bool store_full;
#ifdef VERTEX_SPATIAL_ROWS
    double *packed_values;
    unsigned short *packed_columns;
    int pitch;
#endif
    __device__ void put(int k, int col, RowScalar a) {
#ifdef VERTEX_SPATIAL_ROWS
        row.signature |= 1u << (col % 32);
        if (packed_values) {
            packed_values[k*pitch] = a;
            packed_columns[k*pitch] = col;
        }
#endif
        if (k < 2) {
            row.col[k] = col;
            row.a[k] = a;
        }
        if (store_full) {
            full.column[k][thread] = col;
            full.value[k][thread] = a;
        }
    }
};
#ifdef VERTEX_VELOCITY_DAT
#include "maximal_scalar/mesh_velocity_certificate.cuh"
#endif
#ifdef VERTEX_RESIDENT_TABLEAU
#include "maximal_scalar/constraint_tableau.cuh"
#endif
SIMPLEX_STAGE void simplex(Input q, Work *w, Compact c, float *x, const int *map, const unsigned *masks,
                        double *backing) {
    q.resolve();
    const int t = threadIdx.x, lane = t % 32, warp = t / 32, b = blockIdx.x, n = w->n, m = *c.kept;
    if (!n || w->status)
        return;
#if defined(VERTEX_VELOCITY_DAT) || defined(VERTEX_SPATIAL_ROWS)
    if (w->stop) return;
#endif
#ifdef VERTEX_VELOCITY_DAT
    const int blocks = gridDim.x;
#else
    constexpr int blocks = Groups;
#endif
    const int first = b * Width + t, stride = blocks * Width, warps = (q.rows() + 31) / 32;
    extern __shared__ double resident[];
#ifdef VERTEX_VELOCITY_DAT
    auto &full = *reinterpret_cast<RowCache<RowCacheThreads> *>(resident + ResidentRows * (ResidentColumns + 1));
#else
    __shared__ RowCache<RowCacheThreads> full;
#endif
#ifdef VERTEX_WARM_RESIDENT
    // The Cartesian fallback solves on block zero. These three work arrays
    // have completed their presolve use before the first global pivot.
    double *loss=w->cold_loss, *basic=w->seed_basic, *pivot=w->seed_loss;
    __shared__ double dir[N];
#else
    __shared__ double loss[N], basic[N], dir[N], pivot[N];
#endif
    __shared__ short rank[N], active[N], slot[N], touched[N];
    __shared__ int basis[N], nr, total_slots;
    __shared__ short valid[N];
    __shared__ unsigned char version[N];
    __shared__ unsigned char changed[N];
#ifdef VERTEX_SPATIAL_ROWS
    __shared__ unsigned changed_columns;
    if (!t) changed_columns = 0;
#endif
    __shared__ Candidate nominees[Width / 32], leave;
    __shared__ EnteringRow entry;
    __shared__ int entering;
    __shared__ double gain;
    if (!t)
        nr = total_slots = 0;
    for (int i = t; i < n; i += Width) {
        loss[i] = 0.;
        rank[i] = slot[i] = -1;
        changed[i] = 0;
    }
#ifdef VERTEX_CARTESIAN_DAT
    __syncthreads();
    const int seeded = w->seed_pivots;
    if(!t){nr=w->seed_rows;total_slots=seeded;}
    for(int a=t;a<w->seed_rows;a+=Width){
        int j=w->seed_live[a]; active[a]=j; rank[j]=a; basis[a]=w->seed_basis[a];
        basic[a]=w->seed_basic[a]; valid[a]=-1;version[a]=0;
    }
    for(int p=t;p<seeded;p+=Width){
        int j=w->seed_col[p];slot[j]=p;touched[p]=j;loss[j]=w->seed_loss[p];changed[j]=1;
    }
#else
    constexpr int seeded=0;
#endif
#ifdef VERTEX_CARTESIAN_DAT
    __syncthreads();
    int slots=seeded, active_count=nr, iter=0;
    bool refill=true;
    auto packed=packed_rows(q,backing,n,m);
    PricedRow pool{};
    while(iter+seeded<1024){
        Candidate best={1.e-10,INT_MAX,-1};
        if(refill){
            pool.raw=-1;
            for(int i=t;i<m;i+=Width){
                auto next=packed?packed[i]:decode_priced(q,raw_index(i,warps,c.warp_offset,masks),map);
                double v=next.score(loss);
                if(v>1.e-10 && (v>best.value || (v==best.value && next.raw<best.id))){
                    best={v,next.raw,t};pool=next;
                }
            }
        }else if(pool.raw>=0){
            double v=pool.score(loss);
            if(v>1.e-10)best={v,pool.raw,t};
        }
        for(int p=t;p<slots;p+=Width){
            int j=touched[p], id=q.rows()+j;
            double lo=-loss[j],hi=loss[j]-q.cap(w->variable[j]);
            if(lo>box_pricing_tol)best=choose<false>(best,{lo,id,t});
            if(hi>box_pricing_tol)best=choose<false>(best,{hi,id+n,t});
        }
        best=warp_best<false>(best);
        if(!lane)nominees[warp]=best;
        __syncthreads();
        best=nominees[0];
        for(int h=1;h<Width/32;++h)best=choose<false>(best,nominees[h]);
        if(best.id==INT_MAX){
            if(refill)break;
            refill=true; __syncthreads();continue;
        }
        refill=false;++iter;
        if(t==best.owner){
            entering=best.id;gain=best.value;
            if(best.id<q.rows()){
                entry.scale=pool.scale;entry.count=pool.count;
                for(int k=0;k<pool.count;++k){entry.col[k]=pool.col[k];entry.value[k]=pool.value[k];}
            }else{
                int j=best.id-q.rows();entry.scale=1.;entry.count=1;
                entry.col[0]=j%n;entry.value[0]=j<n?1.f:-1.f;
            }
            for(int h=0;h<entry.count;++h){
                int j=entry.col[h];
                if(rank[j]<0){
                    int a=nr++;valid[a]=0;version[a]=0;active[a]=j;rank[j]=a;
                    basic[a]=q.weight[w->variable[j]-9];basis[a]=q.rows()+j;
                }
            }
        }
        __syncthreads();
#else
    // Common rows live with their pricing threads. Excess rows retain only their last score.
    double *tail_scores = backing + 2 * n * n;
#ifdef VERTEX_VELOCITY_DAT
    int available = int(mesh_exchange_bytes(q.points) / sizeof(double)) - 2 * n * n;
#else
    int available = 2 * (N * N - n * n);
#endif
    int cached_tail = min(available, max(0, m - CacheSlots * stride));
#ifdef VERTEX_SPATIAL_ROWS
    // Reuse the exchange space after both inverse banks and the overflow scores.
    const int pitch = (min(m, CacheSlots * stride) + 31) & ~31;
    const bool packed = size_t(TERMS) * pitch * (sizeof(double) + sizeof(unsigned short))
                        <= size_t(available - cached_tail) * sizeof(double);
    double *values = tail_scores + cached_tail;
    auto *columns = reinterpret_cast<unsigned short *>(values + (packed ? TERMS * pitch : 0));
#endif
    ShortRow rows[CacheSlots];
#pragma unroll
    for (int k = 0; k < CacheSlots; k++) {
        ShortRow &r = rows[k];
        int i = first + k * stride;
        r.raw = i < m ? raw_index(i, warps, c.warp_offset, masks) : -1;
        if (r.raw >= 0) {
            Scatter scatter{r, full, t, k == 0 && t < RowCacheThreads};
#ifdef VERTEX_SPATIAL_ROWS
            r.signature = 0;
            scatter.packed_values = packed ? values+i : nullptr;
            scatter.packed_columns = packed ? columns+i : nullptr;
            scatter.pitch = pitch;
#endif
            decode_to(q, r.raw, map, scatter, r.count, r.rhs, r.scale);
            r.value = r.rhs * r.scale;
        }
    }
    __syncthreads();
    auto grid = cg::this_grid();
    int slots = seeded, active_count = nr, iter;
#if defined(VERTEX_VELOCITY_DAT) || defined(VERTEX_SPATIAL_ROWS)
    bool repriced_basis = false;
    int repricings = 0;
#endif
    for (iter = 0; iter + seeded < 1024; iter++) {
        Candidate best = {1.e-10, INT_MAX, -1};
#pragma unroll
        for (int k = 0; k < CacheSlots; k++) {
            ShortRow &r = rows[k];
            if (r.raw < 0)
                continue;
#ifdef VERTEX_SPATIAL_ROWS
            // A zero intersection proves every contributing loss is unchanged.
            bool dirty = iter && (changed_columns & r.signature);
#else
            bool dirty = (iter || seeded) && changed[r.col[0]];
            if ((iter || seeded) && !dirty && r.count >= 2)
                dirty = changed[r.col[1]];
            if ((iter || seeded) && !dirty && r.count > 2) {
                if (k == 0 && t < RowCacheThreads) {
                    for (int h = 2; h < r.count; h++)
                        dirty |= bool(changed[full.column[h][t]]);
                } else {
                    NativeRow src(q, r.raw);
                    for (int h = 0; h < src.len && !dirty; h++) {
                        int j;
                        RowScalar a = src.term(q, h, j);
                        dirty = a && map[j] >= 0 && changed[map[j]];
                    }
                }
            }
#endif
            if (dirty) {
                double d = r.rhs;
                if (r.count <= 2) {
                    d -= r.a[0] * loss[r.col[0]];
                    if (r.count == 2)
                        d -= r.a[1] * loss[r.col[1]];
#ifdef VERTEX_SPATIAL_ROWS
                } else if (packed) {
                    const int i = first + k * stride;
                    for (int h=0; h<r.count; ++h)
                        d -= values[h*pitch+i] * loss[columns[h*pitch+i]];
#endif
                } else if (k == 0 && t < RowCacheThreads) {
                    for (int h = 0; h < r.count; h++)
                        d -= full.value[h][t] * loss[full.column[h][t]];
                } else {
                    NativeRow src(q, r.raw);
                    for (int h = 0; h < src.len; h++) {
                        int j;
                        RowScalar a = src.term(q, h, j);
                        if (a && map[j] >= 0)
                            d -= a * loss[map[j]];
                    }
                }
                r.value = d * r.scale;
            }
            if (r.value > 1.e-10)
                best = choose<false>(best, {r.value, r.raw, k * Width + t});
        }
        for (int i = first + CacheSlots * stride; i < m; i += stride) {
            int raw = raw_index(i, warps, c.warp_offset, masks);
            int offset = i - CacheSlots * stride;
            bool stored = offset < cached_tail;
            bool dirty = !iter || !stored;
            if (!dirty) {
                NativeRow source(q, raw);
                for (int h = 0; h < source.len && !dirty; h++) {
                    int j;
                    RowScalar a = source.term(q, h, j);
                    dirty = a && map[j] >= 0 && changed[map[j]];
                }
            }
            double v;
            if (dirty) {
                v = price_overflow(q, raw, map, loss);
                if (stored)
                    tail_scores[offset] = v;
            } else
                v = tail_scores[offset];
            if (v > 1.e-10)
                best = choose<false>(best, {v, raw, CacheSlots * Width + t});
        }
        for (int p = first; p < slots; p += stride) {
            int j = touched[p], id = q.rows() + j;
            double lo = -loss[j], hi = loss[j] - q.cap(w->variable[j]);
            if (lo > box_pricing_tol)
                best = choose<false>(best, {lo, id, -1});
            if (hi > box_pricing_tol)
                best = choose<false>(best, {hi, id + n, -1});
        }
        best = warp_best<false>(best);
        if (!lane)
            nominees[warp] = best;
        __syncthreads();
        int bank = iter % 2;
        best = nominees[0];
        for (int h = 1; h < Width / 32; h++)
            best = choose<false>(best, nominees[h]);
        if (!t) {
            w->best[bank][b] = best.value;
            w->candidate[bank][b] = best.id;
        }
        if (best.id < q.rows() && best.owner % Width / 32 == warp) {
            auto &packet = w->packets[bank][b];
            int owner = best.owner % Width;
            if (best.owner < RowCacheThreads) {
                int count = __shfl_sync(~0u, rows[0].count, owner % 32);
                double scale = __shfl_sync(~0u, rows[0].scale, owner % 32);
                if (!lane) {
                    packet.count = count;
                    packet.scale = scale;
                }
                if (lane < count) {
                    packet.col[lane] = full.column[lane][owner];
                    packet.value[lane] = full.value[lane][owner];
                }
            } else if (!lane) {
                double rhs;
                decode_to(q, best.id, map, WritePacket{&packet}, packet.count, rhs, packet.scale);
            }
        }
        // Every block gets the same entering row. Ratio selection and pivot arithmetic
        // are replicated, so pricing is the only grid barrier in a pivot.
        grid.sync();
        if (w->status)
            break;
        if (!warp) {
            Candidate g = lane < blocks ? Candidate{w->best[bank][lane], w->candidate[bank][lane], lane}
                                        : Candidate{1.e-10, INT_MAX, -1};
            g = warp_best<false>(g);
            if (g.id < q.rows()) {
                const auto &packet = w->packets[bank][g.owner];
                if (lane < packet.count) {
                    entry.col[lane] = packet.col[lane];
                    entry.value[lane] = packet.value[lane];
                }
                if (!lane) {
                    entry.count = packet.count;
                    entry.scale = packet.scale;
                }
            }
            __syncwarp();
            if (!lane) {
                entering = g.id;
                gain = g.value;
                if (g.id != INT_MAX) {
                    if (g.id >= q.rows()) {
                        int j = g.id - q.rows();
                        entry.count = 1;
                        entry.scale = 1.;
                        entry.col[0] = j % n;
                        entry.value[0] = j < n ? 1.f : -1.f;
                    }
                    for (int h = 0; h < entry.count; h++) {
                        int j = entry.col[h];
                        if (rank[j] < 0) {
                            int a = nr++;
                            valid[a] = 0;
                            version[a] = 0;
                            active[a] = j;
                            rank[j] = a;
#if defined(VERTEX_CARTESIAN_DAT)
                            basic[a] = q.weight[w->variable[j] - 9];
#elif defined(VERTEX_VELOCITY_DAT)
                            basic[a] = double(q.caps[q.points+w->variable[j]])*q.unit_scale[w->variable[j]-9];
#elif defined(VERTEX_MAXIMAL_SCALAR_EXPERIMENT)
                            basic[a] = q.caps[q.points + w->variable[j]];
#else
                            basic[a] = 1.;
#endif
                            basis[a] = q.rows() + j;
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (entering == INT_MAX)
            break;
#endif
        int old_rows = active_count;
        active_count = nr;
        // Until an original identity column leaves, its inverse column stays implicit.
        // An untouched identity row first participates when its column enters the support.
        auto previous = [&](int p, int a) -> double {
#ifdef VERTEX_CARTESIAN_DAT
            if(a<old_rows && valid[a]<0) return w->seed_slot[a]==p?w->seed_inverse[a]:0.;
#endif
            if (a >= old_rows || p >= valid[a])
                return 0.;
            if (p < ResidentColumns && a < ResidentRows)
                return resident[a * (ResidentColumns + 1) + p];
#ifdef VERTEX_DISTRIBUTED_INVERSE
            return backing[(version[a] * n + a) * n + p];
#else
            return backing[(version[a] * n + p) * n + a];
#endif
        };
        Candidate smallest = {1.e300, INT_MAX, -1};
        for (int a = t; a < active_count; a += Width) {
            double value = 0.;
            for (int h = 0; h < entry.count; h++) {
                int j = entry.col[h], p = slot[j];
                value += (p < 0 ? double(active[a] == j) : previous(p, a)) * entry.value[h];
            }
            dir[a] = value *= entry.scale;
            if (value > 1.e-10) {
                double dual = fmax(0.,basic[a]);
#ifdef VERTEX_VELOCITY_DAT
                dual += 1e-10;
#endif
                double ratio = dual / value;
                if (ratio <= 1.e300)
                    smallest = choose<true>(smallest, {ratio, basis[a], a});
            }
        }
        smallest = warp_best<true>(smallest);
        if (!lane)
            nominees[warp] = smallest;
        __syncthreads();
        if (!t) {
            for (int h = 1; h < Width / 32; h++)
                smallest = choose<true>(smallest, nominees[h]);
#ifdef VERTEX_VELOCITY_DAT
            leave=smallest;
        }
        __syncthreads();
        // Harris's second pass chooses the strongest pivot within the relaxed
        // dual ratio window. All primal rows still undergo the final check.
        Candidate strongest={-1.,INT_MAX,-1};
        for(int a=t;a<active_count;a+=Width){
            if(dir[a]>1e-10 && fmax(0.,basic[a])/dir[a]<=leave.value)
                strongest=choose<false>(strongest,{dir[a],basis[a],a});
        }
        strongest=warp_best<false>(strongest);
        if(!lane) nominees[warp]=strongest;
        __syncthreads();
        if(!t){
            smallest=nominees[0];
            for(int h=1;h<Width/32;++h) smallest=choose<false>(smallest,nominees[h]);
#endif
            leave = smallest;
            if (smallest.id != INT_MAX) {
                int j = active[smallest.owner];
                if (slot[j] < 0) {
                    slot[j] = total_slots;
                    touched[total_slots++] = j;
                }
            }
        }
        __syncthreads();
        if (leave.id == INT_MAX) {
#if defined(VERTEX_VELOCITY_DAT) || defined(VERTEX_SPATIAL_ROWS)
            // Near-parallel contact rows amplify roundoff in incremental losses.
            // Reconstruct the basic primal point from the unshifted bounds before
            // treating an apparently violated row as proof of infeasibility.
            if (!repriced_basis) {
                for (int a = t; a < active_count; a += Width) {
                    int id = basis[a];
                    double bound = 0.;
                    if (slot[active[a]] >= 0) {
                        if (id >= q.rows()) {
                            bound = id < q.rows() + n ? q.cap(w->variable[id - q.rows()]) : 0.;
                        } else {
                            NativeRow row(q, id);
                            bound = row.bound;
                            double norm = 0.;
                            for (int h = 0; h < row.len; ++h) {
                                int j;
                                double v = row.term(q, h, j);
                                if (!v) continue;
                                int col = map[j];
                                if (col >= 0) norm = fmax(norm, fabs(v));
                                if (col < 0 || slot[col] < 0)
                                    bound -= v * q.cap(j);
                            }
                            bound /= norm;
                        }
                    }
                    dir[a] = bound;
                }
                __syncthreads();
                for (int p = t; p < slots; p += Width) {
                    double value = 0.;
                    for (int a = 0; a < active_count; ++a)
                        value = fma(previous(p, a), dir[a], value);
                    loss[touched[p]] = q.cap(w->variable[touched[p]]) - value;
                    changed[touched[p]] = 1;
                }
                __syncthreads();
#ifdef VERTEX_SPATIAL_ROWS
                if (!t) changed_columns = ~0u;
                __syncthreads();
#endif
                repriced_basis = true;
                ++repricings;
                continue;
            }
#endif
            if (!b && !t)
                w->status = 2;
            break;
        }
#if defined(VERTEX_VELOCITY_DAT) || defined(VERTEX_SPATIAL_ROWS)
        repriced_basis = false;
#endif
        int l = leave.owner, before = slots;
        slots = total_slots;
        double d = dir[l], step = basic[l] / d;
        for (int p = t; p < slots; p += Width)
            pivot[p] = (p == before ? 1. : previous(p, l)) / d;
        __syncthreads();
        // Changed inverse rows publish into their alternate bank. Other blocks can
        // finish reading the old bank until the next pricing barrier.
#ifdef VERTEX_DISTRIBUTED_INVERSE
        for (int a = warp; a < min(active_count, ResidentRows); a += Width / 32) {
            if (dir[a] == 0. && a != l)
                continue;
            for (int p = lane; p < min(slots, ResidentColumns); p += 32) {
                double was = p == before ? double(a == l) : previous(p, a);
                resident[a * (ResidentColumns + 1) + p] = a == l ? pivot[p] : was - dir[a] * pivot[p];
            }
        }
        // Each spill row has one writer warp in the grid. The next pricing
        // barrier completes these stores before any block reads the new inverse.
        for (int a = b * (Width / 32) + warp; a < active_count; a += blocks * (Width / 32)) {
            if (dir[a] == 0. && a != l)
                continue;
            int first_col = a < ResidentRows ? ResidentColumns : 0;
            for (int p = first_col + lane; p < slots; p += 32) {
                double was = p == before ? double(a == l) : previous(p, a);
                backing[((1 - version[a]) * n + a) * n + p] = a == l ? pivot[p] : was - dir[a] * pivot[p];
            }
        }
#else
        for (int a = warp; a < active_count; a += Width / 32) {
            if (dir[a] == 0. && a != l)
                continue;
            for (int p = lane; p < slots; p += 32) {
                bool local = p < ResidentColumns && a < ResidentRows;
                if (!local && b)
                    continue;
                double was = p == before ? double(a == l) : previous(p, a);
                double next = a == l ? pivot[p] : was - dir[a] * pivot[p];
                if (local)
                    resident[a * (ResidentColumns + 1) + p] = next;
                else
                    backing[((1 - version[a]) * n + p) * n + a] = next;
            }
        }
#endif
#ifdef VERTEX_SPATIAL_ROWS
        if (!t) changed_columns = 0;
#endif
        __syncthreads();
        for (int a = t; a < active_count; a += Width) {
            if (dir[a] != 0. || a == l) {
                version[a] ^= 1;
                valid[a] = slots;
            }
            if (a == l) {
                basis[a] = entering;
                basic[a] = step;
            } else
                basic[a] -= step * dir[a];
        }
        for (int p = t; p < slots; p += Width) {
            int j = touched[p];
            double old = loss[j], v = old + gain * pivot[p];
            changed[j] = v != old;
#ifdef VERTEX_SPATIAL_ROWS
            if (v != old) atomicOr(&changed_columns, 1u << (j % 32));
#endif
            loss[j] = v;
        }
        __syncthreads();
    }
    if (!b) {
        if (!t) {
            w->steps = iter+seeded;
#if defined(VERTEX_VELOCITY_DAT) || defined(VERTEX_SPATIAL_ROWS)
            w->steps -= repricings;
#endif
            w->stop = iter+seeded < 1024;
            if (iter+seeded == 1024)
                w->status = 3;
        }
        for (int i = t; i < n; i += Width) {
            int j = w->variable[i];
            double u = q.cap(j), v = u - loss[i];
            if (!isfinite(v) || v < -box_publish_tol || v > u + box_publish_tol)
                atomicCAS(&w->status, 0, 5);
            x[j] = float(fmin(u, fmax(0., v)));
        }
    }
}
#ifdef VERTEX_SPATIAL_ROWS
#include "maximal_scalar/spatial_components.cuh"
#endif
#ifdef VERTEX_RESIDENT_TABLEAU
__device__ void certify_result(Input q, Work *w, const float *x, int *status, double tolerance)
#else
SIMPLEX_STAGE void certify(Input q, Work *w, const float *x, int *status, double tolerance)
#endif
{
    q.resolve();
#ifdef VERTEX_SPATIAL_ROWS
    // The subset kernel already checked the published FP32 values on all rows.
    if(w->stop==2)return;
#endif
    if (status[2] || w->status)
        return;
#ifdef VERTEX_VELOCITY_DAT
    if(!w->tight) return; // Original upper corner checked by velocity_endpoint.
#endif
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < max(q.rows(), q.points + 9);
         i += gridDim.x * blockDim.x) {
        if (i < q.rows()) {
            Row row = load(q, i);
            double d = -row.bound;
            for (int k = 0; k < row.size; k++)
                d += row.val[k] * x[row.col[k]];
            if (!isfinite(d) || d > tolerance)
                atomicCAS(&w->status, 0, 4);
        }
        if (i < q.points + 9 && !(x[i] >= 0 && x[i] <= q.cap(i)))
            atomicCAS(&w->status, 0, 5);
    }
}
#if defined(VERTEX_RESIDENT_TABLEAU) || defined(VERTEX_SPATIAL_ROWS)
__device__ void publish_result(Input q, Work *w, const float *x, float *joint, float *soft, int *status,
                        int *stats)
#else
SIMPLEX_STAGE void publish(Input q, Work *w, const float *x, float *joint, float *soft, int *status,
                        int *stats)
#endif
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!i && !status[2]) {
        atomicMax(stats + 1, w->n);
        atomicMax(stats + 2, w->steps);
#ifndef VERTEX_CARTESIAN_DAT
        atomicAdd(stats + 3, 1);
#endif
        if (w->status) {
            stats[0] = w->status;
            stats[4] = w->n;
            stats[5] = w->steps;
            atomicOr(status + 2, 32);
        }
    }
    if (w->status || status[2])
        return;
    for (; i < q.points + 9; i += blockDim.x * gridDim.x) {
        if (i < 9)
            joint[i] = x[i];
        else
#ifdef VERTEX_VELOCITY_DAT
            soft[i - 9] = x[i]*q.unit_scale[i-9];
#else
            soft[i - 9] = x[i];
#endif
    }
}
#ifdef VERTEX_SPATIAL_ROWS
__global__ void publish(Input q,Work *w,const float *x,float *joint,float *soft,int *status,int *stats) {
    publish_result(q,w,x,joint,soft,status,stats);
}

__global__ void subset_front(Input q,Work *w,int *map,float *x,Compact c,unsigned *masks,double *backing,
                             float *joint,float *soft,int *status,int *stats,double tolerance,cudaGraphConditionalHandle handle) {
    auto grid=cg::this_grid();
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(!t){w->n=w->steps=w->stop=w->status=w->tight=0;}
    for(int j=t;j<q.points+9;j+=gridDim.x*blockDim.x)map[j]=0;
    grid.sync();
    spatial_subset(q,w,map,x,c,masks,backing,tolerance);
    grid.sync();
    bool complete=w->stop==2;
    if(complete)publish_result(q,w,x,joint,soft,status,stats);
    if(!t)cudaGraphSetConditional(handle,!complete);
}

extern "C" int spatial_subset_front(Input q,Work *w,int *map,float *x,int *offset,int *kept,unsigned *masks,
        double *backing,float *joint,float *soft,int *status,int *stats,double tolerance,
        unsigned long long handle,cudaStream_t stream) {
    Compact c={offset,kept};
    void *args[]={&q,&w,&map,&x,&c,&masks,&backing,&joint,&soft,&status,&stats,&tolerance,&handle};
    return cudaLaunchCooperativeKernel((const void*)subset_front,Groups,Width,args,0,stream);
}

extern "C" int spatial_subset_finish(Input q,Work *w,int *map,float *x,int *offset,int *kept,unsigned *masks,
        double *backing,float *joint,float *soft,int *status,int *stats,double tolerance,cudaStream_t stream) {
    Compact c={offset,kept};
    void *closure[]={&q,&w,&map};
    auto err=cudaLaunchCooperativeKernel((const void*)close_movable_columns,Groups,Width,closure,0,stream);
    if(err!=cudaSuccess)return err;
    number<<<1,128,0,stream>>>(q,w,map,x);
    select_rows<<<32,128,0,stream>>>(q,w,map,masks);
    void *groups[]={&q,&w,&map,&x,&c,&masks,&backing};
    err=cudaLaunchCooperativeKernel((const void*)solve_spatial_groups,Groups,Width,groups,0,stream);
    if(err!=cudaSuccess)return err;
    void *args[]={&q,&w,&c,&x,&map,&masks,&backing};
    err=cudaLaunchCooperativeKernel((const void*)simplex,Groups,Width,args,simplex_dynamic_bytes,stream);
    if(err!=cudaSuccess)return err;
    certify<<<32,128,0,stream>>>(q,w,x,status,tolerance);
    publish<<<(q.points+136)/128,128,0,stream>>>(q,w,x,joint,soft,status,stats);
    return cudaGetLastError();
}
#endif
#ifdef VERTEX_RESIDENT_TABLEAU
SIMPLEX_STAGE void certify(Input q, Work *w, const float *x, int *status, double tolerance) {
    certify_result(q, w, x, status, tolerance);
}
SIMPLEX_STAGE void publish(Input q, Work *w, const float *x, float *joint, float *soft, int *status, int *stats) {
    publish_result(q, w, x, joint, soft, status, stats);
}
__global__ void table_complete(Input q, Work *w, float *x, double *exchange, const int *layout,
                               float *joint, float *soft, int *status, int *stats, double tolerance) {
    auto grid = cg::this_grid();
    if (!table_solve(q, w, x, exchange, layout, tolerance)) {
        grid.sync();
        certify_result(q, w, x, status, tolerance);
        grid.sync();
    }
    publish_result(q, w, x, joint, soft, status, stats);
}
#endif
#ifdef VERTEX_CARTESIAN_DAT
#include "maximal_scalar/cartesian_blocks.cuh"
// Check the original box endpoint once per primitive pair. All four endpoint
// inequalities share the same normal and contributions. An admissible box
// endpoint attains the LP objective upper bound.
__device__ void box_endpoint(Input q, Work *w, int *map, float *x, float *soft, int *stats, double *backing) {
    int i=blockIdx.x*blockDim.x+threadIdx.x, stride=blockDim.x*gridDim.x;
    q.resolve();
    if(i<32 && i>=gridDim.x)w->needs_solve[i]=0;
    for(int j=i;j<q.points+9;j+=stride) {
        map[j]=0; x[j]=q.cap(j);
        if(j>=9){soft[j-9]=q.caps[j-9]; q.presolved_caps[j-9]=q.caps[j-9];}
    }
    for(int j=i;j<N;j+=stride) w->proposal[j]=0;
    #ifdef VERTEX_POINT_WARM
    if(!i){w->warm_steps=0;w->warm_result=0;}
#endif
    if(!i){ w->n=w->steps=w->status=w->stop=0; w->tight=1; atomicAdd(stats+3,1); }
    if(try_point_solve && supports_blocks(q)){
        auto *lp=block_lp(backing);
#ifdef VERTEX_WARM_REBASE
        if(!i)lp->potentially_active=0;
#endif
        if(i<q.soft_points)lp->count[i]=0;
        if(i<BodyCorners)lp->invalid[i]=0;
        if(i<2)lp->upper[i]=__double_as_longlong(double(q.caps[3*q.soft_points+i]));
    }
    bool violated=false;
    for(int e=i;e<q.contacts;e+=stride) {
        const int *pair=q.pairs+5*e; const float *c=q.coeff+8*e;
        double contribution[4];
        bool edge=pair[0]!=0;
        for(int a=0;a<4;++a){
            int v=pair[1+a];
#ifdef VERTEX_BODY_XYZ
            int owner=v<q.soft_points?v:q.soft_points+q.owner[v];
            {
#else
            if(v>=q.soft_points) contribution[a]=-double(c[4+a])*q.caps[3*q.soft_points+q.owner[v]];
            else {
                int owner=v;
#endif
                double d=0.; float sign=(edge ? a<2 : a==0)?-1.f:1.f;
                for(int k=0;k<3;++k) d+=double(__fmul_ru(sign*q.normal[e*q.geometry_stride+k],q.delta[3*v+k]))*q.caps[3*owner+k];
                contribution[a]=d;
            }
        }
        for(int h=0;h<(edge?4:3);++h) {
            int a=edge?h/2:0, b=edge?2+h%2:h+1;
            violated |= !(contribution[a]+contribution[b]<=double(q.gamma)*c[h]);
        }
    }
    int need=__syncthreads_or(violated);
    if(!threadIdx.x) w->needs_solve[blockIdx.x]=need;
}

#ifdef VERTEX_POINT_WARM
#include "maximal_scalar/cartesian_warm.cuh"
extern "C" int warm_offset(){return offsetof(Work,warm_steps);}
#ifdef VERTEX_WARM_REBASE
extern "C" int objective_offset(){return offsetof(BlockLP,upper_objective);}
#endif
#endif
#ifdef VERTEX_POINT_WARM
__device__ bool try_warm(Input q, Work *w, double *backing, float *soft, int *stats, double tolerance) {
    int chosen=-1;
    if(supports_blocks(q)){
        auto lp=block_lp(backing);
#ifdef VERTEX_WARM_REBASE
        for(int c=0;c<BodyCorners;++c)
            if((lp->invalid[c]==4 || lp->invalid[c]==8) &&
               (chosen<0 || lp->upper_objective[c]<lp->upper_objective[chosen]))
                chosen=c;
#else
        if(lp->invalid[3]==8)chosen=3;
#endif
    }
    if(chosen>=0){
        if(repair_point_basis(q,w,backing,soft,tolerance,chosen)){
#ifdef VERTEX_REPAIR_PLACEMENT
            if(!threadIdx.x){
                unsigned sm;
                asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
                w->variable[blockIdx.x]=int(sm);
            }
#endif
            if(!blockIdx.x && !threadIdx.x){
                atomicMax(stats+1,q.points);
                atomicMax(stats+2,w->warm_steps);
            }
            return true;
        }
        cg::this_grid().sync();
    }
    return false;
}
#endif
// Resident CTAs stop together after the box test. Reuse them across the
// point problems and certificates on constrained calls.
__global__ void point_frontend(Input q,Work *w,int *map,float *x,float *soft,int *stats,double *backing,double tolerance){
#ifdef VERTEX_POINT_WARM
    q.resolve();
#endif
    auto grid=cg::this_grid();
    box_endpoint(q,w,map,x,soft,stats,backing);
    grid.sync();
    if(!needs_global(w)||!supports_blocks(q))return;
    partition_points(q,w,map,backing);
    if(!try_point_solve)return;
    grid.sync();
    int warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    int warps=gridDim.x*blockDim.x/32;
    // Test the full rigid endpoint first. When its dual and primal bounds
    // agree it is globally optimal and no other rigid corner needs a solve.
    for(int batch=0;batch<2;++batch){
        int first=batch?1:0, end=batch?BodyCorners:1;
        for(int task=first*q.soft_points+warp;task<end*q.soft_points;task+=warps)
            solve_point(q,task/q.soft_points,task%q.soft_points,backing);
        grid.sync();
        for(int corner=first+blockIdx.x;corner<end;corner+=gridDim.x){
            dual_certificate(q,corner,backing);
            __syncthreads();
        }
        grid.sync();
        for(int corner=first;corner<end;++corner)primal_certificate(q,corner,backing,tolerance);
        if(!batch){
            grid.sync();
            if(!block_lp(backing)->invalid[0])return;
        }
    }
}
extern "C" int frontend_grid(){
    int device, sms, resident;
    auto cfg=cudaGetDevice(&device);
    if(cfg==cudaSuccess)cfg=cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device);
    if(cfg==cudaSuccess)cfg=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,point_frontend,Width,0);
    if(cfg!=cudaSuccess)return -int(cfg);
    return std::min(32,sms*resident);
}
__global__ void solve_if_needed(Input q,Work *w,int *map,float *x,Compact c,unsigned *masks,
                                double *backing,float *joint,float *soft,int *status,int *stats,double tolerance) {
    if(!needs_global(w) || status[2])return;
    if(try_point_solve && accept_certificate(q,w,backing,soft,c.kept))return;
    auto grid=cg::this_grid();
#ifdef VERTEX_POINT_WARM
    if(try_warm(q,w,backing,soft,stats,tolerance))return;
#endif
    auto timestamp=[&](int i){if(!threadIdx.x && !blockIdx.x){unsigned long long now; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));w->stage_time[i]=now;}};
    timestamp(0);
    if(!supports_blocks(q))mark(q,w,map);grid.sync();timestamp(1);
    relevant(q,w,map,masks);grid.sync();timestamp(2);
    if(!blockIdx.x)number(q,w,map,x);grid.sync();timestamp(3);
    select_rows(q,w,map,masks);grid.sync();timestamp(4);
    if(!blockIdx.x)scan_masks(q,w,masks,c,map);grid.sync();timestamp(5);
    pack_working_rows(q,w,c,map,masks,backing);grid.sync();timestamp(6);
    if(!blockIdx.x)simplex(q,w,c,x,map,masks,backing);grid.sync();timestamp(7);
    certify(q,w,x,status,tolerance);grid.sync();timestamp(8);
    publish(q,w,x,joint,soft,status,stats);
}
#endif
#ifdef VERTEX_WARM_RESIDENT
#ifdef VERTEX_REPAIR_PLACEMENT
extern "C" int repair_sm_offset(){return offsetof(Work,variable);}
#endif
extern "C" int repair_grid(){
    int device,sms,resident;
    auto e=cudaGetDevice(&device);
    if(e==cudaSuccess)e=cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device);
    if(e==cudaSuccess)e=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,solve_if_needed,Width,ResidentRows*(ResidentColumns+1)*sizeof(double));
    return e==cudaSuccess?std::min(RepairBlocks,sms*resident):-int(e);
}
#endif
#ifdef VERTEX_RESIDENT_TABLEAU
extern "C" int partition_grid(int variables,int rows,int groups,int largest){
    int device,sms,resident;
    auto e=cudaGetDevice(&device);
    if(e==cudaSuccess)e=cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device);
    if(e==cudaSuccess)e=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,table_complete,TableWidth,0);
    if(e!=cudaSuccess)return -int(e);
    int blocks=std::min(MaxTableBlocks,sms*resident);
    return variables<=TableColumns && largest<=TableWidth && groups<=blocks &&
        variables+rows<=blocks*(TableWidth/32)*RowsPerWarp ? blocks : 0;
}
extern "C" int partitioned_live(Input q,Work *w,float *x,double *exchange,const int *layout,
    float *joint,float *soft,int *status,int *stats,double tolerance,int blocks,cudaStream_t stream){
    void *args[]={&q,&w,&x,&exchange,&layout,&joint,&soft,&status,&stats,&tolerance};
    return cudaLaunchCooperativeKernel((const void*)table_complete,blocks,TableWidth,args,0,stream);
}
#endif
#ifdef VERTEX_VELOCITY_DAT
// Preserve the two Jacobi cap passes and both corner tests. The first flag
// remains independent of the scaled-corner vote until every block is done.
template <typename Group>
__device__ void mesh_bounds(Group group, Input q, Work *w, int *map, float *x, Compact c) {
    int t = group.thread_rank(), stride = group.size();
    if (!t) {
        w->n = w->steps = w->stop = w->status = w->tight = 0;
        w->candidate[0][0] = *c.kept = 0;
    }
    for (int j = t; j < q.points + 9; j += stride) {
        map[j] = 0;
        if (j < q.points)
            x[j] = q.unit_scale[j] = q.caps[j];
    }
    group.sync();
    velocity_endpoint(q, w, map, t, stride);
    group.sync();
    if (w->candidate[0][0]) {
        tighten_velocity_caps(q, q.caps, x, t, stride);
        group.sync();
        for (int j = t; j < q.points; j += stride)
            q.unit_scale[j] = x[j];
        group.sync();
        tighten_velocity_caps(q, x, q.unit_scale, t, stride);
        group.sync();
    }
    scaled_corner(q, w, t, stride);
    group.sync();
}

// With no remaining contact pairs, only the rigid columns can enter a row.
// Keep their two upper-bound iterations and all row coefficients in one CTA.
__device__ bool rigid_box_corner(Input q, Work *w, Compact c) {
    int t = threadIdx.x, first = 3 * q.ns, rigid = q.points - first;
    if (q.contacts || q.stride != 7 || rigid > Width || q.mixed > Width)
        return false;
    __shared__ float caps[2][Width];
    if (t < rigid)
        caps[0][t] = caps[1][t] = q.caps[first + t];
    __syncthreads();
    int column[7]{};
    double a[7]{}, bound = 0., residual = 0.;
    bool invalid = false;
    if (t < q.mixed) {
        bound = q.bound[t];
        residual = -bound;
#pragma unroll
        for (int k = 0; k < 7; ++k) {
            column[k] = q.ids[7*t+k] - first;
            a[k] = q.soft[7*t+k];
            if (column[k] < 0 || column[k] >= rigid) {
                invalid = true;
                break;
            }
            residual += a[k] * caps[0][column[k]];
        }
    }
    if (__syncthreads_or(invalid || !isfinite(residual)))
        return false;
    if (__syncthreads_or(residual > 0.)) {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            if (t < q.mixed) {
                double budget = bound;
#pragma unroll
                for (int k = 0; k < 7; ++k)
                    if (a[k] < 0.)
                        budget = __dadd_ru(budget, __dmul_ru(-a[k], caps[pass][column[k]]));
#pragma unroll
                for (int k = 0; k < 7; ++k)
                    if (a[k] > 0. && __dmul_rd(a[k], caps[pass][column[k]]) > budget)
                        atomicMin(reinterpret_cast<unsigned*>(&caps[1-pass][column[k]]),
                                  __float_as_uint(__double2float_ru(__ddiv_ru(fmax(0.,budget), a[k]))));
            }
            __syncthreads();
        }
    }
    residual = -bound;
    double scale = 0.;
    if (t < q.mixed) {
#pragma unroll
        for (int k = 0; k < 7; ++k) {
            int j = column[k];
            double value = a[k] * fminf(caps[0][j], caps[1][j]);
            residual += value;
            scale = fmax(scale, fabs(value));
        }
    }
    if (__syncthreads_or(!isfinite(residual) || residual > 1.e-10 * scale))
        return false;
    for (int j = t; j < first; j += blockDim.x)
        q.unit_scale[j] = q.caps[j];
    if (t < rigid)
        q.unit_scale[first + t] = fminf(caps[0][t], caps[1][t]);
    if (!t) {
        w->n = w->steps = w->status = w->tight = *c.kept = 0;
        w->stop = 1;
    }
    return true;
}

#include "maximal_scalar/mesh_pair_selection.cuh"

struct MeshSelection {
    const int *raw_count;
    int *count;
    int capacity;
    unsigned *workspace;
    int *indices, *selected;
};

// Reserve one CTA for the rigid upper corner while the others test the mesh.
// Once every CTA has voted, an empty list needs no scatter or full LP.
__device__ bool select_mesh_corner(Input q, Work *w, Compact c, MeshSelection input) {
    int b=blockIdx.x, blocks=max(1,int(gridDim.x)-1);
    int n=min(*input.raw_count,input.capacity), chunks=(input.capacity+7)/8;
    unsigned *flags=input.workspace;
    int *offsets=reinterpret_cast<int*>(flags+chunks), *totals=offsets+chunks;
    if (!b && !threadIdx.x)
        *input.count=n;
    if (b < blocks)
        flag_velocity_pairs(n,b,blocks,q.pairs,q.normal,q.coeff,q.delta,q.point_modes,q.ns,
                            q.normal_stride,q.gamma,flags,offsets,totals);
    if (b == gridDim.x-1) {
        q.mixed=*q.mixed_count;
        q.contacts=0;
        bool corner=rigid_box_corner(q,w,c);
        if (!threadIdx.x)
            w->candidate[1][0]=corner;
    }
    auto grid=cg::this_grid();
    grid.sync();
    int base=0, total=0;
    for(int k=0;k<blocks;++k) {
        int count=totals[k];
        if (k<b) base+=count;
        total+=count;
    }
    if (!b && !threadIdx.x)
        *input.selected=total;
    if (!total && w->candidate[1][0])
        return true;
    if (total && b<blocks)
        scatter_velocity_pairs(n,b,blocks,base,input.indices,flags,offsets);
    grid.sync();
    return false;
}

__global__ void mesh_frontend(Input q, Work *w, int *map, float *x, Compact c,
                              unsigned *masks, double *backing, MeshSelection selection) {
    auto grid = cg::this_grid();
    int t = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
    if (selection.count && select_mesh_corner(q,w,c,selection)) {
        for(int j=t;j<q.points+9;j+=stride)
            x[j]=1.f;
        return;
    }
    q.resolve();
    if (q.rows() <= Width && q.points + 9 <= 4 * Width) {
        if (!blockIdx.x && (selection.count || !rigid_box_corner(q, w, c)))
            mesh_bounds(cg::this_thread_block(), q, w, map, x, c);
        grid.sync();
    } else {
        mesh_bounds(grid, q, w, map, x, c);
    }
    if (!w->tight) {
        for (int j = t; j < q.points + 9; j += stride)
            x[j] = 1.f;
        return;
    }
    relevant(q, w, map);
    grid.sync();
    if (!blockIdx.x)
        number(q, w, map, x);
    grid.sync();
    select_rows(q, w, map, masks);
    grid.sync();
    if (!blockIdx.x)
        scan_masks(q, w, masks, c, map);
    grid.sync();
    mesh_certificate(q, w, c, x, masks, backing);
}

__global__ void mesh_complete(Input q, Work *w, int *map, float *x, Compact c, unsigned *masks,
                              double *backing, float *joint, float *soft, int *status,
                              int *stats, double tolerance) {
    if (w->tight) {
        simplex(q, w, c, x, map, masks, backing);
        cg::this_grid().sync();
        certify(q, w, x, status, tolerance);
        cg::this_grid().sync();
    }
    publish(q, w, x, joint, soft, status, stats);
}

static int launch_mesh(Input q,Work *w,int *map,float *x,int *offset,int *kept,unsigned *masks,
    double *backing,float *joint,float *soft,int *status,int *stats,double tolerance,int table_blocks,
    MeshSelection selection,cudaStream_t stream) {
    Compact c = {offset, kept};
    void *front_args[] = {&q, &w, &map, &x, &c, &masks, &backing, &selection};
    auto error = cudaLaunchCooperativeKernel((const void*)mesh_frontend, table_blocks, Width, front_args, 0, stream);
    if (error != cudaSuccess)
        return error;
    void *args[] = {&q, &w, &map, &x, &c, &masks, &backing, &joint, &soft, &status, &stats, &tolerance};
    return cudaLaunchCooperativeKernel((const void*)mesh_complete, table_blocks, Width, args,
                                       simplex_dynamic_bytes, stream);
}

extern "C" int solve_mesh_candidates(Input q,Work *w,int *map,float *x,int *offset,int *kept,unsigned *masks,
    double *backing,float *joint,float *soft,int *status,int *stats,double tolerance,int blocks,
    int *count,int capacity,unsigned *workspace,int *indices,int *selected,cudaStream_t stream) {
    return launch_mesh(q,w,map,x,offset,kept,masks,backing,joint,soft,status,stats,tolerance,
                       blocks,{status,count,capacity,workspace,indices,selected},stream);
}

extern "C" int frontend_grid(){
    int device,sms,resident;
    auto e=cudaGetDevice(&device);
    if(e==cudaSuccess)e=cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device);
    if(e==cudaSuccess)e=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,mesh_frontend,Width,0);
    return e==cudaSuccess?std::min(Groups,sms*resident):-int(e);
}
#endif
extern "C" int live(Input q, Work *w, int *map, float *x, int *offset, int *kept, unsigned *masks,
                    double *backing, float *joint, float *soft, int *status, int *stats, double tolerance,
                    cudaStream_t stream
#ifdef VERTEX_VELOCITY_DAT
                    ,int table_blocks
#endif
#ifdef VERTEX_CARTESIAN_DAT
                    ,int frontend_blocks
#ifdef VERTEX_WARM_RESIDENT
                    ,int repair_blocks
#endif
#endif
                    ) {
#ifdef VERTEX_CARTESIAN_DAT
    void *front_args[]={&q,&w,&map,&x,&soft,&stats,&backing,&tolerance};
    auto e=cudaLaunchCooperativeKernel((const void*)point_frontend,frontend_blocks,Width,front_args,0,stream);
    if(e!=cudaSuccess)return e;
    Compact c={offset,kept};
    void *args[]={&q,&w,&map,&x,&c,&masks,&backing,&joint,&soft,&status,&stats,&tolerance};
#ifndef VERTEX_WARM_RESIDENT
    const int repair_blocks=Groups;
#endif
    return cudaLaunchCooperativeKernel((const void*)solve_if_needed,repair_blocks,Width,args,
                                       ResidentRows*(ResidentColumns+1)*sizeof(double),stream);
#elif defined(VERTEX_VELOCITY_DAT)
    return launch_mesh(q,w,map,x,offset,kept,masks,backing,joint,soft,status,stats,tolerance,
                       table_blocks,{},stream);
#else
    cudaMemsetAsync(&w->n, 0, 5 * sizeof(int), stream);
    cudaMemsetAsync(map, 0, (q.points + 9) * sizeof(int), stream);
    Compact c = {offset, kept};
#ifdef VERTEX_SPATIAL_ROWS
    void *restricted_args[]={&q,&w,&map,&x,&c,&masks,&backing,&tolerance};
    auto restricted_error=cudaLaunchCooperativeKernel((const void*)try_spatial_subset,Groups,Width,restricted_args,0,stream);
    if(restricted_error!=cudaSuccess)return restricted_error;
    return spatial_subset_finish(q,w,map,x,offset,kept,masks,backing,joint,soft,status,stats,tolerance,stream);
#else
    mark<<<32, 128, 0, stream>>>(q, w, map);
    relevant<<<32, 128, 0, stream>>>(q, w, map);
    number<<<1, 128, 0, stream>>>(q, w, map, x);
    select_rows<<<32, 128, 0, stream>>>(q, w, map, masks);
    scan_masks<<<1, 128, 0, stream>>>(q, w, masks, c, map);
    void *args[] = {&q, &w, &c, &x, &map, &masks, &backing};
    auto error =
        cudaLaunchCooperativeKernel((const void *)simplex, Groups, Width, args,
                                    simplex_dynamic_bytes, stream);
    if (error != cudaSuccess)
        return error;
    certify<<<32, 128, 0, stream>>>(q, w, x, status, tolerance);
    publish<<<(q.points + 9 + 127) / 128, 128, 0, stream>>>(q, w, x, joint, soft, status, stats);
    return cudaGetLastError();
#endif
#endif
}
extern "C" int work_bytes() {
#ifdef VERTEX_CARTESIAN_DAT
    auto e = cudaFuncSetAttribute(solve_if_needed,
#elif defined(VERTEX_VELOCITY_DAT)
    auto e = cudaFuncSetAttribute(mesh_complete,
#else
    auto e = cudaFuncSetAttribute(simplex,
#endif
 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  simplex_dynamic_bytes);
    return e == cudaSuccess ? int(sizeof(Work)) : -int(e);
}
#ifdef VERTEX_VELOCITY_DAT
extern "C" int point_exchange_bytes(int points){return int(mesh_exchange_bytes(points));}
#elif defined(VERTEX_CARTESIAN_DAT)
extern "C" int point_exchange_bytes(int points){return int(cartesian_exchange_bytes(points));}
extern "C" int cert_offset(){return offsetof(Work,cert_reason);}
extern "C" int timer_offset(){return offsetof(Work,stage_time);}
extern "C" int seed_offset(){return offsetof(Work,seed_rows);}
#endif
extern "C" int exchange_bytes() { return 2 * N * N * sizeof(double); }

#ifdef VERTEX_SPATIAL_ROWS
extern "C" int spatial_coefficient_scratch_abi() { return 1; }
#endif

#ifdef VERTEX_PIVOT_TEAM
extern "C" int pivot_team_offset(){return offsetof(Work,team);}
#endif
