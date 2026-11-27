// Rigid velocity LP rows in the same world-row/material-column layout as the mesh modes.
#include <cmath>
#include <cub/block/block_scan.cuh>
#include <cuda_runtime.h>
#include "abd_velocity.cuh"

struct SpatialSourceRows {
    const int *box, *owner, *joint_cols, *mesh_ids, *mesh_count, *pairs;
    const double *points, *modes, *joint_values, *joint_bounds, *caps;
    const float *anchor, *trial, *geometry, *coeff, *soft, *xyz, *thickness;
    const int *plane_mask;
    int *status;
    int boxes, joints, capacity, ns, stride;
    double gamma;
    float allowance, push;
};

namespace {
__device__ double dot3(const double *a, const double *b) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

// The first warp cooperates on a 3x3 inverse in shared memory.
__device__ bool inverse(const double a[3][3], double inv[3][3]) {
    int t=threadIdx.x, i=t/3, j=t%3;
    double cofactor=0.;
    if (t<9) {
        int u=(j+1)%3, v=(j+2)%3, k=(i+1)%3, l=(i+2)%3;
        cofactor=a[u][k]*a[v][l]-a[u][l]*a[v][k];
    }
    double c0=__shfl_sync(~0u,cofactor,0), c1=__shfl_sync(~0u,cofactor,3), c2=__shfl_sync(~0u,cofactor,6);
    double det=a[0][0]*c0+a[0][1]*c1+a[0][2]*c2;
    if (!(det>0.) || !isfinite(det)) return false;
    if (t<9) inv[i][j]=cofactor/det;
    __syncwarp();
    return true;
}

__device__ double attachment(const float *qa, const double *r, int axis, bool point) {
    double x=point?qa[axis]:0.;
    for (int j=0;j<3;++j) x+=double(qa[3+3*j+axis])*r[j];
    return x;
}

__device__ double motion(const float *qa, const float *qt, const double *modes, const double *r,
                         int axis, int component, bool point) {
    if (component<3) return point && component==axis ? double(qt[axis])-qa[axis] : 0.;
    return dot3(modes+9*(component-3)+3*axis,r);
}

// The transverse error uses the inverse current parent frame. G bounds its
// change over the entire unit box. rho < 1 permits the Neumann-series bound.
__device__ bool transverse_map(const float *qa,const double *modes,const double *frame,const double sep[3],
                               double inv[3][3],double local[3],double material[3],double gain[3]) {
    __shared__ double f[3][3], radius[3][3], correction[3][3], residual[3];
    int t=threadIdx.x, i=t/3, j=t%3;
    if (t<9) {
        f[i][j]=attachment(qa,frame+3+3*j,i,false);
        double r=0.;
        for (int m=0;m<4;++m) r+=fabs(modes[9*m+3*i+j]);
        radius[i][j]=r;
    }
    __syncwarp();
    if (!inverse(f,inv)) return false;
    if (t<3) local[t]=dot3(inv[t],sep);
    if (t<9) {
        double g=0.;
        for (int k=0;k<3;++k) for (int h=0;h<3;++h)
            g+=fabs(inv[i][k])*radius[k][h]*fabs(frame[3+3*j+h]);
        correction[i][j]=g;
        f[i][j]=double(i==j)-g;
    }
    __syncwarp();
    bool valid=true;
    if (t<3) {
        double a=0., r=0.;
        for (int k=0;k<3;++k) {
            a+=frame[3+3*k+t]*local[k];
            r+=correction[t][k];
        }
        material[t]=a;
        residual[t]=r;
        valid=r<1.;
    }
    __syncwarp();
    if (!__all_sync(~0u,valid)) return false;
    if (!inverse(f,correction)) return false;
    if (t<3) gain[t]=dot3(correction[t],residual);
    return true;
}

// Original Cramer polynomial for the scalar-direction comparison. Only a
// common body factor traces the matrix chord used in this certificate.
__device__ void scalar_slide_row(const float *pa,const float *pt,const float *ca,const float *ct,
        const double *pf,const double *cf,int k,double sign,double *out,int *status) {
    double axis[3][3], da[3][3], sep[3], dp[3], dc[3];
    for(int i=0;i<3;++i) {
        double p=attachment(pa,pf,i,true), c=attachment(ca,cf,i,true);
        sep[i]=c-p; dp[i]=attachment(pt,pf,i,true)-p; dc[i]=attachment(ct,cf,i,true)-c;
        for(int j=0;j<3;++j) {
            axis[j][i]=attachment(pa,pf+3+3*j,i,false);
            da[j][i]=attachment(pt,pf+3+3*j,i,false)-axis[j][i];
        }
    }
    double det[4]{}, pure[4]{}, mixed[3]{};
    for(int i=0;i<3;++i) {
        int x=(i+1)%3,y=(i+2)%3;
        for(int pass=0;pass<2;++pass) {
            int j=pass?(k+1)%3:1, h=pass?(k+2)%3:2;
            double poly[3]={axis[j][x]*axis[h][y]-axis[j][y]*axis[h][x],
                (da[j][x]*axis[h][y]-da[j][y]*axis[h][x])+(axis[j][x]*da[h][y]-axis[j][y]*da[h][x]),
                da[j][x]*da[h][y]-da[j][y]*da[h][x]};
            for(int degree=0;degree<3;++degree) {
                double v=poly[degree];
                if(pass) {
                    pure[degree]+=v*sep[i]; pure[degree+1]-=v*dp[i]; mixed[degree]+=sign*v*dc[i];
                } else {
                    det[degree]+=v*axis[0][i]; det[degree+1]+=v*da[0][i];
                }
            }
        }
    }
    if (!(det[0]+fmin(0.,det[1])+fmin(0.,det[2])+fmin(0.,det[3])>0.)) {
        atomicOr(status+2,32); return;
    }
    double limit=fmax(.0001/sqrt(2.),fabs(pure[0]/det[0]));
    for(int j=0;j<4;++j) pure[j]=sign*pure[j]-limit*det[j];
    out[0]=pure[1]+fmax(0.,pure[2])+fmax(0.,pure[3]);
    out[1]=mixed[0];
    for(int j=1;j<=2;++j) {
        double a=fmax(0.,mixed[j])/(j+1);
        out[0]+=j*a; out[1]+=a;
    }
    out[2]=fmax(0.,-pure[0]);
}

// Per joint: parent, child, prismatic flag, first output row. The frame
// table holds a material point followed by three material axes on each side.
__global__ void joint_rows(const float *anchor,const float *trial,const double *all_modes,const int *joint,
                           const double *frames,int *status,double *values,double *bounds,bool scalar_slide) {
    int t=threadIdx.x, j=blockIdx.x;
    __shared__ double sep[3], inv[3][3], local[3], material[3], gain[3], transverse[3][14];
    __shared__ bool valid;
    __shared__ double scalar[4][3];
    const int *desc=joint+4*j;
    const double *pf=frames+24*j, *cf=pf+12;
    const float *pa=anchor+12*desc[0], *ca=anchor+12*desc[1];
    const double *pm=all_modes+36*desc[0], *cm=all_modes+36*desc[1];
    bool slide=desc[2]!=0;
    if (t<32) {
        if (t<3) sep[t]=attachment(ca,cf,t,true)-attachment(pa,pf,t,true);
        __syncwarp();
        bool ok=!slide || scalar_slide || transverse_map(pa,pm,pf,sep,inv,local,material,gain);
        if (!t) {
            valid=ok;
            if (!ok) atomicOr(status+2,32);
        }
    }
    __syncthreads();
    if (!valid) return;
    if (slide && scalar_slide && t<4)
        scalar_slide_row(pa,trial+12*desc[0],ca,trial+12*desc[1],pf,cf,t/2,t%2?1.:-1.,scalar[t],status);
    if (slide && !scalar_slide && t<14) {
        bool child=t>=7;
        double net[3];
        for (int i=0;i<3;++i) {
            net[i]=child ? motion(ca,trial+12*desc[1],cm,cf,i,t-7,true)
                         : -motion(pa,trial+12*desc[0],pm,pf,i,t,true)
                           -motion(pa,trial+12*desc[0],pm,material,i,t,false);
        }
        for (int i=0;i<3;++i) transverse[i][t]=dot3(inv[i],net);
    }
    __syncthreads();
    int rows=slide?42:12;
    for (int entry=t;entry<rows*14;entry+=blockDim.x) {
        int row=entry/14, col=entry%14;
        double a, rhs;
        if (slide && row<24 && scalar_slide) {
            a=row>=4?0.:col==0?scalar[row][0]:col==7?scalar[row][1]:0.;
            rhs=row<4?scalar[row][2]:0.;
        } else if (slide && row<24) {
            int i=row/12, k=(row%6)/2;
            int sign=(row/6)%2?1:-1, other=row%2?1:-1;
            a=sign*transverse[i][col]+other*gain[i]*transverse[k][col];
            rhs=fmax(fabs(local[i]),.0001/sqrt(2.))-sign*local[i];
        } else {
            int r=slide?row-24:row, axis=r%3, sign=r%6<3?1:-1;
            bool point=!slide && r<6, child=col>=7;
            int off=point?0:3+3*(slide?r/6:2);
            double residual=point?sep[axis]:attachment(ca,cf+off,axis,false)-attachment(pa,pf+off,axis,false);
            a=sign*(child?motion(ca,trial+12*desc[1],cm,cf+off,axis,col-7,point)
                         :-motion(pa,trial+12*desc[0],pm,pf+off,axis,col,point));
            rhs=fmax(fabs(residual),(point?.0001:.01)/sqrt(3.))-sign*residual;
        }
        values[14*desc[3]+entry]=a;
        if (!col) bounds[desc[3]+row]=rhs;
    }
}
// Convert physical box factors to unit variables. The native plane pass supplies
// the vertical cloth cap; each movable body contributes seven equal objective terms.
__device__ void write_box_cost(int v,const float *soft, const float *plane, const int *fixed,
                                  int ns, int nb, double *caps, float *packed) {
    int n = 3 * ns + 7 * nb;
    if (v >= ns + nb) return;
    if (v < ns) {
        const float *d = soft + 3 * v;
        double norm = double(d[0])*d[0] + double(d[1])*d[1] + double(d[2])*d[2];
        for (int k = 0; k < 3; ++k) {
            int j = 3*v + k;
            double cap = k == 2 ? plane[v] : 1.;
            caps[j] = cap;
            packed[n + 9 + j] = norm ? float((double(d[k])*d[k]/norm)*cap) : 0.f;
        }
    } else {
        int b = v - ns;
        double cap = fixed[b] ? 0. : 1.;
        for (int k = 0; k < 7; ++k) {
            int j = 3*ns + 7*b + k;
            caps[j] = cap;
            packed[n + 9 + j] = float(cap / 7.);
        }
    }
}

__global__ void velocity_box_cost(const float *soft, const float *plane, const int *fixed,
                                  int ns, int nb, double *caps, float *packed) {
    write_box_cost(blockIdx.x*blockDim.x+threadIdx.x,soft,plane,fixed,ns,nb,caps,packed);
}

// The vertex box bounds all admissible velocity factors, including rigid motion.
// Keep one bit per endpoint row and compact in the original VT/EE order.
__global__ void vertex_chords(const float *a, const float *t, const double *modes,
    const int *owners, const double *points, const float *soft, int ns, int nv, double *chord) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3*nv) return;
    int v = i/3, axis = i%3;
    if (v < ns) {
        chord[i] = soft[i];
        return;
    }
    int b = owners[v];
    double d = 0.;
    for (int k=0; k<7; ++k)
        d += motion(a+12*b, t+12*b, modes+36*b, points+3*(v-ns), axis, k, true);
    chord[i] = d;
}

// Each warp owns a consecutive run of ballot words. The last word can
// contain fewer than eight pairs. Only the final total survives between calls.
constexpr int endpoint_threads=128, endpoint_blocks=128;

__device__ int words_per_warp(int count,int capacity) {
    int words=(min(max(0,count),capacity)+7)/8;
    int warps=gridDim.x*(blockDim.x/32);
    return (words+warps-1)/warps;
}

__global__ void endpoint_masks(const int *pairs, const float *geometry, const float *coeff,
    const double *chord, int ns, const int *live_count, int capacity, int stride, double gamma,
    unsigned *masks, int *prefix, int *totals, int *status) {
    int thread=blockIdx.x*blockDim.x+threadIdx.x, warp=thread/32, lane=thread%32;
    int count=*live_count;
    if (!thread && (count<0 || count>capacity)) atomicOr(status+2,32);
    count=min(max(count,0),capacity);
    int span=words_per_warp(count,capacity), total=0;
    int end=min((warp+1)*span,(count+7)/8);
    for (int word=warp*span;word<end;++word) {
        int i=8*word+lane/4,h=lane%4;
        bool keep=false;
        if(i<count) {
            const int *p = pairs+5*i;
            bool edge = p[0] != 0;
            if (edge || h < 3) {
                int a=p[1+(edge?h/2:0)], b=p[1+(edge?2+h%2:h+1)];
                double limit = gamma*coeff[8*i+h];
                if (a>=ns || b>=ns) limit=fmax(0.,limit-8e-7);
                double top=0.;
                for(int k=0;k<3;++k) {
                    double normal=geometry[stride*i+k];
                    double da=chord[3*a+k];
                    double db=chord[3*b+k];
                    top=__dadd_ru(top,__dadd_ru(fmax(0.,__dmul_ru(-normal,da)),
                                               fmax(0.,__dmul_ru(normal,db))));
                }
                keep = top > limit-1.e-14;
            }
        }
        unsigned bits=__ballot_sync(~0u,keep);
        if(!lane) {masks[word]=bits;prefix[word]=total;}
        total+=__popc(bits);
    }
    if(!lane) totals[warp]=total;
}

__global__ void scan_endpoint_segments(int *totals,int warps,int *selected) {
    using Scan=cub::BlockScan<int,endpoint_threads>;
    __shared__ typename Scan::TempStorage shared;
    int sum=0;
    for(int base=0;base<warps;base+=blockDim.x) {
        int i=base+threadIdx.x,offset,aggregate;
        Scan(shared).ExclusiveSum(i<warps?totals[i]:0,offset,aggregate);
        if(i<warps) totals[i]=sum+offset;
        sum+=aggregate;
        __syncthreads();
    }
    if(!threadIdx.x)*selected=sum;
}

__global__ void write_endpoints(const unsigned *masks,const int *prefix,const int *totals,
                                const int *live_count,int capacity,int id_capacity,int *ids,int *status) {
    int thread=blockIdx.x*blockDim.x+threadIdx.x,warp=thread/32,lane=thread%32;
    int count=min(max(0,*live_count),capacity),span=words_per_warp(count,capacity);
    int end=min((warp+1)*span,(count+7)/8);
    for(int word=warp*span;word<end;++word){
        unsigned bits=masks[word],bit=1u<<lane;
        if(bits&bit) {
            int index=totals[warp]+prefix[word]+__popc(bits&(bit-1));
            if(index<id_capacity) ids[index]=32*word+lane;
            else atomicOr(status+2,32);
        }
    }
}

__device__ double endpoint_value(int v, int mode, int ns, const float *normal,
    const float *a, const float *t, const double *modes, const int *owners,
    const double *points, const float *soft, int &col,const double *point_modes=nullptr) {
    double value=0.;
    col=0;
    if (v<ns && mode<3) {
        col=3*v+mode;
        value=double(normal[mode])*soft[3*v+mode];
    } else if (v>=ns) {
        int b=owners[v];
        col=3*ns+7*b+mode;
        for(int axis=0;axis<3;++axis)
            value+=double(normal[axis])*(point_modes && mode>=3 ? point_modes[12*(v-ns)+4*axis+mode-3] : motion(a+12*b,t+12*b,modes+36*b,
                                                            points+3*(v-ns),axis,mode,true));
    }
    return value;
}

__global__ void endpoint_rows(const int *ids, const int *count, int capacity, const int *pairs,
    const float *geometry, const float *coeff, int stride, double gamma, const float *a, const float *t,
    const double *modes, const int *owners, const double *points, const float *soft, int ns,
    int *columns, double *values, double *bounds) {
    int i=blockIdx.x*blockDim.x+threadIdx.x, row=i/14;
    if (row >= min(*count,capacity)) return;
    int source=ids[row], pair=source/4, h=source%4, slot=i%14, mode=slot%7;
    const int *p=pairs+5*pair;
    bool edge=p[0]!=0;
    int left=p[1+(edge?h/2:0)], right=p[1+(edge?2+h%2:h+1)];
    int v=slot<7?left:right;
    int col;
    double value=endpoint_value(v,mode,ns,geometry+stride*pair,a,t,modes,owners,points,soft,col);
    columns[i]=col;
    values[i]=slot<7?-value:value;
    if (!slot) {
        double limit=gamma*coeff[8*pair+h];
        bounds[row]=(left>=ns || right>=ns)?fmax(0.,limit-8e-7):limit;
    }
}

// Match the native horizontal-plane gap and directed rounding of _store_row.
__device__ double rigid_floor_budget(const SpatialSourceRows &s, int vertex) {
    if (s.plane_mask && !s.plane_mask[vertex]) return HUGE_VAL;
    float gap=s.xyz[3*vertex+2]-s.thickness[vertex];
    if (gap < -s.allowance) atomicOr(s.status+2,32);
    float budget=float(s.gamma)*fmaxf(0.f,gap-s.allowance);
    return fmaxf(0.f,__fadd_rd(budget,-s.push));
}

// Merge repeated owner columns before normalizing a row. Two contact vertices
// can share one rigid body, so their signed contributions must add first.


template<bool OwnerColumns>
__device__ __forceinline__ void write_velocity_rows(SpatialSourceRows s, int *count, int *columns, double *values, double *bounds,const double *point_modes=nullptr) {
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    int row=OwnerColumns?32*blockIdx.x+lane:blockIdx.x*blockDim.x+threadIdx.x;
    int base=s.boxes+s.joints, rows=base+min(*s.mesh_count,s.capacity);
    if (!row && !warp) *count=rows;
    if constexpr (!OwnerColumns) if (row>=base) return;
    int indices[14], length=0, terms=14;
    double coefficients[14], bound;
    const int *col=nullptr;
    const double *val=nullptr;
    int body=0,axis=0,sign=1,vertex=0;
    const double *rest=nullptr;
    if (row<s.boxes) {
        vertex=s.box[2*row];
        int signed_axis=s.box[2*row+1];
        axis=abs(signed_axis)-1;
        sign=signed_axis<0?-1:1;
        body=s.owner[vertex];
        rest=s.points+3*(vertex-s.ns);
        if (!OwnerColumns || !warp) {
            double chord=double(s.trial[12*body+axis])-s.anchor[12*body+axis];
            for(int k=0;k<3;++k) {
                int i=12*body+3+3*k+axis;
                chord+=rest[k]*(double(s.trial[i])-s.anchor[i]);
            }
            bound=fmax(0.,sign*chord);
            if (axis==2 && sign<0) bound=fmin(bound,rigid_floor_budget(s,vertex));
        }
        terms=7;
    } else if (row<s.boxes+s.joints) {
        int j=row-s.boxes;
        col=s.joint_cols+14*j; val=s.joint_values+14*j; bound=s.joint_bounds[j];
    }
    if constexpr (OwnerColumns) {
        // Four warps compute the coefficient planes of the same 32 rows.
        // The first warp reduces each row in its original FP64 column order.
        __shared__ double planes[14][32], scales[32];
        __shared__ bool redundant[32];
        if (row<base) {
            int first=col?col[0]:3*s.ns+7*body, second=col?col[7]:first;
            int left=min(first,second), right=max(first,second);
            if (!warp) { columns[2*row]=left; columns[2*row+1]=right; }
            for (int k=warp;k<14;k+=4) {
                double v=0.;
                if (!col) {
                    if (k<7) v=sign*(point_modes && k>=3 ? point_modes[12*(vertex-s.ns)+4*axis+k-3] :
                        motion(s.anchor+12*body,s.trial+12*body,s.modes+36*body,rest,axis,k,true));
                } else if (left!=right) {
                    v=val[first<=second?k:(k<7?k+7:k-7)];
                } else if (k<7) {
                    v=val[k]+val[k+7];
                }
                planes[k][lane]=v==0.?0.:v*s.caps[(k<7?left:right)+k%7];
            }
        }
        __syncthreads();
        if (!warp && row<base) {
            double top=0., mag=0., scale=fabs(bound);
#pragma unroll
            for (int k=0;k<14;++k) {
                double v=planes[k][lane];
                top+=fmax(0.,v); mag+=fabs(v); scale=fmax(scale,fabs(v));
            }
            redundant[lane]=top+64.*0x1p-52*(mag+fabs(bound))<=bound;
            scales[lane]=scale==0.?1.:scale;
            bounds[row]=(redundant[lane]?0.:bound)/scales[lane];
        }
        __syncthreads();
        if (row<base) {
            double scale=scales[lane], reciprocal=1./scale;
            for (int k=warp;k<14;k+=4) {
                double v=redundant[lane]?0.:planes[k][lane];
                values[k*rows+row]=isfinite(reciprocal)?v*reciprocal:v/scale;
            }
        }
    } else {
        for(int k=0;k<terms;++k) {
            int j=col?col[k]:3*s.ns+7*body+k;
            double v=val?val[k]:sign*motion(s.anchor+12*body,s.trial+12*body,s.modes+36*body,rest,axis,k,true);
            if (v==0.) continue;
            int pos=0;
            while(pos<length && indices[pos]<j) ++pos;
            if(pos<length && indices[pos]==j) {coefficients[pos]+=v;continue;}
            for(int h=length;h>pos;--h) {indices[h]=indices[h-1];coefficients[h]=coefficients[h-1];}
            indices[pos]=j;coefficients[pos]=v;++length;
        }
        double scale=fabs(bound),top=0.,mag=0.;
        for(int k=0;k<length;++k) {
            coefficients[k]*=s.caps[indices[k]];
            double v=coefficients[k];
            scale=fmax(scale,fabs(v)); top+=fmax(0.,v); mag+=fabs(v);
        }
        if(top+64.*0x1p-52*(mag+fabs(bound))<=bound) {length=0;bound=0.;}
        if(scale==0.) scale=1.;
        const double reciprocal=1./scale;
        for(int k=0;k<14;++k) {
            columns[k*rows+row]=k<length?indices[k]:0;
            double v=k<length?coefficients[k]:0.;
            values[k*rows+row]=isfinite(reciprocal)?v*reciprocal:v/scale;
        }
        bounds[row]=bound/scale;
    }
}

// Each thread writes one endpoint row. Consecutive threads write consecutive
// addresses for each coefficient. The cloth-only case has six possible entries.
template<int Width, bool OwnerColumns>
__device__ void pack_endpoint(SpatialSourceRows s, int left, int right, const float *normal,
                             double bound, int row, int rows, int *columns, double *values, double *bounds,const double *point_modes=nullptr) {
    int first = left<s.ns ? 3*left : 3*s.ns+7*s.owner[left];
    int second = right<s.ns ? 3*right : 3*s.ns+7*s.owner[right];
    int cols[2*Width];
    double coeff[2*Width];
    bool used[2*Width];
    double top=0., mag=0., scale=fabs(bound);
#pragma unroll
    for(int k=0;k<2*Width;++k) {
        int mode=k%Width;
        bool from_left=(k<Width)==(first<=second);
        int v=from_left?left:right, col;
        double value;
        if constexpr(Width==3) {
            col=3*v+mode;
            value=double(normal[mode])*s.soft[col];
        } else {
            value=endpoint_value(v,mode,s.ns,normal,s.anchor,s.trial,s.modes,s.owner,s.points,s.soft,col,point_modes);
        }
        if (from_left) value=-value;
        cols[k]=col;
        coeff[k]=value;
    }
#pragma unroll
    for(int k=0;k<2*Width;++k) {
        double value=coeff[k];
        bool present=value!=0.;
        if (first==second) {
            if (k<Width) {
                double other=coeff[k+Width];
                if (other!=0.) { value+=other; present=true; }
            } else present=false;
        }
        used[k]=present;
        double scaled=present?value*s.caps[cols[k]]:0.;
        coeff[k]=scaled;
        top+=fmax(0.,scaled);
        mag+=fabs(scaled);
        scale=fmax(scale,fabs(scaled));
    }
    if (!scale) scale=1.;
    double inv=1./scale;
    bool retain=top+64.*0x1p-52*(mag+fabs(bound))>bound;
    if (!retain) bound=0.;
    if constexpr (OwnerColumns) {
        columns[2*row]=min(first,second);
        columns[2*row+1]=max(first,second);
#pragma unroll
        for(int k=0;k<14;++k) {
            int mode=k%7;
            double v=0.;
            if(mode<Width) {
                int i=(k/7)*Width+mode;
                if(retain && used[i]) v=isfinite(inv)?coeff[i]*inv:coeff[i]/scale;
            }
            values[k*rows+row]=v;
        }
    } else {
        int dest=0;
        if (retain) {
#pragma unroll
            for(int k=0;k<2*Width;++k) {
                if (used[k]) {
                    columns[dest*rows+row]=cols[k];
                    values[dest*rows+row]=isfinite(inv)?coeff[k]*inv:coeff[k]/scale;
                    ++dest;
                }
            }
        }
        for(int k=dest;k<14;++k) {
            columns[k*rows+row]=0;
            values[k*rows+row]=0.;
        }
    }
    bounds[row]=bound/scale;
}

template<bool OwnerColumns>
__device__ __forceinline__ void write_velocity_endpoints(int block, int blocks, SpatialSourceRows s, int *columns, double *values, double *bounds,const double *point_modes=nullptr) {
    int base=s.boxes+s.joints, mesh_rows=min(*s.mesh_count,s.capacity), rows=base+mesh_rows;
    for (int i=block*blockDim.x+threadIdx.x;i<mesh_rows;i+=blocks*blockDim.x) {
        int row=base+i;
        int code=s.mesh_ids[i], pair=code/4, h=code%4;
        const int *p=s.pairs+5*pair;
        bool edge=p[0]!=0;
        int left=p[1+(edge?h/2:0)], right=p[1+(edge?2+h%2:1+h)];
        double bound=s.gamma*s.coeff[8*pair+h];
        const float *normal=s.geometry+s.stride*pair;
        if(left<s.ns && right<s.ns)
            pack_endpoint<3,OwnerColumns>(s,left,right,normal,bound,row,rows,columns,values,bounds,point_modes);
        else
            pack_endpoint<7,OwnerColumns>(s,left,right,normal,fmax(0.,bound-8e-7),row,rows,columns,values,bounds,point_modes);
    }
}

template<bool OwnerColumns>
__global__ void pack_all_velocity_rows(SpatialSourceRows s, int base_blocks, int *count, int *columns,
                                       double *values, double *bounds, const double *point_modes) {
    if (blockIdx.x < base_blocks)
        write_velocity_rows<OwnerColumns>(s,count,columns,values,bounds,point_modes);
    else
        write_velocity_endpoints<OwnerColumns>(blockIdx.x-base_blocks,gridDim.x-base_blocks,
                                               s,columns,values,bounds,point_modes);
}


}

// Cloth publication applies its three physical factors before the usual anchor FMA.
// The rigid publisher evaluates the seven retained trial components in ABD storage.
__global__ void accept_spatial_motion(const float *unit, const double *caps, const float *a, const float *t,
        const double *modes, const float *delta, int ns, int nb, const int *status,
        float *soft_delta, float *factor, float *pose) {
    int i=threadIdx.x+blockIdx.x*blockDim.x;
    if(status[2]) return;
    if(i<3*ns) soft_delta[i]=float(double(delta[i])*(caps[i]*unit[i]));
    if(i<ns) factor[i]=1.f;
    if(i<12*nb){
        int b=i/12, k=i%12, j=3*ns+7*b;
        double d=0.;
        if(k<3) d=(caps[j+k]*unit[j+k])*(double(t[i])-a[i]);
        else for(int m=0;m<4;++m)
            d+=(caps[j+3+m]*unit[j+3+m])*modes[36*b+9*m+3*(k%3)+(k-3)/3];
        pose[i]=float(double(a[i])+d);
    }
}

extern "C" int spatial_accept(const float *unit, const double *caps, const float *a, const float *t,
        const double *modes, const float *delta, int ns, int nb, const int *status,
        float *soft_delta, float *factor, float *pose, cudaStream_t stream) {
    int count=max(3*ns,12*nb);
    if(count) accept_spatial_motion<<<(count+127)/128,128,0,stream>>>(unit,caps,a,t,modes,delta,ns,nb,
                                                                    status,soft_delta,factor,pose);
    return cudaGetLastError();
}

extern "C" int spatial_velocity_box_cost(const float *soft, const float *plane, const int *fixed,
    int ns, int nb, double *caps, float *packed, cudaStream_t stream) {
    if (ns + nb) velocity_box_cost<<<(ns+nb+127)/128,128,0,stream>>>(soft,plane,fixed,ns,nb,caps,packed);
    return cudaGetLastError();
}

extern "C" int spatial_velocity_modes(const float *anchor,const float *trial,int bodies,double *modes,
    int *status,cudaStream_t stream) {
    if (bodies) decompose_velocity<<<(bodies+3)/4,128,0,stream>>>(anchor,trial,bodies,modes,status);
    return cudaGetLastError();
}

extern "C" int velocity_joint_rows(const float *anchor,const float *trial,const double *modes,const int *joints,
    const double *frames,int count,int *status,double *values,double *bounds,cudaStream_t stream) {
    if (count) joint_rows<<<count,128,0,stream>>>(anchor,trial,modes,joints,frames,status,values,bounds,false);
    return cudaGetLastError();
}

extern "C" int velocity_tied_slide_rows(const float *anchor,const float *trial,const double *modes,
    const int *joints,const double *frames,int count,int *status,double *values,double *bounds,cudaStream_t stream) {
    if(count) joint_rows<<<count,128,0,stream>>>(anchor,trial,modes,joints,frames,status,values,bounds,true);
    return cudaGetLastError();
}

// A rigid vertex has four matrix modes in each world direction. The same
// cache supplies the broad phase chord, box coefficients and contact rows.
__global__ void prepare_point_modes(SpatialSourceRows s,const float *plane,const int *fixed,int bodies,
                                    int rigid_points,double *caps,float *packed,double *cache,double *chords) {
    int t=blockIdx.x*blockDim.x+threadIdx.x, count=s.ns+bodies;
    if(t<count)write_box_cost(t,s.soft,plane,fixed,s.ns,bodies,caps,packed);
    if (t<s.ns) {
#pragma unroll
        for(int axis=0;axis<3;++axis) chords[3*t+axis]=s.soft[3*t+axis];
    }
    int slot=t-((count+31)/32)*32;
    bool valid=slot>=0 && slot<12*rigid_points;
    unsigned mask=__ballot_sync(~0u,valid);
    if(!valid)return;
    int axis=slot/4%3, k=slot%4, point=slot/12, b=s.owner[s.ns+point];
    double value=dot3(s.modes+36*b+9*k+3*axis,s.points+3*point);
    cache[slot]=value;
    double chord=double(s.trial[12*b+axis])-s.anchor[12*b+axis];
#pragma unroll
    for(int j=0;j<4;++j)chord+=__shfl_sync(mask,value,j,4);
    if(!k)chords[3*s.ns+slot/4]=chord;
}

extern "C" int spatial_prepare_chords(SpatialSourceRows s,const float *plane,const int *fixed,int bodies,
                                        int rigid_points,double *caps,float *packed,double *cache,double *chords,cudaStream_t stream) {
    int threads=((s.ns+bodies+31)/32)*32+12*rigid_points;
    prepare_point_modes<<<max(1,(threads+127)/128),128,0,stream>>>(s,plane,fixed,bodies,rigid_points,caps,packed,cache,chords);
    return cudaGetLastError();
}

int compact_endpoints(const int *pairs,const float *geometry,const float *coeff,const double *chord,
                      int ns,const int *live,int capacity,int stride,double gamma,unsigned *masks,int *prefix,
                      int *totals,int output_capacity,int *ids,int *status,cudaStream_t stream) {
    int words=(capacity+7)/8,blocks=min(endpoint_blocks,max(1,(words+3)/4));
    endpoint_masks<<<blocks,endpoint_threads,0,stream>>>(pairs,geometry,coeff,chord,ns,live,capacity,
                                           stride,gamma,masks,prefix,totals,status);
    scan_endpoint_segments<<<1,endpoint_threads,0,stream>>>(totals,blocks*(endpoint_threads/32),prefix+words);
    if(ids && capacity)write_endpoints<<<blocks,endpoint_threads,0,stream>>>(masks,prefix,totals,live,capacity,
                                                                            output_capacity,ids,status);
    return cudaGetLastError();
}

extern "C" int spatial_select_prepared(SpatialSourceRows s,const double *chord,const int *live,int capacity,
                                       unsigned *masks,int *prefix,int *totals,int *ids,cudaStream_t stream) {
    return compact_endpoints(s.pairs,s.geometry,s.coeff,chord,s.ns,live,capacity,s.stride,s.gamma,
                                   masks,prefix,totals,s.capacity,ids,s.status,stream);
}

extern "C" int spatial_select_endpoints_live(void *temp, size_t *bytes, const float *a, const float *t,
    const double *modes, const int *owners, const double *points, const float *soft, int ns, int nv,
    const int *pairs, const float *geometry, const float *coeff, const int *live_count, int pair_capacity, int stride, double gamma,
    double *chord, unsigned *masks, int *prefix, int capacity, int *ids, int *status, cudaStream_t stream) {
    int words=(pair_capacity+7)/8;
    int blocks=min(endpoint_blocks,max(1,(words+3)/4));
    int warps=blocks*(endpoint_threads/32);
    if(!temp){*bytes=warps*sizeof(int);return cudaSuccess;}
    int *totals=static_cast<int*>(temp);
    if(nv)vertex_chords<<<(3*nv+127)/128,128,0,stream>>>(a,t,modes,owners,points,soft,ns,nv,chord);
    return compact_endpoints(pairs,geometry,coeff,chord,ns,live_count,pair_capacity,stride,gamma,
                                    masks,prefix,totals,capacity,ids,status,stream);
}

extern "C" int spatial_endpoint_rows(const int *ids, const int *count, int capacity, const int *pairs,
    const float *geometry, const float *coeff, int stride, double gamma, const float *a, const float *t,
    const double *modes, const int *owners, const double *points, const float *soft, int ns,
    int *columns, double *values, double *bounds, cudaStream_t stream) {
    if (capacity) endpoint_rows<<<(14*capacity+127)/128,128,0,stream>>>(ids,count,capacity,pairs,geometry,
        coeff,stride,gamma,a,t,modes,owners,points,soft,ns,columns,values,bounds);
    return cudaGetLastError();
}

template<bool OwnerColumns>
int pack_selected_velocity(SpatialSourceRows source, int *count, int *columns,
    double *values, double *bounds, cudaStream_t stream,const double *point_modes=nullptr) {
    int base=source.boxes+source.joints;
    constexpr int rows_per_block=OwnerColumns?32:128;
    int base_blocks=max(1,(base+rows_per_block-1)/rows_per_block);
    int mesh_blocks=min(256,(source.capacity+127)/128);
    pack_all_velocity_rows<OwnerColumns><<<base_blocks+mesh_blocks,128,0,stream>>>(
        source,base_blocks,count,columns,values,bounds,point_modes);
    return cudaGetLastError();
}

extern "C" int spatial_pack_cached_velocity(SpatialSourceRows source,int *count,int *columns,double *values,
                                            double *bounds,const double *point_modes,cudaStream_t stream) {
    return pack_selected_velocity<true>(source,count,columns,values,bounds,stream,point_modes);
}
extern "C" int spatial_pack_selected_velocity(SpatialSourceRows source, int *count, int *columns,
    double *values, double *bounds, cudaStream_t stream) {
    return pack_selected_velocity<false>(source,count,columns,values,bounds,stream);
}
extern "C" int spatial_pack_owner_velocity(SpatialSourceRows source, int *count, int *bases,
    double *values, double *bounds, cudaStream_t stream) {
    return pack_selected_velocity<true>(source,count,bases,values,bounds,stream);
}

// Diagnostic copies are indexed by completed solves, including repeated graph nodes.
__global__ void copy_acceptance_sample(const unsigned *src, unsigned *dst, int words,
                                       const int *stats, int slots, int after) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int call=stats[3]-after;
    if(i<words && call>=0) dst[(call%slots)*words+i]=src[i];
}

extern "C" int spatial_trace_words(const unsigned *src, unsigned *dst, int words,
                                   const int *stats, int slots, int after, cudaStream_t stream) {
    copy_acceptance_sample<<<(words+127)/128,128,0,stream>>>(src,dst,words,stats,slots,after);
    return cudaGetLastError();
}

// Diagnostic substitution: independently tie the three cloth factors and/or the
// seven rigid factors. Original physical caps are already folded into each row.
__global__ void restrict_velocity_rows(SpatialSourceRows s, const int *count, int *col, double *value,
                                       double *bound, float *packed, int nb, int mask) {
    int t=threadIdx.x+blockIdx.x*blockDim.x, ns=s.ns, n=3*ns+7*nb, rows=*count;
    if((mask&1) && t<ns) {
        float *cost=packed+n+9+3*t;
        double cap=s.caps[3*t+2];
        cost[0]=float(cap*(double(cost[0])+cost[1])+cost[2]);
        cost[1]=cost[2]=0.f;
    }
    if((mask&2) && t<nb) {
        float *cost=packed+n+9+3*ns+7*t;
        cost[0]=float(7.*cost[0]);
        for(int k=1;k<7;++k) cost[k]=0.f;
    }
    for(int row=t;row<rows;row+=gridDim.x*blockDim.x) {
        if((mask&2) && row<s.boxes) {
            // A common body factor follows its exact chord, so the coordinate
            // box is automatic. Only the horizontal-plane upper bound remains.
            int v=s.box[2*row], b=s.owner[v], axis=abs(s.box[2*row+1])-1;
            for(int k=0;k<14;++k) value[k*rows+row]=0.;
            bound[row]=0.;
            if(axis==2 && s.box[2*row+1]<0) {
                double d=double(s.trial[12*b+axis])-s.anchor[12*b+axis];
                for(int k=0;k<3;++k) {
                    int i=12*b+3+3*k+axis;
                    d+=s.points[3*(v-ns)+k]*(double(s.trial[i])-s.anchor[i]);
                }
                double floor=rigid_floor_budget(s,v);
                if(-d*s.caps[3*ns+7*b]>floor) {
                    col[row]=3*ns+7*b; value[row]=-d*s.caps[col[row]]; bound[row]=floor;
                }
            }
            continue;
        }
        int previous=-1, first=-1;
        for(int k=0;k<14;++k) {
            int i=k*rows+row, j=col[i];
            if(value[i]==0.) continue;
            int dest;
            if(j<3*ns) {
                if(!(mask&1)) continue;
                dest=3*(j/3);
                if(j!=dest+2) value[i]*=s.caps[dest+2];
            } else {
                if(!(mask&2)) continue;
                dest=3*ns+7*((j-3*ns)/7);
            }
            if(dest!=previous) {previous=dest;first=i;col[i]=dest;}
            else {value[first]+=value[i];value[i]=0.;}
        }
    }
}

// One owner per thread also permits in-place expansion of the common cloth factor.
__global__ void expand_velocity_factors(float *unit,const double *caps,int ns,int nb,int mask) {
    int i=threadIdx.x+blockIdx.x*blockDim.x;
    if((mask&1) && i<ns) {
        float z=unit[3*i];
        unit[3*i]=unit[3*i+1]=float(caps[3*i+2]*z);
        unit[3*i+2]=z;
    }
    if((mask&2) && i<nb) {
        float *u=unit+3*ns+7*i;
        for(int k=1;k<7;++k) u[k]=u[0];
    }
}

extern "C" int spatial_restrict(SpatialSourceRows source,const int *rows,int *cols,double *vals,
                                double *bound,float *packed,int nb,int mask,cudaStream_t stream) {
    restrict_velocity_rows<<<128,128,0,stream>>>(source,rows,cols,vals,bound,packed,nb,mask);
    return cudaGetLastError();
}

extern "C" int spatial_expand(float *unit,const double *caps,int ns,int nb,int mask,cudaStream_t stream) {
    if(ns+nb) expand_velocity_factors<<<(max(ns,nb)+127)/128,128,0,stream>>>(unit,caps,ns,nb,mask);
    return cudaGetLastError();
}
