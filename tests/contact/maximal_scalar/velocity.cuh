#include "abd_velocity.cuh"

__device__ double component_at(const double *mode, int axis, const double *r) {
    return mode[3*axis]*r[0]+mode[3*axis+1]*r[1]+mode[3*axis+2]*r[2];
}

__global__ void velocity_rows(const float *a,const float *t,const double *modes,
    const int *joints,const double *frames,int nj,const int *body,const double *support,int ns,
    double gamma,double push,int *ids,float *val,float *rhs){
    int row=blockIdx.x*blockDim.x+threadIdx.x;
    if(row>=12*nj+6*ns) return;
    ids+=8*row;val+=8*row;
    if(row<12*nj){
        int j=row/12, k=row%3;
        bool point=row%6<3;
        double sign=row%12<6?1.:-1., residual=0.;
        for(int side=0;side<2;++side){
            int b=joints[2*j+side];
            const double *r=frames+12*j+6*side+(point?0:3);
            double s=side?1.:-1.;
            residual+=s*coord(a+12*b,r,k,point);
            ids[4*side]=7*b+k;
            val[4*side]=__double2float_ru(point?sign*s*(double(t[12*b+k])-a[12*b+k]):0.);
            int slot=4*side+1;
            for(int m=0;m<4;++m) if(m!=k){
                ids[slot]=7*b+3+m;
                val[slot++]=__double2float_ru(sign*s*component_at(modes+36*b+9*m,k,r));
            }
        }
        double limit=fmax(fabs(residual),(point?.0001:.01)/sqrt(3.));
        rhs[row]=__double2float_rd(limit-sign*residual);
    }else{
        int local=row-12*nj, z=local/6, perm=local%6, b=body[z];
        int first=perm/2,second=(first+1+perm%2)%3;
        int order[3]={first,second,3-first-second};
        const double *r=support+4*z, *m=modes+36*b;
        double vector[3]={a[12*b+5],a[12*b+8],a[12*b+11]};
        double length=norm3d(vector[0],vector[1],vector[2]);
        double gap=coord(a+12*b,r,2,true)-r[3]*length;
        ids[0]=7*b+2;val[0]=__double2float_ru(double(a[12*b+2])-t[12*b+2]);
        for(int i=0;i<3;++i){
            int k=order[i]==2?3:order[i];
            const double *v=m+9*k;
            for(int j=0;j<3;++j) vector[j]+=v[6+j];
            double next=norm3d(vector[0],vector[1],vector[2]);
            ids[i+1]=7*b+3+k;
            val[i+1]=__double2float_ru(r[3]*(next-length)-component_at(v,2,r));
            length=next;
        }
        for(int i=4;i<8;++i){ids[i]=0;val[i]=0.f;}
        rhs[row]=__double2float_rd(fmax(0.,gamma*fmax(0.,gap-8e-7)-push));
    }
}

__global__ void publish_velocity(float *a,const float *t,const double *modes,const float *alpha,int n,const int *status){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=12*n||status[2])return;
    int b=i/12, k=i%12;
    double step=0.;
    if(k<3) step=alpha[7*b+k]*(double(t[i])-a[i]);
    else for(int m=0;m<4;++m) step+=alpha[7*b+3+m]*modes[36*b+9*m+3*(k%3)+(k-3)/3];
    a[i]=float(double(a[i])+step);
}
extern "C" int assemble_velocity(const float *a,const float *t,double *m,int n,int *status,
    const int *j,const double *f,int nj,const int *b,const double *r,int ns,double gamma,double push,
    int *ids,float *v,float *h,cudaStream_t stream){
    decompose_velocity<<<(n+3)/4,128,0,stream>>>(a,t,n,m,status);
    velocity_rows<<<(12*nj+6*ns+127)/128,128,0,stream>>>(a,t,m,j,f,nj,b,r,ns,gamma,push,ids,v,h);
    return cudaGetLastError();
}
extern "C" int accept_velocity(float *a,const float *t,const double *m,const float *x,int n,const int *status,cudaStream_t stream){
    publish_velocity<<<(12*n+127)/128,128,0,stream>>>(a,t,m,x,n,status);
    return cudaGetLastError();
}

#ifdef VERTEX_VELOCITY_DAT
#include <cooperative_groups.h>

// When every surface point is held at the same altitude, the z row of the
// accepted affine increment vanishes on a full-dimensional material shape.
__device__ bool independent_z_modes(const double *m){
    const double *a=m+6,*b=m+15,*c=m+33;
    double det=0.,sum=0.;
    for(int i=0;i<3;++i){
        int j=(i+1)%3,k=(i+2)%3;
        double p=a[i]*b[j]*c[k],q=a[i]*b[k]*c[j];
        det+=p-q;sum+=fabs(p)+fabs(q);
    }
    return fabs(det)>32.*0x1p-52*sum;
}
template<bool Local> __global__ void prepare_velocity_points(const float *a,const float *t,double *global_modes,int *status,
    const float *delta,const float *plane,const int *owner,const double *rest,
    int ns,int nv,int nb,const int *volume,double *point_modes,int *ids,double *values,double *bound,float *caps){
    __shared__ double local_modes[Local ? 4 * 36 : 1];
    const double *modes = global_modes;
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    // Soft vertices use only their own displacement. Only the rigid blocks
    // need the ABD modes; each eight-lane group writes one world axis.
    int soft_blocks=(ns+blockDim.x-1)/blockDim.x;
    bool rigid_block=blockIdx.x>=soft_blocks;
    if constexpr (Local) {
        if (rigid_block) {
            decompose_body(a,t,threadIdx.x/32,nb,local_modes,status);
            __syncthreads();
            modes=local_modes;
            if (blockIdx.x==soft_blocks)
                for (int j=threadIdx.x;j<36*nb;j+=blockDim.x)
                    global_modes[j]=modes[j];
        }
    }
    int n=3*ns+7*nb;
    if(v<ns){
        double squared=0.;
        for(int k=0;k<3;++k) squared+=double(delta[3*v+k])*delta[3*v+k];
        for(int k=0;k<3;++k){
            caps[3*v+k]=k==2?plane[v]:1.f;
            caps[n+9+3*v+k]=squared?float(double(delta[3*v+k])*delta[3*v+k]/squared):0.f;
        }
    }
    if (!rigid_block) return;
    int slot=v-soft_blocks*blockDim.x, local=slot/24, k=slot/8%3, m=slot%8;
    unsigned mask=__ballot_sync(~0u,local<nv-ns);
    if (local<nv-ns) {
        int b=owner[ns+local];
        const double *r=rest+3*local;
        double d=0.;
        if (m<7) {
            d=m<3?(m==k?double(t[12*b+k])-a[12*b+k]:0.):component_at(modes+36*b+9*(m-3),k,r);
            point_modes[24*local+3*m+k]=d;
            for (int side=0;side<2;++side) {
                int row=6*local+2*k+side;
                ids[7*row+m]=3*ns+7*b+m;
                values[7*row+m]=side?-d:d;
            }
        }
        double chord=0.;
#pragma unroll
        for (int j=0;j<7;++j) chord+=__shfl_sync(mask,d,j,8);
        if (!m) {
            point_modes[24*local+21+k]=chord;
            double factor=k==2?plane[nv+b]:1.;
            bound[6*local+2*k]=factor*fmax(0.,chord);
            bound[6*local+2*k+1]=factor*fmax(0.,-chord);
        }
    }
    if (slot<7*nb) {
        int b=slot/7, component=slot%7;
        bool fixed_z=volume[b] && plane[nv+b]==0.f;
        bool matrix_z=component==3 || component==4 || component==6;
        caps[3*ns+slot]=fixed_z && (component==2 || (matrix_z && independent_z_modes(modes+36*b)))?0.f:1.f;
        caps[n+9+3*ns+slot]=1.f/7.f;
    }
}

#include "mesh_pair_selection.cuh"
// Four lanes evaluate the four endpoints of one primitive pair. Prefixes
// follow the input order, including when the live list shrinks under capture.
__global__ void compact_velocity_pairs(int capacity,const int *count,const int *pairs,const float *normal,
    const float *coeff,const float *delta,const double *modes,int ns,int stride,double gamma,
    int *ids,int *out_count,unsigned *flags,int *offsets,int *totals){
    int b=blockIdx.x,n=min(*count,capacity);
    flag_velocity_pairs(n,b,gridDim.x,pairs,normal,coeff,delta,modes,ns,stride,gamma,flags,offsets,totals);
    cooperative_groups::this_grid().sync();
    int base=0;
    for(int k=0;k<b;k++)base+=totals[k];
    if(!threadIdx.x && b==gridDim.x-1)*out_count=base+totals[b];
    scatter_velocity_pairs(n,b,gridDim.x,base,ids,flags,offsets);
}
extern "C" int prepare_velocity_mesh(const float *a,const float *t,double *m,int nb,int *status,
    const float *delta,const float *plane,const int *owner,const double *rest,int ns,int nv,
    const int *volume,double *point_modes,int *ids,double *val,double *bound,float *caps,cudaStream_t stream){
    int blocks=(ns+127)/128 + (max(24*(nv-ns),7*nb)+127)/128;
    if (nb<=4) {
        prepare_velocity_points<true><<<blocks,128,0,stream>>>(a,t,m,status,delta,plane,owner,rest,ns,nv,nb,volume,point_modes,ids,val,bound,caps);
    } else {
        decompose_velocity<<<(nb+3)/4,128,0,stream>>>(a,t,nb,m,status);
        prepare_velocity_points<false><<<blocks,128,0,stream>>>(a,t,m,status,delta,plane,owner,rest,ns,nv,nb,volume,point_modes,ids,val,bound,caps);
    }
    return cudaGetLastError();
}
extern "C" int select_velocity_pairs(void *temp,size_t *bytes,int capacity,const int *count,const int *pairs,
    const float *normal,const float *coeff,const float *delta,const double *modes,int ns,int stride,double gamma,
    int *ids,int *out_count,cudaStream_t stream){
    constexpr int blocks=16;
    int chunks=(capacity+7)/8;
    if(!temp){*bytes=(2*size_t(chunks)+blocks)*sizeof(int);return cudaSuccess;}
    auto flags=static_cast<unsigned*>(temp);
    auto offsets=reinterpret_cast<int*>(flags+chunks);
    auto totals=offsets+chunks;
    void *args[]={&capacity,&count,&pairs,&normal,&coeff,&delta,&modes,&ns,&stride,&gamma,
                  &ids,&out_count,&flags,&offsets,&totals};
    return cudaLaunchCooperativeKernel((const void*)compact_velocity_pairs,blocks,128,args,0,stream);
}
__global__ void velocity_step(float *motion,float *delta,float *factors,const float *alpha,
    const float *a,const float *t,const double *m,int ns,int nv,int nb,const int *status){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(status[2])return;
    if(i<3*ns) delta[i]*=alpha[i];
    if(i<ns) factors[i]=1.f;
    if(i<nb) factors[nv+i]=1.f;
    if(i<12*nb){
        int b=i/12,k=i%12;
        const float *ratio=alpha+3*ns+7*b;
        double d=0.;
        if(k<3) d=ratio[k]*(double(t[i])-a[i]);
        else for(int j=0;j<4;++j) d+=ratio[3+j]*m[36*b+9*j+3*(k%3)+(k-3)/3];
        motion[i]=float(d);
    }
}
extern "C" int publish_velocity_mesh(float *motion,float *delta,float *factors,const float *alpha,
    const float *a,const float *t,const double *m,int ns,int nv,int nb,const int *status,cudaStream_t stream){
    velocity_step<<<(max(3*ns,12*nb)+127)/128,128,0,stream>>>(motion,delta,factors,alpha,a,t,m,ns,nv,nb,status);
    return cudaGetLastError();
}
#endif
