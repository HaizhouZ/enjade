// Isolated Franka experiment. The existing publisher and search consume the
// same per-body chord; only the ratio basis, joint rows and progress cost change.
#define VERTEX_MAXIMAL_SCALAR_EXPERIMENT
#include "../franka_shared_simplex.cu"

struct Frame { double3 pt, axes[3]; };

__device__ double3 plus(double3 a, double3 b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
__device__ double3 sub(double3 a, double3 b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
__device__ double dot3(double3 a, double3 b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
__device__ double comp(double3 a, int i) { return i==0?a.x:i==1?a.y:a.z; }
__device__ double3 cross3(double3 a, double3 b) {
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
__device__ double3 transform(const float *q, const double *v) {
    return {q[3]*v[0]+q[6]*v[1]+q[9]*v[2],q[4]*v[0]+q[7]*v[1]+q[10]*v[2],
            q[5]*v[0]+q[8]*v[1]+q[11]*v[2]};
}
__device__ Frame frame(const float *q, const double *v) {
    Frame a;
    a.pt = plus({q[0],q[1],q[2]},transform(q,v));
    for (int k=0;k<3;k++) a.axes[k]=transform(q,v+3+3*k);
    return a;
}
__global__ void body_path(float *path, int *rows, const float *anchor, const float *trial) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (!i) *rows=0;
    if (i<10*9*12) {
        int b=i/108, c=i/12%9, k=b*12+i%12;
        path[i] = c+1==b ? trial[k]-anchor[k]:0.f;
    }
}
extern "C" int path_only(float *path,int *rows,const float *anchor,const float *trial,cudaStream_t stream) {
    body_path<<<9,128,0,stream>>>(path,rows,anchor,trial);
    return cudaGetLastError();
}

struct Extra {
    const float *qa,*qt,*displacement,*softmass,*native_caps;
    const double *inertia,*frame_data;
    const int *parents;
    float *caps_cost,*raw,*bound,*soft;
    int *ids,*rows,*status;
    int stride,ns;
};
__global__ void cost(Extra d) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<d.ns) d.caps_cost[i]=d.native_caps[i];
    if(i>=9+d.ns) return;
    double value=0;
    if(i>=9) {
        int k=i-9;
        for(int j=0;j<3;j++) {
            double v=d.displacement[3*k+j]; value+=v*v;
        }
        value*=d.softmass[k];
    } else {
        int b=i+1; const double *m=d.inertia+10*b;
        double v[12];
        for(int j=0;j<12;j++) v[j]=double(d.qt[12*b+j])-d.qa[12*b+j];
        for(int k=0;k<3;k++) {
            value+=m[0]*v[k]*v[k];
            for(int j=0;j<3;j++) for(int l=0;l<3;l++)
                value+=m[1+3*j+l]*v[3+j*3+k]*v[3+l*3+k];
        }
    }
    d.caps_cost[d.ns+i]=float(value*1e12);
}
__device__ void cofactors(Frame a, Frame da, int k, double3 cross[3]) {
    int i=(k+1)%3,j=(k+2)%3;
    cross[0]=cross3(a.axes[i],a.axes[j]);
    cross[1]=plus(cross3(da.axes[i],a.axes[j]),cross3(a.axes[i],da.axes[j]));
    cross[2]=cross3(da.axes[i],da.axes[j]);
}
__global__ void add_joints(Extra d, const int *selection) {
    int c=blockIdx.x+1,p=d.parents[c-1];
    int lane=threadIdx.x, sign=lane%2?1:-1, k=lane/2;
    bool slide=c>=8;
    if (k >= (slide?11:6)) return;
#ifdef MAXIMAL_ENDPOINT_BOUND
    // Only the historical comparison entry supplies a selection.
    bool endpoint = selection && ((*selection >> (c-1)) & 1);
    // Diagnostic bit 9 toggles only the fixed-base joint vertical position bound.
    if (selection && (*selection & (1 << 9)) && c == 1 && k == 2) endpoint = !endpoint;
#endif
    const double *f=d.frame_data+(c-1)*24;
    Frame a=frame(d.qa+p*12,f),at=frame(d.qt+p*12,f);
    Frame b=frame(d.qa+c*12,f+12),bt=frame(d.qt+c*12,f+12),da;
    double3 delta=sub(b.pt,a.pt), dx=sub(at.pt,a.pt),dy=sub(bt.pt,b.pt);
    for(int j=0;j<3;j++) da.axes[j]=sub(at.axes[j],a.axes[j]);
    double gp=0,gc=0,h=0;
    if(slide && k<2) {
        double3 v[3],w[3]; cofactors(a,da,k,v);cofactors(a,da,0,w);
        double det[4]={},pure[4]={},mixed[3]={};
        for(int j=0;j<3;j++) {
            det[j]+=dot3(w[j],a.axes[0]);det[j+1]+=dot3(w[j],da.axes[0]);
            pure[j]+=dot3(v[j],delta);pure[j+1]-=dot3(v[j],dx);
            mixed[j]=sign*dot3(v[j],dy);
        }
        if(det[0]+fmin(0.,det[1])+fmin(0.,det[2])+fmin(0.,det[3])<=0) {
            atomicOr(d.status+2,32);return;
        }
        double lim=fmax(1e-4/sqrt(2.),fabs(pure[0]/det[0]));
#ifdef MAXIMAL_ENDPOINT_BOUND
        if (endpoint) {
            double3 trial_cofactor = cross3(at.axes[(k+1)%3],at.axes[(k+2)%3]);
            double trial_det = dot3(cross3(at.axes[1],at.axes[2]),at.axes[0]);
            lim=fmax(lim,fabs(dot3(trial_cofactor,sub(bt.pt,at.pt))/trial_det));
        }
#endif
        for(int j=0;j<4;j++) pure[j]=sign*pure[j]-lim*det[j];
        gp=pure[1]+fmax(0.,pure[2])+fmax(0.,pure[3]);
        gc=mixed[0]; h=fmax(0.,-pure[0]);
        for(int j=1;j<=2;j++) {
            double t=fmax(0.,mixed[j])/(j+1);gp+=j*t;gc+=t;
        }
    } else {
        bool pos=!slide && k<3;
        int axis=slide?(k-2)/3:2, dim=slide?(k-2)%3:k%3;
        double r=pos?comp(delta,dim):comp(sub(b.axes[axis],a.axes[axis]),dim);
        gp=-sign*comp(pos?dx:da.axes[axis],dim);
        gc=sign*comp(pos?dy:sub(bt.axes[axis],b.axes[axis]),dim);
        double limit=fmax((pos?1e-4:.01)/sqrt(3.),fabs(r));
#ifdef MAXIMAL_ENDPOINT_BOUND
        if (endpoint) {
            double trial=comp(pos?sub(bt.pt,at.pt):sub(bt.axes[axis],at.axes[axis]),dim);
            limit=fmax(limit,fabs(trial));
        }
#endif
        h=limit-sign*r;
    }
    if(p==0)gp=0.;
    if(fmax(gp,0.)+fmax(gc,0.)<=h) return;
    int row=atomicAdd(d.rows,1);
    if(row>=d.stride) {atomicOr(d.status+2,1);return;}
    for(int j=0;j<9;j++) d.raw[j*d.stride+row]=j+1==c?gc:j+1==p?gp:0.;
    d.soft[2*row]=d.soft[2*row+1]=0;
    d.ids[2*row]=d.ids[2*row+1]=0;
    d.bound[row]=h;
}
extern "C" int append_scalar(Extra d,cudaStream_t stream) {
    cost<<<(d.ns+9+127)/128,128,0,stream>>>(d);
    add_joints<<<9,32,0,stream>>>(d,nullptr);
    return cudaGetLastError();
}

#ifdef MAXIMAL_ENDPOINT_BOUND
extern "C" int append_selected_scalar(Extra d,const int *selection,cudaStream_t stream) {
    cost<<<(d.ns+9+127)/128,128,0,stream>>>(d);
    add_joints<<<9,32,0,stream>>>(d,selection);
    return cudaGetLastError();
}
#endif
