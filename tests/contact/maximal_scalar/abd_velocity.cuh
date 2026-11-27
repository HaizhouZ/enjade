// Three translations, three existing midpoint spin components and one affine strain increment.
// Matrices here use world rows and material columns. Pose storage is column-major.
static __device__ void decompose_body(const float *a, const float *t, int body, int bodies, double *modes, int *status) {
    const int lane=threadIdx.x%32;
    if(body>=bodies)return;
    a+=12*body;t+=12*body;
    const int i=(lane%9)/3,j=lane%3;
    double mid=.5*double(a[3+3*j+i])+.5*double(t[3+3*j+i]);
    double delta=double(t[3+3*j+i])-a[3+3*j+i];
    auto at=[](double value,int row,int col){return __shfl_sync(~0u,value,3*row+col);};
    int u=(i+1)%3,v=(i+2)%3,k=(j+1)%3,l=(j+2)%3;
    double cof=at(mid,u,k)*at(mid,v,l)-at(mid,u,l)*at(mid,v,k);
    double det=0.,grad=0.;
    for(int h=0;h<3;h++)det+=at(mid,0,h)*at(cof,0,h);
    if(!(det>1e-12)){if(!lane)atomicOr(status+2,32);return;}
    for(int h=0;h<3;h++)grad+=at(delta,i,h)*at(cof,j,h)/det;
    double residual=delta;
    for(int axis=0;axis<3;axis++){
        int u=(axis+1)%3,v=(axis+2)%3;
        double spin=.5*(at(grad,v,u)-at(grad,u,v));
        double mv=at(mid,v,j),mu=at(mid,u,j);
        double entry=spin*(i==u?-mv:i==v?mu:0.);
        if(lane<9)modes[36*body+9*axis+lane]=entry;
        residual-=entry;
    }
    if(lane<9)modes[36*body+27+lane]=residual;
}

static __global__ void decompose_velocity(const float *a, const float *t, int bodies, double *modes, int *status) {
    decompose_body(a, t, (blockIdx.x * blockDim.x + threadIdx.x) / 32, bodies, modes, status);
}

