// Change the packed spatial LP from unit ratios to signed progress in mm.
// The solver takes nonnegative costs. Reverse a variable when its cost is negative.
#include <cuda_runtime.h>
#include <cmath>

__global__ void displacement_bounds(const float *a, const float *t, const double *modes,
        const double *rest, const int *ranges, const float *delta, const double *cap,
        int ns, int nb, double *upper, int *flip, float *packed, int ratio_probe=0) {
    int j = blockIdx.x * blockDim.x + threadIdx.x, n = 3*ns + 7*nb;
    if (j >= n) return;
    double extent = 0., price = 1.;
    if (j < 3*ns) {
        extent = fabs(double(delta[j]));
    } else {
        int body = (j-3*ns)/7, mode = (j-3*ns)%7;
        a += 12*body; t += 12*body; modes += 36*body;
        double sum = 0.;
        for (int v = ranges[body]; v < ranges[body+1]; ++v) {
            double squared = 0.;
            for (int k = 0; k < 3; ++k) {
                double chord = double(t[k]) - a[k];
                double value = mode == k ? chord : 0.;
                for (int m = 0; m < 4; ++m) {
                    const double *row = modes + 9*m + 3*k;
                    double part = 0.;
                    for (int h = 0; h < 3; ++h) part += row[h]*rest[3*v+h];
                    chord += part;
                    if (mode == 3+m) value = part;
                }
                squared += value*value;
                sum += ((chord > 0.) - (chord < 0.))*value;
            }
            extent = fmax(extent, sqrt(squared));
        }
        price = extent ? sum / ((ranges[body+1]-ranges[body])*extent) : 0.;
    }
    bool use_ratio = ratio_probe >= 1 && ratio_probe <= 3;
    use_ratio |= ratio_probe == 4 && j >= 3*ns;
    use_ratio |= ratio_probe == 5 && j < 3*ns;
    if (use_ratio) {
        bool selected = ratio_probe >= 4 || (ratio_probe & (j < 3*ns ? 1 : 2));
        double signed_price = selected ? price * (1000.*extent*cap[j]) : packed[n+9+j];
        upper[j] = 1.;
        packed[j] = 1.f;
        flip[j] = signed_price < 0.;
        packed[n+9+j] = fabs(signed_price);
        return;
    }
    upper[j] = 1000.*extent*cap[j];
    if (ratio_probe == 6) upper[j] = double(float(upper[j]));
    bool native_price = (ratio_probe == 7 && j >= 3*ns) || (ratio_probe == 8 && j < 3*ns) || ratio_probe == 9;
    if (native_price) price = upper[j] > 0. ? packed[n+9+j] / upper[j] : 0.;
    packed[j] = float(upper[j]);
    flip[j] = price < 0.;
    packed[n+9+j] = fabs(price);
}

__global__ void displacement_rows(const int *count, const int *owner, double *a, double *b,
        const double *upper, const int *flip) {
    const int rows = *count;
    for (int r=blockIdx.x*blockDim.x+threadIdx.x; r<rows; r+=gridDim.x*blockDim.x) {
        double shift = 0.;
        for (int k=0;k<14;++k) {
            double &val = a[k*rows+r];
            if (!val) continue;  // A padded owner slot does not name a variable.
            int j = owner[2*r+k/7]+k%7;
            if (flip[j] && upper[j]>0.) shift += val;
            val = upper[j]>0. ? val*(flip[j] ? -1. : 1.)/upper[j] : 0.;
        }
        b[r] -= shift;
    }
}

__global__ void restore_ratios(float *x, const double *upper, const int *flip, int n, bool snap_endpoints=false) {
    int j = blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=n) return;
    if (snap_endpoints && upper[j] > 0. && (x[j] == 0.f || x[j] == float(upper[j]))) {
        x[j] = float((x[j] != 0.f) != bool(flip[j]));
        return;
    }
    double y = flip[j] ? double(float(upper[j])) - x[j] : x[j];
    x[j] = upper[j]>0. ? fmin(1.,fmax(0.,y/upper[j])) : 0.;
}

extern "C" int prepare_mm(const float *a,const float *t,const double *modes,const double *rest,
        const int *ranges,const float *delta,const double *cap,int ns,int nb,double *upper,int *flip,
        float *packed,const int *count,const int *owner,double *values,double *rhs,cudaStream_t stream) {
    displacement_bounds<<<(3*ns+7*nb+127)/128,128,0,stream>>>(a,t,modes,rest,ranges,delta,cap,ns,nb,upper,flip,packed);
    displacement_rows<<<128,128,0,stream>>>(count,owner,values,rhs,upper,flip);
    return cudaGetLastError();
}
extern "C" int restore_mm(float *x,const double *upper,const int *flip,int n,cudaStream_t stream) {
    restore_ratios<<<(n+127)/128,128,0,stream>>>(x,upper,flip,n);
    return cudaGetLastError();
}

// Matched diagnostic in unit coordinates. Only negative-cost columns need reflecting.
extern "C" int prepare_ratio_probe(const float *a,const float *t,const double *modes,const double *rest,
        const int *ranges,const float *delta,const double *cap,int ns,int nb,double *upper,int *flip,
        float *packed,const int *count,const int *owner,double *values,double *rhs,int selection,cudaStream_t stream) {
    displacement_bounds<<<(3*ns+7*nb+127)/128,128,0,stream>>>(a,t,modes,rest,ranges,delta,cap,ns,nb,upper,flip,packed,selection);
    displacement_rows<<<128,128,0,stream>>>(count,owner,values,rhs,upper,flip);
    return cudaGetLastError();
}

extern "C" int restore_mm_snap(float *x,const double *upper,const int *flip,int n,cudaStream_t stream) {
    restore_ratios<<<(n+127)/128,128,0,stream>>>(x,upper,flip,n,true);
    return cudaGetLastError();
}
