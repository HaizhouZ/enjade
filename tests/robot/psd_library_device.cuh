// Experimental GPU adapters; only included in isolated source copies.
// libuipc make_spd/evd and MotoSim shell_project_psd come from recorded sources.
// IPC ABS below is a fixed-size device adapter of its generic spectral rule.
#pragma once
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include "library_sources.cuh"

__device__ inline int vertex_library_psd(const float* raw, const float* p,
                                         float* output) {
#if VERTEX_PSD_METHOD == 0
    double h[6][6];
    for (int i=0;i<6;++i) for(int j=0;j<6;++j)
        h[i][j]=raw[6*(3*(i%2)+i/2)+3*(j%2)+j/2];
    bool ok=motosim::shell_project_psd(h);
    for (int i=0;i<6;++i) for(int j=0;j<6;++j)
        output[6*(3*(i%2)+i/2)+3*(j%2)+j/2]=ok?float(h[i][j]):nanf("");
    return ok?0:1;
#else
    // Full 9x9 element-position matrix, as in libuipc's shell kernel.
    Eigen::Matrix<double,6,9> B=Eigen::Matrix<double,6,9>::Zero();
    for(int a=0;a<2;++a)for(int k=0;k<3;++k) {
        B(3*a+k,k)=-double(p[a])-double(p[2+a]);
        B(3*a+k,3+k)=p[a]; B(3*a+k,6+k)=p[2+a];
    }
    Eigen::Matrix<double,6,6> f;
    for(int i=0;i<6;++i)for(int j=0;j<6;++j)f(i,j)=raw[6*i+j];
    Eigen::Matrix<double,9,9> h=B.transpose()*f*B;
#if VERTEX_PSD_METHOD == 1
    uipc::backend::cuda::make_spd(h);
#else
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double,9,9>> e(h);
    if(e.info()!=Eigen::Success) {
        for(int i=0;i<36;++i)output[i]=nanf("");
        return 1;
    }
    Eigen::Matrix<double,9,1> values=e.eigenvalues().cwiseAbs();
    h=e.eigenvectors()*values.asDiagonal()*e.eigenvectors().transpose();
#endif
    // Remove ONLY exact translations after projection for matrix-free storage.
    // U is orthonormal: H = U (U^T H U) U^T for translation-invariant H.
    const double u[3][2]={{-0.7071067811865475,-0.4082482904638631},
                         {0.7071067811865475,-0.4082482904638631},
                         {0,0.8164965809277261}};
    for(int a=0;a<2;++a)for(int i=0;i<3;++i)
      for(int b=0;b<2;++b)for(int j=0;j<3;++j) {
        double v=0;
        for(int c=0;c<3;++c)for(int d=0;d<3;++d)
            v+=u[c][a]*h(3*c+i,3*d+j)*u[d][b];
        output[6*(3*a+i)+3*b+j]=float(v);
      }
    return 0;
#endif
}
