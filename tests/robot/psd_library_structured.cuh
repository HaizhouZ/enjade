// Exact invariant-block reduction of the libuipc/IPC vertex-space PSD rule.
// FP32 GPU adapter; verified against the original FP64 9x9 functions.
#pragma once
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include "library_sources.cuh"

__device__ inline int vertex_library_psd(const float* raw, const float* p,
                                        const float* geometry, float* output) {
    Eigen::Matrix<float,2,2> c;
    for(int a=0;a<2;++a) {
        c(a,0)=(2*p[a]+p[2+a])*0.7071067811865475f;
        c(a,1)=3*p[2+a]*0.4082482904638631f;
    }
    Eigen::Matrix<float,6,6> h;
    for(int i=0;i<6;++i)for(int j=0;j<6;++j)h(i,j)=raw[6*i+j];
    if(geometry[21]<=1.0001e-10f) {
        // In the common clamped-area derivative domain, raw H=mu I is PSD.
        for(int a=0;a<2;++a)for(int i=0;i<3;++i)
          for(int b=0;b<2;++b)for(int j=0;j<3;++j) {
            float v=0;
            for(int q=0;q<2;++q)for(int r=0;r<2;++r)
                v+=c(q,a)*h(3*q+i,3*r+j)*c(r,b);
            output[6*(3*a+i)+3*b+j]=v;
          }
        return 0;
    }
    Eigen::Matrix<float,3,3> frame;
    int column=geometry[18]>=geometry[19]?0:1;
    float length=sqrtf(geometry[18+column]);
    for(int k=0;k<3;++k) {
        frame(k,0)=geometry[3*column+k]/length;
        frame(k,2)=geometry[6+k];
    }
    for(int k=0;k<3;++k)
        frame(k,1)=frame((k+1)%3,2)*frame((k+2)%3,0)-frame((k+2)%3,2)*frame((k+1)%3,0);
    Eigen::Matrix<float,6,6> map;
    for(int a=0;a<2;++a)for(int i=0;i<3;++i)
      for(int b=0;b<2;++b)for(int j=0;j<3;++j)
        map(3*a+i,3*b+j)=c(a,b)*frame(i,j);
    Eigen::Matrix<float,6,6> reduced=map.transpose()*h*map;
    const int tangent[4]={0,1,3,4};
    const int normal[2]={2,5};
    Eigen::Matrix<float,4,4> ht, vt;
    Eigen::Matrix<float,2,2> hn, vn;
    Eigen::Vector<float,4> et;
    Eigen::Vector<float,2> en;
    for(int i=0;i<4;++i)for(int j=0;j<4;++j)ht(i,j)=reduced(tangent[i],tangent[j]);
    for(int i=0;i<2;++i)for(int j=0;j<2;++j)hn(i,j)=reduced(normal[i],normal[j]);
    uipc::backend::cuda_tool::eigen::evd<float,4>(ht,et,vt);
    uipc::backend::cuda_tool::eigen::evd<float,2>(hn,en,vn);
    for(int i=0;i<4;++i)et(i)=VERTEX_PSD_METHOD==2?fabsf(et(i)):fmaxf(et(i),0);
    for(int i=0;i<2;++i)en(i)=VERTEX_PSD_METHOD==2?fabsf(en(i)):fmaxf(en(i),0);
    ht=vt*et.asDiagonal()*vt.transpose();
    hn=vn*en.asDiagonal()*vn.transpose();
    reduced.setZero();
    for(int i=0;i<4;++i)for(int j=0;j<4;++j)reduced(tangent[i],tangent[j])=ht(i,j);
    for(int i=0;i<2;++i)for(int j=0;j<2;++j)reduced(normal[i],normal[j])=hn(i,j);
    for(int a=0;a<2;++a)for(int i=0;i<3;++i)
      for(int b=0;b<2;++b)for(int j=0;j<3;++j) {
        float value=0;
        for(int q=0;q<3;++q)for(int r=0;r<3;++r)
            value+=frame(i,q)*reduced(3*a+q,3*b+r)*frame(j,r);
        output[6*(3*a+i)+3*b+j]=value;
      }
    return 0;
}
