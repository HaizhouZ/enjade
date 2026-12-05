// Graph-capturable dense algebra for the current cloth coarse operator.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <memory>

namespace {
struct Galerkin {
  cublasHandle_t blas{};
  cusolverDnHandle_t solver{};
  void *blas_workspace{};
  float *factor_workspace{};
  int workspace_size{};
  ~Galerkin() {
    if (blas)
      cublasDestroy(blas);
    if (solver)
      cusolverDnDestroy(solver);
    cudaFree(factor_workspace);
    cudaFree(blas_workspace);
  }
};
constexpr size_t blas_bytes = 4 << 20;
} // namespace

extern "C" void *vertex_galerkin_create(int m, float *matrix) {
  std::unique_ptr<Galerkin> p(new (std::nothrow) Galerkin);
  if (!p || cublasCreate(&p->blas) || cusolverDnCreate(&p->solver) ||
      cusolverDnSpotrf_bufferSize(p->solver, CUBLAS_FILL_MODE_LOWER, m, matrix,
                                  m, &p->workspace_size) ||
      cudaMalloc(&p->factor_workspace, sizeof(float) * p->workspace_size) ||
      cudaMalloc(&p->blas_workspace, blas_bytes))
    return nullptr;
  return p.release();
}

extern "C" void vertex_galerkin_destroy(Galerkin *p) { delete p; }

// Column-major LAPACK layout. Only the lowest k vectors are back-transformed.
extern "C" int vertex_galerkin_spectrum(Galerkin *p, cudaStream_t stream, int n,
                                        int k, float *matrix, float *values,
                                        int *info) {
  int count = 0, size = 0;
  if (cusolverDnSetStream(p->solver, stream) ||
      cusolverDnSsyevdx_bufferSize(p->solver, CUSOLVER_EIG_MODE_VECTOR,
                                   CUSOLVER_EIG_RANGE_I, CUBLAS_FILL_MODE_LOWER,
                                   n, matrix, n, 0, 0, 1, k, &count, values,
                                   &size))
    return 1;
  float *work = nullptr;
  if (cudaMallocAsync(&work, sizeof(float) * size, stream))
    return 2;
  auto status =
      cusolverDnSsyevdx(p->solver, CUSOLVER_EIG_MODE_VECTOR,
                        CUSOLVER_EIG_RANGE_I, CUBLAS_FILL_MODE_LOWER, n, matrix,
                        n, 0, 0, 1, k, &count, values, work, size, info);
  if (cudaFreeAsync(work, stream) || status || count != k)
    return 3;
  return 0;
}

extern "C" int vertex_galerkin_solve(Galerkin *p, cudaStream_t stream,
                                     int nodes, int soft, int k,
                                     const float *basis, const float *image,
                                     float *matrix, float *rhs, float *weights,
                                     float *correction, int *info,
                                     float *original) {
  const float one = 1, zero = 0, minus = -1;
  const int m = 3 * k;
  if (cublasSetStream(p->blas, stream) ||
      cublasSetWorkspace(p->blas, p->blas_workspace, blas_bytes) ||
      cusolverDnSetStream(p->solver, stream))
    return 1;
  // One scalar topology basis serves all three displacement components.
  // Each GEMM writes a disjoint row band of the column-major coarse matrix.
  for (int axis = 0; axis < 3; ++axis) {
    if (cublasSgemm(p->blas, CUBLAS_OP_T, CUBLAS_OP_N, k, m, soft, &one, basis,
                    soft, image + size_t(axis) * m * nodes, nodes, &zero,
                    matrix + axis * k, m))
      return 2;
  }
  if (cublasSgemm(p->blas, CUBLAS_OP_T, CUBLAS_OP_T, k, 3, soft, &one, basis,
                  soft, rhs, 3, &zero, weights, k))
    return 2;
  if (cusolverDnSpotrf(p->solver, CUBLAS_FILL_MODE_LOWER, m, matrix, m,
                       p->factor_workspace, p->workspace_size, info))
    return 3;
  if (cublasStrsv(p->blas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N,
                  CUBLAS_DIAG_NON_UNIT, m, matrix, m, weights, 1) ||
      cublasStrsv(p->blas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T,
                  CUBLAS_DIAG_NON_UNIT, m, matrix, m, weights, 1))
    return 4;
  if (cudaMemcpyAsync(original, rhs, 3 * nodes * sizeof(float),
                      cudaMemcpyDeviceToDevice, stream) ||
      cublasSgemm(p->blas, CUBLAS_OP_T, CUBLAS_OP_T, 3, soft, k, &one, weights,
                  k, basis, soft, &zero, correction, 3) ||
      cublasSgemvStridedBatched(p->blas, CUBLAS_OP_N, nodes, m, &minus, image,
                                nodes, size_t(nodes) * m, weights, 1, 0, &one,
                                rhs, 3, 1, 3))
    return 5;
  return 0;
}

// The inner generalized solver updates the rigid inertia load in-place on the
// remaining RHS. Add the rigid rows of A*x0 back before publishing that RHS.
extern "C" int vertex_galerkin_restore_rigid(
    Galerkin *p, cudaStream_t stream, int nodes, int soft, int m,
    const float *image, const float *weights, const float *rhs, float *original) {
  const int rigid = nodes - soft;
  const float one = 1;
  if (!rigid)
    return 0;
  if (cublasSetStream(p->blas, stream) ||
      cublasSetWorkspace(p->blas, p->blas_workspace, blas_bytes) ||
      cudaMemcpyAsync(original + 3 * soft, rhs + 3 * soft, 3 * rigid * sizeof(float),
                      cudaMemcpyDeviceToDevice, stream))
    return 1;
  return cublasSgemvStridedBatched(p->blas, CUBLAS_OP_N, rigid, m, &one,
                                   image + soft, nodes, size_t(nodes) * m,
                                   weights, 1, 0, &one, original + 3 * soft, 3, 1, 3);
}
