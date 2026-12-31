// The CUDA cooperative-groups implementation is linked into native CuTe kernels.
#include <cooperative_groups.h>

extern "C" __device__ void vertex_grid_sync() {
  cooperative_groups::this_grid().sync();
}
