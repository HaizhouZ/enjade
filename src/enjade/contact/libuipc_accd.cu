// Optional native narrow phase for the EnJade CCD comparison.
#include <cuda_runtime.h>
#include <utils/codim_thickness.h>
#include <utils/distance/distance_flagged.h>

#include <utils/distance/ccd.h>

namespace uc = uipc::backend::cuda;
using uipc::Vector3;

struct MeshInput {
  const int *layout, *queue, *sizes;
  const float *parameters, *position, *delta;
  float *alpha;
  int worlds, vertices, capacity, layout_stride, parameter_stride;
  int tri_field, edge_field, mask_field, body_count_field, owner_field;
  int filter_field, thickness_field;
  double radius;
};

template <int split>
__device__ void consider_axis(const Vector3 (&x)[4], Vector3 axis,
                              double &best, Vector3 &normal) {
  double length = axis.norm();
  if (!(length > 0)) return;
  axis /= length;
  double separation = INFINITY;
  for (int i = 0; i < split; ++i)
    for (int j = split; j < 4; ++j)
      separation = fmin(separation, axis.dot(x[i] - x[j]));
  if (separation > best) {
    best = separation;
    normal = axis;
  }
}

template <bool vt>
__device__ double supporting_axis(const Vector3 (&x)[4], Vector3 &normal) {
  constexpr int split = vt ? 1 : 2;
  double best = -INFINITY;
  for (int i = 0; i < split; ++i) {
    for (int j = split; j < 4; ++j) {
      Vector3 diff = x[i] - x[j];
      consider_axis<split>(x, diff, best, normal);
      for (int k = 0; k < 4; ++k) {
        Vector3 edge = k < split ? x[k]-x[i] : x[k]-x[j];
        if (edge.squaredNorm() > 0)
          consider_axis<split>(x, diff - edge * (diff.dot(edge) / edge.squaredNorm()), best, normal);
      }
    }
  }
  Vector3 n = (vt ? x[2]-x[1] : x[1]-x[0]).cross(x[3]-x[2]);
  if (n.dot(x[0]-x[3]) < 0) n = -n;
  consider_axis<split>(x, n, best, normal);
  return best;
}

// Interpolating two unit normals gives a vector of norm at most one.
// The projection of each vertex-pair difference on it is quadratic. Its
// three Bernstein coefficients bound the separation throughout the sweep.
template <bool vt>
__device__ bool separates_after_roundoff(const Vector3 (&x)[4], const Vector3 (&dx)[4],
                                         double thickness) {
  constexpr int split = vt ? 1 : 2;
  double scale = thickness;
  Vector3 y[4], n0 = Vector3::Zero(), n1 = Vector3::Zero();
  for (int k = 0; k < 4; ++k) {
    scale = fmax(scale, x[k].cwiseAbs().maxCoeff());
    y[k] = x[k] + dx[k];
  }
  double start = supporting_axis<vt>(x, n0);
  if (!(start > 0 && start >= thickness - 2.0 * 0x1p-23 * scale)) return false;
  if (!(supporting_axis<vt>(y, n1) >= thickness)) return false;
  double bound = fmin(start, thickness);
  for (int i = 0; i < split; ++i)
    for (int j = split; j < 4; ++j)
      if (!(0.5 * (n0.dot(y[i]-y[j]) + n1.dot(x[i]-x[j])) >= bound))
        return false;
  return true;
}

template <bool vt> __device__ __forceinline__ void sweep_pairs(MeshInput q) {
  const int w = blockIdx.y, kind = vt ? 0 : 1;
  const int *layout = q.layout + w * q.layout_stride;
  const float *params = q.parameters + w * q.parameter_stride;
  const int count = q.sizes[2 * w + kind];
  auto *result = reinterpret_cast<unsigned *>(q.alpha + 3 * w + kind);
  for (int i = (blockIdx.x / 2) * blockDim.x + threadIdx.x; i < count;
       i += (gridDim.x / 2) * blockDim.x) {
    const int slot = w * q.capacity + (vt ? i : q.capacity - 1 - i);
    int left = q.queue[2 * slot], right = q.queue[2 * slot + 1], ids[4];
    if constexpr (vt) {
      ids[0] = left;
      for (int j = 0; j < 3; ++j)
        ids[j + 1] = layout[layout[q.tri_field] + 3 * right + j];
    } else {
      for (int j = 0; j < 2; ++j) {
        ids[j] = layout[layout[q.edge_field] + 4 * left + 2 + j];
        ids[j + 2] = layout[layout[q.edge_field] + 4 * right + 2 + j];
      }
    }
    constexpr int split = vt ? 1 : 2;
    bool excluded = false, affine = false;
    for (int j = 0; j < 4; ++j) {
      if (layout[q.mask_field] && !layout[layout[q.mask_field] + ids[j]])
        excluded = true;
      if (j < split)
        for (int k = split; k < 4; ++k)
          excluded |= ids[j] == ids[k];
    }
    if (layout[q.body_count_field]) {
      const int *owner = layout + layout[q.owner_field];
      int a = owner[ids[0]], b = owner[ids[3]];
      affine = a >= 0 || b >= 0;
      bool same = a >= 0;
      for (int j = 1; j < 4; ++j)
        same &= owner[ids[j]] == a;
      excluded |=
          same ||
          (a >= 0 && b >= 0 && layout[q.filter_field] &&
           layout[layout[q.filter_field] + a * layout[q.body_count_field] + b]);
    }
    if (excluded)
      continue;
    Vector3 x[4], dx[4];
    double r[4];
    for (int j = 0; j < 4; ++j) {
      int offset = 3 * (w * q.vertices + ids[j]);
      for (int k = 0; k < 3; ++k) {
        x[j][k] = q.position[offset + k];
        dx[j][k] = q.delta[offset + k];
      }
      r[j] = params[layout[q.thickness_field] + ids[j]];
    }
    double thickness = vt ? uc::PT_thickness(r[0], r[1], r[2], r[3])
                          : uc::EE_thickness(r[0], r[1], r[2], r[3]);
    // ABD publishes float32 vertices after advancing the affine transform.
    // Preserve roundoff clearance when the physical surface has zero thickness.
    if (thickness == 0 && affine) {
      double scale = 0;
      for (int j = 0; j < 4; ++j)
        scale = fmax(scale, x[j].cwiseAbs().maxCoeff() + dx[j].cwiseAbs().maxCoeff());
      // Four float ulps at the scale of the swept coordinates.
      thickness = 4 * 0x1p-23 * scale;
      Vector3 axis = Vector3::Zero();
      if (supporting_axis<vt>(x, axis) <= thickness) {
        if (!separates_after_roundoff<vt>(x, dx, 0.0))
          atomicMin(result, 0u);
        continue;
      }
    }
    double window = thickness + q.radius;
    // ACCD advances monotonically. The current minimum of this kind is
    // an upper cutoff, even when a different block lowers it later.
    // Keep the cutoff above libuipc's tiny-step backtracking range (1e-8).
    const float best = __uint_as_float(atomicAdd(result, 0u));
    if (best == 0.0f) continue;
    double toi = best < 1.0f ? fmax(1.e-7, double(best)) : 1.1;
    bool hit = false;
    if constexpr (vt) {
      if (uc::distance::point_triangle_ccd_broadphase(
              x[0], x[1], x[2], x[3], dx[0], dx[1], dx[2], dx[3], window))
        hit = uc::distance::point_triangle_ccd(x[0], x[1], x[2], x[3], dx[0],
                                               dx[1], dx[2], dx[3], 0.001,
                                               thickness, 1000, toi);
    } else {
      if (uc::distance::edge_edge_ccd_broadphase(x[0], x[1], x[2], x[3], dx[0],
                                                 dx[1], dx[2], dx[3], window))
        hit = uc::distance::edge_edge_ccd(x[0], x[1], x[2], x[3], dx[0], dx[1],
                                          dx[2], dx[3], 0.001, thickness, 1000,
                                          toi);
    }
    if (hit && toi <= 0 && separates_after_roundoff<vt>(x, dx, thickness))
      continue;
    if (hit && !(toi >= 1.0))
      atomicMin(result, __float_as_uint(__double2float_rd(fmax(0.0, toi))));
  }
}

// Interleave whole VT and EE blocks. A long-running pair in one queue
// no longer holds up the start of the other queue.
__global__ void mesh_accd(MeshInput q) {
  if (blockIdx.x & 1)
    sweep_pairs<false>(q);
  else
    sweep_pairs<true>(q);
}

extern "C" cudaError_t enjade_accd(MeshInput q, cudaStream_t stream) {
  constexpr int threads = 64;
  const int blocks = max(1, min(1024, (q.capacity + threads - 1) / threads));
  mesh_accd<<<dim3(2 * blocks, q.worlds), threads, 0, stream>>>(q);
  return cudaPeekAtLastError();
}
