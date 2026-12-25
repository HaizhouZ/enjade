#pragma once
#include <cuda_runtime.h>

// Packed xyz storage shared by the native solvers and their tensor views.
template <class T> struct Vector3 {
  T x, y, z;
  __device__ T &operator[](int i) { return i == 0 ? x : i == 1 ? y : z; }
  __device__ Vector3 operator+(Vector3 b) const { return {x + b.x, y + b.y, z + b.z}; }
  __device__ Vector3 operator-(Vector3 b) const { return {x - b.x, y - b.y, z - b.z}; }
  __device__ Vector3 operator*(T s) const { return {x * s, y * s, z * s}; }
  friend __device__ T dot(Vector3 a, Vector3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
  }
  friend __device__ Vector3 cross(Vector3 a, Vector3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
  }
};
static_assert(sizeof(Vector3<float>) == sizeof(float3));
static_assert(sizeof(Vector3<double>) == sizeof(double3));
