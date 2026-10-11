#if defined(_MSC_VER) && !defined(__clang__) && _MSC_VER < 1940
#define _tl_orig_alignas alignas
#define alignas(N) _tl_orig_alignas((N) <= 64 ? (N) : 64)
#include <cuda.h>
#undef alignas
#define alignas _tl_orig_alignas
#endif
#include <tl_templates/cuda/reduce.h>
#include <tl_templates/cuda/scan.h>
#include <tl_templates/cuda/ldsm.h>
#include <tl_templates/cuda/threadblock_swizzle.h>
#include <tl_templates/cuda/debug.h>
#ifdef ENABLE_BF16
#include <tl_templates/cuda/cuda_bf16_fallbacks.cuh>
#endif

__device__ __forceinline__ void element_device0(float* __restrict__ Blocks, const float* __restrict__ F, float* __restrict__ Forces, const float* __restrict__ GS, const float* __restrict__ Geo, const float* __restrict__ GeoTail, const int* __restrict__ I, const float* __restrict__ MS, const float* __restrict__ Mat, const float* __restrict__ MatTail, const float* __restrict__ Prior, const float* __restrict__ Q, const int* __restrict__ Records, int blocks, int elements, int force_elements, int force_offset, int nf, int ni, int offset, int worlds);
__device__ __forceinline__ void  element_device0(float* __restrict__ Blocks, const float* __restrict__ F, float* __restrict__ Forces, const float* __restrict__ GS, const float* __restrict__ Geo, const float* __restrict__ GeoTail, const int* __restrict__ I, const float* __restrict__ MS, const float* __restrict__ Mat, const float* __restrict__ MatTail, const float* __restrict__ Prior, const float* __restrict__ Q, const int* __restrict__ Records, int blocks, int elements, int force_elements, int force_offset, int nf, int ni, int offset, int worlds) {
  float x[12];
  float p[9];
  float geo[24];
  float aa = 0x0p+0f/*0.000000e+00*/;
  float bb = 0x0p+0f/*0.000000e+00*/;
  float ab = 0x0p+0f/*0.000000e+00*/;
  float normal[3];
  float mid = 0x0p+0f/*0.000000e+00*/;
  float half = 0x0p+0f/*0.000000e+00*/;
  float radius = 0x0p+0f/*0.000000e+00*/;
  float positive = 0x0p+0f/*0.000000e+00*/;
  float negative = 0x0p+0f/*0.000000e+00*/;
  float correction[5];
  float scale = 0x0p+0f/*0.000000e+00*/;
  float high = 0x0p+0f/*0.000000e+00*/;
  float low = 0x0p+0f/*0.000000e+00*/;
  float average = 0x0p+0f/*0.000000e+00*/;
  float slope = 0x0p+0f/*0.000000e+00*/;
  float normal_1[3];
  float coefficients[5];
  float metric[3];
  float tangent[8];
  int ids[4];
  float q[4];
  float cache[32];
  float product = 0x0p+0f/*0.000000e+00*/;
  float error = 0x0p+0f/*0.000000e+00*/;
  float force[3];
  float h[9];
  float mu = 0x0p+0f/*0.000000e+00*/;
  float damp = 0x0p+0f/*0.000000e+00*/;
  float f0[3];
  float f1[3];
  float aa_1 = 0x0p+0f/*0.000000e+00*/;
  float bb_1 = 0x0p+0f/*0.000000e+00*/;
  float ab_1 = 0x0p+0f/*0.000000e+00*/;
  float J = 0x0p+0f/*0.000000e+00*/;
  float ln = 0x0p+0f/*0.000000e+00*/;
  float alpha = 0x0p+0f/*0.000000e+00*/;
  float s = 0x0p+0f/*0.000000e+00*/;
  float m0 = 0x0p+0f/*0.000000e+00*/;
  float m1 = 0x0p+0f/*0.000000e+00*/;
  float ff[3];
  float dj[3];
  float g0[3];
  float g1[3];
  float normal_2[3];
  float correction_1[5];
  float diag = 0x0p+0f/*0.000000e+00*/;
  float hh[9];
  float normal_excess = 0x0p+0f/*0.000000e+00*/;
  float v0[3];
  float v1[3];
  float v2[3];
  float r0 = 0x0p+0f/*0.000000e+00*/;
  float r1 = 0x0p+0f/*0.000000e+00*/;
  float r2 = 0x0p+0f/*0.000000e+00*/;
  if ((((((int)0) * 128) + ((int)0)) / worlds) < elements) {
    int idx = Records[((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) / ((int64_t)worlds)) * (int64_t)7)];
    int g = Records[(((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) / ((int64_t)worlds)) * (int64_t)7) + (int64_t)1)];
    int mat = Records[(((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) / ((int64_t)worlds)) * (int64_t)7) + (int64_t)2)];
    float dt = F[(((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)) * ((int64_t)nf)) + ((int64_t)I[(((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)) * ((int64_t)ni)) + (int64_t)48)]))];
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
      ids[c] = Records[((((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) / ((int64_t)worlds)) * (int64_t)7) + ((int64_t)c)) + (int64_t)3)];
      *(float4*)(q + 0) = *(float4*)(Q + (((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)) * (int64_t)4) + ((((int64_t)ids[((int64_t)c)]) * ((int64_t)worlds)) * (int64_t)4)));
      #pragma unroll
      for (int j = 0; j < 3; ++j) {
        x[((c * 3) + j)] = q[j];
      }
    }
    #pragma unroll
    for (int j_1 = 0; j_1 < 32; ++j_1) {
      cache[j_1] = 0x0p+0f/*0.000000e+00*/;
    }
    float v_ = MatTail[((((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)) * (int64_t)2) + ((((int64_t)mat) * ((int64_t)worlds)) * (int64_t)2)) + (int64_t)1)];
    int flags = ((int)(*(uint *)(&(v_))));
    #pragma unroll
    for (int j_2 = 0; j_2 < 4; ++j_2) {
      p[j_2] = (Geo[((((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)) * (int64_t)4) + ((((int64_t)g) * ((int64_t)worlds)) * (int64_t)4)) + ((int64_t)j_2))] * GS[0]);
    }
    #pragma unroll
    for (int a = 0; a < 8; ++a) {
      #pragma unroll
      for (int i = 0; i < 3; ++i) {
        geo[((a * 3) + i)] = 0x0p+0f/*0.000000e+00*/;
      }
    }
    #pragma unroll
    for (int i_1 = 0; i_1 < 2; ++i_1) {
      #pragma unroll
      for (int k = 0; k < 3; ++k) {
        geo[((i_1 * 3) + k)] = (((x[(k + 3)] - x[k]) * p[i_1]) + ((x[(k + 6)] - x[k]) * p[(i_1 + 2)]));
      }
    }
    aa = 0x0p+0f/*0.000000e+00*/;
    bb = 0x0p+0f/*0.000000e+00*/;
    ab = 0x0p+0f/*0.000000e+00*/;
    #pragma unroll
    for (int k_1 = 0; k_1 < 3; ++k_1) {
      aa = (aa + (geo[k_1] * geo[k_1]));
      bb = (bb + (geo[(k_1 + 3)] * geo[(k_1 + 3)]));
      ab = (ab + (geo[k_1] * geo[(k_1 + 3)]));
    }
    geo[18] = aa;
    geo[19] = bb;
    geo[20] = ab;
    #pragma unroll
    for (int k_2 = 0; k_2 < 3; ++k_2) {
      product = __fmul_rn(geo[((k_2 + 2) % 3)], geo[(((k_2 + 1) % 3) + 3)]);
      error = __fmaf_rn((geo[((k_2 + 2) % 3)] * -0x1p+0f/*-1.000000e+00*/), geo[(((k_2 + 1) % 3) + 3)], product);
      normal[k_2] = (__fmaf_rn(geo[((k_2 + 1) % 3)], geo[(((k_2 + 2) % 3) + 3)], (product * -0x1p+0f/*-1.000000e+00*/)) + error);
    }
    geo[21] = sqrtf(max((((normal[0] * normal[0]) + (normal[1] * normal[1])) + (normal[2] * normal[2])), 0x1.79ca10c924223p-67f/*1.000000e-20*/));
    #pragma unroll
    for (int k_3 = 0; k_3 < 3; ++k_3) {
      normal[k_3] = (normal[k_3] / geo[21]);
      geo[(k_3 + 6)] = normal[k_3];
    }
    #pragma unroll
    for (int k_4 = 0; k_4 < 3; ++k_4) {
      geo[(k_4 + 9)] = ((geo[(((k_4 + 1) % 3) + 3)] * normal[((k_4 + 2) % 3)]) - (geo[(((k_4 + 2) % 3) + 3)] * normal[((k_4 + 1) % 3)]));
      geo[(k_4 + 12)] = ((normal[((k_4 + 1) % 3)] * geo[((k_4 + 2) % 3)]) - (normal[((k_4 + 2) % 3)] * geo[((k_4 + 1) % 3)]));
    }
    float mu_1 = (Mat[(((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)) * (int64_t)4) + ((((int64_t)mat) * ((int64_t)worlds)) * (int64_t)4))] * MS[0]);
    float lm = (Mat[((((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)) * (int64_t)4) + ((((int64_t)mat) * ((int64_t)worlds)) * (int64_t)4)) + (int64_t)3)] * MS[3]);
    float condval;
    if ((0 < (flags & 2))) {
      condval = (((0x1p+1f/*2.000000e+00*/ * Mat[((((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)) * (int64_t)4) + ((((int64_t)mat) * ((int64_t)worlds)) * (int64_t)4)) + (int64_t)2)]) * MS[2]) / dt);
    } else {
      condval = 0x0p+0f/*0.000000e+00*/;
    }
    float damping = condval;
    float measure = (GeoTail[((((int64_t)g) * ((int64_t)worlds)) + (((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)))] * GS[1]);
    float alpha_1 = (0x1p+0f/*1.000000e+00*/ + (MatTail[(((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)) * (int64_t)2) + ((((int64_t)mat) * ((int64_t)worlds)) * (int64_t)2))] * MS[4]));
    float s_1 = (lm * (geo[21] - alpha_1));
    float aa_2 = geo[18];
    float bb_2 = geo[19];
    float ab_2 = geo[20];
    float J_1 = geo[21];
    mid = (0x1p-1f/*5.000000e-01*/ * (aa_2 + bb_2));
    half = (0x1p-1f/*5.000000e-01*/ * (bb_2 - aa_2));
    radius = sqrtf(((half * half) + (ab_2 * ab_2)));
    positive = max(0x0p+0f/*0.000000e+00*/, (mu_1 + s_1));
    negative = max(0x0p+0f/*0.000000e+00*/, (mu_1 - s_1));
    correction[3] = (0x1p-1f/*5.000000e-01*/ * (positive + negative));
    correction[4] = (0x1p-1f/*5.000000e-01*/ * (positive - negative));
    scale = (s_1 / J_1);
    high = (correction[3] - max(0x0p+0f/*0.000000e+00*/, (mu_1 + (scale * (mid + radius)))));
    low = (correction[3] - max(0x0p+0f/*0.000000e+00*/, (mu_1 + (scale * max(0x0p+0f/*0.000000e+00*/, (mid - radius))))));
    average = (0x1p-1f/*5.000000e-01*/ * (high + low));
    slope = ((0x1p-1f/*5.000000e-01*/ * (high - low)) / max(radius, 0x1.79ca10c924223p-67f/*1.000000e-20*/));
    correction[0] = (average + (slope * half));
    correction[1] = ((slope * -0x1p+0f/*-1.000000e+00*/) * ab_2);
    correction[2] = (average - (slope * half));
    #pragma unroll
    for (int k_5 = 0; k_5 < 3; ++k_5) {
      normal_1[k_5] = geo[(k_5 + 6)];
    }
    #pragma unroll
    for (int i_2 = 0; i_2 < 4; ++i_2) {
      coefficients[i_2] = (Mat[((((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)) * (int64_t)4) + ((((int64_t)mat) * ((int64_t)worlds)) * (int64_t)4)) + ((int64_t)i_2))] * MS[i_2]);
    }
    coefficients[4] = (0x1p+0f/*1.000000e+00*/ + (MatTail[(((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)) * (int64_t)2) + ((((int64_t)mat) * ((int64_t)worlds)) * (int64_t)2))] * MS[4]));
    #pragma unroll
    for (int i_3 = 0; i_3 < 3; ++i_3) {
      metric[i_3] = (Prior[((((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)) * (int64_t)4) + ((((int64_t)idx) * ((int64_t)worlds)) * (int64_t)4)) + ((int64_t)i_3))] + ((float)(i_3 != 1)));
      tangent[i_3] = normal_1[i_3];
    }
    #pragma unroll
    for (int i_4 = 0; i_4 < 5; ++i_4) {
      tangent[(i_4 + 3)] = correction[i_4];
    }
    #pragma unroll
    for (int order = 0; order < 3; ++order) {
      #pragma unroll
      for (int i_5 = 0; i_5 < 3; ++i_5) {
        force[i_5] = 0x0p+0f/*0.000000e+00*/;
        #pragma unroll
        for (int j_3 = 0; j_3 < 3; ++j_3) {
          h[((i_5 * 3) + j_3)] = 0x0p+0f/*0.000000e+00*/;
        }
      }
      mu = coefficients[0];
      damp = coefficients[2];
      if (0 < (flags & 1)) {
        #pragma unroll
        for (int k_6 = 0; k_6 < 3; ++k_6) {
          f0[k_6] = geo[k_6];
          f1[k_6] = geo[(k_6 + 3)];
        }
        aa_1 = geo[18];
        bb_1 = geo[19];
        ab_1 = geo[20];
        J = geo[21];
        ln = coefficients[3];
        alpha = coefficients[4];
        s = (ln * (J - alpha));
        m0 = ((((p[0] * ((float)(order == 1))) - (p[0] * ((float)(order == 0)))) + (p[2] * ((float)(order == 2)))) - (p[2] * ((float)(order == 0))));
        m1 = ((((p[1] * ((float)(order == 1))) - (p[1] * ((float)(order == 0)))) + (p[3] * ((float)(order == 2)))) - (p[3] * ((float)(order == 0))));
        #pragma unroll
        for (int k_7 = 0; k_7 < 3; ++k_7) {
          g0[k_7] = geo[(k_7 + 9)];
          g1[k_7] = geo[(k_7 + 12)];
          ff[k_7] = (((((mu * f0[k_7]) + (s * g0[k_7])) * m0) + (((mu * f1[k_7]) + (s * g1[k_7])) * m1)) * -0x1p+0f/*-1.000000e+00*/);
          dj[k_7] = ((g0[k_7] * m0) + (g1[k_7] * m1));
        }
        #pragma unroll
        for (int i_6 = 0; i_6 < 3; ++i_6) {
          normal_2[i_6] = tangent[i_6];
        }
        #pragma unroll
        for (int i_7 = 0; i_7 < 5; ++i_7) {
          correction_1[i_7] = tangent[(i_7 + 3)];
        }
        diag = (correction_1[3] * ((m0 * m0) + (m1 * m1)));
        #pragma unroll
        for (int i_8 = 0; i_8 < 3; ++i_8) {
          #pragma unroll
          for (int j_4 = 0; j_4 < 3; ++j_4) {
            float condval_1;
            if ((i_8 == j_4)) {
              condval_1 = diag;
            } else {
              condval_1 = 0x0p+0f/*0.000000e+00*/;
            }
            hh[((i_8 * 3) + j_4)] = condval_1;
          }
        }
        float scale_1 = ln;
        #pragma unroll
        for (int i_9 = 0; i_9 < 3; ++i_9) {
          #pragma unroll
          for (int j_5 = 0; j_5 < 3; ++j_5) {
            hh[((i_9 * 3) + j_5)] = (hh[((i_9 * 3) + j_5)] + ((scale_1 * dj[i_9]) * dj[j_5]));
          }
        }
        normal_excess = ((((correction_1[0] * m0) * m0) + (((0x1p+1f/*2.000000e+00*/ * correction_1[1]) * m0) * m1)) + ((correction_1[2] * m1) * m1));
        float scale_2 = (normal_excess * -0x1p+0f/*-1.000000e+00*/);
        #pragma unroll
        for (int i_10 = 0; i_10 < 3; ++i_10) {
          #pragma unroll
          for (int j_6 = 0; j_6 < 3; ++j_6) {
            hh[((i_10 * 3) + j_6)] = (hh[((i_10 * 3) + j_6)] + ((scale_2 * normal_2[i_10]) * normal_2[j_6]));
          }
        }
        if (0 < (flags & 2)) {
          #pragma unroll
          for (int k_8 = 0; k_8 < 3; ++k_8) {
            v0[k_8] = ((0x1p+1f/*2.000000e+00*/ * m0) * f0[k_8]);
            v1[k_8] = ((m0 * f1[k_8]) + (m1 * f0[k_8]));
            v2[k_8] = ((0x1p+1f/*2.000000e+00*/ * m1) * f1[k_8]);
          }
          r0 = ((aa_1 - metric[0]) / dt);
          r1 = ((ab_1 - metric[1]) / dt);
          r2 = ((bb_1 - metric[2]) / dt);
          #pragma unroll
          for (int k_9 = 0; k_9 < 3; ++k_9) {
            ff[k_9] = (ff[k_9] + ((damp * -0x1p+0f/*-1.000000e+00*/) * (((v0[k_9] * r0) + (v1[k_9] * (0x1p+1f/*2.000000e+00*/ * r1))) + (v2[k_9] * r2))));
          }
          float scale_3 = (damp / dt);
          #pragma unroll
          for (int i_11 = 0; i_11 < 3; ++i_11) {
            #pragma unroll
            for (int j_7 = 0; j_7 < 3; ++j_7) {
              hh[((i_11 * 3) + j_7)] = (hh[((i_11 * 3) + j_7)] + ((scale_3 * v0[i_11]) * v0[j_7]));
            }
          }
          float scale_4 = ((0x1p+1f/*2.000000e+00*/ * damp) / dt);
          #pragma unroll
          for (int i_12 = 0; i_12 < 3; ++i_12) {
            #pragma unroll
            for (int j_8 = 0; j_8 < 3; ++j_8) {
              hh[((i_12 * 3) + j_8)] = (hh[((i_12 * 3) + j_8)] + ((scale_4 * v1[i_12]) * v1[j_8]));
            }
          }
          float scale_5 = (damp / dt);
          #pragma unroll
          for (int i_13 = 0; i_13 < 3; ++i_13) {
            #pragma unroll
            for (int j_9 = 0; j_9 < 3; ++j_9) {
              hh[((i_13 * 3) + j_9)] = (hh[((i_13 * 3) + j_9)] + ((scale_5 * v2[i_13]) * v2[j_9]));
            }
          }
        }
        #pragma unroll
        for (int k_10 = 0; k_10 < 3; ++k_10) {
          force[k_10] = (force[k_10] + (ff[k_10] * measure));
        }
        #pragma unroll
        for (int i_14 = 0; i_14 < 3; ++i_14) {
          #pragma unroll
          for (int j_10 = 0; j_10 < 3; ++j_10) {
            h[((i_14 * 3) + j_10)] = (h[((i_14 * 3) + j_10)] + (hh[((i_14 * 3) + j_10)] * measure));
          }
        }
      }
      #pragma unroll
      for (int i_15 = 0; i_15 < 3; ++i_15) {
        Forces[((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) + ((((((int64_t)order) * (int64_t)3) + ((int64_t)i_15)) * ((int64_t)worlds)) * ((int64_t)force_elements))) + (((int64_t)force_offset) * ((int64_t)worlds)))] = force[i_15];
      }
    }
    #pragma unroll
    for (int j_11 = 0; j_11 < 24; ++j_11) {
      Blocks[((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) + ((((int64_t)j_11) * ((int64_t)worlds)) * ((int64_t)blocks))) + (((int64_t)offset) * ((int64_t)worlds)))] = geo[j_11];
    }
    #pragma unroll
    for (int j_12 = 0; j_12 < 3; ++j_12) {
      Blocks[((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) + (((((int64_t)j_12) + (int64_t)24) * ((int64_t)worlds)) * ((int64_t)blocks))) + (((int64_t)offset) * ((int64_t)worlds)))] = normal_1[j_12];
    }
    #pragma unroll
    for (int j_13 = 0; j_13 < 5; ++j_13) {
      Blocks[((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) + (((((int64_t)j_13) + (int64_t)27) * ((int64_t)worlds)) * ((int64_t)blocks))) + (((int64_t)offset) * ((int64_t)worlds)))] = correction[j_13];
    }
  }
}


#if defined(_MSC_VER) && !defined(__clang__) && _MSC_VER < 1940
#define _tl_orig_alignas alignas
#define alignas(N) _tl_orig_alignas((N) <= 64 ? (N) : 64)
#include <cuda.h>
#undef alignas
#define alignas _tl_orig_alignas
#endif
#include <tl_templates/cuda/reduce.h>
#include <tl_templates/cuda/scan.h>
#include <tl_templates/cuda/ldsm.h>
#include <tl_templates/cuda/threadblock_swizzle.h>
#include <tl_templates/cuda/debug.h>
#ifdef ENABLE_BF16
#include <tl_templates/cuda/cuda_bf16_fallbacks.cuh>
#endif

__device__ __forceinline__ void element_device1(float* __restrict__ Blocks, const float* __restrict__ F, float* __restrict__ Forces, const float* __restrict__ GS, const float* __restrict__ Geo, const int* __restrict__ I, const float* __restrict__ MS, const float* __restrict__ Mat, const uint* __restrict__ MatTail, const float* __restrict__ Prior, const float* __restrict__ Q, const int* __restrict__ Records, int blocks, int elements, int force_elements, int force_offset, int nf, int ni, int offset, int worlds);
__device__ __forceinline__ void  element_device1(float* __restrict__ Blocks, const float* __restrict__ F, float* __restrict__ Forces, const float* __restrict__ GS, const float* __restrict__ Geo, const int* __restrict__ I, const float* __restrict__ MS, const float* __restrict__ Mat, const uint* __restrict__ MatTail, const float* __restrict__ Prior, const float* __restrict__ Q, const int* __restrict__ Records, int blocks, int elements, int force_elements, int force_offset, int nf, int ni, int offset, int worlds) {
  int ids[4];
  float x[12];
  float cache[32];
  float angle[2];
  float gradient[12];
  float edge[3];
  float eh[3];
  float a[3];
  float b[3];
  float c[3];
  float d[3];
  float n1[3];
  float n2[3];
  float value = 0x0p+0f/*0.000000e+00*/;
  float grad[12];
  float cr[3];
  float theta[1];
  int valid[1];
  float q[4];
  float force[3];
  float grad_1[3];
  float h[9];
  float stiff = 0x0p+0f/*0.000000e+00*/;
  float damp = 0x0p+0f/*0.000000e+00*/;
  int entry = 0;
  float k = 0x0p+0f/*0.000000e+00*/;
  float delta = 0x0p+0f/*0.000000e+00*/;
  if ((((((int)0) * 128) + ((int)0)) / worlds) < elements) {
    int idx = Records[((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) / ((int64_t)worlds)) * (int64_t)7)];
    int g = Records[(((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) / ((int64_t)worlds)) * (int64_t)7) + (int64_t)1)];
    int mat = Records[(((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) / ((int64_t)worlds)) * (int64_t)7) + (int64_t)2)];
    float dt = F[(((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)) * ((int64_t)nf)) + ((int64_t)I[(((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)) * ((int64_t)ni)) + (int64_t)48)]))];
    #pragma unroll
    for (int c_1 = 0; c_1 < 4; ++c_1) {
      ids[c_1] = Records[((((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) / ((int64_t)worlds)) * (int64_t)7) + ((int64_t)c_1)) + (int64_t)3)];
      *(float4*)(q + 0) = *(float4*)(Q + (((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)) * (int64_t)4) + ((((int64_t)ids[((int64_t)c_1)]) * ((int64_t)worlds)) * (int64_t)4)));
      #pragma unroll
      for (int j = 0; j < 3; ++j) {
        x[((c_1 * 3) + j)] = q[j];
      }
    }
    #pragma unroll
    for (int j_1 = 0; j_1 < 32; ++j_1) {
      cache[j_1] = 0x0p+0f/*0.000000e+00*/;
    }
    int flags = ((int)MatTail[((((int64_t)mat) * ((int64_t)worlds)) + (((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)))]);
    float length_scale = F[(((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)) * ((int64_t)nf)) + ((int64_t)I[(((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)) * ((int64_t)ni)) + (int64_t)54)]))];
    angle[0] = 0x0p+0f/*0.000000e+00*/;
    angle[1] = 0x0p+0f/*0.000000e+00*/;
    #pragma unroll
    for (int c_2 = 0; c_2 < 4; ++c_2) {
      #pragma unroll
      for (int i = 0; i < 3; ++i) {
        gradient[((c_2 * 3) + i)] = 0x0p+0f/*0.000000e+00*/;
      }
    }
    #pragma unroll
    for (int i_1 = 0; i_1 < 13; ++i_1) {
      cache[i_1] = 0x0p+0f/*0.000000e+00*/;
    }
    if (((0 < (flags & 1)) && (0 <= ids[0])) && (0 <= ids[1])) {
      #pragma unroll
      for (int i_2 = 0; i_2 < 3; ++i_2) {
        edge[i_2] = (x[(i_2 + 9)] - x[(i_2 + 6)]);
      }
    }
    if (((0 < (flags & 1)) && (0 <= ids[0])) && (0 <= ids[1])) {
      float le = sqrtf((((edge[0] * edge[0]) + (edge[1] * edge[1])) + (edge[2] * edge[2])));
      if ((0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/ * length_scale) <= le) {
        float inv_le = (0x1p+0f/*1.000000e+00*/ / le);
        #pragma unroll
        for (int i_3 = 0; i_3 < 3; ++i_3) {
          eh[i_3] = (edge[i_3] * (0x1p+0f/*1.000000e+00*/ / le));
          a[i_3] = (x[(i_3 + 6)] - x[i_3]);
          b[i_3] = (x[(i_3 + 9)] - x[i_3]);
          c[i_3] = (x[(i_3 + 9)] - x[(i_3 + 3)]);
          d[i_3] = (x[(i_3 + 6)] - x[(i_3 + 3)]);
        }
        #pragma unroll
        for (int k_1 = 0; k_1 < 3; ++k_1) {
          n1[k_1] = ((a[((k_1 + 1) % 3)] * b[((k_1 + 2) % 3)]) - (a[((k_1 + 2) % 3)] * b[((k_1 + 1) % 3)]));
        }
        #pragma unroll
        for (int k_2 = 0; k_2 < 3; ++k_2) {
          n2[k_2] = ((c[((k_2 + 1) % 3)] * d[((k_2 + 2) % 3)]) - (c[((k_2 + 2) % 3)] * d[((k_2 + 1) % 3)]));
        }
        float l1 = sqrtf((((n1[0] * n1[0]) + (n1[1] * n1[1])) + (n1[2] * n1[2])));
        float l2 = sqrtf((((n2[0] * n2[0]) + (n2[1] * n2[1])) + (n2[2] * n2[2])));
        if ((((0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/ * length_scale) * length_scale) <= l1) && (((0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/ * length_scale) * length_scale) <= l2)) {
          float da = (((eh[0] * a[0]) + (eh[1] * a[1])) + (eh[2] * a[2]));
          float db = (((eh[0] * b[0]) + (eh[1] * b[1])) + (eh[2] * b[2]));
          float dc = (((eh[0] * c[0]) + (eh[1] * c[1])) + (eh[2] * c[2]));
          float dd = (((eh[0] * d[0]) + (eh[1] * d[1])) + (eh[2] * d[2]));
          value = 0x0p+0f/*0.000000e+00*/;
          float inv_l1 = (0x1p+0f/*1.000000e+00*/ / l1);
          float inv_l2 = (0x1p+0f/*1.000000e+00*/ / l2);
          #pragma unroll
          for (int i_4 = 0; i_4 < 3; ++i_4) {
            n1[i_4] = (n1[i_4] * (0x1p+0f/*1.000000e+00*/ / l1));
            n2[i_4] = (n2[i_4] * (0x1p+0f/*1.000000e+00*/ / l2));
            grad[i_4] = (n1[i_4] * ((le * -0x1p+0f/*-1.000000e+00*/) * (0x1p+0f/*1.000000e+00*/ / l1)));
            grad[(i_4 + 3)] = (n2[i_4] * ((le * -0x1p+0f/*-1.000000e+00*/) * (0x1p+0f/*1.000000e+00*/ / l2)));
            grad[(i_4 + 6)] = ((n1[i_4] * (db * (0x1p+0f/*1.000000e+00*/ / l1))) + (n2[i_4] * (dc * (0x1p+0f/*1.000000e+00*/ / l2))));
            grad[(i_4 + 9)] = ((n1[i_4] * ((da * -0x1p+0f/*-1.000000e+00*/) * (0x1p+0f/*1.000000e+00*/ / l1))) + (n2[i_4] * ((dd * -0x1p+0f/*-1.000000e+00*/) * (0x1p+0f/*1.000000e+00*/ / l2))));
          }
          #pragma unroll
          for (int k_3 = 0; k_3 < 3; ++k_3) {
            cr[k_3] = ((n1[((k_3 + 1) % 3)] * n2[((k_3 + 2) % 3)]) - (n1[((k_3 + 2) % 3)] * n2[((k_3 + 1) % 3)]));
          }
          angle[0] = atan2f((((cr[0] * eh[0]) + (cr[1] * eh[1])) + (cr[2] * eh[2])), (((n1[0] * n2[0]) + (n1[1] * n2[1])) + (n1[2] * n2[2])));
          angle[1] = 0x1p+0f/*1.000000e+00*/;
          #pragma unroll
          for (int corner = 0; corner < 4; ++corner) {
            float u = (((db * ((float)(corner == 2))) - (da * ((float)(corner == 3)))) - (le * ((float)(corner == 0))));
            float v = (((dc * ((float)(corner == 2))) - (dd * ((float)(corner == 3)))) - (le * ((float)(corner == 1))));
            #pragma unroll
            for (int i_5 = 0; i_5 < 3; ++i_5) {
              gradient[((corner * 3) + i_5)] = ((n1[i_5] * ((((db * ((float)(corner == 2))) - (da * ((float)(corner == 3)))) - (le * ((float)(corner == 0)))) / l1)) + (n2[i_5] * ((((dc * ((float)(corner == 2))) - (dd * ((float)(corner == 3)))) - (le * ((float)(corner == 1)))) / l2)));
            }
          }
          float v_ = Prior[((((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)) * (int64_t)2) + ((((int64_t)idx) * ((int64_t)worlds)) * (int64_t)2)) + (int64_t)1)];
          float condval;
          if (((0 < (flags & 2)) && (0 < ((int)((float)(*(uint *)(&(v_)))))))) {
            condval = ((Mat[((((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)) * (int64_t)2) + ((((int64_t)mat) * ((int64_t)worlds)) * (int64_t)2)) + (int64_t)1)] * MS[7]) / dt);
          } else {
            condval = 0x0p+0f/*0.000000e+00*/;
          }
          float stiffness = ((Geo[(((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)) * (int64_t)2) + ((((int64_t)g) * ((int64_t)worlds)) * (int64_t)2))] * GS[2]) * ((Mat[(((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)) * (int64_t)2) + ((((int64_t)mat) * ((int64_t)worlds)) * (int64_t)2))] * MS[6]) + condval));
          #pragma unroll
          for (int corner_1 = 0; corner_1 < 4; ++corner_1) {
            #pragma unroll
            for (int i_6 = 0; i_6 < 3; ++i_6) {
              cache[((corner_1 * 3) + i_6)] = grad[((corner_1 * 3) + i_6)];
            }
          }
          cache[12] = stiffness;
        }
      }
    }
    float _tmp = angle[0];
    int _tmp_1 = ((int)angle[1]);
    theta[0] = _tmp;
    valid[0] = _tmp_1;
    #pragma unroll
    for (int corner_2 = 0; corner_2 < 4; ++corner_2) {
      #pragma unroll
      for (int i_7 = 0; i_7 < 3; ++i_7) {
        force[i_7] = 0x0p+0f/*0.000000e+00*/;
        grad_1[i_7] = gradient[((corner_2 * 3) + i_7)];
        #pragma unroll
        for (int j_2 = 0; j_2 < 3; ++j_2) {
          h[((i_7 * 3) + j_2)] = 0x0p+0f/*0.000000e+00*/;
        }
      }
      stiff = (Mat[(((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)) * (int64_t)2) + ((((int64_t)mat) * ((int64_t)worlds)) * (int64_t)2))] * MS[6]);
      damp = (Mat[((((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)) * (int64_t)2) + ((((int64_t)mat) * ((int64_t)worlds)) * (int64_t)2)) + (int64_t)1)] * MS[7]);
      entry = ((int)(((0 < (flags & 1)) && (0 <= ids[0])) && (0 <= ids[1])));
      if (entry != 0) {
        if (valid[0] != 0) {
          k = (stiff * (Geo[(((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)) * (int64_t)2) + ((((int64_t)g) * ((int64_t)worlds)) * (int64_t)2))] * GS[2]));
        }
      }
      if (entry != 0) {
        if (valid[0] != 0) {
          #pragma unroll
          for (int j_3 = 0; j_3 < 3; ++j_3) {
            force[j_3] = (force[j_3] + (((k * -0x1p+0f/*-1.000000e+00*/) * (theta[0] - (Geo[((((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)) * (int64_t)2) + ((((int64_t)g) * ((int64_t)worlds)) * (int64_t)2)) + (int64_t)1)] * GS[3]))) * grad_1[j_3]));
          }
        }
      }
      if (entry != 0) {
        if (valid[0] != 0) {
          float scale = k;
          #pragma unroll
          for (int i_8 = 0; i_8 < 3; ++i_8) {
            #pragma unroll
            for (int j_4 = 0; j_4 < 3; ++j_4) {
              h[((i_8 * 3) + j_4)] = (h[((i_8 * 3) + j_4)] + ((scale * grad_1[i_8]) * grad_1[j_4]));
            }
          }
          float v__1 = Prior[((((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)) * (int64_t)2) + ((((int64_t)idx) * ((int64_t)worlds)) * (int64_t)2)) + (int64_t)1)];
          if ((0 < (flags & 2)) && (0 < ((int)((float)(*(uint *)(&(v__1))))))) {
            delta = (theta[0] - (Prior[(((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)) * (int64_t)2) + ((((int64_t)idx) * ((int64_t)worlds)) * (int64_t)2))] + (Geo[((((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)) * (int64_t)2) + ((((int64_t)g) * ((int64_t)worlds)) * (int64_t)2)) + (int64_t)1)] * GS[3])));
          }
          float v__2 = Prior[((((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)) * (int64_t)2) + ((((int64_t)idx) * ((int64_t)worlds)) * (int64_t)2)) + (int64_t)1)];
          if ((0 < (flags & 2)) && (0 < ((int)((float)(*(uint *)(&(v__2))))))) {
            if (0x1.921fb54442d18p+1f/*3.141593e+00*/ < delta) {
              delta = (delta - 0x1.921fb54442d18p+2f/*6.283185e+00*/);
            } else {
              if (delta < -0x1.921fb54442d18p+1f/*-3.141593e+00*/) {
                delta = (delta + 0x1.921fb54442d18p+2f/*6.283185e+00*/);
              }
            }
          }
          float v__3 = Prior[((((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)) * (int64_t)2) + ((((int64_t)idx) * ((int64_t)worlds)) * (int64_t)2)) + (int64_t)1)];
          if ((0 < (flags & 2)) && (0 < ((int)((float)(*(uint *)(&(v__3))))))) {
            #pragma unroll
            for (int j_5 = 0; j_5 < 3; ++j_5) {
              force[j_5] = (force[j_5] + ((((damp * -0x1p+0f/*-1.000000e+00*/) * (Geo[(((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)) * (int64_t)2) + ((((int64_t)g) * ((int64_t)worlds)) * (int64_t)2))] * GS[2])) * (delta / dt)) * grad_1[j_5]));
            }
          }
          float v__4 = Prior[((((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)) * (int64_t)2) + ((((int64_t)idx) * ((int64_t)worlds)) * (int64_t)2)) + (int64_t)1)];
          if ((0 < (flags & 2)) && (0 < ((int)((float)(*(uint *)(&(v__4))))))) {
            float scale_1 = ((damp * (Geo[(((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) % ((int64_t)worlds)) * (int64_t)2) + ((((int64_t)g) * ((int64_t)worlds)) * (int64_t)2))] * GS[2])) / dt);
            #pragma unroll
            for (int i_9 = 0; i_9 < 3; ++i_9) {
              #pragma unroll
              for (int j_6 = 0; j_6 < 3; ++j_6) {
                h[((i_9 * 3) + j_6)] = (h[((i_9 * 3) + j_6)] + ((scale_1 * grad_1[i_9]) * grad_1[j_6]));
              }
            }
          }
        }
      }
      #pragma unroll
      for (int i_10 = 0; i_10 < 3; ++i_10) {
        Forces[((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) + ((((((int64_t)corner_2) * (int64_t)3) + ((int64_t)i_10)) * ((int64_t)worlds)) * ((int64_t)force_elements))) + (((int64_t)force_offset) * ((int64_t)worlds)))] = force[i_10];
      }
    }
    #pragma unroll
    for (int j_7 = 0; j_7 < 13; ++j_7) {
      Blocks[((((((int64_t)((int)0)) * (int64_t)128) + ((int64_t)((int)0))) + ((((int64_t)j_7) * ((int64_t)worlds)) * ((int64_t)blocks))) + (((int64_t)offset) * ((int64_t)worlds)))] = cache[j_7];
    }
  }
}

