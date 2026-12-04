// include/strata/kernels/kv_tq.hpp - TurboQuant KV cache quantization (`--kv tq4`, `--kv tq35`, `--kv tq4p`).
//
// Randomized Hadamard Transform R1 = H * D1 followed by optimal d=256 hypersphere Lloyd-Max scalar quantization
// (TurboQuant_mse), plus optional 1-bit Quantized Johnson-Lindenstrauss (QJL) residual coding on K using an
// independent projection R2 = H * D2 (TurboQuant_prod) for mathematically unbiased attention inner products:
//
//   tq4  (mode 1, 520 B/cell, 4.06 bpw): 4-bit Lloyd-Max K (128 B + 2 B scale) & V (128 B + 2 B scale)
//   tq35 (mode 2, 460 B/cell, 3.59 bpw): 3-bit Lloyd-Max + 1-bit QJL K (96+32 B + 4 B scales) & 3-bit LM V (96 B + 2 B)
//   tq4p (mode 3, 588 B/cell, 4.59 bpw): 4-bit Lloyd-Max + 1-bit QJL K (128+32 B + 4 B scales) & 4-bit LM V (128 B + 2 B)
//
// Forward transform on Q, K, V: R1(x) = H(D1 * x).
// Inverse transform on attention output: R1^-1(y) = D1 * H(y).
// Every per-block run (8 rows/block for n_head_kv=2, page_size=4) is an exact multiple of 16 bytes, so KV streaming
// (`kv_stream.cu`, 16-byte uint4 copies) works with all three formats out of the box.
#pragma once

#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"

#include <cstdint>

namespace strata::kernels {

inline constexpr int kKvTqNone = 0;
inline constexpr int kKvTq4    = 1;   ///< 4-bit Lloyd-Max MSE K & V (520 B/cell)
inline constexpr int kKvTq35   = 2;   ///< 3-bit LM + 1-bit QJL K, 3-bit LM V (460 B/cell)
inline constexpr int kKvTq4P   = 3;   ///< 4-bit LM + 1-bit QJL K, 4-bit LM V (588 B/cell)

/// Exact sqrt(pi / 2) / sqrt(256) for unbiased QJL inner product: gamma * kTqQjlConst * <R2 q1, sign(R2 r)>.
inline constexpr float kTqQjlConst = 0.078332135375f;

/// Deterministic 256-bit sign masks for R1 = H * D1 (rotation) and R2 = H * D2 (QJL residual projection).
/// Generated from SplitMix64 high-entropy constants; bit (d & 31) of word (d >> 5) selects +1 (1) or -1 (0).
inline constexpr uint32_t kTqRhwtD1[8] = {
    0x9E3779B9u, 0x243F6A88u, 0xB7E15162u, 0x6A09E667u,
    0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au, 0x510E527Fu,
};
inline constexpr uint32_t kTqRhwtD2[8] = {
    0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u, 0x428A2F98u,
    0x71374491u, 0xB5C0FBCFu, 0xE9B5DBA5u, 0x3956C25Bu,
};

/// Optimal Lloyd-Max centroids for the d=256 unit-hypersphere marginal scaled by sqrt(256) (unit variance),
/// snapped to exact FP16-representable binary fractions (< 1e-3 shift, < 2e-7 MSE delta) so FP16 Tensor-Core
/// prompt attention and FP32 decode attention use bit-identical centroid values with zero conversion rounding.
inline constexpr float kTq4Centroids[16] = {
    -2.7109375f,     -2.056640625f,   -1.6103515625f,  -1.251953125f,
    -0.939453125f,   -0.65478515625f, -0.386962890625f,-0.1280517578125f,
     0.1280517578125f,0.386962890625f, 0.65478515625f,  0.939453125f,
     1.251953125f,    1.6103515625f,   2.056640625f,    2.7109375f,
};
inline constexpr uint16_t kTq4CentroidsH16[16] = {
    0xC16Cu, 0xC01Du, 0xBE71u, 0xBD02u, 0xBB84u, 0xB93Du, 0xB631u, 0xB019u,
    0x3019u, 0x3631u, 0x393Du, 0x3B84u, 0x3D02u, 0x3E71u, 0x401Du, 0x416Cu,
};
inline constexpr float kTq4BoundsPos[7] = {
    0.2575073f, 0.5208740f, 0.7971191f, 1.0957031f,
    1.4311523f, 1.8334961f, 2.3837891f,
};

inline constexpr float kTq3Centroids[8] = {
    -2.140625f,       -1.33984375f,     -0.75439453125f, -0.2447509765625f,
     0.2447509765625f, 0.75439453125f,   1.33984375f,     2.140625f,
};
inline constexpr uint16_t kTq3CentroidsH16[8] = {
    0xC048u, 0xBD5Cu, 0xBA09u, 0xB3D5u, 0x33D5u, 0x3A09u, 0x3D5Cu, 0x4048u,
};
inline constexpr float kTq3BoundsPos[3] = {
    0.4995728f, 1.0471191f, 1.7402344f,
};

/// Per-head byte counts (head_dim == 256).
inline uint64_t kv_tq_k_code_bytes_per_head(int mode) {
    if (mode == kKvTq4P) return 160;   // 128 B 4-bit nibbles + 32 B QJL sign bits
    return 128;                        // tq4: 128 B 4-bit nibbles; tq35: 96 B 3-bit planes + 32 B QJL sign bits
}
inline uint64_t kv_tq_v_code_bytes_per_head(int mode) {
    return mode == kKvTq35 ? 96 : 128; // tq35: 96 B 3-bit planes; tq4/tq4p: 128 B 4-bit nibbles
}
inline uint64_t kv_tq_k_scale_u16_per_head(int mode) {
    return mode == kKvTq4 ? 1 : 2;     // tq4: [sigma]; tq35/tq4p: [sigma, gamma]
}
inline uint64_t kv_tq_v_scale_u16_per_head(int mode) {
    (void) mode;
    return 1;                          // [sigma]
}
inline uint64_t kv_tq_bytes_per_cell(const QsaShapes& s, int mode) {
    const uint64_t per_head = kv_tq_k_code_bytes_per_head(mode) + kv_tq_v_code_bytes_per_head(mode) +
                              (kv_tq_k_scale_u16_per_head(mode) + kv_tq_v_scale_u16_per_head(mode)) * 2;
    return (uint64_t) s.n_head_kv * per_head;
}
inline int kv_tq_to_stream_fmt(int mode) {
    if (mode == kKvTq4) return kKvTq4Fmt;
    if (mode == kKvTq35) return kKvTq35Fmt;
    if (mode == kKvTq4P) return kKvTq4PFmt;
    return kKvF16;
}
inline int kv_stream_fmt_to_tq(int fmt) {
    if (fmt == kKvTq4Fmt) return kKvTq4;
    if (fmt == kKvTq35Fmt) return kKvTq35;
    if (fmt == kKvTq4PFmt) return kKvTq4P;
    return kKvTqNone;
}

/// Forward randomized Hadamard transform R1(x) = H(D1 * x) on rows of 256 floats (orthonormal).
void rhwt256_fwd_cuda(const float* src, float* dst, int64_t n_rows, void* stream);
inline void rhwt256_fwd_inplace_cuda(float* data, int64_t n_rows, void* stream) {
    rhwt256_fwd_cuda(data, data, n_rows, stream);
}

/// Inverse randomized Hadamard transform R1^-1(y) = D1 * H(y) on rows of 256 floats.
void rhwt256_inv_cuda(const float* src, float* dst, int64_t n_rows, void* stream);
inline void rhwt256_inv_inplace_cuda(float* data, int64_t n_rows, void* stream) {
    rhwt256_inv_cuda(data, data, n_rows, stream);
}

/// Append one or multiple already-R1-rotated K/V steps into paged TurboQuant pools (+ optional host mirror).
void kv_append_tq_steps(int mode, uint8_t* k_q4, uint8_t* v_q4, uint16_t* k_scale, uint16_t* v_scale,
                        const int32_t* page_table, const int32_t* step, int step_stride, int n_steps,
                        const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                        const KvHostPools* host = nullptr);

void kv_append_tq_step(int mode, uint8_t* k_q4, uint8_t* v_q4, uint16_t* k_scale, uint16_t* v_scale,
                       const int32_t* page_table, const int32_t* step, const float* kcur, const float* vcur,
                       const QsaShapes& s, void* stream, const KvHostPools* host = nullptr);

/// Prompt path: append T consecutive already-R1-rotated cells starting at pos0 (+ optional host & stage pools).
void kv_append_tq(int mode, uint8_t* k_q4, uint8_t* v_q4, uint16_t* k_scale, uint16_t* v_scale,
                  const int32_t* page_table, int64_t pos0, int64_t T, const float* K, const float* V,
                  const QsaShapes& s, void* stream, const KvHostPools* host = nullptr,
                  const KvHostPools* stage = nullptr);

/// Non-fused gather fallback: dequantizes MSE codes into FP16 scratch [id][kv_head][256] (still R1-rotated).
void kv_gather_tq_step(int mode, const uint8_t* k_q4, const uint8_t* v_q4, const uint16_t* k_scale,
                       const uint16_t* v_scale, const int32_t* page_table, const int32_t* ids, const int32_t* step,
                       int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch, uint16_t* v_scratch, void* stream);

#if defined(__CUDACC__) || defined(__HIPCC__)
namespace tq_dev {

__device__ __forceinline__ float sign_d1(int d) {
    static constexpr uint32_t m[8] = {
        kTqRhwtD1[0], kTqRhwtD1[1], kTqRhwtD1[2], kTqRhwtD1[3],
        kTqRhwtD1[4], kTqRhwtD1[5], kTqRhwtD1[6], kTqRhwtD1[7],
    };
    return ((m[d >> 5] >> (d & 31)) & 1u) ? 1.0f : -1.0f;
}

__device__ __forceinline__ float sign_d2(int d) {
    static constexpr uint32_t m[8] = {
        kTqRhwtD2[0], kTqRhwtD2[1], kTqRhwtD2[2], kTqRhwtD2[3],
        kTqRhwtD2[4], kTqRhwtD2[5], kTqRhwtD2[6], kTqRhwtD2[7],
    };
    return ((m[d >> 5] >> (d & 31)) & 1u) ? 1.0f : -1.0f;
}

__device__ __forceinline__ float centroid4(int q) {
    // 16-entry LUT in registers / constant cache
    static constexpr float c[16] = {
        kTq4Centroids[0],  kTq4Centroids[1],  kTq4Centroids[2],  kTq4Centroids[3],
        kTq4Centroids[4],  kTq4Centroids[5],  kTq4Centroids[6],  kTq4Centroids[7],
        kTq4Centroids[8],  kTq4Centroids[9],  kTq4Centroids[10], kTq4Centroids[11],
        kTq4Centroids[12], kTq4Centroids[13], kTq4Centroids[14], kTq4Centroids[15],
    };
    return c[q & 15];
}

__device__ __forceinline__ float centroid3(int q) {
    static constexpr float c[8] = {
        kTq3Centroids[0], kTq3Centroids[1], kTq3Centroids[2], kTq3Centroids[3],
        kTq3Centroids[4], kTq3Centroids[5], kTq3Centroids[6], kTq3Centroids[7],
    };
    return c[q & 7];
}

__device__ __forceinline__ uint32_t centroid4_h16(int q) {
    static constexpr uint16_t c[16] = {
        kTq4CentroidsH16[0],  kTq4CentroidsH16[1],  kTq4CentroidsH16[2],  kTq4CentroidsH16[3],
        kTq4CentroidsH16[4],  kTq4CentroidsH16[5],  kTq4CentroidsH16[6],  kTq4CentroidsH16[7],
        kTq4CentroidsH16[8],  kTq4CentroidsH16[9],  kTq4CentroidsH16[10], kTq4CentroidsH16[11],
        kTq4CentroidsH16[12], kTq4CentroidsH16[13], kTq4CentroidsH16[14], kTq4CentroidsH16[15],
    };
    return (uint32_t) c[q & 15];
}

__device__ __forceinline__ uint32_t centroid3_h16(int q) {
    static constexpr uint16_t c[8] = {
        kTq3CentroidsH16[0], kTq3CentroidsH16[1], kTq3CentroidsH16[2], kTq3CentroidsH16[3],
        kTq3CentroidsH16[4], kTq3CentroidsH16[5], kTq3CentroidsH16[6], kTq3CentroidsH16[7],
    };
    return (uint32_t) c[q & 7];
}

__device__ __forceinline__ int quant4(float u) {
    const float a = fabsf(u);
    const int mag = (int) (a >= kTq4BoundsPos[0]) + (int) (a >= kTq4BoundsPos[1]) +
                    (int) (a >= kTq4BoundsPos[2]) + (int) (a >= kTq4BoundsPos[3]) +
                    (int) (a >= kTq4BoundsPos[4]) + (int) (a >= kTq4BoundsPos[5]) +
                    (int) (a >= kTq4BoundsPos[6]);
    return u >= 0.0f ? (8 + mag) : (7 - mag);
}

__device__ __forceinline__ int quant3(float u) {
    const float a = fabsf(u);
    const int mag = (int) (a >= kTq3BoundsPos[0]) + (int) (a >= kTq3BoundsPos[1]) +
                    (int) (a >= kTq3BoundsPos[2]);
    return u >= 0.0f ? (4 + mag) : (3 - mag);
}

/// Orthonormal 256-point Sylvester FWHT in a single 32-lane warp where lane `lane` holds contiguous
/// dimensions `d = lane * 8 + [0..7]` in `reg[0..7]`. Multiplies by `1/16` in place.
__device__ __forceinline__ void fwht256_contig_warp(float (&reg)[8], int lane) {
    // Low 3 index bits (h = 1, 2, 4): local inside the lane's 8 contiguous elements
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
        const float a = reg[j], b = reg[j + 1];
        reg[j] = a + b; reg[j + 1] = a - b;
    }
#pragma unroll
    for (int j = 0; j < 8; j += 4) {
        const float a0 = reg[j], b0 = reg[j + 2];
        const float a1 = reg[j + 1], b1 = reg[j + 3];
        reg[j] = a0 + b0; reg[j + 2] = a0 - b0;
        reg[j + 1] = a1 + b1; reg[j + 3] = a1 - b1;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = reg[j], b = reg[j + 4];
        reg[j] = a + b; reg[j + 4] = a - b;
    }
    // High 5 index bits (h = 8, 16, 32, 64, 128): across the 32 lanes via xor shuffles
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float val = reg[j];
            const float val2 = __shfl_xor_sync(0xffffffffu, val, m, 32);
            reg[j] = (lane & m) == 0 ? (val + val2) : (val2 - val);
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) reg[j] *= (1.0f / 16.0f);
}

}  // namespace tq_dev
#endif

}  // namespace strata::kernels
