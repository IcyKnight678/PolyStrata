// src/kernels/cuda/kv_tq.cu - see include/strata/kernels/kv_tq.hpp.
// TurboQuant KV cache rotation, Lloyd-Max quantization, QJL residual sign coding, and gather fallback.
#include "strata/kernels/kv_tq.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_tq: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void need_256(const QsaShapes& s, const char* what) {
    if (s.head_dim != 256) {
        std::fprintf(stderr, "%s: head_dim must be 256 (TurboQuant Hadamard size)\n", what);
        std::exit(1);
    }
}

__device__ __forceinline__ float tq_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Forward (INV=false): R1(x) = H(D1 * x).  Inverse (INV=true): R1^-1(y) = D1 * H(y).
// One warp per 256-float row; lane l owns contiguous elements [8*l .. 8*l+7] (two coalesced float4 loads/stores).
template <bool INV>
__global__ void rhwt256_kernel(const float* __restrict__ src, float* __restrict__ dst, int64_t n_rows) {
    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= n_rows) return;
    const int lane = threadIdx.x;
    const int d0 = lane * 8;
    const float* row_src = src + r * 256;
    float* row_dst = dst + r * 256;

    const float4 a = *reinterpret_cast<const float4*>(row_src + d0);
    const float4 b = *reinterpret_cast<const float4*>(row_src + d0 + 4);
    float reg[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};

    if constexpr (!INV) {
#pragma unroll
        for (int j = 0; j < 8; ++j) reg[j] *= tq_dev::sign_d1(d0 + j);
    }
    tq_dev::fwht256_contig_warp(reg, lane);
    if constexpr (INV) {
#pragma unroll
        for (int j = 0; j < 8; ++j) reg[j] *= tq_dev::sign_d1(d0 + j);
    }

    *reinterpret_cast<float4*>(row_dst + d0)     = make_float4(reg[0], reg[1], reg[2], reg[3]);
    *reinterpret_cast<float4*>(row_dst + d0 + 4) = make_float4(reg[4], reg[5], reg[6], reg[7]);
}

// Store helpers for one head-row (one warp: lane 0..31 owns contiguous elements [8*lane .. 8*lane+7]).
__device__ __forceinline__ void store_tq4_head(uint8_t* codes, uint16_t* scales, long long row, int lane,
                                               uint32_t packed_nibbles, uint16_t sigma_bits) {
    *reinterpret_cast<uint32_t*>(codes + row * 128 + lane * 4) = packed_nibbles;
    if (lane == 0) scales[row] = sigma_bits;
}

__device__ __forceinline__ void store_tq35_v_head(uint8_t* codes, uint16_t* scales, long long row, int lane,
                                                  uint8_t p0, uint8_t p1, uint8_t p2, uint16_t sigma_bits) {
    uint8_t* base = codes + row * 96;
    base[lane]      = p0;
    base[32 + lane] = p1;
    base[64 + lane] = p2;
    if (lane == 0) scales[row] = sigma_bits;
}

__device__ __forceinline__ void store_tq35_k_head(uint8_t* codes, uint16_t* scales, long long row, int lane,
                                                  uint8_t p0, uint8_t p1, uint8_t p2, uint8_t qjl_byte,
                                                  uint16_t sigma_bits, uint16_t gamma_bits) {
    uint8_t* base = codes + row * 128;
    base[lane]      = p0;
    base[32 + lane] = p1;
    base[64 + lane] = p2;
    base[96 + lane] = qjl_byte;
    if (lane == 0) {
        scales[row * 2]     = sigma_bits;
        scales[row * 2 + 1] = gamma_bits;
    }
}

__device__ __forceinline__ void store_tq4p_k_head(uint8_t* codes, uint16_t* scales, long long row, int lane,
                                                  uint32_t packed_nibbles, uint8_t qjl_byte,
                                                  uint16_t sigma_bits, uint16_t gamma_bits) {
    uint8_t* base = codes + row * 160;
    *reinterpret_cast<uint32_t*>(base + lane * 4) = packed_nibbles;
    base[128 + lane] = qjl_byte;
    if (lane == 0) {
        scales[row * 2]     = sigma_bits;
        scales[row * 2 + 1] = gamma_bits;
    }
}

// Quantize one 256-dim rotated head row in one warp (lane l owns [8*l .. 8*l+7]) and write to VRAM/host/stage.
template <int MODE, bool IS_V>
__device__ __forceinline__ void tq_quant_store_row(const float* __restrict__ src_row, int lane,
                                                   uint8_t* vram_codes, uint16_t* vram_scales, long long vram_row,
                                                   uint8_t* host_codes, uint16_t* host_scales,
                                                   uint8_t* stage_codes, uint16_t* stage_scales, long long id_row) {
    const int d0 = lane * 8;
    const float4 a = *reinterpret_cast<const float4*>(src_row + d0);
    const float4 b = *reinterpret_cast<const float4*>(src_row + d0 + 4);
    const float x[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};

    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) ss = fmaf(x[j], x[j], ss);
    const float norm_sq = tq_warp_sum(ss);
    const float sigma_raw = sqrtf(norm_sq) * (1.0f / 16.0f);
    const uint16_t sigma_bits = f16_from_f32(sigma_raw);
    const float sigma = f32_from_f16(sigma_bits);
    const float inv_sigma = sigma > 0.0f ? (1.0f / sigma) : 0.0f;

    if constexpr (MODE == kKvTq4 || (MODE == kKvTq4P && IS_V)) {
        // Pure 4-bit Lloyd-Max MSE
        uint32_t word = 0u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int q = tq_dev::quant4(x[j] * inv_sigma);
            word |= ((uint32_t) (q & 15) << (4 * j));
        }
        if (vram_row >= 0) store_tq4_head(vram_codes, vram_scales, vram_row, lane, word, sigma_bits);
        if (host_codes != nullptr) store_tq4_head(host_codes, host_scales, id_row, lane, word, sigma_bits);
        if (stage_codes != nullptr) store_tq4_head(stage_codes, stage_scales, id_row, lane, word, sigma_bits);
    } else if constexpr (MODE == kKvTq35 && IS_V) {
        // Pure 3-bit Lloyd-Max MSE (3 bit-planes)
        uint8_t p0 = 0u, p1 = 0u, p2 = 0u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int q = tq_dev::quant3(x[j] * inv_sigma);
            p0 |= (uint8_t) ((q & 1) << j);
            p1 |= (uint8_t) (((q >> 1) & 1) << j);
            p2 |= (uint8_t) (((q >> 2) & 1) << j);
        }
        if (vram_row >= 0) store_tq35_v_head(vram_codes, vram_scales, vram_row, lane, p0, p1, p2, sigma_bits);
        if (host_codes != nullptr) store_tq35_v_head(host_codes, host_scales, id_row, lane, p0, p1, p2, sigma_bits);
        if (stage_codes != nullptr) store_tq35_v_head(stage_codes, stage_scales, id_row, lane, p0, p1, p2, sigma_bits);
    } else if constexpr (MODE == kKvTq35 && !IS_V) {
        // 3-bit Lloyd-Max MSE + 1-bit QJL residual sign projection via R2 = H * D2
        uint8_t p0 = 0u, p1 = 0u, p2 = 0u;
        float res[8];
        float rs = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int q = tq_dev::quant3(x[j] * inv_sigma);
            p0 |= (uint8_t) ((q & 1) << j);
            p1 |= (uint8_t) (((q >> 1) & 1) << j);
            p2 |= (uint8_t) (((q >> 2) & 1) << j);
            const float rj = x[j] - tq_dev::centroid3(q) * sigma;
            rs = fmaf(rj, rj, rs);
            res[j] = rj * tq_dev::sign_d2(d0 + j);
        }
        const float gamma_raw = sqrtf(tq_warp_sum(rs));
        const uint16_t gamma_bits = f16_from_f32(gamma_raw);
        tq_dev::fwht256_contig_warp(res, lane);
        uint8_t qjl = 0u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (res[j] >= 0.0f) qjl |= (uint8_t) (1u << j);
        }
        if (vram_row >= 0) store_tq35_k_head(vram_codes, vram_scales, vram_row, lane, p0, p1, p2, qjl, sigma_bits, gamma_bits);
        if (host_codes != nullptr) store_tq35_k_head(host_codes, host_scales, id_row, lane, p0, p1, p2, qjl, sigma_bits, gamma_bits);
        if (stage_codes != nullptr) store_tq35_k_head(stage_codes, stage_scales, id_row, lane, p0, p1, p2, qjl, sigma_bits, gamma_bits);
    } else {
        // MODE == kKvTq4P && !IS_V: 4-bit Lloyd-Max MSE + 1-bit QJL residual sign projection via R2 = H * D2
        uint32_t word = 0u;
        float res[8];
        float rs = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int q = tq_dev::quant4(x[j] * inv_sigma);
            word |= ((uint32_t) (q & 15) << (4 * j));
            const float rj = x[j] - tq_dev::centroid4(q) * sigma;
            rs = fmaf(rj, rj, rs);
            res[j] = rj * tq_dev::sign_d2(d0 + j);
        }
        const float gamma_raw = sqrtf(tq_warp_sum(rs));
        const uint16_t gamma_bits = f16_from_f32(gamma_raw);
        tq_dev::fwht256_contig_warp(res, lane);
        uint8_t qjl = 0u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (res[j] >= 0.0f) qjl |= (uint8_t) (1u << j);
        }
        if (vram_row >= 0) store_tq4p_k_head(vram_codes, vram_scales, vram_row, lane, word, qjl, sigma_bits, gamma_bits);
        if (host_codes != nullptr) store_tq4p_k_head(host_codes, host_scales, id_row, lane, word, qjl, sigma_bits, gamma_bits);
        if (stage_codes != nullptr) store_tq4p_k_head(stage_codes, stage_scales, id_row, lane, word, qjl, sigma_bits, gamma_bits);
    }
}

// Decode / verify steps: grid (n_head_kv, n_steps, 2) where blockIdx.z = 0 (K) or 1 (V); 32 threads per block.
template <int MODE>
__global__ void kv_append_tq_steps_kernel(uint8_t* __restrict__ k_q4, uint8_t* __restrict__ v_q4,
                                          uint16_t* __restrict__ k_scale, uint16_t* __restrict__ v_scale,
                                          const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                          int step_stride, const float* __restrict__ kcur,
                                          const float* __restrict__ vcur, int kv_heads, int page_size,
                                          KvHostPools host) {
    const int h = (int) blockIdx.x;
    const int step_idx = (int) blockIdx.y;
    const bool is_v = blockIdx.z == 1u;
    const int lane = threadIdx.x;
    const long long pos = (long long) __ldg(step + (long long) step_idx * step_stride + kStepPos);
    const long long page = (long long) table[pos / page_size];
    const long long vram_row = page >= 0 ? (page * kv_heads + h) * page_size + (pos % page_size) : -1;
    const long long id_row = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
    const float* src = (is_v ? vcur : kcur) + ((long long) step_idx * kv_heads + h) * 256;
    if (is_v) {
        tq_quant_store_row<MODE, true>(src, lane, v_q4, v_scale, vram_row, host.v_q4, host.v_scale, nullptr, nullptr,
                                       id_row);
    } else {
        tq_quant_store_row<MODE, false>(src, lane, k_q4, k_scale, vram_row, host.k_q4, host.k_scale, nullptr, nullptr,
                                        id_row);
    }
}

// Prompt path: grid (T, n_head_kv, 2) where blockIdx.z = 0 (K) or 1 (V); 32 threads per block.
template <int MODE>
__global__ void kv_append_tq_batch_kernel(uint8_t* __restrict__ k_q4, uint8_t* __restrict__ v_q4,
                                          uint16_t* __restrict__ k_scale, uint16_t* __restrict__ v_scale,
                                          const int32_t* __restrict__ table, int64_t pos0,
                                          const float* __restrict__ K, const float* __restrict__ V, int kv_heads,
                                          int page_size, KvHostPools host, KvHostPools stage) {
    const long long t = (long long) blockIdx.x;
    const int h = (int) blockIdx.y;
    const bool is_v = blockIdx.z == 1u;
    const int lane = threadIdx.x;
    const long long pos = pos0 + t;
    const long long page = (long long) table[pos / page_size];
    const long long vram_row = page >= 0 ? (page * kv_heads + h) * page_size + (pos % page_size) : -1;
    const long long id_row = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
    const float* src = (is_v ? V : K) + (t * kv_heads + h) * 256;
    if (is_v) {
        tq_quant_store_row<MODE, true>(src, lane, v_q4, v_scale, vram_row, host.v_q4, host.v_scale, stage.v_q4,
                                       stage.v_scale, id_row);
    } else {
        tq_quant_store_row<MODE, false>(src, lane, k_q4, k_scale, vram_row, host.k_q4, host.k_scale, stage.k_q4,
                                        stage.k_scale, id_row);
    }
}

// Non-fused gather fallback: dequantize MSE codes into FP16 scratch [id][kv_head][256] (one block per (id, head)).
template <int MODE>
__global__ void kv_gather_tq_kernel(const uint8_t* __restrict__ k_q4, const uint8_t* __restrict__ v_q4,
                                    const uint16_t* __restrict__ k_scale, const uint16_t* __restrict__ v_scale,
                                    const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                                    const int32_t* __restrict__ step, int kv_heads, int page_size,
                                    uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    const long long id = (long long) blockIdx.x;
    if (id >= n_ids) return;
    const int h = (int) blockIdx.y;
    const int d = (int) threadIdx.x;   // 0..255
    const int cell = ids[id];
    const long long page = (long long) table[cell / page_size];
    const long long dst_off = ((id * kv_heads + h) * 256) + d;
    if (page < 0) {
        k_scratch[dst_off] = 0;
        v_scratch[dst_off] = 0;
        return;
    }
    const long long row = (page * kv_heads + h) * page_size + (cell % page_size);

    float kv = 0.0f, vv = 0.0f;
    if constexpr (MODE == kKvTq4) {
        const float ks = f32_from_f16(k_scale[row]);
        const float vs = f32_from_f16(v_scale[row]);
        const uint8_t kb = k_q4[row * 128 + (d >> 1)];
        const uint8_t vb = v_q4[row * 128 + (d >> 1)];
        const int kq = (d & 1) ? (kb >> 4) : (kb & 15);
        const int vq = (d & 1) ? (vb >> 4) : (vb & 15);
        kv = tq_dev::centroid4(kq) * ks;
        vv = tq_dev::centroid4(vq) * vs;
    } else if constexpr (MODE == kKvTq35) {
        const float ks = f32_from_f16(k_scale[row * 2]);
        const float vs = f32_from_f16(v_scale[row]);
        const int bi = d >> 3, bit = d & 7;
        const uint8_t* kp = k_q4 + row * 128;
        const uint8_t* vp = v_q4 + row * 96;
        const int kq = ((kp[bi] >> bit) & 1) | (((kp[32 + bi] >> bit) & 1) << 1) | (((kp[64 + bi] >> bit) & 1) << 2);
        const int vq = ((vp[bi] >> bit) & 1) | (((vp[32 + bi] >> bit) & 1) << 1) | (((vp[64 + bi] >> bit) & 1) << 2);
        kv = tq_dev::centroid3(kq) * ks;
        vv = tq_dev::centroid3(vq) * vs;
    } else {   // kKvTq4P
        const float ks = f32_from_f16(k_scale[row * 2]);
        const float vs = f32_from_f16(v_scale[row]);
        const uint8_t kb = k_q4[row * 160 + (d >> 1)];
        const uint8_t vb = v_q4[row * 128 + (d >> 1)];
        const int kq = (d & 1) ? (kb >> 4) : (kb & 15);
        const int vq = (d & 1) ? (vb >> 4) : (vb & 15);
        kv = tq_dev::centroid4(kq) * ks;
        vv = tq_dev::centroid4(vq) * vs;
    }
    k_scratch[dst_off] = f16_from_f32(kv);
    v_scratch[dst_off] = f16_from_f32(vv);
}

}  // namespace

void rhwt256_fwd_cuda(const float* src, float* dst, int64_t n_rows, void* stream) {
    if (n_rows <= 0) return;
    constexpr int rows_per_block = 4;
    const unsigned blocks = (unsigned) ((n_rows + rows_per_block - 1) / rows_per_block);
    rhwt256_kernel<false><<<dim3(blocks), dim3(32, rows_per_block), 0, (cudaStream_t) stream>>>(src, dst, n_rows);
    check("rhwt256_fwd");
}

void rhwt256_inv_cuda(const float* src, float* dst, int64_t n_rows, void* stream) {
    if (n_rows <= 0) return;
    constexpr int rows_per_block = 4;
    const unsigned blocks = (unsigned) ((n_rows + rows_per_block - 1) / rows_per_block);
    rhwt256_kernel<true><<<dim3(blocks), dim3(32, rows_per_block), 0, (cudaStream_t) stream>>>(src, dst, n_rows);
    check("rhwt256_inv");
}

void kv_append_tq_steps(int mode, uint8_t* k_q4, uint8_t* v_q4, uint16_t* k_scale, uint16_t* v_scale,
                        const int32_t* page_table, const int32_t* step, int step_stride, int n_steps,
                        const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                        const KvHostPools* host) {
    if (n_steps <= 0) return;
    need_256(s, "kv_append_tq_steps");
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) n_steps, 2u);
    const KvHostPools h = host ? *host : KvHostPools{};
    cudaStream_t cs = (cudaStream_t) stream;
    if (mode == kKvTq4)
        kv_append_tq_steps_kernel<kKvTq4><<<grid, 32, 0, cs>>>(k_q4, v_q4, k_scale, v_scale, page_table, step,
                                                               step_stride, kcur, vcur, (int) s.n_head_kv,
                                                               (int) s.page_size, h);
    else if (mode == kKvTq35)
        kv_append_tq_steps_kernel<kKvTq35><<<grid, 32, 0, cs>>>(k_q4, v_q4, k_scale, v_scale, page_table, step,
                                                                step_stride, kcur, vcur, (int) s.n_head_kv,
                                                                (int) s.page_size, h);
    else if (mode == kKvTq4P)
        kv_append_tq_steps_kernel<kKvTq4P><<<grid, 32, 0, cs>>>(k_q4, v_q4, k_scale, v_scale, page_table, step,
                                                                step_stride, kcur, vcur, (int) s.n_head_kv,
                                                                (int) s.page_size, h);
    else {
        std::fprintf(stderr, "kv_append_tq_steps: unknown mode %d\n", mode);
        std::exit(1);
    }
    check("kv_append_tq_steps");
}

void kv_append_tq_step(int mode, uint8_t* k_q4, uint8_t* v_q4, uint16_t* k_scale, uint16_t* v_scale,
                       const int32_t* page_table, const int32_t* step, const float* kcur, const float* vcur,
                       const QsaShapes& s, void* stream, const KvHostPools* host) {
    kv_append_tq_steps(mode, k_q4, v_q4, k_scale, v_scale, page_table, step, 0, 1, kcur, vcur, s, stream, host);
}

void kv_append_tq(int mode, uint8_t* k_q4, uint8_t* v_q4, uint16_t* k_scale, uint16_t* v_scale,
                  const int32_t* page_table, int64_t pos0, int64_t T, const float* K, const float* V,
                  const QsaShapes& s, void* stream, const KvHostPools* host, const KvHostPools* stage) {
    if (T <= 0) return;
    need_256(s, "kv_append_tq");
    const dim3 grid((unsigned) T, (unsigned) s.n_head_kv, 2u);
    const KvHostPools h = host ? *host : KvHostPools{};
    const KvHostPools st = stage ? *stage : KvHostPools{};
    cudaStream_t cs = (cudaStream_t) stream;
    if (mode == kKvTq4)
        kv_append_tq_batch_kernel<kKvTq4><<<grid, 32, 0, cs>>>(k_q4, v_q4, k_scale, v_scale, page_table, pos0, K, V,
                                                               (int) s.n_head_kv, (int) s.page_size, h, st);
    else if (mode == kKvTq35)
        kv_append_tq_batch_kernel<kKvTq35><<<grid, 32, 0, cs>>>(k_q4, v_q4, k_scale, v_scale, page_table, pos0, K, V,
                                                                (int) s.n_head_kv, (int) s.page_size, h, st);
    else if (mode == kKvTq4P)
        kv_append_tq_batch_kernel<kKvTq4P><<<grid, 32, 0, cs>>>(k_q4, v_q4, k_scale, v_scale, page_table, pos0, K, V,
                                                                (int) s.n_head_kv, (int) s.page_size, h, st);
    else {
        std::fprintf(stderr, "kv_append_tq: unknown mode %d\n", mode);
        std::exit(1);
    }
    check("kv_append_tq");
}

void kv_gather_tq_step(int mode, const uint8_t* k_q4, const uint8_t* v_q4, const uint16_t* k_scale,
                       const uint16_t* v_scale, const int32_t* page_table, const int32_t* ids, const int32_t* step,
                       int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch, uint16_t* v_scratch, void* stream) {
    if (max_ids <= 0) return;
    need_256(s, "kv_gather_tq_step");
    const dim3 grid((unsigned) max_ids, (unsigned) s.n_head_kv);
    cudaStream_t cs = (cudaStream_t) stream;
    if (mode == kKvTq4)
        kv_gather_tq_kernel<kKvTq4><<<grid, 256, 0, cs>>>(k_q4, v_q4, k_scale, v_scale, page_table, ids, step,
                                                          (int) s.n_head_kv, (int) s.page_size, k_scratch, v_scratch);
    else if (mode == kKvTq35)
        kv_gather_tq_kernel<kKvTq35><<<grid, 256, 0, cs>>>(k_q4, v_q4, k_scale, v_scale, page_table, ids, step,
                                                           (int) s.n_head_kv, (int) s.page_size, k_scratch, v_scratch);
    else if (mode == kKvTq4P)
        kv_gather_tq_kernel<kKvTq4P><<<grid, 256, 0, cs>>>(k_q4, v_q4, k_scale, v_scale, page_table, ids, step,
                                                           (int) s.n_head_kv, (int) s.page_size, k_scratch, v_scratch);
    else {
        std::fprintf(stderr, "kv_gather_tq_step: unknown mode %d\n", mode);
        std::exit(1);
    }
    check("kv_gather_tq_step");
}

}  // namespace strata::kernels
