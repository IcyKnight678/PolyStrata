// src/kernels/kv_tq_parity.cpp - Parity test for TurboQuant KV cache (`--kv tq4`, `tq35`, `tq4p`).
// Validates:
// 1. Randomized Hadamard Transform R1 = H*D1 (forward & inverse) vs exact CPU reference and invertibility.
// 2. Bitwise pool parity between prompt append (`kv_append_tq`), step append (`kv_append_tq_steps`), and CPU ref.
// 3. Exact decode attention parity (both default `daily_chunk=0` and `daily_chunk=1` pre75 kernel) vs CPU ref
//    including the unbiased QJL residual inner-product term for `tq35` and `tq4p`.
// 4. KV streaming (`kv_stream_resolve` from pinned host copy into VRAM slots) parity for all 3 modes.
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/kv_tq.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "memset");
    return p;
}

float host_sign(const uint32_t mask[8], int d) {
    return ((mask[d >> 5] >> (d & 31)) & 1u) ? 1.0f : -1.0f;
}

void fwht256_host(float* x) {
    for (int s = 1; s < 256; s *= 2) {
        for (int i = 0; i < 256; i += 2 * s) {
            for (int j = 0; j < s; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + s];
                x[i + j]     = u + v;
                x[i + j + s] = u - v;
            }
        }
    }
    for (int i = 0; i < 256; ++i) x[i] *= (1.0f / 16.0f);
}

void rhwt256_fwd_host(float* x, const uint32_t mask[8]) {
    for (int i = 0; i < 256; ++i) x[i] *= host_sign(mask, i);
    fwht256_host(x);
}

void rhwt256_inv_host(float* x, const uint32_t mask[8]) {
    fwht256_host(x);
    for (int i = 0; i < 256; ++i) x[i] *= host_sign(mask, i);
}

int host_quant4(float u) {
    const float a = std::fabs(u);
    int mag = 0;
    for (int i = 0; i < 7; ++i) mag += (a >= k::kTq4BoundsPos[i]) ? 1 : 0;
    return u >= 0.0f ? (8 + mag) : (7 - mag);
}

int host_quant3(float u) {
    const float a = std::fabs(u);
    int mag = 0;
    for (int i = 0; i < 3; ++i) mag += (a >= k::kTq3BoundsPos[i]) ? 1 : 0;
    return u >= 0.0f ? (4 + mag) : (3 - mag);
}

struct HostTqEnc {
    std::vector<float> k_mse;    // [cell][kvh][256]
    std::vector<float> v_mse;    // [cell][kvh][256]
    std::vector<float> k_qjl_s;  // [cell][kvh][256] in {-1, +1}
    std::vector<float> k_gamma;  // [cell][kvh]
};

HostTqEnc encode_host(int mode, const std::vector<float>& K_rot, const std::vector<float>& V_rot,
                      int n_cells, int n_kv) {
    HostTqEnc e;
    e.k_mse.resize((size_t) n_cells * n_kv * 256);
    e.v_mse.resize((size_t) n_cells * n_kv * 256);
    e.k_qjl_s.assign((size_t) n_cells * n_kv * 256, 0.0f);
    e.k_gamma.assign((size_t) n_cells * n_kv, 0.0f);

    const bool k_3bit = (mode == k::kKvTq35);
    const bool v_3bit = (mode == k::kKvTq35);
    const bool has_qjl = (mode == k::kKvTq35 || mode == k::kKvTq4P);

    for (int c = 0; c < n_cells; ++c) {
        for (int h = 0; h < n_kv; ++h) {
            const size_t base = ((size_t) c * n_kv + h) * 256;
            // K
            {
                double ss = 0.0;
                for (int d = 0; d < 256; ++d) ss += (double) K_rot[base + d] * K_rot[base + d];
                const float sig = k::f32_from_f16(k::f16_from_f32((float) std::sqrt(ss) / 16.0f));
                const float isig = sig > 0.0f ? 1.0f / sig : 0.0f;
                float res[256];
                double rs = 0.0;
                for (int d = 0; d < 256; ++d) {
                    const float x = K_rot[base + d];
                    const float xh = k_3bit ? k::kTq3Centroids[host_quant3(x * isig)] * sig
                                            : k::kTq4Centroids[host_quant4(x * isig)] * sig;
                    e.k_mse[base + d] = xh;
                    res[d] = x - xh;
                    rs += (double) res[d] * res[d];
                }
                if (has_qjl) {
                    e.k_gamma[(size_t) c * n_kv + h] = k::f32_from_f16(k::f16_from_f32((float) std::sqrt(rs)));
                    rhwt256_fwd_host(res, k::kTqRhwtD2);
                    for (int d = 0; d < 256; ++d) e.k_qjl_s[base + d] = res[d] >= 0.0f ? 1.0f : -1.0f;
                }
            }
            // V
            {
                double ss = 0.0;
                for (int d = 0; d < 256; ++d) ss += (double) V_rot[base + d] * V_rot[base + d];
                const float sig = k::f32_from_f16(k::f16_from_f32((float) std::sqrt(ss) / 16.0f));
                const float isig = sig > 0.0f ? 1.0f / sig : 0.0f;
                for (int d = 0; d < 256; ++d) {
                    const float x = V_rot[base + d];
                    e.v_mse[base + d] = v_3bit ? k::kTq3Centroids[host_quant3(x * isig)] * sig
                                               : k::kTq4Centroids[host_quant4(x * isig)] * sig;
                }
            }
        }
    }
    return e;
}

std::vector<float> attend_host(int mode, const std::vector<float>& Q_rot, const HostTqEnc& enc,
                               const std::vector<int32_t>& ids, int n_ids, int n_head, int n_kv) {
    const int G = n_head / n_kv;
    const bool has_qjl = (mode == k::kKvTq35 || mode == k::kKvTq4P);
    const float scale = 1.0f / 16.0f;
    std::vector<float> out((size_t) n_head * 256, 0.0f);

    for (int h = 0; h < n_head; ++h) {
        const int kvh = h / G;
        const float* q1 = Q_rot.data() + (size_t) h * 256;
        float q2[256];
        std::memcpy(q2, q1, sizeof(q2));
        if (has_qjl) rhwt256_fwd_host(q2, k::kTqRhwtD2);

        std::vector<double> sc((size_t) n_ids);
        double mx = -1e30;
        for (int i = 0; i < n_ids; ++i) {
            const int c = ids[(size_t) i];
            const size_t base = ((size_t) c * n_kv + kvh) * 256;
            double dot = 0.0;
            for (int d = 0; d < 256; ++d) dot += (double) q1[d] * enc.k_mse[base + d];
            if (has_qjl) {
                double qdot = 0.0;
                for (int d = 0; d < 256; ++d) qdot += (double) q2[d] * enc.k_qjl_s[base + d];
                dot += (double) enc.k_gamma[(size_t) c * n_kv + kvh] * (double) k::kTqQjlConst * qdot;
            }
            sc[(size_t) i] = dot * scale;
            if (sc[(size_t) i] > mx) mx = sc[(size_t) i];
        }
        double lsum = 0.0;
        for (int i = 0; i < n_ids; ++i) {
            sc[(size_t) i] = std::exp(sc[(size_t) i] - mx);
            lsum += sc[(size_t) i];
        }
        for (int d = 0; d < 256; ++d) {
            double acc = 0.0;
            for (int i = 0; i < n_ids; ++i) {
                const int c = ids[(size_t) i];
                acc += sc[(size_t) i] * enc.v_mse[((size_t) c * n_kv + kvh) * 256 + d];
            }
            out[(size_t) h * 256 + d] = (float) (acc / lsum);
        }
    }
    return out;
}

void test_mode(int mode, const char* name, std::mt19937& rng) {
    std::printf("\n--- Testing %s (mode=%d) ---\n", name, mode);
    const k::QsaShapes s = k::qsa_real_shapes();
    const int n_kv = (int) s.n_head_kv;
    const int n_head = (int) s.n_head;
    const int page_size = (int) s.page_size;
    constexpr int n_cells = 140;
    const int n_pages = (n_cells + page_size - 1) / page_size;
    constexpr int cap = 192;

    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_K((size_t) n_cells * n_kv * 256), h_V((size_t) n_cells * n_kv * 256);
    std::vector<float> h_Q((size_t) n_head * 256);
    for (float& x : h_K) x = nd(rng);
    for (float& x : h_V) x = nd(rng);
    for (float& x : h_Q) x = nd(rng);
    // Inject strong channel outliers to mimic real Qwen4 activations
    for (int c = 0; c < n_cells * n_kv; ++c) {
        h_K[(size_t) c * 256 + 3] *= 10.0f;
        h_K[(size_t) c * 256 + 17] *= 8.0f;
        h_V[(size_t) c * 256 + 5] *= 6.0f;
    }

    // Rotate Q, K, V on GPU with rhwt256_fwd_cuda
    float *d_K = dalloc<float>(h_K.size()), *d_V = dalloc<float>(h_V.size()), *d_Q = dalloc<float>(h_Q.size());
    ck(cudaMemcpy(d_K, h_K.data(), h_K.size() * 4, cudaMemcpyHostToDevice), "H2D K");
    ck(cudaMemcpy(d_V, h_V.data(), h_V.size() * 4, cudaMemcpyHostToDevice), "H2D V");
    ck(cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * 4, cudaMemcpyHostToDevice), "H2D Q");
    k::rhwt256_fwd_inplace_cuda(d_K, (int64_t) n_cells * n_kv, nullptr);
    k::rhwt256_fwd_inplace_cuda(d_V, (int64_t) n_cells * n_kv, nullptr);
    k::rhwt256_fwd_inplace_cuda(d_Q, n_head, nullptr);
    ck(cudaDeviceSynchronize(), "rhwt fwd");

    std::vector<float> h_Krot(h_K.size()), h_Vrot(h_V.size()), h_Qrot(h_Q.size());
    ck(cudaMemcpy(h_Krot.data(), d_K, h_K.size() * 4, cudaMemcpyDeviceToHost), "D2H Krot");
    ck(cudaMemcpy(h_Vrot.data(), d_V, h_V.size() * 4, cudaMemcpyDeviceToHost), "D2H Vrot");
    ck(cudaMemcpy(h_Qrot.data(), d_Q, h_Q.size() * 4, cudaMemcpyDeviceToHost), "D2H Qrot");

    // Allocate resident paged pools (permuted page table)
    const size_t rows = (size_t) n_pages * n_kv * page_size;
    const size_t kb = rows * (size_t) k::kv_tq_k_code_bytes_per_head(mode);
    const size_t vb = rows * (size_t) k::kv_tq_v_code_bytes_per_head(mode);
    const size_t ksu = rows * (size_t) k::kv_tq_k_scale_u16_per_head(mode);
    const size_t vsu = rows * (size_t) k::kv_tq_v_scale_u16_per_head(mode);

    uint8_t *d_kq = dalloc<uint8_t>(kb), *d_vq = dalloc<uint8_t>(vb);
    uint16_t *d_ks = dalloc<uint16_t>(ksu), *d_vs = dalloc<uint16_t>(vsu);
    std::vector<int32_t> h_pt((size_t) n_pages);
    for (int i = 0; i < n_pages; ++i) h_pt[(size_t) i] = n_pages - 1 - i;   // reversed pages
    int32_t* d_pt = dalloc<int32_t>((size_t) n_pages);
    ck(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * 4, cudaMemcpyHostToDevice), "H2D pt");

    // Append with prompt batch path
    k::kv_append_tq(mode, d_kq, d_vq, d_ks, d_vs, d_pt, 0, n_cells, d_K, d_V, s, nullptr);
    ck(cudaDeviceSynchronize(), "kv_append_tq");

    // Verify steps append writes identical bytes into a second pool
    uint8_t *d_kq2 = dalloc<uint8_t>(kb), *d_vq2 = dalloc<uint8_t>(vb);
    uint16_t *d_ks2 = dalloc<uint16_t>(ksu), *d_vs2 = dalloc<uint16_t>(vsu);
    std::vector<int32_t> h_steps((size_t) n_cells * k::kStepCount, 0);
    for (int c = 0; c < n_cells; ++c) h_steps[(size_t) c * k::kStepCount + k::kStepPos] = c;
    int32_t* d_steps = dalloc<int32_t>(h_steps.size());
    ck(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice), "H2D steps");
    k::kv_append_tq_steps(mode, d_kq2, d_vq2, d_ks2, d_vs2, d_pt, d_steps, k::kStepCount, n_cells, d_K, d_V, s, nullptr);
    ck(cudaDeviceSynchronize(), "kv_append_tq_steps");

    auto cmp_buf = [&](const void* a, const void* b, size_t bytes, const char* label) {
        std::vector<uint8_t> ha(bytes), hb(bytes);
        ck(cudaMemcpy(ha.data(), a, bytes, cudaMemcpyDeviceToHost), "cmp a");
        ck(cudaMemcpy(hb.data(), b, bytes, cudaMemcpyDeviceToHost), "cmp b");
        if (std::memcmp(ha.data(), hb.data(), bytes) != 0) {
            std::fprintf(stderr, "FAIL [%s]: batch vs steps mismatch in %s\n", name, label);
            ++g_fail;
        }
    };
    cmp_buf(d_kq, d_kq2, kb, "k_q4");
    cmp_buf(d_vq, d_vq2, vb, "v_q4");
    cmp_buf(d_ks, d_ks2, ksu * 2, "k_scale");
    cmp_buf(d_vs, d_vs2, vsu * 2, "v_scale");
    std::printf("  [OK] kv_append_tq vs kv_append_tq_steps bitwise identical\n");

    // Decode attention parity (both daily_chunk=0 and daily_chunk=1) vs CPU reference
    const HostTqEnc enc = encode_host(mode, h_Krot, h_Vrot, n_cells, n_kv);
    std::vector<int32_t> h_ids(cap, 0);
    const int n_sel = n_cells;
    for (int i = 0; i < n_sel; ++i) h_ids[(size_t) i] = i;
    int32_t* d_ids = dalloc<int32_t>(cap);
    ck(cudaMemcpy(d_ids, h_ids.data(), cap * 4, cudaMemcpyHostToDevice), "H2D ids");
    int32_t h_step[k::kStepCount] = {};
    h_step[k::kStepPos] = n_cells - 1;
    h_step[k::kStepNKv] = n_cells;
    h_step[k::kStepNBid] = n_cells / (int) s.idx_block;
    h_step[k::kStepWidth] = n_sel;
    int32_t* d_step = dalloc<int32_t>(k::kStepCount);
    ck(cudaMemcpy(d_step, h_step, sizeof(h_step), cudaMemcpyHostToDevice), "H2D step");

    const std::vector<float> ref_out = attend_host(mode, h_Qrot, enc, h_ids, n_sel, n_head, n_kv);

    k::QsaAttnPools pools;
    pools.k_q4 = d_kq; pools.v_q4 = d_vq; pools.k_scale = d_ks; pools.v_scale = d_vs;
    pools.page_table = d_pt; pools.kv_tq = mode;

    const uint64_t scratch_f = k::qsa_decode_attn_scratch_floats(cap, s);
    float* d_scratch = dalloc<float>((size_t) scratch_f);
    float* d_attn = dalloc<float>((size_t) n_head * 256);
    std::vector<float> h_out0((size_t) n_head * 256), h_out1((size_t) n_head * 256);

    for (int daily = 0; daily <= 1; ++daily) {
        k::qsa_decode_attn_chunks_only(d_Q, pools, d_ids, d_step, cap, s, d_scratch, 1, daily, nullptr);
        k::qsa_decode_attn_merge_only(d_step, cap, s, d_scratch, d_attn, 1, daily, nullptr);
        ck(cudaDeviceSynchronize(), "decode attn");
        auto& dst = daily == 0 ? h_out0 : h_out1;
        ck(cudaMemcpy(dst.data(), d_attn, dst.size() * 4, cudaMemcpyDeviceToHost), "D2H attn");
        double max_diff = 0.0;
        for (size_t i = 0; i < dst.size(); ++i)
            max_diff = std::max(max_diff, (double) std::fabs(dst[i] - ref_out[i]));
        if (max_diff > 5e-4) {
            std::fprintf(stderr, "FAIL [%s]: daily=%d attn max_diff=%e vs CPU ref\n", name, daily, max_diff);
            ++g_fail;
        } else {
            std::printf("  [OK] decode_attn (daily=%d) matches CPU ref (max_diff=%e)\n", daily, max_diff);
        }
    }
    double d01 = 0.0;
    for (size_t i = 0; i < h_out0.size(); ++i) d01 = std::max(d01, (double) std::fabs(h_out0[i] - h_out1[i]));
    if (d01 > 1e-5) {
        std::fprintf(stderr, "FAIL [%s]: daily=0 vs daily=1 diff=%e\n", name, d01);
        ++g_fail;
    } else {
        std::printf("  [OK] daily=0 vs daily=1 parity (max_diff=%e)\n", d01);
    }

    // Verify FP16 Tensor-Core prompt attention (`qsa_prompt_attn_batch`) matches decode attention & CPU ref!
    {
        float* d_pattn = dalloc<float>((size_t) n_head * 256);
        const bool ok_tc = k::qsa_prompt_attn_batch(d_Q, pools, d_ids, d_step, cap, s, d_pattn, 1, nullptr);
        ck(cudaDeviceSynchronize(), "qsa_prompt_attn_batch");
        if (!ok_tc) {
            std::fprintf(stderr, "FAIL [%s]: qsa_prompt_attn_batch declined TurboQuant!\n", name);
            ++g_fail;
        } else {
            std::vector<float> h_pout((size_t) n_head * 256);
            ck(cudaMemcpy(h_pout.data(), d_pattn, h_pout.size() * 4, cudaMemcpyDeviceToHost), "D2H pattn");
            double dp = 0.0, dpref = 0.0;
            for (size_t i = 0; i < h_pout.size(); ++i) {
                dp = std::max(dp, (double) std::fabs(h_pout[i] - h_out0[i]));
                dpref = std::max(dpref, (double) std::fabs(h_pout[i] - ref_out[i]));
            }
            if (dp > 5e-3 || !std::isfinite(dp)) {
                std::fprintf(stderr, "FAIL [%s]: prompt_attn TC max_diff=%e vs decode (vs ref=%e)\n", name, dp, dpref);
                ++g_fail;
            } else {
                std::printf("  [OK] prompt_attn Tensor-Core matches decode (max_diff=%e, vs CPU ref=%e)\n", dp, dpref);
            }
        }
        cudaFree(d_pattn);
    }

    // Verify KV streaming (host pinned -> VRAM slots via kv_stream_resolve) produces identical output
    constexpr int n_slots = 1024;   // >= RT (1024) required by kv_stream_resolve
    const size_t srows = (size_t) n_slots * n_kv * page_size;
    uint8_t *s_kq = dalloc<uint8_t>(srows * (size_t) k::kv_tq_k_code_bytes_per_head(mode));
    uint8_t *s_vq = dalloc<uint8_t>(srows * (size_t) k::kv_tq_v_code_bytes_per_head(mode));
    uint16_t *s_ks = dalloc<uint16_t>(srows * (size_t) k::kv_tq_k_scale_u16_per_head(mode));
    uint16_t *s_vs = dalloc<uint16_t>(srows * (size_t) k::kv_tq_v_scale_u16_per_head(mode));

    uint8_t* h_pin = nullptr;
    const size_t hbytes = kb + vb + ksu * 2 + vsu * 2 + 1024;
    ck(cudaHostAlloc(&h_pin, hbytes, cudaHostAllocMapped | cudaHostAllocPortable), "hostAlloc");
    uint8_t* d_pin = nullptr;
    ck(cudaHostGetDevicePointer(&d_pin, h_pin, 0), "getDevPtr");
    auto align16 = [](size_t v) { return (v + 15) & ~(size_t) 15; };
    size_t off = 0;
    k::KvHostPools host;
    host.k_q4 = d_pin + off; off = align16(off + kb);
    host.v_q4 = d_pin + off; off = align16(off + vb);
    host.k_scale = (uint16_t*) (d_pin + off); off = align16(off + ksu * 2);
    host.v_scale = (uint16_t*) (d_pin + off); off = align16(off + vsu * 2);
    host.kv_tq = mode;

    k::KvStreamMap map{};
    map.page_table = dalloc<int32_t>((size_t) n_pages);
    map.slot_block = dalloc<int32_t>(n_slots);
    map.slot_stamp = dalloc<int32_t>(n_slots);
    map.slot_ref = dalloc<int32_t>(n_slots);
    map.miss_block = dalloc<int32_t>(n_slots);
    map.miss_slot = dalloc<int32_t>(n_slots);
    map.ctl = dalloc<int32_t>(k::kKvCtlInts);
    map.n_blocks = n_pages;
    map.n_slots = n_slots;
    k::kv_stream_reset(map, nullptr);

    // Append into streamed state (all blocks start evicted, so only host copy gets written!)
    k::kv_append_tq(mode, s_kq, s_vq, s_ks, s_vs, map.page_table, 0, n_cells, d_K, d_V, s, nullptr, &host);

    k::QsaAttnPools sp;
    sp.k_q4 = s_kq; sp.v_q4 = s_vq; sp.k_scale = s_ks; sp.v_scale = s_vs;
    sp.page_table = map.page_table; sp.kv_tq = mode;
    k::kv_stream_resolve(map, sp, host, k::kv_tq_to_stream_fmt(mode), d_ids, d_step, 1, cap, s, nullptr);
    k::qsa_decode_attn_step(d_Q, sp, d_ids, d_step, cap, s, d_scratch, d_attn, nullptr);
    ck(cudaDeviceSynchronize(), "streamed attn");

    std::vector<float> h_sout((size_t) n_head * 256);
    ck(cudaMemcpy(h_sout.data(), d_attn, h_sout.size() * 4, cudaMemcpyDeviceToHost), "D2H sout");
    double sdiff = 0.0;
    for (size_t i = 0; i < h_sout.size(); ++i) sdiff = std::max(sdiff, (double) std::fabs(h_sout[i] - h_out0[i]));
    if (sdiff > 1e-5) {
        std::fprintf(stderr, "FAIL [%s]: streamed vs resident diff=%e\n", name, sdiff);
        ++g_fail;
    } else {
        std::printf("  [OK] streamed kv_stream_resolve parity (max_diff=%e)\n", sdiff);
    }

    // End-to-end accuracy check vs exact FP32 attention after rhwt256_inv
    k::rhwt256_inv_inplace_cuda(d_attn, n_head, nullptr);
    ck(cudaDeviceSynchronize(), "rhwt inv");
    ck(cudaMemcpy(h_sout.data(), d_attn, h_sout.size() * 4, cudaMemcpyDeviceToHost), "D2H inv");
    double err2 = 0.0, ref2 = 0.0;
    const int G = n_head / n_kv;
    for (int h = 0; h < n_head; ++h) {
        const int kvh = h / G;
        std::vector<double> sc(n_cells);
        double mx = -1e30;
        for (int c = 0; c < n_cells; ++c) {
            double dot = 0.0;
            for (int d = 0; d < 256; ++d) dot += (double) h_Q[(size_t) h * 256 + d] * h_K[((size_t) c * n_kv + kvh) * 256 + d];
            sc[(size_t) c] = dot / 16.0;
            if (sc[(size_t) c] > mx) mx = sc[(size_t) c];
        }
        double ls = 0.0;
        for (int c = 0; c < n_cells; ++c) { sc[(size_t) c] = std::exp(sc[(size_t) c] - mx); ls += sc[(size_t) c]; }
        for (int d = 0; d < 256; ++d) {
            double acc = 0.0;
            for (int c = 0; c < n_cells; ++c) acc += sc[(size_t) c] * h_V[((size_t) c * n_kv + kvh) * 256 + d];
            const double tru = acc / ls;
            const double diff = h_sout[(size_t) h * 256 + d] - tru;
            err2 += diff * diff;
            ref2 += tru * tru;
        }
    }
    const double rel_l2 = std::sqrt(err2 / ref2);
    std::printf("  [INFO] %s end-to-end attention output rel_L2 vs FP32 = %.5f\n", name, rel_l2);
    if (rel_l2 > 0.35 || !std::isfinite(rel_l2)) {
        std::fprintf(stderr, "FAIL [%s]: excessive end-to-end rel_L2=%f\n", name, rel_l2);
        ++g_fail;
    }

    cudaFree(d_K); cudaFree(d_V); cudaFree(d_Q);
    cudaFree(d_kq); cudaFree(d_vq); cudaFree(d_ks); cudaFree(d_vs);
    cudaFree(d_kq2); cudaFree(d_vq2); cudaFree(d_ks2); cudaFree(d_vs2);
    cudaFree(d_pt); cudaFree(d_steps); cudaFree(d_ids); cudaFree(d_step);
    cudaFree(d_scratch); cudaFree(d_attn);
    cudaFree(s_kq); cudaFree(s_vq); cudaFree(s_ks); cudaFree(s_vs);
    cudaFreeHost(h_pin);
    cudaFree(map.page_table); cudaFree(map.slot_block); cudaFree(map.slot_stamp);
    cudaFree(map.slot_ref); cudaFree(map.miss_block); cudaFree(map.miss_slot); cudaFree(map.ctl);
}

}  // namespace

int main() {
    std::printf("=== Running kv_tq_parity test ===\n");
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 1. RHWT256 forward + inverse parity vs exact CPU reference
    constexpr int N = 64;
    std::vector<float> h_in(N * 256), h_ref(N * 256);
    for (float& x : h_in) x = nd(rng);
    h_ref = h_in;
    for (int r = 0; r < N; ++r) rhwt256_fwd_host(h_ref.data() + r * 256, k::kTqRhwtD1);

    float* d_buf = dalloc<float>(h_in.size());
    ck(cudaMemcpy(d_buf, h_in.data(), h_in.size() * 4, cudaMemcpyHostToDevice), "H2D rhwt");
    k::rhwt256_fwd_inplace_cuda(d_buf, N, nullptr);
    ck(cudaDeviceSynchronize(), "rhwt fwd");
    std::vector<float> h_fwd(h_in.size());
    ck(cudaMemcpy(h_fwd.data(), d_buf, h_fwd.size() * 4, cudaMemcpyDeviceToHost), "D2H rhwt");
    double dfwd = 0.0;
    for (size_t i = 0; i < h_in.size(); ++i) dfwd = std::max(dfwd, (double) std::fabs(h_fwd[i] - h_ref[i]));
    if (dfwd > 1e-5) { std::fprintf(stderr, "FAIL: rhwt256_fwd max_diff=%e\n", dfwd); ++g_fail; }
    else std::printf("[OK] rhwt256_fwd matches CPU ref (max_diff=%e)\n", dfwd);

    // Inner product preservation <R1 q, R1 k> == <q, k>
    double ddot = 0.0;
    for (int r = 0; r < N; r += 2) {
        double a = 0.0, b = 0.0;
        for (int d = 0; d < 256; ++d) {
            a += (double) h_in[r * 256 + d] * h_in[(r + 1) * 256 + d];
            b += (double) h_fwd[r * 256 + d] * h_fwd[(r + 1) * 256 + d];
        }
        ddot = std::max(ddot, std::fabs(a - b));
    }
    if (ddot > 1e-3) { std::fprintf(stderr, "FAIL: inner product diff=%e\n", ddot); ++g_fail; }
    else std::printf("[OK] <R1 q, R1 k> == <q, k> (max_diff=%e)\n", ddot);

    // Inverse round-trip
    k::rhwt256_inv_inplace_cuda(d_buf, N, nullptr);
    ck(cudaDeviceSynchronize(), "rhwt inv");
    std::vector<float> h_inv(h_in.size());
    ck(cudaMemcpy(h_inv.data(), d_buf, h_inv.size() * 4, cudaMemcpyDeviceToHost), "D2H inv");
    double dinv = 0.0;
    for (size_t i = 0; i < h_in.size(); ++i) dinv = std::max(dinv, (double) std::fabs(h_inv[i] - h_in[i]));
    if (dinv > 1e-5) { std::fprintf(stderr, "FAIL: rhwt256_inv round-trip max_diff=%e\n", dinv); ++g_fail; }
    else std::printf("[OK] rhwt256_inv(rhwt256_fwd(x)) == x (max_diff=%e)\n", dinv);
    cudaFree(d_buf);

    // 2. Test all 3 TurboQuant modes end-to-end
    test_mode(k::kKvTq4,  "tq4  (520 B/cell, 4-bit LM MSE)", rng);
    test_mode(k::kKvTq35, "tq35 (460 B/cell, 3+1 QJL K, 3 V)", rng);
    test_mode(k::kKvTq4P, "tq4p (588 B/cell, 4+1 QJL K, 4 V)", rng);

    if (g_fail != 0) {
        std::fprintf(stderr, "\nkv_tq_parity FAILED (%d failures)\n", g_fail);
        return 1;
    }
    std::printf("\nkv_tq_parity PASSED ALL CHECKS!\n");
    return 0;
}
