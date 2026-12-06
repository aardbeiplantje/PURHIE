// qsa_partial_verify -- the QSA sparse partial (qsa_sparse_partial) vs a host reference in double precision.
//
//   INFERENCE_KERNEL_DIR=build/co qsa_partial_verify
//
// Random queries, keys and values in the KV cache's layout (blocks of 256 positions, the engine's strides, 16 query
// heads over 2 KV heads: the qwen4exp model's), and random selections per row: counts from 0 to the full width with
// the chunk boundaries among them. The entries past a row's count hold an index that must never be read. Checks per
// (row, head, chunk) the partial (m, l) and acc against the reference: m and l to 1e-4 relative, acc to 1e-4 of its
// largest magnitude. Then times the decode-shaped call (T = 1, the full selection) and the prefill-shaped one (T = 2048
// rows). The decode-shaped call is also timed cold (after a 256 MB write that evicts the caches): the K and V of a decode
// step come from memory. Exit 0 when every check passes.

#include "qsa.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CK(x)                                                                             \
    do {                                                                                  \
        hipError_t e_ = (x);                                                              \
        if (e_ != hipSuccess) {                                                           \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(e_));    \
            return 1;                                                                     \
        }                                                                                 \
    } while (0)

struct Shape {
    int T, n_q, n_kv, nch, kv_shift, kv_stride, sel_stride, nblocks, kv_bstride;
    float scale;
};

// K or V at (position p, KV head kh, dim d) in the cache layout
static inline float cache_at(const std::vector<__half>& C, const Shape& s, int p, int kh, int d) {
    const size_t off = (size_t)(p >> s.kv_shift) * (size_t)s.kv_bstride + (size_t)(p & ((1 << s.kv_shift) - 1)) * (size_t)s.kv_stride +
                       (size_t)kh * 256 + d;
    return __half2float(C[off]);
}

// The partial of one (row, head, chunk) in double precision: m (-inf for an empty chunk), l, acc[256]
static void reference(const Shape& s, const std::vector<float>& q, const std::vector<__half>& K,
                      const std::vector<__half>& V, const std::vector<int>& sel, const std::vector<int>& nsel,
                      std::vector<double>& ref_ml, std::vector<double>& ref_acc) {
    const int G = s.n_q / s.n_kv;
    ref_ml.assign((size_t)s.T * s.n_q * s.nch * 2, 0.0);
    ref_acc.assign((size_t)s.T * s.n_q * s.nch * 256, 0.0);
    for (int z = 0; z < s.T; ++z)
        for (int h = 0; h < s.n_q; ++h) {
            const int kh = h / G;
            for (int c = 0; c < s.nch; ++c) {
                const size_t idx = ((size_t)z * s.n_q + h) * s.nch + c;
                const int lo = c * 256, hi = std::min(lo + 256, nsel[z]);
                std::vector<double> sc, w;
                std::vector<int> ps;
                for (int e = lo; e < hi; ++e) {
                    const int p = sel[(size_t)z * s.sel_stride + e];
                    double a = 0.0;
                    for (int d = 0; d < 256; ++d) a += (double)q[((size_t)z * s.n_q + h) * 256 + d] * cache_at(K, s, p, kh, d);
                    sc.push_back(a * s.scale);
                    ps.push_back(p);
                }
                if (sc.empty()) {
                    ref_ml[2 * idx] = -INFINITY;
                    ref_ml[2 * idx + 1] = 0.0;
                    continue;
                }
                const double M = *std::max_element(sc.begin(), sc.end());
                double L = 0.0;
                for (size_t i = 0; i < sc.size(); ++i) {
                    const double wi = std::exp(sc[i] - M);
                    L += wi;
                    for (int d = 0; d < 256; ++d) ref_acc[idx * 256 + d] += wi * cache_at(V, s, ps[i], kh, d);
                }
                ref_ml[2 * idx] = M;
                ref_ml[2 * idx + 1] = L;
            }
        }
}

int main() {
    if (qsa_gpu_init("qsa.co") != 0) {
        fprintf(stderr, "qsa.co does not load (set INFERENCE_KERNEL_DIR=build/co)\n");
        return 1;
    }
    Shape s;
    s.n_q = 16;
    s.n_kv = 2;
    s.kv_shift = 8;
    s.kv_stride = s.n_kv * 256;
    s.kv_bstride = 256 * s.kv_stride;
    s.sel_stride = 4 * 512 + 4;  // top 512 blocks: 4 positions each, the tail, the counts' headroom
    s.nch = qsa_nch(512);
    s.nblocks = 12;              // 3072 positions in the cache
    s.scale = 0.0625f;

    // ---- correctness: 7 rows with counts from none to the full width, across the chunk boundaries
    const std::vector<int> counts = {0, 1, 255, 256, 257, 2051, 1500};
    s.T = (int)counts.size();
    std::mt19937 rng(20261206);
    std::uniform_real_distribution<float> U(-1.0f, 1.0f);
    std::uniform_int_distribution<int> P(0, s.nblocks * 256 - 1);
    std::vector<float> q((size_t)s.T * s.n_q * 256);
    for (float& x : q) x = U(rng);
    std::vector<__half> K((size_t)s.nblocks * s.kv_bstride), V(K.size());
    for (size_t i = 0; i < K.size(); ++i) K[i] = __float2half(U(rng)), V[i] = __float2half(U(rng));
    std::vector<int> sel((size_t)s.T * s.sel_stride), nsel(counts);
    for (int z = 0; z < s.T; ++z)
        for (int e = 0; e < s.sel_stride; ++e)
            sel[(size_t)z * s.sel_stride + e] = e < counts[z] ? P(rng) : 0x3fffffff;  // past the count: never read

    float *dq = nullptr, *dml = nullptr, *dacc = nullptr;
    __half *dK = nullptr, *dV = nullptr;
    int *dsel = nullptr, *dnsel = nullptr;
    const size_t n_ml = (size_t)s.T * s.n_q * s.nch * 2, n_acc = (size_t)s.T * s.n_q * s.nch * 256;
    CK(hipMalloc(&dq, q.size() * sizeof(float)));
    CK(hipMalloc(&dK, K.size() * sizeof(__half)));
    CK(hipMalloc(&dV, V.size() * sizeof(__half)));
    CK(hipMalloc(&dsel, sel.size() * sizeof(int)));
    CK(hipMalloc(&dnsel, nsel.size() * sizeof(int)));
    CK(hipMalloc(&dml, n_ml * sizeof(float)));
    CK(hipMalloc(&dacc, n_acc * sizeof(float)));
    CK(hipMemcpy(dq, q.data(), q.size() * sizeof(float), hipMemcpyHostToDevice));
    CK(hipMemcpy(dK, K.data(), K.size() * sizeof(__half), hipMemcpyHostToDevice));
    CK(hipMemcpy(dV, V.data(), V.size() * sizeof(__half), hipMemcpyHostToDevice));
    CK(hipMemcpy(dsel, sel.data(), sel.size() * sizeof(int), hipMemcpyHostToDevice));
    CK(hipMemcpy(dnsel, nsel.data(), nsel.size() * sizeof(int), hipMemcpyHostToDevice));
    CK(qsa_sparse_partial(dq, dK, dV, s.kv_stride, s.kv_shift, s.kv_bstride, dsel, s.sel_stride, dnsel, s.n_q, s.n_kv,
                          s.scale, s.nch, dml, dacc, s.T, 0));
    CK(hipDeviceSynchronize());
    std::vector<float> ml(n_ml), acc(n_acc);
    CK(hipMemcpy(ml.data(), dml, n_ml * sizeof(float), hipMemcpyDeviceToHost));
    CK(hipMemcpy(acc.data(), dacc, n_acc * sizeof(float), hipMemcpyDeviceToHost));

    std::vector<double> ref_ml, ref_acc;
    reference(s, q, K, V, sel, nsel, ref_ml, ref_acc);
    double max_m = 0.0, max_l = 0.0, max_acc = 0.0, max_ref = 0.0;
    int bad = 0;
    for (size_t i = 0; i < n_ml; i += 2) {
        const double rm = ref_ml[i], gm = ml[i], rl = ref_ml[i + 1], gl = ml[i + 1];
        if (std::isinf(rm) || std::isinf(gm)) {
            if (rm != gm) ++bad, fprintf(stderr, "chunk %zu: m %g vs %g\n", i / 2, gm, rm);
            if (std::fabs(gl - rl) > 1e-6) ++bad;
            continue;
        }
        max_m = std::max(max_m, std::fabs(gm - rm) / std::max(1.0, std::fabs(rm)));
        max_l = std::max(max_l, std::fabs(gl - rl) / std::max(1.0, std::fabs(rl)));
    }
    for (size_t i = 0; i < n_acc; ++i) max_ref = std::max(max_ref, std::fabs(ref_acc[i]));
    for (size_t i = 0; i < n_acc; ++i) {
        if (!std::isfinite(acc[i])) ++bad;
        max_acc = std::max(max_acc, std::fabs((double)acc[i] - ref_acc[i]));
    }
    const bool ok = bad == 0 && max_m <= 1e-4 && max_l <= 1e-4 && max_acc <= 1e-4 * std::max(1.0, max_ref);
    printf("qsa_sparse_partial vs reference: %zu chunks, m rel %.2e, l rel %.2e, acc abs %.2e (largest %.3g), bad %d: %s\n",
           n_ml / 2, max_m, max_l, max_acc, max_ref, bad, ok ? "PASS" : "FAIL");

    // ---- time: the decode shape (one row, the full selection) and the prefill shape (2048 rows of the full selection)
    std::vector<int> full((size_t)2048 * s.sel_stride, 0), fullq(2048, 2051);
    std::uniform_int_distribution<int> Pq(0, s.nblocks * 256 - 1);
    for (int z = 0; z < 2048; ++z)
        for (int e = 0; e < 2051; ++e) full[(size_t)z * s.sel_stride + e] = Pq(rng);
    std::vector<float> q2((size_t)2048 * s.n_q * 256);
    for (float& x : q2) x = U(rng);
    float *dq2 = nullptr, *dml2 = nullptr, *dacc2 = nullptr;
    int *dsel2 = nullptr, *dnsel2 = nullptr;
    const size_t n_ml2 = (size_t)2048 * s.n_q * s.nch * 2, n_acc2 = (size_t)2048 * s.n_q * s.nch * 256;
    CK(hipMalloc(&dq2, q2.size() * sizeof(float)));
    CK(hipMalloc(&dsel2, full.size() * sizeof(int)));
    CK(hipMalloc(&dnsel2, fullq.size() * sizeof(int)));
    CK(hipMalloc(&dml2, n_ml2 * sizeof(float)));
    CK(hipMalloc(&dacc2, n_acc2 * sizeof(float)));
    CK(hipMemcpy(dq2, q2.data(), q2.size() * sizeof(float), hipMemcpyHostToDevice));
    CK(hipMemcpy(dsel2, full.data(), full.size() * sizeof(int), hipMemcpyHostToDevice));
    CK(hipMemcpy(dnsel2, fullq.data(), fullq.size() * sizeof(int), hipMemcpyHostToDevice));
    hipEvent_t t0, t1;
    CK(hipEventCreate(&t0));
    CK(hipEventCreate(&t1));
    struct Timed {
        const char* name;
        int T, reps;
    } timed[] = {{"decode (T = 1)", 1, 200}, {"prefill (T = 2048)", 2048, 10}};
    for (const Timed& tm : timed) {
        for (int w = 0; w < 2; ++w)
            CK(qsa_sparse_partial(dq2, dK, dV, s.kv_stride, s.kv_shift, s.kv_bstride, dsel2, s.sel_stride, dnsel2, s.n_q,
                                  s.n_kv, s.scale, s.nch, dml2, dacc2, tm.T, 0));
        CK(hipDeviceSynchronize());
        CK(hipEventRecord(t0, 0));
        for (int r = 0; r < tm.reps; ++r)
            CK(qsa_sparse_partial(dq2, dK, dV, s.kv_stride, s.kv_shift, s.kv_bstride, dsel2, s.sel_stride, dnsel2, s.n_q,
                                  s.n_kv, s.scale, s.nch, dml2, dacc2, tm.T, 0));
        CK(hipEventRecord(t1, 0));
        CK(hipEventSynchronize(t1));
        float ms = 0.0f;
        CK(hipEventElapsedTime(&ms, t0, t1));
        printf("%s: %.1f us per call (2051 selected positions per row)\n", tm.name, 1000.0f * ms / tm.reps);
    }
    // The decode call with the keys and values cold: a 256 MB write before each call evicts the caches, as a decode step
    // finds them (the loop above reads the same K and V every call, so they stay cached). Only the call is timed.
    {
        const size_t flush_bytes = (size_t)256 << 20;
        void* dflush = nullptr;
        CK(hipMalloc(&dflush, flush_bytes));
        hipEvent_t a0, a1;
        CK(hipEventCreate(&a0));
        CK(hipEventCreate(&a1));
        const int reps = 50;
        float total = 0.0f;
        for (int r = 0; r < reps; ++r) {
            CK(hipMemsetAsync(dflush, r, flush_bytes, 0));
            CK(hipEventRecord(a0, 0));
            CK(qsa_sparse_partial(dq2, dK, dV, s.kv_stride, s.kv_shift, s.kv_bstride, dsel2, s.sel_stride, dnsel2, s.n_q,
                                  s.n_kv, s.scale, s.nch, dml2, dacc2, 1, 0));
            CK(hipEventRecord(a1, 0));
            CK(hipEventSynchronize(a1));
            float ms = 0.0f;
            CK(hipEventElapsedTime(&ms, a0, a1));
            total += ms;
        }
        printf("decode (T = 1), cold: %.1f us per call (2051 selected positions per row)\n", 1000.0f * total / reps);
        CK(hipFree(dflush));
    }
    return ok ? 0 : 1;
}
