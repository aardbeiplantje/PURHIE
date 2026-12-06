// expert_share_verify -- a verify pass's expert-indexed matvecs (qmatvec_launch_q8_id_x with T = 2 .. 4 tokens) with
// each expert's rows read once (matvec_q8_idt_<type>) against one kernel per entry (matvec_q8_id_<type>). The two must
// match bit for bit: the shared read changes which block computes an entry, not its arithmetic, so a speculative
// verify pass gives the bits of the single-token decodes it stands in for.
//
//   INFERENCE_KERNEL_DIR=build/co expert_share_verify
//
// Both expert types of the 35B are run (Q8_0 and ROCmFP4_FAST), with one matrix and the gate/up pair (two matrices),
// inputs shared by a token's slots and one input per slot (the down projection), experts repeated across tokens, and
// some ids -1 (the extra matrix, as a shared expert's slot). Exit 0 when every case matches.

#include "qmatvec.h"
#include "quant_types.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstring>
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

// The 35B's expert shapes: NE experts of N rows over K inputs, NU slots per token, up to KT tokens
static const int NE = 16, NU = 8, N = 512, K = 2048, KT = 4;

// Rows of random weights. Q8_0 blocks get valid FP16 scales; the ROCmFP4_FAST bytes are random (the comparison is
// bitwise, so any value, NaN included, must come out the same from both kernels).
static std::vector<uint8_t> random_weights(std::mt19937& rng, int type, size_t rows, size_t row_bytes) {
    std::vector<uint8_t> w(rows * row_bytes);
    for (auto& b : w) b = (uint8_t)rng();
    if (type == QT_Q8_0) {
        std::uniform_real_distribution<float> sd(0.005f, 0.05f);
        for (size_t r = 0; r < rows; ++r)
            for (int b = 0; b < K / 32; ++b) {
                const __half h = __float2half(sd(rng));
                memcpy(&w[r * row_bytes + (size_t)b * 34], &h, 2);
            }
    }
    return w;
}

static bool same_bits(const std::vector<float>& a, const std::vector<float>& b, size_t& first_diff) {
    for (size_t i = 0; i < a.size(); ++i)
        if (memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            first_diff = i;
            return false;
        }
    return true;
}

int main() {
    if (qmatvec_init("matvec_q.co") != 0) {
        fprintf(stderr, "cannot load matvec_q.co (set INFERENCE_KERNEL_DIR)\n");
        return 2;
    }
    qmatvec_q8 q;
    void* qmem = nullptr;
    const int KMAX = KT * NU * K;  // the largest input: every slot's own row of K values
    CK(hipMalloc(&qmem, qmatvec_q8_bytes(KMAX)));
    qmatvec_q8_bind(&q, qmem, KMAX);

    const int types[] = {QT_Q8_0, QT_Q4_0_ROCMFP4_FAST};
    int fails = 0, cases = 0;
    for (int type : types) {
        const size_t row_bytes = qt_row_size(type, K);
        std::mt19937 rng(100 + type);
        std::vector<uint8_t> hW = random_weights(rng, type, (size_t)NE * N, row_bytes);
        std::vector<uint8_t> hW2 = random_weights(rng, type, (size_t)NE * N, row_bytes);
        std::vector<uint8_t> hWx = random_weights(rng, type, (size_t)N, row_bytes);
        std::vector<uint8_t> hW2x = random_weights(rng, type, (size_t)N, row_bytes);
        uint8_t *dW, *dW2, *dWx, *dW2x;
        CK(hipMalloc(&dW, hW.size()));
        CK(hipMalloc(&dW2, hW2.size()));
        CK(hipMalloc(&dWx, hWx.size()));
        CK(hipMalloc(&dW2x, hW2x.size()));
        CK(hipMemcpy(dW, hW.data(), hW.size(), hipMemcpyHostToDevice));
        CK(hipMemcpy(dW2, hW2.data(), hW2.size(), hipMemcpyHostToDevice));
        CK(hipMemcpy(dWx, hWx.data(), hWx.size(), hipMemcpyHostToDevice));
        CK(hipMemcpy(dW2x, hW2x.data(), hW2x.size(), hipMemcpyHostToDevice));

        float *dy, *dy2, *dyr, *dy2r;
        const size_t ny = (size_t)KT * NU * N;
        CK(hipMalloc(&dy, ny * sizeof(float)));
        CK(hipMalloc(&dy2, ny * sizeof(float)));
        CK(hipMalloc(&dyr, ny * sizeof(float)));
        CK(hipMalloc(&dy2r, ny * sizeof(float)));
        int32_t* dids;
        CK(hipMalloc(&dids, KT * NU * sizeof(int32_t)));

        for (int T = 2; T <= KT; ++T)
            for (int x_per_slot = 0; x_per_slot <= 1; ++x_per_slot)
                for (int pair = 0; pair <= 1; ++pair)
                    for (int extra = 0; extra <= 1; ++extra) {
                        ++cases;
                        std::mt19937 cr(1000 * type + 100 * T + 10 * x_per_slot + 2 * pair + extra);
                        // the inputs: T * NU rows of K int8 values with Q8_0 scales (one per 32), or T rows
                        const int in_rows = T * (x_per_slot ? NU : 1);
                        std::vector<int8_t> q0((size_t)in_rows * K);
                        std::vector<float> d0((size_t)in_rows * K / 32);
                        std::uniform_int_distribution<int> qd(-127, 127);
                        std::uniform_real_distribution<float> dd(0.01f, 0.05f);
                        for (auto& v : q0) v = (int8_t)qd(cr);
                        for (auto& v : d0) v = dd(cr);
                        CK(hipMemcpy(q.q0, q0.data(), q0.size(), hipMemcpyHostToDevice));
                        CK(hipMemcpy(q.d0, d0.data(), d0.size() * sizeof(float), hipMemcpyHostToDevice));

                        // the routing: a few experts shared by all tokens, so most experts repeat across entries
                        std::vector<int32_t> ids((size_t)T * NU);
                        std::uniform_int_distribution<int> pool(0, 5), any(0, NE - 1);
                        std::uniform_int_distribution<int> one(0, 9);
                        int repeats = 0;
                        for (int i = 0; i < T * NU; ++i) {
                            ids[i] = (cr() % 3) ? pool(cr) : any(cr);
                            if (extra && one(cr) == 0) ids[i] = -1;
                            for (int j = 0; j < i; ++j) repeats += ids[j] == ids[i];
                        }
                        CK(hipMemcpy(dids, ids.data(), ids.size() * sizeof(int32_t), hipMemcpyHostToDevice));

                        const size_t n = (size_t)T * NU * N;
                        const std::vector<float> nan_fill(ny, __builtin_nanf(""));
                        CK(hipMemcpy(dy, nan_fill.data(), ny * sizeof(float), hipMemcpyHostToDevice));
                        CK(hipMemcpy(dy2, nan_fill.data(), ny * sizeof(float), hipMemcpyHostToDevice));
                        CK(hipMemcpy(dyr, nan_fill.data(), ny * sizeof(float), hipMemcpyHostToDevice));
                        CK(hipMemcpy(dy2r, nan_fill.data(), ny * sizeof(float), hipMemcpyHostToDevice));

                        auto launch = [&](float* y, float* y2) {
                            return qmatvec_launch_q8_id_x(type, dW, pair ? dW2 : nullptr, dWx, pair ? dW2x : nullptr,
                                                          row_bytes, dids, NU, x_per_slot, &q, y, pair ? y2 : nullptr,
                                                          N, K, T, 0);
                        };
                        qmatvec_set_expert_reads_shared(0);  // the reference: one kernel per entry
                        if (launch(dyr, dy2r) != hipSuccess) { fprintf(stderr, "reference launch failed\n"); return 1; }
                        qmatvec_set_expert_reads_shared(1);  // the shared reads
                        if (launch(dy, dy2) != hipSuccess) { fprintf(stderr, "shared launch failed\n"); return 1; }
                        CK(hipDeviceSynchronize());

                        std::vector<float> yr(ny), y(ny), y2r(ny), y2(ny);
                        CK(hipMemcpy(yr.data(), dyr, ny * sizeof(float), hipMemcpyDeviceToHost));
                        CK(hipMemcpy(y.data(), dy, ny * sizeof(float), hipMemcpyDeviceToHost));
                        CK(hipMemcpy(y2r.data(), dy2r, ny * sizeof(float), hipMemcpyDeviceToHost));
                        CK(hipMemcpy(y2.data(), dy2, ny * sizeof(float), hipMemcpyDeviceToHost));
                        // the first n values of each output (the rest is the NaN fill)
                        std::vector<float> a(yr.begin(), yr.begin() + n), b(y.begin(), y.begin() + n);
                        std::vector<float> a2(y2r.begin(), y2r.begin() + n), b2(y2.begin(), y2.begin() + n);
                        size_t d1 = 0, d2 = 0;
                        const bool ok = same_bits(a, b, d1) && (!pair || same_bits(a2, b2, d2));
                        fails += ok ? 0 : 1;
                        printf("%-14s T %d %s %s %s: %s (%d repeated pairs)\n", type == QT_Q8_0 ? "q8_0" : "rocmfp4_fast",
                               T, x_per_slot ? "per-slot inputs" : "token inputs", pair ? "pair" : "single",
                               extra ? "with -1 ids" : "routed", ok ? "bit-identical" : "DIFFER", repeats);
                        if (!ok)
                            printf("  first difference at %zu (y) or in y2 at %zu\n", d1, d2);
                    }

        (void)hipFree(dW);
        (void)hipFree(dW2);
        (void)hipFree(dWx);
        (void)hipFree(dW2x);
        (void)hipFree(dy);
        (void)hipFree(dy2);
        (void)hipFree(dyr);
        (void)hipFree(dy2r);
        (void)hipFree(dids);
    }
    qmatvec_set_expert_reads_shared(1);
    (void)hipFree(qmem);
    printf("%d of %d cases bit-identical\n%s\n", cases - fails, cases, fails == 0 ? "PASS" : "FAIL");
    return fails == 0 ? 0 : 1;
}
