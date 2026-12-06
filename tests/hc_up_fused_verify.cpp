// hc_up_fused_verify -- the fused hyper-connection up projection (qmatvec_launch_q8_lr) against the unfused path it
// replaces: gpu_hc_lowrank (SiLU, quantized to Q8_0 in the same pass) and qmatvec_launch_q8 after it. The qwen4exp
// mixers' up matrices are Q8_0 with K = 320 (the rank) and N = 8192 (HC x the embedding). The fused and unfused results
// must match bit for bit; a float reference checks the magnitude (the Q8_0 input's rounding is about 0.3 % of each term).
//
//   INFERENCE_KERNEL_DIR=build/co hc_up_fused_verify
//
// Exit 0 when every trial passes.

#include "gpu_ops.h"
#include "qmatvec.h"
#include "quant_types.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cmath>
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

// The rank R, the rows N = HC x the embedding (2048) of the model's up matrix
static const int R = 320, N = 8192, HC = 4, KMAX = 512;
static const int ROW_R = R / 32 * 34;  // Q8_0 row bytes: 34 per 32 values

// N rows of Q8_0 blocks for R values (random scales and int8 values); ref gets the dense values they decode to
static std::vector<uint8_t> q8_0_rows(std::mt19937& rng, std::vector<float>& ref) {
    std::uniform_int_distribution<int> qd(-127, 127);
    std::uniform_real_distribution<float> sd(0.005f, 0.05f);
    std::vector<uint8_t> out((size_t)N * ROW_R, 0);
    ref.assign((size_t)N * R, 0.0f);
    for (int r = 0; r < N; ++r)
        for (int b = 0; b < R / 32; ++b) {
            uint8_t* blk = out.data() + (size_t)r * ROW_R + (size_t)b * 34;
            const __half h = __float2half(sd(rng));
            const float d = __half2float(h);
            memcpy(blk, &h, 2);
            for (int k = 0; k < 32; ++k) {
                const int q = qd(rng);
                blk[2 + k] = (uint8_t)(int8_t)q;
                ref[(size_t)r * R + b * 32 + k] = d * (float)q;
            }
        }
    return out;
}

static bool same_bits(const std::vector<float>& a, const std::vector<float>& b, int& differ) {
    differ = 0;
    for (size_t i = 0; i < a.size(); ++i)
        if (memcmp(&a[i], &b[i], sizeof(float)) != 0) ++differ;
    return differ == 0;
}

int main() {
    if (qmatvec_init("matvec_q.co") != 0 || gpu_ops_init("gpu_ops.co") != 0) {
        fprintf(stderr, "cannot load matvec_q.co / gpu_ops.co (set INFERENCE_KERNEL_DIR)\n");
        return 2;
    }
    qmatvec_q8 q;
    void* qmem = nullptr;
    CK(hipMalloc(&qmem, qmatvec_q8_bytes(KMAX)));
    qmatvec_q8_bind(&q, qmem, KMAX);

    uint8_t* dW = nullptr;
    float *dlo = nullptr, *dhlo = nullptr, *dyf = nullptr, *dyu = nullptr;
    CK(hipMalloc(&dW, (size_t)N * ROW_R));
    CK(hipMalloc(&dlo, R * sizeof(float)));
    CK(hipMalloc(&dhlo, R * sizeof(float)));
    CK(hipMalloc(&dyf, N * sizeof(float)));
    CK(hipMalloc(&dyu, N * sizeof(float)));

    int fails = 0;
    for (int trial = 0; trial < 4; ++trial) {
        std::mt19937 rng(1000 + trial);
        std::uniform_real_distribution<float> xd(-3.0f, 3.0f);
        std::vector<float> ref;
        const std::vector<uint8_t> w = q8_0_rows(rng, ref);
        std::vector<float> lo(R);
        for (int i = 0; i < R; ++i) lo[i] = i % 97 == 0 ? 0.0f : xd(rng);  // some exact zeros

        CK(hipMemcpy(dW, w.data(), w.size(), hipMemcpyHostToDevice));
        CK(hipMemcpy(dlo, lo.data(), R * sizeof(float), hipMemcpyHostToDevice));
        CK(hipMemset(dyf, 0, N * sizeof(float)));

        // fused: SiLU, quantize and the matvec in one launch
        CK(qmatvec_launch_q8_lr(QT_Q8_0, dW, ROW_R, dlo, R, R, 1.0f / (float)HC, dyf, N, 0));
        // unfused: hc_lowrank writes the quantized input, the matvec reads it
        CK(gpu_hc_lowrank(dlo, dhlo, R, R, 1, HC, &q, 0));
        CK(qmatvec_launch_q8(QT_Q8_0, dW, ROW_R, &q, dyu, N, R, 0));
        CK(hipDeviceSynchronize());

        std::vector<float> yf(N), yu(N);
        CK(hipMemcpy(yf.data(), dyf, N * sizeof(float), hipMemcpyDeviceToHost));
        CK(hipMemcpy(yu.data(), dyu, N * sizeof(float), hipMemcpyDeviceToHost));

        int differ = 0;
        const bool fused_ok = same_bits(yf, yu, differ);

        // float reference: x = SiLU(lo / HC) in float, y = W x in double
        std::vector<double> x(R);
        for (int i = 0; i < R; ++i) {
            const double a = (double)lo[i] / HC;
            x[i] = a / (1.0 + std::exp(-a));
        }
        double ymax = 0.0, err = 0.0;
        for (int r = 0; r < N; ++r) {
            double y = 0.0;
            for (int k = 0; k < R; ++k) y += (double)ref[(size_t)r * R + k] * x[k];
            ymax = std::fmax(ymax, std::fabs(y));
            err = std::fmax(err, std::fabs((double)yf[r] - y));
        }
        const bool ref_ok = err <= 0.02 * ymax;
        const bool ok = fused_ok && ref_ok;
        fails += ok ? 0 : 1;
        printf("trial %d: fused vs unfused %s (%d of %d rows differ); float reference max error %.3g of %.3g (%s)\n",
               trial, fused_ok ? "bit-identical" : "DIFFER", differ, N, err, ymax, ref_ok ? "ok" : "TOO LARGE");
    }

    (void)hipFree(dW);
    (void)hipFree(dlo);
    (void)hipFree(dhlo);
    (void)hipFree(dyf);
    (void)hipFree(dyu);
    (void)hipFree(qmem);
    printf("%s\n", fails == 0 ? "PASS" : "FAIL");
    return fails == 0 ? 0 : 1;
}
