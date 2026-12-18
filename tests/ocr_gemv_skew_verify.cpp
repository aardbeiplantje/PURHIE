/* The one-row BF16 product (sddev::linear_bf16_rows, the decode's) on weight rows that start 2 * skew bytes past a 16-byte boundary,
 * for every skew 0 to 7 (the checkpoints' tensors are 8-byte aligned, skew 4; the other skews are read by the same kernel's head and
 * tail), against a float64 product of the same values: y = W x with W the BF16 bits and x the float32 input (the kernel's products are
 * float32 on the input as it is). The layers are the OCR language model's: 2048 inputs with 2048 and 11008 outputs (the attention, the
 * MLP's gate and up), 11008 inputs with 2048 outputs (the MLP's down), and 2048 inputs with 256 outputs (the keys and values). The
 * criterion is the RMS relative error below 1e-5. Usage: ocr_gemv_skew_verify. Run from build/co (the kernels). */
#include "sd_device.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

struct Shape {
    int in, out;
};

/* y[o] = sum_i x[i] W[o][i] in float64, W from the BF16 bits at w (a row of in values, rows in values apart) */
void reference(const std::vector<float>& x, const uint16_t* w, int in, int out, std::vector<double>& y) {
    y.assign((size_t)out, 0.0);
    for (int o = 0; o < out; ++o) {
        double s = 0.0;
        for (int i = 0; i < in; ++i) {
            const uint32_t bits = (uint32_t)w[(size_t)o * in + i] << 16;
            float wf;
            std::memcpy(&wf, &bits, sizeof wf);
            s += (double)x[i] * (double)wf;
        }
        y[o] = s;
    }
}

}  // namespace

int main() {
    if (!sddev::enabled()) {
        std::fprintf(stderr, "no device\n");
        return 1;
    }
    const Shape shapes[] = {{2048, 2048}, {2048, 11008}, {11008, 2048}, {2048, 256}};
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    int failures = 0;
    for (const Shape& sh : shapes) {
        /* the weights in a device buffer, the row start at the chosen skew: a page-aligned base plus skew elements */
        const size_t n = (size_t)sh.in * sh.out;
        const size_t bytes = sizeof(uint16_t) * (n + 16);
        uint16_t* base = static_cast<uint16_t*>(sddev::alloc(bytes, false));
        float* xd = static_cast<float*>(sddev::alloc(sizeof(float) * (size_t)sh.in, false));
        float* yd = static_cast<float*>(sddev::alloc(sizeof(float) * (size_t)sh.out, false));
        std::vector<float> x((size_t)sh.in);
        for (float& v : x) v = unit(rng);
        std::memcpy(xd, x.data(), sizeof(float) * x.size());
        for (int skew = 0; skew < 8; ++skew) {
            uint16_t* W = base + skew;  /* base is page-aligned: W % 16 == 2 * skew */
            for (size_t i = 0; i < n; ++i) {
                const float f = unit(rng);
                uint32_t u;
                std::memcpy(&u, &f, sizeof u);
                W[i] = (uint16_t)(u >> 16);  /* the BF16 bits (truncated: any BF16 value serves the check) */
            }
            std::vector<double> want;
            reference(x, W, sh.in, sh.out, want);
            sddev::linear_bf16_rows(xd, 1, W, sh.in, sh.out, yd);
            double sq_diff = 0.0, sq_ref = 0.0;
            std::vector<float> got((size_t)sh.out);
            std::memcpy(got.data(), yd, sizeof(float) * got.size());
            for (int o = 0; o < sh.out; ++o) {
                const double d = (double)got[o] - want[o];
                sq_diff += d * d;
                sq_ref += want[o] * want[o];
            }
            const double rms = std::sqrt(sq_diff / sq_ref);
            const bool ok = std::isfinite(rms) && rms < 1e-5;
            if (!ok) ++failures;
            std::printf("[%s] in %d out %d, skew %d (W %% 16 = %d): RMS relative %.2e\n", ok ? "PASS" : "FAIL", sh.in, sh.out, skew,
                        (int)(reinterpret_cast<uintptr_t>(W) % 16), rms);
        }
        sddev::release(base, bytes);
        sddev::release(xd, sizeof(float) * (size_t)sh.in);
        sddev::release(yd, sizeof(float) * (size_t)sh.out);
    }
    std::printf("%s\n", failures ? "FAILED" : "ALL PASS");
    return failures ? 1 : 0;
}
