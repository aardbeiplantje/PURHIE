// FLUX.2 klein 9B's BF16 linears on the engine (sddev::linear_bf16: the tensor-core GEMM, the F32 activations rounded to BF16 on load)
// against a float64 product of the same values: x rounded to BF16 (round to nearest even), W the checkpoint's BF16 bits, b zero,
// y = x W^T. The layers are the klein 9B's block linears (width 4096, MLP 12288, the single block's linear2 with 16384 inputs), at the
// 8 x 8 check's 90 tokens (26 text + 64 image). The criterion is the RMS relative error below 1e-4: float32 accumulation against float64.
// Usage: flux2_bf16_linear_verify [WEIGHTS] [NAME...]
//   WEIGHTS  the BF16 checkpoint (default /models/FLUX.2-klein-9b/flux-2-klein-9b.safetensors)
//   NAME     the layers (default: single_blocks.0.linear1 single_blocks.0.linear2 double_blocks.0.img_mlp.2 double_blocks.0.img_attn.qkv)
// Run from build/co (the kernels), as the other device checks.
#include "sd_device.h"
#include "zimage_dit.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

float bf16_to_float(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

/* round to nearest, ties to even (the conversion the GPU's BF16 products take) */
float round_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

bool compare(const std::string& what, const std::vector<float>& got, const std::vector<float>& want) {
    double sq_diff = 0.0, sq_ref = 0.0, worst = 0.0, scale = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double d = (double)got[i] - (double)want[i];
        sq_diff += d * d;
        sq_ref += (double)want[i] * (double)want[i];
        worst = std::max(worst, std::fabs(d));
        scale = std::max(scale, std::fabs((double)want[i]));
    }
    const double rms = sq_ref > 0.0 ? std::sqrt(sq_diff / sq_ref) : INFINITY;
    const bool ok = std::isfinite(rms) && rms < 1e-4;
    printf("[%s] %s: max difference %.3g (max value %.3g); RMS relative %.2e\n", ok ? "PASS" : "FAIL", what.c_str(), worst, scale, rms);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string weights = argc > 1 ? argv[1] : "/models/FLUX.2-klein-9b/flux-2-klein-9b.safetensors";
    std::vector<std::string> names;
    for (int i = 2; i < argc; ++i) names.push_back(argv[i]);
    if (names.empty())
        names = {"single_blocks.0.linear1", "single_blocks.0.linear2", "double_blocks.0.img_mlp.2", "double_blocks.0.img_attn.qkv"};

    zimage::SafeTensors st(weights);
    if (!st.ok()) {
        printf("[FAIL] the weights: %s\n", st.error().c_str());
        return 1;
    }
    std::vector<std::string> tensors;
    for (const std::string& name : names) tensors.push_back(name + ".weight");
    if (!st.register_tensors(tensors)) {
        printf("[FAIL] the layers are not registered for the device: %s\n", st.error().c_str());
        return 1;
    }

    const int T = 90;
    std::mt19937 rng(0);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    int fails = 0;
    for (const std::string& name : names) {
        const uint16_t* W = nullptr;
        std::vector<size_t> shape;
        if (!st.bf16_in_place(name + ".weight", W, shape) || shape.size() != 2) {
            printf("[FAIL] %s: not a BF16 matrix in %s\n", name.c_str(), weights.c_str());
            ++fails;
            continue;
        }
        const int out = (int)shape[0], in = (int)shape[1];

        std::vector<float> xr((size_t)T * in);
        for (float& v : xr) v = round_bf16(normal(rng));

        /* the reference: float64 over the BF16 values (the activations rounded above, the weights' bits exact) */
        std::vector<float> want((size_t)T * out);
        for (int t = 0; t < T; ++t) {
            const float* xt = xr.data() + (size_t)t * in;
            for (int o = 0; o < out; ++o) {
                const uint16_t* wo = W + (size_t)o * in;
                double acc = 0.0;
                for (int i = 0; i < in; ++i) acc += (double)xt[i] * (double)bf16_to_float(wo[i]);
                want[(size_t)t * out + o] = (float)acc;
            }
        }

        /* the engine: the activations and the bias in shared memory (device-visible), the weights read in place */
        sddev::Floats X((size_t)T * in), Bias((size_t)out), Y((size_t)T * out);
        std::memcpy(X.data(), xr.data(), xr.size() * sizeof(float));
        std::fill(Bias.data(), Bias.data() + out, 0.0f);
        sddev::linear_bf16(X.data(), T, W, in, out, Bias.data(), Y.data());
        sddev::wait_device();
        const std::vector<float> got(Y.data(), Y.data() + (size_t)T * out);
        fails += !compare(name + " (" + std::to_string(T) + " tokens, in " + std::to_string(in) + ", out " + std::to_string(out) + ")",
                          got, want);
    }

    if (fails) {
        printf("%d FAILED\n", fails);
        return 1;
    }
    printf("ALL PASS\n");
    return 0;
}
