// FLUX.2 dev's LoRA delta on the engine (flux2::lora_delta: y += (x A^T) B^T on the device) against a float64 product of the same
// values: x and the intermediate rounded to BF16 as the device's products do (round to nearest even), A and B the file's BF16 bits.
// Two modules of the Turbo LoRA: the double block's to_q (in 6144, out 6144) and the single block's linear2 (in D + MLP). Checked with
// random x and a non-zero y (the delta adds to it). Criterion: the RMS error of the delta below 1e-3 of the delta's RMS.
// Usage: flux2_lora_delta_verify [LORA]   (default /comfyui/loras/Flux_2-Turbo-LoRA_comfyui.safetensors)
// Run from build/co (the kernels), as the other device checks.
#include "flux2_lora.h"
#include "sd_device.h"
#include "zimage_dit.h"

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

float round_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

bool check(const std::string& module, const zimage::SafeTensors& lora, int T, std::mt19937& rng) {
    const uint16_t *A = nullptr, *B = nullptr;
    std::vector<size_t> sa, sb;
    if (!lora.bf16_in_place(module + ".lora_A.weight", A, sa) || !lora.bf16_in_place(module + ".lora_B.weight", B, sb) ||
        sa.size() != 2 || sb.size() != 2 || sa[0] != sb[1]) {
        printf("%s: the tensors are missing or not BF16 2-D\n", module.c_str());
        return false;
    }
    const int r = (int)sa[0], in = (int)sa[1], rows = (int)sb[0];
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t)T * in), y0((size_t)T * rows);
    for (float& v : x) v = nd(rng);
    for (float& v : y0) v = nd(rng);

    float* dx = static_cast<float*>(sddev::alloc(sizeof(float) * x.size(), false));
    float* dy = static_cast<float*>(sddev::alloc(sizeof(float) * y0.size(), false));
    float* ta = static_cast<float*>(sddev::alloc(sizeof(float) * (size_t)T * r, true));
    float* tb = static_cast<float*>(sddev::alloc(sizeof(float) * (size_t)T * rows, true));
    float* zeros = static_cast<float*>(sddev::alloc(sizeof(float) * (size_t)(rows > r ? rows : r), true));
    std::memcpy(dx, x.data(), sizeof(float) * x.size());
    std::memcpy(dy, y0.data(), sizeof(float) * y0.size());

    flux2::LoraAdapter a;
    a.A = A;
    a.B = B;
    a.r = r;
    a.rows = rows;
    flux2::lora_delta(dx, T, in, a, zeros, ta, tb, dy);

    /* the reference: x and tA rounded to BF16, the products in float64 */
    std::vector<float> xb(x.size());
    for (size_t i = 0; i < x.size(); ++i) xb[i] = round_bf16(x[i]);
    std::vector<float> ta_ref((size_t)T * r);
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < r; ++i) {
            double s = 0.0;
            for (int k = 0; k < in; ++k) s += (double)xb[(size_t)t * in + k] * (double)bf16_to_float(A[(size_t)i * in + k]);
            ta_ref[(size_t)t * r + i] = round_bf16((float)s);
        }
    double sq_err = 0.0, sq_delta = 0.0;
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < rows; ++j) {
            double s = 0.0;
            for (int i = 0; i < r; ++i) s += (double)ta_ref[(size_t)t * r + i] * (double)bf16_to_float(B[(size_t)j * r + i]);
            const double delta_ref = s;
            const double delta_got = (double)dy[(size_t)t * rows + j] - (double)y0[(size_t)t * rows + j];
            const double e = delta_got - delta_ref;
            sq_err += e * e;
            sq_delta += delta_ref * delta_ref;
        }
    const double rel = std::sqrt(sq_err / sq_delta);
    const bool ok = rel < 1e-3;
    printf("%s: in %d, out %d, rank %d, %d tokens: the delta's relative RMS error %.3g %s\n", module.c_str(), in, rows, r, T, rel,
           ok ? "OK" : "FAIL");
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string path = argc > 1 ? argv[1] : "/comfyui/loras/Flux_2-Turbo-LoRA_comfyui.safetensors";
    if (!sddev::enabled()) { fprintf(stderr, "no device\n"); return 2; }
    zimage::SafeTensors lora(path);
    if (!lora.ok()) { fprintf(stderr, "cannot map %s: %s\n", path.c_str(), lora.error().c_str()); return 2; }
    if (!lora.register_device()) { fprintf(stderr, "cannot register the LoRA: %s\n", lora.error().c_str()); return 2; }
    std::mt19937 rng(7);
    bool ok = true;
    ok &= check("transformer.transformer_blocks.0.attn.to_q", lora, 64, rng);
    ok &= check("diffusion_model.single_blocks.0.linear2", lora, 64, rng);
    printf(ok ? "OK\n" : "FAIL\n");
    return ok ? 0 : 1;
}
