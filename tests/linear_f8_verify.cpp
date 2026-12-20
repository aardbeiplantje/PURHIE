// The FP8 linear on the matrix units (sddev::linear_f8_mx, sd_gpu.hip qi_linear_f8_wmma) against the scalar kernel (sddev::linear_f8,
// qi_linear_f8) on random E4M3 weights and F32 activations: the shapes of FLUX.2 dev's DiT, the token and output tails, the three
// bias kinds, and a shape that takes the scalar path (in % 64 != 0). The matrix-unit product rounds the input to BF16, so the check is
// relative to the largest output: the BF16 rounding is about 2^-9 per input, the bound is 1e-2 of the largest output.
// Usage: linear_f8_verify. Needs the device path (the default).

#include "sd_device.h"
#include "hip_check.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <hip/hip_runtime.h>
#include <random>
#include <vector>

namespace {

uint16_t f2bf_host(float f) {  // round to nearest, ties to even (finite inputs)
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFF + ((u >> 16) & 1);
    return (uint16_t)(u >> 16);
}

/* a valid E4M3 byte (not the NaN codes 0x7F and 0xFF): a random sign, exponent 0 to 14, mantissa 0 to 7 */
uint8_t random_e4m3(std::mt19937& rng) {
    const uint32_t s = rng() & 1u, e = rng() % 15u, m = rng() & 7u;
    return (uint8_t)((s << 7) | (e << 3) | m);
}

}  // namespace

int main() {
    if (!sddev::enabled()) {
        std::printf("[FAIL] the device path is off\n");
        return 1;
    }
    struct Case {
        const char* name;
        int T, in, out, bias_kind, woff;  /* woff: the weights' byte offset from a 16-byte boundary (checkpoints have 4-byte offsets) */
    };
    const Case cases[] = {
        {"small, one tile", 128, 64, 128, 0, 0},
        {"token and output tails, F32 bias", 200, 6144, 384, 3, 0},
        {"BF16 bias", 130, 256, 200, 2, 0},
        {"E4M3 bias", 128, 512, 256, 1, 0},
        {"weights 4 bytes off the grid", 130, 6144, 256, 0, 4},
        {"weights 12 bytes off the grid", 128, 512, 128, 3, 12},
        {"dev MLP up (T 768)", 768, 6144, 36864, 0, 0},
        {"dev MLP down (T 768)", 768, 18432, 6144, 0, 0},
        {"in % 64 != 0: the scalar path", 64, 48, 128, 0, 0},
    };
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    int rc = 0;
    for (const Case& c : cases) {
        const size_t nw = (size_t)c.out * c.in, nx = (size_t)c.T * c.in, ny = (size_t)c.T * c.out;
        std::vector<uint8_t> hw(nw);
        for (auto& v : hw) v = random_e4m3(rng);
        std::vector<float> hx(nx), hb(c.out);
        for (auto& v : hx) v = u(rng);
        std::vector<uint16_t> hb16(c.out);
        std::vector<uint8_t> hb8(c.out);
        for (int o = 0; o < c.out; ++o) {
            hb[o] = 0.5f * u(rng);
            hb16[o] = f2bf_host(hb[o]);
            hb8[o] = random_e4m3(rng);
        }
        void *wbase, *dw;
        float *dx, *dy_ref, *dy_mx, *dbias;
        HIP_CHECK(hipMalloc(&wbase, nw + 16));
        dw = static_cast<char*>(wbase) + c.woff;
        HIP_CHECK(hipMalloc(&dx, 4 * nx));
        HIP_CHECK(hipMalloc(&dy_ref, 4 * ny));
        HIP_CHECK(hipMalloc(&dy_mx, 4 * ny));
        HIP_CHECK(hipMalloc(&dbias, 4 * (size_t)c.out));
        HIP_CHECK(hipMemcpy(dw, hw.data(), nw, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dx, hx.data(), 4 * nx, hipMemcpyHostToDevice));
        const void* bias = nullptr;
        if (c.bias_kind == 3) {
            HIP_CHECK(hipMemcpy(dbias, hb.data(), 4 * (size_t)c.out, hipMemcpyHostToDevice));
            bias = dbias;
        } else if (c.bias_kind == 2) {
            HIP_CHECK(hipMemcpy(dbias, hb16.data(), 2 * (size_t)c.out, hipMemcpyHostToDevice));
            bias = dbias;
        } else if (c.bias_kind == 1) {
            HIP_CHECK(hipMemcpy(dbias, hb8.data(), (size_t)c.out, hipMemcpyHostToDevice));
            bias = dbias;
        }
        const float wscale = 0.0123f;
        sddev::linear_f8(dx, c.T, static_cast<const uint8_t*>(dw), wscale, c.in, c.out, bias, c.bias_kind, dy_ref);
        sddev::linear_f8_mx(dx, c.T, static_cast<const uint8_t*>(dw), wscale, c.in, c.out, bias, c.bias_kind, dy_mx);
        std::vector<float> yr(ny), ym(ny);
        HIP_CHECK(hipMemcpy(yr.data(), dy_ref, 4 * ny, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(ym.data(), dy_mx, 4 * ny, hipMemcpyDeviceToHost));
        double maxerr = 0, maxref = 0, sq = 0;
        size_t nonfinite = 0;
        for (size_t i = 0; i < ny; ++i) {
            if (!std::isfinite(ym[i])) ++nonfinite;
            const double d = (double)ym[i] - (double)yr[i];
            maxerr = std::fmax(maxerr, std::fabs(d));
            maxref = std::fmax(maxref, std::fabs((double)yr[i]));
            sq += d * d;
        }
        const double rel = maxerr / maxref, rms = std::sqrt(sq / (double)ny) / maxref;
        const bool ok = nonfinite == 0 && rel <= 1e-2;
        std::printf("%-36s T %4d in %5d out %5d  max err %.2e of max %.2e (rel %.2e, rms %.2e)  %s\n", c.name, c.T, c.in, c.out, maxerr,
                    maxref, rel, rms, ok ? "ok" : "FAIL");
        if (!ok) rc = 1;
        HIP_WARN(hipFree(wbase));
        HIP_WARN(hipFree(dx));
        HIP_WARN(hipFree(dy_ref));
        HIP_WARN(hipFree(dy_mx));
        HIP_WARN(hipFree(dbias));
    }
    std::printf(rc == 0 ? "[PASS] linear_f8_mx against linear_f8\n" : "[FAIL] linear_f8_mx against linear_f8\n");
    return rc;
}
