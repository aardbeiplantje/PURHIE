/* Alpamayo 2 Super's action expert on the device against the reference (tools/alpamayo2/expert_ref.py, through ref_raw.py): the
 * action input embeddings for t = 0 (emb0), the velocity of each of the 10 Euler steps (v), and the sampled action (x_final), with the
 * same x0, timesteps and synthetic prefix cache. Run from build/co (the kernels): alpamayo_expert_verify REF_RAW_DIR SHARD_DIR
 *   REF_RAW_DIR: ref_raw.py's output; SHARD_DIR: the checkpoint's model-00014/00015-of-00015.safetensors (the expert's tensors).
 * The device path is BF16 (linear_bf16 rounds its activations to BF16); the reference is FP32 on BF16-exact weights. */
#include "alpamayo_expert.h"

#include "sd_device.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

bool read_f32(const std::string& path, std::vector<float>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    const size_t bytes = (size_t)f.tellg();
    f.seekg(0);
    out.resize(bytes / sizeof(float));
    f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)bytes);
    return (bool)f;
}

/* max |a - b| and max |b| (the reference) */
void compare(const float* a, const float* b, size_t n, double& err, double& scale) {
    err = 0;
    scale = 0;
    for (size_t i = 0; i < n; ++i) {
        err = std::fmax(err, std::fabs((double)a[i] - (double)b[i]));
        scale = std::fmax(scale, std::fabs((double)b[i]));
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: alpamayo_expert_verify REF_RAW_DIR SHARD_DIR\n");
        return 2;
    }
    const std::string ref = argv[1], shards = argv[2];
    int P = 0, delta = 0;
    {
        std::ifstream m(ref + "/meta.txt");
        std::string key;
        if (!(m >> key >> P) || key != "P" || P < 1) {
            fprintf(stderr, "%s/meta.txt: no prefix length\n", ref.c_str());
            return 2;
        }
        if ((m >> key) && key == "DELTA") m >> delta;
    }
    std::vector<float> x0, ts, v_ref, x_final, emb0, kp, vp;
    if (!read_f32(ref + "/x0.f32", x0) || !read_f32(ref + "/ts.f32", ts) || !read_f32(ref + "/v.f32", v_ref) ||
        !read_f32(ref + "/x_final.f32", x_final) || !read_f32(ref + "/emb0.f32", emb0) || !read_f32(ref + "/kp.f32", kp) ||
        !read_f32(ref + "/vp.f32", vp)) {
        fprintf(stderr, "%s: a reference file is missing\n", ref.c_str());
        return 2;
    }
    const int steps = (int)ts.size() - 1;
    if (x0.size() != 128 || emb0.size() != 64 * 1536 || v_ref.size() != (size_t)steps * 128 || kp.size() != 64ull * P * 8 * 128) {
        fprintf(stderr, "%s: the reference has the wrong sizes\n", ref.c_str());
        return 2;
    }

    zimage::SafeTensors s14(shards + "/model-00014-of-00015.safetensors"), s15(shards + "/model-00015-of-00015.safetensors");
    if (!s14.ok() || !s15.ok()) {
        fprintf(stderr, "shards: %s %s\n", s14.error().c_str(), s15.error().c_str());
        return 2;
    }
    if (!s14.register_device() || !s15.register_device()) {
        fprintf(stderr, "the shards do not register for the device\n");
        return 2;
    }

    alpamayo::Expert ex;
    if (!ex.load({&s14, &s15}, P, kp.data(), vp.data(), delta)) return 1;

    int fails = 0;
    const double tol = 2e-2;  /* relative to the reference's largest value (BF16 activations) */
    {
        std::vector<float> e(64 * 1536);
        if (!ex.embed(x0.data(), ts[0], e.data())) return 1;
        double err, scale;
        compare(e.data(), emb0.data(), e.size(), err, scale);
        const bool ok = err <= tol * scale;
        printf("embeddings (t = 0): max abs diff %.3e, reference max %.3e, relative %.2e %s\n", err, scale, err / scale,
               ok ? "ok" : "FAIL");
        fails += !ok;
    }

    std::vector<float> x = x0, v(128);
    for (int i = 0; i < steps; ++i) {
        if (!ex.step(x.data(), ts[i], v.data())) return 1;
        double err, scale;
        compare(v.data(), v_ref.data() + (size_t)i * 128, 128, err, scale);
        const bool ok = err <= tol * scale;
        printf("free-running step %2d (t = %.1f, informational): velocity max abs diff %.3e, reference max %.3e, relative %.2e\n", i,
               ts[i], err, scale, err / scale);
        (void)ok;
        const float dt = ts[i + 1] - ts[i];
        for (int j = 0; j < 128; ++j) x[j] += dt * v[j];
    }
    /* the same steps fed with the reference's own actions (x_ref[i+1] = x_ref[i] + dt v_ref[i], FP32): each step's velocity on its
     * own, so a per-step error is not hidden by the sensitivity of the Fourier features (at frequency 100) to the drift of x */
    {
        std::vector<float> xr = x0;
        int bad = 0;
        double worst = 0, secs = 0;
        for (int i = 0; i < steps; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!ex.step(xr.data(), ts[i], v.data())) return 1;
            secs += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            double e2, sc2;
            compare(v.data(), v_ref.data() + (size_t)i * 128, 128, e2, sc2);
            worst = std::fmax(worst, e2 / sc2);
            bad += e2 > tol * sc2;
            const float dt = ts[i + 1] - ts[i];
            for (int j = 0; j < 128; ++j) xr[j] += dt * v_ref[(size_t)i * 128 + j];
        }
        printf("each step on the reference's action: worst relative velocity error %.2e, %d of %d steps over %.0e %s\n", worst, bad,
               steps, tol, bad ? "FAIL" : "ok");
        printf("time per expert step (embedding, 64 layers, output; host and device, synchronised): %.1f ms\n", 1e3 * secs / steps);
        printf("of which attention (the step's 64 calls, synchronised): %.1f ms a step\n", 1e3 * ex.attention_seconds() / (steps + 1));
        /* the attention alone, at the same shapes (64 rows, 16 query heads, 8 KV heads, prefix + 64 keys): its share of a step */
        const int L = P + 64;
        float *qd = static_cast<float*>(sddev::alloc(sizeof(float) * 64 * 16 * 128, false)),
              *kd = static_cast<float*>(sddev::alloc(sizeof(float) * (size_t)L * 8 * 128, false)),
              *vd = static_cast<float*>(sddev::alloc(sizeof(float) * (size_t)L * 8 * 128, false)),
              *od = static_cast<float*>(sddev::alloc(sizeof(float) * 64 * 16 * 128, false));
        for (size_t i = 0; i < 64 * 16 * 128; ++i) qd[i] = 0.01f * (float)(i % 97);
        for (size_t i = 0; i < (size_t)L * 8 * 128; ++i) { kd[i] = 0.01f * (float)(i % 89); vd[i] = 0.02f * (float)(i % 83); }
        sddev::alp_attention(qd, 64, kd, vd, L, 0, false, 16, 8, od);  /* the first call loads and warms up */
        const int reps = 64;
        const auto ta = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) sddev::alp_attention(qd, 64, kd, vd, L, 0, false, 16, 8, od);
        const double attn_ms = 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - ta).count() / reps;
        printf("attention alone (64 rows, %d keys): %.3f ms a call; a step makes 64 of them: %.1f ms of the step\n", L, attn_ms,
               64 * attn_ms);
        sddev::release(qd, sizeof(float) * 64 * 16 * 128); sddev::release(od, sizeof(float) * 64 * 16 * 128);
        sddev::release(kd, sizeof(float) * (size_t)L * 8 * 128); sddev::release(vd, sizeof(float) * (size_t)L * 8 * 128);
        fails += bad != 0;
    }
    double err, scale;
    compare(x.data(), x_final.data(), 128, err, scale);
    const bool ok = err <= tol * scale;
    /* informational: the free-running sampler amplifies any per-step error (the Fourier features of the action at frequency 100 are
     * very sensitive to x: the reference's own FP32 result moves by about 5% of its largest value when its starting noise moves by
     * 1e-4 of the noise's largest value, tools/alpamayo2/expert_ref.py), so the gate is the per-step check above */
    printf("sampled action x_final (informational: the sampler amplifies per-step error): max abs diff %.3e, reference max %.3e, "
           "relative %.2e %s\n", err, scale, err / scale, ok ? "within 2e-2" : "above 2e-2");
    printf("%s (%d failing checks)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
