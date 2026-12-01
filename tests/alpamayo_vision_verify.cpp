/* Alpamayo 2 Super's Qwen3-VL vision tower on the device against the reference (tools/alpamayo2/vision_ref.py: transformers' vision model
 * with the checkpoint's vlm.model.visual.* tensors on a seeded grid of patches): the merged tokens (the backbone's image tokens, width
 * 5120) and the deepstack features after blocks 8, 16 and 24. Run from build/co:
 *   alpamayo_vision_verify REF_DIR VISION_SAFETENSORS
 * REF_DIR: vision_ref.py's output (raw FP32, meta.txt); VISION_SAFETENSORS: the checkpoint's vlm.model.visual.* tensors. */
#include "qwenimage21_vision.h"

#include <cmath>
#include <cstdio>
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
        fprintf(stderr, "usage: alpamayo_vision_verify REF_DIR VISION_SAFETENSORS\n");
        return 2;
    }
    const std::string ref = argv[1];
    int N = 0, M = 0, GH = 0, GW = 0, D = 0;
    {
        std::ifstream m(ref + "/meta.txt");
        std::string a, b, c, d2, e;
        if (!(m >> a >> N >> b >> M >> c >> GH >> d2 >> GW >> e >> D) || D != 5120) {
            fprintf(stderr, "%s/meta.txt: not the vision reference\n", ref.c_str());
            return 2;
        }
    }
    std::vector<float> pixels, merged_ref, ds_ref;
    if (!read_f32(ref + "/pixels.f32", pixels) || !read_f32(ref + "/merged.f32", merged_ref) || !read_f32(ref + "/deepstack.f32", ds_ref) ||
        pixels.size() != (size_t)N * 1536 || merged_ref.size() != (size_t)M * D || ds_ref.size() != (size_t)3 * M * D) {
        fprintf(stderr, "%s: the reference files are missing or of the wrong sizes\n", ref.c_str());
        return 2;
    }
    zimage::SafeTensors st(argv[2]);
    if (!st.ok()) {
        fprintf(stderr, "%s: %s\n", argv[2], st.error().c_str());
        return 2;
    }
    if (!st.register_device()) {
        fprintf(stderr, "the vision tensors do not register for the device\n");
        return 2;
    }

    std::vector<float> merged((size_t)M * D), ds((size_t)3 * M * D);
    if (!qwenimage21::dev_vision_encode_as(st, "vlm.model.visual.", D, pixels.data(), GH, GW, merged.data(), ds.data())) return 1;

    const double tol = 2e-2;  /* relative to the reference's largest value (the device's BF16 linears) */
    int fails = 0;
    {
        double err, scale;
        compare(merged.data(), merged_ref.data(), merged.size(), err, scale);
        const bool ok = err <= tol * scale;
        printf("merged tokens [%d][%d]: max abs diff %.3e, reference max %.3e, relative %.2e %s\n", M, D, err, scale, err / scale,
               ok ? "ok" : "FAIL");
        fails += !ok;
    }
    for (int i = 0; i < 3; ++i) {
        double err, scale;
        const size_t off = (size_t)i * M * D;
        compare(ds.data() + off, ds_ref.data() + off, (size_t)M * D, err, scale);
        const bool ok = err <= tol * scale;
        printf("deepstack %d: max abs diff %.3e, reference max %.3e, relative %.2e %s\n", i, err, scale, err / scale, ok ? "ok" : "FAIL");
        fails += !ok;
    }
    printf("%s (%d failing checks)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
