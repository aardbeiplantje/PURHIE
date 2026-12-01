/* Alpamayo 2 Super's backbone layer 0 and the final norm on the device against the reference (tools/alpamayo2/lm_layer_ref.py: transformers'
 * Qwen3-VL text model with that layer, on a seeded input of T tokens at positions 0..T-1). Run from build/co:
 *   alpamayo_lm_verify REF_DIR LAYER0_SAFETENSORS SHARD14_SAFETENSORS
 * LAYER0: the file of layer 0's eleven tensors (lm_layer_ref.py's input); SHARD14: the checkpoint's shard 14 (the final norm). */
#include "alpamayo_lm.h"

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

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: alpamayo_lm_verify REF_DIR LAYER0_SAFETENSORS SHARD14_SAFETENSORS\n");
        return 2;
    }
    const std::string ref = argv[1];
    int T = 0, D = 0;
    {
        std::ifstream m(ref + "/meta.txt");
        std::string a, c;
        if (!(m >> a >> T >> c >> D) || a != "T" || D != 5120) {
            fprintf(stderr, "%s/meta.txt: not the layer reference\n", ref.c_str());
            return 2;
        }
    }
    std::vector<float> x, y;
    if (!read_f32(ref + "/x.f32", x) || !read_f32(ref + "/y.f32", y) || x.size() != (size_t)T * D || y.size() != (size_t)T * D) {
        fprintf(stderr, "%s: the reference files are missing or of the wrong sizes\n", ref.c_str());
        return 2;
    }
    zimage::SafeTensors l0(argv[2]), s14(argv[3]);
    if (!l0.ok() || !s14.ok()) {
        fprintf(stderr, "shards: %s %s\n", l0.error().c_str(), s14.error().c_str());
        return 2;
    }
    if (!l0.register_device() || !s14.register_device()) {
        fprintf(stderr, "the files do not register for the device\n");
        return 2;
    }
    alpamayo::Backbone bb;
    if (!bb.load({&l0, &s14}, 1)) return 1;
    std::vector<float> out((size_t)T * D);
    if (!bb.prefill(x.data(), T, out.data())) return 1;

    double err = 0, scale = 0;
    for (size_t i = 0; i < out.size(); ++i) {
        err = std::fmax(err, std::fabs((double)out[i] - (double)y[i]));
        scale = std::fmax(scale, std::fabs((double)y[i]));
    }
    const double tol = 2e-2;
    const bool ok = err <= tol * scale;
    printf("layer 0 + final norm, %d tokens: max abs diff %.3e, reference max %.3e, relative %.2e %s\n", T, err, scale, err / scale,
           ok ? "ok" : "FAIL");
    printf("%s\n", ok ? "PASS (0 failing checks)" : "FAIL (1 failing checks)");
    return ok ? 0 : 1;
}
