/* Alpamayo 2 Super's backbone layer 0 and the final norm on the device against the reference (tools/alpamayo2/lm_layer_ref.py: transformers'
 * Qwen3-VL text model with that layer, on a seeded input of T tokens at positions 0..T-1). Run from build/co:
 *   alpamayo_lm_verify REF_DIR LAYER0_SAFETENSORS SHARD14_SAFETENSORS
 * LAYER0: the file of layer 0's eleven tensors (lm_layer_ref.py's input); SHARD14: the checkpoint's shard 14 (the final norm). */
#include "alpamayo_lm.h"

#include <algorithm>
#include <array>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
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
    int T = 0, D = 0, ngrids = 0;
    std::vector<int> types;
    std::vector<std::array<int, 3>> grids;
    {
        std::ifstream m(ref + "/meta.txt");
        std::string line;
        std::getline(m, line);
        std::istringstream in(line);
        std::string key;
        while (in >> key) {
            if (key == "T") in >> T;
            else if (key == "D") in >> D;
            else if (key == "GRIDS") in >> ngrids;
            else if (key == "TYPES") {
                for (int i = 0; i < T; ++i) {
                    int v = 0;
                    in >> v;
                    types.push_back(v);
                }
            } else if (key == "GRID") {
                for (int k = 0; k < ngrids; ++k) {
                    std::array<int, 3> g{};
                    in >> g[0] >> g[1] >> g[2];
                    grids.push_back(g);
                }
            }
        }
        if (T < 1 || D != 5120 || (int)types.size() != T) {
            fprintf(stderr, "%s/meta.txt: not the layer reference\n", ref.c_str());
            return 2;
        }
    }
    std::vector<float> x, y, kref, vref;
    std::vector<float> posf;
    if (!read_f32(ref + "/x.f32", x) || !read_f32(ref + "/y.f32", y) || !read_f32(ref + "/k.f32", kref) || !read_f32(ref + "/v.f32", vref) ||
        x.size() != (size_t)T * D || y.size() != (size_t)T * D || kref.size() != (size_t)T * 1024 || vref.size() != (size_t)T * 1024) {
        fprintf(stderr, "%s: the reference files are missing or of the wrong sizes\n", ref.c_str());
        return 2;
    }
    /* the reference's positions (int32 [3][T]) */
    std::vector<int> pos_ref(3 * (size_t)T);
    {
        std::ifstream f(ref + "/pos.i32", std::ios::binary);
        if (!f.read(reinterpret_cast<char*>(pos_ref.data()), (std::streamsize)(pos_ref.size() * sizeof(int)))) {
            fprintf(stderr, "%s/pos.i32: missing\n", ref.c_str());
            return 2;
        }
    }

    /* the engine's positions from the modality types and the grids, against transformers' get_rope_index */
    std::vector<int> pos3[3];
    int delta = 0;
    alpamayo::mrope_positions(types, grids, 2, pos3, delta);
    int pos_bad = 0;
    for (int k = 0; k < 3; ++k)
        for (int t = 0; t < T; ++t) pos_bad += pos3[k][t] != pos_ref[(size_t)k * T + t];
    printf("M-RoPE positions (%d tokens, %d image tokens): %d of %d differ from transformers %s\n", T,
           (int)std::count(types.begin(), types.end(), 1), pos_bad, 3 * T, pos_bad ? "FAIL" : "ok");
    int fails = pos_bad != 0;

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
    std::vector<int> p3flat((size_t)3 * T);
    for (int k = 0; k < 3; ++k)
        for (int t = 0; t < T; ++t) p3flat[(size_t)k * T + t] = pos3[k][t];
    std::vector<float> out((size_t)T * D), kc((size_t)T * 1024), vc((size_t)T * 1024);
    if (!bb.prefill(x.data(), T, out.data(), p3flat.data(), kc.data(), vc.data())) return 1;

    const double tol = 2e-2;
    auto check = [&](const char* what, const std::vector<float>& a, const std::vector<float>& b) {
        double err = 0, scale = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            err = std::fmax(err, std::fabs((double)a[i] - (double)b[i]));
            scale = std::fmax(scale, std::fabs((double)b[i]));
        }
        const bool ok = err <= tol * scale;
        printf("%s: max abs diff %.3e, reference max %.3e, relative %.2e %s\n", what, err, scale, err / scale, ok ? "ok" : "FAIL");
        return (int)!ok;
    };
    fails += check("layer 0 + final norm", out, y);
    fails += check("layer 0 keys (after RoPE and the norm)", kc, kref);
    fails += check("layer 0 values", vc, vref);
    printf("%s (%d failing checks)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
