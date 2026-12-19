/* The Gemma 4 vision tower's host reference (src/gemma4_vision.cpp) against transformers' stages (tools/gemma4_vision_ref.py).
 *
 *   gemma4_vision_verify CHECKPOINT_DIR DUMP_DIR
 *
 * DUMP_DIR holds the reference's files: manifest.txt (name, rank, shape) and each stage as raw float32. The processor's
 * pixel_values and pixel_position_ids are the inputs; every stage the encoder emits is compared with its file: the largest
 * absolute difference and the relative L2 error. Passes when every stage's relative L2 is below 1e-3 (float32 on both
 * sides; the summation orders differ). Exit 0 on pass. */
#include "gemma4_vision.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

struct Ref {
    std::string dir;
    std::map<std::string, std::vector<int64_t>> shapes;
    int failures = 0;
    int stages = 0;
};

std::vector<float> read_f32(const std::string& path, size_t n) {
    std::vector<float> v(n);
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return {};
    size_t got = std::fread(v.data(), sizeof(float), n, f);
    std::fclose(f);
    if (got != n) return {};
    return v;
}

void check(const char* name, const float* data, int64_t rows, int64_t cols, void* ud) {
    Ref* r = (Ref*)ud;
    auto it = r->shapes.find(name);
    if (it == r->shapes.end()) {
        std::printf("%-14s no reference\n", name);
        r->failures++;
        return;
    }
    const auto& s = it->second;
    if (s.size() != 2 || s[0] != rows || s[1] != cols) {
        std::printf("%-14s shape %lld x %lld, the reference %lld x %lld\n", name, (long long)rows, (long long)cols,
                    (long long)s[0], (long long)s[1]);
        r->failures++;
        return;
    }
    size_t n = (size_t)(rows * cols);
    std::vector<float> ref = read_f32(r->dir + "/" + name + ".f32", n);
    if (ref.empty()) {
        std::printf("%-14s cannot read the reference file\n", name);
        r->failures++;
        return;
    }
    double num = 0, den = 0, maxabs = 0;
    for (size_t i = 0; i < n; i++) {
        double d = (double)data[i] - (double)ref[i];
        num += d * d;
        den += (double)ref[i] * ref[i];
        if (std::fabs(d) > maxabs) maxabs = std::fabs(d);
    }
    double rel = std::sqrt(num / (den > 0 ? den : 1.0));
    bool ok = rel < 1e-3;
    std::printf("%-14s rows %6lld cols %5lld  max|d| %.3e  rel L2 %.3e  %s\n", name, (long long)rows, (long long)cols, maxabs,
                rel, ok ? "ok" : "FAIL");
    if (!ok) r->failures++;
    r->stages++;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s CHECKPOINT_DIR DUMP_DIR\n", argv[0]);
        return 2;
    }
    Ref r;
    r.dir = argv[2];
    FILE* mf = std::fopen((r.dir + "/manifest.txt").c_str(), "r");
    if (!mf) {
        std::fprintf(stderr, "no manifest in %s\n", r.dir.c_str());
        return 2;
    }
    char line[512];
    while (std::fgets(line, sizeof line, mf)) {
        char name[128];
        int rank = 0;
        if (std::sscanf(line, "%127s %d", name, &rank) != 2) continue;
        std::vector<int64_t> dims;
        const char* p = line + std::strlen(name);
        std::strtoll(p, (char**)&p, 10);  /* the rank, read above */
        for (int i = 0; i < rank; i++) dims.push_back(std::strtoll(p, (char**)&p, 10));
        while (dims.size() > 2 && dims[0] == 1) dims.erase(dims.begin());  /* the batch of 1 */
        r.shapes[name] = dims;
    }
    std::fclose(mf);
    if (!r.shapes.count("pixel_values") || !r.shapes.count("pixel_position_ids") || !r.shapes.count("soft_tokens")) {
        std::fprintf(stderr, "the manifest lacks the inputs or soft_tokens\n");
        return 2;
    }
    const int64_t N = r.shapes["pixel_values"][0];
    const int64_t n_soft = r.shapes["soft_tokens"][0];
    std::vector<float> pix = read_f32(r.dir + "/pixel_values.f32", (size_t)(N * 768));
    std::vector<float> pid = read_f32(r.dir + "/pixel_position_ids.f32", (size_t)(N * 2));
    if (pix.empty() || pid.empty()) {
        std::fprintf(stderr, "cannot read the inputs\n");
        return 2;
    }
    std::vector<int32_t> pos((size_t)(N * 2));
    for (size_t i = 0; i < pos.size(); i++) pos[i] = (int32_t)std::lround(pid[i]);

    gemma4_vision_t* m = g4v_open(argv[1]);
    if (!m) {
        std::fprintf(stderr, "g4v_open: %s\n", g4v_last_error());
        return 2;
    }
    std::printf("tower: hidden %d, layers %d, text hidden %d; %lld patches, %lld soft tokens\n", g4v_hidden(m), g4v_layers(m),
                g4v_text_hidden(m), (long long)N, (long long)n_soft);
    std::vector<float> out((size_t)(n_soft * g4v_text_hidden(m)));
    /* GEMMA4_VERIFY_DEVICE=1: the device path (g4v_encode_device; the mmproj GGUF as the tower's file) */
    const bool device = std::getenv("GEMMA4_VERIFY_DEVICE") != nullptr;
    const int rc = device ? g4v_encode_device(m, pix.data(), pos.data(), (int)N, (int)n_soft, out.data(), check, &r)
                          : g4v_encode(m, pix.data(), pos.data(), (int)N, (int)n_soft, out.data(), check, &r);
    if (rc != 0) {
        std::fprintf(stderr, "%s\n", g4v_last_error());
        g4v_close(m);
        return 1;
    }
    g4v_close(m);
    std::printf("%d stages compared, %d failed\n", r.stages, r.failures);
    return r.failures ? 1 : 0;
}
