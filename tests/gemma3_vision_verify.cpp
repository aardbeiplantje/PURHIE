/* The Gemma 3 vision tower on the device (src/gemma3_vision.cpp) against transformers' stages (tools/gemma3_vision_ref.py),
 * and the image processor (g3p_preprocess) against the processor's pixel_values.
 *
 *   gemma3_vision_verify MMPROJ.gguf DUMP_DIR [IMAGE]
 *
 * The tower runs on the reference's pixel_values; every stage it emits is compared with its file (the largest absolute
 * difference and the relative L2 error): a pass is a relative L2 below 1e-3 (float32 on both sides; the summation orders
 * differ). With IMAGE (the picture the dump was made from), the host processor's pixels are compared with pixel_values too:
 * a pass is at most one uint8 level apart (2 / 255 after the normalization) everywhere. Exit 0 on pass. */
#include "gemma3_vision.h"
#include "gemma4_preprocess.h"
#include "image.h"

#include <cerrno>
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
    if (!f) {
        std::fprintf(stderr, "open %s: %s\n", path.c_str(), std::strerror(errno));
        return {};
    }
    size_t got = std::fread(v.data(), sizeof(float), n, f);
    std::fclose(f);
    if (got != n) {
        std::fprintf(stderr, "read %s: %zu of %zu values\n", path.c_str(), got, n);
        return {};
    }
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
        std::printf("%-14s shape %lld x %lld, not the reference's\n", name, (long long)rows, (long long)cols);
        r->failures++;
        return;
    }
    const size_t n = (size_t)(rows * cols);
    std::vector<float> ref = read_f32(r->dir + "/" + name + ".f32", n);
    if (ref.empty()) {
        r->failures++;
        return;
    }
    double num = 0, den = 0, maxabs = 0;
    for (size_t i = 0; i < n; i++) {
        const double d = (double)data[i] - (double)ref[i];
        num += d * d;
        den += (double)ref[i] * ref[i];
        maxabs = std::fmax(maxabs, std::fabs(d));
    }
    const double rel = std::sqrt(num / (den > 0 ? den : 1.0));
    const bool ok = rel < 1e-3;
    std::printf("%-14s rows %6lld cols %5lld  max|d| %.3e  rel L2 %.3e  %s\n", name, (long long)rows, (long long)cols, maxabs,
                rel, ok ? "ok" : "FAIL");
    r->failures += !ok;
    r->stages++;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s MMPROJ.gguf DUMP_DIR [IMAGE]\n", argv[0]);
        return 2;
    }
    Ref r;
    r.dir = argv[2];
    FILE* mf = std::fopen((r.dir + "/manifest.txt").c_str(), "r");
    if (!mf) {
        std::fprintf(stderr, "no manifest in %s: %s\n", r.dir.c_str(), std::strerror(errno));
        return 2;
    }
    char line[512];
    while (std::fgets(line, sizeof line, mf)) {
        char name[128];
        int rank = 0;
        if (std::sscanf(line, "%127s %d", name, &rank) != 2) continue;
        const char* p = line + std::strlen(name);
        std::strtoll(p, (char**)&p, 10);
        std::vector<int64_t> dims;
        for (int i = 0; i < rank; i++) dims.push_back(std::strtoll(p, (char**)&p, 10));
        r.shapes[name] = dims;
    }
    std::fclose(mf);
    gemma3_vision_t* m = g3v_open(argv[1]);
    if (!m) {
        std::fprintf(stderr, "g3v_open: %s\n", g3v_last_error());
        return 2;
    }
    const int S = g3v_image_size(m), NS = g3v_n_soft(m), TH = g3v_text_hidden(m);
    const size_t npix = (size_t)3 * S * S;
    std::vector<float> pix = read_f32(r.dir + "/pixel_values.f32", npix);
    if (pix.empty()) return 2;

    if (argc > 3) {  // the processor
        FILE* f = std::fopen(argv[3], "rb");
        if (!f) {
            std::fprintf(stderr, "open %s: %s\n", argv[3], std::strerror(errno));
            return 2;
        }
        std::vector<unsigned char> bytes;
        unsigned char buf[65536];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) bytes.insert(bytes.end(), buf, buf + n);
        const bool bad = std::ferror(f);
        std::fclose(f);
        unsigned char* rgb = nullptr;
        int w = 0, h = 0;
        if (bad || image_decode_rgb(bytes.data(), bytes.size(), &rgb, &w, &h) != 0) {
            std::fprintf(stderr, "cannot read or decode %s\n", argv[3]);
            return 2;
        }
        std::vector<unsigned char> chw((size_t)3 * w * h);
        for (int c = 0; c < 3; c++)
            for (size_t i = 0; i < (size_t)w * h; i++) chw[(size_t)c * w * h + i] = rgb[i * 3 + c];
        image_free(rgb);
        std::vector<float> mine(npix);
        if (g3p_preprocess(chw.data(), 3, h, w, S, mine.data()) != 0) {
            std::fprintf(stderr, "%s\n", g4p_last_error());
            return 2;
        }
        double maxabs = 0;
        size_t off = 0;
        for (size_t i = 0; i < npix; i++) {
            const double d = std::fabs((double)mine[i] - pix[i]);
            if (d > maxabs) maxabs = d;
            if (d > 1e-5) off++;
        }
        const bool ok = maxabs <= 2.0 / 255 + 1e-5;
        std::printf("%-14s %dx%d -> %dx%d  max|d| %.3e  %zu of %zu values differ  %s\n", "pixel_values", w, h, S, S, maxabs,
                    off, npix, ok ? "ok" : "FAIL");
        r.failures += !ok;
        r.stages++;
    }

    std::vector<float> out((size_t)NS * TH);
    if (g3v_encode_device(m, pix.data(), out.data(), check, &r) != 0) {
        std::fprintf(stderr, "%s\n", g3v_last_error());
        g3v_close(m);
        return 1;
    }
    g3v_close(m);
    std::printf("%d stages compared, %d failed\n", r.stages, r.failures);
    return r.failures ? 1 : 0;
}
