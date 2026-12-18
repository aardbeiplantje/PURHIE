/* The Gemma 4 image processor on the host (src/gemma4_preprocess.cpp) against the processor (tools/gemma4_preprocess_ref.py).
 *
 *   gemma4_preprocess_verify DUMP_DIR
 *
 * DUMP_DIR holds input.txt ("channels height width"), input.u8 (the picture, uint8 [c][h][w]), pixel_values.f32 and
 * image_position_ids.f32 (the processor's outputs). Reports the largest difference of the pixel values in 8-bit levels
 * (1 level = 1 / 255) and the positions' exact match. Passes when the largest difference is at most 1 level and the
 * positions are equal. Exit 0 on pass. */
#include "gemma4_preprocess.h"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s DUMP_DIR\n", argv[0]);
        return 2;
    }
    std::string dir = argv[1];
    int c = 0, h = 0, w = 0;
    FILE* f = std::fopen((dir + "/input.txt").c_str(), "r");
    if (!f || std::fscanf(f, "%d %d %d", &c, &h, &w) != 3) {
        std::fprintf(stderr, "no input.txt in %s\n", dir.c_str());
        return 2;
    }
    std::fclose(f);
    std::vector<uint8_t> img((size_t)c * h * w);
    f = std::fopen((dir + "/input.u8").c_str(), "rb");
    if (!f || std::fread(img.data(), 1, img.size(), f) != img.size()) {
        std::fprintf(stderr, "cannot read input.u8\n");
        return 2;
    }
    std::fclose(f);

    const int patch = 16, pool = 3, max_soft = 280;
    const int64_t max_patches = (int64_t)max_soft * pool * pool;
    const int pix = 3 * patch * patch;
    std::vector<float> ref_pix((size_t)max_patches * pix), got((size_t)max_patches * pix);
    std::vector<int32_t> ref_pos((size_t)max_patches * 2), got_pos((size_t)max_patches * 2);
    std::vector<float> ref_pos_f((size_t)max_patches * 2);

    f = std::fopen((dir + "/pixel_values.f32").c_str(), "rb");
    if (!f || std::fread(ref_pix.data(), 4, ref_pix.size(), f) != ref_pix.size()) {
        std::fprintf(stderr, "cannot read pixel_values.f32\n");
        return 2;
    }
    std::fclose(f);
    f = std::fopen((dir + "/image_position_ids.f32").c_str(), "rb");
    if (!f || std::fread(ref_pos_f.data(), 4, ref_pos_f.size(), f) != ref_pos_f.size()) {
        std::fprintf(stderr, "cannot read image_position_ids.f32\n");
        return 2;
    }
    std::fclose(f);
    for (size_t i = 0; i < ref_pos.size(); i++) ref_pos[i] = (int32_t)std::lround(ref_pos_f[i]);

    int n_soft = 0;
    if (g4p_preprocess(img.data(), c, h, w, patch, pool, max_soft, got.data(), got_pos.data(), &n_soft) != 0) {
        std::fprintf(stderr, "g4p_preprocess: %s\n", g4p_last_error());
        return 1;
    }

    double maxlev = 0;
    int64_t diff = 0, total = 0;
    for (size_t i = 0; i < ref_pix.size(); i++) {
        double d = std::fabs((double)got[i] - (double)ref_pix[i]) * 255.0;
        if (d > maxlev) maxlev = d;
        if (d > 0.5) diff++;
        total++;
    }
    int64_t pos_bad = 0;
    for (size_t i = 0; i < ref_pos.size(); i++)
        if (got_pos[i] != ref_pos[i]) pos_bad++;
    bool ok = maxlev <= 1.0 + 1e-3 && pos_bad == 0;
    std::printf("soft tokens %d; pixel values: largest difference %.3f levels, %lld of %lld values above half a level; positions: %lld differ\n",
                n_soft, maxlev, (long long)diff, (long long)total, (long long)pos_bad);
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
