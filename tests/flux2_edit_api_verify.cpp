// FLUX.2 klein's image edit through the C API (flux2_api.h) against diffusers' Flux2KleinPipeline with the same reference picture and
// prompt (tools/flux2_edit_oracle.py: the text is text-b's, the noise the seed's, four steps). Three checks: the default size of the
// reference (f2_edit_size against the oracle's), the whole edit (f2_generate_edit_steps: the 8-bit image against the oracle's image,
// quantised the same way; the RMS difference in levels), and the same edit in pieces (f2_job_begin_edit with f2_job_part at a few
// milliseconds a turn, the reference's encoder among them): its bytes must equal the whole edit's.
// Usage: flux2_edit_api_verify [REF] [TOKENIZER] [DIT] [VAE] [TE]
//   REF        the oracle's directory (ref.png, image.f32, meta.txt; default /data/flux2-edit-ref/a)
//   TOKENIZER  the klein tokenizer's vocab.txt and merges.txt (default /data/flux2-klein-4b/tokenizer)
// Run from build/co (the kernels), as the other device checks.
#include "flux2_api.h"
#include "image.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

template <typename T>
static bool read_all(const std::string& path, std::vector<T>& v) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    const size_t bytes = (size_t)f.tellg();
    f.seekg(0, std::ios::beg);
    v.resize(bytes / sizeof(T));
    return (bool)f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(v.size() * sizeof(T)));
}

static std::vector<std::string> lines(const std::string& path) {
    std::vector<std::string> out;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        out.push_back(line);
    }
    return out;
}

int main(int argc, char** argv) {
    const std::string ref = argc > 1 ? argv[1] : "/data/flux2-edit-ref/a";
    const std::string tok = argc > 2 ? argv[2] : "/data/flux2-klein-4b/tokenizer";
    const std::string dit = argc > 3 ? argv[3] : "/data/flux2-klein-4b/transformer.safetensors";
    const std::string vae = argc > 4 ? argv[4] : "/comfyui/vae/flux2-vae.safetensors";
    const std::string te = argc > 5 ? argv[5] : "/comfyui/text_encoders/qwen_3_4b.safetensors";
    const char* prompt = "a red lego minifigure holding a sign that says HELLO";  /* text-b's */
    int fails = 0;

    /* the reference and the oracle's sizes */
    std::vector<unsigned char> png;
    {
        std::ifstream f(ref + "/ref.png", std::ios::binary);
        if (!f) {
            printf("[FAIL] %s/ref.png\n", ref.c_str());
            return 1;
        }
        png.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    unsigned char* ref_rgb = nullptr;
    int rw = 0, rh = 0;
    if (image_decode_rgb(png.data(), png.size(), &ref_rgb, &rw, &rh) != 0) {
        printf("[FAIL] the reference PNG does not decode\n");
        return 1;
    }
    std::vector<float> want;  /* the oracle's image [3][H][W] in [-1, 1] */
    int ph = 0, pw = 0;
    {
        std::ifstream meta(ref + "/meta.txt");
        std::string line;
        while (std::getline(meta, line)) {
            int v = 0;
            char key[32] = {0};
            if (sscanf(line.c_str(), "%31s %d", key, &v) == 2) {
                if (!strcmp(key, "ph")) ph = v;  /* the output size (the reference's, floored to 16) */
                if (!strcmp(key, "pw")) pw = v;
            }
        }
    }
    if (!read_all(ref + "/image.f32", want) || ph < 16 || want.size() != (size_t)3 * ph * pw) {
        printf("[FAIL] the oracle's image in %s\n", ref.c_str());
        return 1;
    }

    /* the default size: the reference's, as the pipeline works at it */
    int dh = 0, dw = 0;
    if (f2_edit_size(rh, rw, &dh, &dw) != 0 || dh != ph || dw != pw) {
        printf("[FAIL] f2_edit_size of %dx%d: %dx%d, the oracle's %dx%d\n", rw, rh, dw, dh, pw, ph);
        ++fails;
    } else {
        printf("[PASS] f2_edit_size: the %dx%d picture works at %dx%d\n", rw, rh, dw, dh);
    }

    std::vector<std::string> vocab_s = lines(tok + "/vocab.txt"), merges_s = lines(tok + "/merges.txt");
    std::vector<const char*> vocab, merges;
    for (const auto& s : vocab_s) vocab.push_back(s.c_str());
    for (const auto& s : merges_s) merges.push_back(s.c_str());
    f2_text_t* text = f2_text_open(te.c_str());
    if (!text) {
        printf("[FAIL] f2_text_open: %s\n", f2_last_error());
        return 1;
    }
    f2_pipe_t* p = f2_open(dit.c_str(), vae.c_str(), text, vocab.data(), vocab.size(), merges.data(), merges.size(), 0);
    if (!p) {
        printf("[FAIL] f2_open: %s\n", f2_last_error());
        return 1;
    }

    const int steps = 4;
    const unsigned long long seed = 0;
    std::vector<unsigned char> rgb((size_t)ph * pw * 3), rgb2((size_t)ph * pw * 3);
    {
        const auto t0 = std::chrono::steady_clock::now();
        if (f2_generate_edit_steps(p, prompt, ref_rgb, rh, rw, ph, pw, steps, seed, rgb.data()) != 0) {
            printf("[FAIL] f2_generate_edit_steps: %s\n", f2_last_error());
            ++fails;
        } else {
            const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            /* the oracle's image quantised as to_rgb does it: (v + 1) * 127.5, rounded and clamped */
            double sq = 0;
            for (int y = 0; y < ph; ++y)
                for (int x = 0; x < pw; ++x)
                    for (int c = 0; c < 3; ++c) {
                        long q = std::lround((want[((size_t)c * ph + y) * pw + x] + 1.0f) * 127.5f);
                        q = q < 0 ? 0 : q > 255 ? 255 : q;
                        const double d = (double)rgb[((size_t)y * pw + x) * 3 + c] - (double)q;
                        sq += d * d;
                    }
            const double rms = std::sqrt(sq / ((double)ph * pw * 3));
            const bool ok = rms <= 10.0;  /* the sampler's floor for four steps (flux2_api_verify: RMS 10 levels) */
            printf("[%s] the edit (%d steps, %dx%d): RMS %.2f levels against the oracle (bar 10), %.1f s\n", ok ? "PASS" : "FAIL", steps, pw,
                   ph, rms, secs);
            fails += !ok;
        }
    }
    {  /* the same edit in pieces: each turn a few milliseconds, the reference's encoder first */
        f2_job_t* job = f2_job_begin_edit(p, prompt, ref_rgb, rh, rw, ph, pw, steps, seed, nullptr);
        if (!job) {
            printf("[FAIL] f2_job_begin_edit: %s\n", f2_last_error());
            ++fails;
        } else {
            int turns = 0, r = 0;
            while ((r = f2_job_part(job, 5.0)) == 0 && turns < 100000) ++turns;
            if (r != 1 || f2_job_finish(job, rgb2.data()) != 0) {
                printf("[FAIL] the edit in pieces: %s\n", f2_last_error());
                ++fails;
            } else {
                const bool same = rgb == rgb2;
                printf("[%s] the edit in pieces (%d turns) gives the whole edit's bytes\n", same ? "PASS" : "FAIL", turns);
                fails += !same;
            }
            f2_job_free(job);
        }
    }
    f2_close(p);
    f2_text_close(text);
    image_free(ref_rgb);
    printf("%s: %d failed\n", fails ? "FAILED" : "ALL PASS", fails);
    return fails ? 1 : 0;
}
