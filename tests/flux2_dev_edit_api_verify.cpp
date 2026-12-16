// FLUX.2 dev's image edit through the C API (flux2_dev_api.h), at a small size: the plumbing of the edit path, not its accuracy. There is
// no dev edit sampler oracle (a full-depth dev reference does not fit a float32 CPU run); the reference's stage check is the transformer's
// (tests/flux2_dit_verify on the dev edit dump) and the VAE encoder is the one klein's edit path checks. Three checks:
//   1. the whole edit (f2dev_generate_edit) runs, and its output has more than one level;
//   2. the same edit in pieces (f2dev_job_begin_edit with f2dev_job_part at a few milliseconds a turn, the reference's encoder among them):
//      its bytes must equal the whole edit's;
//   3. the reference is used: the same edit with a flat grey reference gives different bytes;
//   4. the plain job (f2dev_job_begin, the server's path, with no reference) gives f2dev_generate's bytes for the same seed.
// Usage: flux2_dev_edit_api_verify [REF_PNG] [DIT] [VAE] [TE] [TOKENIZER] [STEPS]
//   REF_PNG    the reference picture (default /data/flux2-edit-ref/a/ref.png)
//   DIT        flux2_dev_fp8mixed.safetensors (default /comfyui/diffusion_models)
//   VAE        flux2-vae.safetensors (default /comfyui/vae)
//   TE         mistral_3_small_flux2_bf16.safetensors (default /comfyui/text_encoders)
//   TOKENIZER  the Mistral-Small-3.1 tokenizer.json (default /models/Mistral-Small-3.1/tokenizer.json)
//   STEPS      the sampler steps (default 2); the output is 256 x 256
// Run from build/co (the kernels), as the other device checks.
#include "flux2_dev_api.h"
#include "image.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    const std::string ref_png = argc > 1 ? argv[1] : "/data/flux2-edit-ref/a/ref.png";
    const std::string dit = argc > 2 ? argv[2] : "/comfyui/diffusion_models/flux2_dev_fp8mixed.safetensors";
    const std::string vae = argc > 3 ? argv[3] : "/comfyui/vae/flux2-vae.safetensors";
    const std::string te = argc > 4 ? argv[4] : "/comfyui/text_encoders/mistral_3_small_flux2_bf16.safetensors";
    const std::string tok = argc > 5 ? argv[5] : "/models/Mistral-Small-3.1/tokenizer.json";
    const int steps = argc > 6 ? atoi(argv[6]) : 2;
    const int height = 256, width = 256;
    const float guidance = 4.0f;
    const unsigned long long seed = 0;
    const char* prompt = "a red lego minifigure holding a sign that says HELLO";
    int fails = 0;

    std::ifstream f(ref_png, std::ios::binary);
    if (!f) {
        printf("[FAIL] %s\n", ref_png.c_str());
        return 1;
    }
    std::vector<unsigned char> png((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    unsigned char* ref_rgb = nullptr;
    int rw = 0, rh = 0;
    if (image_decode_rgb(png.data(), png.size(), &ref_rgb, &rw, &rh) != 0) {
        printf("[FAIL] the reference PNG does not decode\n");
        return 1;
    }
    f2dev_t* dev = f2dev_open(dit.c_str(), vae.c_str(), te.c_str(), tok.c_str());
    if (!dev) {
        printf("[FAIL] f2dev_open: %s\n", f2dev_last_error());
        image_free(ref_rgb);
        return 1;
    }

    const size_t n = (size_t)height * width * 3;
    std::vector<unsigned char> whole(n), pieces(n), grey(n);
    {  /* 1: the whole edit */
        const auto t0 = std::chrono::steady_clock::now();
        if (f2dev_generate_edit(dev, prompt, ref_rgb, rh, rw, height, width, steps, guidance, seed, whole.data()) != 0) {
            printf("[FAIL] f2dev_generate_edit: %s\n", f2dev_last_error());
            ++fails;
        } else {
            const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const auto mm = std::minmax_element(whole.begin(), whole.end());
            const bool ok = *mm.second > *mm.first;
            printf("[%s] the whole edit (%d steps, %dx%d): levels %d..%d, %.1f s\n", ok ? "PASS" : "FAIL", steps, width, height,
                   (int)*mm.first, (int)*mm.second, secs);
            fails += !ok;
        }
    }
    {  /* 2: the same edit in pieces: each turn a few milliseconds, the reference's encoder first */
        f2dev_job_t* job = f2dev_job_begin_edit(dev, prompt, ref_rgb, rh, rw, height, width, steps, guidance, seed, nullptr);
        if (!job) {
            printf("[FAIL] f2dev_job_begin_edit: %s\n", f2dev_last_error());
            ++fails;
        } else {
            int turns = 0, r = 0;
            while ((r = f2dev_job_part(job, 5.0)) == 0 && turns < 100000) ++turns;
            if (r != 1 || f2dev_job_finish(job, pieces.data()) != 0) {
                printf("[FAIL] the edit in pieces: %s\n", f2dev_last_error());
                ++fails;
            } else {
                const bool same = whole == pieces;
                printf("[%s] the edit in pieces (%d turns) gives the whole edit's bytes\n", same ? "PASS" : "FAIL", turns);
                fails += !same;
            }
            f2dev_job_free(job);
        }
    }
    {  /* 3: a flat grey reference in place of the picture: the output must change */
        std::vector<unsigned char> flat((size_t)rh * rw * 3, 128);
        if (f2dev_generate_edit(dev, prompt, flat.data(), rh, rw, height, width, steps, guidance, seed, grey.data()) != 0) {
            printf("[FAIL] the edit with a grey reference: %s\n", f2dev_last_error());
            ++fails;
        } else {
            const bool differs = whole != grey;
            printf("[%s] the reference changes the edit (a grey picture gives other bytes)\n", differs ? "PASS" : "FAIL");
            fails += !differs;
        }
    }
    {  /* 4: the plain job (no reference, the server's path) against the one call with the same seed */
        std::vector<unsigned char> plain(n), plain_job(n);
        const int r0 = f2dev_generate(dev, prompt, height, width, steps, guidance, seed, plain.data());
        f2dev_job_t* job = f2dev_job_begin(dev, prompt, height, width, steps, guidance, seed, nullptr);
        int rc = r0 == 0 && job ? 0 : -1;
        for (int i = 0; i < steps && rc == 0; ++i) rc = f2dev_job_step(job);
        if (rc == 0) rc = f2dev_job_finish(job, plain_job.data());
        if (r0 != 0 || !job || rc != 0) {
            printf("[FAIL] the plain job: %s\n", f2dev_last_error());
            ++fails;
        } else {
            const bool same = plain == plain_job;
            printf("[%s] the plain job gives f2dev_generate's bytes (same seed)\n", same ? "PASS" : "FAIL");
            fails += !same;
        }
        if (job) f2dev_job_free(job);
    }
    f2dev_close(dev);
    image_free(ref_rgb);
    printf("%s: %d failed\n", fails ? "FAILED" : "ALL PASS", fails);
    return fails ? 1 : 0;
}
