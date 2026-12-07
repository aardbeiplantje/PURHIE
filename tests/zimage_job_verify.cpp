/* Z-Image-Turbo's stepwise generator (src/zimage_pipe.h zi_gen_*, the server's image jobs) against the one-call generator
 * (zi_generate_steps) with the same prompt, size, steps and seed: the 8-bit RGB must be identical. Also the progress:
 * zi_gen_done counts the steps run, a finish before the last step and a step after it are refused, and a refused call leaves
 * the generator as it was (the run goes on and the bytes are still those of the one-call run). Reads the vocabulary and merges
 * dumped from the Qwen3 tokenizer.json (/data/zimage-ref/te/vocab.txt, merges.txt). Run from build/co (the kernels). */
#include "zimage_pipe.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static std::vector<std::string> lines(const char* path) {
    std::ifstream f(path);
    std::vector<std::string> v;
    std::string s;
    while (std::getline(f, s)) v.push_back(s);
    return v;
}

int main() {
    const char* prompt = "a red fox in the snow, soft light";
    const char* dit = "/comfyui/diffusion_models/z_image_turbo_bf16.safetensors";
    const char* vae = "/comfyui/vae/ae.safetensors";
    const char* te = "/comfyui/text_encoders/qwen_3_4b.safetensors";
    const int height = 256, width = 256, steps = 4;
    const unsigned long long seed = 7;

    auto vocab = lines("/data/zimage-ref/te/vocab.txt");
    auto merges = lines("/data/zimage-ref/te/merges.txt");
    std::vector<const char*> vp, mp;
    for (auto& s : vocab) vp.push_back(s.c_str());
    for (auto& s : merges) mp.push_back(s.c_str());

    zi_pipe_t* p = zi_open(dit, vae, te, vp.data(), vp.size(), mp.data(), mp.size());
    if (!p) {
        printf("[FAIL] zi_open: %s\n", zi_last_error());
        return 1;
    }

    const size_t nbytes = (size_t)height * width * 3;
    std::vector<unsigned char> one_call(nbytes), job(nbytes);
    int failures = 0;

    if (zi_generate_steps(p, prompt, height, width, steps, seed, one_call.data()) != 0) {
        printf("[FAIL] zi_generate_steps: %s\n", zi_last_error());
        zi_close(p);
        return 1;
    }

    zi_gen_t* g = zi_gen_begin(p, prompt, height, width, steps, seed);
    if (!g) {
        printf("[FAIL] zi_gen_begin: %s\n", zi_last_error());
        zi_close(p);
        return 1;
    }

    /* the generator starts with no steps run; a finish now is refused and leaves it as it was */
    const bool start_ok = zi_gen_steps(g) == steps && zi_gen_done(g) == 0;
    const bool early_refused = zi_gen_finish(g, job.data()) != 0;
    printf("%s before any step: steps %d, done %d, finish refused\n", start_ok && early_refused ? "[PASS]" : "[FAIL]", zi_gen_steps(g),
           zi_gen_done(g));
    if (!(start_ok && early_refused)) ++failures;

    /* the steps, one per call; the progress counts them */
    bool steps_ok = true;
    for (int i = 0; i < steps; ++i) {
        if (zi_gen_step(g) != 0) {
            printf("[FAIL] zi_gen_step %d: %s\n", i + 1, zi_last_error());
            steps_ok = false;
            break;
        }
        if (zi_gen_done(g) != i + 1) steps_ok = false;
    }
    printf("%s %d steps run, done %d\n", steps_ok ? "[PASS]" : "[FAIL]", steps, zi_gen_done(g));
    if (!steps_ok) ++failures;

    /* a step after the last is refused, and the progress stays at the last step */
    const bool late_refused = zi_gen_step(g) != 0 && zi_gen_done(g) == steps;
    printf("%s a step after the last is refused (done %d)\n", late_refused ? "[PASS]" : "[FAIL]", zi_gen_done(g));
    if (!late_refused) ++failures;

    /* the decoder's output is the one-call run's bytes */
    if (zi_gen_finish(g, job.data()) != 0) {
        printf("[FAIL] zi_gen_finish: %s\n", zi_last_error());
        ++failures;
    } else {
        size_t diff = 0;
        for (size_t i = 0; i < nbytes; ++i) diff += job[i] != one_call[i];
        const bool same = diff == 0;
        printf("%s stepwise bytes equal the one-call bytes: %zu of %zu differ\n", same ? "[PASS]" : "[FAIL]", diff, nbytes);
        if (!same) ++failures;
    }

    zi_gen_free(g);
    zi_close(p);
    printf("%s zimage_job_verify: %d failure(s)\n", failures ? "[FAIL]" : "[PASS]", failures);
    return failures ? 1 : 0;
}
