/* The stepwise sd generator (src/sd.h sd_gen_*, the server's image jobs) against sd_generate with the same initial latents (the
 * seed's noise times the scheduler's init sigma, as the endpoint draws them): the 8-bit RGB must be identical. Also the progress:
 * sd_gen_done is 1 after the one step, a finish before it and a step after it are refused, and a refused call leaves the generator
 * as it was. Run from build/co (the kernels) with the sd-turbo GGUF (/models/combined-test/sd-turbo-f16.gguf). */
#include "sd.h"

#include <cstdint>
#include <cstdio>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: sd_job_verify <sd.gguf>\n");
        return 2;
    }
    sd_model_t* m = sd_open(argv[1]);
    if (!m) {
        std::printf("[FAIL] sd_open: %s\n", sd_last_error());
        return 1;
    }
    const char* prompt = "a red fox in the snow, soft light";
    const int h = 256, w = 256;
    const uint64_t seed = 5;
    const size_t nlat = (size_t)4 * (h / 8) * (w / 8), nbytes = (size_t)h * w * 3;

    float sigma = 0.0f;
    std::vector<float> init(nlat);
    if (sd_init_sigma(m, &sigma) != 0 || sd_random_latents(seed, h, w, init.data()) != 0) {
        std::printf("[FAIL] the latents: %s\n", sd_last_error());
        sd_close(m);
        return 1;
    }
    for (float& v : init) v *= sigma;

    std::vector<uint8_t> one_call(nbytes), job(nbytes);
    int failures = 0;
    if (sd_generate(m, prompt, init.data(), h, w, one_call.data()) != 0) {
        std::printf("[FAIL] sd_generate: %s\n", sd_last_error());
        sd_close(m);
        return 1;
    }

    sd_gen_t* g = sd_gen_begin(m, prompt, init.data(), h, w);
    if (!g) {
        std::printf("[FAIL] sd_gen_begin: %s\n", sd_last_error());
        sd_close(m);
        return 1;
    }

    /* before the step: one step is the run, none has run, and a finish is refused */
    const bool start_ok = sd_gen_steps(g) == 1 && sd_gen_done(g) == 0;
    const bool early_refused = sd_gen_finish(g, job.data()) != 0;
    std::printf("%s before the step: steps %d, done %d, finish refused\n", start_ok && early_refused ? "[PASS]" : "[FAIL]",
                sd_gen_steps(g), sd_gen_done(g));
    if (!(start_ok && early_refused)) ++failures;

    const bool step_ok = sd_gen_step(g) == 0 && sd_gen_done(g) == 1;
    std::printf("%s the step ran, done %d\n", step_ok ? "[PASS]" : "[FAIL]", sd_gen_done(g));
    if (!step_ok) ++failures;

    const bool late_refused = sd_gen_step(g) != 0 && sd_gen_done(g) == 1;
    std::printf("%s a step after the step is refused (done %d)\n", late_refused ? "[PASS]" : "[FAIL]", sd_gen_done(g));
    if (!late_refused) ++failures;

    if (sd_gen_finish(g, job.data()) != 0) {
        std::printf("[FAIL] sd_gen_finish: %s\n", sd_last_error());
        ++failures;
    } else {
        size_t diff = 0;
        for (size_t i = 0; i < nbytes; ++i) diff += job[i] != one_call[i];
        std::printf("%s stepwise bytes equal sd_generate's: %zu of %zu differ\n", diff == 0 ? "[PASS]" : "[FAIL]", diff, nbytes);
        if (diff != 0) ++failures;
    }

    sd_gen_free(g);
    sd_close(m);
    std::printf("%s sd_job_verify: %d failure(s)\n", failures ? "[FAIL]" : "[PASS]", failures);
    return failures ? 1 : 0;
}
