// FLUX.2 dev, text to image on the engine (flux2_dev_api.h): one prompt to one PNG, with the open and the generation timed. A look at the
// output and a check of the device path; the stage checks (the transformer, the text stack, the prompt) are their own programs.
//
// Usage: flux2_dev_run DIT VAE TEXT TOKENIZER PROMPT HEIGHT WIDTH STEPS GUIDANCE SEED OUT.png [LORA]
//   LORA       the Turbo LoRA (fal/FLUX.2-dev-Turbo's comfy file): the Turbo recipe runs instead (8 steps, guidance 2.5, fal's sigmas;
//              STEPS and GUIDANCE are not used)
//   DIT        flux2_dev_fp8mixed.safetensors (/comfyui/diffusion_models)
//   VAE        flux2-vae.safetensors (/comfyui/vae)
//   TEXT       mistral_3_small_flux2_bf16.safetensors (/comfyui/text_encoders)
//   TOKENIZER  the Mistral-Small-3.1 tokenizer.json
//   STEPS      the sampler steps (the pipeline's default 50); GUIDANCE the guidance scale (default 4.0)
// Run from build/co (the kernels), as the other device checks.
#include "flux2_dev_api.h"
#include "sd.h"
#include "torch_randn.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 12 && argc != 13) {
        fprintf(stderr, "usage: %s DIT VAE TEXT TOKENIZER PROMPT HEIGHT WIDTH STEPS GUIDANCE SEED OUT.png\n", argv[0]);
        return 2;
    }
    const char *dit = argv[1], *vae = argv[2], *text = argv[3], *tokenizer = argv[4], *prompt = argv[5], *out = argv[11];
    const int height = atoi(argv[6]), width = atoi(argv[7]);
    int steps = atoi(argv[8]);
    float guidance = (float)atof(argv[9]);
    const unsigned long long seed = strtoull(argv[10], nullptr, 10);

    auto t0 = std::chrono::steady_clock::now();
    f2dev_t* dev = f2dev_open(dit, vae, text, tokenizer);
    if (!dev) {
        fprintf(stderr, "open failed: %s\n", f2dev_last_error());
        return 1;
    }
    printf("open: %.1f s (the three files registered whole)\n", seconds_since(t0));

    std::vector<unsigned char> rgb((size_t)height * width * 3);
    t0 = std::chrono::steady_clock::now();
    int rc = 0;
    if (argc > 12) {  /* the Turbo recipe: the LoRA, then the noise the seed draws (as f2dev_generate's) */
        if (f2dev_lora_load(dev, argv[12]) != 0) {
            fprintf(stderr, "lora failed: %s\n", f2dev_last_error());
            f2dev_close(dev);
            return 1;
        }
        std::vector<float> noise((size_t)128 * (height / 16) * (width / 16));
        torch_randn(seed, noise.data(), noise.size());
        rc = f2dev_generate_turbo_noise(dev, prompt, height, width, noise.data(), rgb.data());
        steps = 8;
        guidance = 2.5f;
    } else {
        rc = f2dev_generate(dev, prompt, height, width, steps, guidance, seed, rgb.data());
    }
    const double gen = seconds_since(t0);
    if (rc != 0) {
        fprintf(stderr, "generate failed: %s\n", f2dev_last_error());
        f2dev_close(dev);
        return 1;
    }
    printf("generate: %dx%d, %d steps, guidance %.2f, seed %llu: %.1f s (%.2f s per step, with the text stage and the decode)\n", width,
           height, steps, (double)guidance, seed, gen, gen / steps);

    uint8_t* png = nullptr;
    size_t n = 0;
    if (sd_encode_png(rgb.data(), width, height, &png, &n) != 0) {
        fprintf(stderr, "the PNG does not encode\n");
        f2dev_close(dev);
        return 1;
    }
    FILE* f = fopen(out, "wb");
    const bool wrote = f && fwrite(png, 1, n, f) == n;
    if (f) fclose(f);
    sd_free_png(png);
    f2dev_close(dev);
    if (!wrote) {
        fprintf(stderr, "cannot write %s\n", out);
        return 1;
    }
    printf("wrote %s (%zu bytes)\n", out, n);
    return 0;
}
