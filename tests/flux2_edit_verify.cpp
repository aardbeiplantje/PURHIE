// FLUX.2 klein's image edit on the engine against diffusers' Flux2KleinPipeline with a reference picture (tools/flux2_edit_oracle.py,
// float32 on the CPU). Stages: the VAE encoder (zimage::dev_vae2_encode, its stages run in pieces as the server runs them) against
// the reference latent; and further stages as they are added (the reference's preprocessing, the transformer pass with the reference
// tokens, the sampler's image).
// Usage: flux2_edit_verify [REF] [WEIGHTS] [DIT] [TEXT]
//   REF      the oracle's directory (ref_pix.f32, ref_packed.f32, meta.txt; default /data/flux2-edit-ref/a)
//   WEIGHTS  flux2-vae.safetensors (default /comfyui/vae/flux2-vae.safetensors)
//   DIT      the transformer the oracle used (default /data/flux2-klein-4b/transformer.safetensors; the 9B's: the BFL file or
//            the NVFP4 one, with the 9B oracle's REF: /data/flux2-edit-ref/klein9b-nvfp4 for the NVFP4 file, klein9b-f32 for the
//            BF16 file; not klein9b, the oracle's BF16-rounded default run, which is no gate reference: ARCHITECTURE.md section 12c)
//   (FLUX.2 dev, FP8: /data/flux2-dev-edit-ref/fp8 /comfyui/vae/flux2-vae.safetensors /comfyui/diffusion_models/flux2_dev_fp8mixed.safetensors
//   /data/flux2-dev-ref/text-a; its NVFP4 file: .../nvfp4 with /data/flux2-dev-nvfp4/flux2_dev_nvfp4.safetensors,
//   deleted 2026-12-27: tools/flux2_nvfp4_convert.cpp makes it from the FP8 file)
//   TEXT     the text stack's directory (stack.f32, meta.txt; default /data/flux2-klein-ref/text-b; the 9B's: /data/flux2-klein9b-ref/text-a)
// Run from build/co (the kernels), as the other device checks.
#include "flux2_dit.h"
#include "image.h"
#include "flux2_pipe.h"
#include "zimage_vae.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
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

/* the worst absolute difference of two arrays, and its index */
static double max_diff(const std::vector<float>& a, const std::vector<float>& b, size_t* at) {
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs((double)a[i] - (double)b[i]);
        if (d > m) { m = d; if (at) *at = i; }
    }
    return m;
}

/* the RMS error relative to the oracle's RMS (the existing transformer checks' criterion) */
static double rms_rel(const std::vector<float>& got, const std::vector<float>& want) {
    double sd = 0, sr = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double d = (double)got[i] - (double)want[i];
        sd += d * d;
        sr += (double)want[i] * want[i];
    }
    return sr > 0 ? std::sqrt(sd / sr) : 0.0;
}

static int failures = 0;
static void check(const char* what, double diff, double bar, double ms) {
    const bool ok = diff <= bar;
    printf("[%s] %s: max |diff| %.3g (bar %.3g), %.0f ms\n", ok ? "PASS" : "FAIL", what, diff, bar, ms);
    if (!ok) ++failures;
}
static void check_rms(const char* what, const std::vector<float>& got, const std::vector<float>& want, double bar, double ms) {
    const double rel = got.size() == want.size() ? rms_rel(got, want) : 1e9;
    const double worst = got.size() == want.size() ? max_diff(got, want, nullptr) : 1e9;
    const bool ok = rel <= bar;
    printf("[%s] %s: RMS relative %.3g (bar %.3g; max |diff| %.3g), %.0f ms\n", ok ? "PASS" : "FAIL", what, rel, bar, worst, ms);
    if (!ok) ++failures;
}

/* a prepared reference (tools/flux2_edit_oracle.py: ref.png, ref_pix.f32): the engine's preprocessing of the PNG (decoded by the engine,
 * then flux2::edit_reference_pixels) against diffusers' pixels. The sizes must match exactly */
static void check_reference(const std::string& dir) {
    std::vector<unsigned char> png;
    std::vector<float> want;
    {
        std::ifstream f(dir + "/ref.png", std::ios::binary);
        if (!f) return;
        png.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    if (!read_all(dir + "/ref_pix.f32", want)) return;
    unsigned char* rgb = nullptr;
    int rw = 0, rh = 0;
    if (image_decode_rgb(png.data(), png.size(), &rgb, &rw, &rh) != 0) {
        printf("[FAIL] %s: the PNG does not decode\n", dir.c_str());
        ++failures;
        return;
    }
    std::vector<float> got;
    int ph = 0, pw = 0;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = flux2::edit_reference_pixels(rgb, rh, rw, got, ph, pw);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    image_free(rgb);
    char what[256];
    snprintf(what, sizeof what, "the reference picture %s (%dx%d -> %dx%d)", dir.c_str(), rw, rh, pw, ph);
    if (!ok || got.size() != want.size()) {
        printf("[FAIL] %s: the sizes differ (%zu values, the oracle's %zu)\n", what, got.size(), want.size());
        ++failures;
        return;
    }
    size_t at = 0;
    const double worst = max_diff(got, want, &at);
    if (worst > 0.01) {  /* where the worst value is, and how many differ */
        const size_t c = at / ((size_t)ph * pw), y = (at / pw) % ph, x = at % pw;
        size_t n = 0;
        for (size_t i = 0; i < got.size(); ++i) n += std::fabs(got[i] - want[i]) > 0.01;
        printf("  worst at c %zu y %zu x %zu: got %.4f want %.4f; %zu of %zu differ\n", c, y, x, got[at], want[at], n, got.size());
    }
    check(what, worst, 0.01, ms);  /* (one 8-bit step is 0.0078) */
}

int main(int argc, char** argv) {
    const std::string ref = argc > 1 ? argv[1] : "/data/flux2-edit-ref/a";
    const std::string weights = argc > 2 ? argv[2] : "/comfyui/vae/flux2-vae.safetensors";
    const std::string dit_path = argc > 3 ? argv[3] : "/data/flux2-klein-4b/transformer.safetensors";
    const std::string text_dir = argc > 4 ? argv[4] : "/data/flux2-klein-ref/text-b";  /* stack.f32 and meta.txt (tokens) */
    int ph = 0, pw = 0, rh = 0, rw = 0;
    float guidance = 0.0f;  /* (dev's: its meta.txt has it; 0 for klein, which takes none) */
    {
        std::ifstream meta(ref + "/meta.txt");
        std::string line;
        while (std::getline(meta, line)) {
            int v = 0;
            char key[32] = {0};
            sscanf(line.c_str(), "guidance %f", &guidance);
            if (sscanf(line.c_str(), "%31s %d", key, &v) == 2) {
                if (!strcmp(key, "ph")) ph = v;
                if (!strcmp(key, "pw")) pw = v;
                if (!strcmp(key, "rh")) rh = v;
                if (!strcmp(key, "rw")) rw = v;
            }
        }
    }
    std::vector<float> pix, want_packed;
    if (ph < 16 || pw < 16 || !read_all(ref + "/ref_pix.f32", pix) || !read_all(ref + "/ref_packed.f32", want_packed) ||
        pix.size() != (size_t)3 * ph * pw || want_packed.size() != (size_t)128 * rh * rw || rh * 16 != ph || rw * 16 != pw) {
        printf("[FAIL] the oracle's files in %s\n", ref.c_str());
        return 1;
    }
    zimage::SafeTensors st(weights);
    if (!st.ok() || !st.register_device()) {
        printf("[FAIL] the weights: %s\n", st.error().c_str());
        return 1;
    }

    /* the reference's preprocessing: the PNG of this reference, and the prepared pictures (the area rule, the crops) */
    check_reference(ref);
    for (const char* extra : {"/data/flux2-edit-ref/prep-small", "/data/flux2-edit-ref/prep-big", "/data/flux2-edit-ref/prep-tall"})
        if (ref != extra) check_reference(extra);

    /* the encoder in pieces, as the server's job runs it: a stage or two a turn, then the finish */
    std::vector<float> packed((size_t)128 * rh * rw);
    {
        const auto t0 = std::chrono::steady_clock::now();
        std::unique_ptr<zimage::VaeEncode> e = zimage::VaeEncode::begin(st, pix.data(), ph, pw);
        if (!e) {
            printf("[FAIL] the encoder refuses the picture\n");
            return 1;
        }
        int turns = 0;
        while (e->done() < e->stages()) {
            if (!e->run(2)) {
                printf("[FAIL] an encoder stage failed\n");
                return 1;
            }
            ++turns;
        }
        if (!e->finish(packed.data())) {
            printf("[FAIL] the encoder's finish failed\n");
            return 1;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        printf("encoder: %d stages in %d turns\n", e->stages(), turns);
        size_t at = 0;
        const double d = max_diff(packed, want_packed, &at);
        check("the VAE encoder (the reference latent, packed and normalised)", d, 1e-3, ms);
    }

    /* the encoder's activations, stage by stage, against the oracle's taps (enc/tapNN.f32, written by the oracle's encoder hooks): the
     * first stage that differs is the one to look at */
    {
        std::unique_ptr<zimage::VaeEncode> e = zimage::VaeEncode::begin(st, pix.data(), ph, pw);
        int k = 0;
        for (; e && e->done() < e->stages(); ++k) {
            if (!e->run(1)) break;
            std::vector<float> want_tap;
            char name[64];
            snprintf(name, sizeof name, "/enc/tap%02d.f32", k);
            if (!read_all(ref + name, want_tap)) break;
            std::vector<float> got;
            int C = 0, H = 0, W = 0;
            if (!e->activation(got, &C, &H, &W) || got.size() != want_tap.size()) {
                printf("[FAIL] stage %d: the activation's size %zu, the oracle's %zu\n", k, got.size(), want_tap.size());
                ++failures;
                break;
            }
            size_t at = 0;
            const double d = max_diff(got, want_tap, &at);
            printf("  stage %2d: [%d][%d][%d], max |diff| %.3g%s\n", k, C, H, W, d, d > 1e-3 ? "  <-" : "");
        }
    }

    /* the transformer with the reference tokens, and the sampler (four steps, the decode): the oracle's velocity of the first step, and
     * its latents and image. The reference's latent is the oracle's (the encoder is checked above) */
    std::vector<float> noise, velocity0, timesteps, latents_want, image_want, text;
    if (!read_all(ref + "/noise.f32", noise) || !read_all(ref + "/velocity0.f32", velocity0) || !read_all(ref + "/timesteps.f32", timesteps) ||
        !read_all(ref + "/latents.f32", latents_want) || !read_all(ref + "/image.f32", image_want) ||
        !read_all(text_dir + "/stack.f32", text) || noise.size() != (size_t)128 * rh * rw) {
        printf("[FAIL] the oracle's sampler files in %s, or the text stack in %s\n", ref.c_str(), text_dir.c_str());
        return 1;
    }
    /* the text stack's rows: its meta.txt's tokens (26 for the check's prompt; the width is the text encoder's 3 x its hidden size) */
    int tokens = 0;
    {
        std::ifstream meta(text_dir + "/meta.txt");
        std::string line;
        while (std::getline(meta, line))
            if (sscanf(line.c_str(), "tokens %d", &tokens) == 1) break;
    }
    if (tokens < 1 || text.size() % (size_t)tokens != 0) {
        printf("[FAIL] the text stack %s/stack.f32: %zu values for %d tokens\n", text_dir.c_str(), text.size(), tokens);
        return 1;
    }
    /* (the sizes: the noise is the output's grid, which is the reference's here) */
    const int h = rh, w = rw, T = tokens;
    zimage::SafeTensors dit(dit_path), vae_st(weights);
    if (!dit.ok() || !dit.register_device() || !vae_st.ok() || !vae_st.register_device()) {
        printf("[FAIL] the transformer or the VAE: %s%s\n", dit.error().c_str(), vae_st.error().c_str());
        return 1;
    }
    flux2::RefLatent ref_img;
    ref_img.h = rh;
    ref_img.w = rw;
    ref_img.packed = want_packed.data();
    std::vector<flux2::RefLatent> refs = {ref_img};
    {
        flux2::Options opt;
        opt.refs = refs;
        opt.guidance = guidance;
        std::vector<float> vel((size_t)128 * h * w);
        const auto t0 = std::chrono::steady_clock::now();
        /* FLUX2_EDIT_TAPS=DIR: the first step's stages, as tap_NAME.f32 (the same pass; the stage-by-stage sensitivity to the noise) */
        const char* tap_dir = std::getenv("FLUX2_EDIT_TAPS");
        flux2::Taps taps;
        const bool ok = flux2::dev_dit(dit, text.data(), T, noise.data(), h, w, timesteps[0] / 1000.0f, vel.data(),
                                       tap_dir ? &taps : nullptr, opt);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (ok && tap_dir) {
            const std::pair<const char*, const std::vector<float>*> named[] = {
                {"img_embed", &taps.img_embed}, {"txt_embed", &taps.txt_embed}, {"temb", &taps.temb},
                {"dbl0_attn", &taps.dbl0_attn}, {"dbl0_ff", &taps.dbl0_ff}, {"dbl0_img", &taps.dbl0_img}, {"dbl0_txt", &taps.dbl0_txt},
                {"dblN_img", &taps.dblN_img}, {"dblN_txt", &taps.dblN_txt}, {"sgl0", &taps.sgl0}, {"sglN", &taps.sglN},
                {"norm_out", &taps.norm_out}, {"velocity", &vel}};
            for (const auto& [name, v] : named) {
                std::ofstream(std::string(tap_dir) + "/tap_" + name + ".f32", std::ios::binary)
                    .write(reinterpret_cast<const char*>(v->data()), (std::streamsize)(v->size() * sizeof(float)));
            }
        }
        std::vector<float> velocity_noref;
        if (read_all(ref + "/velocity_noref.f32", velocity_noref)) {  /* (the same noise without the reference: the base pass) */
            flux2::Options none;
            none.guidance = guidance;
            std::vector<float> vn((size_t)128 * h * w);
            if (!flux2::dev_dit(dit, text.data(), T, noise.data(), h, w, timesteps[0] / 1000.0f, vn.data(), nullptr, none)) ++failures;
            check_rms("the transformer's velocity without a reference (the base pass)", vn, velocity_noref, 1e-2, 0);
        }
        if (!ok) {
            printf("[FAIL] the transformer pass with the reference tokens failed\n");
            ++failures;
        } else {
            check_rms("the transformer's velocity with the reference tokens (the first step)", vel, velocity0, 1e-2, ms);
        }
    }
    {
        /* each step's velocity from the oracle's own latents at that step (latents{k}.f32; step 0 is the noise) against the oracle's
         * velocity of that step (velocity{k}.f32): one step's error alone, without the drift of the steps before it */
        flux2::Options opt;
        opt.refs = refs;
        opt.guidance = guidance;
        for (int k = 0; k < 4; ++k) {
            std::vector<float> xk, vk;
            const std::string xk_path = k == 0 ? ref + "/noise.f32" : ref + "/latents" + std::to_string(k) + ".f32";
            if (!read_all(xk_path, xk) || !read_all(ref + "/velocity" + std::to_string(k) + ".f32", vk)) break;
            std::vector<float> vel((size_t)128 * h * w);
            if (xk.size() != (size_t)128 * h * w || !flux2::dev_dit(dit, text.data(), T, xk.data(), h, w, timesteps[(size_t)k] / 1000.0f, vel.data(), nullptr, opt)) {
                printf("[FAIL] the transformer pass at step %d failed\n", k);
                ++failures;
                break;
            }
            printf("[info] the velocity of step %d from the oracle's latents: RMS relative %.4g\n", k, rms_rel(vel, vk));
        }
    }
    {
        const auto t0 = std::chrono::steady_clock::now();
        std::unique_ptr<flux2::DevGen> g = flux2::DevGen::begin(dit, vae_st, text.data(), T, noise.data(), h, w, 4, false, guidance, &refs);
        bool ok = g != nullptr;
        /* the sampler's own steps against a fresh pass on the same state: before each step, the transformer's velocity on the latents
         * the sampler holds (a fresh pass, dev_dit); after it, the velocity the step applied ((latents after - before) / dt). They agree
         * when the sampler's pass gives what a fresh pass does on the same state. */
        flux2::Options opt_ref;
        opt_ref.refs = refs;
        opt_ref.guidance = guidance;
        std::vector<float> sigmas_want, x_before(noise.begin(), noise.end());
        read_all(ref + "/sigmas.f32", sigmas_want);
        for (int i = 0; ok && i < 4; ++i) {
            std::vector<float> v_fresh((size_t)128 * h * w);
            ok = flux2::dev_dit(dit, text.data(), T, x_before.data(), h, w, timesteps[(size_t)i] / 1000.0f, v_fresh.data(), nullptr, opt_ref);
            if (const char* dump = std::getenv("FLUX2_EDIT_DUMP")) {  /* the sampler's state before step i and its velocity, for the oracle's probe */
                const std::string base = std::string(dump) + "/engine_";
                std::ofstream(base + "state" + std::to_string(i) + ".f32", std::ios::binary)
                    .write(reinterpret_cast<const char*>(x_before.data()), (std::streamsize)(x_before.size() * sizeof(float)));
                std::ofstream(base + "velocity" + std::to_string(i) + ".f32", std::ios::binary)
                    .write(reinterpret_cast<const char*>(v_fresh.data()), (std::streamsize)(v_fresh.size() * sizeof(float)));
            }
            ok = ok && g->step();
            if (!ok) break;
            if (sigmas_want.size() == 5) {
                const float dt = sigmas_want[(size_t)i + 1] - sigmas_want[(size_t)i];
                std::vector<float> v_step(x_before.size());
                for (size_t k = 0; k < v_step.size(); ++k) v_step[k] = (g->latents()[k] - x_before[k]) / dt;
                printf("[info] step %d: the sampler's step against a fresh pass on its state: RMS relative %.4g\n", i, rms_rel(v_step, v_fresh));
            }
            /* the state's error and what it does to the velocity: the oracle's latents at step i (latents{i}.f32, the noise at 0) against
             * the sampler's state; the velocity of each on the engine (the same pass), and the oracle's velocity of that step */
            std::vector<float> xo;
            const std::string xo_path = i == 0 ? ref + "/noise.f32" : ref + "/latents" + std::to_string(i) + ".f32";
            if (read_all(xo_path, xo) && xo.size() == x_before.size()) {
                std::vector<float> v_o((size_t)128 * h * w);
                if (flux2::dev_dit(dit, text.data(), T, xo.data(), h, w, timesteps[(size_t)i] / 1000.0f, v_o.data(), nullptr, opt_ref)) {
                    std::vector<float> vo_oracle;
                    read_all(ref + "/velocity" + std::to_string(i) + ".f32", vo_oracle);
                    printf("[info] step %d: the state's RMS relative error %.4g; the velocity at the sampler's state vs the oracle's state %.4g;"
                           " the oracle's state's velocity vs its own %.4g\n", i, rms_rel(x_before, xo), rms_rel(v_fresh, v_o),
                           rms_rel(v_o, vo_oracle));
                }
            }
            x_before = g->latents();
            /* the oracle's latents after each step (its latents{i+1}.f32, when the reference has them): printed, not checked, so a
             * divergence is seen at the step that starts it */
            std::vector<float> step_want;
            if (read_all(ref + "/latents" + std::to_string(i + 1) + ".f32", step_want) && step_want.size() == g->latents().size())
                printf("[info] the sampler's latents after step %d: RMS relative %.4g\n", i + 1, rms_rel(g->latents(), step_want));
        }
        std::vector<float> image((size_t)3 * 16 * h * 16 * w);
        ok = ok && g->decode(image.data());
        if (const char* dump = std::getenv("FLUX2_EDIT_DUMP")) {  /* the final latents and the decoder's image, for the oracle's decode */
            const std::string base = std::string(dump) + "/engine_";
            std::ofstream(base + "latents4.f32", std::ios::binary)
                .write(reinterpret_cast<const char*>(g->latents().data()), (std::streamsize)(g->latents().size() * sizeof(float)));
            std::ofstream(base + "image.f32", std::ios::binary)
                .write(reinterpret_cast<const char*>(image.data()), (std::streamsize)(image.size() * sizeof(float)));
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!ok) {
            printf("[FAIL] the sampler with the reference failed\n");
            ++failures;
        } else {
            /* four steps amplify the BF16 attention's rounding: a 1e-6 change to the start noise moves the engine's four-step gap
             * to the f32 reference by 1 to 2.3 points (klein 4B: latents 2.6% and 4.3%; 9B NVFP4: 5.0% and 7.1%, PLAN.md item 18),
             * so the four-step bars are 10%, above the worst pair measured; the first step's velocity is the 1% check */
            check_rms("the sampler's latents (four steps with the reference)", g->latents(), latents_want, 0.10, ms);
            check_rms("the edited image (the decoder's raw output)", image, image_want, 0.10, ms);
        }
    }

    printf("%s: %d failed\n", failures ? "FAILED" : "ALL PASS", failures);
    return failures ? 1 : 0;
}
