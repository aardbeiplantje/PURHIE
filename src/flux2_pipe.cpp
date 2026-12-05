/* FLUX.2 klein 4B's sampling: see flux2_pipe.h. The schedule follows diffusers' retrieve_timesteps with the klein scheduler config
 * (use_dynamic_shifting, time_shift_type exponential, shift_terminal none): the sigmas are the linspace, the time shift is applied
 * with mu, and the terminal 0 is appended. The Euler step is the scheduler's: x += (sigma_next - sigma) v. */
#include "flux2_pipe.h"

#include "flux2_dit.h"
#include "zimage_vae.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace flux2 {

namespace {

/* diffusers' compute_empirical_mu (the pipeline's): a linear fit of the shift over the image's token count, in the number of steps */
double empirical_mu(int N, int steps) {
    const double a1 = 8.73809524e-05, b1 = 1.89833333, a2 = 0.00016927, b2 = 0.45666666;
    if (N > 4300) return a2 * N + b2;
    const double m200 = a2 * N + b2, m10 = a1 * N + b1;
    const double a = (m200 - m10) / 190.0, b = m200 - 200.0 * a;
    return a * steps + b;
}

}  // namespace

void klein_schedule(int N, int steps, std::vector<float>& sigmas, std::vector<float>& timesteps) {
    sigmas.assign((size_t)steps + 1, 0.0f);
    timesteps.assign((size_t)steps, 0.0f);
    const double mu = empirical_mu(N, steps), em = std::exp(mu);
    for (int i = 0; i < steps; ++i) {
        /* numpy's linspace(1.0, 1 / steps, steps) */
        const double s = steps == 1 ? 1.0 : 1.0 + (1.0 / steps - 1.0) * i / (steps - 1);
        const double shifted = em / (em + (1.0 / s - 1.0));  /* the exponential time shift (sigma exponent 1) */
        sigmas[(size_t)i] = (float)shifted;
        timesteps[(size_t)i] = (float)(shifted * 1000.0);
    }
    sigmas[(size_t)steps] = 0.0f;  /* the terminal sigma */
}

bool dev_generate(const zimage::SafeTensors& dit, const zimage::SafeTensors& vae, const float* text, int T, const float* noise, int h,
                  int w, int steps, float* latents_out, float* image_out, bool window, float guidance) {
    if (!text || !noise || !image_out || T < 1 || h < 1 || w < 1 || steps < 1) return false;
    /* a transformer that is not windowed must be registered whole already: a kernel reading an unregistered mapping hangs the GPU */
    if (!window && !dit.device_registered()) {
        fprintf(stderr, "flux2 sampler: the transformer is not registered (window false)\n");
        return false;
    }
    const int N = h * w, C = 128;
    std::vector<float> sigmas, timesteps;
    klein_schedule(N, steps, sigmas, timesteps);
    Options opt;
    opt.window = window;
    opt.guidance = guidance;  /* the guidance embedding (dev's file only; klein has none, and ignores it) */
    std::vector<float> x(noise, noise + (size_t)C * N), v((size_t)C * N);
    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&t0]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    for (int i = 0; i < steps; ++i) {
        /* the transformer gets the pipeline's timestep / 1000, which is the sigma (it multiplies by 1000 itself) */
        if (!dev_dit(dit, text, T, x.data(), h, w, sigmas[(size_t)i], v.data(), nullptr, opt)) {
            fprintf(stderr, "flux2 sampler: step %d failed\n", i);
            return false;
        }
        const float dt = sigmas[(size_t)i + 1] - sigmas[(size_t)i];
        for (size_t k = 0; k < x.size(); ++k) x[k] += dt * v[k];
        /* the progress: one line a step on stderr (the server's log), with the time since the sampler started */
        fprintf(stderr, "flux2: step %d/%d, %.1f s\n", i + 1, steps, elapsed());
    }
    const double sampled = elapsed();
    if (latents_out) std::memcpy(latents_out, x.data(), sizeof(float) * x.size());
    const bool ok = zimage::dev_vae2_decode(vae, x.data(), h, w, image_out);
    fprintf(stderr, "flux2: %d steps sampled in %.1f s, decoded in %.1f s\n", steps, sampled, elapsed() - sampled);
    return ok;
}

}  // namespace flux2
