/* FLUX.2 klein 4B's sampling: see flux2_pipe.h. The schedule follows diffusers' retrieve_timesteps with the klein scheduler config
 * (use_dynamic_shifting, time_shift_type exponential, shift_terminal none): the sigmas are the linspace, the time shift is applied
 * with mu, and the terminal 0 is appended. The Euler step is the scheduler's: x += (sigma_next - sigma) v. */
#include "flux2_pipe.h"

#include "qwenimage21_pipe.h"

#include "flux2_dit.h"
#include "zimage_vae.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>

namespace flux2 {

namespace {

/* the device call the sampler is in now (the block of a step, or the decode's stage): a heartbeat thread reports one that has not
 * returned for 30 s, so a hang in the device shows in the log with the step and the block (a 0 start time: no call is in progress) */
std::atomic<long long> g_call_ns{0};
std::atomic<int> g_call_step{0}, g_call_block{0};

long long steady_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void heartbeat_start() {
    static const bool started = [] {
        std::thread([] {
            for (;;) {
                std::this_thread::sleep_for(std::chrono::seconds(30));
                const long long t0 = g_call_ns.load();
                if (!t0) continue;
                const double s = (double)(steady_ns() - t0) / 1e9;
                if (s >= 30.0)
                    fprintf(stderr, "flux2: the device has not returned for %.0f s: step %d, block %d (the sampler waits in it)\n",
                            s, g_call_step.load(), g_call_block.load());
            }
        }).detach();
        return true;
    }();
    (void)started;
}

/* marks a device call for the heartbeat for its scope */
struct CallMark {
    CallMark(int step, int block) {
        heartbeat_start();
        g_call_step = step;
        g_call_block = block;
        g_call_ns = steady_ns();
        fprintf(stderr, "flux2: device call started: step %d, block %d\n", step, block);
    }
    ~CallMark() { g_call_ns = 0; }
    CallMark(const CallMark&) = delete;
    CallMark& operator=(const CallMark&) = delete;
};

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
    /* diffusers runs this in float32: the linspace is cast to float32, exp(mu) is a float32 scalar, and the shift
     * and the timesteps (sigma * 1000) are float32 ops. A double shift rounds differently by one ulp at some steps,
     * and the bf16 time embedding turns that into a visible velocity change, so the order matches diffusers. */
    const float em = (float)std::exp(empirical_mu(N, steps));
    const double lo = 1.0 / steps, delta = lo - 1.0;
    for (int i = 0; i < steps; ++i) {
        /* numpy's linspace(1.0, 1 / steps, steps): start + i * (delta / (steps - 1)), the last point exactly the stop */
        const double sd = steps == 1 ? 1.0 : (i == steps - 1 ? lo : 1.0 + i * (delta / (steps - 1)));
        const float s = (float)sd;
        const float shifted = em / (em + (1.0f / s - 1.0f));  /* the exponential time shift (sigma exponent 1) */
        sigmas[(size_t)i] = shifted;
        timesteps[(size_t)i] = shifted * 1000.0f;
    }
    sigmas[(size_t)steps] = 0.0f;  /* the terminal sigma */
}

namespace {

/* the picture (rgb, w x h) resized to ow x oh as PIL's LANCZOS does it: the Qwen-Image resize with an opaque alpha (the premultiplication
 * leaves an opaque picture as it is) */
std::vector<unsigned char> resize_rgb(const unsigned char* rgb, int w, int h, int ow, int oh) {
    std::vector<unsigned char> rgba((size_t)w * h * 4);
    for (size_t i = 0; i < (size_t)w * h; ++i) {
        rgba[i * 4] = rgb[i * 3];
        rgba[i * 4 + 1] = rgb[i * 3 + 1];
        rgba[i * 4 + 2] = rgb[i * 3 + 2];
        rgba[i * 4 + 3] = 255;
    }
    const std::vector<unsigned char> r = qwenimage21::resize_condition(rgba.data(), w, h, ow, oh);
    std::vector<unsigned char> out((size_t)ow * oh * 3);
    for (size_t i = 0; i < (size_t)ow * oh; ++i)
        for (int c = 0; c < 3; ++c) out[i * 3 + c] = r[i * 4 + c];
    return out;
}

/* the picture's sides after the area rule (diffusers' _resize_to_target_area, when the picture is over 1024 x 1024) */
void area_rule(int h, int w, int& H, int& W) {
    H = h;
    W = w;
    if ((long long)w * h > 1024LL * 1024) {
        const double scale = std::sqrt((1024.0 * 1024.0) / ((double)w * h));
        W = (int)(w * scale);
        H = (int)(h * scale);
    }
}

}  // namespace

bool edit_size(int h, int w, int& ph, int& pw) {
    if (h < 16 || w < 16) return false;
    int H = 0, W = 0;
    area_rule(h, w, H, W);
    ph = (H / 16) * 16;
    pw = (W / 16) * 16;
    return ph >= 16 && pw >= 16;
}

bool edit_size_within(int h, int w, long long pixels, int& ph, int& pw) {
    if (h < 16 || w < 16 || pixels < 1) return false;
    const double s = std::sqrt((double)pixels / ((double)w * h));
    ph = ((int)(h * s) / 16) * 16;
    pw = ((int)(w * s) / 16) * 16;
    return ph >= 16 && pw >= 16;
}

bool edit_reference_pixels(const unsigned char* rgb, int h, int w, std::vector<float>& out, int& ph, int& pw) {
    if (!rgb || !edit_size(h, w, ph, pw)) return false;
    int H = 0, W = 0;
    area_rule(h, w, H, W);
    std::vector<unsigned char> pic;
    if (H != h || W != w) pic = resize_rgb(rgb, w, h, W, H);
    const unsigned char* src = H != h || W != w ? pic.data() : rgb;
    /* the centre crop (Flux2ImageProcessor's _resize_and_crop: a window of the picture, no resampling) */
    const int x0 = (W - pw) / 2, y0 = (H - ph) / 2;
    out.resize((size_t)3 * ph * pw);
    for (int y = 0; y < ph; ++y)
        for (int x = 0; x < pw; ++x)
            for (int c = 0; c < 3; ++c) {
                const unsigned char v = src[(((size_t)(y + y0) * W) + (x + x0)) * 3 + c];
                out[((size_t)c * ph + y) * pw + x] = 2.0f * (v / 255.0f) - 1.0f;  /* (the normalisation: 2 x - 1) */
            }
    return true;
}

std::unique_ptr<DevGen> DevGen::begin(const zimage::SafeTensors& dit, const zimage::SafeTensors& vae, const float* text, int T,
                                      const float* noise, int h, int w, int steps, bool window, float guidance,
                                      const std::vector<RefLatent>* refs, const DevRecipe* recipe) {
    if (!text || !noise || T < 1 || h < 1 || w < 1 || steps < 1) return nullptr;
    if (recipe && !recipe->sigmas.empty() && (int)recipe->sigmas.size() != steps) {
        fprintf(stderr, "flux2 sampler: the recipe has %zu sigmas for %d steps\n", recipe->sigmas.size(), steps);
        return nullptr;
    }
    if (refs)
        for (const RefLatent& r : *refs)
            if (!r.packed || r.h < 1 || r.w < 1) return nullptr;
    /* a transformer that is not windowed must be registered whole already: a kernel reading an unregistered mapping hangs the GPU */
    if (!window && !dit.device_registered()) {
        fprintf(stderr, "flux2 sampler: the transformer is not registered (window false)\n");
        return nullptr;
    }
    std::unique_ptr<DevGen> g(new DevGen());
    g->dit_ = &dit;
    g->vae_ = &vae;
    g->text_ = text;
    g->T_ = T;
    g->h_ = h;
    g->w_ = w;
    g->steps_ = steps;
    g->window_ = window;
    g->guidance_ = guidance;
    const int N = h * w, C = 128;
    if (recipe && !recipe->sigmas.empty()) {
        /* the given sigmas, then the terminal 0 (as the pipeline appends it); the timesteps are 1000 sigma for each step */
        g->sigmas_ = recipe->sigmas;
        g->sigmas_.push_back(0.0f);
        g->timesteps_.clear();
        for (int i = 0; i < steps; ++i) g->timesteps_.push_back(1000.0f * g->sigmas_[(size_t)i]);
    } else {
        klein_schedule(N, steps, g->sigmas_, g->timesteps_);
    }
    g->lora_ = recipe ? recipe->lora : nullptr;
    g->x_.assign(noise, noise + (size_t)C * N);
    g->v_.assign((size_t)C * N, 0.0f);
    if (refs) {  /* the references' latents, copied into one buffer first (refs_ points into it: it does not grow after) */
        size_t total = 0;
        for (const RefLatent& r : *refs) total += (size_t)C * r.h * r.w;
        g->refs_data_.reserve(total);
        for (const RefLatent& r : *refs) g->refs_data_.insert(g->refs_data_.end(), r.packed, r.packed + (size_t)C * r.h * r.w);
        size_t off = 0;
        for (const RefLatent& r : *refs) {
            RefLatent c;
            c.h = r.h;
            c.w = r.w;
            c.packed = g->refs_data_.data() + off;
            off += (size_t)C * r.h * r.w;
            g->refs_.push_back(c);
        }
    }
    return g;
}

bool DevGen::step() {
    bool stepped = false;
    return part(HUGE_VAL, &stepped) && stepped;  /* (no limit: the whole step, or the rest of the one begun) */
}

bool DevGen::part(double ms, bool* stepped) {
    if (stepped) *stepped = false;
    if (done_ >= steps_) return false;
    const auto t0 = std::chrono::steady_clock::now();
    auto spent = [&t0]() { return 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    auto fail = [this]() {
        fprintf(stderr, "flux2 sampler: step %d failed\n", done_);
        pass_.reset();
        return false;
    };
    const int step = done_ + 1;  /* (the step's number in the log: 1 to steps) */
    if (!pass_) {
        fprintf(stderr, "flux2: step %d/%d started\n", step, steps_);
        Options opt;
        opt.window = window_;
        opt.guidance = guidance_;  /* the guidance embedding (dev's file only; klein has none, and ignores it) */
        opt.refs = refs_;  /* an edit's reference images (none: a text to image) */
        opt.lora = lora_;  /* the recipe's LoRA (none: the base model) */
        /* the transformer gets the pipeline's timestep / 1000, which is the sigma (it multiplies by 1000 itself) */
        {
            CallMark mark(step, 0);
            pass_ = DitPass::begin(*dit_, text_, T_, x_.data(), h_, w_, sigmas_[(size_t)done_], nullptr, opt);
        }
        if (!pass_) return fail();
    }
    do {
        const int block = pass_->done() + 1;
        const auto tb = std::chrono::steady_clock::now();
        {
            CallMark mark(step, block);
            if (!pass_->run(1)) return fail();
        }
        const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb).count();
        if (took >= 5.0) fprintf(stderr, "flux2: step %d, block %d took %.1f s\n", step, block, took);
    } while (pass_->done() < pass_->blocks() && spent() < ms);
    if (pass_->done() < pass_->blocks()) return true;
    {
        CallMark mark(step, pass_->blocks() + 1);  /* (the last window's release, and the step's output) */
        if (!pass_->finish(v_.data())) return fail();
    }
    pass_.reset();  /* (its buffers and a windowed pass's last window go) */
    const float dt = sigmas_[(size_t)done_ + 1] - sigmas_[(size_t)done_];
    for (size_t k = 0; k < x_.size(); ++k) x_[k] += dt * v_[k];
    ++done_;
    if (stepped) *stepped = true;
    return true;
}

bool DevGen::decode(float* image_out) {
    bool decoded = false;
    return decode_part(HUGE_VAL, image_out, &decoded) && decoded;  /* (no limit: the whole decode, or the rest of the one begun) */
}

bool DevGen::decode_part(double ms, float* image_out, bool* decoded) {
    if (decoded) *decoded = false;
    if (!image_out || done_ < steps_) return false;
    const auto t0 = std::chrono::steady_clock::now();
    auto spent = [&t0]() { return 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    if (!dec_) {
        dec_ = zimage::VaeDecode::begin2(*vae_, x_.data(), h_, w_);
        if (!dec_) return false;
    }
    do {  /* (a call ends with the decode's output, so a stage is left here) */
        bool ran;
        {
            CallMark mark(steps_ + 1, dec_->done() + 1);  /* (the decode is the step after the last: its stages are its blocks) */
            ran = dec_->run(1);
        }
        if (!ran) {
            dec_.reset();
            return false;
        }
    } while (dec_->done() < dec_->stages() && spent() < ms);
    if (dec_->done() < dec_->stages()) return true;
    const bool ok = dec_->finish(image_out);
    dec_.reset();
    if (ok && decoded) *decoded = true;
    return ok;
}

bool dev_generate(const zimage::SafeTensors& dit, const zimage::SafeTensors& vae, const float* text, int T, const float* noise, int h,
                  int w, int steps, float* latents_out, float* image_out, bool window, float guidance,
                  const std::vector<RefLatent>* refs, const DevRecipe* recipe) {
    if (!text || !noise || !image_out || T < 1 || h < 1 || w < 1 || steps < 1) return false;
    std::unique_ptr<DevGen> g = DevGen::begin(dit, vae, text, T, noise, h, w, steps, window, guidance, refs, recipe);
    if (!g) return false;
    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&t0]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    for (int i = 0; i < steps; ++i) {
        if (!g->step()) return false;
        /* the progress: one line a step on stderr (the server's log), with the time since the sampler started */
        fprintf(stderr, "flux2: step %d/%d, %.1f s\n", i + 1, steps, elapsed());
    }
    const double sampled = elapsed();
    if (latents_out) std::memcpy(latents_out, g->latents().data(), sizeof(float) * g->latents().size());
    const bool ok = g->decode(image_out);
    fprintf(stderr, "flux2: %d steps sampled in %.1f s, decoded in %.1f s\n", steps, sampled, elapsed() - sampled);
    return ok;
}

}  // namespace flux2
