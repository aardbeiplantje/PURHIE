/* Qwen-Image's sampler (qwenimage_pipe.h): the schedule computed as FlowMatchEulerDiscreteScheduler does, the model's velocity from
 * the device DiT, and the Euler step x += (sigma_next - sigma) v. The state is kept on the host (small: tokens x 64). */
#include "qwenimage_pipe.h"

#include "qwenimage_dit.h"
#include "qwenimage_text.h"
#include "qwenimage_vae.h"
#include "torch_randn.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace qwenimage {

namespace {

/* the nearest BF16 value (round to nearest even on the 16 high bits of the float) */
float bf16_round(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
    float r;
    std::memcpy(&r, &bits, 4);
    return r;
}

/* the chat markers of Qwen's tokenizer and the pipeline's system text (QwenImagePipeline.prompt_template_encode) */
constexpr int kImStart = 151644, kImEnd = 151645;
const char* const kSystem =
    "Describe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:";

}  // namespace

void sigmas_for(int steps, int image_tokens, std::vector<float>& sig) {
    /* calculate_shift: mu = image_tokens * m + b with m = (0.9 - 0.5) / (8192 - 256) and b = 0.5 - 256 m */
    const double m = (0.9 - 0.5) / (8192.0 - 256.0), b = 0.5 - 256.0 * m;
    const double mu = image_tokens * m + b, e = std::exp(mu);
    std::vector<double> s((size_t)steps);
    for (int i = 0; i < steps; ++i) {
        const double base = steps > 1 ? 1.0 + i * (1.0 / steps - 1.0) / (steps - 1) : 1.0;  /* linspace(1, 1/steps, steps) */
        s[i] = e / (e + (1.0 / base - 1.0));                                                  /* the exponential time shift (sigma 1) */
    }
    /* the stretch to shift_terminal = 0.02: the last one-minus-sigma maps to 1 - 0.02 */
    const double scale = (1.0 - s[steps - 1]) / (1.0 - 0.02);
    for (int i = 0; i < steps; ++i) s[i] = 1.0 - (1.0 - s[i]) / scale;
    sig.assign(steps + 1, 0.0f);
    for (int i = 0; i < steps; ++i) sig[i] = (float)s[i];
    sig[steps] = 0.0f;
}

bool dev_sample(const zimage::SafeTensors& dit, const float* noise, int gh, int gw, const float* enc, int L, int steps, float* out,
                bool bf16_timestep) {
    const int N = gh * gw;
    std::vector<float> sig, x((size_t)N * 64), v((size_t)N * 64);
    sigmas_for(steps, N, sig);
    for (size_t i = 0; i < x.size(); ++i) x[i] = noise[i];
    for (int i = 0; i < steps; ++i) {
        /* the pipeline's timestep: sigma * 1000 held in the model's BF16, then divided by 1000 in BF16 (the model gets it in BF16) */
        const float t1000 = bf16_round(sig[i] * 1000.0f);
        const float tmodel = bf16_timestep ? bf16_round(t1000 / 1000.0f) : sig[i];
        if (!dev_dit_forward(dit, x.data(), gh, gw, enc, L, tmodel, v.data())) return false;
        const float dt = sig[i + 1] - sig[i];
        for (size_t k = 0; k < x.size(); ++k) x[k] += dt * v[k];
    }
    for (size_t k = 0; k < x.size(); ++k) out[k] = x[k];
    return true;
}

void unpack(const float* packed, int gh, int gw, float* lat) {
    /* packed[(h2 * gw + w2)][c * 4 + ph * 2 + pw] -> lat[c][h2 * 2 + ph][w2 * 2 + pw] */
    const int H = 2 * gh, W = 2 * gw;
    for (int c = 0; c < 16; ++c)
        for (int h2 = 0; h2 < gh; ++h2)
            for (int w2 = 0; w2 < gw; ++w2)
                for (int ph = 0; ph < 2; ++ph)
                    for (int pw = 0; pw < 2; ++pw)
                        lat[(size_t)c * H * W + (h2 * 2 + ph) * W + (w2 * 2 + pw)] =
                            packed[((size_t)h2 * gw + w2) * 64 + c * 4 + ph * 2 + pw];
}

void packed_noise(unsigned long long seed, int gh, int gw, float* packed) {
    /* torch.randn(1, 1, 16, 2 gh, 2 gw): channel-major in the flat order, then packed as unpack's inverse */
    const int H = 2 * gh, W = 2 * gw;
    std::vector<float> lat((size_t)16 * H * W);
    torch_randn(seed, lat.data(), lat.size());
    for (int c = 0; c < 16; ++c)
        for (int h2 = 0; h2 < gh; ++h2)
            for (int w2 = 0; w2 < gw; ++w2)
                for (int ph = 0; ph < 2; ++ph)
                    for (int pw = 0; pw < 2; ++pw)
                        packed[((size_t)h2 * gw + w2) * 64 + c * 4 + ph * 2 + pw] =
                            lat[(size_t)c * H * W + (h2 * 2 + ph) * W + (w2 * 2 + pw)];
}

bool prompt_ids(tokenizer_t* tok, const std::string& prompt, std::vector<int>& ids, int& drop) {
    /* the markers are special ids; the text between them is encoded as one segment each (the tokenizer splits on its special
     * tokens, as the pipeline's single string does) */
    ids.clear();
    auto enc = [&](const std::string& text) {
        std::vector<int> buf(text.size() + 8);
        const int n = tokenizer_encode(tok, text.c_str(), buf.data(), (int)buf.size());
        if (n < 0) return false;
        ids.insert(ids.end(), buf.begin(), buf.begin() + n);
        return true;
    };
    ids.push_back(kImStart);
    if (!enc(std::string("system\n") + kSystem)) return false;
    ids.push_back(kImEnd);
    if (!enc("\n")) return false;
    ids.push_back(kImStart);
    if (!enc("user\n")) return false;
    drop = (int)ids.size();  /* the pipeline's prompt_template_encode_start_idx (34) */
    if (!enc(prompt)) return false;
    ids.push_back(kImEnd);
    if (!enc("\n")) return false;
    ids.push_back(kImStart);
    return enc("assistant\n");
}

bool dev_sample_cfg(const zimage::SafeTensors& dit, const float* noise, int gh, int gw, const float* enc, int L, const float* neg,
                    int Ln, int steps, float cfg, float* out, const std::function<void(int)>& on_step) {
    const int N = gh * gw;
    std::vector<float> sig, x((size_t)N * 64), vp((size_t)N * 64), vn((size_t)N * 64);
    sigmas_for(steps, N, sig);
    for (size_t i = 0; i < x.size(); ++i) x[i] = noise[i];
    for (int i = 0; i < steps; ++i) {
        const float t = sig[i];  /* the model's timestep: sigma (the pipeline's timestep / 1000) */
        if (!dev_dit_forward(dit, x.data(), gh, gw, enc, L, t, vp.data())) return false;
        if (Ln > 0) {
            if (!dev_dit_forward(dit, x.data(), gh, gw, neg, Ln, t, vn.data())) return false;
            /* comb = neg + cfg (pos - neg); per token, rescaled to the positive prediction's norm (the pipeline's cond_norm / noise_norm) */
            for (int p = 0; p < N; ++p) {
                float comb[64];
                double cond2 = 0.0, comb2 = 0.0;
                for (int c = 0; c < 64; ++c) {
                    const size_t k = (size_t)p * 64 + c;
                    comb[c] = vn[k] + cfg * (vp[k] - vn[k]);
                    cond2 += (double)vp[k] * vp[k];
                    comb2 += (double)comb[c] * comb[c];
                }
                const float s = (float)(std::sqrt(cond2) / std::sqrt(comb2));
                for (int c = 0; c < 64; ++c) vp[(size_t)p * 64 + c] = comb[c] * s;
            }
        }
        const float dt = sig[i + 1] - sig[i];
        for (size_t k = 0; k < x.size(); ++k) x[k] += dt * vp[k];
        if (on_step) on_step(i);
    }
    for (size_t k = 0; k < x.size(); ++k) out[k] = x[k];
    return true;
}

namespace {

/* the prompt's embeddings [L][3584] (the template's first 34 tokens dropped) on the device; why: the reason of a too long prompt */
bool text_embeddings(const zimage::SafeTensors& te, tokenizer_t* tok, const std::string& text, std::vector<float>& emb, int& L,
                     std::string* why) {
    std::vector<int> ids;
    int drop = 0;
    if (!prompt_ids(tok, text, ids, drop)) return false;
    const int T = (int)ids.size();
    if (drop != 34 || T < 1) return false;
    if (T > kTextMaxTokens) {
        if (why) *why = "the prompt is " + std::to_string(T) + " tokens with its template: " + std::to_string(kTextMaxTokens) + " at most";
        return false;
    }
    std::vector<float> all((size_t)T * 3584);
    if (!dev_text_encode(te, ids.data(), T, all.data())) return false;
    L = T - drop;
    emb.assign(all.begin() + (size_t)drop * 3584, all.end());
    return true;
}

}  // namespace

bool generate(const zimage::SafeTensors& te, const zimage::SafeTensors& dit, const zimage::SafeTensors& vae, tokenizer_t* tok,
              const std::string& prompt, const std::string& negative, const float* noise, int height, int width, int steps, float cfg,
              unsigned char* rgb, const std::function<void(int)>& on_step, std::string* why) {
    if (height < 256 || height > 2048 || width < 256 || width > 2048 || height % 16 || width % 16 || steps < 1 || !noise || !rgb)
        return false;
    const bool cfg_on = cfg > 1.0f;  /* the pipeline's true CFG: the negative pass only when the scale takes effect */
    const int gh = height / 16, gw = width / 16;
    std::vector<float> enc, neg_enc, packed((size_t)gh * gw * 64), chw((size_t)16 * (2 * gh) * (2 * gw)), pix((size_t)3 * height * width);
    int L = 0, Ln = 0;
    if (!text_embeddings(te, tok, prompt, enc, L, why)) return false;
    if (cfg_on && !text_embeddings(te, tok, negative, neg_enc, Ln, why)) return false;
    if (!dev_sample_cfg(dit, noise, gh, gw, enc.data(), L, cfg_on ? neg_enc.data() : nullptr, cfg_on ? Ln : 0, steps, cfg, packed.data(),
                        on_step))
        return false;
    unpack(packed.data(), gh, gw, chw.data());
    if (!dev_vae_decode(vae, chw.data(), pix.data(), 2 * gh, 2 * gw)) return false;
    /* the pipeline's postprocess: (x / 2 + 1 / 2) clamped to [0, 1], then 8 bits (the same as (x + 1) * 127.5 rounded) */
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            for (int c = 0; c < 3; ++c) {
                const float v = (pix[((size_t)c * height + y) * width + x] + 1.0f) * 127.5f;
                const long q = std::lrint(v);
                rgb[((size_t)y * width + x) * 3 + c] = (unsigned char)(q < 0 ? 0 : q > 255 ? 255 : q);
            }
    return true;
}

}  // namespace qwenimage
