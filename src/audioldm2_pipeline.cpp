#include "audioldm2_pipeline.h"

#include "audioldm2_clap.h"
#include "audioldm2_gpt2.h"
#include "audioldm2_projection.h"
#include "audioldm2_tokenizer.h"
#include "audioldm2_t5.h"
#include "audioldm2_unet.h"
#include "audioldm2_vae.h"
#include "audioldm2_vocoder.h"
#include "sd_device.h"
#include "torch_randn.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace audioldm2 {
namespace {

constexpr int kLatentCh = 8, kLatentW = 16;   /* the latent: 8 channels, 64 mel bins / 4 */
constexpr int kTrainSteps = 1000, kStepsOffset = 1, kGptNew = 8;
constexpr int kSampleRate = 16000, kMelHop = 160;  /* the vocoder: 160 samples per mel frame */

}  // namespace

struct Pipeline::Files {
    zimage::SafeTensors clap, t5, proj, lm, unet, vae, voc;
    Files(const std::string& d)
        : clap(d + "/text_encoder/model.safetensors"), t5(d + "/text_encoder_2/model.safetensors"),
          proj(d + "/projection_model/diffusion_pytorch_model.safetensors"), lm(d + "/language_model/model.safetensors"),
          unet(d + "/unet/diffusion_pytorch_model.safetensors"), vae(d + "/vae/diffusion_pytorch_model.safetensors"),
          voc(d + "/vocoder/model.safetensors") {}
};

Pipeline::Pipeline(const std::string& dir) {
    f_.reset(new Files(dir));
    zimage::SafeTensors* all[] = {&f_->clap, &f_->t5, &f_->proj, &f_->lm, &f_->unet, &f_->vae, &f_->voc};
    const char* names[] = {"text_encoder", "text_encoder_2", "projection_model", "language_model", "unet", "vae", "vocoder"};
    for (int i = 0; i < 7; ++i) {
        if (!all[i]->ok()) { error_ = std::string(names[i]) + ": " + all[i]->error(); return; }
        if (!all[i]->register_device()) { error_ = std::string(names[i]) + ": the device registration failed"; return; }
    }
}

Pipeline::~Pipeline() = default;

bool Pipeline::load_tokenizers(const std::vector<std::string>& clap_vocab, const std::vector<std::string>& clap_merges,
                               const std::vector<std::string>& t5_pieces, const std::vector<double>& t5_scores) {
    if (t5_pieces.size() != t5_scores.size() || clap_vocab.empty() || t5_pieces.empty()) {
        std::fprintf(stderr, "audioldm2: the tokenizers' vocabularies are empty or do not match\n");
        return false;
    }
    clap_tok_.reset(new ClapTokenizer(clap_vocab, clap_merges));
    if (!clap_tok_->ok()) return false;
    /* the ids of <unk> and </s> in the T5 vocabulary (2 and 1 for T5) */
    t5_tok_.reset(new T5Tokenizer(t5_pieces, t5_scores, 2, 1));
    return true;
}

bool Pipeline::generate_text(const std::string& prompt, const std::string& negative, float seconds, int steps, float guidance, uint64_t seed,
                             std::vector<float>& wav) {
    std::unique_ptr<Gen> g = begin_text(prompt, negative, seconds, steps, guidance, seed);
    return g && run_all(*g, wav);
}

std::unique_ptr<Gen> Pipeline::begin_text(const std::string& prompt, const std::string& negative, float seconds, int steps, float guidance,
                                          uint64_t seed) {
    if (!clap_tok_ || !t5_tok_) { std::fprintf(stderr, "audioldm2: the tokenizers are not loaded\n"); return nullptr; }
    Tokens pos, neg;
    clap_tok_->encode(prompt, pos.clap_ids, pos.clap_mask);
    pos.t5_ids = t5_tok_->encode(prompt);
    clap_tok_->encode(negative, neg.clap_ids, neg.clap_mask);
    neg.t5_ids = t5_tok_->encode(negative);
    return begin(pos, neg, seconds, steps, guidance, seed);
}

bool Pipeline::generate(const Tokens& pos, const Tokens& neg, float seconds, int steps, float guidance, uint64_t seed, std::vector<float>& wav) {
    std::unique_ptr<Gen> g = begin(pos, neg, seconds, steps, guidance, seed);
    return g && run_all(*g, wav);
}

bool Pipeline::run_all(Gen& g, std::vector<float>& wav) {
    while (g.done < g.steps)
        if (!step(g)) return false;
    return finish(g, wav);
}

std::unique_ptr<Gen> Pipeline::begin(const Tokens& pos, const Tokens& neg, float seconds, int steps, float guidance, uint64_t seed) {
    if (!ok()) { std::fprintf(stderr, "audioldm2: %s\n", error_.c_str()); return nullptr; }
    if (steps < 1 || steps > kTrainSteps || seconds <= 0.0f) { std::fprintf(stderr, "audioldm2: steps 1..1000, seconds > 0\n"); return nullptr; }
    std::unique_ptr<Gen> g(new Gen);
    /* the spectrogram height (frames): int(seconds / 0.01), rounded up to the VAE's factor 4; the latent is height / 4 by 16 */
    int height = (int)(seconds / 0.01f);
    if (height % 4 != 0) height = ((height + 3) / 4) * 4;
    g->height = height;
    g->Hl = height / 4;
    g->Wl = kLatentW;
    g->original = (int)(seconds * kSampleRate);
    g->steps = steps;
    g->ratio = kTrainSteps / steps;
    g->guidance = guidance;
    /* the text: the negative (uncond) first, then the prompt, as the pipeline batches them. The negative prompt's T5 tokens are
     * padded to the prompt's length (encode_prompt: max_length = the prompt's length), with the padding masked */
    const int Lp = (int)pos.t5_ids.size();
    const Tokens* toks[2] = {&neg, &pos};
    for (int k = 0; k < 2; ++k) {
        const Tokens& t = *toks[k];
        std::vector<int32_t> ids = t.t5_ids, msk(ids.size(), 1);
        if (k == 0 && (int)ids.size() < Lp) {
            ids.resize(Lp, 0);
            msk.resize(Lp, 0);
        }
        const int L = (int)ids.size();
        std::vector<float> feat(512), t5h((size_t)L * 1024), pj((size_t)(L + 5) * 768);
        std::vector<int32_t> pmask((size_t)L + 5);
        if (!clap_text_forward(f_->clap, t.clap_ids.data(), t.clap_mask.data(), (int)t.clap_ids.size(), nullptr, nullptr, feat.data())) return nullptr;
        if (!t5_encoder_forward(f_->t5, ids.data(), msk.data(), L, t5h.data())) return nullptr;
        if (!projection_forward(f_->proj, feat.data(), 1, t5h.data(), L, msk.data(), pj.data(), pmask.data())) return nullptr;
        g->texts[k].ctx1.assign((size_t)kGptNew * 768, 0.0f);
        if (!gpt2_generate(f_->lm, pj.data(), pmask.data(), L + 5, kGptNew, g->texts[k].ctx1.data())) return nullptr;
        g->texts[k].ctx2 = std::move(t5h);
        g->texts[k].mask2 = msk;
        g->texts[k].T2 = L;
    }
    /* the initial latent: torch's CPU randn for the seed, [8][Hl][Wl] */
    const size_t nl = (size_t)kLatentCh * g->Hl * g->Wl;
    g->x.resize(nl);
    torch_randn(seed, g->x.data(), nl);
    /* the DDIM schedule (scaled-linear betas, leading spacing with offset 1, epsilon prediction, eta 0) */
    g->acp.resize(kTrainSteps);
    {
        const double b0 = std::sqrt(0.0015), b1 = std::sqrt(0.0195);
        double prod = 1.0;
        for (int i = 0; i < kTrainSteps; ++i) {
            const double b = b0 + (b1 - b0) * i / (kTrainSteps - 1);
            prod *= 1.0 - b * b;
            g->acp[i] = prod;
        }
    }
    g->eu.resize(nl);
    g->ec.resize(nl);
    g->eps.resize(nl);
    return g;
}

bool Pipeline::step(Gen& g) {
    if (g.done >= g.steps) { std::fprintf(stderr, "audioldm2: every step has run\n"); return false; }
    const size_t nl = g.x.size();
    const int k = g.done;
    const int t = (g.steps - 1 - k) * g.ratio + kStepsOffset;
    const int prev = t - g.ratio;
    const double a_t = g.acp[t];
    const double a_prev = prev >= 0 ? g.acp[prev] : g.acp[0];  /* set_alpha_to_one is false: the final alpha is the first one */
    /* classifier-free guidance: the unconditional and the conditional predictions */
    if (!unet_forward(f_->unet, g.x.data(), g.Hl, g.Wl, (float)t, g.texts[0].ctx1.data(), kGptNew, g.texts[0].ctx2.data(), g.texts[0].T2,
                      g.texts[0].mask2.data(), g.eu.data())) return false;
    if (!unet_forward(f_->unet, g.x.data(), g.Hl, g.Wl, (float)t, g.texts[1].ctx1.data(), kGptNew, g.texts[1].ctx2.data(), g.texts[1].T2,
                      g.texts[1].mask2.data(), g.ec.data())) return false;
    for (size_t i = 0; i < nl; ++i) g.eps[i] = g.eu[i] + g.guidance * (g.ec[i] - g.eu[i]);
    /* DDIM: x0 = (x - sqrt(1 - a_t) eps) / sqrt(a_t); x_prev = sqrt(a_prev) x0 + sqrt(1 - a_prev) eps */
    const double sa = std::sqrt(a_t), sb = std::sqrt(1.0 - a_t), sp = std::sqrt(a_prev), sq = std::sqrt(1.0 - a_prev);
    for (size_t i = 0; i < nl; ++i) {
        const double x0 = (g.x[i] - sb * g.eps[i]) / sa;
        g.x[i] = (float)(sp * x0 + sq * g.eps[i]);
    }
    /* debugging (ZI_AUDIO_DUMP=dir): the latent after each step, as the pipeline's callback gives it */
    if (const char* dump = std::getenv("ZI_AUDIO_DUMP")) {
        char name[512];
        std::snprintf(name, sizeof name, "%s/engine_step_%03d.f32", dump, k);
        if (FILE* f = std::fopen(name, "wb")) { std::fwrite(g.x.data(), sizeof(float), nl, f); std::fclose(f); }
    }
    g.done = k + 1;
    return true;
}

bool Pipeline::finish(Gen& g, std::vector<float>& wav) {
    if (g.done < g.steps) { std::fprintf(stderr, "audioldm2: the steps have not all run\n"); return false; }
    /* the VAE (the latent divided by the scaling factor inside), the mel [4 Hl][4 Wl] -> the vocoder (frames of 64 bins) */
    std::vector<float> mel((size_t)g.height * 64);
    if (!vae_decode(f_->vae, g.x.data(), g.Hl, g.Wl, mel.data())) return false;
    std::vector<float> full;
    if (!vocoder_forward(f_->voc, mel.data(), g.height, full)) return false;
    /* the audio length: the waveform cut to the seconds asked (the vocoder's output runs a few samples over) */
    if ((int)full.size() > g.original) full.resize((size_t)g.original);
    wav = std::move(full);
    (void)kMelHop;
    (void)kSampleRate;
    return true;
}

}  // namespace audioldm2
