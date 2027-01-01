/* Nanonets-OCR2-3B on the engine (qwen25vl_ocr.h): the picture through the image processor (qwen25vl_preprocess), the vision tower
 * (qwen25vl_vision), the language model (qwen25vl_lm) and the greedy decoding, with the chat template's ids of the prompt: the system
 * turn, the user turn with the picture's pads between <|vision_start|> and <|vision_end|>, the prompt, and the assistant's turn. */
#include "qwen25vl_ocr.h"

#include "qwen25vl_lm.h"
#include "qwen25vl_preprocess.h"
#include "qwen25vl_vision.h"

#include "image.h"
#include "tokenizer.h"
#include "zimage_dit.h"

#include <algorithm>
#include <cmath>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

std::string g_error;  /* the last error of the calls that return one (ocr_last_error) */

/* the special tokens of the chat template (the tokenizer's added tokens: their ids are given, not encoded) */
const int IM_START = 151644, IM_END = 151645, VISION_START = 151652, VISION_END = 151653;
/* the limit of the vision tower's grid: patches (the attention of the tower is over all of them); a larger picture is made smaller */
const int MAX_PATCHES = 8192;
/* the prompt of the oracle (tools/ocr_qwen25vl_oracle.py) */
const char* OCR_PROMPT = "Read all the text in this picture exactly as written, line by line. Output only the text.";

}  // namespace

namespace qwen25vl {

struct Ocr {
    zimage::SafeTensors first, second;
    std::unique_ptr<Lm> lm;
    tokenizer_t* tok = nullptr;
    int rows = 0;  /* the cache's rows: the prompt and the answer */
    /* the background job (ocr_start): one at a time */
    std::mutex mu;
    std::thread th;
    int status = 2;  /* 0 running, 1 done, -1 failed, 2 none */
    std::string text, error;
    bool cut = false;  /* the answer stopped at max_new tokens, before its end */
    std::atomic<bool> cancel{false};
    Ocr(const std::string& a, const std::string& b) : first(a), second(b) {}
    ~Ocr() {
        cancel = true;
        if (th.joinable()) th.join();
        if (tok) tokenizer_free(tok);
    }
};

}  // namespace qwen25vl

namespace {

/* the ids of the prompt with M image pads (the chat template of the checkpoint, with its default system turn) */
bool build_ids(tokenizer_t* tok, int M, const std::string& prompt, std::vector<int>& ids) {
    auto enc = [&](const std::string& s) {
        if (s.empty()) return true;
        std::vector<int> buf(s.size() + 8);
        const int n = tokenizer_encode(tok, s.c_str(), buf.data(), (int)buf.size());
        if (n < 0) return false;
        ids.insert(ids.end(), buf.begin(), buf.begin() + n);
        return true;
    };
    ids.clear();
    ids.push_back(IM_START);
    if (!enc("system\nYou are a helpful assistant.")) return false;
    ids.push_back(IM_END);
    if (!enc("\n")) return false;
    ids.push_back(IM_START);
    if (!enc("user\n")) return false;
    ids.push_back(VISION_START);
    for (int i = 0; i < M; ++i) ids.push_back(qwen25vl::IMAGE_PAD);
    ids.push_back(VISION_END);
    if (!enc(prompt)) return false;
    ids.push_back(IM_END);
    if (!enc("\n")) return false;
    ids.push_back(IM_START);
    if (!enc("assistant\n")) return false;
    return true;
}

/* the token of the highest logit. Logits that are not numbers are an error: they would read as token 0 ("!") from there to the end
 * of the answer. Seen when another process uses the GPU during the decode (PLAN.md) */
int best_token(const std::vector<float>& logits) {
    for (float v : logits)
        if (!std::isfinite(v)) throw std::runtime_error("the GPU gave no valid numbers (another program may be using it): try again");
    return (int)(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

/* the transcription itself (throws std::runtime_error on a failure; the cancel flag is checked after each token;
 * cut: whether the answer stopped at max_new tokens, before its end) */
std::string transcribe(qwen25vl::Ocr* o, const unsigned char* picture, size_t n, const std::string& prompt, int max_new,
                       const std::atomic<bool>& cancel, bool& cut) {
    /* the picture: its RGBA (the alpha dropped by the processor), the pixel rows */
    unsigned char* rgba = nullptr;
    int w = 0, h = 0, alpha = 0;
    if (image_decode_rgba(picture, n, &rgba, &w, &h, &alpha) != 0) throw std::runtime_error("the picture does not decode");
    std::vector<float> pixels;
    int gh = 0, gw = 0;
    const bool processed = qwen25vl::preprocess_image(rgba, w, h, pixels, gh, gw, MAX_PATCHES);
    image_free(rgba);
    if (!processed) throw std::runtime_error("the picture's size or aspect ratio is outside the processor's limits");
    if (gh * gw > MAX_PATCHES) throw std::runtime_error("the picture is too large for the vision tower's grid");
    const int M = (gh / 2) * (gw / 2), D = qwen25vl::LM_HIDDEN;
    /* the prompt's ids and their M-RoPE positions */
    std::vector<int> ids, pos;
    if (!build_ids(o->tok, M, prompt.empty() ? OCR_PROMPT : prompt, ids)) throw std::runtime_error("the prompt does not encode");
    if (!qwen25vl::mrope_positions(ids, gh, gw, pos)) throw std::runtime_error("the prompt's image pads do not match the picture");
    const int T = (int)ids.size();
    if (T + max_new > o->rows) throw std::runtime_error("the prompt and the answer do not fit the cache (rows)");
    /* the vision tower, the embeddings, the prefill */
    std::vector<float> merged((size_t)M * D);
    if (!qwen25vl::dev_vision_encode(o->first, pixels.data(), gh, gw, merged.data())) throw std::runtime_error("the vision tower failed");
    std::vector<float> emb((size_t)T * D), logits(qwen25vl::LM_VOCAB), row((size_t)D);
    o->lm->reset();
    if (!o->lm->embed(ids, merged.data(), M, emb.data())) throw std::runtime_error("the embeddings failed");
    if (!o->lm->prefill(emb.data(), T, pos, logits.data())) throw std::runtime_error("the prompt does not fit the cache");
    /* the greedy answer, until the end token or max_new tokens */
    std::vector<int> out_ids;
    int next = best_token(logits);
    int p = *std::max_element(pos.begin(), pos.end()) + 1;
    for (int k = 0; k < max_new && next != qwen25vl::EOS; ++k) {
        if (cancel) throw std::runtime_error("cancelled");
        out_ids.push_back(next);
        if (!o->lm->embed({next}, nullptr, 0, row.data())) throw std::runtime_error("the embedding failed");
        const int p3[3] = {p, p, p};
        ++p;
        if (!o->lm->step(row.data(), p3, logits.data())) throw std::runtime_error("the cache is full");
        next = best_token(logits);
    }
    cut = next != qwen25vl::EOS;
    std::vector<char> buf(out_ids.size() * 16 + 64);
    int len = tokenizer_decode(o->tok, out_ids.data(), (int)out_ids.size(), buf.data(), (int)buf.size());
    if (len < 0) throw std::runtime_error("the answer does not decode");
    if (len >= (int)buf.size()) {
        buf.resize((size_t)len + 1);
        len = tokenizer_decode(o->tok, out_ids.data(), (int)out_ids.size(), buf.data(), (int)buf.size());
    }
    return std::string(buf.data(), (size_t)len);
}

/* the job's thread: the transcription into the job's text or error, then its status */
void run_job(qwen25vl::Ocr* o, std::vector<unsigned char> picture, std::string prompt, int max_new) {
    std::string text, error;
    bool cut = false;
    int status = 1;
    try {
        text = transcribe(o, picture.data(), picture.size(), prompt, max_new, o->cancel, cut);
    } catch (const std::exception& e) {
        error = e.what();
        status = -1;
    }
    std::lock_guard<std::mutex> lock(o->mu);
    o->text = std::move(text);
    o->error = std::move(error);
    o->cut = cut;
    o->status = status;
}

}  // namespace

extern "C" {

ocr_model_t* ocr_open(const char* shard1, const char* shard2, const char** vocab, size_t nv, const char** merges, size_t nm, int rows) {
    if (!shard1 || !shard2 || !vocab || !merges || rows < 1) {
        g_error = "ocr: the shards, the vocabulary, the merges and the rows are needed";
        return nullptr;
    }
    auto* o = new qwen25vl::Ocr(shard1, shard2);
    o->rows = rows;
    if (!o->first.ok() || !o->second.ok() || !o->first.register_device() || !o->second.register_device()) {
        g_error = "ocr: the checkpoint: " + (o->first.ok() ? o->second.error() : o->first.error());
        delete o;
        return nullptr;
    }
    o->tok = tokenizer_create(vocab, nv, merges, nm);
    if (!o->tok) {
        g_error = "ocr: the tokenizer";
        delete o;
        return nullptr;
    }
    o->lm.reset(new qwen25vl::Lm(o->first, o->second, rows));
    if (!o->lm->ok()) {
        g_error = "ocr: the language model's weights";
        delete o;
        return nullptr;
    }
    return reinterpret_cast<ocr_model_t*>(o);
}

void ocr_close(ocr_model_t* m) { delete reinterpret_cast<qwen25vl::Ocr*>(m); }

int ocr_transcribe(ocr_model_t* m, const unsigned char* picture, size_t n, const char* prompt, int max_new, char** text) {
    if (!m || !picture || n == 0 || !text || max_new < 1) {
        g_error = "ocr: a model, a picture and max_new (at least 1) are needed";
        return -1;
    }
    *text = nullptr;
    auto* o = reinterpret_cast<qwen25vl::Ocr*>(m);
    try {
        const std::atomic<bool> never{false};
        bool cut = false;
        const std::string out = transcribe(o, picture, n, prompt ? prompt : "", max_new, never, cut);
        *text = static_cast<char*>(std::malloc(out.size() + 1));
        if (!*text) throw std::runtime_error("out of memory");
        std::memcpy(*text, out.data(), out.size());
        (*text)[out.size()] = '\0';
        return 0;
    } catch (const std::exception& e) {
        g_error = std::string("ocr: ") + e.what();
        return -1;
    }
}

int ocr_start(ocr_model_t* m, const unsigned char* picture, size_t n, const char* prompt, int max_new) {
    if (!m || !picture || n == 0 || max_new < 1) {
        g_error = "ocr: a model, a picture and max_new (at least 1) are needed";
        return -1;
    }
    auto* o = reinterpret_cast<qwen25vl::Ocr*>(m);
    std::lock_guard<std::mutex> lock(o->mu);
    if (o->status == 0) return 1;  /* a job is running */
    if (o->th.joinable()) o->th.join();  /* the previous job's thread (its result was taken, or it is done) */
    o->status = 0;
    o->text.clear();
    o->error.clear();
    o->cut = false;
    o->cancel = false;
    std::vector<unsigned char> bytes(picture, picture + n);
    o->th = std::thread(run_job, o, std::move(bytes), std::string(prompt ? prompt : ""), max_new);
    return 0;
}

int ocr_poll(ocr_model_t* m) {
    if (!m) return 2;
    auto* o = reinterpret_cast<qwen25vl::Ocr*>(m);
    std::lock_guard<std::mutex> lock(o->mu);
    return o->status;
}

int ocr_take(ocr_model_t* m, char** text) {
    if (!text) return -1;
    *text = nullptr;
    if (!m) return -1;
    auto* o = reinterpret_cast<qwen25vl::Ocr*>(m);
    std::lock_guard<std::mutex> lock(o->mu);
    if (o->status == 1) {
        *text = static_cast<char*>(std::malloc(o->text.size() + 1));
        if (!*text) {
            g_error = "ocr: out of memory";
            return -1;
        }
        std::memcpy(*text, o->text.data(), o->text.size());
        (*text)[o->text.size()] = '\0';
        o->status = 2;
        return 0;
    }
    if (o->status == -1) {
        g_error = "ocr: " + o->error;
        o->status = 2;
        return -1;
    }
    g_error = "ocr: no finished job";
    return -1;
}

int ocr_cut(ocr_model_t* m) {
    if (!m) return 0;
    auto* o = reinterpret_cast<qwen25vl::Ocr*>(m);
    std::lock_guard<std::mutex> lock(o->mu);
    return o->cut ? 1 : 0;
}

void ocr_cancel(ocr_model_t* m) {
    if (!m) return;
    reinterpret_cast<qwen25vl::Ocr*>(m)->cancel = true;
}

const char* ocr_last_error(void) { return g_error.c_str(); }

void ocr_free(void* p) { std::free(p); }

}  // extern "C"
