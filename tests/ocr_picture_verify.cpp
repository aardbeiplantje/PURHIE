/* The OCR path from the picture on the engine (the image processor, the vision tower, the language model) against transformers
 * (tools/ocr_qwen25vl_oracle.py): the picture's pixel rows against the oracle's pixel_values (within one 8-bit level: torch's uint8 bicubic
 * is not PIL's arithmetic, the engine's resize is PIL's), then the transcription of the picture against the oracle's answer. The prompt's
 * token ids are the oracle's (the chat template is not in the engine yet).
 * Usage: ocr_picture_verify [PICTURE] [SHARD1] [SHARD2] [REF]  (REF: the oracle's directory, default /data/ocr-ref/nanonets-doc-lm).
 * Run from build/co (the kernels). */
#include "qwen25vl_lm.h"
#include "qwen25vl_preprocess.h"
#include "qwen25vl_vision.h"

#include "image.h"
#include "tokenizer.h"
#include "zimage_dit.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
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

static std::vector<std::string> lines(const std::string& path) {
    std::ifstream f(path);
    std::vector<std::string> v;
    std::string s;
    while (std::getline(f, s)) v.push_back(s);
    return v;
}

static int argmax(const std::vector<float>& v) { return (int)(std::max_element(v.begin(), v.end()) - v.begin()); }

static std::string trimmed(std::string s) {
    while (!s.empty() && (s.back() == '\n' || s.back() == ' ' || s.back() == '\r')) s.pop_back();
    while (!s.empty() && (s.front() == '\n' || s.front() == ' ' || s.front() == '\r')) s.erase(s.begin());
    return s;
}

int main(int argc, char** argv) {
    const std::string picture = argc > 1 ? argv[1] : "/data/ocr-ref/nanonets-doc-lm/doc_text.png";
    const std::string shard1 = argc > 2 ? argv[2] : "/home/agent/ocr-models/nanonets-ocr2-3b/model-00001-of-00002.safetensors";
    const std::string shard2 = argc > 3 ? argv[3] : "/home/agent/ocr-models/nanonets-ocr2-3b/model-00002-of-00002.safetensors";
    const std::string ref = argc > 4 ? argv[4] : "/data/ocr-ref/nanonets-doc-lm";
    std::vector<unsigned char> bytes;
    std::vector<int32_t> ids32, grid;
    std::vector<float> want_pixels;
    if (!read_all(picture, bytes) || bytes.empty() || !read_all(ref + "/ids.i32", ids32) || !read_all(ref + "/grid.i32", grid) ||
        !read_all(ref + "/pixel_values.f32", want_pixels)) {
        printf("[FAIL] the picture or the oracle's files\n");
        return 1;
    }
    int fails = 0;

    /* 1. the picture to the pixel rows */
    unsigned char* rgba = nullptr;
    int w = 0, h = 0, alpha = 0;
    if (image_decode_rgba(bytes.data(), bytes.size(), &rgba, &w, &h, &alpha) != 0) {
        printf("[FAIL] the picture does not decode\n");
        return 1;
    }
    std::vector<float> pixels;
    int gh = 0, gw = 0;
    const bool processed = qwen25vl::preprocess_image(rgba, w, h, pixels, gh, gw);
    image_free(rgba);
    if (!processed || gh != grid[1] || gw != grid[2] || pixels.size() != want_pixels.size()) {
        printf("[FAIL] the processor (%d x %d -> %d x %d patches; the oracle %d x %d)\n", w, h, gh, gw, grid[1], grid[2]);
        return 1;
    }
    /* one 8-bit level is 1 / (255 std) of the normalised values, per channel (the row's features: channel, temporal, patch row, column) */
    const double stds[3] = {0.26862954, 0.26130258, 0.27577711};
    size_t differ = 0, more = 0;
    double worst_levels = 0;
    for (size_t i = 0; i < pixels.size(); ++i) {
        const int c = (int)((i % 1176) / 392);
        const double d = std::fabs((double)pixels[i] - want_pixels[i]);
        const double levels = d * 255.0 * stds[c];  /* one 8-bit level is 1 / (255 std) of the normalised value */
        worst_levels = std::max(worst_levels, levels);
        differ += d > 1e-4;
        more += levels > 1.01;
    }
    const bool pix_ok = more == 0;
    printf("[%s] the pixel rows (%dx%d patches): %zu of %zu values differ from the oracle's, up to %.1f 8-bit levels%s\n",
           pix_ok ? "PASS" : "FAIL", gh, gw, differ, pixels.size(), worst_levels, pix_ok ? "" : " (the resize's arithmetic)");
    fails += !pix_ok;

    /* 2. the vision tower, the prompt's embeddings, the prefill and the greedy transcription (the oracle's prompt ids) */
    zimage::SafeTensors st1(shard1), st2(shard2);
    if (!st1.ok() || !st2.ok() || !st1.register_device() || !st2.register_device()) {
        printf("[FAIL] the checkpoint: %s %s\n", st1.error().c_str(), st2.error().c_str());
        return 1;
    }
    const int T = (int)ids32.size(), M = (gh / 2) * (gw / 2), D = qwen25vl::LM_HIDDEN;
    std::vector<int> ids(ids32.begin(), ids32.end());
    std::vector<float> merged((size_t)M * D);
    const auto t0 = std::chrono::steady_clock::now();
    if (!qwen25vl::dev_vision_encode(st1, pixels.data(), gh, gw, merged.data())) {
        printf("[FAIL] the vision tower\n");
        return 1;
    }
    std::vector<int> pos;
    if (!qwen25vl::mrope_positions(ids, gh, gw, pos)) {
        printf("[FAIL] the prompt's positions\n");
        return 1;
    }
    qwen25vl::Lm lm(st1, st2, T + 520);
    std::vector<float> emb((size_t)T * D);
    if (!lm.ok() || !lm.embed(ids, merged.data(), M, emb.data())) {
        printf("[FAIL] the language model's embeddings\n");
        return 1;
    }
    std::vector<float> logits(qwen25vl::LM_VOCAB);
    if (!lm.prefill(emb.data(), T, pos, logits.data())) {
        printf("[FAIL] the prefill\n");
        return 1;
    }
    std::vector<int> out_ids;
    std::vector<float> row((size_t)D);
    int next = argmax(logits);
    int p = *std::max_element(pos.begin(), pos.end()) + 1;
    for (int n = 0; n < 512 && next != qwen25vl::EOS; ++n) {
        out_ids.push_back(next);
        if (!lm.embed({next}, nullptr, 0, row.data())) break;
        const int p3[3] = {p, p, p};
        ++p;
        if (!lm.step(row.data(), p3, logits.data())) break;
        next = argmax(logits);
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    /* 3. the text against the oracle's answer */
    const auto vocab_s = lines("/data/zimage-ref/te/vocab.txt"), merges_s = lines("/data/zimage-ref/te/merges.txt");
    std::vector<const char*> vp, mp;
    for (const auto& v : vocab_s) vp.push_back(v.c_str());
    for (const auto& m : merges_s) mp.push_back(m.c_str());
    tokenizer_t* tok = tokenizer_create(vp.data(), vp.size(), mp.data(), mp.size());
    std::string want_text;
    {
        std::ifstream f(ref + "/answer.txt", std::ios::binary);
        want_text.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    std::vector<char> buf(1 << 17);
    const int n = tok ? tokenizer_decode(tok, out_ids.data(), (int)out_ids.size(), buf.data(), (int)buf.size()) : -1;
    if (tok) tokenizer_free(tok);
    const std::string got_text = n < 0 ? std::string() : std::string(buf.data(), (size_t)n);
    const bool same = trimmed(got_text) == trimmed(want_text);
    printf("       %zu tokens in %.1f s (vision, language model, decode)\n", out_ids.size(), secs);
    printf("[%s] the transcription from the picture: %s the oracle's answer\n", same ? "PASS" : "FAIL", same ? "the same as" : "differs from");
    if (!same) {
        size_t i = 0;
        while (i < got_text.size() && i < want_text.size() && got_text[i] == want_text[i]) ++i;
        printf("       first difference at character %zu\n", i);
    }
    fails += !same;
    printf("%s\n", fails ? "FAILED" : "ALL PASS");
    return fails ? 1 : 0;
}
