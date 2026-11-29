/* Nanonets-OCR2-3B's language model on the device (src/qwen25vl_lm.h) against transformers (tools/ocr_qwen25vl_oracle.py), the second
 * stage of the OCR path and the transcription: the M-RoPE positions of the prompt, the input embeddings with the image's tokens, the
 * prefill's last-row logits, and the greedy transcription through the K/V cache against the oracle's answer. Each stage takes the
 * oracle's own inputs, so each error is its own.
 * Usage: ocr_lm_verify [SHARD1] [SHARD2] [REF]  (the checkpoint's two safetensors files; REF: the oracle's directory, default
 * /data/ocr-ref/nanonets-doc-lm). Run from build/co (the kernels). */
#include "qwen25vl_lm.h"

#include "tokenizer.h"
#include "zimage_dit.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <numeric>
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

/* the relative error and the largest difference of two vectors */
static void compare(const std::vector<float>& got, const std::vector<float>& want, double& rel, double& worst) {
    double se = 0, sr = 0;
    worst = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double d = (double)got[i] - (double)want[i];
        se += d * d;
        sr += (double)want[i] * want[i];
        worst = std::max(worst, std::fabs(d));
    }
    rel = std::sqrt(se / (sr + 1e-30));
}

static int argmax(const std::vector<float>& v) { return (int)(std::max_element(v.begin(), v.end()) - v.begin()); }

static std::string trimmed(std::string s) {
    while (!s.empty() && (s.back() == '\n' || s.back() == ' ' || s.back() == '\r')) s.pop_back();
    while (!s.empty() && (s.front() == '\n' || s.front() == ' ' || s.front() == '\r')) s.erase(s.begin());
    return s;
}

int main(int argc, char** argv) {
    const std::string shard1 = argc > 1 ? argv[1] : "/home/agent/ocr-models/nanonets-ocr2-3b/model-00001-of-00002.safetensors";
    const std::string shard2 = argc > 2 ? argv[2] : "/home/agent/ocr-models/nanonets-ocr2-3b/model-00002-of-00002.safetensors";
    const std::string ref = argc > 3 ? argv[3] : "/data/ocr-ref/nanonets-doc-lm";
    std::vector<int32_t> ids32, grid, pos32;
    std::vector<float> vis, emb, want_logits;
    if (!read_all(ref + "/ids.i32", ids32) || !read_all(ref + "/grid.i32", grid) || !read_all(ref + "/pos.i32", pos32) ||
        !read_all(ref + "/vis_merged.f32", vis) || !read_all(ref + "/emb.f32", emb) || !read_all(ref + "/logits_last.f32", want_logits)) {
        printf("[FAIL] the oracle's files in %s\n", ref.c_str());
        return 1;
    }
    const int gh = grid[1], gw = grid[2];
    const int T = (int)ids32.size(), M = (gh / 2) * (gw / 2), D = qwen25vl::LM_HIDDEN, V = qwen25vl::LM_VOCAB;
    std::vector<int> ids(ids32.begin(), ids32.end());
    if (pos32.size() != (size_t)3 * T || emb.size() != (size_t)T * D || want_logits.size() != (size_t)V || vis.size() != (size_t)M * D) {
        printf("[FAIL] the oracle's sizes (T %d, M %d)\n", T, M);
        return 1;
    }
    printf("prompt: %d tokens, %d image tokens (%d x %d patches)\n", T, M, gh, gw);
    int fails = 0;

    /* 1. the M-RoPE positions: exact against get_rope_index */
    {
        std::vector<int> pos;
        const bool built = qwen25vl::mrope_positions(ids, gh, gw, pos);
        size_t bad = 0;
        for (size_t i = 0; built && i < pos.size(); ++i) bad += pos[i] != pos32[i];
        const bool ok = built && bad == 0;
        printf("[%s] the M-RoPE positions: %zu of %zu differ from get_rope_index\n", ok ? "PASS" : "FAIL", bad, pos.size());
        fails += !ok;
    }

    zimage::SafeTensors st1(shard1), st2(shard2);
    if (!st1.ok() || !st2.ok() || !st1.register_device() || !st2.register_device()) {
        printf("[FAIL] the checkpoint: %s %s\n", st1.error().c_str(), st2.error().c_str());
        return 1;
    }
    /* the cache: the prompt and the answer's 512 tokens at most */
    qwen25vl::Lm lm(st1, st2, T + 520);
    if (!lm.ok()) {
        printf("[FAIL] the language model's weights\n");
        return 1;
    }

    /* 2. the input embeddings: the table's rows, the image pads taking the vision tower's merged tokens */
    {
        std::vector<float> got((size_t)T * D);
        const bool built = lm.embed(ids, vis.data(), M, got.data());
        double rel = 0, worst = 0;
        if (built) compare(got, emb, rel, worst);
        const bool ok = built && rel < 1e-6;
        printf("[%s] the input embeddings: relative %.3g, largest difference %.3g\n", ok ? "PASS" : "FAIL", rel, worst);
        fails += !ok;
    }

    /* 3. the prefill: the oracle's embeddings and positions in, the last row's logits out */
    std::vector<float> prefill_logits(V);
    {
        const std::vector<int> pos(pos32.begin(), pos32.end());
        const auto t0 = std::chrono::steady_clock::now();
        const bool done = lm.prefill(emb.data(), T, pos, prefill_logits.data());
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("       the prefill: %d rows in %.2f s\n", T, secs);
        if (!done) {
            printf("[FAIL] the prefill\n");
            return 1;
        }
        double rel = 0, worst = 0;
        compare(prefill_logits, want_logits, rel, worst);
        const int top = argmax(prefill_logits), want_top = argmax(want_logits);
        /* the five largest in each: the same set, or a near tie at the boundary */
        std::vector<int> a(V), b(V);
        std::iota(a.begin(), a.end(), 0);
        b = a;
        std::partial_sort(a.begin(), a.begin() + 5, a.end(), [&](int x, int y) { return prefill_logits[x] > prefill_logits[y]; });
        std::partial_sort(b.begin(), b.begin() + 5, b.end(), [&](int x, int y) { return want_logits[x] > want_logits[y]; });
        int shared = 0;
        for (int i = 0; i < 5; ++i)
            for (int j = 0; j < 5; ++j) shared += a[i] == b[j];
        const bool ok = rel < 1e-3 && top == want_top;
        printf("[%s] the last row's logits: relative %.3g, largest difference %.3g; top token %d (the oracle's %d), top 5 shared %d of 5\n",
               ok ? "PASS" : "FAIL", rel, worst, top, want_top, shared);
        fails += !ok;
    }

    /* 4. the greedy transcription: each token's row through the cache (its M-RoPE position counts on from the prompt's last), the
     * argmax of its logits, until the end token; the text decoded with the Qwen vocabulary, against the oracle's answer */
    {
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
        if (!tok || want_text.empty()) {
            printf("[FAIL] the tokenizer or the oracle's answer\n");
            return 1;
        }
        std::vector<int> out_ids;
        std::vector<float> row((size_t)D), logits(V);
        int next = argmax(prefill_logits);
        int p = *std::max_element(pos32.begin(), pos32.end()) + 1;
        const auto t0 = std::chrono::steady_clock::now();
        bool stepped = true;
        for (int n = 0; n < 512 && next != qwen25vl::EOS; ++n) {
            out_ids.push_back(next);
            if (!lm.embed({next}, nullptr, 0, row.data())) {
                stepped = false;
                break;
            }
            const int p3[3] = {p, p, p};
            ++p;
            if (!lm.step(row.data(), p3, logits.data())) {
                stepped = false;
                break;
            }
            next = argmax(logits);
        }
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (!stepped) {
            printf("[FAIL] the decode step\n");
            return 1;
        }
        std::vector<char> buf(1 << 17);
        const int n = tokenizer_decode(tok, out_ids.data(), (int)out_ids.size(), buf.data(), (int)buf.size());
        const std::string got_text = n < 0 ? std::string() : std::string(buf.data(), (size_t)n);
        tokenizer_free(tok);
        const bool same = trimmed(got_text) == trimmed(want_text);
        printf("       %zu tokens in %.2f s (%.1f ms a token)\n", out_ids.size(), secs, 1000.0 * secs / std::max<size_t>(1, out_ids.size()));
        printf("[%s] the transcription: %s the oracle's answer (%zu characters)\n", same ? "PASS" : "FAIL", same ? "the same as" : "differs from",
               trimmed(want_text).size());
        if (!same) {
            size_t i = 0;
            while (i < got_text.size() && i < want_text.size() && got_text[i] == want_text[i]) ++i;
            printf("       first difference at character %zu\n", i);
        }
        fails += !same;
    }

    printf("%s\n", fails ? "FAILED" : "ALL PASS");
    return fails ? 1 : 0;
}
