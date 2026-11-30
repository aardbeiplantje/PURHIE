// logprobs_verify -- the log-probabilities of the emitted tokens (inference_gen_options.logprobs, inference_last_logprobs,
// inference_stream_last_logprobs). Each record is checked against a reference computed here from the raw logits of
// its own position: the sequence is re-prefilled with the prompt and the tokens before it, and the reference is the
// log-softmax of inference_get_logits in double, with the top tokens by sorting.
//
//   logprobs_verify <model.gguf>
//
// Checks (greedy, a short prompt, 12 tokens):
//   - each record's token is the emitted one, its logprob and its top alternatives (ids and values, in order) match the
//     reference of that position, and the top is sorted with the greedy token first;
//   - the tokens come out the same with logprobs on and off;
//   - a stream (inference_stream_begin / step) gives the same tokens, and the same records as generate.

#include "inference.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

namespace {

constexpr int kTop = 5;
constexpr int kGen = 12;
constexpr double kTol = 1e-4;

struct Collect {
    inference_model_t* m = nullptr;
    std::vector<inference_logprobs_t> lp;
    bool missing = false;
};

// on_token: the record of the token just emitted (called before the next one)
int on_token(void* user, int32_t token, const char*, int) {
    if (token < 0) return 0;  // the final call delivers held-back text: no token
    Collect* c = static_cast<Collect*>(user);
    inference_logprobs_t r{};
    if (inference_last_logprobs(c->m, &r) != 0 || r.token != token) {
        c->missing = true;
        return 1;
    }
    c->lp.push_back(r);
    return 0;
}

// The reference for a position: the log-softmax of its logits, the top kTop tokens (descending)
struct Reference {
    std::vector<float> lg;
    std::vector<int> order;  // the vocabulary by logit, descending (the top kTop first)
    double lse = 0.0;
    double lp(int32_t t) const { return (double)lg[t] - lse; }
};

// The reference for the position the sequence is at: the logits of its last decoded token
bool reference_now(inference_model_t* m, int V, Reference* ref) {
    std::vector<int> ids(V);
    std::iota(ids.begin(), ids.end(), 0);
    ref->lg.assign(V, 0.0f);
    if (inference_get_logits(m, ids.data(), ref->lg.data()) != 0) {
        fprintf(stderr, "get_logits failed: %s\n", inference_get_last_error());
        return false;
    }
    double mx = ref->lg[0];
    for (float v : ref->lg) mx = std::max(mx, (double)v);
    double sum = 0.0;
    for (float v : ref->lg) sum += std::exp((double)v - mx);
    ref->lse = mx + std::log(sum);
    ref->order.resize(V);
    std::iota(ref->order.begin(), ref->order.end(), 0);
    std::partial_sort(ref->order.begin(), ref->order.begin() + kTop, ref->order.end(),
                      [&](int a, int b) { return ref->lg[a] > ref->lg[b] || (ref->lg[a] == ref->lg[b] && a < b); });
    return true;
}

// Does a record match the reference of its position? Prints the first difference.
bool matches(const inference_logprobs_t& r, const Reference& ref, bool greedy, const char* what, int index) {
    auto fail = [&](const char* why) {
        fprintf(stderr, "%s %d: %s (token %d, logprob %.6f, reference %.6f)\n", what, index, why, r.token, r.logprob,
                ref.lp(r.token));
        return false;
    };
    if (greedy && r.token != ref.order[0]) return fail("not the greedy token");
    if (std::fabs((double)r.logprob - ref.lp(r.token)) > kTol) return fail("logprob differs");
    if (r.n_top != kTop) return fail("the top alternatives are missing");
    for (int j = 0; j < kTop; ++j) {
        const double want = ref.lp(ref.order[j]);
        const double got = (double)r.top_logprobs[j];
        if (std::fabs(got - want) > kTol) return fail("a top alternative's logprob differs");
        // the id must carry that logit (ties may order differently)
        if (std::fabs((double)ref.lg[r.top_ids[j]] - (double)ref.lg[ref.order[j]]) > 0.0) return fail("a top alternative's id differs");
        if (j > 0 && r.top_logprobs[j] > r.top_logprobs[j - 1]) return fail("the top alternatives are not sorted");
    }
    if (greedy && r.top_ids[0] != r.token) return fail("the greedy token is not the top alternative");
    return true;
}

// Every record of a generation against the reference of its own position: the logits generate computed (one prefill of
// the prompt, then one decode step per token; a single prefill of the whole prefix differs in the last bits on Qwen3)
bool records_match(inference_model_t* m, int V, const std::vector<int32_t>& prompt, const std::vector<int32_t>& toks,
                   const std::vector<inference_logprobs_t>& lp, bool greedy, const char* what) {
    if (lp.size() != toks.size()) {
        fprintf(stderr, "%s: %zu records for %zu tokens\n", what, lp.size(), toks.size());
        return false;
    }
    inference_reset(m);
    if (inference_prefill(m, prompt.data(), (int)prompt.size()) != 0) {
        fprintf(stderr, "prefill failed: %s\n", inference_get_last_error());
        return false;
    }
    for (size_t i = 0; i < toks.size(); ++i) {
        Reference ref;
        if (!reference_now(m, V, &ref) || !matches(lp[i], ref, greedy, what, (int)i)) return false;
        if (i + 1 < toks.size()) {
            int next = -1;
            if (inference_decode_token(m, toks[i], &next) != 0) {
                fprintf(stderr, "decode failed: %s\n", inference_get_last_error());
                return false;
            }
        }
    }
    return true;
}

bool same_record(const inference_logprobs_t& a, const inference_logprobs_t& b) {
    if (a.token != b.token || a.n_top != b.n_top || std::fabs(a.logprob - b.logprob) > 1e-6f) return false;
    for (int j = 0; j < a.n_top; ++j)
        if (a.top_ids[j] != b.top_ids[j] || std::fabs(a.top_logprobs[j] - b.top_logprobs[j]) > 1e-6f) return false;
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: logprobs_verify <model.gguf>\n");
        return 2;
    }
    inference_model_t* m = inference_load_model(argv[1]);
    if (!m || inference_kv_cache_init(m, 4096) != 0) {
        fprintf(stderr, "setup failed: %s\n", inference_get_last_error());
        return 1;
    }
    const int V = inference_vocab_size(m);
    int n = 0;
    int32_t* raw = inference_tokenize(m, "The capital of France is", &n);
    std::vector<int32_t> prompt(raw, raw + n);
    inference_free_tokens(raw, n);

    // greedy generation with the logprobs
    inference_gen_options o = inference_gen_default_options();
    o.sampler.temperature = 0.0f;
    o.max_new_tokens = kGen;
    o.logprobs = 1;
    o.logprob_top = kTop;
    Collect c;
    c.m = m;
    o.on_token = on_token;
    o.user = &c;
    std::vector<int32_t> out(kGen);
    int n_out = 0;
    inference_stop_reason why = INFERENCE_STOP_NONE;
    inference_reset(m);
    if (inference_generate_stream(m, prompt.data(), n, &o, out.data(), kGen, &n_out, &why) != 0 || c.missing) {
        fprintf(stderr, "generate failed: %s\n", inference_get_last_error());
        return 1;
    }
    out.resize(n_out);
    bool ok = n_out > 0 && (int)c.lp.size() == n_out;
    if (!ok) fprintf(stderr, "records: %zu for %d tokens\n", c.lp.size(), n_out);

    if (ok) ok = records_match(m, V, prompt, out, c.lp, true, "generate");
    printf("generate: %d tokens, each record against its position's reference: %s\n", n_out, ok ? "ok" : "FAILED");

    // sampled (temperature 0.9, top-k 40): most picks are not the argmax, and their logprobs are still the raw
    // distribution's
    if (ok) {
        Collect s;
        s.m = m;
        inference_gen_options so = o;
        so.sampler.temperature = 0.9f;
        so.sampler.top_k = 40;
        so.sampler.seed = 7;
        so.on_token = on_token;
        so.user = &s;
        std::vector<int32_t> sampled(kGen);
        int n_s = 0;
        inference_reset(m);
        if (inference_generate_stream(m, prompt.data(), n, &so, sampled.data(), kGen, &n_s, &why) != 0 || s.missing) {
            fprintf(stderr, "sampled generate failed: %s\n", inference_get_last_error());
            return 1;
        }
        sampled.resize(n_s);
        int off_argmax = 0;
        for (const inference_logprobs_t& r : s.lp) off_argmax += r.top_ids[0] != r.token;
        ok = records_match(m, V, prompt, sampled, s.lp, false, "sampled");
        printf("sampled: %d tokens (%d not the argmax), each record against its reference: %s\n", n_s, off_argmax,
               ok ? "ok" : "FAILED");
    }

    // the same tokens with the logprobs off
    if (ok) {
        inference_gen_options off = o;
        off.logprobs = 0;
        off.logprob_top = 0;
        off.on_token = nullptr;
        off.user = nullptr;
        std::vector<int32_t> plain(kGen);
        int n_plain = 0;
        inference_reset(m);
        if (inference_generate_stream(m, prompt.data(), n, &off, plain.data(), kGen, &n_plain, &why) != 0) {
            fprintf(stderr, "generate (off) failed: %s\n", inference_get_last_error());
            return 1;
        }
        plain.resize(n_plain);
        ok = plain == out;
        if (!ok) fprintf(stderr, "logprobs changed the tokens\n");
        inference_logprobs_t none{};
        if (inference_last_logprobs(m, &none) == 0) {
            fprintf(stderr, "a generation without logprobs left a record\n");
            ok = false;
        }
        printf("logprobs off: the same %d tokens: %s\n", n_plain, ok ? "ok" : "FAILED");
    }

    // a stream: the same tokens, and the same records
    std::vector<inference_logprobs_t> stream_lp;
    if (ok) {
        inference_gen_options so = o;
        so.on_token = nullptr;
        so.user = nullptr;
        inference_reset(m);
        inference_stream_t* st = inference_stream_begin(m, prompt.data(), n, &so);
        if (!st) {
            fprintf(stderr, "stream_begin failed: %s\n", inference_get_last_error());
            return 1;
        }
        std::vector<int32_t> toks;
        for (;;) {
            int32_t tok = -1;
            const char* text = nullptr;
            int text_len = 0;
            inference_stop_reason reason = INFERENCE_STOP_NONE;
            const int rc = inference_stream_step(st, &tok, &text, &text_len, &reason);
            if (rc < 0) {
                fprintf(stderr, "stream_step failed: %s\n", inference_get_last_error());
                ok = false;
                break;
            }
            if (tok >= 0) {
                inference_logprobs_t r{};
                if (inference_stream_last_logprobs(st, &r) != 0 || r.token != tok) {
                    fprintf(stderr, "stream: no record for token %d\n", tok);
                    ok = false;
                    break;
                }
                toks.push_back(tok);
                stream_lp.push_back(r);
            }
            if (rc == 0) break;
        }
        inference_stream_free(st);
        ok = ok && toks == out && stream_lp.size() == c.lp.size();
        for (size_t i = 0; ok && i < stream_lp.size(); ++i) ok = same_record(stream_lp[i], c.lp[i]);
        if (!ok) fprintf(stderr, "stream differs from generate\n");
        printf("stream: the same %zu tokens and records: %s\n", toks.size(), ok ? "ok" : "FAILED");
    }

    inference_kv_cache_free(m);
    inference_free_model(m);
    printf("logprobs_verify: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
