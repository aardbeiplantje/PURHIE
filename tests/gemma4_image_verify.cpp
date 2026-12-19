/* Gemma 4's language model with one picture in the prompt, against transformers (tools/gemma4_text_image_ref.py).
 *
 *   gemma4_image_verify MODEL.gguf REF_DIR SOFT_TOKENS.f32
 *
 * REF_DIR is the text reference (input_ids.txt, image_positions.txt, logits_last.f32, greedy.txt). SOFT_TOKENS.f32 is the
 * tower's output for the same picture ([256][2816] floats: the rows that replace the image tokens). The prompt goes
 * through the engine as one prefill, with the image rows set by inference_set_mm; the last logits are compared with the
 * reference's, and 16 greedy tokens are decoded and compared with the reference's. Use the BF16 GGUF for a tight
 * comparison (the quantized ones differ from the reference by their weights). Exit 0 on pass. */
#include "inference.h"
#include "qwen_model.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

static bool read_floats(const std::string& path, std::vector<float>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    out.resize((size_t)f.tellg() / sizeof(float));
    f.seekg(0);
    f.read((char*)out.data(), (std::streamsize)(out.size() * sizeof(float)));
    return (bool)f;
}

static bool read_ints(const std::string& path, std::vector<int>& out) {
    std::ifstream f(path);
    if (!f) return false;
    for (int v; f >> v;) out.push_back(v);
    return true;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s MODEL.gguf REF_DIR SOFT_TOKENS.f32\n", argv[0]);
        return 2;
    }
    const std::string ref = argv[2];
    std::vector<int> ids, pos;
    std::vector<float> soft, ref_logits;
    if (!read_ints(ref + "/input_ids.txt", ids) || !read_ints(ref + "/image_positions.txt", pos) || pos.size() != 2 ||
        !read_floats(ref + "/logits_last.f32", ref_logits) || !read_floats(argv[3], soft)) {
        std::fprintf(stderr, "cannot read the reference in %s or %s\n", ref.c_str(), argv[3]);
        return 2;
    }
    std::vector<int> greedy_ref;
    read_ints(ref + "/greedy.txt", greedy_ref);  // (the first line: the ids; the text follows, not read)
    const int base = pos[0], nimg = pos[1];

    inference_model_t* m = inference_load_model(argv[1]);
    if (!m) {
        std::fprintf(stderr, "load failed: %s\n", inference_get_last_error());
        return 1;
    }
    if (inference_kv_cache_init(m, 4096) != 0) {
        std::fprintf(stderr, "kv init: %s\n", inference_get_last_error());
        return 1;
    }
    qwen_model_t* q = inference_get_qwen_model(m);
    const int E = inference_hidden_size(m), V = inference_vocab_size(m);
    if ((int)soft.size() != nimg * E || (int)ref_logits.size() != V) {
        std::fprintf(stderr, "soft tokens %zu floats (want %d x %d), reference logits %zu (vocab %d)\n", soft.size(),
                     nimg, E, ref_logits.size(), V);
        return 2;
    }

    // the image rows: the soft tokens at base .. base + nimg - 1 (the processor's image block)
    const int n = (int)ids.size();
    std::vector<float> emb((size_t)n * E, 0.0f);
    std::vector<unsigned char> use((size_t)n, 0);
    for (int i = 0; i < nimg; i++) {
        std::copy(soft.begin() + (size_t)i * E, soft.begin() + (size_t)(i + 1) * E, emb.begin() + (size_t)(base + i) * E);
        use[base + i] = 1;
    }
    if (inference_set_mm(m, 0, n, emb.data(), use.data(), nullptr) != 0) {
        std::fprintf(stderr, "set_mm: %s\n", inference_get_last_error());
        return 1;
    }

    std::vector<float> logits(V);
    if (qwen_model_prefill(q, ids.data(), n, 0, logits.data()) != 0) {
        std::fprintf(stderr, "prefill: %s\n", qwen_model_last_error());
        return 1;
    }
    double maxd = 0, maxref = 0;
    int top_e = 0, top_r = 0;
    for (int i = 0; i < V; i++) {
        maxd = std::max(maxd, (double)std::fabs(logits[i] - ref_logits[i]));
        maxref = std::max(maxref, (double)std::fabs(ref_logits[i]));
        if (logits[i] > logits[top_e]) top_e = i;
        if (ref_logits[i] > ref_logits[top_r]) top_r = i;
    }
    std::printf("prefill of %d tokens (%d image rows at %d): logits max |d| %.4g of max |logit| %.4g; top-1 %d vs %d\n", n,
                nimg, base, maxd, maxref, top_e, top_r);

    // greedy decode of 16 tokens from the prefilled state
    std::vector<int> got;
    int tok = top_e, p = n;
    for (int k = 0; k < 16; k++) {
        got.push_back(tok);
        if (qwen_model_forward(q, tok, p, logits.data()) != 0) {
            std::fprintf(stderr, "decode: %s\n", qwen_model_last_error());
            return 1;
        }
        p++;
        tok = 0;
        for (int i = 1; i < V; i++)
            if (logits[i] > logits[tok]) tok = i;
    }
    int same = 0;
    for (size_t i = 0; i < got.size() && i < greedy_ref.size(); i++) same += got[i] == greedy_ref[i];
    std::printf("greedy: %d of %zu tokens equal the reference\n", same, greedy_ref.size() < got.size() ? greedy_ref.size() : got.size());

    const bool ok = top_e == top_r && same == (int)got.size();
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    inference_free_model(m);
    return ok ? 0 : 1;
}
