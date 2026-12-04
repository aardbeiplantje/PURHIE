// flux2_prompt_verify -- FLUX.2 dev's prompt (flux2::dev_chat_text, flux2::dev_prompt_ids) against diffusers' format_input and
// transformers' apply_chat_template on the Mistral-Small-3.1 files (tools/flux2_dev_prompt_ref.py).
//
//   flux2_prompt_verify <tokenizer.json> <ref.tsv> [ids.i32]
//
// ref.tsv: one line per prompt: <prompt hex> TAB <rendered text hex> TAB <n real> TAB <the n real ids>. The engine's text must be
// the rendered text, its n real the reference's, its real ids the reference's, and the pad after them out to 512.
// With ids.i32 (the stage check's, /data/flux2-dev-ref/text-b/ids.i32: int32 x 512), the stage check's prompt must give exactly
// those 512 ids.

#include "flux2_prompt.h"
#include "tokenizer.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static std::string unhex(const std::string& h) {
    std::string out;
    for (size_t i = 0; i + 1 < h.size(); i += 2) out += (char)std::stoi(h.substr(i, 2), nullptr, 16);
    return out;
}

static std::string join(const std::vector<int>& v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) s += (i ? " " : "") + std::to_string(v[i]);
    return s;
}

static const char kStagePrompt[] = "a red fox in the snow, watercolor, soft light; the fox looks left.";

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <tokenizer.json> <ref.tsv> [ids.i32]\n", argv[0]);
        return 2;
    }
    tokenizer_t* tok = tokenizer_load_hf_json(argv[1]);
    if (!tok) { fprintf(stderr, "tokenizer_load_hf_json failed\n"); return 1; }

    int n = 0, fail = 0;
    // the two special tokens the chat text is built from: <s> (BOS) and <pad>, by their ids in the file
    int probe[4];
    const bool bos_ok = tokenizer_encode(tok, "<s>", probe, 4) == 1 && probe[0] == 1;
    const bool pad_ok = tokenizer_encode(tok, "<pad>", probe, 4) == 1 && probe[0] == flux2::kDevPadId;
    ++n;
    if (!bos_ok || !pad_ok) {
        ++fail;
        printf("  [FAIL] <s> is not 1, or <pad> is not %d\n", flux2::kDevPadId);
    }

    std::ifstream f(argv[2]);
    if (!f) { fprintf(stderr, "cannot read %s\n", argv[2]); tokenizer_free(tok); return 1; }
    std::string line;
    while (std::getline(f, line)) {
        std::vector<std::string> fields;
        for (size_t p = 0, q; p <= line.size(); p = q + 1) {
            q = line.find('\t', p);
            if (q == std::string::npos) q = line.size();
            fields.push_back(line.substr(p, q - p));
        }
        if (fields.size() != 4) continue;
        const std::string prompt = unhex(fields[0]);
        const std::string want_text = unhex(fields[1]);
        const int want_n = std::stoi(fields[2]);
        std::vector<int> want_ids;
        std::istringstream ss(fields[3]);
        for (int id; ss >> id;) want_ids.push_back(id);

        std::vector<int> ids(flux2::kDevMaxTokens);
        const std::string text = flux2::dev_chat_text(prompt);
        const int got_n = flux2::dev_prompt_ids(tok, prompt, flux2::kDevMaxTokens, ids.data());
        bool ok = text == want_text && got_n == want_n && (int)want_ids.size() == want_n && got_n >= 0;
        for (int i = 0; ok && i < got_n; ++i) ok = ids[i] == want_ids[i];
        for (int i = got_n; ok && i < flux2::kDevMaxTokens; ++i) ok = ids[i] == flux2::kDevPadId;

        ++n;
        if (!ok) {
            ++fail;
            printf("  [FAIL] %zu-byte prompt, n real %d (ref %d)%s\n", prompt.size(), got_n, want_n,
                   text == want_text ? "" : ", text differs");
            if (text != want_text) {
                size_t d = 0;
                while (d < text.size() && d < want_text.size() && text[d] == want_text[d]) ++d;
                printf("      first difference at byte %zu\n", d);
            }
        }
    }

    if (argc > 3) {
        std::ifstream g(argv[3], std::ios::binary);
        std::vector<int32_t> stage(flux2::kDevMaxTokens);
        const bool read = g && (bool)g.read(reinterpret_cast<char*>(stage.data()), (std::streamsize)(stage.size() * 4));
        std::vector<int> ids(flux2::kDevMaxTokens);
        const int got_n = flux2::dev_prompt_ids(tok, kStagePrompt, flux2::kDevMaxTokens, ids.data());
        bool ok = read && got_n >= 0;
        for (int i = 0; ok && i < flux2::kDevMaxTokens; ++i) ok = ids[i] == stage[i];
        ++n;
        if (!ok) {
            ++fail;
            printf("  [FAIL] the stage check's prompt is not the stage check's ids (%s)\n", argv[3]);
            if (read && got_n >= 0) printf("      ours: %s\n", join(ids).substr(0, 200).c_str());
        } else {
            printf("  [PASS] the stage check's prompt gives the stage check's 512 ids (%d real)\n", got_n);
        }
    }

    tokenizer_free(tok);
    printf("%s (%d of %d checks failed)\n", fail ? "FAIL" : "PASS", fail, n);
    return fail || n == 0 ? 1 : 0;
}
