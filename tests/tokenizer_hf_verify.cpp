// tokenizer_hf_verify -- the Hugging Face tokenizer.json reader (tokenizer_load_hf_json) against the reference, on a fixed
// prompt corpus (FLUX.2 dev's text encoder, Mistral-Small-3.1's tokenizer.json).
//
//   tokenizer_hf_verify <tokenizer.json> <ref.tsv>
//
// ref.tsv comes from tools/gen_tokenizer_hf_ref.py: one line per prompt, <prompt as hex> TAB <reference ids>. Each prompt
// must encode to exactly the reference ids, and decoding those ids must give back the prompt bytes.

#include "tokenizer.h"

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

static std::string printable(const std::string& s) {
    std::string out;
    for (unsigned char c : s) {
        if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20 || c == 0x7F) { char b[8]; snprintf(b, sizeof(b), "\\x%02x", c); out += b; }
        else out += (char)c;
    }
    return out.size() > 48 ? out.substr(0, 45) + "..." : out;
}

static std::string join(const std::vector<int>& v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) s += (i ? " " : "") + std::to_string(v[i]);
    return s;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <tokenizer.json> <ref.tsv>\n", argv[0]);
        return 2;
    }
    tokenizer_t* tok = tokenizer_load_hf_json(argv[1]);
    if (!tok) { fprintf(stderr, "tokenizer_load_hf_json failed\n"); return 1; }
    printf("tokenizer_hf_verify: %s, vocab %zu\n", argv[1], tokenizer_vocab_size(tok));

    std::ifstream f(argv[2]);
    if (!f) { fprintf(stderr, "cannot read %s\n", argv[2]); tokenizer_free(tok); return 1; }
    int n = 0, fail = 0;
    std::string line;
    while (std::getline(f, line)) {
        const size_t tab = line.find('\t');
        if (tab == std::string::npos) continue;
        const std::string prompt = unhex(line.substr(0, tab));
        std::vector<int> want;
        std::istringstream ss(line.substr(tab + 1));
        for (int id; ss >> id;) want.push_back(id);

        // One token per byte at most (every byte is a token of its own at worst)
        std::vector<int> got(prompt.size() + 8);
        const int k = tokenizer_encode(tok, prompt.c_str(), got.data(), (int)got.size());
        got.resize(k < 0 ? 0 : k);
        const bool enc_ok = k >= 0 && got == want;

        std::string dec(prompt.size() * 4 + 64, '\0');
        const int dl = want.empty() ? 0 : tokenizer_decode(tok, want.data(), (int)want.size(), &dec[0], (int)dec.size());
        dec.resize(dl < 0 ? 0 : dl);
        const bool rt = dec == prompt;

        ++n;
        if (!enc_ok || !rt) {
            ++fail;
            printf("  [FAIL] %-48s %zu tokens%s\n", printable(prompt).c_str(), want.size(),
                   rt ? "" : "  (decode does not round-trip)");
            if (!enc_ok) printf("      ours: %s\n      ref:  %s\n", join(got).c_str(), join(want).c_str());
        }
    }
    tokenizer_free(tok);
    printf("%s (%d of %d prompts failed)\n", fail ? "FAIL" : "PASS", fail, n);
    return fail || n == 0 ? 1 : 0;
}
