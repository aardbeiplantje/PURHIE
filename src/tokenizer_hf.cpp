// tokenizer_hf.cpp -- tokenizer_load_hf_json (tokenizer.h): a Hugging Face tokenizer.json read into the engine's tokenizer.
// The file is parsed whole into a small JSON tree (the vocabulary and merges are most of it). The fields the encoding
// depends on are checked, and a file with a part the engine does not implement is refused, not approximated.

#include "tokenizer.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {

// The llama3 pre-tokenizer's regex, as tokenizer.json writes it (the Split of its pre_tokenizer)
const char kLlama3Regex[] =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

// ---- JSON

struct Json {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;  // in file order

    const Json* get(const char* key) const {
        for (const auto& kv : obj)
            if (kv.first == key) return &kv.second;
        return nullptr;
    }
};

void append_utf8(std::string& out, unsigned cp) {
    if (cp < 0x80) {
        out += (char)cp;
    } else if (cp < 0x800) {
        out += (char)(0xC0 | (cp >> 6));
        out += (char)(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += (char)(0xE0 | (cp >> 12));
        out += (char)(0x80 | ((cp >> 6) & 0x3F));
        out += (char)(0x80 | (cp & 0x3F));
    } else {
        out += (char)(0xF0 | (cp >> 18));
        out += (char)(0x80 | ((cp >> 12) & 0x3F));
        out += (char)(0x80 | ((cp >> 6) & 0x3F));
        out += (char)(0x80 | (cp & 0x3F));
    }
}

class JsonParser {
public:
    JsonParser(const char* begin, const char* end) : begin_(begin), p_(begin), end_(end) {}

    // The whole text must be one value
    bool parse(Json& out) {
        out = value(0);
        ws();
        if (ok_ && p_ != end_) fail("trailing data");
        return ok_;
    }
    const std::string& error() const { return err_; }

private:
    const char* begin_;
    const char* p_;
    const char* end_;
    bool ok_ = true;
    std::string err_;

    void fail(const char* what) {
        if (!ok_) return;
        ok_ = false;
        err_ = std::string(what) + " at byte " + std::to_string(p_ - begin_);
    }
    void ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\n' || *p_ == '\r' || *p_ == '\t')) ++p_;
    }
    bool lit(const char* s) {
        const size_t n = strlen(s);
        if ((size_t)(end_ - p_) < n || memcmp(p_, s, n) != 0) return false;
        p_ += n;
        return true;
    }
    // The four hex digits after \u, as a code unit
    bool hex4(unsigned& cp) {
        if (end_ - p_ < 4) { fail("bad \\u escape"); return false; }
        cp = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = p_[i];
            unsigned d;
            if (c >= '0' && c <= '9') d = (unsigned)(c - '0');
            else if (c >= 'a' && c <= 'f') d = (unsigned)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') d = (unsigned)(c - 'A' + 10);
            else { fail("bad \\u escape"); return false; }
            cp = cp * 16 + d;
        }
        p_ += 4;
        return true;
    }
    bool string(std::string& out) {
        if (p_ >= end_ || *p_ != '"') { fail("expected a string"); return false; }
        ++p_;
        while (p_ < end_ && *p_ != '"') {
            const unsigned char c = (unsigned char)*p_;
            if (c < 0x20) { fail("control character in a string"); return false; }
            if (c != '\\') { out += (char)c; ++p_; continue; }
            if (end_ - p_ < 2) { fail("bad escape"); return false; }
            const char e = p_[1];
            p_ += 2;
            switch (e) {
            case '"': out += '"'; break;
            case '\\': out += '\\'; break;
            case '/': out += '/'; break;
            case 'b': out += '\b'; break;
            case 'f': out += '\f'; break;
            case 'n': out += '\n'; break;
            case 'r': out += '\r'; break;
            case 't': out += '\t'; break;
            case 'u': {
                unsigned cp;
                if (!hex4(cp)) return false;
                if (cp >= 0xDC00 && cp < 0xE000) { fail("unpaired surrogate"); return false; }
                if (cp >= 0xD800 && cp < 0xDC00) {  // a high surrogate: the low one must follow
                    unsigned lo;
                    if (end_ - p_ < 2 || p_[0] != '\\' || p_[1] != 'u') { fail("unpaired surrogate"); return false; }
                    p_ += 2;
                    if (!hex4(lo)) return false;
                    if (lo < 0xDC00 || lo >= 0xE000) { fail("unpaired surrogate"); return false; }
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                }
                append_utf8(out, cp);
                break;
            }
            default: fail("bad escape"); return false;
            }
        }
        if (p_ >= end_) { fail("unterminated string"); return false; }
        ++p_;  // the closing quote
        return true;
    }
    Json value(int depth) {
        Json j;
        ws();
        if (depth > 64) { fail("nested too deep"); return j; }
        if (p_ >= end_) { fail("unexpected end"); return j; }
        switch (*p_) {
        case '{': {
            j.kind = Json::Obj;
            ++p_;
            ws();
            if (p_ < end_ && *p_ == '}') { ++p_; return j; }
            for (;;) {
                ws();
                std::string key;
                if (!string(key)) return j;
                ws();
                if (p_ >= end_ || *p_ != ':') { fail("expected ':'"); return j; }
                ++p_;
                Json v = value(depth + 1);
                if (!ok_) return j;
                j.obj.emplace_back(std::move(key), std::move(v));
                ws();
                if (p_ < end_ && *p_ == ',') { ++p_; continue; }
                if (p_ < end_ && *p_ == '}') { ++p_; return j; }
                fail("expected ',' or '}'");
                return j;
            }
        }
        case '[': {
            j.kind = Json::Arr;
            ++p_;
            ws();
            if (p_ < end_ && *p_ == ']') { ++p_; return j; }
            for (;;) {
                Json v = value(depth + 1);
                if (!ok_) return j;
                j.arr.push_back(std::move(v));
                ws();
                if (p_ < end_ && *p_ == ',') { ++p_; continue; }
                if (p_ < end_ && *p_ == ']') { ++p_; return j; }
                fail("expected ',' or ']'");
                return j;
            }
        }
        case '"':
            j.kind = Json::Str;
            string(j.str);
            return j;
        case 't':
            if (lit("true")) { j.kind = Json::Bool; j.b = true; } else fail("bad literal");
            return j;
        case 'f':
            if (lit("false")) j.kind = Json::Bool; else fail("bad literal");
            return j;
        case 'n':
            if (lit("null")) j.kind = Json::Null; else fail("bad literal");
            return j;
        default: {
            const char* s = p_;
            while (p_ < end_ && ((*p_ >= '0' && *p_ <= '9') || *p_ == '-' || *p_ == '+' || *p_ == '.' || *p_ == 'e' || *p_ == 'E'))
                ++p_;
            const std::string tok(s, p_ - s);
            char* e = nullptr;
            j.num = strtod(tok.c_str(), &e);
            if (tok.empty() || e != tok.c_str() + tok.size()) { fail("bad number"); return j; }
            j.kind = Json::Num;
            return j;
        }
        }
    }
};

// ---- the checks: each returns nullptr, or the reason the file is refused

// A boolean field with this value, or absent when HF's default is that value
bool bool_is(const Json* j, bool want, bool dflt) {
    if (!j) return want == dflt;
    return j->kind == Json::Bool && j->b == want;
}

bool null_or_absent(const Json* j) { return !j || j->kind == Json::Null; }

bool is_type(const Json& j, const char* type) {
    const Json* t = j.kind == Json::Obj ? j.get("type") : nullptr;
    return t && t->kind == Json::Str && t->str == type;
}

bool str_is(const Json* j, const char* s) { return j && j->kind == Json::Str && j->str == s; }

const char* check_pre_tokenizer(const Json* pt) {
    if (!pt || !is_type(*pt, "Sequence")) return "pre_tokenizer is not a Sequence";
    const Json* parts = pt->get("pretokenizers");
    if (!parts || parts->kind != Json::Arr || parts->arr.size() != 2) return "pre_tokenizer does not have two parts";
    const Json& split = parts->arr[0];
    const Json* pattern = split.kind == Json::Obj ? split.get("pattern") : nullptr;
    const Json* rx = pattern && pattern->kind == Json::Obj ? pattern->get("Regex") : nullptr;
    if (!is_type(split, "Split") || !str_is(rx, kLlama3Regex) || !str_is(split.get("behavior"), "Isolated") ||
        !bool_is(split.get("invert"), false, false))
        return "pre_tokenizer's Split is not the llama3 regex";
    const Json& bl = parts->arr[1];
    if (!is_type(bl, "ByteLevel") || !bool_is(bl.get("use_regex"), false, true) ||
        !bool_is(bl.get("add_prefix_space"), false, true))
        return "pre_tokenizer's ByteLevel is not the llama3 one (use_regex and add_prefix_space false)";
    return nullptr;
}

const char* build(const Json& doc, std::vector<std::string>& vocab, std::vector<std::string>& merges,
                  std::vector<int>& added_ids, std::vector<uint8_t>& added_special) {
    if (doc.kind != Json::Obj) return "not a JSON object";
    const Json* norm = doc.get("normalizer");
    if (!null_or_absent(norm)) return "has a normalizer (not implemented)";
    if (const char* why = check_pre_tokenizer(doc.get("pre_tokenizer"))) return why;

    const Json* model = doc.get("model");
    if (!model || !is_type(*model, "BPE")) return "model is not BPE";
    if (!bool_is(model->get("ignore_merges"), true, false)) return "model does not have ignore_merges (llama3's whole-word rule)";
    if (!bool_is(model->get("byte_fallback"), false, false)) return "model has byte_fallback (not implemented)";
    if (!null_or_absent(model->get("continuing_subword_prefix")) || !null_or_absent(model->get("end_of_word_suffix")))
        return "model has a subword prefix or suffix (not implemented)";

    const Json* jv = model->get("vocab");
    if (!jv || jv->kind != Json::Obj || jv->obj.empty()) return "model has no vocab";
    const size_t n = jv->obj.size();
    vocab.assign(n, std::string());
    std::vector<bool> seen(n, false);
    for (const auto& kv : jv->obj) {
        if (kv.second.kind != Json::Num) return "vocab id is not a number";
        const double d = kv.second.num;
        if (!(d >= 0 && d < (double)n) || d != (double)(size_t)d) return "vocab ids are not 0 to n-1";
        const size_t id = (size_t)d;
        if (seen[id]) return "vocab id used twice";
        if (kv.first.find('\0') != std::string::npos) return "vocab has a NUL byte";
        seen[id] = true;
        vocab[id] = kv.first;
    }

    const Json* jm = model->get("merges");
    if (!jm || jm->kind != Json::Arr) return "model has no merges";
    merges.clear();
    merges.reserve(jm->arr.size());
    for (const Json& m : jm->arr) {
        std::string left, right;
        if (m.kind == Json::Arr && m.arr.size() == 2 && m.arr[0].kind == Json::Str && m.arr[1].kind == Json::Str) {
            left = m.arr[0].str;
            right = m.arr[1].str;
        } else if (m.kind == Json::Str) {
            const size_t sp = m.str.find(' ');
            if (sp == std::string::npos || m.str.find(' ', sp + 1) != std::string::npos) return "merge is not a pair";
            left = m.str.substr(0, sp);
            right = m.str.substr(sp + 1);
        } else {
            return "merge is not a pair";
        }
        if (left.empty() || right.empty() || left.find(' ') != std::string::npos || right.find(' ') != std::string::npos)
            return "merge token is empty or has a space";
        merges.push_back(left + " " + right);
    }

    const Json* aj = doc.get("added_tokens");
    if (!aj || aj->kind != Json::Arr) return "no added_tokens array";
    for (const Json& a : aj->arr) {
        if (a.kind != Json::Obj) return "added token is not an object";
        const Json* id = a.get("id");
        const Json* content = a.get("content");
        if (!id || id->kind != Json::Num || !content || content->kind != Json::Str) return "added token has no id or content";
        const double d = id->num;
        if (!(d >= 0 && d < (double)n) || d != (double)(size_t)d) return "added token id is outside the vocab";
        const size_t aid = (size_t)d;
        if (vocab[aid] != content->str) return "added token text differs from its vocab entry";
        if (!bool_is(a.get("normalized"), false, false) || !bool_is(a.get("lstrip"), false, false) ||
            !bool_is(a.get("rstrip"), false, false) || !bool_is(a.get("single_word"), false, false))
            return "added token has normalized, lstrip, rstrip or single_word (not implemented)";
        const Json* sp = a.get("special");
        added_ids.push_back((int)aid);
        added_special.push_back(sp && sp->kind == Json::Bool && sp->b ? 1 : 0);
    }
    return nullptr;
}

bool read_file(const char* path, std::string& out) {
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    char buf[1 << 16];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) out.append(buf, n);
    const bool ok = !ferror(f);
    fclose(f);
    return ok;
}

}  // namespace

extern "C" {

tokenizer_t* tokenizer_load_hf_json(const char* path) {
    if (!path) return nullptr;
    std::string text;
    if (!read_file(path, text)) {
        fprintf(stderr, "tokenizer.json: cannot read %s\n", path);
        return nullptr;
    }
    Json doc;
    JsonParser parser(text.data(), text.data() + text.size());
    if (!parser.parse(doc)) {
        fprintf(stderr, "tokenizer.json: %s: %s\n", path, parser.error().c_str());
        return nullptr;
    }
    std::vector<std::string> vocab, merges;
    std::vector<int> added_ids;
    std::vector<uint8_t> added_special;
    if (const char* why = build(doc, vocab, merges, added_ids, added_special)) {
        fprintf(stderr, "tokenizer.json: %s: %s\n", path, why);
        return nullptr;
    }
    std::vector<const char*> vp, mp;
    vp.reserve(vocab.size());
    for (const std::string& s : vocab) vp.push_back(s.c_str());
    mp.reserve(merges.size());
    for (const std::string& s : merges) mp.push_back(s.c_str());
    return tokenizer_create_llama3(vp.data(), vp.size(), mp.data(), mp.size(), added_ids.data(), added_special.data(),
                                   added_ids.size());
}

}  // extern "C"
