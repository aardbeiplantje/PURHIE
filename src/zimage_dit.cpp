/* Z-Image-Turbo's diffusion transformer, host path: see zimage_dit.h. The formulas are the reference's
 * (diffusers' ZImageTransformer2DModel, the timestep embedder, the RMS norm, the patchify and the padding). */
#include "zimage_dit.h"
#include "sd_device.h"
#include "weights_pin.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <thread>
#include <utility>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace zimage {

namespace {

/* a minimal reader for the safetensors header: an object of {name: {dtype, shape, data_offsets}} and __metadata__ */
struct Json {
    const char* p;
    const char* end;
    bool ok = true;

    void ws() { while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p; }
    bool eat(char c) { ws(); if (p < end && *p == c) { ++p; return true; } return false; }
    std::string str() {
        std::string s;
        if (!eat('"')) { ok = false; return s; }
        while (p < end && *p != '"') {
            if (*p == '\\' && p + 1 < end) { ++p; }
            s.push_back(*p++);
        }
        if (p < end) ++p; else ok = false;
        return s;
    }
    double num() {
        ws();
        char* e = nullptr;
        double v = strtod(p, &e);
        if (e == p) { ok = false; return 0; }
        p = e;
        return v;
    }
    void skip() {  /* any value */
        ws();
        if (p >= end) { ok = false; return; }
        if (*p == '"') { str(); return; }
        if (*p == '{' || *p == '[') {
            char close = *p == '{' ? '}' : ']';
            ++p;
            ws();
            if (eat(close)) return;
            while (ok) {
                if (close == '}') { str(); eat(':'); }
                skip();
                if (eat(close)) return;
                if (!eat(',')) { ok = false; return; }
            }
            return;
        }
        if (strncmp(p, "true", 4) == 0) { p += 4; return; }
        if (strncmp(p, "false", 5) == 0) { p += 5; return; }
        if (strncmp(p, "null", 4) == 0) { p += 4; return; }
        num();
    }
};

inline float bf16_to_f32(uint16_t v) {
    const uint32_t bits = (uint32_t)v << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

}  // namespace

/* maps one safetensors file and adds its tensors to `into`, each tagged with its mapping's index in maps_ (so a sharded set's tensors
 * are all named). False, with error_ set, if the file cannot be read; nothing is added then */
bool SafeTensors::map_file(const std::string& path, std::map<std::string, Entry>& into) {
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) { error_ = path + ": cannot open"; return false; }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 8) { close(fd); error_ = path + ": too short"; return false; }
    const size_t size = (size_t)st.st_size;
    void* m = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (m == MAP_FAILED) { error_ = path + ": cannot map"; return false; }
    const uint8_t* base = (const uint8_t*)m;
    uint64_t n = 0;
    memcpy(&n, base, 8);
    if (n == 0 || n > size - 8) { munmap(m, size); error_ = path + ": bad header length"; return false; }
    const size_t data = 8 + (size_t)n;
    const size_t file = maps_.size();
    std::map<std::string, Entry> entries;
    Json j{(const char*)base + 8, (const char*)base + data};
    if (!j.eat('{')) { munmap(m, size); error_ = path + ": header is not an object"; return false; }
    while (j.ok && !j.eat('}')) {
        const std::string name = j.str();
        j.eat(':');
        if (name == "__metadata__") { j.skip(); }
        else {
            Entry e;
            e.file = file;
            if (!j.eat('{')) { j.ok = false; break; }
            while (j.ok && !j.eat('}')) {
                const std::string key = j.str();
                j.eat(':');
                if (key == "dtype") e.dtype = j.str();
                else if (key == "shape") {
                    if (!j.eat('[')) { j.ok = false; break; }
                    while (j.ok && !j.eat(']')) { e.shape.push_back((size_t)j.num()); j.eat(','); }
                } else if (key == "data_offsets") {
                    if (!j.eat('[')) { j.ok = false; break; }
                    e.begin = (size_t)j.num(); j.eat(',');
                    e.end = (size_t)j.num();
                    j.eat(']');
                } else j.skip();
                j.eat(',');
            }
            entries[name] = e;
        }
        j.eat(',');
    }
    if (!j.ok) { munmap(m, size); error_ = path + ": bad header"; return false; }
    maps_.push_back({base, size, data, path});
    for (const auto& kv : entries) into[kv.first] = kv.second;
    return true;
}

SafeTensors::SafeTensors(const std::string& path) {
    const std::string suffix = ".index.json";
    if (path.size() < suffix.size() || path.compare(path.size() - suffix.size(), suffix.size(), suffix) != 0) {
        map_file(path, t_);  /* one file */
        return;
    }
    /* a sharded set: the index's weight_map names each tensor's shard (a file in the index's directory) */
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) { error_ = path + ": cannot open"; return; }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0 || st.st_size > (1 << 26)) { close(fd); error_ = path + ": bad index size"; return; }
    std::string text((size_t)st.st_size, '\0');
    const ssize_t got = read(fd, &text[0], text.size());
    close(fd);
    if (got != (ssize_t)text.size()) { error_ = path + ": cannot read the index"; return; }
    std::vector<std::pair<std::string, std::string>> weight_map;  /* (tensor name, shard file name) */
    Json j{text.data(), text.data() + text.size()};
    if (!j.eat('{')) { error_ = path + ": index is not an object"; return; }
    while (j.ok && !j.eat('}')) {
        const std::string key = j.str();
        j.eat(':');
        if (key == "weight_map") {
            if (!j.eat('{')) { j.ok = false; break; }
            while (j.ok && !j.eat('}')) {
                const std::string name = j.str();
                j.eat(':');
                const std::string file = j.str();
                weight_map.push_back({name, file});
                j.eat(',');
            }
        } else j.skip();
        j.eat(',');
    }
    if (!j.ok || weight_map.empty()) { error_ = path + ": bad index"; return; }
    const size_t slash = path.find_last_of('/');
    const std::string dir = slash == std::string::npos ? std::string() : path.substr(0, slash + 1);
    std::map<std::string, bool> mapped;
    for (const auto& nf : weight_map) {
        if (mapped.count(nf.second)) continue;
        mapped[nf.second] = true;
        if (!map_file(dir + nf.second, t_)) { for (const Map& m : maps_) munmap((void*)m.base, m.size); maps_.clear(); t_.clear(); return; }
    }
    for (const auto& nf : weight_map)
        if (!t_.count(nf.first)) {
            error_ = nf.first + ": not in its shard " + nf.second;
            for (const Map& m : maps_) munmap((void*)m.base, m.size);
            maps_.clear();
            t_.clear();
            return;
        }
}

SafeTensors::~SafeTensors() {
    if (registered_)  // before the unmap: the registration's bytes are given back
        for (const Map& m : maps_) sddev::unregister_weights(m.base);
    for (const void* r : runs_) sddev::unregister_weights(r);
    for (const Map& m : maps_) munmap((void*)m.base, m.size);
}

bool SafeTensors::get(const std::string& name, std::vector<float>& out, std::vector<size_t>& shape) const {
    auto it = t_.find(name);
    if (it == t_.end()) return false;
    const Entry& e = it->second;
    const size_t n = e.end - e.begin;
    const uint8_t* src = at(e);
    if (e.dtype == "BF16") {
        out.resize(n / 2);
        for (size_t i = 0; i < n / 2; ++i) { uint16_t v; memcpy(&v, src + 2 * i, 2); out[i] = bf16_to_f32(v); }
    } else if (e.dtype == "F32") {
        out.resize(n / 4);
        memcpy(out.data(), src, n);
    } else {
        return false;
    }
    shape = e.shape;
    return true;
}

#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif

/* reads a mapping in before its registration: 16 MB pieces on several threads at once (the disk's queue kept full), each in 2 MB steps:
 * MADV_WILLNEED reads the step into single pages, MADV_POPULATE_READ waits for it and maps it. Populated alone, the file's faults ask
 * for large folios, and on a fragmented memory the kernel compacts for each one and fails, tens of GB free or not (2026-12-24, FLUX.2
 * dev's 35.6 GB encoder: 5.0 s against over 35, the last GBs at 0.05 GB/s). WILLNEED takes at most the disk's read-ahead size a call (2 MB here); the populate reads any rest.
 * A cold file registered as it is faults its pages in one at a time inside hipHostRegister, which holds the process's memory
 * map meanwhile: FLUX.2 dev's 35 GB transformer took over 5 minutes that way on two busy cores, against the disk's 2 to 3. A page
 * the populate cannot read (a kernel before 5.14) is read by a byte a page. Logged when it takes more than a second. The pages are
 * locked as they come in (weights_lock_ahead): a range that is not registered after it is given back with weights_unlock. */
static void read_in(const uint8_t* base, size_t size, bool log = true) {
    const size_t piece = (size_t)16 << 20, step = (size_t)2 << 20;
    std::atomic<bool> warned{false};
    const size_t pieces = (size + piece - 1) / piece;
    const auto t0 = std::chrono::steady_clock::now();
    weights_lock_ahead(base, size);
    /* no MADV_HUGEPAGE: with it, every fault of the mapping asks for a 2 MB folio, and when memory is fragmented the kernel
     * reclaims and compacts for it even with tens of GB free (kswapd evicting about 23,000 pages a second with 59 GB free,
     * the GPU's registered weights among them, read back in 4 KB faults: FLUX.2 klein 9B's blocks 4 to 42 s, the GPU idle,
     * 2026-12-21). A 9.4 GB file read in at 4.4 GB/s without it against 3.0 GB/s with it, 35 compaction stalls against 4262 */
    std::atomic<size_t> next{0};
    auto work = [&]() {
        for (size_t k; (k = next.fetch_add(1)) < pieces;) {
            const uint8_t* p = base + k * piece;
            const size_t n = std::min(piece, size - k * piece);
            for (size_t s = 0; s < n; s += step) {
                const uint8_t* q = p + s;
                const size_t m = std::min(step, n - s);
                if (madvise((void*)q, m, MADV_WILLNEED) != 0 && !warned.exchange(true))
                    fprintf(stderr, "safetensors: madvise(WILLNEED, %zu bytes) failed: %s (read by its faults instead)\n", m, strerror(errno));
                if (madvise((void*)q, m, MADV_POPULATE_READ) == 0) continue;
                volatile uint8_t sink = 0;
                for (size_t o = 0; o < m; o += 4096) sink ^= q[o];
                (void)sink;
            }
        }
    };
    const unsigned nt = (unsigned)std::min<size_t>(8, std::max<size_t>(1, pieces));
    std::vector<std::thread> th;
    for (unsigned i = 1; i < nt; ++i) th.emplace_back(work);
    work();
    for (auto& t : th) t.join();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (log && s > 1.0) fprintf(stderr, "safetensors: read in %.1f GB in %.1f s (%.0f MB/s)\n", size / 1e9, s, size / 1e6 / s);
}

bool SafeTensors::register_device() const {
    if (maps_.empty()) return false;
    for (size_t i = 0; i < maps_.size(); ++i) read_in(maps_[i].base, maps_[i].size);
    for (size_t i = 0; i < maps_.size(); ++i)
        if (!sddev::register_weights(maps_[i].base, maps_[i].size)) {
            for (size_t k = 0; k < i; ++k) sddev::unregister_weights(maps_[k].base);
            for (size_t k = i + 1; k < maps_.size(); ++k) weights_unlock(maps_[k].base, maps_[k].size);
            return false;
        }
    registered_ = true;
    return true;
}

bool SafeTensors::release_device() const {
    if (!registered_) return true;
    bool ok = true;
    for (const Map& m : maps_) {
        sddev::unregister_weights(m.base);  /* hipHostUnregister, then munlock (weights_unpin), each checked and logged */
        const int fd = open(m.path.c_str(), O_RDONLY);
        if (fd < 0) {
            fprintf(stderr, "safetensors: release_device: open %s: %s (its pages stay with the driver)\n", m.path.c_str(), strerror(errno));
            ok = false;
            continue;
        }
        struct stat st;
        if (fstat(fd, &st) != 0 || (size_t)st.st_size != m.size) {
            fprintf(stderr, "safetensors: release_device: %s: %s (its pages stay with the driver)\n", m.path.c_str(),
                    fstat(fd, &st) != 0 ? strerror(errno) : "the file's size changed since it was mapped");
            close(fd);
            ok = false;
            continue;
        }
        void* r = mmap(const_cast<uint8_t*>(m.base), m.size, PROT_READ, MAP_SHARED | MAP_FIXED, fd, 0);
        if (r == MAP_FAILED) {
            fprintf(stderr, "safetensors: release_device: mmap MAP_FIXED %s (%zu bytes at %p): %s (its pages stay with the driver)\n",
                    m.path.c_str(), m.size, (const void*)m.base, strerror(errno));
            ok = false;
        }
        if (close(fd) != 0) fprintf(stderr, "safetensors: release_device: close %s: %s\n", m.path.c_str(), strerror(errno));
    }
    registered_ = false;
    return ok;
}

bool SafeTensors::register_tensors(const std::vector<std::string>& names) const {
    if (maps_.empty()) return false;
    /* the mappings are whole pages, so the runs are page-aligned: each tensor's bytes widened to its pages, the overlapping ones merged
     * (within a file: the files' mappings do not overlap) */
    const uintptr_t page = 4096;
    std::vector<std::pair<uintptr_t, uintptr_t>> spans;
    for (const std::string& name : names) {
        auto it = t_.find(name);
        if (it == t_.end()) {
            fprintf(stderr, "safetensors: register_tensors: %s is not in the file\n", name.c_str());
            return false;
        }
        const Map& m = maps_[it->second.file];
        const uintptr_t lo = reinterpret_cast<uintptr_t>(m.base);
        const uintptr_t hi = lo + ((m.size + page - 1) & ~(page - 1));
        const uintptr_t a = lo + m.data + it->second.begin, b = lo + m.data + it->second.end;
        if (b <= a) continue;
        spans.push_back({a & ~(page - 1), std::min(hi, (b + page - 1) & ~(page - 1))});
    }
    std::sort(spans.begin(), spans.end());
    std::vector<std::pair<uintptr_t, uintptr_t>> runs;
    for (const auto& s : spans) {
        if (!runs.empty() && s.first <= runs.back().second) runs.back().second = std::max(runs.back().second, s.second);
        else runs.push_back(s);
    }
    /* read in first (as register_device): a layer's window of a cold text encoder would otherwise fault in page by page inside the
     * registration. Not logged: a window is a layer, many a prompt (flux2_text's text stage logs its time) */
    for (const auto& r : runs) read_in(reinterpret_cast<const uint8_t*>(r.first), r.second - r.first, false);
    std::vector<const void*> done;
    for (size_t i = 0; i < runs.size(); ++i) {
        const auto& r = runs[i];
        const void* start = reinterpret_cast<const void*>(r.first);
        if (!sddev::register_weights(start, r.second - r.first)) {
            for (const void* d : done) sddev::unregister_weights(d);
            for (size_t k = i + 1; k < runs.size(); ++k) weights_unlock(reinterpret_cast<const void*>(runs[k].first), runs[k].second - runs[k].first);
            return false;
        }
        done.push_back(start);
    }
    runs_.insert(runs_.end(), done.begin(), done.end());
    return true;
}

void SafeTensors::release_registered() const {
    for (const void* r : runs_) sddev::unregister_weights(r);
    runs_.clear();
}

bool SafeTensors::bf16_in_place(const std::string& name, const uint16_t*& ptr, std::vector<size_t>& shape) const {
    auto it = t_.find(name);
    if (it == t_.end() || it->second.dtype != "BF16") return false;
    ptr = reinterpret_cast<const uint16_t*>(at(it->second));
    shape = it->second.shape;
    return true;
}

bool SafeTensors::f16_in_place(const std::string& name, const uint16_t*& ptr, std::vector<size_t>& shape) const {
    auto it = t_.find(name);
    if (it == t_.end() || it->second.dtype != "F16") return false;
    ptr = reinterpret_cast<const uint16_t*>(at(it->second));
    shape = it->second.shape;
    return true;
}

bool SafeTensors::i8_in_place(const std::string& name, const int8_t*& ptr, std::vector<size_t>& shape) const {
    auto it = t_.find(name);
    if (it == t_.end() || it->second.dtype != "I8") return false;
    ptr = reinterpret_cast<const int8_t*>(at(it->second));
    shape = it->second.shape;
    return true;
}

bool SafeTensors::fp8_in_place(const std::string& name, const uint8_t*& ptr, std::vector<size_t>& shape) const {
    auto it = t_.find(name);
    if (it == t_.end() || it->second.dtype != "F8_E4M3") return false;
    ptr = reinterpret_cast<const uint8_t*>(at(it->second));
    shape = it->second.shape;
    return true;
}

bool SafeTensors::u8_in_place(const std::string& name, const uint8_t*& ptr, std::vector<size_t>& shape) const {
    auto it = t_.find(name);
    if (it == t_.end() || it->second.dtype != "U8") return false;
    ptr = reinterpret_cast<const uint8_t*>(at(it->second));
    shape = it->second.shape;
    return true;
}

bool SafeTensors::f32_in_place(const std::string& name, const float*& ptr, std::vector<size_t>& shape) const {
    auto it = t_.find(name);
    if (it == t_.end() || it->second.dtype != "F32") return false;
    ptr = reinterpret_cast<const float*>(at(it->second));
    shape = it->second.shape;
    return true;
}

void linear(const float* x, int T, int in, const std::vector<float>& W, int out, const std::vector<float>& b, float* y) {
    for (int t = 0; t < T; ++t) {
        const float* xt = x + (size_t)t * in;
        float* yt = y + (size_t)t * out;
        for (int o = 0; o < out; ++o) {
            const float* w = W.data() + (size_t)o * in;
            double acc = b.empty() ? 0.0 : (double)b[o];
            for (int i = 0; i < in; ++i) acc += (double)xt[i] * (double)w[i];
            yt[o] = (float)acc;
        }
    }
}

void rms_norm(const float* x, int T, int C, const std::vector<float>& w, float eps, float* y) {
    for (int t = 0; t < T; ++t) {
        const float* xt = x + (size_t)t * C;
        double ss = 0;
        for (int i = 0; i < C; ++i) ss += (double)xt[i] * (double)xt[i];
        const double inv = 1.0 / std::sqrt(ss / C + eps);
        for (int i = 0; i < C; ++i) y[(size_t)t * C + i] = (float)(xt[i] * inv * w[i]);
    }
}

void timestep_embed(const SafeTensors& st, float t, float* out256) {
    /* the reference scales the step by t_scale (1000) before the embedding; frequencies over 128 pairs, max period 10000 */
    const double arg_scale = (double)t * 1000.0;
    float freq_emb[256];
    for (int i = 0; i < 128; ++i) {
        const double f = std::exp(-std::log(10000.0) * (double)i / 128.0);
        freq_emb[i] = (float)std::cos(arg_scale * f);
        freq_emb[128 + i] = (float)std::sin(arg_scale * f);
    }
    std::vector<float> w0, b0, w2, b2;
    std::vector<size_t> s;
    if (!st.get("t_embedder.mlp.0.weight", w0, s) || !st.get("t_embedder.mlp.0.bias", b0, s) ||
        !st.get("t_embedder.mlp.2.weight", w2, s) || !st.get("t_embedder.mlp.2.bias", b2, s)) {
        fprintf(stderr, "zimage: t_embedder weights missing\n");
        return;
    }
    std::vector<float> h(1024);
    linear(freq_emb, 1, 256, w0, 1024, b0, h.data());
    for (float& v : h) v = v / (1.0f + std::exp(-v));  /* SiLU */
    linear(h.data(), 1, 1024, w2, 256, b2, out256);
}

void patchify(const float* latent, int C, int H, int W, int p, std::vector<float>& tokens) {
    const int Ht = H / p, Wt = W / p;
    tokens.assign((size_t)Ht * Wt * p * p * C, 0.0f);
    for (int ht = 0; ht < Ht; ++ht)
        for (int wt = 0; wt < Wt; ++wt) {
            float* tok = tokens.data() + (size_t)(ht * Wt + wt) * p * p * C;
            for (int ph = 0; ph < p; ++ph)
                for (int pw = 0; pw < p; ++pw)
                    for (int c = 0; c < C; ++c)
                        tok[(ph * p + pw) * C + c] = latent[((size_t)c * H + ht * p + ph) * W + wt * p + pw];
        }
}

void caption_embed(const SafeTensors& st, const float* cap, int L, std::vector<float>& out, int& Lpad) {
    const int D = 2560, dim = 3840;
    Lpad = L + (32 - L % 32) % 32;
    std::vector<float> padded((size_t)Lpad * D);
    for (int t = 0; t < Lpad; ++t) memcpy(&padded[(size_t)t * D], cap + (size_t)(t < L ? t : L - 1) * D, D * sizeof(float));
    std::vector<float> nw, W, b;
    std::vector<size_t> s;
    if (!st.get("cap_embedder.0.weight", nw, s) || !st.get("cap_embedder.1.weight", W, s) ||
        !st.get("cap_embedder.1.bias", b, s)) {
        fprintf(stderr, "zimage: cap_embedder weights missing\n");
        out.clear();
        return;
    }
    std::vector<float> normed((size_t)Lpad * D);
    rms_norm(padded.data(), Lpad, D, nw, 1e-5f, normed.data());
    out.assign((size_t)Lpad * dim, 0.0f);
    linear(normed.data(), Lpad, D, W, dim, b, out.data());
}

void patch_embed(const SafeTensors& st, const std::vector<float>& tokens, int N, std::vector<float>& out) {
    const int in = 64, dim = 3840;
    std::vector<float> W, b;
    std::vector<size_t> s;
    if (!st.get("x_embedder.weight", W, s) || !st.get("x_embedder.bias", b, s)) {
        fprintf(stderr, "zimage: x_embedder weights missing\n");
        out.clear();
        return;
    }
    out.assign((size_t)N * dim, 0.0f);
    linear(tokens.data(), N, in, W, dim, b, out.data());
}


/* ---- device path ---- */
namespace {
/* a device buffer of count floats, released at its end (every temporary of the device path: a raw sddev::alloc that is
 * never released stays out of the pool, and a small one can hold a large cached block) */
struct DevBuf {
    float* p = nullptr;
    size_t n = 0;
    DevBuf() = default;
    explicit DevBuf(size_t count, bool zero = false) { make(count, zero); }
    void make(size_t count, bool zero = false) {
        if (p) sddev::release(p, sizeof(float) * n);
        n = count;
        p = static_cast<float*>(sddev::alloc(sizeof(float) * count, zero));
    }
    ~DevBuf() { if (p) sddev::release(p, sizeof(float) * n); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};

/* BF16 device-only memory (sddev::dalloc): the GEMM inputs the host never reads */
struct DevHalf {
    uint16_t* p = nullptr;
    size_t n = 0;
    explicit DevHalf(size_t count) : n(count) { p = static_cast<uint16_t*>(sddev::dalloc(sizeof(uint16_t) * count)); }
    ~DevHalf() { if (p) sddev::drelease(p, sizeof(uint16_t) * n); }
    DevHalf(const DevHalf&) = delete;
    DevHalf& operator=(const DevHalf&) = delete;
};

/* a BF16 bias as floats in sddev::alloc memory (small: one row of the output) */
bool bias_f32(const SafeTensors& st, const std::string& name, int n, DevBuf& out) {
    const uint16_t* p = nullptr;
    std::vector<size_t> s;
    if (!st.bf16_in_place(name, p, s) || (int)s.size() != 1 || (int)s[0] != n) {
        fprintf(stderr, "zimage: %s missing or not [%d]\n", name.c_str(), n);
        return false;
    }
    out.make((size_t)n);
    for (int i = 0; i < n; ++i) out.p[i] = bf16_to_f32(p[i]);
    return true;
}
bool weight_in_place(const SafeTensors& st, const std::string& name, int out_dim, int in_dim, const uint16_t*& w) {
    std::vector<size_t> s;
    if (!st.bf16_in_place(name, w, s) || s.size() != 2 || (int)s[0] != out_dim || (int)s[1] != in_dim) {
        fprintf(stderr, "zimage: %s missing or not [%d, %d]\n", name.c_str(), out_dim, in_dim);
        return false;
    }
    return true;
}
}  // namespace

bool dev_timestep_embed(const SafeTensors& st, float t, float* out256) {
    if (!sddev::enabled()) { fprintf(stderr, "zimage: no device\n"); return false; }
    const uint16_t *w0 = nullptr, *w2 = nullptr;
    DevBuf b0, b2;
    if (!weight_in_place(st, "t_embedder.mlp.0.weight", 1024, 256, w0) ||
        !weight_in_place(st, "t_embedder.mlp.2.weight", 256, 1024, w2) ||
        !bias_f32(st, "t_embedder.mlp.0.bias", 1024, b0) || !bias_f32(st, "t_embedder.mlp.2.bias", 256, b2))
        return false;
    /* the frequencies (t x 1000, cos then sin of 128 frequencies), written into shared memory */
    DevBuf freq(256);
    const double arg_scale = (double)t * 1000.0;
    for (int i = 0; i < 128; ++i) {
        const double f = std::exp(-std::log(10000.0) * (double)i / 128.0);
        freq.p[i] = (float)std::cos(arg_scale * f);
        freq.p[128 + i] = (float)std::sin(arg_scale * f);
    }
    DevBuf h(1024);
    sddev::linear_bf16(freq.p, 1, w0, 256, 1024, b0.p, h.p);
    sddev::silu(h.p, 1024);
    sddev::linear_bf16(h.p, 1, w2, 1024, 256, b2.p, out256);
    return true;
}

bool dev_patch_embed(const SafeTensors& st, const float* latent, int C, int H, int W, float** out, int& N) {
    if (!sddev::enabled()) { fprintf(stderr, "zimage: no device\n"); return false; }
    const uint16_t* w = nullptr;
    DevBuf b;
    const int in = 2 * 2 * C, dim = 3840;
    if (!weight_in_place(st, "x_embedder.weight", dim, in, w) || !bias_f32(st, "x_embedder.bias", dim, b)) return false;
    N = (H / 2) * (W / 2);
    /* the patches written straight into shared memory (the GEMM reads them there) */
    DevBuf tokens((size_t)N * in);
    for (int ht = 0; ht < H / 2; ++ht)
        for (int wt = 0; wt < W / 2; ++wt) {
            float* tok = tokens.p + (size_t)(ht * (W / 2) + wt) * in;
            for (int ph = 0; ph < 2; ++ph)
                for (int pw = 0; pw < 2; ++pw)
                    for (int c = 0; c < C; ++c)
                        tok[(ph * 2 + pw) * C + c] = latent[((size_t)c * H + ht * 2 + ph) * W + wt * 2 + pw];
        }
    if (!*out) *out = static_cast<float*>(sddev::alloc(sizeof(float) * (size_t)N * dim, false));  /* (or the caller's rows) */
    sddev::linear_bf16(tokens.p, N, w, in, dim, b.p, *out);
    return true;
}


bool dev_caption_embed(const SafeTensors& st, const float* cap, int L, float** out, int& Lpad) {
    if (!sddev::enabled()) { fprintf(stderr, "zimage: no device\n"); return false; }
    const int D = 2560, dim = 3840;
    const uint16_t *wn = nullptr, *w = nullptr;
    DevBuf b;
    std::vector<size_t> s;
    if (!st.bf16_in_place("cap_embedder.0.weight", wn, s) || s.size() != 1 || (int)s[0] != D ||
        !weight_in_place(st, "cap_embedder.1.weight", dim, D, w) || !bias_f32(st, "cap_embedder.1.bias", dim, b))
        return false;
    Lpad = L + (32 - L % 32) % 32;
    /* the caption rows padded to a multiple of 32 by repeating the last row, written into shared memory */
    DevBuf padded((size_t)Lpad * D);
    for (int t = 0; t < Lpad; ++t) memcpy(padded.p + (size_t)t * D, cap + (size_t)(t < L ? t : L - 1) * D, sizeof(float) * D);
    DevBuf normed((size_t)Lpad * D);
    sddev::rms_norm(padded.p, Lpad, D, wn, 1e-5f, normed.p);
    if (!*out) *out = static_cast<float*>(sddev::alloc(sizeof(float) * (size_t)Lpad * dim, false));  /* (or the caller's rows) */
    sddev::linear_bf16(normed.p, Lpad, w, D, dim, b.p, *out);
    return true;
}


/* ---- one noise refiner block on the device ---- */
namespace {
bool named(const SafeTensors& st, const std::string& name, std::vector<size_t> shape, const uint16_t*& ptr) {
    std::vector<size_t> s;
    if (!st.bf16_in_place(name, ptr, s) || s != shape) {
        fprintf(stderr, "zimage: %s missing or of the wrong shape\n", name.c_str());
        return false;
    }
    return true;
}
}  // namespace

void rope_table_ids(const int* ids, int N, float* fr) {
    const int dims[3] = {32, 48, 48};
    for (int n = 0; n < N; ++n) {
        float* row = fr + (size_t)n * 64 * 2;
        int p = 0;
        for (int ax = 0; ax < 3; ++ax)
            for (int k = 0; k < dims[ax] / 2; ++k, ++p) {
                const double f = 1.0 / std::pow(256.0, (double)(2 * k) / (double)dims[ax]);
                const double ang = (double)ids[n * 3 + ax] * f;
                row[p * 2] = (float)std::cos(ang);
                row[p * 2 + 1] = (float)std::sin(ang);
            }
    }
}

void rope_table_image(int Ht, int Wt, int start, float* fr) {
    std::vector<int> ids((size_t)Ht * Wt * 3);
    for (int ht = 0; ht < Ht; ++ht)
        for (int wt = 0; wt < Wt; ++wt) {
            int* t = ids.data() + (size_t)(ht * Wt + wt) * 3;
            t[0] = start; t[1] = ht; t[2] = wt;
        }
    rope_table_ids(ids.data(), Ht * Wt, fr);
}

bool dev_refiner_block(const SafeTensors& st, const std::string& pre, float* x, int N, const float* t256, const float* fr,
                       bool modulated) {
    if (!sddev::enabled()) { fprintf(stderr, "zimage: no device\n"); return false; }
    const int dim = 3840, H = 30, D = 128, F = 10240;
    const uint16_t *wada = nullptr, *wn1 = nullptr, *wn2 = nullptr, *wfn1 = nullptr, *wfn2 = nullptr, *wqkv = nullptr,
                   *wqn = nullptr, *wkn = nullptr, *wout = nullptr, *w1 = nullptr, *w2 = nullptr, *w3 = nullptr;
    if ((modulated && !named(st, pre + ".adaLN_modulation.0.weight", {4 * dim, 256}, wada)) ||
        !named(st, pre + ".attention_norm1.weight", {dim}, wn1) || !named(st, pre + ".attention_norm2.weight", {dim}, wn2) ||
        !named(st, pre + ".ffn_norm1.weight", {dim}, wfn1) || !named(st, pre + ".ffn_norm2.weight", {dim}, wfn2) ||
        !named(st, pre + ".attention.qkv.weight", {3 * dim, dim}, wqkv) ||
        !named(st, pre + ".attention.q_norm.weight", {D}, wqn) || !named(st, pre + ".attention.k_norm.weight", {D}, wkn) ||
        !named(st, pre + ".attention.out.weight", {dim, dim}, wout) ||
        !named(st, pre + ".feed_forward.w1.weight", {F, dim}, w1) || !named(st, pre + ".feed_forward.w2.weight", {dim, F}, w2) ||
        !named(st, pre + ".feed_forward.w3.weight", {F, dim}, w3))
        return false;
    /* the modulation: scale_msa = 1 + m0, gate_msa = tanh(m1), scale_mlp = 1 + m2, gate_mlp = tanh(m3); unmodulated
     * blocks (the context refiners) use 1 for all four (exact: x * 1, x + 1 * y) */
    DevBuf sc_msa(dim), g_msa(dim), sc_mlp(dim), g_mlp(dim);
    if (modulated) {
        std::vector<size_t> sb;
        std::vector<float> bada_h;
        if (!st.get(pre + ".adaLN_modulation.0.bias", bada_h, sb) || sb.size() != 1 || (int)sb[0] != 4 * dim) {
            fprintf(stderr, "zimage: %s.adaLN_modulation.0.bias missing\n", pre.c_str());
            return false;
        }
        DevBuf bada(4 * dim);
        for (int i2 = 0; i2 < 4 * dim; ++i2) bada.p[i2] = bada_h[i2];
        DevBuf mod(4 * dim);
        sddev::linear_bf16(t256, 1, wada, 256, 4 * dim, bada.p, mod.p);
        static const bool modq = std::getenv("ZI_NO_MODQ") == nullptr;  /* the adaLN output and 1 + it in BF16, as diffusers (ZI_NO_MODQ=1: off) */
        if (modq) sddev::round_bf16_inplace(mod.p, 4 * dim);
        for (int c = 0; c < dim; ++c) {
            sc_msa.p[c] = 1.0f + mod.p[c];
            g_msa.p[c] = std::tanh(mod.p[dim + c]);
            sc_mlp.p[c] = 1.0f + mod.p[2 * dim + c];
            g_mlp.p[c] = std::tanh(mod.p[3 * dim + c]);
        }
        if (modq) {
            sddev::round_bf16_inplace(sc_msa.p, dim);
            sddev::round_bf16_inplace(sc_mlp.p, dim);
            sddev::round_bf16_inplace(g_msa.p, dim);
            sddev::round_bf16_inplace(g_mlp.p, dim);
        }
    } else {
        for (int c = 0; c < dim; ++c) sc_msa.p[c] = g_msa.p[c] = sc_mlp.p[c] = g_mlp.p[c] = 1.0f;
    }
    DevBuf zeros(3 * dim, true);  /* zeros: the biases of the GEMMs without one (11520 >= every output here) */
    const float eps = 1e-5f;
    /* the residual stream is BF16 after each block, as diffusers and ComfyUI carry it (1024 px vs ComfyUI: 27.45 dB with the
     * FP32 residual, 30.16 dB with it); ZI_RESID_FP32=1 keeps the FP32 residual for comparisons */
    static const bool resid_bf16 = std::getenv("ZI_RESID_FP32") == nullptr;
    /* attention: the projections' outputs in BF16 (hipBLASLt's BF16 output); the QK norms and RoPE on BF16 rows; the attention on
     * BF16 q, k, v. The residual x stays FP32 */
    DevHalf h(static_cast<size_t>(N) * dim);
    sddev::rms_mod_bf16(x, N, dim, wn1, eps, sc_msa.p, h.p);
    const size_t sq = (size_t)dim * dim;
    DevHalf qb(static_cast<size_t>(N) * dim), kb(static_cast<size_t>(N) * dim), vb(static_cast<size_t>(N) * dim);
    sddev::linear_bf16_xb16(h.p, N, wqkv, dim, dim, zeros.p, qb.p);
    sddev::linear_bf16_xb16(h.p, N, wqkv + sq, dim, dim, zeros.p, kb.p);
    sddev::linear_bf16_xb16(h.p, N, wqkv + 2 * sq, dim, dim, zeros.p, vb.p);
    sddev::head_norm_rope_bf16(qb.p, N, H, wqn, eps, fr, qb.p);  /* the per-head QK norms (rows of 128) and the rotation */
    sddev::head_norm_rope_bf16(kb.p, N, H, wkn, eps, fr, kb.p);
    if (const char* qd = std::getenv("ZI_QKV_DUMP"); qd && std::getenv("ZI_ATTN_LAYER") && pre == std::getenv("ZI_ATTN_LAYER")) {
        /* debugging: the BF16 q, k, v after the norms and RoPE (the attention's inputs) of the layer ZI_ATTN_LAYER */
        std::vector<float> hq((size_t)N * dim);
        const char* suffix[4] = {".q", ".k", ".v", ".h"};
        uint16_t* parts[4] = {qb.p, kb.p, vb.p, h.p};
        for (int i = 0; i < 4; ++i) {
            sddev::download_bf16_as_f32(parts[i], hq.data(), (size_t)N * dim);
            if (FILE* f = std::fopen((std::string(qd) + suffix[i]).c_str(), "wb")) { std::fwrite(hq.data(), sizeof(float), hq.size(), f); std::fclose(f); }
        }
    }
    DevBuf att(static_cast<size_t>(N) * dim);
    sddev::attention_bf16(qb.p, N, kb.p, vb.p, N, dim, H, att.p);
    DevHalf attb(static_cast<size_t>(N) * dim);
    sddev::to_bf16(att.p, attb.p, (size_t)N * dim);
    DevHalf o(static_cast<size_t>(N) * dim);
    sddev::linear_bf16_xb16(attb.p, N, wout, dim, dim, zeros.p, o.p);
    const char* ad = std::getenv("ZI_ATTN_DUMP");
    const char* al = std::getenv("ZI_ATTN_LAYER");
    if (ad && al && pre == al) {
        /* the attention module's output (before the norm and the gate): the layer named by ZI_ATTN_LAYER */
        std::vector<float> h((size_t)N * dim);
        sddev::download_bf16_as_f32(o.p, h.data(), (size_t)N * dim);
        if (FILE* f = std::fopen(ad, "wb")) { std::fwrite(h.data(), sizeof(float), h.size(), f); std::fclose(f); }
    }
    sddev::rms_gate_add_bf16(x, N, dim, o.p, wn2, eps, g_msa.p);  /* x += g_msa * rms(o) wn2 */
    if (resid_bf16) sddev::round_bf16_inplace(x, (size_t)N * dim);  /* the residual in BF16 */
    /* feed-forward (SwiGLU) */
    DevHalf h2(static_cast<size_t>(N) * dim);
    sddev::rms_mod_bf16(x, N, dim, wfn1, eps, sc_mlp.p, h2.p);
    DevBuf zerosF(F, true);
    DevHalf a(static_cast<size_t>(N) * F), b(static_cast<size_t>(N) * F);
    sddev::linear_bf16_xb16(h2.p, N, w1, dim, F, zerosF.p, a.p);
    sddev::linear_bf16_xb16(h2.p, N, w3, dim, F, zerosF.p, b.p);
    DevHalf gate(static_cast<size_t>(N) * F);
    sddev::swiglu_bf16_in(a.p, b.p, gate.p, (size_t)N * F);
    DevHalf f(static_cast<size_t>(N) * dim);
    sddev::linear_bf16_xb16(gate.p, N, w2, F, dim, zeros.p, f.p);
    if (const char* md = std::getenv("ZI_MLP_DUMP"); md && std::getenv("ZI_ATTN_LAYER") && pre == std::getenv("ZI_ATTN_LAYER")) {
        /* debugging: the feed-forward's input (the modulated norm) and its output (before the gate) of the layer ZI_ATTN_LAYER */
        std::vector<float> hm((size_t)N * dim);
        sddev::download_bf16_as_f32(h2.p, hm.data(), (size_t)N * dim);
        if (FILE* fm = std::fopen((std::string(md) + ".h2").c_str(), "wb")) { std::fwrite(hm.data(), sizeof(float), hm.size(), fm); std::fclose(fm); }
        sddev::download_bf16_as_f32(f.p, hm.data(), (size_t)N * dim);
        if (FILE* fm = std::fopen((std::string(md) + ".f").c_str(), "wb")) { std::fwrite(hm.data(), sizeof(float), hm.size(), fm); std::fclose(fm); }
    }
    sddev::rms_gate_add_bf16(x, N, dim, f.p, wfn2, eps, g_mlp.p);
    if (resid_bf16) sddev::round_bf16_inplace(x, (size_t)N * dim);
    return true;
}


bool dev_caption_pad_rows(const SafeTensors& st, float* cap, int L, int Lpad) {
    const uint16_t* pt = nullptr;
    std::vector<size_t> s2;
    if (!st.bf16_in_place("cap_pad_token", pt, s2) || s2.size() != 2 || s2[0] != 1 || s2[1] != 3840) {
        fprintf(stderr, "zimage: cap_pad_token missing\n");
        return false;
    }
    for (int t = L; t < Lpad; ++t)
        for (int c = 0; c < 3840; ++c) cap[(size_t)t * 3840 + c] = bf16_to_f32(pt[c]);
    return true;
}


bool dev_output(const SafeTensors& st, const float* J, const float* t256, float* lat, int gh, int gw) {
    if (!sddev::enabled()) { fprintf(stderr, "zimage: no device\n"); return false; }
    const int dim = 3840, Npix = gh * gw, C = 64;
    const uint16_t *wada = nullptr, *wlin = nullptr;
    if (!named(st, "final_layer.adaLN_modulation.1.weight", {dim, 256}, wada) ||
        !named(st, "final_layer.linear.weight", {C, dim}, wlin))
        return false;
    DevBuf bada, blin;
    if (!bias_f32(st, "final_layer.adaLN_modulation.1.bias", dim, bada) || !bias_f32(st, "final_layer.linear.bias", C, blin))
        return false;
    /* the modulation: scale = 1 + Linear(SiLU(t)) */
    DevBuf silu_t(256);
    for (int i = 0; i < 256; ++i) silu_t.p[i] = t256[i] / (1.0f + std::exp(-t256[i]));
    DevBuf scale(dim);
    sddev::linear_bf16(silu_t.p, 1, wada, 256, dim, bada.p, scale.p);
    for (int c = 0; c < dim; ++c) scale.p[c] += 1.0f;
    /* norm_final (LayerNorm without affine), the scale, then the linear to 64 values per token */
    DevBuf y(static_cast<size_t>(Npix) * dim);
    sddev::layer_norm_plain(J, Npix, dim, 1e-6f, y.p);
    sddev::modulate(y.p, Npix, dim, scale.p);
    DevBuf tok(static_cast<size_t>(Npix) * C);
    sddev::linear_bf16(y.p, Npix, wlin, dim, C, blin.p, tok.p);
    /* unpatchify (the inverse of patchify): tok [16 x 16 tokens][(ph, pw, c)] -> lat [c][32][32] */
    const int H = 2 * gh, W = 2 * gw, Wt = gw;
    for (int ht = 0; ht < gh; ++ht)
        for (int wt = 0; wt < Wt; ++wt) {
            const float* t = tok.p + (size_t)(ht * Wt + wt) * C;
            for (int ph = 0; ph < 2; ++ph)
                for (int pw = 0; pw < 2; ++pw)
                    for (int c = 0; c < 16; ++c)
                        lat[((size_t)c * H + ht * 2 + ph) * W + wt * 2 + pw] = t[(ph * 2 + pw) * 16 + c];
        }
    return true;
}


/* ZI_DIT_DUMP=dir: the token stream after each block of one DiT call (float32, rows x 3840), for the per-block comparison with
 * the diffusers reference (tools in /data/zimage-ref): nr0, nr1 (image rows), cr0, cr1 (caption rows), L00..L29 (all rows) */
static void dit_dump(const char* name, const float* rows, size_t n) {
    const char* dir = std::getenv("ZI_DIT_DUMP");
    if (!dir) return;
    std::string path = std::string(dir) + "/" + name + ".f32";
    if (FILE* f = std::fopen(path.c_str(), "wb")) {
        std::fwrite(rows, sizeof(float), n, f);
        std::fclose(f);
    }
}

struct DitPass::State {
    explicit State(const SafeTensors& s) : st(s) {}
    const SafeTensors& st;
    int gh = 0, gw = 0;
    DevBuf J, jt, fri, frc, frj;  /* the token stream (the image rows, then the caption's), the timestep vector, the RoPE tables */
    std::vector<std::function<bool()>> blocks;
    size_t at = 0;
    bool finished = false;
};

DitPass::DitPass() = default;
DitPass::~DitPass() = default;
int DitPass::blocks() const { return (int)s_->blocks.size(); }
int DitPass::done() const { return (int)s_->at; }

std::unique_ptr<DitPass> DitPass::begin(const SafeTensors& st, const float* lat, const float* cap, int L, float t, int gh, int gw) {
    if (!sddev::enabled()) { fprintf(stderr, "zimage: no device\n"); return nullptr; }
    if (!lat || !cap || gh < 1 || gw < 1) return nullptr;
    const int NI = gh * gw, DIM = 3840;
    if (L < 1) { fprintf(stderr, "zimage: the caption has no rows\n"); return nullptr; }
    std::unique_ptr<DitPass> d(new DitPass());
    d->s_.reset(new State(st));
    State& s = *d->s_;
    s.gh = gh;
    s.gw = gw;
    /* the caption padded to a multiple of 32 (the reference pads by repeating the pad token rows) */
    const int LC = (L + 31) / 32 * 32, S = NI + LC;
    /* the latent [16][2 gh][2 gw] as the patch embedding reads it (the sampler's latent, shared memory) */
    s.J.make((size_t)S * DIM);
    float* jx = s.J.p;
    int nx = 0;
    if (!dev_patch_embed(st, lat, 16, 2 * gh, 2 * gw, &jx, nx)) return nullptr;
    s.jt.make(256);
    if (!dev_timestep_embed(st, t, s.jt.p)) return nullptr;
    s.fri.make((size_t)NI * 64 * 2);
    rope_table_image(gh, gw, LC + 1, s.fri.p);
    /* the RoPE tables in BF16, as diffusers computes them (1024 px vs ComfyUI: 30.16 dB in FP32, 31.92 dB in BF16);
     * ZI_ROPE_FP32=1 keeps FP32 */
    const bool rope_bf16 = std::getenv("ZI_ROPE_FP32") == nullptr;
    if (rope_bf16) sddev::round_bf16_inplace(s.fri.p, (size_t)NI * 64 * 2);
    /* the caption rows after the image's (the noise refiners read only the image rows) */
    float* jc = s.J.p + (size_t)NI * DIM;
    int lc = 0;
    if (!dev_caption_embed(st, cap, L, &jc, lc) || lc != LC) return nullptr;
    /* the caption rows past L take the pad token (the reference's padding) */
    dev_caption_pad_rows(st, jc, L, LC);
    std::vector<int> ids((size_t)LC * 3);
    for (int r = 0; r < LC; ++r) { ids[r * 3] = 1 + r; ids[r * 3 + 1] = 0; ids[r * 3 + 2] = 0; }
    s.frc.make((size_t)LC * 64 * 2);
    rope_table_ids(ids.data(), LC, s.frc.p);
    if (rope_bf16) sddev::round_bf16_inplace(s.frc.p, (size_t)LC * 64 * 2);
    std::vector<int> idj((size_t)S * 3);
    for (int r = 0; r < NI; ++r) { idj[r * 3] = LC + 1; idj[r * 3 + 1] = r / gw; idj[r * 3 + 2] = r % gw; }
    for (int r = 0; r < LC; ++r) { idj[(NI + r) * 3] = 1 + r; idj[(NI + r) * 3 + 1] = 0; idj[(NI + r) * 3 + 2] = 0; }
    s.frj.make((size_t)S * 64 * 2);
    rope_table_ids(idj.data(), S, s.frj.p);
    if (rope_bf16) sddev::round_bf16_inplace(s.frj.p, (size_t)S * 64 * 2);
    /* the blocks: the noise refiners on the image rows, the context refiners on the caption rows, the layers on all */
    State* p = &s;
    for (int i = 0; i < 2; ++i)
        s.blocks.push_back([p, NI, i]() {
            if (!dev_refiner_block(p->st, "noise_refiner." + std::to_string(i), p->J.p, NI, p->jt.p, p->fri.p)) return false;
            dit_dump(i ? "nr1" : "nr0", p->J.p, (size_t)NI * DIM);
            return true;
        });
    for (int i = 0; i < 2; ++i)
        s.blocks.push_back([p, NI, LC, i]() {
            float* rows = p->J.p + (size_t)NI * DIM;
            if (!dev_refiner_block(p->st, "context_refiner." + std::to_string(i), rows, LC, nullptr, p->frc.p, false)) return false;
            dit_dump(i ? "cr1" : "cr0", rows, (size_t)LC * DIM);
            return true;
        });
    for (int layer = 0; layer < 30; ++layer)
        s.blocks.push_back([p, S, layer]() {
            if (!dev_refiner_block(p->st, "layers." + std::to_string(layer), p->J.p, S, p->jt.p, p->frj.p, true)) return false;
            char name[16];
            std::snprintf(name, sizeof name, "L%02d", layer);
            dit_dump(name, p->J.p, (size_t)S * DIM);
            return true;
        });
    return d;
}

bool DitPass::run(int n) {
    State& s = *s_;
    for (; n > 0 && s.at < s.blocks.size(); --n, ++s.at)
        if (!s.blocks[s.at]()) return false;
    return true;
}

bool DitPass::finish(float* vel) {
    State& s = *s_;
    if (!vel || s.finished || s.at < s.blocks.size()) return false;
    s.finished = true;
    return dev_output(s.st, s.J.p, s.jt.p, vel, s.gh, s.gw);
}

bool dev_dit_forward(const SafeTensors& st, const float* lat, const float* cap, int L, float t, float* vel, int gh, int gw) {
    if (!vel) return false;
    std::unique_ptr<DitPass> d = DitPass::begin(st, lat, cap, L, t, gh, gw);
    return d && d->run(d->blocks()) && d->finish(vel);
}

bool dev_sample(const SafeTensors& st, const float* noise, const float* cap, int L, int steps, float shift, float* out, int gh, int gw) {
    /* the sigmas: linspace(1, 1/steps, steps), shifted (shift * s / (1 + (shift - 1) s)), then 0 */
    std::vector<double> sig(steps + 1);
    for (int i = 0; i < steps; ++i) {
        const double s0 = steps == 1 ? 1.0 : 1.0 + (1.0 / steps - 1.0) * i / (steps - 1);
        sig[i] = shift * s0 / (1.0 + (shift - 1.0) * s0);
    }
    sig[steps] = 0.0;
    const size_t nlat = (size_t)16 * (2 * gh) * (2 * gw);
    std::vector<float> x(noise, noise + nlat), vel(nlat);
    for (int i = 0; i < steps; ++i) {
        /* the model's timestep: (1000 - t) / 1000 with t = sigma * 1000, i.e. 1 - sigma */
        if (!dev_dit_forward(st, x.data(), cap, L, (float)(1.0 - sig[i]), vel.data(), gh, gw)) return false;
        const float dt = (float)(sig[i + 1] - sig[i]);
        for (size_t k = 0; k < x.size(); ++k) x[k] += dt * (-vel[k]);  /* the pipeline negates the output */
    }
    std::copy(x.begin(), x.end(), out);
    return true;
}

}  // namespace zimage
