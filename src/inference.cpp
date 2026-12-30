// inference.cpp -- Phase 4: C API implementation for zero-copy ROCmFP4 inference engine.
// Thin FFI wrappers around the C++ HIP implementation. All state in inference_model_t.

#include "inference_log.h"
#include "hip_note.h"
#include "weights_pin.h"
#include "inference.h"
#include "inference_internal.h"
#include "gguf_mmap.h"
#include "quant_types.h"
#include "quantize.h"
#include "qmatvec.h"
#include "kv_cache.h"
#include "qsa.h"
#include "tokenizer.h"
#include "sampler.h"
#include "qwen_model.h"
#include "sha256.h"
#include <hip/hip_runtime.h>

#include <vector>
#include <string>
#include <unordered_map>
#include <mutex>
#include <atomic>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdarg>
#include <sys/stat.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <linux/io_uring.h>
#include <algorithm>

// Global RNG seed for reproducible sampling

// Thread-local error buffer
static thread_local char g_last_error[1024] = {0};

static void set_error(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_last_error, sizeof(g_last_error), fmt, ap);
    va_end(ap);
}

static void clear_error() { g_last_error[0] = 0; }

// Steady-clock milliseconds since an earlier time point (for the events' `ms` field; 0 when nothing was timed)
static double ms_since(const std::chrono::steady_clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// Fire one engine event. Does nothing when no handler is registered (one null
// check per fire site, the whole cost when logging is off). Fires synchronously on the caller's thread with a
// stack event struct; the callback must not do I/O. Returns the callback's return value (0 with no handler).
static int fire_event(inference_model* m, int type, int n0, int n1, double ms) {
    if (!m || !m->event_cb) return 0;
    inference_event ev;
    ev.type = type;
    ev.seq = m->cur_seq;
    ev.n0 = n0;
    ev.n1 = n1;
    ev.ms = ms;
    return m->event_cb(m->event_user, &ev);
}

static void seq_reset(inference_model_t* m, bool keep_mm = false);
static int store_flush_held(inference_model_t* m);
static void free_seqs(inference_model_t* m);

// All internal types (QuantWeight, LayerWeights, inference_model) are
// defined in inference_internal.h which is included above.

// Pin the GGUF mappings once, read-only (every file of a split model). Every weight and norm the kernels read
// lives inside them, and on UMA the registered host pointer is the device pointer, so nothing is copied. Tensors
// only the CPU reads are left out: the token embeddings (when the LM head is not tied to them) and the PLE table
// (qwen4exp: 35.8 GiB, 16 rows per token), so a model bigger than what may be pinned can still run.
// How much of the (pinned, so resident) GGUF mapping is on 2 MB pages (gguf_mmap.cpp map_file), from
// /proc/self/smaps: a file the page cache already held in 4 KB folios stays so until it is read again. Returns
// the summary for inference_stage_info ("" when unknown)
static std::string report_page_sizes(gguf_model_t* gguf) {
    FILE* f = fopen("/proc/self/smaps", "r");
    if (!f) return "";
    size_t rss = 0, pmd = 0, kb = 0;
    bool in = false;
    char line[512];
    while (fgets(line, sizeof line, f)) {
        unsigned long lo, hi;
        if (sscanf(line, "%lx-%lx ", &lo, &hi) == 2 && strchr(line, '-') < strchr(line, ' ')) {
            in = false;
            for (int i = 0; i < gguf_n_maps(gguf); ++i) {
                size_t size = 0;
                const uintptr_t b = (uintptr_t)gguf_map_at(gguf, i, &size);
                in |= lo < b + size && hi > b;
            }
        } else if (in && sscanf(line, "Rss: %zu kB", &kb) == 1) {
            rss += kb;
        } else if (in && sscanf(line, "FilePmdMapped: %zu kB", &kb) == 1) {
            pmd += kb;
        }
    }
    fclose(f);
    if (rss == 0) return "";
    char b[256];
    snprintf(b, sizeof b, "not staged; %zu of %zu MB on 2 MB pages%s", pmd >> 10, rss >> 10,
             pmd * 2 < rss ? " (the page cache holds the file in 4 KB pages: GGUF_RECACHE=1 reads it again as 2 MB "
                             "pages, faster for the GPU)" : "");
    INFER_LOG("[pin_model] %s\n", b);
    return b;
}

// Why the last pin failed (what hipHostRegister returned, and for how many bytes): the load's error says it
static char g_pin_error[256] = "";
// INFERENCE_PIN_CHUNK_MB: a GGUF map is registered in pieces of that many MB (0, the default: as one range)
static size_t pin_chunk_bytes() {
    const char* e = getenv("INFERENCE_PIN_CHUNK_MB");
    const long mb = e ? atol(e) : 0;
    return mb > 0 ? (size_t)mb << 20 : 0;
}

static bool pin_gguf(gguf_model_t* gguf, std::vector<const QuantWeight*> cpu_only_w,
                     std::vector<std::pair<void*, size_t>>& pinned, size_t& pinned_bytes, size_t& unpinned_bytes,
                     std::string* pages = nullptr, const ExpertPager* pager = nullptr) {
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    std::vector<std::pair<const char*, const char*>> skip;  // whole pages inside CPU-only tensors
    for (const QuantWeight* w : cpu_only_w) {
        if (!w || !w->data) continue;
        const uintptr_t b = ((uintptr_t)w->data + page - 1) / page * page;
        const uintptr_t e = ((uintptr_t)w->data + w->row_bytes * (size_t)w->N) / page * page;
        if (e > b) skip.push_back({(const char*)b, (const char*)e});
    }
    std::sort(skip.begin(), skip.end());
    // CPU-only tensors are read a row at a time, some from disk (the PLE table): 4 KB folios, not 2 MB reads, and no
    // readahead around a row (a cold Qwen3.8-Flash PLE row: 995 us with the file's MADV_HUGEPAGE, 232 us in 4 KB
    // folios with the default readahead, 77 us MADV_RANDOM; the rows of a batch are prefetched together:
    // qwen_model.cpp ple_rows)
    for (const auto& r : skip) {
        (void)madvise((void*)r.first, (size_t)(r.second - r.first), MADV_NOHUGEPAGE);
        (void)madvise((void*)r.first, (size_t)(r.second - r.first), MADV_RANDOM);
    }
    // ... and the experts registered on demand (expert_pager.h), which stay as the file is mapped
    size_t paged_bytes = 0;
    if (pager) {
        const auto pr = pager->ranges();
        skip.insert(skip.end(), pr.begin(), pr.end());
        std::sort(skip.begin(), skip.end());
        paged_bytes = pager->span_bytes;
    }
    pinned_bytes = unpinned_bytes = 0;
    for (int i = 0; i < gguf_n_maps(gguf); ++i) {
        size_t size = 0;
        const char* base = (const char*)gguf_map_at(gguf, i, &size);
        const char* cur = base;
        auto pin = [&](const char* end) {
            if (end <= cur) return true;
            // the range in pieces of pin_chunk_bytes() (one piece when that is 0), each locked and registered (weights_pin.h:
            // a registered page the kernel reclaims stops the GPU until it is read back)
            const size_t chunk = pin_chunk_bytes();
            for (const char* p = cur; p < end;) {
                const char* q = chunk && (size_t)(end - p) > chunk ? p + chunk : end;
                char why[256];
                const hipError_t e = weights_pin((void*)p, (size_t)(q - p), hipHostRegisterReadOnly, why, sizeof why);
                if (e != hipSuccess) {
                    snprintf(g_pin_error, sizeof g_pin_error, "%s (a GGUF map, piece of %zu bytes)", why, (size_t)(end - cur));
                    INFER_LOG("[pin_model] GGUF map %d: %s\n", i, why);
                    return false;
                }
                pinned.push_back({(void*)p, (size_t)(q - p)});
                pinned_bytes += (size_t)(q - p);
                p = q;
            }
            return true;
        };
        for (const auto& r : skip) {
            if (r.first < base || r.second > base + size) continue;
            if (!pin(r.first)) return false;
            unpinned_bytes += (size_t)(r.second - r.first);
            cur = r.second;
        }
        if (!pin(base + size)) return false;
    }
    unpinned_bytes -= paged_bytes;
    INFER_LOG("[pin_model] %d file(s): %zu MB registered, %zu MB left to the CPU\n", gguf_n_maps(gguf),
              pinned_bytes >> 20, unpinned_bytes >> 20);
    if (pager)
        INFER_LOG("[pin_model] experts: %zu MB registered on demand, at most %zu MB at a time\n", paged_bytes >> 20,
                  pager->budget >> 20);
    const std::string p = report_page_sizes(gguf);
    if (pages) *pages = p;
    return true;
}

static void unpin(std::vector<std::pair<void*, size_t>>& pinned) {
    for (const auto& r : pinned) weights_unpin(r.first, r.second);
    pinned.clear();
}

// Register the pages of block il's tensors (the MTP block of a staged model: the stage holds only the decoder's)
static bool pin_tensors(gguf_model_t* g, int il, std::vector<std::pair<void*, size_t>>& pinned) {
    const uintptr_t page = (uintptr_t)sysconf(_SC_PAGESIZE);
    char pre[32];
    const int np = snprintf(pre, sizeof pre, "blk.%d.", il);
    std::vector<std::pair<uintptr_t, uintptr_t>> r;
    for (int64_t i = 0; i < gguf_n_tensors(g); ++i) {
        const char* n = gguf_tensor_name(g, i);
        size_t bytes = 0;
        const void* p = n && !strncmp(n, pre, np) ? gguf_get_tensor_ptr(g, n, &bytes) : nullptr;
        if (p && bytes) r.push_back({(uintptr_t)p / page * page, ((uintptr_t)p + bytes + page - 1) / page * page});
    }
    std::sort(r.begin(), r.end());
    for (size_t i = 0; i < r.size();) {  // merged: a page may hold the ends of two tensors
        uintptr_t b = r[i].first, e = r[i].second;
        for (++i; i < r.size() && r[i].first <= e; ++i) e = std::max(e, r[i].second);
        char why[256];
        const hipError_t er = weights_pin((void*)b, (size_t)(e - b), hipHostRegisterReadOnly, why, sizeof why);
        if (er != hipSuccess) {
            snprintf(g_pin_error, sizeof g_pin_error, "%s (a tensor range)", why);
            unpin(pinned);
            return false;
        }
        pinned.push_back({(void*)b, (size_t)(e - b)});
    }
    return true;
}

// The experts registered on demand (expert_pager.h) when the model does not fit in memory, or as
// INFERENCE_EXPERT_PIN_MB says: 0 never, N at most N MB of them at a time (unset: when the file is more than 3/4
// of the memory, as much as is available now less what the rest of the model and the system take). glm5-next only
// (the forward pass has to tell the pager which experts it is about to read: qwen_model.cpp glm_ffn); not the
// MTP block's experts
static void make_expert_pager(inference_model* m) {
    if (!m->glm5 || m->n_expert <= 0) return;
    const char* env = getenv("INFERENCE_EXPERT_PIN_MB");
    if (env && atoll(env) <= 0) return;
    size_t file = 0, total_kb = 0, avail_kb = 0;
    for (int i = 0; i < gguf_n_maps(m->gguf); ++i) {
        size_t sz = 0;
        (void)gguf_map_at(m->gguf, i, &sz);
        file += sz;
    }
    if (FILE* f = fopen("/proc/meminfo", "r")) {
        char line[128];
        while (fgets(line, sizeof line, f))
            if (sscanf(line, "MemTotal: %zu kB", &total_kb) != 1) (void)sscanf(line, "MemAvailable: %zu kB", &avail_kb);
        fclose(f);
    }
    if (!env && (total_kb == 0 || file <= (total_kb << 10) / 4 * 3)) return;
    ExpertPager* p = new ExpertPager(m->gguf, 0);
    for (LayerWeights& L : m->layers) {
        if (!L.moe) continue;
        QuantWeight* w[3] = {&L.We_gate, &L.We_up, &L.We_down};
        for (int t = 0; t < 3; ++t)
            L.pg_unit[t] = p->add_tensor(w[t]->data, w[t]->row_bytes * (size_t)(w[t]->N / m->n_expert), m->n_expert);
    }
    if (p->total == 0) { delete p; return; }
    if (env) {
        p->budget = (size_t)atoll(env) << 20;
    } else {  // what is available, less the rest of the model and 16 GB for the caches, the states and the system
        const size_t rest = file - p->span_bytes + ((size_t)16 << 30), avail = avail_kb << 10;
        p->budget = avail > rest + ((size_t)8 << 30) ? avail - rest : (size_t)8 << 30;
    }
    const char* ev = getenv("INFERENCE_EXPERT_EVICT");
    p->evict = ev && ev[0] && ev[0] != '0';
    const char* pr = getenv("INFERENCE_EXPERT_PROMOTE");
    p->promote = !(pr && pr[0] == '0');
    m->pager = p;
}

static bool pin_model_memory(inference_model* m) {
    if (m->stage.base) {  // every tensor the GPU reads is in the stage: pin it, leave the GGUF mapping to the CPU
        char why[256];
        const hipError_t e = weights_pin(m->stage.base, m->stage.bytes, hipHostRegisterReadOnly, why, sizeof why);
        if (e != hipSuccess) {
            snprintf(g_pin_error, sizeof g_pin_error, "%s (the stage)", why);
            INFER_LOG("[pin_model] stage: %s\n", why);
            return false;
        }
        m->pinned.push_back({m->stage.base, m->stage.bytes});
        m->pinned_bytes = m->stage.bytes;
        INFER_LOG("[pin_model] stage: %zu MB registered\n", m->pinned_bytes >> 20);
        return true;
    }
    const char* co = getenv("INFERENCE_CPU_ONLY");
    if (m->glm5 && co && co[0] && co[0] != '0') {  // the whole pass on the CPU, from the plain mapping (page cache)
        m->cpu_only = true;
        INFER_LOG("[pin_model] nothing registered: the forward pass runs on the CPU\n");
        return true;
    }
    std::vector<const QuantWeight*> cpu_only = {&m->ple_table};
    if (m->output.data != m->token_embd.data) cpu_only.push_back(&m->token_embd);
    make_expert_pager(m);
    std::string pages;
    if (!pin_gguf(m->gguf, cpu_only, m->pinned, m->pinned_bytes, m->unpinned_bytes, &pages, m->pager)) return false;
    if (m->stage_info.empty()) m->stage_info = pages;  // (not staged: how the GGUF mapping is paged)
    // The embedding table the CPU reads a row of per token (not tied to the head, so not registered): asked for now,
    // or a token's first use waits for its page from the disk (~0.4 ms)
    if (m->output.data != m->token_embd.data && m->token_embd.data) {
        const uintptr_t pg = (uintptr_t)sysconf(_SC_PAGESIZE), a = (uintptr_t)m->token_embd.data & ~(pg - 1);
        const uintptr_t b = (uintptr_t)m->token_embd.data + m->token_embd.row_bytes * (size_t)m->token_embd.N;
        (void)madvise((void*)a, b - a, MADV_WILLNEED);
    }
    return true;
}

static void unpin_model_memory(inference_model* m) {
    if (m->pager) m->pager->release_all();
    delete m->pager;
    m->pager = nullptr;
    unpin(m->pinned);
}

// Helper: find tensor index by name
static int find_tensor_index(gguf_model_t* gguf, const char* name) {
    int64_t n = gguf_n_tensors(gguf);
    for (int64_t i = 0; i < n; ++i) {
        const char* tn = gguf_tensor_name(gguf, i);
        if (tn && strcmp(tn, name) == 0) return (int)i;
    }
    return -1;
}

// ======================== WEIGHT LOADING (Phase 20 Step 3c) ========================
// Weights are not copied or repacked. Each QuantWeight points at its tensor inside the GGUF mapping,
// which is pinned once (read-only) so qmatvec kernels read the native ggml blocks in place.

// Close a GGUF and forget the output scales registered for its weights
static void close_gguf(gguf_model_t* g) {
    qmatvec_drop_out_scales(g);
    gguf_mmap_close(g);
}

// NVFP4 converted from ModelOpt / compressed-tensors checkpoints carries a global scale per tensor (per expert of a
// 3-D one), <name minus .weight>.scale (F32 [1] or [n_expert]), that multiplies the matmul's output (llama.cpp's
// build_lora_mm / build_lora_mm_id w_s): registered with qmatvec, which applies it after every launch on w. (Its
// .input_scale is not used: the reference does not apply it either.)
static bool bind_out_scale(gguf_model_t* gguf, const char* name, const QuantWeight& w, int64_t n_expert) {
    const std::string n(name);
    // (the token embeddings never have one: llama.cpp neither applies one nor allows it on a tied LM head)
    if (n.size() <= 7 || n.compare(n.size() - 7, 7, ".weight") != 0 || n == "token_embd.weight") return true;
    const std::string sn = n.substr(0, n.size() - 7) + ".scale";
    const int idx = find_tensor_index(gguf, sn.c_str());
    if (idx < 0) return true;
    const int64_t* ne = gguf_tensor_ne(gguf, idx);
    size_t bytes = 0;
    const float* s = (const float*)gguf_get_tensor_ptr(gguf, sn.c_str(), &bytes);
    const int64_t cnt = ne ? ne[0] : 0;
    if (gguf_tensor_type(gguf, idx) != QT_F32 || !s || (cnt != 1 && cnt != n_expert) || bytes != (size_t)cnt * 4 ||
        qmatvec_set_out_scale(gguf, w.data, w.row_bytes * (size_t)w.N, s, (int)cnt) != 0) {
        set_error("%s: expected F32[1] or F32[%lld] (type %d, %zu bytes)", sn.c_str(), (long long)n_expert,
                  gguf_tensor_type(gguf, idx), bytes);
        return false;
    }
    return true;
}

// Bind a 2-D weight tensor. Missing tensors fail only when required.
static bool bind_weight(gguf_model_t* gguf, const char* name, QuantWeight& w, bool required) {
    const int idx = find_tensor_index(gguf, name);
    if (idx < 0) {
        if (required) set_error("missing tensor %s", name);
        return !required;
    }
    const int type = gguf_tensor_type(gguf, idx);
    const int64_t* ne = gguf_tensor_ne(gguf, idx);
    const int nd = gguf_tensor_dims(gguf, idx);
    if (!qt_get_traits(type)) { set_error("%s: unsupported tensor type %d", name, type); return false; }
    // A 3-D tensor (MoE experts, ne = {K, rows per expert, n_expert}) is bound as one matrix of all experts'
    // rows: expert e is the row range [e * ne[1], (e + 1) * ne[1])
    if (!ne || nd < 1 || nd > 3) { set_error("%s: expected a 2-D or 3-D tensor (n_dims=%d)", name, nd); return false; }
    const int64_t K = ne[0], N = (nd >= 2 ? ne[1] : 1) * (nd == 3 ? ne[2] : 1);
    const size_t rb = qt_row_size(type, K);
    size_t bytes = 0;
    const void* p = gguf_get_tensor_ptr(gguf, name, &bytes);
    if (!p || rb == 0 || bytes != rb * (size_t)N) {
        set_error("%s: size %zu does not match %lld rows x %zu bytes (type %d)", name, bytes, (long long)N, rb, type);
        return false;
    }
    w.type = type;
    w.N = (int)N;
    w.K = (int)K;
    w.row_bytes = rb;
    w.data = p;
    return type != QT_NVFP4 || bind_out_scale(gguf, name, w, nd == 3 ? ne[2] : 1);
}

// Bind an F32 norm vector of n values. Missing tensors fail only when required.
static bool bind_norm(gguf_model_t* gguf, const char* name, int n, const float*& out, bool required) {
    const int idx = find_tensor_index(gguf, name);
    if (idx < 0) {
        if (required) set_error("missing tensor %s", name);
        return !required;
    }
    const int64_t* ne = gguf_tensor_ne(gguf, idx);
    size_t bytes = 0;
    const void* p = gguf_get_tensor_ptr(gguf, name, &bytes);
    if (gguf_tensor_type(gguf, idx) != QT_F32 || !ne || ne[0] != n || !p || bytes != (size_t)n * sizeof(float)) {
        set_error("%s: expected F32[%d] (type %d, %zu bytes)", name, n, gguf_tensor_type(gguf, idx), bytes);
        return false;
    }
    out = (const float*)p;
    return true;
}

// Bind an F32 tensor of ne0 x ne1 values (ne0 contiguous), e.g. ssm_conv1d [d_conv x conv_dim]
static bool bind_f32(gguf_model_t* gguf, const char* name, int ne0, int ne1, const float*& out) {
    const int idx = find_tensor_index(gguf, name);
    if (idx < 0) { set_error("missing tensor %s", name); return false; }
    const int64_t* ne = gguf_tensor_ne(gguf, idx);
    const int nd = gguf_tensor_dims(gguf, idx);
    size_t bytes = 0;
    const void* p = gguf_get_tensor_ptr(gguf, name, &bytes);
    if (gguf_tensor_type(gguf, idx) != QT_F32 || !ne || ne[0] != ne0 || (nd > 1 ? ne[1] : 1) != ne1 || !p ||
        bytes != (size_t)ne0 * ne1 * sizeof(float)) {
        set_error("%s: expected F32[%d x %d] (type %d, %zu bytes)", name, ne0, ne1, gguf_tensor_type(gguf, idx), bytes);
        return false;
    }
    out = (const float*)p;
    return true;
}

static bool check_shape(const char* what, int layer, const QuantWeight& w, int N, int K) {
    if (w.N == N && w.K == K) return true;
    set_error("blk.%d.%s: shape %dx%d, expected %dx%d (rows x cols)", layer, what, w.N, w.K, N, K);
    return false;
}

// Bind a hyper-connection mixer <prefix>_{norm,down,up,inject}.weight (inject only with_inject)
// A fused tensor's rows [0, n0) and [n0, N) as two weights (views into the mapping, nothing copied). Upstream
// llama.cpp's converter concatenates projections that read the same input (qwen4exp: attn_qkv_gate =
// [attn_qkv | attn_gate], ssm_beta_alpha = [ssm_beta | ssm_alpha], hc_*_down_inject = [hc_*_down | hc_*_inject]),
// where the ROCmFPX fork writes them apart.
static bool bind_split(gguf_model_t* g, const char* name, int n0, QuantWeight& a, QuantWeight& b) {
    QuantWeight w;
    if (!bind_weight(g, name, w, true)) return false;
    if (n0 <= 0 || n0 >= w.N) {
        set_error("%s: %d rows, cannot split after row %d", name, w.N, n0);
        return false;
    }
    a = w;
    a.N = n0;
    b = w;
    b.data = w.row(n0);
    b.N = w.N - n0;
    return true;
}

static bool bind_hc_mix(inference_model* m, gguf_model_t* g, const char* prefix, HcMix& h, bool with_inject) {
    const int HCD = m->n_hc * m->n_embd, R = m->hc_rank;
    char name[160];
    auto nm = [&](const char* t) { snprintf(name, sizeof(name), "%s_%s.weight", prefix, t); return name; };
    const bool fused = with_inject && find_tensor_index(g, nm("down_inject")) >= 0;
    if (!bind_norm(g, nm("norm"), HCD, h.norm, true) ||
        !(fused ? bind_split(g, nm("down_inject"), R, h.down, h.inject) : bind_weight(g, nm("down"), h.down, true)) ||
        !bind_weight(g, nm("up"), h.up, true) ||
        (with_inject && !fused && !bind_weight(g, nm("inject"), h.inject, true)))
        return false;
    if (h.down.N != R || h.down.K != HCD || h.up.N != HCD || h.up.K != R ||
        (with_inject && (h.inject.N != m->n_hc || h.inject.K != HCD))) {
        set_error("%s: hyper-connection shapes do not match n_hc %d x n_embd %d, rank %d", prefix, m->n_hc, m->n_embd,
                  R);
        return false;
    }
    return true;
}

// A numeric metadata array as uint64 values (U32 / I32 / U64 / I64 elements). Returns false if absent.
static bool kv_u64_array(gguf_model_t* gguf, const char* key, std::vector<uint64_t>& out) {
    int32_t type = -1;
    const void* data = nullptr;
    size_t n = 0;
    if (gguf_kv_get_array(gguf, key, &type, &data, &n) != 0) return false;
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        switch (type) {
            case 4: out[i] = ((const uint32_t*)data)[i]; break;
            case 5: out[i] = (uint64_t)(int64_t)((const int32_t*)data)[i]; break;
            case 10: case 11: memcpy(&out[i], (const char*)data + 8 * i, 8); break;
            default: return false;
        }
    }
    return true;
}

// qwen4exp hyperparameters (hyper-connections, PLE) and its global tensors; nothing for other architectures
static bool load_qwen4exp(inference_model* m, std::vector<int>& ple_layers) {
    const std::string a = m->model_name + ".";
    if (m->model_name != "qwen4exp") return true;  // (glm5-next's hyper_connection.* are its own mHC's)
    m->n_hc = (int)gguf_arch_int(m->gguf, "hyper_connection.count", 0);
    if (m->n_hc <= 0) return true;
    m->hc_rank = (int)gguf_arch_int(m->gguf, "hyper_connection.low_rank", 0);
    m->gdn_sigmoid_gate = true;
    if (m->hc_rank <= 0) { set_error("hyper_connection.low_rank missing"); return false; }
    if (!bind_hc_mix(m, m->gguf, "output_hc", m->hc_head, false)) return false;
    // QSA sparse attention (qsa.h): a decoder layer with compress ratio > 0 attends to its indexer's top_k / 4 blocks
    // (load_layer binds the indexer). The base model's MTP block is past the trunk (not in qsa_ratio): as a draft
    // head it attends densely, the same below top_k positions; above, only which drafts are accepted can differ
    // (the model verifies them)
    std::vector<uint64_t> ratios;
    m->qsa_ratio.clear();
    if (kv_u64_array(m->gguf, (a + "attention.compress_ratios").c_str(), ratios))
        for (size_t l = 0; l < ratios.size() && l < (size_t)m->n_layer; ++l) m->qsa_ratio.push_back((int)ratios[l]);
    bool any_qsa = false;
    for (int r : m->qsa_ratio) any_qsa |= r > 0;
    if (any_qsa) {
        m->qsa_heads = (int)gguf_arch_int(m->gguf, "attention.indexer.head_count", 0);
        m->qsa_dim = (int)gguf_arch_int(m->gguf, "attention.indexer.key_length", 0);
        const int top = (int)gguf_arch_int(m->gguf, "attention.indexer.top_k", 0);
        if (m->qsa_heads != QSA_IH || m->qsa_dim != QSA_IDIM || top <= 0 || top % 4 != 0) {
            set_error("QSA: indexer %d x %d top %d (4 x 128, and a top_k that is a multiple of 4)", m->qsa_heads,
                      m->qsa_dim, top);
            return false;
        }
        m->qsa_top = top / 4;
    }
    std::vector<uint64_t> pl;
    if (!kv_u64_array(m->gguf, (a + "ple.layers").c_str(), pl) || pl.empty()) return true;
    for (uint64_t l : pl) ple_layers.push_back((int)l);
    m->ple_ngram = (int)gguf_arch_int(m->gguf, "ple.ngram_size", 0);
    m->ple_per_ngram = (int)gguf_arch_int(m->gguf, "ple.heads_per_ngram", 0);
    m->ple_conv = (int)gguf_arch_int(m->gguf, "ple.conv_kernel", 0);
    m->ple_eos = (int)gguf_arch_int(m->gguf, "ple.eos_token_id", -1);
    m->ple_dim = (int)gguf_arch_int(m->gguf, "embedding_length_per_layer_input", 0);
    const int heads = (m->ple_ngram - 1) * m->ple_per_ngram;
    if (m->ple_ngram < 2 || m->ple_ngram > 8 || m->ple_per_ngram <= 0 || m->ple_conv < 1 || m->ple_eos < 0 ||
        heads * m->ple_dim != m->n_embd || !kv_u64_array(m->gguf, (a + "ple.layer_multipliers").c_str(), m->ple_mult) ||
        !kv_u64_array(m->gguf, (a + "ple.head_offsets").c_str(), m->ple_offset) ||
        !kv_u64_array(m->gguf, (a + "ple.head_vocab_sizes").c_str(), m->ple_vocab) ||
        (int)m->ple_mult.size() < m->ple_ngram || (int)m->ple_offset.size() != heads ||
        (int)m->ple_vocab.size() != heads) {
        set_error("bad PLE hparams (ngram %d, heads/ngram %d, dim %d, conv %d)", m->ple_ngram, m->ple_per_ngram,
                  m->ple_dim, m->ple_conv);
        return false;
    }
    if (!bind_weight(m->gguf, "per_layer_token_embd.weight", m->ple_table, true)) return false;
    for (int h = 0; h < heads; ++h)
        if (m->ple_table.K != m->ple_dim || m->ple_vocab[h] == 0 ||
            m->ple_offset[h] + m->ple_vocab[h] > (uint64_t)m->ple_table.N) {
            set_error("per_layer_token_embd: %d rows of %d do not hold PLE head %d", m->ple_table.N, m->ple_table.K, h);
            return false;
        }
    return true;
}

// Bind block i of GGUF g (the model's own file, or an MTP sidecar) into L: classify it, bind its tensors and
// check their shapes against the hyperparameters. A full-attention block takes the next KV cache layer.
static bool load_layer(inference_model* m, gguf_model_t* g, int i, LayerWeights& L, const std::vector<int>& ple_layers) {
    const int E = m->n_embd, HD = m->head_dim, HQ = m->n_head, HKV = m->n_head_kv, FF = m->n_ff;
    char name[128];
    auto nm = [&](int i, const char* t) { snprintf(name, sizeof(name), "blk.%d.%s", i, t); return name; };


    // --- Classify the block by the tensors it carries (Phase 20 Step 2) ---
    // ssm_alpha.weight => Gated DeltaNet linear attention; attn_q.weight => full attention. MTP (nextn) blocks
    // sit past n_layer and are never loaded here.
    const bool linear = find_tensor_index(g, nm(i, "ssm_alpha.weight")) >= 0 ||
                        find_tensor_index(g, nm(i, "ssm_beta_alpha.weight")) >= 0;
    const bool full = find_tensor_index(g, nm(i, "attn_q.weight")) >= 0;
    if (linear == full) {
        set_error("blk.%d: cannot classify (ssm_alpha=%d attn_q=%d)", i, linear, full);
        return false;
    }
    L.kind = linear ? LAYER_LINEAR_ATTN : LAYER_FULL_ATTN;
    if (full) L.kv_slot = m->n_kv_layers++;  // only attention layers get KV cache space

    if (m->n_hc > 0) {  // hyper-connection mixers in place of the norms
        if (!bind_hc_mix(m, g, nm(i, "hc_attn"), L.hc_attn, true) || !bind_hc_mix(m, g, nm(i, "hc_ffn"), L.hc_ffn, true))
            return false;
    } else {
        if (!bind_norm(g, nm(i, "attn_norm.weight"), E, L.attn_norm, true)) return false;
        // the FFN's norm: post_attention_norm (Qwen3.5 and later) or ffn_norm (Qwen3)
        const bool post = find_tensor_index(g, nm(i, "post_attention_norm.weight")) >= 0;
        if (!bind_norm(g, nm(i, post ? "post_attention_norm.weight" : "ffn_norm.weight"), E, L.ffn_norm, true))
            return false;
    }
    L.ple = std::find(ple_layers.begin(), ple_layers.end(), i) != ple_layers.end();
    if (L.ple) {
        const int HCD = m->n_hc * E;
        if (!bind_weight(g, nm(i, "ple_key.weight"), L.ple_key, true) ||
            !bind_weight(g, nm(i, "ple_value.weight"), L.ple_value, true) ||
            !bind_norm(g, nm(i, "ple_norm_key.weight"), HCD, L.ple_norm_key, true) ||
            !bind_norm(g, nm(i, "ple_norm_query.weight"), HCD, L.ple_norm_query, true) ||
            !bind_norm(g, nm(i, "ple_norm_conv.weight"), HCD, L.ple_norm_conv, true) ||
            !check_shape("ple_key", i, L.ple_key, HCD, E) || !check_shape("ple_value", i, L.ple_value, E, E))
            return false;
        const int idx = find_tensor_index(g, nm(i, "ple_conv1d.weight"));
        const int64_t* ne = idx >= 0 ? gguf_tensor_ne(g, idx) : nullptr;
        size_t bytes = 0;
        const void* p = idx >= 0 ? gguf_get_tensor_ptr(g, name, &bytes) : nullptr;
        if (!p || gguf_tensor_type(g, idx) != QT_F16 || ne[0] != m->ple_conv || ne[1] != HCD ||
            bytes != (size_t)m->ple_conv * HCD * 2) {
            set_error("blk.%d.ple_conv1d: expected F16[%d x %d]", i, m->ple_conv, HCD);
            return false;
        }
        L.ple_conv1d = (const uint16_t*)p;
    }

    if (L.kind == LAYER_LINEAR_ATTN) {
        const int DS = m->ssm_d_state, NG = m->ssm_n_group, NV = m->ssm_dt_rank, DI = m->ssm_d_inner;
        const int conv_dim = 2 * NG * DS + DI;
        if (m->ssm_d_conv < 2 || DS <= 0 || NG <= 0 || NV <= 0 || NV % NG != 0 || DI != NV * DS) {
            set_error("blk.%d: bad ssm hparams (d_conv %d d_state %d n_group %d dt_rank %d d_inner %d)", i,
                      m->ssm_d_conv, DS, NG, NV, DI);
            return false;
        }
        if (find_tensor_index(g, nm(i, "attn_qkv_gate.weight")) >= 0) {  // upstream's fused layout
            if (!bind_split(g, nm(i, "attn_qkv_gate.weight"), conv_dim, L.W_qkv, L.W_z)) return false;
        } else if (!bind_weight(g, nm(i, "attn_qkv.weight"), L.W_qkv, true) ||
                   !bind_weight(g, nm(i, "attn_gate.weight"), L.W_z, true)) {
            return false;
        }
        if (find_tensor_index(g, nm(i, "ssm_beta_alpha.weight")) >= 0) {
            if (!bind_split(g, nm(i, "ssm_beta_alpha.weight"), NV, L.W_beta, L.W_alpha)) return false;
        } else if (!bind_weight(g, nm(i, "ssm_alpha.weight"), L.W_alpha, true) ||
                   !bind_weight(g, nm(i, "ssm_beta.weight"), L.W_beta, true)) {
            return false;
        }
        if (!bind_weight(g, nm(i, "ssm_out.weight"), L.W_ssm_out, true)) return false;
        if (!bind_f32(g, nm(i, "ssm_conv1d.weight"), m->ssm_d_conv, conv_dim, L.ssm_conv1d)) return false;
        if (!bind_norm(g, nm(i, "ssm_dt.bias"), NV, L.ssm_dt, true)) return false;
        if (!bind_norm(g, nm(i, "ssm_a"), NV, L.ssm_a, true)) return false;
        if (!bind_norm(g, nm(i, "ssm_norm.weight"), DS, L.ssm_norm, true)) return false;
        if (!check_shape("attn_qkv", i, L.W_qkv, conv_dim, E) ||
            !check_shape("attn_gate", i, L.W_z, DI, E) ||
            !check_shape("ssm_alpha", i, L.W_alpha, NV, E) ||
            !check_shape("ssm_beta", i, L.W_beta, NV, E) ||
            !check_shape("ssm_out", i, L.W_ssm_out, E, DI)) return false;
    } else {
        if (!bind_weight(g, nm(i, "attn_q.weight"), L.Wq, true)) return false;
        if (!bind_weight(g, nm(i, "attn_k.weight"), L.Wk, true)) return false;
        if (!bind_weight(g, nm(i, "attn_v.weight"), L.Wv, true)) return false;
        if (!bind_weight(g, nm(i, "attn_output.weight"), L.Wo, true)) return false;
        // q / k RMSNorm (Qwen3 and later); Qwen2 has none, and biases on q / k / v instead
        const bool qk_norm = find_tensor_index(g, nm(i, "attn_q_norm.weight")) >= 0;
        if (!bind_norm(g, nm(i, "attn_q_norm.weight"), HD, L.q_norm, qk_norm)) return false;
        if (!bind_norm(g, nm(i, "attn_k_norm.weight"), HD, L.k_norm, qk_norm)) return false;
        if (!bind_norm(g, nm(i, "attn_q.bias"), L.Wq.N, L.bq, false)) return false;
        if (!bind_norm(g, nm(i, "attn_k.bias"), L.Wk.N, L.bk, false)) return false;
        if (!bind_norm(g, nm(i, "attn_v.bias"), L.Wv.N, L.bv, false)) return false;
        // Llama: RoPE on adjacent pairs (llama.cpp LLAMA_ROPE_TYPE_NORM; the converter permutes q / k for it), and
        // Llama 3's rope_freqs dividing each pair's frequency (its long-context scaling)
        if (m->model_name == "llama") {
            L.rope_norm = true;
            if (!bind_norm(g, "rope_freqs.weight", m->n_rot / 2, L.rope_ff, false)) return false;
        }
        // Gated attention (Qwen3.5 and later): attn_q holds Q and the output gate, head_dim each, interleaved per
        // head; Qwen3: Q only. The first attention layer decides, the others must agree.
        if (L.kv_slot == 0) m->attn_gated = L.Wq.N == 2 * HQ * HD;
        if (!check_shape("attn_q", i, L.Wq, (m->attn_gated ? 2 : 1) * HQ * HD, E) ||
            !check_shape("attn_k", i, L.Wk, HKV * HD, E) ||
            !check_shape("attn_v", i, L.Wv, HKV * HD, E) ||
            !check_shape("attn_output", i, L.Wo, E, HQ * HD)) return false;
        // QSA (qsa.h): a trunk layer with compress ratio > 0 attends through its indexer (the released model's
        // indexer tensors at ratio 0 are not used: dense; the MTP block is past the trunk, dense too)
        const bool qsa_layer = i < (int)m->qsa_ratio.size() && m->qsa_ratio[i] > 0;
        if (qsa_layer) {
            if (!bind_weight(g, nm(i, "indexer.q_proj.weight"), L.W_qsa_q, true) ||
                !bind_weight(g, nm(i, "indexer.k_proj.weight"), L.W_qsa_k, true) ||
                !bind_norm(g, nm(i, "indexer.q_norm.weight"), m->qsa_dim, L.qsa_qnorm, true) ||
                !bind_norm(g, nm(i, "indexer.k_norm.weight"), m->qsa_dim, L.qsa_knorm, true) ||
                !check_shape("indexer.q_proj", i, L.W_qsa_q, m->qsa_heads * m->qsa_dim, E) ||
                !check_shape("indexer.k_proj", i, L.W_qsa_k, m->qsa_dim, E))
                return false;
            L.qsa = true;
            L.qsa_slot = m->n_qsa_layers++;
        }
    }

    // FFN: MoE (router ffn_gate_inp + 3-D expert tensors + a sigmoid-gated shared expert, none in qwen3moe) or dense
    // SwiGLU
    L.moe = find_tensor_index(g, nm(i, "ffn_gate_inp.weight")) >= 0;
    if (L.moe) {
        const int NE = m->n_expert, FE = m->n_ff_exp, FS = m->n_ff_shexp;
        L.shexp = find_tensor_index(g, nm(i, "ffn_gate_shexp.weight")) >= 0;
        if (NE <= 0 || m->n_expert_used <= 0 || m->n_expert_used > NE || FE <= 0 || (L.shexp ? FS <= 0 : FS != 0)) {
            set_error("blk.%d: bad MoE hparams (experts %d used %d ff_exp %d ff_shexp %d)", i, NE,
                      m->n_expert_used, FE, FS);
            return false;
        }
        if (!bind_weight(g, nm(i, "ffn_gate_inp.weight"), L.W_router, true)) return false;
        if (!bind_weight(g, nm(i, "ffn_gate_exps.weight"), L.We_gate, true)) return false;
        if (!bind_weight(g, nm(i, "ffn_up_exps.weight"), L.We_up, true)) return false;
        if (!bind_weight(g, nm(i, "ffn_down_exps.weight"), L.We_down, true)) return false;
        if (!check_shape("ffn_gate_inp", i, L.W_router, NE, E) ||
            !check_shape("ffn_gate_exps", i, L.We_gate, NE * FE, E) ||
            !check_shape("ffn_up_exps", i, L.We_up, NE * FE, E) ||
            !check_shape("ffn_down_exps", i, L.We_down, NE * E, FE)) return false;
        if (L.shexp &&
            (!bind_weight(g, nm(i, "ffn_gate_shexp.weight"), L.W_gate, true) ||
             !bind_weight(g, nm(i, "ffn_up_shexp.weight"), L.W_up, true) ||
             !bind_weight(g, nm(i, "ffn_down_shexp.weight"), L.W_down, true) ||
             !bind_norm(g, nm(i, "ffn_gate_inp_shexp.weight"), E, L.shexp_gate, true) ||
             !check_shape("ffn_gate_shexp", i, L.W_gate, FS, E) || !check_shape("ffn_up_shexp", i, L.W_up, FS, E) ||
             !check_shape("ffn_down_shexp", i, L.W_down, E, FS)))
            return false;
    } else {
        if (!bind_weight(g, nm(i, "ffn_gate.weight"), L.W_gate, true)) return false;
        if (!bind_weight(g, nm(i, "ffn_up.weight"), L.W_up, true)) return false;
        if (!bind_weight(g, nm(i, "ffn_down.weight"), L.W_down, true)) return false;
        if (!check_shape("ffn_gate", i, L.W_gate, FF, E) ||
            !check_shape("ffn_up", i, L.W_up, FF, E) ||
            !check_shape("ffn_down", i, L.W_down, E, FF)) return false;
    }
    return true;
}

// A small integer metadata array (BOOL / U8 / I32 / U32 elements), e.g. Gemma-4's per-layer head counts and
// sliding-window pattern. Returns false if absent or of another type.
static bool kv_int_array(gguf_model_t* gguf, const char* key, std::vector<int>& out) {
    int32_t type = -1;
    const void* data = nullptr;
    size_t n = 0;
    if (gguf_kv_get_array(gguf, key, &type, &data, &n) != 0) return false;
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        switch (type) {
            case 0: case 7: out[i] = ((const uint8_t*)data)[i]; break;  // U8, BOOL
            case 4: out[i] = (int)((const uint32_t*)data)[i]; break;
            case 5: out[i] = ((const int32_t*)data)[i]; break;
            default: return false;
        }
    }
    return true;
}

// Gemma-4's per-layer attention shapes (llama.cpp gemma4.cpp): sliding-window layers (head_dim key_length_swa, RoPE
// over rope.dimension_count_swa dims at base rope.freq_base_swa) and global ones (key_length, rope.dimension_count,
// rope.freq_base, rope_freqs), and the counts that vary per layer
struct Gemma4Shape {
    std::vector<int> swa, n_kv;
    int hd = 0, hd_swa = 0, rot = 0, rot_swa = 0, window = 0, rot_pairs = 0;
    float base = 0.0f, base_swa = 0.0f;
};

static bool load_gemma4(inference_model* m, Gemma4Shape& g) {
    const std::string a = m->model_name + ".";
    if (!kv_int_array(m->gguf, (a + "attention.sliding_window_pattern").c_str(), g.swa) ||
        !kv_int_array(m->gguf, (a + "attention.head_count_kv").c_str(), g.n_kv) || (int)g.swa.size() != m->n_layer ||
        (int)g.n_kv.size() != m->n_layer) {
        set_error("gemma4: attention.sliding_window_pattern / head_count_kv must have %d entries", m->n_layer);
        return false;
    }
    g.hd = (int)gguf_arch_int(m->gguf, "attention.key_length", 0);
    g.hd_swa = (int)gguf_arch_int(m->gguf, "attention.key_length_swa", 0);
    g.rot = (int)gguf_arch_int(m->gguf, "rope.dimension_count", g.hd);
    g.rot_swa = (int)gguf_arch_int(m->gguf, "rope.dimension_count_swa", g.hd_swa);
    g.window = (int)gguf_arch_int(m->gguf, "attention.sliding_window", 0);
    g.base = gguf_arch_float(m->gguf, "rope.freq_base", 10000.0f);
    g.base_swa = gguf_arch_float(m->gguf, "rope.freq_base_swa", 10000.0f);
    if (gguf_arch_int(m->gguf, "attention.value_length", g.hd) != g.hd ||
        gguf_arch_int(m->gguf, "attention.value_length_swa", g.hd_swa) != g.hd_swa || g.hd <= 0 || g.hd_swa <= 0 ||
        g.window <= 0) {
        set_error("gemma4: needs key_length == value_length (%d, swa %d) and a sliding window", g.hd, g.hd_swa);
        return false;
    }
    if (gguf_arch_int(m->gguf, "embedding_length_per_layer_input", 0) != 0 ||
        gguf_arch_int(m->gguf, "attention.shared_kv_layers", 0) != 0) {
        set_error("gemma4: per-layer inputs and shared KV layers (E2B / E4B) are not supported");
        return false;
    }
    // rope_freqs (global layers): factor 1 for the first pairs, ~1e30 (no rotation) for the rest
    const float* ff = nullptr;
    if (!bind_norm(m->gguf, "rope_freqs.weight", g.rot / 2, ff, false)) return false;
    g.rot_pairs = g.rot / 2;
    if (ff) {
        g.rot_pairs = 0;
        while (g.rot_pairs < g.rot / 2 && ff[g.rot_pairs] == 1.0f) ++g.rot_pairs;
        for (int i = g.rot_pairs; i < g.rot / 2; ++i)
            if (ff[i] < 1e20f) {
                set_error("rope_freqs: factor %g at pair %d (only 1 then 'no rotation' is supported)", ff[i], i);
                return false;
            }
    }
    m->gemma4 = true;
    m->embd_scale = sqrtf((float)m->n_embd);
    m->logit_softcap = gguf_arch_float(m->gguf, "final_logit_softcapping", 0.0f);
    // scratch for the largest layer, KV cache rows of the widest (n_kv * head_dim) one
    int kv_row = 0;
    m->n_head_kv = 0;
    for (int i = 0; i < m->n_layer; ++i) {
        m->n_head_kv = std::max(m->n_head_kv, g.n_kv[i]);
        kv_row = std::max(kv_row, g.n_kv[i] * (g.swa[i] ? g.hd_swa : g.hd));
    }
    m->head_dim = std::max(g.hd, g.hd_swa);
    m->kv_head_dim = kv_row / m->n_head_kv;
    if (m->kv_head_dim * m->n_head_kv != kv_row) { set_error("gemma4: KV rows of %d values", kv_row); return false; }
    m->attn_gated = false;
    m->n_rot = g.rot;
    m->rope_freq_base = g.base;
    return true;
}

// EmbeddingGemma (gemma-embedding; llama.cpp gemma-embedding.cpp): Gemma-3 blocks as Gemma-4's dense ones (q / k
// norms, post norms, GeGLU) with one head size, sliding layers by period (every 6th layer global, the rest with a
// symmetric window of sliding_window, RoPE base 10000), bidirectional attention (no V norm, scale 1 / sqrt(head_dim)),
// and the output-normed rows pooled (pooling_type) into the embedding
static bool load_gemma_embedding(inference_model* m, Gemma4Shape& g) {
    const int period = (int)gguf_arch_int(m->gguf, "attention.sliding_window_pattern", 6);
    g.hd = g.hd_swa = (int)gguf_arch_int(m->gguf, "attention.key_length", m->head_dim);
    g.rot = g.rot_swa = (int)gguf_arch_int(m->gguf, "rope.dimension_count", g.hd);
    g.rot_pairs = g.rot / 2;
    g.window = (int)gguf_arch_int(m->gguf, "attention.sliding_window", 0);
    g.base = gguf_arch_float(m->gguf, "rope.freq_base", 10000.0f);
    g.base_swa = gguf_arch_float(m->gguf, "rope.freq_base_swa", 10000.0f);
    if (gguf_arch_int(m->gguf, "attention.value_length", g.hd) != g.hd || g.hd <= 0 || period <= 0 ||
        m->n_head_kv <= 0) {
        set_error("gemma-embedding: needs key_length == value_length (%d), a sliding window pattern", g.hd);
        return false;
    }
    if (find_tensor_index(m->gguf, "dense_2.weight") >= 0 || find_tensor_index(m->gguf, "dense_3.weight") >= 0) {
        set_error("gemma-embedding: the sentence-transformers dense layers are not supported");
        return false;
    }
    g.swa.resize(m->n_layer);
    g.n_kv.assign(m->n_layer, m->n_head_kv);
    for (int i = 0; i < m->n_layer; ++i) g.swa[i] = i % period < period - 1 && g.window > 0;
    m->gemma4 = true;
    m->embed_pooling = (int)gguf_arch_int(m->gguf, "pooling_type", 1);
    if (m->embed_pooling < 1 || m->embed_pooling > 3) {
        set_error("gemma-embedding: pooling_type %d (supported: 1 mean, 2 first, 3 last)", m->embed_pooling);
        return false;
    }
    m->embd_scale = sqrtf((float)m->n_embd);
    m->head_dim = m->kv_head_dim = g.hd;
    m->attn_gated = false;
    m->n_rot = g.rot;
    m->rope_freq_base = g.base;
    m->swa_ring_opt = 0;  // one batch from position 0: the whole history in the cache
    return true;
}

// Gemma 3 as a chat model (gemma3; llama.cpp gemma3.cpp; TranslateGemma 27B): EmbeddingGemma's blocks, causal, the LM
// head the token embeddings; the global layers (every attention.sliding_window_pattern-th) at RoPE base rope.freq_base
// with rope.scaling.factor dividing every pair's frequency (linear scaling: 8 for the 27B), the sliding ones at
// rope.freq_base_swa with a causal window; the scores scaled by 1 / sqrt(attention.query_pre_attn_scalar), no V norm
static bool load_gemma3(inference_model* m, Gemma4Shape& g) {
    const int period = (int)gguf_arch_int(m->gguf, "attention.sliding_window_pattern", 6);
    g.hd = g.hd_swa = (int)gguf_arch_int(m->gguf, "attention.key_length", m->head_dim);
    g.rot = g.rot_swa = (int)gguf_arch_int(m->gguf, "rope.dimension_count", g.hd);
    g.rot_pairs = g.rot / 2;
    g.window = (int)gguf_arch_int(m->gguf, "attention.sliding_window", 0);
    g.base = gguf_arch_float(m->gguf, "rope.freq_base", 1000000.0f);
    g.base_swa = gguf_arch_float(m->gguf, "rope.freq_base_swa", 10000.0f);
    if (gguf_arch_int(m->gguf, "attention.value_length", g.hd) != g.hd || g.hd <= 0 || period <= 0 ||
        m->n_head_kv <= 0 || g.window <= 0) {
        set_error("gemma3: needs key_length == value_length (%d), a sliding window and its pattern", g.hd);
        return false;
    }
    const float qpas = gguf_arch_float(m->gguf, "attention.query_pre_attn_scalar", (float)g.hd);
    const float factor = gguf_arch_float(m->gguf, "rope.scaling.factor", 1.0f);
    if (!(qpas > 0.0f) || !(factor > 0.0f)) {
        set_error("gemma3: query_pre_attn_scalar %g and rope.scaling.factor %g must be positive", qpas, factor);
        return false;
    }
    g.swa.resize(m->n_layer);
    g.n_kv.assign(m->n_layer, m->n_head_kv);
    for (int i = 0; i < m->n_layer; ++i) g.swa[i] = i % period < period - 1;
    m->gemma4 = true;
    m->gemma3 = true;
    m->attn_scale = 1.0f / sqrtf(qpas);
    m->rope_linear = factor == 1.0f ? 0.0f : factor;
    m->embd_scale = sqrtf((float)m->n_embd);
    m->head_dim = m->kv_head_dim = g.hd;
    m->attn_gated = false;
    m->n_rot = g.rot;
    m->rope_freq_base = g.base;
    return true;
}

// Gemma-4 block i: attention (sliding or global) with q / k norms, post-attention norm, then the dense GeGLU MLP and
// (if ffn_gate_inp is there) the experts, each with its own norms, their sum normed, and the layer output scale
static bool load_layer_gemma4(inference_model* m, int i, LayerWeights& L, const Gemma4Shape& g) {
    gguf_model_t* f = m->gguf;
    const int E = m->n_embd, HQ = m->n_head, FF = m->n_ff;
    char name[128];
    auto nm = [&](const char* t) { snprintf(name, sizeof(name), "blk.%d.%s", i, t); return name; };
    L.kind = LAYER_FULL_ATTN;
    L.kv_slot = m->n_kv_layers++;
    const bool swa = g.swa[i] != 0;
    L.head_dim = swa ? g.hd_swa : g.hd;
    L.n_head_kv = g.n_kv[i];
    L.n_rot = swa ? g.rot_swa : g.rot;
    L.rot_pairs = swa ? L.n_rot / 2 : g.rot_pairs;
    L.window = swa ? g.window : 0;
    L.rope_base = swa ? g.base_swa : g.base;
    const int HD = L.head_dim, HKV = L.n_head_kv;
    L.v_from_k = find_tensor_index(f, nm("attn_v.weight")) < 0;
    if (!bind_norm(f, nm("attn_norm.weight"), E, L.attn_norm, true) ||
        !bind_weight(f, nm("attn_q.weight"), L.Wq, true) || !bind_weight(f, nm("attn_k.weight"), L.Wk, true) ||
        (!L.v_from_k && !bind_weight(f, nm("attn_v.weight"), L.Wv, true)) ||
        !bind_weight(f, nm("attn_output.weight"), L.Wo, true) ||
        !bind_norm(f, nm("attn_q_norm.weight"), HD, L.q_norm, true) ||
        !bind_norm(f, nm("attn_k_norm.weight"), HD, L.k_norm, true) ||
        !bind_norm(f, nm("post_attention_norm.weight"), E, L.post_attn_norm, true) ||
        !bind_norm(f, nm("ffn_norm.weight"), E, L.ffn_norm, true) ||
        !bind_weight(f, nm("ffn_gate.weight"), L.W_gate, true) || !bind_weight(f, nm("ffn_up.weight"), L.W_up, true) ||
        !bind_weight(f, nm("ffn_down.weight"), L.W_down, true) ||
        !bind_norm(f, nm("post_ffw_norm.weight"), E, L.post_ffw_norm, true) ||
        !bind_norm(f, nm("layer_output_scale.weight"), 1, L.out_scale, false))
        return false;
    if (!check_shape("attn_q", i, L.Wq, HQ * HD, E) || !check_shape("attn_k", i, L.Wk, HKV * HD, E) ||
        (!L.v_from_k && !check_shape("attn_v", i, L.Wv, HKV * HD, E)) ||
        !check_shape("attn_output", i, L.Wo, E, HQ * HD) || !check_shape("ffn_gate", i, L.W_gate, FF, E) ||
        !check_shape("ffn_up", i, L.W_up, FF, E) || !check_shape("ffn_down", i, L.W_down, E, FF))
        return false;
    L.moe = find_tensor_index(f, nm("ffn_gate_inp.weight")) >= 0;
    if (!L.moe) return true;
    const int NE = m->n_expert, FE = m->n_ff_exp;
    if (NE <= 0 || m->n_expert_used <= 0 || m->n_expert_used > NE || FE <= 0) {
        set_error("blk.%d: bad MoE hparams (experts %d used %d ff_exp %d)", i, NE, m->n_expert_used, FE);
        return false;
    }
    if (!bind_weight(f, nm("ffn_gate_inp.weight"), L.W_router, true) ||
        !bind_norm(f, nm("ffn_gate_inp.scale"), E, L.router_scale, true) ||
        !bind_norm(f, nm("pre_ffw_norm_2.weight"), E, L.pre_ffw_norm2, true) ||
        !bind_norm(f, nm("post_ffw_norm_1.weight"), E, L.post_ffw_norm1, true) ||
        !bind_norm(f, nm("post_ffw_norm_2.weight"), E, L.post_ffw_norm2, true) ||
        !bind_weight(f, nm("ffn_gate_up_exps.weight"), L.We_gate_up, true) ||
        !bind_weight(f, nm("ffn_down_exps.weight"), L.We_down, true) ||
        !bind_norm(f, nm("ffn_down_exps.scale"), NE, L.exp_scale, false))
        return false;
    return check_shape("ffn_gate_inp", i, L.W_router, NE, E) &&
           check_shape("ffn_gate_up_exps", i, L.We_gate_up, NE * 2 * FE, E) &&
           check_shape("ffn_down_exps", i, L.We_down, NE * E, FE);
}

// Bind every per-layer tensor, classify each block, and check shapes against the hyperparameters
// Nemotron-H (nemotron_h_moe; llama.cpp nemotron-h.cpp): a block's kind from the per-layer arrays, as llama.cpp
// classifies it: head_count_kv[i] == 0 and feed_forward_length[i] == 0: Mamba-2; feed_forward_length[i] == 0:
// attention; else an FFN block
struct NemotronShape {
    std::vector<int> n_kv, n_ff;
};

static bool load_nemotron(inference_model* m, NemotronShape& g) {
    const std::string a = m->model_name + ".";
    if (!kv_int_array(m->gguf, (a + "attention.head_count_kv").c_str(), g.n_kv) ||
        !kv_int_array(m->gguf, (a + "feed_forward_length").c_str(), g.n_ff) || (int)g.n_kv.size() < m->n_layer ||
        (int)g.n_ff.size() < m->n_layer) {
        set_error("nemotron_h: per-layer head_count_kv / feed_forward_length missing");
        return false;
    }
    m->moe_latent = (int)gguf_arch_int(m->gguf, "moe_latent_size", 0);
    m->nemotron = true;
    m->n_head_kv = *std::max_element(g.n_kv.begin(), g.n_kv.begin() + m->n_layer);
    m->n_ff = 0;
    m->n_rot = 0;  // no RoPE: the Mamba-2 layers carry the positions
    m->attn_gated = false;
    m->expert_weights_scale = gguf_arch_float(m->gguf, "expert_weights_scale", 1.0f);
    m->expert_weights_norm = gguf_arch_int(m->gguf, "expert_weights_norm", 1) != 0;
    const int DI = m->ssm_d_inner, NH = m->ssm_dt_rank, NG = m->ssm_n_group, DS = m->ssm_d_state;
    if (m->ssm_d_conv < 2 || DI <= 0 || NH <= 0 || NG <= 0 || DS != 128 || DI % NH != 0 || NH % NG != 0 ||
        DI % NG != 0 || (DI / NG) % 256 != 0 || m->head_dim != 128) {
        set_error("nemotron_h: Mamba-2 shape (d_inner %d, heads %d, groups %d, d_state %d, head_dim %d) not supported",
                  DI, NH, NG, DS, m->head_dim);
        return false;
    }
    return true;
}

static bool load_layer_nemotron(inference_model* m, int i, LayerWeights& L, const NemotronShape& g) {
    gguf_model_t* f = m->gguf;
    const int E = m->n_embd, HQ = m->n_head, HD = m->head_dim;
    const int DI = m->ssm_d_inner, NH = m->ssm_dt_rank, NG = m->ssm_n_group, DS = m->ssm_d_state;
    const int conv_dim = DI + 2 * NG * DS;
    char name[128];
    auto nm = [&](const char* t) { snprintf(name, sizeof(name), "blk.%d.%s", i, t); return name; };
    if (!bind_norm(f, nm("attn_norm.weight"), E, L.attn_norm, true)) return false;
    if (g.n_kv[i] == 0 && g.n_ff[i] == 0) {
        L.kind = LAYER_MAMBA2;
        if (!bind_weight(f, nm("ssm_in.weight"), L.W_ssm_in, true) ||
            !bind_weight(f, nm("ssm_out.weight"), L.W_ssm_out, true) ||
            !bind_f32(f, nm("ssm_conv1d.weight"), m->ssm_d_conv, conv_dim, L.ssm_conv1d) ||
            !bind_norm(f, nm("ssm_conv1d.bias"), conv_dim, L.ssm_conv1d_b, true) ||
            !bind_norm(f, nm("ssm_dt.bias"), NH, L.ssm_dt, true) ||
            !bind_f32(f, nm("ssm_a"), 1, NH, L.ssm_a) || !bind_f32(f, nm("ssm_d"), 1, NH, L.ssm_d) ||
            !bind_f32(f, nm("ssm_norm.weight"), DI / NG, NG, L.ssm_norm))
            return false;
        return check_shape("ssm_in", i, L.W_ssm_in, 2 * DI + 2 * NG * DS + NH, E) &&
               check_shape("ssm_out", i, L.W_ssm_out, E, DI);
    }
    if (g.n_ff[i] == 0) {  // attention: no RoPE, no q/k norm, no gate
        L.kind = LAYER_FULL_ATTN;
        L.kv_slot = m->n_kv_layers++;
        L.n_head_kv = g.n_kv[i];
        if (!bind_weight(f, nm("attn_q.weight"), L.Wq, true) || !bind_weight(f, nm("attn_k.weight"), L.Wk, true) ||
            !bind_weight(f, nm("attn_v.weight"), L.Wv, true) || !bind_weight(f, nm("attn_output.weight"), L.Wo, true))
            return false;
        return check_shape("attn_q", i, L.Wq, HQ * HD, E) && check_shape("attn_k", i, L.Wk, L.n_head_kv * HD, E) &&
               check_shape("attn_v", i, L.Wv, L.n_head_kv * HD, E) && check_shape("attn_output", i, L.Wo, E, HQ * HD);
    }
    L.kind = LAYER_FFN;
    L.moe = find_tensor_index(f, nm("ffn_gate_inp.weight")) >= 0;
    if (!L.moe) {
        if (!bind_weight(f, nm("ffn_up.weight"), L.W_up, true) || !bind_weight(f, nm("ffn_down.weight"), L.W_down, true))
            return false;
        return check_shape("ffn_up", i, L.W_up, g.n_ff[i], E) && check_shape("ffn_down", i, L.W_down, E, g.n_ff[i]);
    }
    const int NE = m->n_expert, FE = m->n_ff_exp, FS = m->n_ff_shexp, ME = m->moe_latent > 0 ? m->moe_latent : E;
    if (NE <= 0 || m->n_expert_used <= 0 || m->n_expert_used > NE || FE <= 0 || FS <= 0) {
        set_error("blk.%d: bad MoE hparams (experts %d used %d ff_exp %d ff_shexp %d)", i, NE, m->n_expert_used, FE, FS);
        return false;
    }
    if (m->moe_latent > 0 &&  // the latent MoE (Super): the experts between ffn_latent_down and ffn_latent_up
        (!bind_weight(f, nm("ffn_latent_down.weight"), L.W_lat_down, true) ||
         !bind_weight(f, nm("ffn_latent_up.weight"), L.W_lat_up, true) ||
         !check_shape("ffn_latent_down", i, L.W_lat_down, ME, E) || !check_shape("ffn_latent_up", i, L.W_lat_up, E, ME)))
        return false;
    if (!bind_weight(f, nm("ffn_gate_inp.weight"), L.W_router, true) ||
        !bind_norm(f, nm("exp_probs_b.bias"), NE, L.exp_probs_b, true) ||
        !bind_weight(f, nm("ffn_up_exps.weight"), L.We_up, true) ||
        !bind_weight(f, nm("ffn_down_exps.weight"), L.We_down, true) ||
        !bind_weight(f, nm("ffn_up_shexp.weight"), L.W_up, true) ||
        !bind_weight(f, nm("ffn_down_shexp.weight"), L.W_down, true))
        return false;
    return check_shape("ffn_gate_inp", i, L.W_router, NE, E) && check_shape("ffn_up_exps", i, L.We_up, NE * FE, ME) &&
           check_shape("ffn_down_exps", i, L.We_down, NE * ME, FE) && check_shape("ffn_up_shexp", i, L.W_up, FS, E) &&
           check_shape("ffn_down_shexp", i, L.W_down, E, FS);
}

// A float array of the GGUF metadata (F32 or F64 elements)
static bool kv_float_array(gguf_model_t* gguf, const char* key, std::vector<float>& out) {
    int32_t type = -1;
    const void* data = nullptr;
    size_t n = 0;
    if (gguf_kv_get_array(gguf, key, &type, &data, &n) != 0) return false;
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        if (type == 6) out[i] = ((const float*)data)[i];
        else if (type == 12) out[i] = (float)((const double*)data)[i];
        else return false;
    }
    return true;
}

// GLM-5.3-Flash (glm5-next; llama.cpp glm5-next.cpp load_arch_hparams): a block is KDA where head_count_kv[i] is
// 0, else MLA with the DSA indexer (indexer.types[i]: its own indexer, else the previous layer's selection)
struct GlmShape {
    std::vector<int> n_kv, ix_types;
    std::vector<float> clamp, clamp_sh;
};

static bool load_glm5next(inference_model* m, GlmShape& g) {
    const std::string a = m->model_name + ".";
    auto I = [&](const char* k, int64_t d) { return (int)gguf_arch_int(m->gguf, k, d); };
    auto F = [&](const char* k, float d) { return gguf_arch_float(m->gguf, k, d); };
    m->glm5 = true;
    if (!kv_int_array(m->gguf, (a + "attention.head_count_kv").c_str(), g.n_kv) ||
        (int)g.n_kv.size() < m->n_layer + m->n_nextn) {
        set_error("glm5-next: per-layer attention.head_count_kv missing");
        return false;
    }
    if (!kv_int_array(m->gguf, (a + "attention.indexer.types").c_str(), g.ix_types)) g.ix_types.clear();
    if (!kv_float_array(m->gguf, (a + "swiglu_clamp_exp").c_str(), g.clamp)) g.clamp.clear();
    if (!kv_float_array(m->gguf, (a + "swiglu_clamp_shexp").c_str(), g.clamp_sh)) g.clamp_sh = g.clamp;
    m->hc_mult = I("hyper_connection.count", 0);
    m->hc_sinkhorn_iters = I("hyper_connection.sinkhorn_iterations", 0);
    m->hc_eps = F("hyper_connection.epsilon", 1e-6f);
    m->n_dense_lead = I("leading_dense_block_count", 0);
    m->kda_head_dim = I("kda.head_dim", 0);
    m->kda_gate_lower_bound = F("kda.gate_lower_bound", -INFINITY);
    m->q_lora = I("attention.q_lora_rank", 0);
    m->kv_lora = I("attention.kv_lora_rank", 0);
    m->k_mla = I("attention.key_length_mla", 0);
    m->v_mla = I("attention.value_length_mla", 0);
    m->ix_heads = I("attention.indexer.head_count", 0);
    m->ix_dim = I("attention.indexer.key_length", 0);
    m->ix_topk = I("attention.indexer.top_k", 0);
    m->ix_kpool = I("attention.indexer.kpool", 0);
    m->ix_select_tail = I("attention.indexer.kpool_select_tail", 1) != 0;
    m->ln_eps = F("attention.layer_norm_epsilon", 1e-6f);
    m->expert_weights_scale = F("expert_weights_scale", 1.0f);
    m->expert_weights_norm = I("expert_weights_norm", 1) != 0;
    m->n_head_kv = 0;
    m->n_rot = 0;  // NoPE: KDA carries the positions
    m->attn_gated = false;
    if (I("expert_gating_func", 2) != 2) { set_error("glm5-next: only sigmoid expert gating is supported"); return false; }
    if (m->hc_mult != 4 || m->hc_sinkhorn_iters < 1) {
        set_error("glm5-next: mHC with %d streams, %d Sinkhorn iterations not supported", m->hc_mult, m->hc_sinkhorn_iters);
        return false;
    }
    if (m->kda_head_dim <= 0 || m->q_lora <= 0 || m->kv_lora <= 0 || m->k_mla <= 0 || m->v_mla <= 0 ||
        m->ix_heads <= 0 || m->ix_dim <= 0 || m->ix_kpool < 2 || m->ix_topk % m->ix_kpool != 0 || m->ssm_d_conv < 2) {
        set_error("glm5-next: bad KDA / MLA / indexer hparams (kda head %d, q_lora %d, kv_lora %d, k/v %d/%d, "
                  "indexer %d x %d top %d kpool %d, conv %d)", m->kda_head_dim, m->q_lora, m->kv_lora, m->k_mla,
                  m->v_mla, m->ix_heads, m->ix_dim, m->ix_topk, m->ix_kpool, m->ssm_d_conv);
        return false;
    }
    if (m->kda_head_dim != 128 || m->kv_lora % 32 != 0 || m->kv_lora > 512 || m->ix_dim % 32 != 0 || m->ix_dim > 256 ||
        m->ix_heads * m->ix_dim > 8192 || m->ix_topk + m->ix_kpool > 2304) {  // the GPU kernels' (glm5_gpu.hip) limits
        set_error("glm5-next: KDA head %d (128 supported), kv_lora %d, indexer %d x %d top %d not supported",
                  m->kda_head_dim, m->kv_lora, m->ix_heads, m->ix_dim, m->ix_topk);
        return false;
    }
    if (gguf_arch_int(m->gguf, "rope.dimension_count", 0) != 0) {
        set_error("glm5-next: only NoPE MLA (rope.dimension_count 0) is supported");
        return false;
    }
    return true;
}

static bool bind_hc_sinkhorn(inference_model* m, int i, const char* which, HcSinkhorn& h) {
    gguf_model_t* f = m->gguf;
    const int HC = m->hc_mult, MIX = (2 + HC) * HC;
    char name[128];
    auto nm = [&](const char* t) { snprintf(name, sizeof(name), "blk.%d.hc_%s_%s.weight", i, which, t); return name; };
    if (!bind_weight(f, nm("fn"), h.fn, true) || !bind_norm(f, nm("base"), MIX, h.base, true) ||
        !bind_norm(f, nm("scale"), 3, h.scale, true))
        return false;
    char what[32];
    snprintf(what, sizeof what, "hc_%s_fn", which);
    return check_shape(what, i, h.fn, MIX, HC * m->n_embd);
}

static bool load_layer_glm5next(inference_model* m, int i, LayerWeights& L, const GlmShape& g) {
    gguf_model_t* f = m->gguf;
    const int E = m->n_embd, H = m->n_head;
    char name[128];
    auto nm = [&](const char* t) { snprintf(name, sizeof(name), "blk.%d.%s", i, t); return name; };
    if (!bind_norm(f, nm("attn_norm.weight"), E, L.attn_norm, true) ||
        !bind_norm(f, nm("ffn_norm.weight"), E, L.ffn_norm, true) || !bind_hc_sinkhorn(m, i, "attn", L.hcs_attn) ||
        !bind_hc_sinkhorn(m, i, "ffn", L.hcs_ffn))
        return false;
    L.swiglu_limit = i < (int)g.clamp.size() ? g.clamp[i] : 0.0f;
    L.swiglu_limit_sh = i < (int)g.clamp_sh.size() ? g.clamp_sh[i] : L.swiglu_limit;
    if (g.n_kv[i] == 0) {
        L.kind = LAYER_KDA;
        const int HD = m->kda_head_dim, DI = H * HD, DC = m->ssm_d_conv;
        static const char* const conv[3] = {"ssm_conv1d_q.weight", "ssm_conv1d_k.weight", "ssm_conv1d_v.weight"};
        for (int c = 0; c < 3; ++c) {  // F32 [d_conv, 1, d_inner(, 1)]: d_inner rows of d_conv taps
            const int idx = find_tensor_index(f, nm(conv[c]));
            const int64_t* ne = idx >= 0 ? gguf_tensor_ne(f, idx) : nullptr;
            size_t bytes = 0;
            const void* p = idx >= 0 ? gguf_get_tensor_ptr(f, name, &bytes) : nullptr;
            if (!p || !ne || gguf_tensor_type(f, idx) != QT_F32 || ne[0] != DC || bytes != (size_t)DC * DI * 4) {
                set_error("%s: expected F32 [%d x 1 x %d]", name, DC, DI);
                return false;
            }
            L.kda_conv[c] = (const float*)p;
        }
        if (!bind_weight(f, nm("attn_q.weight"), L.Wq, true) || !bind_weight(f, nm("attn_k.weight"), L.Wk, true) ||
            !bind_weight(f, nm("attn_v.weight"), L.Wv, true) || !bind_weight(f, nm("attn_output.weight"), L.Wo, true) ||
            !bind_weight(f, nm("ssm_f_a.weight"), L.W_f_a, true) || !bind_weight(f, nm("ssm_f_b.weight"), L.W_f_b, true) ||
            !bind_weight(f, nm("ssm_g_a.weight"), L.W_g_a, true) || !bind_weight(f, nm("ssm_g_b.weight"), L.W_g_b, true) ||
            !bind_weight(f, nm("ssm_beta.weight"), L.W_beta, true) ||
            !bind_norm(f, nm("ssm_a"), H, L.ssm_a, true) || !bind_norm(f, nm("ssm_dt.bias"), DI, L.ssm_dt, true) ||
            !bind_norm(f, nm("ssm_norm.weight"), HD, L.ssm_norm, true))
            return false;
        if (!check_shape("attn_q", i, L.Wq, DI, E) || !check_shape("attn_k", i, L.Wk, DI, E) ||
            !check_shape("attn_v", i, L.Wv, DI, E) || !check_shape("attn_output", i, L.Wo, E, DI) ||
            !check_shape("ssm_f_a", i, L.W_f_a, HD, E) || !check_shape("ssm_f_b", i, L.W_f_b, DI, HD) ||
            !check_shape("ssm_g_a", i, L.W_g_a, HD, E) || !check_shape("ssm_g_b", i, L.W_g_b, DI, HD) ||
            !check_shape("ssm_beta", i, L.W_beta, H, E))
            return false;
    } else {
        L.kind = LAYER_MLA_DSA;
        L.kv_slot = m->n_mla_layers++;
        L.ix_full = g.ix_types.empty() || (i < (int)g.ix_types.size() && g.ix_types[i] != 0);
        const int QL = m->q_lora, KL = m->kv_lora, KM = m->k_mla, VM = m->v_mla, IH = m->ix_heads, ID = m->ix_dim;
        if (!bind_weight(f, nm("attn_q_a.weight"), L.W_q_a, true) ||
            !bind_norm(f, nm("attn_q_a_norm.weight"), QL, L.q_a_norm, true) ||
            !bind_weight(f, nm("attn_q_b.weight"), L.W_q_b, true) ||
            !bind_weight(f, nm("attn_kv_a_mqa.weight"), L.W_kv_a, true) ||
            !bind_norm(f, nm("attn_kv_a_norm.weight"), KL, L.kv_a_norm, true) ||
            !bind_weight(f, nm("attn_k_b.weight"), L.W_k_b, true) || !bind_weight(f, nm("attn_v_b.weight"), L.W_v_b, true) ||
            !bind_weight(f, nm("attn_output.weight"), L.Wo, true))
            return false;
        if (!check_shape("attn_q_a", i, L.W_q_a, QL, E) || !check_shape("attn_q_b", i, L.W_q_b, H * KM, QL) ||
            !check_shape("attn_kv_a_mqa", i, L.W_kv_a, KL, E) || !check_shape("attn_k_b", i, L.W_k_b, H * KL, KM) ||
            !check_shape("attn_v_b", i, L.W_v_b, H * VM, KL) || !check_shape("attn_output", i, L.Wo, E, H * VM))
            return false;
        if (L.ix_full) {
            if (!bind_weight(f, nm("indexer.attn_q_b.weight"), L.W_ix_q_b, true) ||
                !bind_weight(f, nm("indexer.attn_k.weight"), L.W_ix_k, true) ||
                !bind_norm(f, nm("indexer.k_norm.weight"), ID, L.ix_k_norm, true) ||
                !bind_norm(f, nm("indexer.k_norm.bias"), ID, L.ix_k_norm_b, true) ||
                !bind_weight(f, nm("indexer.proj.weight"), L.W_ix_proj, true) ||
                !bind_weight(f, nm("indexer_compressor_gate.weight"), L.W_ix_gate, true) ||
                !bind_weight(f, nm("indexer_compressor_ape.weight"), L.W_ix_ape, true))
                return false;
            if (!check_shape("indexer.attn_q_b", i, L.W_ix_q_b, IH * ID, QL) ||
                !check_shape("indexer.attn_k", i, L.W_ix_k, ID, E) || !check_shape("indexer.proj", i, L.W_ix_proj, IH, E) ||
                !check_shape("indexer_compressor_gate", i, L.W_ix_gate, ID, E) ||
                !check_shape("indexer_compressor_ape", i, L.W_ix_ape, m->ix_kpool, ID))
                return false;
        } else {  // a shared indexer: the selection of the MLA layer before it, which must exist
            bool prev = false;
            for (int j = i - 1; j >= 0 && !prev; --j) prev = m->layers[j].kind == LAYER_MLA_DSA;
            if (!prev) { set_error("blk.%d: a shared indexer with no MLA layer before it", i); return false; }
        }
    }
    // the FFN: dense in the leading layers, else the routed experts and the shared expert
    if (i < m->n_dense_lead) {
        if (!bind_weight(f, nm("ffn_gate.weight"), L.W_gate, true) || !bind_weight(f, nm("ffn_up.weight"), L.W_up, true) ||
            !bind_weight(f, nm("ffn_down.weight"), L.W_down, true))
            return false;
        return check_shape("ffn_gate", i, L.W_gate, m->n_ff, E) && check_shape("ffn_up", i, L.W_up, m->n_ff, E) &&
               check_shape("ffn_down", i, L.W_down, E, m->n_ff);
    }
    L.moe = true;
    L.shexp = true;
    const int NE = m->n_expert, FE = m->n_ff_exp;
    const int FS = FE * (int)gguf_arch_int(f, "expert_shared_count", 1);
    m->n_ff_shexp = std::max(m->n_ff_shexp, FS);  // the scratch's FFN rows hold the shared expert too
    if (NE <= 0 || m->n_expert_used <= 0 || m->n_expert_used > NE || FE <= 0) {
        set_error("blk.%d: bad MoE hparams (experts %d used %d ff_exp %d)", i, NE, m->n_expert_used, FE);
        return false;
    }
    if (!bind_weight(f, nm("ffn_gate_inp.weight"), L.W_router, true) ||
        !bind_norm(f, nm("exp_probs_b.bias"), NE, L.exp_probs_b, true) ||
        !bind_weight(f, nm("ffn_gate_exps.weight"), L.We_gate, true) ||
        !bind_weight(f, nm("ffn_up_exps.weight"), L.We_up, true) ||
        !bind_weight(f, nm("ffn_down_exps.weight"), L.We_down, true) ||
        !bind_weight(f, nm("ffn_gate_shexp.weight"), L.W_gate, true) ||
        !bind_weight(f, nm("ffn_up_shexp.weight"), L.W_up, true) ||
        !bind_weight(f, nm("ffn_down_shexp.weight"), L.W_down, true))
        return false;
    return check_shape("ffn_gate_inp", i, L.W_router, NE, E) && check_shape("ffn_gate_exps", i, L.We_gate, NE * FE, E) &&
           check_shape("ffn_up_exps", i, L.We_up, NE * FE, E) && check_shape("ffn_down_exps", i, L.We_down, NE * E, FE) &&
           check_shape("ffn_gate_shexp", i, L.W_gate, FS, E) && check_shape("ffn_up_shexp", i, L.W_up, FS, E) &&
           check_shape("ffn_down_shexp", i, L.W_down, E, FS);
}

static bool load_model_weights(inference_model* m, const std::vector<int>& ple_layers) {
    m->layers.resize(m->n_layer);
    Gemma4Shape g4;
    NemotronShape gn;
    GlmShape gg;
    if (m->model_name == "gemma4" && !load_gemma4(m, g4)) return false;
    if (m->model_name == "gemma-embedding" && !load_gemma_embedding(m, g4)) return false;
    if (m->model_name == "gemma3" && !load_gemma3(m, g4)) return false;
    if (m->model_name == "nemotron_h_moe" && !load_nemotron(m, gn)) return false;
    if (m->model_name == "glm5-next" && !load_glm5next(m, gg)) return false;
    for (int i = 0; i < m->n_layer; ++i)
        if (!(m->gemma4     ? load_layer_gemma4(m, i, m->layers[i], g4)
              : m->nemotron ? load_layer_nemotron(m, i, m->layers[i], gn)
              : m->glm5     ? load_layer_glm5next(m, i, m->layers[i], gg)
                            : load_layer(m, m->gguf, i, m->layers[i], ple_layers)))
            return false;
    return true;
}

// ======================== C API IMPLEMENTATION ========================

inference_model_t* inference_load_model(const char* gguf_path) { return inference_load_model_ex(gguf_path, nullptr); }

const char* inference_stage_info(const inference_model_t* m) { return m ? m->stage_info.c_str() : ""; }

size_t inference_quant_row_size(int type, long long ncols) { return qt_row_size(type, ncols); }

int inference_quant_can_encode(int dst_type) { return qz_supported(dst_type); }

int inference_quantize(int dst_type, void* dst, int src_type, const void* src, long long nrows, long long ncols,
                       int n_threads) {
    return inference_quantize_im(dst_type, dst, src_type, src, nrows, ncols, nullptr, n_threads);
}

int inference_quantize_im(int dst_type, void* dst, int src_type, const void* src, long long nrows, long long ncols,
                          const float* imatrix, int n_threads) {
    char err[256];
    if (qz_quantize_im(dst_type, dst, src_type, src, nrows, ncols, imatrix, n_threads, err, sizeof err) != 0) {
        set_error("%s", err);
        return INFERENCE_ERR_INVALID_ARG;
    }
    return 0;
}

int inference_quantize_fp8_blocks(int dst_type, void* dst, const void* src, const float* scale, long long nrows,
                                  long long ncols, int block_rows, int block_cols, long long scale_cols, int n_threads) {
    char err[256];
    if (qz_quantize_fp8_blocks(dst_type, dst, (const uint8_t*)src, scale, nrows, ncols, block_rows, block_cols,
                               scale_cols, n_threads, err, sizeof err) != 0) {
        set_error("%s", err);
        return INFERENCE_ERR_INVALID_ARG;
    }
    return 0;
}

int inference_model_info(const char* path, inference_model_info_t* out) {
    clear_error();
    if (!path || !out) { set_error("NULL argument"); return -1; }
    memset(out, 0, sizeof(*out));
    out->kind = INFERENCE_MODEL_UNSUPPORTED;
    gguf_model_t* g = gguf_mmap_open(path);
    if (!g) { set_error("%s: not a GGUF file", path); return -1; }
    out->n_files = gguf_n_maps(g);
    for (int i = 0; i < out->n_files; ++i) {
        size_t sz = 0;
        gguf_map_at(g, i, &sz);
        out->bytes += sz;
    }
    const char* arch = gguf_arch(g);
    snprintf(out->arch, sizeof(out->arch), "%s", arch ? arch : "");
    out->n_ctx_train = gguf_context_length(g) > 0 ? gguf_context_length(g) : 0;
    // general.sampling.*: a value of another type than its key's is logged and left out (has_* stays 0)
    {
        static const int32_t kGgufU32 = 4, kGgufI32 = 5, kGgufF32 = 6;  // GGUF value types
        const int64_t it = gguf_find_kv(g, "general.sampling.temp");
        if (it >= 0 && gguf_kv_type(g, it) == kGgufF32 && gguf_kv_get_f32(g, it, &out->temp) == 0) out->has_temp = 1;
        else if (it >= 0) INFER_LOG("model_info: general.sampling.temp is not float32: ignored\n");
        const int64_t ik = gguf_find_kv(g, "general.sampling.top_k");
        const int t_k = ik >= 0 ? gguf_kv_type(g, ik) : 0;
        if (ik >= 0 && (t_k == kGgufI32 || t_k == kGgufU32) && gguf_kv_get_i32(g, ik, &out->top_k) == 0) out->has_top_k = 1;
        else if (ik >= 0) INFER_LOG("model_info: general.sampling.top_k is not int32 or uint32: ignored\n");
        const int64_t ip = gguf_find_kv(g, "general.sampling.top_p");
        if (ip >= 0 && gguf_kv_type(g, ip) == kGgufF32 && gguf_kv_get_f32(g, ip, &out->top_p) == 0) out->has_top_p = 1;
        else if (ip >= 0) INFER_LOG("model_info: general.sampling.top_p is not float32: ignored\n");
        const int64_t im = gguf_find_kv(g, "general.sampling.min_p");
        if (im >= 0 && gguf_kv_type(g, im) == kGgufF32 && gguf_kv_get_f32(g, im, &out->min_p) == 0) out->has_min_p = 1;
        else if (im >= 0) INFER_LOG("model_info: general.sampling.min_p is not float32: ignored\n");
    }
    // the architectures the loader runs (ARCHITECTURE.md, models)
    static const char* const archs[] = {"qwen2",    "qwen3",  "qwen3moe", "qwen35",         "qwen35moe",
                                        "qwen4exp", "gemma4", "llama",    "nemotron_h_moe", "gemma-embedding",
                                        "glm5-next", "gemma3"};
    bool known = false;
    for (const char* a : archs) known = known || (arch && !strcmp(arch, a));
    const int64_t ty = gguf_find_kv(g, "general.type");
    const char* gtype = ty >= 0 ? gguf_kv_str_val(g, ty) : nullptr;
    bool layer0 = false;
    const int64_t nt = gguf_n_tensors(g);
    int bad_type = -1;
    for (int64_t i = 0; i < nt; ++i) {
        const char* name = gguf_tensor_name(g, i);
        if (!strncmp(name, "blk.0.", 6)) layer0 = true;
        if (bad_type < 0 && !qt_get_traits(gguf_tensor_type(g, i))) bad_type = gguf_tensor_type(g, i);
        // K and V widths of the attention layers (an F16 cache's bytes per position)
        const char* dot = strncmp(name, "blk.", 4) ? nullptr : strchr(name + 4, '.');
        // (GLM-5.3's KDA layers have attn_k / attn_v too, but no cache: its MLA layers keep a latent row of
        // kv_lora values and its indexer a key | gate | pooled row of 3 x its key width per position, F16 here)
        const bool glm = arch && !strcmp(arch, "glm5-next");
        if (dot && !glm && (!strcmp(dot, ".attn_k.weight") || !strcmp(dot, ".attn_v.weight")))
            out->kv_bytes_per_token += 2ull * (unsigned long long)gguf_tensor_ne(g, i)[1];
        if (dot && glm && !strcmp(dot, ".attn_kv_a_mqa.weight"))
            out->kv_bytes_per_token += 2ull * (unsigned long long)gguf_tensor_ne(g, i)[1];
        if (dot && glm && !strcmp(dot, ".indexer.attn_k.weight"))
            out->kv_bytes_per_token += 2ull * 3 * (unsigned long long)gguf_tensor_ne(g, i)[1];
    }
    if (gtype && strcmp(gtype, "model"))
        snprintf(out->why, sizeof(out->why), "not a model (general.type %s)", gtype);
    else if (!arch)
        snprintf(out->why, sizeof(out->why), "no general.architecture");
    else if (!known)
        snprintf(out->why, sizeof(out->why), "architecture %s is not supported", arch);
    else if (bad_type >= 0)
        snprintf(out->why, sizeof(out->why), "tensor type %d is not supported", bad_type);
    else if (!strcmp(arch, "gemma-embedding"))
        out->kind = INFERENCE_MODEL_EMBEDDING;
    else if (!layer0 && gguf_arch_int(g, "nextn_predict_layers", 0) > 0)
        out->kind = INFERENCE_MODEL_DRAFT;  // the MTP layers alone: a draft head for its model
    else
        out->kind = INFERENCE_MODEL_CHAT;
    gguf_mmap_close(g);
    return 0;
}

// The tensors the CPU reads a few rows of, never whole: the PLE table, and the token embeddings when the LM head is a
// tensor of its own (the CPU decodes their rows). Neither staged nor read ahead (Qwen4-35B-A3B's PLE table is 21.8 GB
// of its 41.7 GB file)
static bool cpu_rows_only(gguf_model_t* g, const char* name) {
    if (!strcmp(name, "per_layer_token_embd.weight")) return true;
    return !strcmp(name, "token_embd.weight") && find_tensor_index(g, "output.weight") >= 0;
}

// The tensors staged (inference_load_opts.stage_dir): what the GPU reads. Not the tensors the CPU reads rows of
// (cpu_rows_only), nor the MTP (nextn) blocks after the decoder stack
static void stage_model_tensors(inference_model* m, const char* dir) {
    const int n_layer = m->n_layer;
    auto keep = [&](const char* name) {
        if (cpu_rows_only(m->gguf, name)) return false;
        int blk = -1;
        if (sscanf(name, "blk.%d.", &blk) == 1 && blk >= n_layer) return false;
        return true;
    };
    std::string why;
    char b[512];
    if (model_stage(m->gguf, dir, keep, m->stage, why)) {
        snprintf(b, sizeof b, "%s %s (%zu MB)", m->stage.reused ? "reused" : "staged", m->stage.path.c_str(),
                 m->stage.staged >> 20);
    } else {
        snprintf(b, sizeof b, "not staged: %s", why.c_str());
    }
    m->stage_info = b;
    INFER_LOG("[stage] %s\n", b);
}

// The load from an opened GGUF (inference_load_model_ex, inference_load_finish): the model owns gguf from here
static inference_model_t* load_opened(gguf_model_t* gguf, const inference_load_opts* opts);

inference_model_t* inference_load_model_ex(const char* gguf_path, const inference_load_opts* opts) {
    clear_error();
    if (!gguf_path) { set_error("NULL path"); return nullptr; }

    INFER_LOG("[LOAD] Starting load_model for %s\n", gguf_path);
    gguf_model_t* g = gguf_mmap_open(gguf_path);
    if (!g) { set_error("gguf_mmap_open failed"); return nullptr; }
    return load_opened(g, opts);
}

static inference_model_t* load_opened(gguf_model_t* gguf, const inference_load_opts* opts) {
    inference_model_t* m = new inference_model();
    m->gguf = gguf;

    // Read model metadata from GGUF (Phase 15.1)
    int64_t n_layer = gguf_block_count(m->gguf);
    if (n_layer <= 0) { set_error("block_count not found in GGUF"); delete m; return nullptr; }

    int64_t n_embd = gguf_embedding_length(m->gguf);
    if (n_embd <= 0) { set_error("embedding_length not found in GGUF"); delete m; return nullptr; }

    int64_t n_head = gguf_head_count(m->gguf);
    int64_t n_head_kv = gguf_head_count_kv(m->gguf);

    // head_dim: attention.key_length when present (Qwen3.5: 256, not n_embd/n_head = 160)
    int64_t hd = gguf_arch_int(m->gguf, "attention.key_length", n_head > 0 ? n_embd / n_head : 0);

    // vocab_size: prefer tokenizer.ggml.vocab_size or array length
    int64_t vs = gguf_vocab_size(m->gguf);
    if (vs <= 0) {
        const char** tok_arr = nullptr; size_t tok_cnt = 0;
        if (gguf_kv_get_string_array(m->gguf, "tokenizer.ggml.tokens", &tok_arr, &tok_cnt) == 0) {
            vs = (int64_t)tok_cnt;
        }
    }
    if (vs <= 0) { set_error("vocab_size not found in GGUF"); delete m; return nullptr; }

    int64_t ctx_len = gguf_context_length(m->gguf);
    if (ctx_len <= 0) ctx_len = 4096;  // fallback default

    // Read architecture string from GGUF
    const char* arch = gguf_arch(m->gguf);
    m->model_name = arch ? arch : "qwen3-unknown";

    // block_count includes the trailing MTP (nextn) blocks; they are not part of the decoder stack
    m->n_nextn = (int)gguf_arch_int(m->gguf, "nextn_predict_layers", 0);
    m->n_layer = (int)n_layer - m->n_nextn;
    m->n_embd = (int)n_embd;
    m->n_head = (int)n_head;
    m->n_head_kv = (int)n_head_kv;
    m->head_dim = (int)hd;
    m->vocab_size = (int)vs;
    m->n_ff = (int)gguf_arch_int(m->gguf, "feed_forward_length", 0);
    m->n_expert = (int)gguf_arch_int(m->gguf, "expert_count", 0);
    m->n_expert_used = (int)gguf_arch_int(m->gguf, "expert_used_count", 0);
    m->n_ff_exp = (int)gguf_arch_int(m->gguf, "expert_feed_forward_length", 0);
    m->n_ff_shexp = (int)gguf_arch_int(m->gguf, "expert_shared_feed_forward_length", 0);
    m->n_rot = (int)gguf_arch_int(m->gguf, "rope.dimension_count", hd);
    m->rope_freq_base = gguf_arch_float(m->gguf, "rope.freq_base", 10000.0f);
    m->eps = gguf_arch_float(m->gguf, "attention.layer_norm_rms_epsilon", 1e-6f);
    m->full_attention_interval = (int)gguf_arch_int(m->gguf, "full_attention_interval", 0);
    m->ssm_d_conv = (int)gguf_arch_int(m->gguf, "ssm.conv_kernel", 0);
    m->ssm_d_state = (int)gguf_arch_int(m->gguf, "ssm.state_size", 0);
    m->ssm_n_group = (int)gguf_arch_int(m->gguf, "ssm.group_count", 0);
    m->ssm_dt_rank = (int)gguf_arch_int(m->gguf, "ssm.time_step_rank", 0);
    m->ssm_d_inner = (int)gguf_arch_int(m->gguf, "ssm.inner_size", 0);
    INFER_LOG("[LOAD] arch=%s blocks=%lld (decoder %d + nextn %d) E=%d heads=%d/%d head_dim=%d ff=%d "
            "n_rot=%d rope_base=%g eps=%g\n", arch ? arch : "?", (long long)n_layer, m->n_layer, m->n_nextn,
            m->n_embd, m->n_head, m->n_head_kv, m->head_dim, m->n_ff, m->n_rot, m->rope_freq_base, m->eps);

    m->n_ctx = (int)ctx_len;

    // Staging: before any tensor is bound, so that every weight pointer is the stage copy's
    if (opts && opts->stage_dir && opts->stage_dir[0]) stage_model_tensors(m, opts->stage_dir);

    // Token embeddings: any decodable type; rows are decoded per token in the forward pass
    if (!bind_weight(m->gguf, "token_embd.weight", m->token_embd, true) ||
        m->token_embd.K != m->n_embd || m->token_embd.N != m->vocab_size) {
        if (m->token_embd.data)
            set_error("token_embd: shape %dx%d, expected %dx%d", m->token_embd.N, m->token_embd.K,
                      m->vocab_size, m->n_embd);
        close_gguf(m->gguf); delete m; return nullptr;
    }

    // Per-layer weights and norms (qwen4exp: hyper-connection mixers and the PLE layers instead of the norms)
    std::vector<int> ple_layers;
    if (!load_qwen4exp(m, ple_layers) || !load_model_weights(m, ple_layers)) {
        close_gguf(m->gguf); delete m; return nullptr;
    }

    // LM head: output.weight when present, else tied to token_embd
    if (!bind_weight(m->gguf, "output.weight", m->output, false) ||
        !bind_norm(m->gguf, "output_norm.weight", m->n_embd, m->output_norm, m->n_hc == 0)) {
        close_gguf(m->gguf); delete m; return nullptr;
    }
    if (!m->output.data) m->output = m->token_embd;
    if (m->output.K != m->n_embd || m->output.N != m->vocab_size) {
        set_error("output: shape %dx%d, expected %dx%d", m->output.N, m->output.K, m->vocab_size, m->n_embd);
        close_gguf(m->gguf); delete m; return nullptr;
    }
    INFER_LOG("[LOAD] token_embd type %d, LM head type %d%s\n", m->token_embd.type, m->output.type,
            m->output.data == m->token_embd.data ? " (tied)" : "");

    // A float LM head is read through an int8 (Q8_0) copy by default: half the bytes of an F16 head a token (Qwen3.6-35B:
    // 61 -> 76 tok/s), the next-token distribution within KL 2e-4 of the float head's (tests/head_q8_verify).
    // INFERENCE_LM_HEAD_Q8=0 or inference_set_lm_head_q8(m, 0): the float head
    {
        const char* hq = getenv("INFERENCE_LM_HEAD_Q8");
        const int t = m->output.type;
        m->lm_head_q8 = (t == QT_F32 || t == QT_F16 || t == QT_BF16) && !(hq && hq[0] == '0');
    }

    // Create tokenizer from GGUF metadata (Phase 5/8)
    m->tokenizer = tokenizer_load_from_gguf(m->gguf);

    if (!pin_model_memory(m)) {
        set_error("%s", g_pin_error[0] ? g_pin_error : "hipHostRegister failed");
        unpin_model_memory(m);
        delete m;
        return nullptr;
    }

    return m;
}

// ---- A load in steps (inference.h: inference_load_begin) ----
//
// The file is read in through its mapping, a piece at a time, before the load registers it. Measured on Qwen3.8-27B
// (14.56 GB, cold from an NVMe disk): MADV_POPULATE_READ after MADV_HUGEPAGE reads it in 2.04 s onto 2 MB folios (as
// mlock, or a byte a page, do); 16 MB pieces take 7.0 ms at most and lose nothing; MAP_POPULATE or MAP_LOCKED read it
// inside mmap, before MADV_HUGEPAGE can be set: 6.2 s, and the page cache keeps 4 KB folios; posix_fadvise(WILLNEED),
// readahead(2) and MADV_WILLNEED read about 2 MB a call (the device's readahead window), and looped they leave 4 KB
// folios. While pages are read in this way the process's memory map is free (the fault lets go of it as it waits for
// the disk), unlike under hipHostRegister.
//
// The pieces go to io_uring as IORING_OP_MADVISE (MADV_POPULATE_READ), a few in flight: io_uring runs each on its own
// kernel worker, so the disk reads while the caller works, and a step only takes the pieces done and sends the next
// ones. Measured on that file with a 4.5 ms round of other work: read in 2.07 s with 4 in flight, the rounds at 221 a
// second (222 without the read), against 2.79 s and 63 a second populating 10 ms a round on the caller's thread. Where
// io_uring is not there (an older kernel, a seccomp filter, kernel.io_uring_disabled; INFERENCE_LOAD_URING=0), the
// pieces are read on the caller's thread for each step's budget.

#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif
#ifndef IORING_TIMEOUT_ETIME_SUCCESS
#define IORING_TIMEOUT_ETIME_SUCCESS (1U << 5)
#endif
#ifndef IORING_SETUP_SUBMIT_ALL
#define IORING_SETUP_SUBMIT_ALL (1U << 7)
#endif

namespace {
// A minimal io_uring (no liburing): the rings mapped, MADVISE and TIMEOUT sent, completions taken
struct Uring {
    int fd = -1;
    void *sq_map = nullptr, *cq_map = nullptr, *sqe_map = nullptr;
    size_t sq_len = 0, cq_len = 0, sqe_len = 0;
    unsigned *sq_head = nullptr, *sq_tail = nullptr, *sq_mask = nullptr, *sq_array = nullptr;
    unsigned *cq_head = nullptr, *cq_tail = nullptr, *cq_mask = nullptr;
    io_uring_sqe* sqes = nullptr;
    io_uring_cqe* cqes = nullptr;

    bool open(unsigned entries) {
        io_uring_params p;
        memset(&p, 0, sizeof p);
        p.flags = IORING_SETUP_SUBMIT_ALL;  // (every request sent, a failed one as its completion; Linux 5.18)
        fd = (int)syscall(__NR_io_uring_setup, entries, &p);
        if (fd < 0) return false;
        sq_len = p.sq_off.array + p.sq_entries * sizeof(unsigned);
        cq_len = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
        const bool single = p.features & IORING_FEAT_SINGLE_MMAP;
        if (single) sq_len = cq_len = std::max(sq_len, cq_len);
        sq_map = mmap(nullptr, sq_len, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
        if (sq_map == MAP_FAILED) { sq_map = nullptr; close_all(); return false; }
        if (single) cq_map = sq_map;
        else {
            cq_map = mmap(nullptr, cq_len, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
            if (cq_map == MAP_FAILED) { cq_map = nullptr; close_all(); return false; }
        }
        sqe_len = p.sq_entries * sizeof(io_uring_sqe);
        sqe_map = mmap(nullptr, sqe_len, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
        if (sqe_map == MAP_FAILED) { sqe_map = nullptr; close_all(); return false; }
        char* s = (char*)sq_map;
        char* c = (char*)cq_map;
        sq_head = (unsigned*)(s + p.sq_off.head);
        sq_tail = (unsigned*)(s + p.sq_off.tail);
        sq_mask = (unsigned*)(s + p.sq_off.ring_mask);
        sq_array = (unsigned*)(s + p.sq_off.array);
        cq_head = (unsigned*)(c + p.cq_off.head);
        cq_tail = (unsigned*)(c + p.cq_off.tail);
        cq_mask = (unsigned*)(c + p.cq_off.ring_mask);
        cqes = (io_uring_cqe*)(c + p.cq_off.cqes);
        sqes = (io_uring_sqe*)sqe_map;
        return true;
    }
    io_uring_sqe* next_sqe() {  // (the caller keeps fewer in flight than the ring holds)
        const unsigned tail = *sq_tail, i = tail & *sq_mask;
        io_uring_sqe* e = &sqes[i];
        memset(e, 0, sizeof *e);
        sq_array[i] = i;
        __atomic_store_n(sq_tail, tail + 1, __ATOMIC_RELEASE);
        return e;
    }
    void madvise_sqe(void* p, size_t n, unsigned long long tag, int advice = MADV_POPULATE_READ, unsigned char flags = 0) {
        io_uring_sqe* e = next_sqe();
        e->opcode = IORING_OP_MADVISE;
        e->addr = (unsigned long long)(uintptr_t)p;
        e->len = (unsigned)n;
        e->fadvise_advice = advice;
        e->flags = flags;
        e->user_data = tag;
    }
    // a pause before the next request (linked to it; its expiry does not cancel that one)
    void delay_sqe(__kernel_timespec* ts, unsigned long long tag) {
        io_uring_sqe* e = next_sqe();
        e->opcode = IORING_OP_TIMEOUT;
        e->addr = (unsigned long long)(uintptr_t)ts;
        e->len = 1;
        e->timeout_flags = IORING_TIMEOUT_ETIME_SUCCESS;
        e->flags = IOSQE_IO_LINK;
        e->user_data = tag;
    }
    long submit(unsigned n, unsigned wait) {  // n sent, then a wait for `wait` completions: the number sent, or -errno
        for (;;) {
            const long r = syscall(__NR_io_uring_enter, fd, n, wait, wait ? IORING_ENTER_GETEVENTS : 0, nullptr, 0);
            if (r >= 0) return r;
            if (errno != EINTR || n) return -errno;
        }
    }
    template <class F> void reap(F&& each) {  // the completions there now
        unsigned h = *cq_head;
        const unsigned t = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
        for (; h != t; ++h) each(cqes[h & *cq_mask]);
        __atomic_store_n(cq_head, h, __ATOMIC_RELEASE);
    }
    void close_all() {
        if (sqe_map) munmap(sqe_map, sqe_len);
        if (cq_map && cq_map != sq_map) munmap(cq_map, cq_len);
        if (sq_map) munmap(sq_map, sq_len);
        if (fd >= 0) ::close(fd);
        *this = Uring();
    }
};
}  // namespace

static const unsigned long long DELAY_TAG = ~0ULL, AHEAD_TAG = ~0ULL - 1;  // (a pause; a small piece's MADV_WILLNEED)

struct inference_load {
    gguf_model_t* gguf = nullptr;  // a model's load: its GGUF, opened (inference_load_finish hands it to the model)
    void* map = nullptr;           // a prefetch: the file's own mapping (unmapped at inference_load_free)
    size_t map_len = 0;
    std::string path, stage_dir;
    std::vector<std::pair<char*, size_t>> pieces;  // what is to be read in, 16 MB a piece
    size_t next = 0, done = 0;                     // the pieces sent (or read), and those read
    size_t total = 0, read = 0;
    bool touch = false;  // no MADV_POPULATE_READ (a kernel before 5.14): a byte a page instead
    Uring ring;          // the pieces in flight on io_uring (fd -1: read on the caller's thread)
    unsigned inflight = 0;
    bool ring_off = false;     // a piece the ring could not read: no more are sent to it, and it closes once empty
    std::string failed;        // a piece that could not be read at all: every later step says so
    __kernel_timespec delay{};  // INFERENCE_LOAD_SLOW_MS's pause, before each piece sent to the ring
    bool huge = false;          // the mapping is advised MADV_HUGEPAGE (huge_watch: until the kernel cannot give 2 MB pages)
    size_t watch_read = 0;      // huge_watch's last look: the bytes read then, and /proc/vmstat's compact_fail
    long long watch_fails = 0;
    size_t small = 0;           // the bytes read in single pages (go_small; 0: the 2 MB advice kept)
    bool ahead_failed = false;  // a small piece's MADV_WILLNEED failed: said once (the populate reads it all the same)
};

static const size_t LOAD_PIECE = (size_t)16 << 20;
static const unsigned LOAD_INFLIGHT = 4;
static const size_t SMALL_PIECE = (size_t)2 << 20;  // go_small's pieces: what one MADV_WILLNEED reads (the disk's read-ahead)
static const unsigned SMALL_INFLIGHT = 32;
static const size_t HUGE_WINDOW = (size_t)128 << 20;  // huge_watch looks again after this much is read

// /proc/vmstat's compact_fail (the direct compactions that failed since boot), or -1 where it cannot be read
static long long compact_fails() {
    FILE* f = fopen("/proc/vmstat", "r");
    if (!f) {
        INFER_LOG("[LOAD] fopen /proc/vmstat: %s\n", strerror(errno));
        return -1;
    }
    char k[64];
    long long v = 0, r = -1;
    while (fscanf(f, "%63s %lld", k, &v) == 2)
        if (!strcmp(k, "compact_fail")) { r = v; break; }
    if (fclose(f) != 0) INFER_LOG("[LOAD] fclose /proc/vmstat: %s\n", strerror(errno));
    return r;
}

// A mapping advised MADV_HUGEPAGE asks for a 2 MB folio at each fault, and where memory is fragmented (the locked weights
// of other models are not moved: vm.compact_unevictable_allowed=0) each ask is a direct compaction that fails and a
// reclaim that evicts cached pages, the file's own just read among them: Gemma 4 26B's 20.6 GB read in 373 s at 0.1 GB/s
// (2026-12-22, 1548 of its 17452 MB got 2 MB pages); its 2.3 GB tower cold at 1.49 GB/s with the advice (1092 of 1092
// compactions failed, 133,621 pages reclaimed, no 2 MB page) and 2.26 GB/s without (none). So every 128 MB read the
// compactions that failed meanwhile are counted: more than one for every two 2 MB folios read, and the pieces not yet
// sent are read in single pages (go_small). Where memory has 2 MB blocks free, nothing fails and the file keeps its 2 MB
// pages (the GPU's TLB: gguf_mmap's map_file).
//
// go_small: MADV_NOHUGEPAGE alone is not enough: the faults of a populate still ask for the file's larger folios (up to
// 2 MB), each a failed compaction on a fragmented memory. MADV_WILLNEED reads single pages, about 2 MB a call, without
// compaction, so the pieces left are cut to 2 MB, each read by it and then populated.
static bool go_small(inference_load* l) {
    l->huge = false;
    size_t rest = 0;
    std::vector<std::pair<char*, size_t>> cut;
    for (size_t i = l->next; i < l->pieces.size(); ++i) {
        const auto& pc = l->pieces[i];
        if (madvise(pc.first, pc.second, MADV_NOHUGEPAGE) != 0) {
            INFER_LOG("[LOAD] %s: madvise(%p, %zu, MADV_NOHUGEPAGE): %s: the rest read as advised before\n", l->path.c_str(),
                      (void*)pc.first, pc.second, strerror(errno));
            return false;
        }
        rest += pc.second;
        for (size_t o = 0; o < pc.second; o += SMALL_PIECE) cut.push_back({pc.first + o, std::min(SMALL_PIECE, pc.second - o)});
    }
    l->pieces.resize(l->next);
    l->pieces.insert(l->pieces.end(), cut.begin(), cut.end());
    l->small = rest;
    return true;
}

static void huge_watch(inference_load* l) {
    if (!l->huge || l->read < l->watch_read + HUGE_WINDOW) return;
    const long long f = compact_fails();
    if (f < 0) { l->huge = false; return; }
    const long long failed = f - l->watch_fails;
    const size_t mb = (l->read - l->watch_read) >> 20;
    l->watch_read = l->read;
    l->watch_fails = f;
    if (failed * 2 <= (long long)(mb / 2)) return;
    if (!go_small(l)) return;
    INFER_LOG("[LOAD] %s: no 2 MB pages to be had (%lld compactions failed over the last %zu MB read): the rest, %zu MB, "
              "read in small pages\n", l->path.c_str(), failed, mb, l->small >> 20);
}

// The pieces to read: all of the ranges, unless they come to more than 3/4 of the memory (make_expert_pager's line),
// which is not read in whole; and the ring, unless INFERENCE_LOAD_URING=0
static void plan_reading(inference_load* l, const std::vector<std::pair<char*, size_t>>& ranges) {
    size_t total_kb = 0;
    if (FILE* f = fopen("/proc/meminfo", "r")) {
        char line[128];
        while (fgets(line, sizeof line, f) && sscanf(line, "MemTotal: %zu kB", &total_kb) != 1) {}
        fclose(f);
    }
    size_t total = 0;
    for (const auto& r : ranges) total += r.second;
    if (total_kb && total > (total_kb << 10) / 4 * 3) {
        INFER_LOG("[LOAD] %s: %zu MB, more than 3/4 of the memory: not read ahead\n", l->path.c_str(), total >> 20);
        return;
    }
    l->total = total;
    for (const auto& r : ranges)
        for (size_t o = 0; o < r.second; o += LOAD_PIECE) l->pieces.push_back({r.first + o, std::min(LOAD_PIECE, r.second - o)});
    if (l->huge && !l->pieces.empty() && (l->watch_fails = compact_fails()) < 0) l->huge = false;
    const char* s = getenv("INFERENCE_LOAD_SMALL");  // 1: single pages from the start (a test, or a measurement)
    if (s && !strcmp(s, "1") && !l->pieces.empty()) (void)go_small(l);
    const char* u = getenv("INFERENCE_LOAD_URING");
    if (!l->pieces.empty() && !(u && !strcmp(u, "0")) && !l->ring.open(2 * SMALL_INFLIGHT))
        INFER_LOG("[LOAD] %s: no io_uring (%s): read on the caller's thread\n", l->path.c_str(), strerror(errno));
}

static inference_load* load_new(const char* path) {
    inference_load* l = new inference_load();
    l->path = path;
    return l;
}

inference_load_t* inference_load_begin(const char* gguf_path, const inference_load_opts* opts) {
    clear_error();
    if (!gguf_path) { set_error("NULL path"); return nullptr; }
    INFER_LOG("[LOAD] Starting load_model for %s (in steps)\n", gguf_path);
    gguf_model_t* g = gguf_mmap_open(gguf_path);
    if (!g) { set_error("gguf_mmap_open failed"); return nullptr; }
    inference_load* l = load_new(gguf_path);
    l->gguf = g;
    if (opts && opts->stage_dir) l->stage_dir = opts->stage_dir;
    /* the file's mappings, less the tensors the CPU reads a few rows of (cpu_rows_only: the load does not read them
     * whole either), cut at whole pages: the pages they share with their neighbours are read */
    std::vector<std::pair<uintptr_t, uintptr_t>> skip;
    const uintptr_t P = 4096;
    for (int64_t i = 0; i < gguf_n_tensors(g); ++i) {
        const char* name = gguf_tensor_name(g, i);
        if (!cpu_rows_only(g, name)) continue;
        size_t n = 0;
        const uintptr_t p = (uintptr_t)gguf_get_tensor_ptr(g, name, &n);
        const uintptr_t a = (p + P - 1) & ~(P - 1), b = (p + n) & ~(P - 1);
        if (p && b > a) skip.push_back({a, b});
    }
    std::sort(skip.begin(), skip.end());
    std::vector<std::pair<char*, size_t>> ranges;
    for (int i = 0; i < gguf_n_maps(g); ++i) {
        size_t sz = 0;
        const void* m = gguf_map_at(g, i, &sz);
        if (!m || !sz) continue;
        uintptr_t at = (uintptr_t)m;
        const uintptr_t end = at + sz;
        for (const auto& s : skip) {
            if (s.second <= at || s.first >= end) continue;
            if (s.first > at) ranges.push_back({(char*)at, s.first - at});
            at = std::max(at, s.second);
        }
        if (end > at) ranges.push_back({(char*)at, end - at});
    }
    const char* huge = getenv("GGUF_HUGE");  // (gguf_mmap's map_file advised it MADV_HUGEPAGE, unless GGUF_HUGE=0)
    l->huge = !(huge && huge[0] == '0');
    plan_reading(l, ranges);
    return l;
}

inference_load_t* inference_prefetch_begin(const char* path) {
    clear_error();
    if (!path) { set_error("NULL path"); return nullptr; }
    const int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) { set_error("%s: %s", path, strerror(errno)); return nullptr; }
    struct stat sb;
    if (fstat(fd, &sb) != 0 || sb.st_size <= 0) {
        set_error("%s: %s", path, sb.st_size <= 0 ? "empty" : strerror(errno));
        close(fd);
        return nullptr;
    }
    if (getenv("GGUF_RECACHE")) (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);  // (as gguf_mmap's map_file)
    const size_t size = (size_t)sb.st_size, A = (size_t)2 << 20;
    // at a 2 MB-aligned address with MADV_HUGEPAGE, as gguf_mmap maps a GGUF, so that the reads are 2 MB folios
    void* r = mmap(nullptr, size + A, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (r == MAP_FAILED) { set_error("mmap: %s", strerror(errno)); close(fd); return nullptr; }
    const uintptr_t a = ((uintptr_t)r + A - 1) & ~(uintptr_t)(A - 1);
    void* m = mmap((void*)a, size, PROT_READ, MAP_PRIVATE | MAP_FIXED, fd, 0);
    close(fd);
    if (m == MAP_FAILED) { set_error("mmap %s: %s", path, strerror(errno)); munmap(r, size + A); return nullptr; }
    (void)madvise(m, size, MADV_HUGEPAGE);
    inference_load* l = load_new(path);
    l->map = r;
    l->map_len = size + A;
    l->huge = true;
    plan_reading(l, {{(char*)m, size}});
    return l;
}

// a small piece's MADV_WILLNEED failed (errno e): said once, and the populate reads the piece
static void ahead_error(inference_load* l, int e) {
    if (!l->ahead_failed) INFER_LOG("[LOAD] %s: madvise(MADV_WILLNEED): %s: read by its faults\n", l->path.c_str(), strerror(e));
    l->ahead_failed = true;
}

// One piece read in on the caller's thread: MADV_POPULATE_READ (after MADV_WILLNEED for a small one, see go_small), or a
// byte a page where the kernel has none
static bool read_piece(inference_load* l, char* p, size_t n) {
    if (l->small && madvise(p, n, MADV_WILLNEED) != 0) ahead_error(l, errno);
    while (!l->touch) {
        if (madvise(p, n, MADV_POPULATE_READ) == 0) return true;
        if (errno == EINTR) continue;
        if (errno != EINVAL) {
            l->failed = l->path + ": reading it in: " + strerror(errno);
            set_error("%s", l->failed.c_str());
            return false;
        }
        l->touch = true;
    }
    volatile char sink = 0;
    for (size_t o = 0; o < n; o += 4096) sink = (char)(sink + p[o]);
    (void)sink;
    return true;
}

// The ring's completions: a piece read, or one it could not read, read here instead (and the ring is not sent more)
static bool ring_reap(inference_load* l) {
    bool ok = true;
    l->ring.reap([&](const io_uring_cqe& c) {
        if (c.user_data == DELAY_TAG) return;
        if (c.user_data == AHEAD_TAG) {
            if (c.res < 0) ahead_error(l, -c.res);
            return;
        }
        --l->inflight;
        const auto& pc = l->pieces[(size_t)c.user_data];
        if (c.res < 0) {
            if (!l->ring_off)
                INFER_LOG("[LOAD] %s: io_uring: %s: read on the caller's thread\n", l->path.c_str(), strerror(-c.res));
            l->ring_off = true;
            if (!ok || !read_piece(l, pc.first, pc.second)) { ok = false; return; }
        }
        ++l->done;
        l->read += pc.second;
    });
    return ok;
}

// The ring emptied: every piece sent has come back (a finish or a free must not leave one reading the mapping)
static void ring_close(inference_load* l) {
    if (l->ring.fd < 0) return;
    while (l->inflight) {
        if (l->ring.submit(0, l->inflight) < 0) break;
        ring_reap(l);
    }
    l->ring.close_all();
}

int inference_load_step(inference_load_t* l, double budget_ms) {
    clear_error();
    if (!l) { set_error("NULL load"); return -1; }
    if (!l->failed.empty()) { set_error("%s", l->failed.c_str()); return -1; }
    const char* slow = getenv("INFERENCE_LOAD_SLOW_MS");
    const double slow_ms = slow ? atof(slow) : 0;  // the pause for 16 MB; a smaller piece's is its part of it
    auto pause_ms = [&](size_t n) { return slow_ms * (double)n / (double)LOAD_PIECE; };
    if (l->ring.fd >= 0) {
        if (!ring_reap(l)) return -1;
        huge_watch(l);
        if (!l->ring_off) {
            // the next pieces sent (one at a time, each after a pause, for INFERENCE_LOAD_SLOW_MS)
            const unsigned depth = slow_ms > 0 ? 1 : l->small ? SMALL_INFLIGHT : LOAD_INFLIGHT;
            const unsigned per = 1 + (slow_ms > 0) + (l->small > 0);  // the requests of a piece
            unsigned n = 0, batch = 0;  // requests and pieces
            while (l->inflight < depth && l->next < l->pieces.size()) {
                if (slow_ms > 0) {
                    const double ms = pause_ms(l->pieces[l->next].second);
                    l->delay.tv_sec = (long long)(ms / 1000);
                    l->delay.tv_nsec = (long long)((ms - 1000.0 * l->delay.tv_sec) * 1e6);
                    l->ring.delay_sqe(&l->delay, DELAY_TAG);
                    ++n;
                }
                if (l->small) {  // (a hard link: the populate runs even if this fails)
                    l->ring.madvise_sqe(l->pieces[l->next].first, l->pieces[l->next].second, AHEAD_TAG, MADV_WILLNEED, IOSQE_IO_HARDLINK);
                    ++n;
                }
                l->ring.madvise_sqe(l->pieces[l->next].first, l->pieces[l->next].second, l->next);
                ++l->next;
                ++l->inflight;
                ++n;
                ++batch;
            }
            const long r = n ? l->ring.submit(n, 0) : 0;
            const unsigned sent = r <= 0 ? 0 : (unsigned)r / per;
            if (sent < batch) {  // (not sent: those pieces are read here instead, once the ring is empty)
                INFER_LOG("[LOAD] %s: io_uring_enter: %s: read on the caller's thread\n", l->path.c_str(),
                          r < 0 ? strerror((int)-r) : "not all sent");
                l->ring_off = true;
                l->inflight -= batch - sent;
                l->next -= batch - sent;
            }
        }
        if (l->ring_off && l->inflight == 0) l->ring.close_all();
        if (l->ring.fd >= 0) {
            if (l->done < l->pieces.size()) return 0;
            l->ring.close_all();
            return 1;
        }
    }
    // on the caller's thread: pieces until budget_ms has gone (each at least INFERENCE_LOAD_SLOW_MS)
    const auto t0 = std::chrono::steady_clock::now();
    while (l->next < l->pieces.size()) {
        huge_watch(l);
        const auto& pc = l->pieces[l->next];
        const auto tp = std::chrono::steady_clock::now();
        if (!read_piece(l, pc.first, pc.second)) return -1;
        if (slow_ms > 0) {
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tp).count();
            if (us < pause_ms(pc.second) * 1000) usleep((useconds_t)(pause_ms(pc.second) * 1000 - us));
        }
        ++l->next;
        ++l->done;
        l->read += pc.second;
        if (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() >= budget_ms) break;
    }
    return l->done >= l->pieces.size() ? 1 : 0;
}

int inference_load_fd(const inference_load_t* l) { return l ? l->ring.fd : -1; }

double inference_load_progress(const inference_load_t* l) {
    return !l || l->total == 0 ? 1.0 : (double)l->read / (double)l->total;
}

size_t inference_load_bytes(const inference_load_t* l) { return l ? l->total : 0; }

size_t inference_load_small_pages(const inference_load_t* l) { return l ? l->small : 0; }

inference_model_t* inference_load_finish(inference_load_t* l) {
    clear_error();
    if (!l) { set_error("NULL load"); return nullptr; }
    if (!l->gguf) { set_error("%s: %s", l->path.c_str(), l->map ? "a prefetch loads no model" : "finished already"); return nullptr; }
    ring_close(l);
    gguf_model_t* g = l->gguf;
    l->gguf = nullptr;
    inference_load_opts o{};
    o.stage_dir = l->stage_dir.empty() ? nullptr : l->stage_dir.c_str();
    return load_opened(g, &o);
}

void inference_load_free(inference_load_t* l) {
    if (!l) return;
    ring_close(l);
    if (l->gguf) close_gguf(l->gguf);
    if (l->map) munmap(l->map, l->map_len);
    delete l;
}

static kv_cache_config_t mtp_kv_config(const inference_model* m, int n_ctx) {
    return kv_cache_config_t{1, n_ctx, m->n_embd, m->head_dim, m->n_head, m->n_head_kv, 0, m->kv_type, 1};
}

static void free_mtp(inference_model* m) {
    if (!m->mtp) return;
    unpin(m->mtp->pinned);
    if (m->mtp->kvc) kv_cache_free(m->mtp->kvc);
    if (m->mtp->gguf && !m->mtp->own) close_gguf(m->mtp->gguf);
    delete m->mtp;
    m->mtp = nullptr;
}

int inference_set_prefill_batch(inference_model_t* m, int n_tokens) {
    clear_error();
    if (!m || (n_tokens != 0 && (n_tokens < 16 || n_tokens > 8192))) {
        set_error("prefill batch: 0 (default) or 16 .. 8192 tokens");
        return INFERENCE_ERR_INVALID_ARG;
    }
    if (m->qwen) { set_error("prefill batch: call before inference_kv_cache_init"); return -1; }
    m->prefill_batch = n_tokens;
    return 0;
}

int inference_set_draft_tokens(inference_model_t* m, int n) {
    clear_error();
    if (!m || n < 0 || n > SPEC_MAX_DRAFTS) {
        set_error("draft tokens: 0 (adaptive) .. %d", SPEC_MAX_DRAFTS);
        return -1;
    }
    m->spec_drafts = n;
    return 0;
}

int inference_set_draft_model(inference_model_t* m, const char* path) {
    clear_error();
    if (!m) { set_error("NULL model"); return -1; }
    if (m->qwen) qwen_model_sync(m->qwen);
    free_mtp(m);
    for (int k = 0; k < SPEC_MAX_DRAFTS; ++k) m->spec_acc[k] = 0.8f, m->spec_ms[k] = 0.0f;  // the adaptive count anew
    m->spec_passes = 0;
    if (!path) return 0;
    if (m->n_hc <= 0) { set_error("draft heads are supported for qwen4exp models only"); return -1; }
    MtpHead* h = new MtpHead();
    m->mtp = h;
    // the model's own file (the same inode): its MTP block, from the model's mapping
    struct stat sp, so;
    const char* own_path = gguf_file_path(m->gguf, 0);
    h->own = own_path && stat(path, &sp) == 0 && stat(own_path, &so) == 0 && sp.st_dev == so.st_dev &&
             sp.st_ino == so.st_ino;
    int il = m->n_layer;
    if (h->own) {
        if (m->n_nextn != 1) {
            set_error("%s has no MTP block to draft with (%d nextn layers)", path, m->n_nextn);
            free_mtp(m);
            return -1;
        }
        h->gguf = m->gguf;
    } else {
        h->gguf = gguf_mmap_open(path);
        if (!h->gguf) { set_error("cannot open draft model %s", path); free_mtp(m); return -1; }
        const char* arch = gguf_arch(h->gguf);
        const int blocks = (int)gguf_block_count(h->gguf), nextn = (int)gguf_arch_int(h->gguf, "nextn_predict_layers", 0);
        if (!arch || m->model_name != arch || nextn != 1 || gguf_embedding_length(h->gguf) != m->n_embd ||
            gguf_arch_int(h->gguf, "hyper_connection.count", 0) != m->n_hc ||
            gguf_arch_int(h->gguf, "hyper_connection.low_rank", 0) != m->hc_rank ||
            gguf_head_count(h->gguf) != m->n_head || gguf_head_count_kv(h->gguf) != m->n_head_kv ||
            gguf_arch_int(h->gguf, "expert_count", 0) != m->n_expert ||
            gguf_arch_int(h->gguf, "expert_used_count", 0) != m->n_expert_used) {
            set_error("%s is not an MTP head for this model (arch %s, %d nextn layers)", path, arch ? arch : "?", nextn);
            free_mtp(m);
            return -1;
        }
        il = blocks - 1;
    }
    const int HCD = m->n_hc * m->n_embd;
    char name[128];
    auto nm = [&](const char* t) { snprintf(name, sizeof(name), "blk.%d.%s", il, t); return name; };
    char mix[64];
    snprintf(mix, sizeof mix, "blk.%d.nextn.hc_head", il);  // the base model's: the head's own final mixer
    const int n_kv = m->n_kv_layers;
    const bool ok = load_layer(m, h->gguf, il, h->L, {});
    m->n_kv_layers = n_kv;  // the head's attention has its own cache
    h->L.kv_slot = 0;
    if (h->own) h->token_embd = m->token_embd, h->output = m->output;
    if (!ok || h->L.kind != LAYER_FULL_ATTN || !h->L.moe ||
        (!h->own && (!bind_weight(h->gguf, "token_embd.weight", h->token_embd, true) ||
                     !bind_weight(h->gguf, "output.weight", h->output, true))) ||
        !bind_weight(h->gguf, nm("nextn.eh_proj.weight"), h->eh_proj, true) ||
        !bind_norm(h->gguf, nm("nextn.enorm.weight"), m->n_embd, h->enorm, true) ||
        !bind_norm(h->gguf, nm("nextn.hnorm.weight"), HCD, h->hnorm, true) ||
        !bind_hc_mix(m, h->gguf, h->own ? mix : "output_hc", h->hc_head, false)) {
        free_mtp(m);  // the binding that failed set the error
        return -1;
    }
    if (h->eh_proj.N != m->n_embd || h->eh_proj.K != 2 * m->n_embd || h->token_embd.K != m->n_embd ||
        h->output.K != m->n_embd || h->output.N != m->vocab_size || h->token_embd.N != m->vocab_size) {
        set_error("draft model: eh_proj / token_embd / output shapes do not match the model");
        free_mtp(m);
        return -1;
    }
    if (h->own) {
        // The model's mapping is pinned already, the MTP block with it - unless the model is staged: then the
        // GPU reads the stage, and the block's tensors (not staged) are registered here
        if (m->stage.base && !pin_tensors(h->gguf, il, h->pinned)) {
            set_error("draft model: hipHostRegister failed");
            free_mtp(m);
            return -1;
        }
    } else {
        size_t pb = 0, ub = 0;
        if (!pin_gguf(h->gguf, {&h->token_embd}, h->pinned, pb, ub)) {
            set_error("draft model: hipHostRegister failed");
            free_mtp(m);
            return -1;
        }
    }
    if (m->kvc) {
        const kv_cache_config_t cfg = mtp_kv_config(m, kv_cache_n_ctx(m->kvc));
        h->kvc = kv_cache_create("/dev/shm", &cfg);
        if (!h->kvc) { set_error("draft model: KV cache"); free_mtp(m); return -1; }
    }
    if (m->qwen) qwen_model_mtp_reset(m->qwen);
    return 0;
}

void inference_free_model(inference_model_t* m) {
    if (!m) return;
    free_mtp(m);
    INFER_LOG("[CLEANUP] Starting model free...\n");
    if (m->tokenizer) { INFER_LOG("[CLEANUP] Freeing tokenizer\n"); tokenizer_free(m->tokenizer); }
    // IMPORTANT: unpin must happen BEFORE qwen_model_free since unpin walks layer weights
    // whose device pointers point into the layer scratch buffers we're about to free.
    INFER_LOG("[CLEANUP] Unpinning model memory\n");
    unpin_model_memory(m);
    model_stage_unmap(m->stage);
    inference_store_close(m);
    if (m->cur_seq != 0) inference_seq_select(m, 0);
    free_seqs(m);
    if (m->kvc) { INFER_LOG("[CLEANUP] Freeing KV cache\n"); kv_cache_free(m->kvc); }
    if (m->kvc_swa) kv_cache_free(m->kvc_swa);
    if (m->qwen) { INFER_LOG("[CLEANUP] Freeing qwen model\n"); qwen_model_free(m->qwen); }
    if (m->gguf) { INFER_LOG("[CLEANUP] Closing GGUF\n"); close_gguf(m->gguf); }
    INFER_LOG("[CLEANUP] Deleting model struct\n");
    delete m;
    INFER_LOG("[CLEANUP] Model free complete\n");
}

int32_t* inference_tokenize(inference_model_t* m, const char* text, int* out_len) {
    clear_error();
    if (!m || !text || !out_len) { set_error("Invalid args"); return nullptr; }
    if (!m->tokenizer) { set_error("No tokenizer available"); return nullptr; }
    // allocate max possible tokens (len+2)
    int max_toks = (int)strlen(text) + 2;
    std::vector<int> buf(max_toks);
    int n = tokenizer_encode(m->tokenizer, text, buf.data(), max_toks);
    if (n < 0) { set_error("tokenizer_encode failed"); return nullptr; }
    int32_t* arr = new int32_t[n];
    std::memcpy(arr, buf.data(), n * sizeof(int32_t));
    *out_len = n;
    return arr;
}

void inference_free_tokens(int32_t* tokens, int len) {
    (void)len;
    delete[] tokens;
}

// Gemma-4's sliding-window layers only read their last `window` positions: their K / V go to a ring of R
// positions (a power of two >= window + the prefill batch, since a batch writes all its positions before it
// attends), one block that kernels address with block stride 0, so position p lands in slot p % R. The global
// layers keep the block cache, with rows of their own width. 0 when the model has no sliding layers or
// inference_set_swa_ring(m, 0) asks for one cache of every layer (what the block store needs); a larger ring
// (inference_set_swa_ring(m, N)) keeps more history for prefix reuse.
static int swa_ring_size(const inference_model_t* m, int n_ctx, int* window) {
    *window = 0;
    if (!m->gemma4) return 0;
    for (const LayerWeights& L : m->layers) *window = std::max(*window, L.window);
    if (*window <= 0 || m->swa_ring_opt == 0) return 0;
    const int need = std::max(*window + prefill_batch_tokens(m), m->swa_ring_opt);
    int R = 256;
    while (R < need) R *= 2;
    return R < n_ctx ? R : 0;  // no gain when the context is that short
}

int inference_set_swa_ring(inference_model_t* m, int positions) {
    clear_error();
    if (!m || positions < -1 || positions > (1 << 24)) {
        set_error("sliding-window ring: -1 (automatic), 0 (none) or at least that many positions");
        return INFERENCE_ERR_INVALID_ARG;
    }
    if (m->qwen) { set_error("sliding-window ring: call before inference_kv_cache_init"); return -1; }
    m->swa_ring_opt = positions;
    return 0;
}

int inference_swa_ring(const inference_model_t* m) { return m ? m->swa_ring : 0; }

int inference_set_kv_type(inference_model_t* m, int kv_type) {
    clear_error();
    if (!m || (kv_type != INFERENCE_KV_F16 && kv_type != INFERENCE_KV_Q8_0 && kv_type != INFERENCE_KV_Q4_0)) {
        set_error("KV cache type: INFERENCE_KV_F16, INFERENCE_KV_Q8_0 or INFERENCE_KV_Q4_0");
        return INFERENCE_ERR_INVALID_ARG;
    }
    if (m->qwen) { set_error("KV cache type: call before inference_kv_cache_init"); return -1; }
    m->kv_type = kv_type == INFERENCE_KV_Q8_0 ? KV_CACHE_Q8_0 : kv_type == INFERENCE_KV_Q4_0 ? KV_CACHE_Q4_0 : KV_CACHE_F16;
    return 0;
}

int inference_kv_cache_init(inference_model_t* m, int n_ctx) {
    clear_error();
    if (!m) { set_error("NULL model"); return -1; }
    if (m->seqs.size() > 1) { set_error("free the sequences (inference_seq_free) before a new KV cache"); return -1; }
    if (m->kvc_swa) { kv_cache_free(m->kvc_swa); m->kvc_swa = nullptr; }
    int window = 0;
    const int R = swa_ring_size(m, n_ctx, &window);
    m->swa_ring = R;
    m->swa_window = window;
    // One KV layer per full-attention layer (LayerWeights::kv_slot); DeltaNet layers keep recurrent state instead
    kv_cache_config_t cfg{m->n_kv_layers > 0 ? m->n_kv_layers : 1, n_ctx, m->n_embd,
                          m->kv_head_dim > 0 ? m->kv_head_dim : m->head_dim, m->n_head, m->n_head_kv, 0, m->kv_type};
    // GLM-5.3: its caches (MLA latents, the indexer's rows) and KDA state are its own (QwenModel's GlmState); this
    // one-layer cache of one 32-wide head only gives the sequence machinery its n_ctx
    if (m->glm5) cfg = kv_cache_config_t{1, n_ctx, m->n_embd, 32, 1, 1, 0, m->kv_type};
    // Gemma-4's sliding-window layers keep at least Q8_0: at 4 bits their K / V carry most of a Q4_0 cache's error
    // (KL from the F16 cache's logits on a chat text at 4096 positions: 0.121 all Q4_0, 0.051 all Q8_0, 0.064 with
    // the ring at Q8_0; a perturbation as small as a Hadamard rotation alone already gives ~0.07 on this model, and
    // llama.cpp's own Q8_0 cache drifts as far, 0.068). The ring is small at the contexts Q4_0 is for (25 layers x
    // 2048 positions: 212 MB at Q8_0, 112 MB at Q4_0). Without a ring because the context is that short, the whole
    // cache is Q8_0; without one because inference_set_swa_ring(m, 0) asked (the block store), every layer keeps
    // the type asked for, as each layer then holds the whole context
    const int swa_type = m->gemma4 && m->kv_type == KV_CACHE_Q4_0 ? KV_CACHE_Q8_0 : m->kv_type;
    if (m->gemma4) {  // number the layers' KV slots: in the ring and the block cache, or all in the block cache
        if (R == 0 && m->swa_ring_opt != 0) cfg.kv_type = swa_type;
        int n_ring = 0, n_glob = 0, ring_hd = 0, ring_kv = 0, glob_hd = 0, glob_kv = 0;
        for (LayerWeights& L : m->layers) {
            L.kv_ring = R > 0 && L.window > 0;
            L.kv_slot = R == 0 ? n_glob++ : L.kv_ring ? n_ring++ : n_glob++;
            (L.kv_ring ? ring_hd : glob_hd) = L.head_dim;
            (L.kv_ring ? ring_kv : glob_kv) = L.n_head_kv;
        }
        if (R > 0) {
            cfg = kv_cache_config_t{std::max(1, n_glob), n_ctx, m->n_embd, glob_hd, m->n_head, glob_kv, 0, m->kv_type};
            const kv_cache_config_t rcfg{n_ring, R, m->n_embd, ring_hd, m->n_head, ring_kv, R, swa_type, 1};
            m->kvc_swa = kv_cache_create("/dev/shm", &rcfg);
            if (!m->kvc_swa) { set_error("kv_cache_create (sliding-window ring) failed"); return -1; }
            m->kv_cfg_swa = rcfg;
        }
    }
    cfg.register_on_use = 1;  // the blocks a context reaches are registered as the attention reaches them (kv_cache.h)
    // QSA (qsa.h): each block carries the QSA layers' raw indexer keys and pools (F16 caches only)
    cfg.idx_layers = m->n_qsa_layers;
    cfg.idx_dim = m->n_qsa_layers > 0 ? m->qsa_dim : 0;
    if (m->n_qsa_layers > 0 && m->kv_type != KV_CACHE_F16) {
        set_error("QSA sparse attention needs the F16 KV cache (kv_type %d)", m->kv_type);
        return -1;
    }
    m->kvc = kv_cache_create("/dev/shm", &cfg);
    if (!m->kvc) { set_error("kv_cache_create failed"); return -1; }
    m->kv_cfg = cfg;
    auto tname = [](const inference_kv_cache_t* c) {
        const int t = kv_cache_type(c);
        return t == KV_CACHE_Q8_0 ? "q8_0" : t == KV_CACHE_Q4_0 ? "q4_0" : "f16";
    };
    if (m->kvc_swa)
        INFER_LOG("[KV_INIT] sliding-window ring: %d layers x %d positions (%s, %.0f MB), %d global layers x %d (%s, "
                  "%.0f MB)\n", kv_cache_n_layers(m->kvc_swa), R, tname(m->kvc_swa),
                  kv_cache_total_bytes(m->kvc_swa) / 1048576.0, kv_cache_n_layers(m->kvc), kv_cache_n_ctx(m->kvc),
                  tname(m->kvc), kv_cache_total_bytes(m->kvc) / 1048576.0);
    else
        INFER_LOG("[KV_INIT] KV cache: %d layers x %d positions (%s, %.0f MB)\n", kv_cache_n_layers(m->kvc),
                  kv_cache_n_ctx(m->kvc), tname(m->kvc), kv_cache_total_bytes(m->kvc) / 1048576.0);
    if (m->mtp) {
        if (m->mtp->kvc) kv_cache_free(m->mtp->kvc);
        const kv_cache_config_t mcfg = mtp_kv_config(m, kv_cache_n_ctx(m->kvc));
        m->mtp->kvc = kv_cache_create("/dev/shm", &mcfg);
        if (!m->mtp->kvc) { set_error("draft model: KV cache"); return -1; }
    }
    m->n_ctx = n_ctx;
    seq_reset(m);
    // Create Qwen model for forward passes
    INFER_LOG("[KV_INIT] About to create qwen model\n");
    m->qwen = qwen_model_create(m);
    if (!m->qwen) { set_error("model setup failed: %s", qwen_model_last_error()); return -1; }
    INFER_LOG("[KV_INIT] Qwen model created at %p\n", (void*)m->qwen);
    if (m->lm_head_q8 && qwen_model_set_lm_head_q8(m->qwen, 1) < 0) {
        set_error("LM head Q8_0 copy failed: %s", qwen_model_last_error());
        return -1;
    }
    return 0;
}

int inference_set_lm_head_q8(inference_model_t* m, int enable) {
    if (!m) return INFERENCE_ERR_INVALID_ARG;
    const int t = m->output.type;
    if (enable && t != QT_F32 && t != QT_F16 && t != QT_BF16) return 1;  // already quantized
    m->lm_head_q8 = enable != 0;
    if (m->qwen && qwen_model_set_lm_head_q8(m->qwen, m->lm_head_q8) < 0) {
        set_error("LM head Q8_0 copy failed: %s", qwen_model_last_error());
        m->lm_head_q8 = 0;
        return INFERENCE_ERR_OUT_OF_MEMORY;
    }
    return 0;
}

// Free every sequence but the current one (their caches; QwenModel frees their states with itself)
static void free_seqs(inference_model_t* m) {
    for (inference_model::SeqCtx* c : m->seqs) {
        if (!c) continue;
        if (c->kvc) kv_cache_free(c->kvc);
        if (c->kvc_swa) kv_cache_free(c->kvc_swa);
        delete c;
    }
    m->seqs.clear();
    m->cur_seq = 0;
}

// The model's sequence fields <-> c
static void seq_swap(inference_model_t* m, inference_model::SeqCtx& c) {
    std::swap(m->kvc, c.kvc);
    std::swap(m->kvc_swa, c.kvc_swa);
    std::swap(m->n_past, c.n_past);
    std::swap(m->seq, c.seq);
    std::swap(m->mm_keys, c.mm_keys);
    std::swap(m->mm_plain, c.mm_plain);
    std::swap(m->ckpts, c.ckpts);
    std::swap(m->ckpt_clock, c.ckpt_clock);
    std::swap(m->last_reused, c.last_reused);
    std::swap(m->last_prefilled, c.last_prefilled);
    std::swap(m->chain, c.chain);
    std::swap(m->published, c.published);
    std::swap(m->store_snapshot_at, c.store_snapshot_at);
    std::swap(m->store_end, c.store_end);
    std::swap(m->store_end_k, c.store_end_k);
    std::swap(m->store_held, c.store_held);
    std::swap(m->store_held_k, c.store_held_k);
}

int inference_seq_new(inference_model_t* m) {
    clear_error();
    if (!m || !m->qwen || !m->kvc) { set_error("sequences: call inference_kv_cache_init first"); return -1; }
    if (m->mtp) { set_error("sequences: not with a draft model (speculative decoding is single-sequence)"); return -1; }
    if (m->seqs.empty()) m->seqs.push_back(new inference_model::SeqCtx());  // slot 0: the default sequence
    const int j = qwen_model_seq_new(m->qwen);
    if (j < 0) { set_error("%s", qwen_model_last_error()); return -1; }
    if ((int)m->seqs.size() <= j) m->seqs.resize((size_t)j + 1, nullptr);
    if (!m->seqs[j]) m->seqs[j] = new inference_model::SeqCtx();
    inference_model::SeqCtx& c = *m->seqs[j];
    c = inference_model::SeqCtx();
    // with a block store open, the slots live on its filesystem (blocks are published by linking a slot's file)
    c.kvc = kv_cache_create(m->store_dirfd >= 0 ? m->store_dir.c_str() : "/dev/shm", &m->kv_cfg);
    c.kvc_swa = m->kv_cfg_swa.n_layers > 0 ? kv_cache_create("/dev/shm", &m->kv_cfg_swa) : nullptr;
    if (!c.kvc || (m->kv_cfg_swa.n_layers > 0 && !c.kvc_swa)) {
        if (c.kvc) kv_cache_free(c.kvc);
        if (c.kvc_swa) kv_cache_free(c.kvc_swa);
        c = inference_model::SeqCtx();
        qwen_model_seq_free(m->qwen, j);
        set_error("sequences: no memory for another KV cache");
        return -1;
    }
    c.used = true;
    return j;
}

int inference_seq_select(inference_model_t* m, int seq) {
    clear_error();
    if (!m || !m->qwen) { set_error("Invalid state"); return INFERENCE_ERR_INVALID_STATE; }
    if (seq == m->cur_seq) return 0;
    if (seq < 0 || seq >= (int)m->seqs.size() || !m->seqs[seq] || (seq > 0 && !m->seqs[seq]->used)) {
        set_error("no sequence %d", seq);
        return INFERENCE_ERR_INVALID_ARG;
    }
    if (qwen_model_seq_select(m->qwen, seq) != 0) { set_error("%s", qwen_model_last_error()); return -1; }
    seq_swap(m, *m->seqs[m->cur_seq]);  // the current sequence back into its slot
    seq_swap(m, *m->seqs[seq]);
    m->cur_seq = seq;
    return 0;
}

int inference_seq_current(const inference_model_t* m) { return m ? m->cur_seq : -1; }

int inference_seq_free(inference_model_t* m, int seq) {
    clear_error();
    if (!m || seq <= 0 || seq >= (int)m->seqs.size() || !m->seqs[seq] || !m->seqs[seq]->used) {
        set_error("no sequence %d", seq);
        return INFERENCE_ERR_INVALID_ARG;
    }
    if (m->store_dirfd >= 0 && m->seqs[seq]->store_held_k > 0) {  // its held snapshot to the store first
        const int was = m->cur_seq;
        if (inference_seq_select(m, seq) == 0) (void)store_flush_held(m);
        if (inference_seq_select(m, was) != 0) return -1;
    }
    if (seq == m->cur_seq && inference_seq_select(m, 0) != 0) return -1;
    if (qwen_model_seq_free(m->qwen, seq) != 0) { set_error("%s", qwen_model_last_error()); return -1; }
    inference_model::SeqCtx& c = *m->seqs[seq];
    if (c.kvc) kv_cache_free(c.kvc);
    if (c.kvc_swa) kv_cache_free(c.kvc_swa);
    c = inference_model::SeqCtx();
    return 0;
}

void inference_kv_cache_free(inference_model_t* m) {
    if (m && m->kvc) { kv_cache_free(m->kvc); m->kvc = nullptr; }
    if (m && m->kvc_swa) { kv_cache_free(m->kvc_swa); m->kvc_swa = nullptr; }
}

qwen_model_t* inference_get_qwen_model(inference_model_t* m) {
    if (!m) return nullptr;
    return m->qwen;
}

void inference_set_seed(inference_model_t* m, unsigned int seed) {
    if (m) m->seed = seed;
}

// A new, empty sequence: position 0, no history, no checkpoints (their states belong to the old sequence)
// keep_mm: a prompt with pictures follows, whose image rows are set already
static void seq_reset(inference_model_t* m, bool keep_mm) {
    if (m->qwen && !keep_mm) qwen_model_truncate(m->qwen, 0);
    m->mm_keys.clear();
    m->mm_plain = false;
    m->n_past = 0;
    m->seq.clear();
    m->ckpts.clear();
    m->chain.clear();
    m->published = 0;
}

void inference_reset(inference_model_t* m) {
    if (!m) return;
    (void)store_flush_held(m);  // (the conversation is over: its held snapshot to the store)
    seq_reset(m);
}

int inference_n_past(const inference_model_t* m) {
    return m ? m->n_past : 0;
}

// ---- KV block store helpers (Phase 22b; inference_store_open)

static int kv_B(const inference_model_t* m) { return m->kvc ? kv_cache_block_tokens(m->kvc) : 1; }

// The positions that hold image rows known only by their pad token (inference_set_mm without inference_prompt_keys)
static int unkeyed_span(const inference_model_t* m) { return m->mm_plain ? qwen_model_image_span(m->qwen) : 0; }

// Chained block hash: SHA-256 of the previous hash and the block's token ids (32-bit little endian)
static inference_model::Hash block_hash(const inference_model::Hash& prev, const int32_t* tokens, int n) {
    sha256_ctx c;
    sha256_init(&c);
    sha256_update(&c, prev.b, sizeof(prev.b));
    for (int i = 0; i < n; ++i) {
        const uint32_t t = (uint32_t)tokens[i];
        const uint8_t le[4] = {(uint8_t)t, (uint8_t)(t >> 8), (uint8_t)(t >> 16), (uint8_t)(t >> 24)};
        sha256_update(&c, le, 4);
    }
    inference_model::Hash h;
    sha256_final(&c, h.b);
    return h;
}

static std::string store_name(const inference_model::Hash& h, const char* ext) {
    static const char* hx = "0123456789abcdef";
    std::string s;
    for (uint8_t b : h.b) s += hx[b >> 4], s += hx[b & 15];
    return s + "." + ext;
}

// A complete store file: present with its exact size (a file still being copied in counts as missing)
static bool store_has(const inference_model_t* m, const std::string& name, size_t bytes = 0) {
    struct stat st;
    return fstatat(m->store_dirfd, name.c_str(), &st, 0) == 0 && (bytes == 0 || (size_t)st.st_size == bytes);
}

// Mark a store file as used now (the Perl side's LRU eviction looks at mtime)
static void store_touch(const inference_model_t* m, const std::string& name) {
    (void)utimensat(m->store_dirfd, name.c_str(), nullptr, 0);
}

// GLM-5.3 on the CPU pass keeps its state in the pass itself (qwen_model.h): a snapshot is the KDA state (state_bytes,
// <hash>.rst) and each block's MLA rows (glm_rows, <hash>.glr). The GPU pass keeps no snapshot: inference_store_open
// refuses it.
static bool glm_cpu(const inference_model_t* m) { return m->qwen && qwen_model_glm5_cpu(m->qwen) != 0; }
static size_t glm_rows(const inference_model_t* m) { return qwen_model_glm_rows_bytes(m->qwen, kv_B(m)); }

static size_t state_bytes(const inference_model_t* m) {
    size_t b = 0;
    (void)qwen_model_state_memory(m->qwen, &b);
    if (b == 0 && m->store_snapshot_every > 0 && glm_cpu(m)) b = qwen_model_glm_kda_bytes(m->qwen);
    return b;
}

// Hashes of the sequence's full blocks
static void chain_extend(inference_model_t* m) {
    const size_t B = (size_t)kv_B(m);
    while ((m->chain.size() + 1) * B <= m->seq.size()) {
        const size_t i = m->chain.size();
        m->chain.push_back(block_hash(i ? m->chain[i - 1] : m->store_root, m->seq.data() + i * B, (int)B));
    }
}

// Rewind the sequence to len tokens; its block hashes and published count follow
static void seq_truncate(inference_model_t* m, int len, bool keep_mm = false) {
    if (m->qwen && !keep_mm) qwen_model_truncate(m->qwen, len);
    m->n_past = len;
    m->seq.resize((size_t)len);
    const size_t full = (size_t)len / (size_t)kv_B(m);
    if (m->chain.size() > full) m->chain.resize(full);
    if (m->published > full) m->published = full;
}

// Store blocks are shared and never written: before positions [p, p + n) are written, their slots become private
// (keeping the rows before p in p's own slot)
static int ensure_writable(inference_model_t* m, int p, int n) {
    if (!m->kvc || n <= 0) return 0;
    const int B = kv_B(m);
    for (int s = p / B; s <= (p + n - 1) / B && s < kv_cache_n_slots(m->kvc); ++s)
        if (kv_cache_slot_shared(m->kvc, s) && kv_cache_slot_make_private(m->kvc, s, s == p / B && p % B != 0) != 0) {
            set_error("cannot make KV block %d private", s);
            return -1;
        }
    return 0;
}

// The bytes of a store file <name>: written to an anonymous file, linked under its name once complete. 1: linked now,
// 0: the name existed already, -1: an error
static int store_write_file(inference_model_t* m, const std::string& name, const void* mem, size_t bytes) {
    const int fd = openat(m->store_dirfd, ".", O_TMPFILE | O_RDWR | O_CLOEXEC, 0644);
    if (fd < 0) { set_error("store: cannot create %s: %s", name.c_str(), strerror(errno)); return -1; }
    for (size_t done = 0; done < bytes;) {
        const ssize_t w = write(fd, (const char*)mem + done, bytes - done);
        if (w <= 0) {
            close(fd);
            set_error("store: writing %s failed: %s", name.c_str(), strerror(errno));
            return -1;
        }
        done += (size_t)w;
    }
    char proc[64];
    snprintf(proc, sizeof(proc), "/proc/self/fd/%d", fd);
    const int rc = linkat(AT_FDCWD, proc, m->store_dirfd, name.c_str(), AT_SYMLINK_FOLLOW);
    const int err = errno;
    close(fd);
    if (rc != 0 && err != EEXIST) { set_error("store: linking %s failed: %s", name.c_str(), strerror(err)); return -1; }
    return rc == 0 ? 1 : 0;
}

// A recurrent state (mem, bytes: the live one or a held slot, after qwen_model_sync) as <hash>.rst
static int store_write_state(inference_model_t* m, const inference_model::Hash& h, const void* mem, size_t bytes) {
    const int rc = store_write_file(m, store_name(h, "rst"), mem, bytes);
    if (rc == 1) ++m->st_snap_saved;
    return rc < 0 ? -1 : 0;
}

// The whole of a store file, which must be bytes long, into mem. False if it is missing or of another size
static bool store_read(const inference_model_t* m, const std::string& name, void* mem, size_t bytes) {
    const int fd = openat(m->store_dirfd, name.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    struct stat st;
    size_t done = 0;
    if (fstat(fd, &st) == 0 && (size_t)st.st_size == bytes)
        while (done < bytes) {
            const ssize_t r = pread(fd, (char*)mem + done, bytes - done, (off_t)done);
            if (r <= 0) break;
            done += (size_t)r;
        }
    close(fd);
    return done == bytes;
}

// The live recurrent state as <hash>.rst (an existing one is touched). GLM-5.3's CPU pass: its KDA state, packed
static int store_save_state(inference_model_t* m, const inference_model::Hash& h) {
    size_t bytes = 0;
    void* mem = qwen_model_state_memory(m->qwen, &bytes);
    if (!mem || bytes == 0) {  // no recurrent layers of the qwen model: GLM-5.3's CPU pass, when it snapshots
        bytes = state_bytes(m);
        if (!glm_cpu(m) || bytes == 0) return 0;
    }
    const std::string name = store_name(h, "rst");
    if (store_has(m, name)) {
        store_touch(m, name);
        return 0;
    }
    if (qwen_model_sync(m->qwen) != 0) { set_error("sync failed: %s", qwen_model_last_error()); return -1; }
    if (!glm_cpu(m)) return store_write_state(m, h, mem, bytes);
    std::vector<char> kda(bytes);
    if (qwen_model_glm_pack_kda(m->qwen, kda.data(), bytes) != 0) { set_error("store: packing the GLM-5.3 state failed"); return -1; }
    return store_write_state(m, h, kda.data(), bytes);
}

// The state slot that holds a lazy prompt-end snapshot (after the checkpoints' slots 0 .. kInferenceCheckpoints - 1)
static const int kStoreSlot = 4;

// The current sequence's held prompt-end snapshot (lazy mode) to the store, if any: it is leaving that chain
static int store_flush_held(inference_model_t* m) {
    const int k = m->store_held_k;
    m->store_held_k = 0;
    if (k <= 0 || m->store_dirfd < 0) return 0;
    const std::string name = store_name(m->store_held, "rst");
    if (store_has(m, name)) {
        store_touch(m, name);
        return 0;
    }
    if (qwen_model_sync(m->qwen) != 0) { set_error("sync failed: %s", qwen_model_last_error()); return -1; }
    size_t bytes = 0;
    const void* mem = qwen_model_state_slot_memory(m->qwen, kStoreSlot, &bytes);
    if (!mem || bytes != state_bytes(m)) return 0;
    const long long snap = m->st_snap_saved;
    const int rc = store_write_state(m, m->store_held, mem, bytes);
    fire_event(m, INFERENCE_EVT_STORE, 0, (int)(m->st_snap_saved - snap), 0.0);
    return rc;
}

// The snapshot spacing: every snapshot_every-th block boundary over the first 16 x snapshot_every blocks, then
// half as dense with each doubling of the depth (8 per doubling): a prompt that leaves a stored chain at block k
// resumes at most about k / 8 blocks before it, and a long conversation keeps O(log) snapshots, not one every few
// blocks (Qwen3.6-35B: 62.8 MB each; 130k tokens = 508 blocks: 40 instead of 127). Only depth decides, so a
// shared prefix gets the same snapshots in every conversation
static bool snapshot_on_grid(const inference_model_t* m, int k) {
    const int e = m->store_snapshot_every;
    if (e <= 0 || k <= 0) return false;
    long long step = e;
    while (k >= 16 * step) step *= 2;
    return k % step == 0;
}

static bool snapshot_boundary(const inference_model_t* m, int k) {
    return k > 0 && (k == m->store_snapshot_at || snapshot_on_grid(m, k));
}

// After a forward pass: publish the blocks it completed, and snapshot the state at a chosen block boundary
static int store_after_forward(inference_model_t* m) {
    // (image rows without keys: a block is keyed by its tokens, and an image's pad tokens are the same for every image)
    if (m->store_dirfd < 0 || unkeyed_span(m) > 0) return 0;
    chain_extend(m);
    if (m->published < m->chain.size() && qwen_model_sync(m->qwen) != 0) {
        set_error("sync failed: %s", qwen_model_last_error());
        return -1;
    }
    const long long reused0 = m->st_attached;  // blocks attached since the last store event (n0 of the store event)
    for (; m->published < m->chain.size(); ++m->published) {
        const int i = (int)m->published;
        if (glm_cpu(m)) {  // the rows of block i (before its KV block: a block that is found has its rows)
            const std::string name = store_name(m->chain[i], "glr");
            const size_t rb = glm_rows(m);
            if (store_has(m, name, rb)) {
                store_touch(m, name);
            } else {
                std::vector<float> rows(rb / sizeof(float));
                if (qwen_model_glm_pack_rows(m->qwen, i * kv_B(m), kv_B(m), rows.data(), rb) != 0) {
                    set_error("store: the rows of block %d: %s", i, qwen_model_last_error());
                    return -1;
                }
                if (store_write_file(m, name, rows.data(), rb) < 0) return -1;
            }
        }
        if (kv_cache_slot_shared(m->kvc, i)) continue;  // already a store block
        const std::string path = m->store_dir + "/" + store_name(m->chain[i], "kvb");
        const int rc = kv_cache_slot_publish(m->kvc, i, path.c_str());
        if (rc < 0) { set_error("store: publishing KV block %d failed", i); return -1; }
        if (rc == 0) ++m->st_published;  // 1: another session published the same block already
    }
    const int B = kv_B(m), k = m->n_past / B;
    if (m->n_past % B == 0 && snapshot_boundary(m, k) && state_bytes(m) > 0) {
        if (m->store_lazy && !glm_cpu(m) && k == m->store_snapshot_at && !snapshot_on_grid(m, k)) {  // (GLM: eager)
            // lazy: the prompt's end in a state slot, not written. A next prompt end on the chain replaces it for
            // free; it is written when the sequence leaves the chain (store_flush_held)
            const std::string name = store_name(m->chain[(size_t)k - 1], "rst");
            if (store_has(m, name)) {
                store_touch(m, name);
            } else if (!(m->store_held_k == k && m->store_held == m->chain[(size_t)k - 1])) {
                if (qwen_model_state_save(m->qwen, kStoreSlot) != 0) { set_error("state snapshot hold failed"); return -1; }
                m->store_held = m->chain[(size_t)k - 1];
                m->store_held_k = k;
                ++m->st_snap_held;
            }
            return 0;
        }
        const long long snap = m->st_snap_saved;
        if (store_save_state(m, m->chain[k - 1]) != 0) return -1;
        if (k == m->store_snapshot_at) {
            // a prompt's end: the sequence's previous prompt end on this chain, off the spacing and written by it,
            // is superseded (a resume of the chain restores the deepest snapshot; the spacing's stay for the rest)
            const int j = m->store_end_k;
            const bool on_chain = j > 0 && (size_t)j <= m->chain.size() && m->chain[(size_t)j - 1] == m->store_end;
            if (on_chain && j == k) {
                // the same prompt end again (a resend): it stays the one to supersede
            } else {
                if (on_chain && j < k && unlinkat(m->store_dirfd, store_name(m->store_end, "rst").c_str(), 0) == 0)
                    ++m->st_snap_dropped;
                m->store_end_k = 0;
                if (m->st_snap_saved > snap && !snapshot_on_grid(m, k)) {  // (one that existed is others' too)
                    m->store_end = m->chain[(size_t)k - 1];
                    m->store_end_k = k;
                }
            }
        }
        fire_event(m, INFERENCE_EVT_STORE, (int)(m->st_attached - reused0), (int)(m->st_snap_saved - snap), 0.0);
    }
    return 0;
}

// One forward pass for token at position n_past (the next position of the current sequence)
static int forward_next(inference_model_t* m, int token_id) {
    if (!m || !m->kvc || !m->qwen) { set_error("Invalid state (call inference_kv_cache_init first)"); return -1; }
    if (m->n_past >= m->n_ctx) {
        set_error("context full (%d tokens)", m->n_ctx);
        fire_event(m, INFERENCE_EVT_CONTEXT_FULL, m->n_ctx, 0, 0.0);  // generation stops here
        return INFERENCE_ERR_CONTEXT_FULL;
    }
    if (ensure_writable(m, m->n_past, 1) != 0) return -1;
    if (qwen_model_forward(m->qwen, token_id, m->n_past, nullptr) != 0) { set_error("forward pass failed: %s", qwen_model_last_error()); return -1; }
    ++m->n_past;
    m->seq.push_back(token_id);
    return store_after_forward(m);
}

// A verify pass in flight: drafts d[0 .. k - 1] decoded after the token at position n_past - 1 (not counted yet);
// the next token is sampled from the logits after token i of the pass (i drafts accepted so far)
struct SpecPass {
    int d[SPEC_MAX_DRAFTS];
    int k = 0, i = 0;
};

// Adaptive draft count. A pass with k drafts yields 1 + a1 + a1 a2 + ... tokens, a_j the acceptance of draft j
// given the ones before it accepted, and takes the time of the head's drafts and the k + 1-token verify pass;
// both are moving averages (SPEC_RATE per observed pass). Of spec_min_drafts .. SPEC_MAX_DRAFTS (one for
// Qwen4-35B-A3B, SPEC_MIN_DRAFTS for the other models), the k with the most tokens per second is used. A k not timed
// yet is estimated from a timed one with a pass of k drafts costing (1 + SPEC_COST_PER_DRAFT k) one-token passes
// (Qwen3.8: 39 / 49 / 58 ms for k = 1 / 2 / 3). Every SPEC_EXPLORE-th pass
// drafts the maximum, so that the last position and its cost keep being measured.
#define SPEC_MIN_DRAFTS 2
#define SPEC_COST_PER_DRAFT 0.33f
#define SPEC_RATE 0.1f
#define SPEC_EXPLORE 16
// The floor of the adaptive count. Qwen4-35B-A3B (40 decoder layers, width 2048) measured one draft as the best,
// so its floor is one. The other qwen4exp models keep SPEC_MIN_DRAFTS: Qwen3.8's measurements had one draft below
// two (code, chat, prose and Chinese), and Qwen3.8-Flash-Next is 48 layers, width 2560.
static int spec_min_drafts(const inference_model_t* m) {
    return m->n_embd == 2048 && m->n_layer == 40 ? 1 : SPEC_MIN_DRAFTS;
}
static int spec_drafts_for_pass(inference_model_t* m) {
    if (m->spec_drafts > 0) return m->spec_drafts;
    if (++m->spec_passes % SPEC_EXPLORE == 0) return SPEC_MAX_DRAFTS;
    int ref = 0;  // a timed draft count to scale the cost model by (0: none yet)
    for (int k = 1; k <= SPEC_MAX_DRAFTS && !ref; ++k)
        if (m->spec_ms[k - 1] > 0.0f) ref = k;
    const int kmin = spec_min_drafts(m);
    int best = kmin;
    float best_rate = 0.0f, tokens = 1.0f, p = 1.0f;
    for (int k = 1; k <= SPEC_MAX_DRAFTS; ++k) {
        p *= m->spec_acc[k - 1];
        tokens += p;
        if (k < kmin) continue;
        const float model = 1.0f + SPEC_COST_PER_DRAFT * k;
        const float cost = m->spec_ms[k - 1] > 0.0f ? m->spec_ms[k - 1]
                           : ref         ? m->spec_ms[ref - 1] * model / (1.0f + SPEC_COST_PER_DRAFT * ref)
                                         : model;
        if (tokens / cost > best_rate) best_rate = tokens / cost, best = k;
    }
    return best;
}

// A pass of k drafts kept `accepted` of them: drafts 1 .. accepted were accepted, draft accepted + 1 (if any) not
static void spec_observe(inference_model_t* m, int k, int accepted) {
    // The pass's outcome is known here: n0 drafts proposed, n1 accepted, ms the verify pass's time
    fire_event(m, INFERENCE_EVT_DRAFT, k, accepted, m->spec_pass_ms);
    for (int j = 0; j < k && j <= accepted; ++j)
        m->spec_acc[j] += SPEC_RATE * ((j < accepted ? 1.0f : 0.0f) - m->spec_acc[j]);
}

// Speculative decoding (an MTP draft head is loaded): decode token_id like forward_next, but verify the head's
// drafts of the tokens after it in the same pass (sp.k of them; 0: the step decoded token_id alone). The drafts
// sit decoded after n_past, not counted yet: the caller accepts them one by one with accept_draft, or keeps a
// prefix with qwen_model_rollback.
static int forward_next_spec(inference_model_t* m, int token_id, SpecPass& sp) {
    sp.k = sp.i = 0;
    if (!m->mtp || !m->kvc || !m->qwen) return forward_next(m, token_id);
    const int B = kv_B(m);
    // the state snapshot of a block boundary inside the pass must not contain drafts after it: only drafts up to
    // the first snapshot boundary (one right after token_id: none)
    int k = std::min(spec_drafts_for_pass(m), m->n_ctx - m->n_past - 1);
    for (int j = 0; j < k; ++j)
        if (m->store_dirfd >= 0 && (m->n_past + 1 + j) % B == 0 && snapshot_boundary(m, (m->n_past + 1 + j) / B)) {
            k = j;
            break;
        }
    if (k <= 0) return forward_next(m, token_id);
    int toks[SPEC_MAX_DRAFTS + 1] = {token_id};
    const auto t0 = std::chrono::steady_clock::now();
    const int n = qwen_model_mtp_drafts(m->qwen, token_id, m->n_past, toks + 1, k);
    if (n <= 0) return forward_next(m, token_id);
    if (ensure_writable(m, m->n_past, n + 1) != 0) return -1;
    if (qwen_model_forward_verify(m->qwen, toks, n + 1, m->n_past) != 0) {
        set_error("forward pass failed: %s", qwen_model_last_error());
        return -1;
    }
    const double pass_ms = ms_since(t0);  // the verify pass's time (the draft event's ms, adaptive or not)
    m->spec_pass_ms = pass_ms;
    if (m->spec_drafts == 0) {  // adaptive: the time of a pass with n drafts
        float& avg = m->spec_ms[n - 1];
        avg = avg > 0.0f ? avg + SPEC_RATE * ((float)pass_ms - avg) : (float)pass_ms;
    }
    ++m->n_past;
    m->seq.push_back(token_id);
    for (int j = 0; j < n; ++j) sp.d[j] = toks[1 + j];
    sp.k = n;
    return store_after_forward(m);
}

// A verified draft is the token that follows: count it as decoded
static int accept_draft(inference_model_t* m, int draft) {
    ++m->n_past;
    m->seq.push_back(draft);
    return store_after_forward(m);
}

int inference_prefill(inference_model_t* m, const int32_t* tokens, int n) {
    clear_error();
    if (!m || !m->kvc || !m->qwen || !tokens || n <= 0) { set_error("Invalid state or arguments"); return -1; }
    if (m->n_past + n > m->n_ctx) {  // (nothing is written: the whole batch is checked first)
        set_error("prompt does not fit the context: %d tokens to add, %d in use of %d", n, m->n_past, m->n_ctx);
        return INFERENCE_ERR_CONTEXT_FULL;
    }
    // With a block store, the prefill is cut at the block boundaries that get a state snapshot
    const bool snap = m->store_dirfd >= 0 && state_bytes(m) > 0;
    const int B = kv_B(m);
    const bool evt = m->event_cb != nullptr;  // prefill progress events (0 cost without a handler)
    const int step = qwen_model_max_batch(m->qwen);  // the engine's prefill micro-batch, in rows
    const auto t0 = std::chrono::steady_clock::now();
    for (int done = 0; done < n;) {
        int len = n - done;
        if (snap)
            for (int b = (m->n_past / B + 1) * B; b < m->n_past + len; b += B)
                if (snapshot_boundary(m, b / B)) {
                    len = b - m->n_past;
                    break;
                }
        // With a hook, the steps are the engine's own micro-batches (qwen_model_max_batch): a split there changes no
        // output; a split inside one does (the WMMA GEMMs group rows differently), so the hook must not split elsewhere
        if (evt && len > step) len = step;
        if (len < n - done) len = qwen_model_image_cut(m->qwen, m->n_past, len, n - done);
        if (ensure_writable(m, m->n_past, len) != 0) return -1;
        if (qwen_model_prefill(m->qwen, (const int*)tokens + done, len, m->n_past, nullptr) != 0) {
            set_error("prefill failed: %s", qwen_model_last_error());
            return -1;
        }
        for (int i = 0; i < len; ++i) {  // (a picture's rows as their keys)
            const size_t p = (size_t)(m->n_past + i);
            m->seq.push_back(p < m->mm_keys.size() && m->mm_keys[p] < 0 ? m->mm_keys[p] : tokens[done + i]);
        }
        m->n_past += len;
        done += len;
        if (evt && done < n &&
            fire_event(m, INFERENCE_EVT_PREFILL_PROGRESS, m->evt_base + done, m->evt_total > 0 ? m->evt_total : n,
                       m->evt_ms + ms_since(t0)) != 0) {
            set_error("prefill cancelled by the event handler after %d of %d tokens", done, n);
            return INFERENCE_ERR_CANCELLED;  // the tokens so far are in the sequence (and its KV cache), as after any prefill step
        }
        if (store_after_forward(m) != 0) return -1;
    }
    return 0;
}

int inference_set_mm(inference_model_t* m, int base, int n, const float* emb, const unsigned char* use,
                     const int64_t* pos3) {
    clear_error();
    if (!m || !m->qwen) { set_error("Invalid state or arguments"); return -1; }
    if (!emb) return qwen_model_set_mm(m->qwen, 0, 0, nullptr, nullptr, nullptr) == 0 ? 0 : -1;
    if (base < 0) { set_error("image rows: base < 0"); return -1; }
    if (qwen_model_set_mm(m->qwen, base, n, emb, use, pos3) != 0) {
        set_error("image rows: %s", qwen_model_last_error());
        return -1;
    }
    m->mm_base = base;
    if (m->next_keys.empty()) m->mm_plain = true;  // (rows with no keys)
    return 0;
}

int inference_set_mm_rows(inference_model_t* m, int base, int n, const float* rows, int n_rows, const unsigned char* use,
                          const int64_t* pos3) {
    clear_error();
    if (!m || !m->qwen) { set_error("Invalid state or arguments"); return -1; }
    if (qwen_model_set_mm_rows(m->qwen, base, n, rows, n_rows, use, pos3) != 0) {
        set_error("image rows: %s", qwen_model_last_error());
        return -1;
    }
    m->mm_base = base;
    if (m->next_keys.empty()) m->mm_plain = true;  // (rows with no keys)
    return 0;
}

int inference_prompt_keys(inference_model_t* m, const int32_t* keys, int n) {
    clear_error();
    if (!m || n < 0 || (n > 0 && !keys)) { set_error("Invalid state or arguments"); return -1; }
    m->next_keys.assign(keys, keys + n);
    return 0;
}

int inference_mm_rope_delta(const inference_model_t* m) { return m && m->qwen ? qwen_model_rope_delta(m->qwen) : 0; }

int inference_prefill_logits(inference_model_t* m, const int32_t* tokens, int n, float* logits) {
    if (!m || !m->qwen || !logits) { clear_error(); set_error("Invalid state or arguments"); return -1; }
    qwen_model_set_all_logits(m->qwen, logits);
    const int rc = inference_prefill(m, tokens, n);
    qwen_model_set_all_logits(m->qwen, nullptr);
    return rc;
}

int inference_decode_token(inference_model_t* m, int token_id, int* next_token_out) {
    clear_error();
    if (!next_token_out) { set_error("Invalid args"); return -1; }
    const int rc = forward_next(m, token_id);
    if (rc != 0) return rc;
    const float* logits = qwen_model_logits(m->qwen);
    int best = 0;
    for (int i = 1; i < m->vocab_size; ++i)
        if (logits[i] > logits[best]) best = i;
    *next_token_out = best;
    return 0;
}

int inference_get_logits(inference_model_t* m, int* vocab_ids, float* logits) {
    clear_error();
    if (!m || !m->qwen || !vocab_ids || !logits) { set_error("Invalid args"); return -1; }
    if (m->n_past == 0) { set_error("no token decoded yet"); return -1; }
    memcpy(logits, qwen_model_logits(m->qwen), (size_t)m->vocab_size * sizeof(float));
    for (int i = 0; i < m->vocab_size; ++i) vocab_ids[i] = i;
    return 0;
}

int inference_n_ctx(const inference_model_t* m) {
    return m ? m->n_ctx : 0;
}

int inference_batch_size(const inference_model_t* m) {
    (void)m; return 1;
}

const char* inference_model_name(const inference_model_t* m) {
    return m ? m->model_name.c_str() : nullptr;
}

int inference_vocab_size(const inference_model_t* m) {
    return m ? m->vocab_size : 0;
}

int inference_hidden_size(const inference_model_t* m) { return m ? m->n_embd : 0; }

const void* inference_get_tensor_ptr(const inference_model_t* m, const char* name, size_t* out_bytes) {
    clear_error();
    if (!m || !m->gguf || !name || !out_bytes) { set_error("Invalid args"); return nullptr; }
    size_t sz;
    const void* ptr = gguf_get_tensor_ptr(m->gguf, name, &sz);
    if (!ptr) { set_error("Tensor not found: %s", name); return nullptr; }
    *out_bytes = sz;
    return ptr;
}

const char* inference_get_last_error(void) {
    return g_last_error[0] ? g_last_error : nullptr;
}

// Error string conversion
const char* inference_strerror(inference_error_t err) {
    switch (err) {
        case INFERENCE_OK: return "Success";
        case INFERENCE_ERR_INVALID_ARG: return "Invalid argument";
        case INFERENCE_ERR_OUT_OF_MEMORY: return "Out of memory";
        case INFERENCE_ERR_MODEL_LOAD: return "Model load failed";
        case INFERENCE_ERR_KV_CACHE: return "KV cache error";
        case INFERENCE_ERR_TOKENIZER: return "Tokenizer error";
        case INFERENCE_ERR_KERNEL_LAUNCH: return "Kernel launch failed";
        case INFERENCE_ERR_INVALID_STATE: return "Invalid state";
        case INFERENCE_ERR_NOT_IMPLEMENTED: return "Not implemented";
        default: return "Unknown error";
    }
}

// Reference counting
void inference_model_retain(inference_model_t* m) {
    if (m) m->ref_count.fetch_add(1, std::memory_order_relaxed);
}

void inference_model_release(inference_model_t* m) {
    if (!m) return;
    int old = m->ref_count.fetch_sub(1, std::memory_order_acq_rel);
    if (old == 1) {
        inference_free_model(m);
    }
}
// Batched forward: runs forward pass for a batch of tokens to fill KV cache.
int inference_forward_batch(inference_model_t* model,
                            const int32_t* tokens,
                            const int* positions,
                            const int* seq_lens,
                            int batch_size,
                            int seq_len) {
    clear_error();
    (void)tokens; (void)positions; (void)seq_lens; (void)batch_size; (void)seq_len;
    if (!model || !model->qwen) { set_error("Invalid arguments"); return INFERENCE_ERR_INVALID_ARG; }
    // Actual batched launch is in qwen_model.cpp; this stub validates inputs.
    return INFERENCE_OK;
}

int inference_generate_ex(inference_model_t* model, const int32_t* prompt_ids, int prompt_len, int max_new_tokens,
                          const sampler_params* params, int32_t* out_ids, int* out_len) {
    clear_error();
    if (!model || !prompt_ids || !out_ids || !out_len || prompt_len <= 0 || max_new_tokens <= 0) {
        set_error("Invalid arguments");
        return INFERENCE_ERR_INVALID_ARG;
    }
    *out_len = 0;
    sampler_params prm = params ? *params : sampler_default_params();
    sampler_t* smp = sampler_create(&prm);
    // end of generation: every end token of the model (the streaming path's check too: a Gemma turn ends at its
    // end-of-turn token, which is not the tokenizer's EOS), else the EOS alone
    const int eos = model->tokenizer ? tokenizer_eos_id(model->tokenizer) : -1;

    // New sequence: prefill the prompt in batches, then sample from the logits in place (no copy)
    seq_reset(model);
    int rc = inference_prefill(model, prompt_ids, prompt_len);
    if (rc != 0) {  // the prompt does not fit (nothing was written): an error, not an empty reply
        sampler_free(smp);
        return rc;
    }
    for (int i = 0; i < prompt_len; ++i) sampler_accept(smp, prompt_ids[i]);
    for (int step = 0; step < max_new_tokens && rc == 0; ++step) {
        const int next = sampler_sample(smp, qwen_model_logits(model->qwen), model->vocab_size);
        if (next == eos || (model->tokenizer && tokenizer_is_eog(model->tokenizer, next))) break;
        out_ids[(*out_len)++] = next;
        sampler_accept(smp, next);
        if (step + 1 < max_new_tokens) rc = forward_next(model, next);
    }
    sampler_free(smp);
    return rc == INFERENCE_ERR_CONTEXT_FULL ? INFERENCE_OK : rc;  // a full context just ends generation
}

// ---- Streaming generation

inference_gen_options inference_gen_default_options(void) {
    inference_gen_options o;
    memset(&o, 0, sizeof(o));
    o.sampler = sampler_default_params();
    o.max_new_tokens = 256;
    o.checkpoint_tail = 16;
    o.prefill_chunk = 0;
    return o;
}

int inference_token_is_eog(const inference_model_t* m, int32_t token) {
    return m && m->tokenizer ? tokenizer_is_eog(m->tokenizer, token) : 0;
}

int inference_detokenize(const inference_model_t* m, const int32_t* ids, int n, char* out, int max_len) {
    if (!m || !m->tokenizer) { set_error("no tokenizer"); return INFERENCE_ERR_INVALID_STATE; }
    const int len = tokenizer_detokenize(m->tokenizer, (const int*)ids, n, out, max_len);
    if (len < 0) { set_error("Invalid arguments"); return INFERENCE_ERR_INVALID_ARG; }
    return len;
}

// Bytes at the end of s that begin a UTF-8 character still missing continuation bytes
static size_t utf8_incomplete_tail(const std::string& s) {
    for (size_t k = 1; k <= 4 && k <= s.size(); ++k) {
        const unsigned char c = (unsigned char)s[s.size() - k];
        if ((c & 0xC0) == 0x80) continue;  // continuation byte: look further back for the lead byte
        const size_t need = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
        return need > k ? k : 0;
    }
    return 0;
}

// Length of the longest suffix of s that is a proper prefix of one of the stop strings (it may still become one)
static size_t stop_prefix_tail(const std::string& s, const std::vector<std::string>& stops) {
    size_t best = 0;
    for (const std::string& st : stops)
        for (size_t len = std::min(st.size() - 1, s.size()); len > best; --len)
            if (s.compare(s.size() - len, len, st, 0, len) == 0) {
                best = len;
                break;
            }
    return best;
}

// Save the recurrent state as the checkpoint at the current position (kInferenceCheckpoints slots, the oldest
// one is replaced)
static const int kInferenceCheckpoints = 4;
static_assert(kStoreSlot >= kInferenceCheckpoints, "the held snapshot's slot is not a checkpoint's");

static int save_checkpoint(inference_model_t* m) {
    int slot = (int)m->ckpts.size();
    if (slot >= kInferenceCheckpoints) {
        size_t oldest = 0;
        for (size_t i = 1; i < m->ckpts.size(); ++i)
            if (m->ckpts[i].age < m->ckpts[oldest].age) oldest = i;
        slot = m->ckpts[oldest].slot;
        m->ckpts.erase(m->ckpts.begin() + (long)oldest);
    }
    if (qwen_model_state_save(m->qwen, slot) != 0) { set_error("recurrent state checkpoint failed"); return -1; }
    m->ckpts.push_back({m->n_past, slot, ++m->ckpt_clock});
    fire_event(m, INFERENCE_EVT_CHECKPOINT, m->n_past, 0, 0.0);  // n0: checkpointed at n_past
    return 0;
}

// Prefill tokens [0, n) of the prompt on top of the current sequence; with a recurrent model and tail > 0, the
// state is saved min(tail, n / 2) tokens before the end (where the next turn's prompt is likely to diverge: a chat template
// re-renders the generation prompt and the reply differently)
static int prefill_with_checkpoint(inference_model_t* m, const int32_t* tokens, int n, int tail) {
    if (n <= 0) return 0;
    tail = std::min(tail, n / 2);  // a short prompt still gets a checkpoint, half way
    // PREFILL_PROGRESS counts over the whole call (n tokens), as a stream's chunks do: the checkpoint's split is not a new total
    if (tail > 0 && qwen_model_is_recurrent(m->qwen)) {
        m->evt_base = 0, m->evt_total = n;
        int rc = inference_prefill(m, tokens, n - tail);
        m->evt_base = m->evt_total = 0;
        if (rc == 0) rc = save_checkpoint(m);
        if (rc == 0) {
            m->evt_base = n - tail, m->evt_total = n;
            rc = inference_prefill(m, tokens + n - tail, tail);
            m->evt_base = m->evt_total = 0;
        }
        return rc;
    }
    m->evt_base = 0, m->evt_total = n;
    const int rc = inference_prefill(m, tokens, n);
    m->evt_base = m->evt_total = 0;
    return rc;
}

// Make the sequence equal to prompt[0, n), reusing the longest common prefix with the current one: append when
// the current sequence is a prefix of the prompt; otherwise rewind to the latest point at or before the
// divergence (any position for attention-only models; a checkpoint for recurrent ones; else a new sequence).
// At least the prompt's last token is always decoded, so the logits are its.
// Deepest store resume point for prompt p: the most blocks 0 .. j - 1 whose .kvb files are all present, ending at a
// block with a state snapshot (recurrent models). Leaves at least the last prompt token to decode. Returns j * B and
// the blocks' hashes.
static int store_lookup(inference_model_t* m, const int32_t* p, int n, std::vector<inference_model::Hash>* hs) {
    hs->clear();
    if (m->store_dirfd < 0) return 0;
    const int B = kv_B(m), K = (n - 1) / B;
    const bool recurrent = state_bytes(m) > 0;
    const bool rows = glm_cpu(m);  // GLM-5.3's CPU pass: a resume restores every block's rows (from position 0)
    int best = 0;
    for (int j = 1; j <= K; ++j) {
        const inference_model::Hash h = block_hash(j > 1 ? (*hs)[j - 2] : m->store_root, p + (size_t)(j - 1) * B, B);
        if (!store_has(m, store_name(h, "kvb"), kv_cache_block_bytes(m->kvc))) break;
        hs->push_back(h);
        if (rows && !store_has(m, store_name(h, "glr"), glm_rows(m))) break;
        if (!recurrent || store_has(m, store_name(h, "rst"), state_bytes(m))) best = j;
    }
    // This prompt uses these files, whether the sequence holds them already or they are mapped in: they are used
    // now (the LRU eviction's mtime). Else a conversation that goes on in the sequence (opencode's main agent) leaves
    // its prefix at the age it was written, and when another conversation took the sequence meanwhile, the
    // resume finds the oldest files, its own first blocks, evicted. Of the snapshots only the deepest: the one a
    // resume restores (the others would keep a snapshot for almost every block of a long conversation)
    for (const inference_model::Hash& h : *hs) store_touch(m, store_name(h, "kvb"));
    if (rows)
        for (const inference_model::Hash& h : *hs) store_touch(m, store_name(h, "glr"));
    if (recurrent && best > 0) store_touch(m, store_name((*hs)[(size_t)best - 1], "rst"));
    hs->resize((size_t)best);
    return best * B;
}

// GLM-5.3's CPU pass for prompt p's first j blocks (store_attach): the rows of each block from position 0, then the KDA
// state of the deepest snapshot, hs[j - 1], with the tokens that lead to it
static int store_attach_glm(inference_model_t* m, const int32_t* p, int j, const std::vector<inference_model::Hash>& hs) {
    const int B = kv_B(m);
    const size_t rb = glm_rows(m), kb = state_bytes(m);
    std::vector<char> buf(std::max(rb, kb));
    if (qwen_model_glm_begin(m->qwen) != 0) { set_error("store: the GLM-5.3 state: %s", qwen_model_last_error()); return -1; }
    for (int i = 0; i < j; ++i) {
        const std::string name = store_name(hs[i], "glr");
        if (!store_read(m, name, buf.data(), rb) || qwen_model_glm_add_rows(m->qwen, i * B, B, buf.data(), rb) != 0) {
            seq_reset(m);  // the state is now partly restored: nothing of the old sequence is valid
            set_error("store: cannot restore the rows of block %d (%s)", i, name.c_str());
            return -1;
        }
        store_touch(m, name);
    }
    const std::string name = store_name(hs[(size_t)j - 1], "rst");
    if (!store_read(m, name, buf.data(), kb) || qwen_model_glm_restore_kda(m->qwen, p, j * B, buf.data(), kb) != 0) {
        seq_reset(m);
        set_error("store: cannot restore the state snapshot %s", name.c_str());
        return -1;
    }
    store_touch(m, name);
    ++m->st_snap_restored;
    return 0;
}

// Make the sequence the store's first j = start / B blocks of prompt p: map the block files (blocks the sequence
// already holds stay as they are) and load the state snapshot. k: p with the pictures' rows as their keys (p: none)
static int store_attach(inference_model_t* m, const int32_t* p, const int32_t* k, int start,
                        const std::vector<inference_model::Hash>& hs) {
    const int j = start / kv_B(m);
    if (qwen_model_sync(m->qwen) != 0) { set_error("sync failed: %s", qwen_model_last_error()); return -1; }
    for (int i = 0; i < j; ++i) {
        const std::string name = store_name(hs[i], "kvb");
        store_touch(m, name);
        if (i < (int)m->chain.size() && m->chain[i] == hs[i]) continue;  // the same block is already there
        const int fd = openat(m->store_dirfd, name.c_str(), O_RDONLY | O_CLOEXEC);
        const int rc = fd >= 0 ? kv_cache_slot_attach(m->kvc, i, fd) : -1;
        if (fd >= 0) close(fd);
        if (rc != 0) { set_error("store: cannot map KV block %s", name.c_str()); return -1; }
        ++m->st_attached;
    }
    if (glm_cpu(m) && store_attach_glm(m, p, j, hs) != 0) return -1;
    size_t bytes = 0;
    void* mem = qwen_model_state_memory(m->qwen, &bytes);
    if (bytes > 0) {
        const std::string name = store_name(hs[j - 1], "rst");
        const int fd = openat(m->store_dirfd, name.c_str(), O_RDONLY | O_CLOEXEC);
        size_t done = 0;
        while (fd >= 0 && done < bytes) {
            const ssize_t r = pread(fd, (char*)mem + done, bytes - done, (off_t)done);
            if (r <= 0) break;
            done += (size_t)r;
        }
        if (fd >= 0) close(fd);
        if (done != bytes) {
            seq_reset(m);  // the state is now partly overwritten: nothing of the old sequence is valid
            set_error("store: cannot read state snapshot %s", name.c_str());
            return -1;
        }
        store_touch(m, name);
        ++m->st_snap_restored;
    }
    m->n_past = start;
    m->seq.assign(k, k + start);
    m->chain = hs;
    m->published = (size_t)j;
    m->ckpts.clear();  // in-memory checkpoints belong to the old sequence
    m->st_tokens += start;
    return 0;
}

// What of prompt k[0, n) the current sequence and the store hold
struct PromptPlan {
    int start = 0;         // the prompt's first position to prefill
    int ck = -1;           // the checkpoint to restore (recurrent models; -1: none)
    bool extend = false;   // the prompt extends the sequence (or equals it)
    bool store = false;    // start is the store's: its blocks hs
    std::vector<inference_model::Hash> hs;
};

// The current sequence when the prompt extends it; else the latest point at or before the divergence (any position for
// attention-only models, an in-memory checkpoint for recurrent ones); or the block store, when it reaches further; else
// from the start. k: the prompt's tokens, a picture's rows as their keys (keyed)
static int plan_prompt(inference_model_t* m, const int32_t* k, int n, bool keyed, PromptPlan& pl) {
    size_t L = 0;
    while (L < m->seq.size() && L < (size_t)n && m->seq[L] == k[L]) ++L;
    pl.extend = L == m->seq.size() && (L < (size_t)n || m->n_past > 0);
    if (pl.extend) {
        pl.start = (int)L;  // the prompt extends the sequence (or equals it: its logits are current)
    } else {
        const int target = std::min((int)L, n - 1);
        if (!qwen_model_is_recurrent(m->qwen)) {
            pl.start = target;
            // the sliding-window ring must still hold the window before it; else from the start
            if (!qwen_model_ring_reuse_ok(m->qwen, pl.start)) pl.start = 0;
            // GLM-5.3's GPU pass keeps a KDA state that is not rewound (no checkpoints): from the start
            if (qwen_model_glm5(m->qwen) && !qwen_model_glm5_cpu(m->qwen)) pl.start = 0;
        } else {
            for (size_t i = 0; i < m->ckpts.size(); ++i)
                if (m->ckpts[i].pos <= target && (pl.ck < 0 || m->ckpts[i].pos > m->ckpts[pl.ck].pos)) pl.ck = (int)i;
            pl.start = pl.ck >= 0 ? m->ckpts[pl.ck].pos : 0;
        }
    }
    // a sequence with image rows without keys restarts from the start when the prompt diverges inside them: an image
    // row's KV is the image's, and the RoPE offset of the text after it does not hold below them. (With keys the common
    // prefix has the same pictures, and a prompt with pictures brings the positions of what it prefills)
    if (pl.start < unkeyed_span(m)) {
        pl.start = 0;
        pl.ck = -1;
        pl.extend = false;
    }
    // a held prompt-end snapshot (lazy) the prompt leaves, or does not resume from (an earlier start), goes to the
    // store now, so that the lookup below and later requests find it
    if (m->store_held_k > 0) {
        const size_t hb = (size_t)m->store_held_k * (size_t)kv_B(m);
        if ((L < hb || (size_t)pl.start < hb) && store_flush_held(m) != 0) return -1;
    }
    // (a sequence with image rows without keys neither reads nor writes the store: store_after_forward)
    const int from_store = !keyed && unkeyed_span(m) > 0 ? 0 : store_lookup(m, k, n, &pl.hs);
    if (from_store > pl.start) pl.start = from_store, pl.store = true;
    return 0;
}

// Make the sequence equal to prompt[0, n), reusing as much as possible (plan_prompt). At least the prompt's last token
// is always decoded, so the logits are its. keys: a prompt with pictures, its tokens with the pictures' rows as their
// keys (inference_prompt_keys; empty: none)
static int sync_prompt_keys(inference_model_t* m, const int32_t* p, int n, int tail, std::vector<int32_t> keys,
                            int* defer_from) {
    const bool keyed = !keys.empty();
    if (keyed && keys.size() != (size_t)n) {
        set_error("the prompt has %d tokens, its keys (inference_prompt_keys) %zu", n, keys.size());
        return INFERENCE_ERR_INVALID_ARG;
    }
    const int32_t* k = keyed ? keys.data() : p;
    PromptPlan pl;
    if (plan_prompt(m, k, n, keyed, pl) != 0) return -1;
    const int start = pl.start;
    if (keyed)  // (the caller asked inference_prompt_reuse first, and gave the rows from there on)
        for (int i = start; i < std::min(m->mm_base, n); ++i)
            if (k[i] < 0) {
                set_error("the prompt's image row %d is to be prefilled, but the rows were given from %d on", i, m->mm_base);
                return -1;
            }
    if (pl.store) {
        if (store_attach(m, p, k, start, pl.hs) != 0) return -1;
        m->mm_plain = false;
    } else if (!pl.extend) {
        if (pl.ck >= 0 && qwen_model_state_restore(m->qwen, m->ckpts[pl.ck].slot) != 0) {
            set_error("recurrent state restore failed");
            return -1;
        }
        if (start == 0) {
            seq_reset(m, keyed);
        } else {
            seq_truncate(m, start, keyed);
            std::vector<inference_model::Checkpoint> keep;  // later checkpoints belong to the discarded tokens
            for (const auto& c : m->ckpts)
                if (c.pos <= start) keep.push_back(c);
            m->ckpts.swap(keep);
        }
    }
    // a text prompt shares no picture with the sequence: the image rows and the RoPE offset go, also those of a picture
    // prompt that was cancelled before its first picture
    if (!keyed && !m->mm_plain) qwen_model_truncate(m->qwen, 0);
    m->mm_keys = std::move(keys);
    m->last_reused = start;
    m->last_prefilled = n - start;
    if (defer_from) {  // the caller prefills p[start, n) itself (in chunks)
        *defer_from = start;
        return 0;
    }
    return prefill_with_checkpoint(m, p + start, n - start, tail);
}

static int sync_prompt(inference_model_t* m, const int32_t* p, int n, int tail, std::vector<int32_t> keys,
                       int* defer_from = nullptr) {
    const bool keyed = !keys.empty();
    const int rc = sync_prompt_keys(m, p, n, tail, std::move(keys), defer_from);
    // a prompt with pictures that failed: its image rows and RoPE offset are set for tokens the sequence does not have
    // (a cancelled prefill keeps them, as a text's keeps its tokens: the rows so far are the sequence's)
    if (rc != 0 && rc != INFERENCE_ERR_CANCELLED && keyed) seq_reset(m);
    return rc;
}

int inference_prompt_reuse(inference_model_t* m, const int32_t* keys, int n) {
    clear_error();
    if (!m || !m->qwen || !m->kvc || !keys || n <= 0) { set_error("Invalid state or arguments"); return -1; }
    PromptPlan pl;
    if (plan_prompt(m, keys, n, true, pl) != 0) return -1;
    return pl.start;
}

// ---- Block store API

int inference_store_open(inference_model_t* m, const char* dir, int snapshot_every) {
    clear_error();
    if (!m || !m->kvc || !m->qwen || !dir || !dir[0] || snapshot_every < 0) {
        set_error("Invalid state or arguments (call inference_kv_cache_init first)");
        return INFERENCE_ERR_INVALID_ARG;
    }
    if (m->kvc_swa) {  // a block holds only the global layers; the ring keeps no history to store
        set_error("store: the sliding-window layers' KV cache is a ring (inference_set_swa_ring(m, 0) before "
                  "inference_kv_cache_init keeps every layer's history, as a block store needs)");
        return INFERENCE_ERR_INVALID_ARG;
    }
    if (m->qwen && qwen_model_glm5(m->qwen) && !qwen_model_glm5_cpu(m->qwen)) {
        set_error("store: the GLM-5.3 GPU pass keeps no state snapshots: run it on the CPU (INFERENCE_CPU_ONLY=1) for a store");
        return INFERENCE_ERR_INVALID_ARG;
    }
    if (glm_cpu(m) && snapshot_every == 0) {
        set_error("store: GLM-5.3 on the CPU keeps its state in snapshots: snapshot_every must be at least 1");
        return INFERENCE_ERR_INVALID_ARG;
    }
    m->store_snapshot_every = snapshot_every;  // (before the root: state_bytes depends on it)
    inference_store_close(m);
    const int dfd = open(dir, O_DIRECTORY | O_RDONLY | O_CLOEXEC);
    if (dfd < 0) { set_error("store: cannot open directory %s: %s", dir, strerror(errno)); return INFERENCE_ERR_INVALID_ARG; }
    const int probe = openat(dfd, ".", O_TMPFILE | O_RDWR | O_CLOEXEC, 0644);
    if (probe < 0) {
        set_error("store: %s does not support anonymous files (O_TMPFILE): %s", dir, strerror(errno));
        close(dfd);
        return INFERENCE_ERR_INVALID_ARG;
    }
    close(probe);
    // Blocks are published by linking a slot's own file, so the slots must live on the store's filesystem: every
    // sequence's. A store on a disk keeps them in /dev/shm and publishes copies (kv_cache_set_dir)
    for (inference_model::SeqCtx* q : m->seqs)
        if (q && q->kvc && kv_cache_set_dir(q->kvc, dir) != 0) {
            set_error("store: cannot move the KV slots to %s", dir);
            close(dfd);
            return INFERENCE_ERR_KV_CACHE;
        }
    if (kv_cache_set_dir(m->kvc, dir) != 0) {
        set_error("store: cannot move the KV slots to %s", dir);
        close(dfd);
        return INFERENCE_ERR_KV_CACHE;
    }
    // Root of every chain: the model (file size and its first 4 MB: header, metadata, the first tensors) and
    // the layout of the blocks and snapshots
    sha256_ctx c;
    sha256_init(&c);
    const char tag[] = "rocm-inference kv-store v1";
    sha256_update(&c, tag, sizeof(tag));
    size_t gsize = 0;
    const void* gbase = gguf_map_base(m->gguf, &gsize);
    const uint64_t layout[] = {(uint64_t)gsize, (uint64_t)kv_cache_block_tokens(m->kvc), (uint64_t)m->n_kv_layers,
                               (uint64_t)kv_cache_d_kv(m->kvc), (uint64_t)kv_cache_block_bytes(m->kvc),
                               (uint64_t)state_bytes(m), (uint64_t)kv_cache_type(m->kvc)};
    sha256_update(&c, layout, sizeof(layout));
    if (kv_cache_type(m->kvc) != 0) {  // quantized rows hold Hadamard-rotated K (attention.hip hadamard_rot)
        const char rot[] = "k hadamard v1";
        sha256_update(&c, rot, sizeof(rot));
    }
    if (gbase) sha256_update(&c, gbase, std::min(gsize, (size_t)4 << 20));
    for (int i = 1; i < gguf_n_maps(m->gguf); ++i) {  // the other files of a split model: their sizes
        size_t sz = 0;
        gguf_map_at(m->gguf, i, &sz);
        const uint64_t v = sz;
        sha256_update(&c, &v, sizeof(v));
    }
    sha256_final(&c, m->store_root.b);
    m->store_dir = dir;
    m->store_dirfd = dfd;
    m->chain.clear();
    m->published = 0;  // each sequence's full blocks are published by its next forward pass
    for (inference_model::SeqCtx* q : m->seqs)
        if (q) q->chain.clear(), q->published = 0, q->store_end_k = 0, q->store_held_k = 0;
    m->st_published = m->st_attached = m->st_snap_saved = m->st_snap_restored = m->st_tokens = m->st_snap_dropped = m->st_snap_held = 0;
    m->store_end_k = m->store_held_k = 0;
    return 0;
}

int inference_store_block_names(const inference_model_t* m, const int32_t* tokens, int n, char* out, int max_len) {
    if (!m || m->store_dirfd < 0 || n < 0 || (n > 0 && !tokens) || max_len < 0 || (max_len > 0 && !out)) {
        return INFERENCE_ERR_INVALID_ARG;
    }
    const int B = kv_B(m);
    std::string names;
    inference_model::Hash h = m->store_root;
    for (int j = 0; (j + 1) * B <= n; ++j) {
        h = block_hash(h, tokens + (size_t)j * B, B);
        names += store_name(h, "kvb") + "\n";
    }
    if (max_len > 0) {
        const size_t len = std::min(names.size(), (size_t)max_len - 1);
        memcpy(out, names.data(), len);
        out[len] = '\0';
    }
    return (int)names.size();
}

// Every sequence's held snapshot (lazy mode) to the store
static void store_flush_all(inference_model_t* m) {
    if (m->store_dirfd < 0) return;
    const int was = m->cur_seq;
    (void)store_flush_held(m);
    for (size_t j = 0; j < m->seqs.size(); ++j) {
        const inference_model::SeqCtx* q = m->seqs[j];
        if ((int)j == was || !q || (j > 0 && !q->used) || q->store_held_k <= 0) continue;
        if (inference_seq_select(m, (int)j) == 0) (void)store_flush_held(m);
    }
    if (m->cur_seq != was) (void)inference_seq_select(m, was);
}

int inference_store_set_lazy(inference_model_t* m, int lazy) {
    clear_error();
    if (!m) { set_error("Invalid arguments"); return INFERENCE_ERR_INVALID_ARG; }
    if (!lazy) store_flush_all(m);
    m->store_lazy = lazy ? 1 : 0;
    return 0;
}

void inference_store_close(inference_model_t* m) {
    if (!m || m->store_dirfd < 0) return;
    store_flush_all(m);
    close(m->store_dirfd);
    m->store_dirfd = -1;
    m->store_dir.clear();
    m->chain.clear();
    m->published = 0;
    for (inference_model::SeqCtx* q : m->seqs)
        if (q) q->chain.clear(), q->published = 0, q->store_end_k = 0, q->store_held_k = 0;
    m->store_end_k = m->store_held_k = 0;
}

int inference_store_get_stats(const inference_model_t* m, inference_store_stats* st) {
    if (!m || !st) return INFERENCE_ERR_INVALID_ARG;
    st->blocks_published = m->st_published;
    st->blocks_attached = m->st_attached;
    st->snapshots_saved = m->st_snap_saved;
    st->snapshots_restored = m->st_snap_restored;
    st->snapshots_dropped = m->st_snap_dropped;
    st->snapshots_held = m->st_snap_held;
    st->tokens_from_store = m->st_tokens;
    st->block_tokens = m->kvc ? kv_cache_block_tokens(m->kvc) : 0;
    st->block_bytes = m->kvc ? (long long)kv_cache_block_bytes(m->kvc) : 0;
    st->snapshot_bytes = m->qwen ? (long long)state_bytes(m) : 0;
    st->on_disk = m->kvc ? kv_cache_copy_publish(m->kvc) : 0;
    return 0;
}

const char* inference_chat_template(inference_model_t* m, const char* name) {
    if (!m || !m->gguf) return nullptr;
    const std::string key = name && name[0] ? std::string("tokenizer.chat_template.") + name : "tokenizer.chat_template";
    auto it = m->chat_templates.find(key);
    if (it == m->chat_templates.end()) {
        const int64_t idx = gguf_find_kv(m->gguf, key.c_str());
        const char* str = idx >= 0 ? gguf_kv_str_val(m->gguf, idx) : nullptr;
        if (!str || !str[0]) return nullptr;
        it = m->chat_templates.emplace(key, std::string(str)).first;
    }
    return it->second.c_str();
}

int inference_bos_id(const inference_model_t* m) { return m && m->tokenizer ? tokenizer_bos_id(m->tokenizer) : -1; }
int inference_eos_id(const inference_model_t* m) { return m && m->tokenizer ? tokenizer_eos_id(m->tokenizer) : -1; }

int inference_last_prompt_stats(const inference_model_t* m, int* reused, int* prefilled) {
    if (!m) return INFERENCE_ERR_INVALID_ARG;
    if (reused) *reused = m->last_reused;
    if (prefilled) *prefilled = m->last_prefilled;
    return 0;
}

// Register (cb != NULL) or clear (cb == NULL) the per-model event hook. Fires
// synchronously on the caller's thread; the callback must not do I/O (it hands the event struct to its host).
int inference_set_event_cb(inference_model_t* model, inference_event_cb cb, void* user) {
    if (!model) return INFERENCE_ERR_INVALID_ARG;
    model->event_cb = cb;
    model->event_user = user;
    return 0;
}

// The log-probability of token from the raw logits (their softmax over the whole vocabulary: no temperature, no
// penalties) and the k most probable tokens with theirs, highest first (the record type is in inference.h)
static void fill_logprobs(const float* lg, int n_vocab, int32_t token, int k, inference_logprobs_t* out) {
    *out = inference_logprobs_t{};
    if (!lg || n_vocab <= 0 || token < 0 || token >= n_vocab) return;
    k = std::min(std::max(k, 0), INFERENCE_MAX_LOGPROB_TOP);
    float mx = lg[0];
    for (int i = 1; i < n_vocab; ++i) mx = std::max(mx, lg[i]);
    double sum = 0.0;
    for (int i = 0; i < n_vocab; ++i) sum += std::exp((double)lg[i] - mx);
    const double lse = (double)mx + std::log(sum);
    out->token = token;
    out->logprob = (float)((double)lg[token] - lse);
    // the top k by logit, which is the order by logprob: kept sorted in top_logprobs as the raw logits (converted below)
    for (int i = 0; i < n_vocab && k > 0; ++i) {
        const float v = lg[i];
        if (out->n_top == k && v <= out->top_logprobs[k - 1]) continue;
        int j = out->n_top < k ? out->n_top++ : k - 1;
        for (; j > 0 && out->top_logprobs[j - 1] < v; --j) {
            out->top_logprobs[j] = out->top_logprobs[j - 1];
            out->top_ids[j] = out->top_ids[j - 1];
        }
        out->top_logprobs[j] = v;
        out->top_ids[j] = i;
    }
    for (int j = 0; j < out->n_top; ++j) out->top_logprobs[j] = (float)((double)out->top_logprobs[j] - lse);
}

int inference_last_logprobs(const inference_model_t* m, inference_logprobs_t* out) {
    if (!m || !out || !m->lp_valid) return -1;
    *out = m->lp;
    return 0;
}

int inference_generate_stream(inference_model_t* m, const int32_t* prompt_ids, int n_prompt,
                              const inference_gen_options* options, int32_t* out_ids, int max_out, int* n_out,
                              inference_stop_reason* reason) {
    clear_error();
    if (n_out) *n_out = 0;
    if (reason) *reason = INFERENCE_STOP_NONE;
    if (m) m->lp_valid = false;
    if (!m || !m->qwen || !m->tokenizer || n_prompt < 0 || (n_prompt > 0 && !prompt_ids) || max_out < 0 ||
        (max_out > 0 && !out_ids)) {
        set_error("Invalid state or arguments");
        return INFERENCE_ERR_INVALID_ARG;
    }
    const inference_gen_options o = options ? *options : inference_gen_default_options();
    std::vector<int32_t> keys;  // this prompt's (inference_prompt_keys), and no later one's
    keys.swap(m->next_keys);
    // Block store: also snapshot at the last block boundary of this prompt (a later request with the same prefix
    // resumes there)
    m->store_snapshot_at = ((o.reuse_prefix ? 0 : m->n_past) + n_prompt) / kv_B(m);
    struct ResetSnapshotAt {
        inference_model_t* m;
        ~ResetSnapshotAt() { m->store_snapshot_at = -1; }
    } reset_snapshot_at{m};
    const bool evt = m->event_cb != nullptr;
    const long long store0 = m->st_attached;  // store attachments during this call = the prefill_end event's n1
    const auto tp0 = std::chrono::steady_clock::now();
    if (evt) fire_event(m, INFERENCE_EVT_PREFILL_BEGIN, n_prompt, 0, 0.0);  // n0: prompt tokens offered
    if (o.reuse_prefix && n_prompt > 0) {
        const int rc = sync_prompt(m, prompt_ids, n_prompt, o.checkpoint_tail, std::move(keys));
        if (rc != 0) return rc;
    } else if (n_prompt > 0) {
        m->last_reused = m->n_past;
        m->last_prefilled = n_prompt;
        const int rc = prefill_with_checkpoint(m, prompt_ids, n_prompt, o.checkpoint_tail);
        if (rc != 0) return rc;
    } else if (m->n_past == 0) {
        set_error("nothing to continue: empty prompt and an empty sequence");
        return INFERENCE_ERR_INVALID_ARG;
    }
    if (evt) fire_event(m, INFERENCE_EVT_PREFILL_END, m->last_prefilled, (int)(m->st_attached - store0),
                        ms_since(tp0));  // n0: prefilled (the sync's count), n1: store hits, ms: prefill time
    qwen_model_set_mm(m->qwen, 0, 0, nullptr, nullptr, nullptr);  // an image prompt's rows: applied by the prefill above
    std::vector<std::string> stops;
    for (int i = 0; i < o.n_stop_strings; ++i)
        if (o.stop_strings && o.stop_strings[i] && o.stop_strings[i][0]) stops.emplace_back(o.stop_strings[i]);

    sampler_t* smp = sampler_create(&o.sampler);
    for (int i = 0; i < n_prompt; ++i) sampler_accept(smp, prompt_ids[i]);
    std::string pending;  // generated text not delivered yet
    std::vector<char> buf(256);
    inference_stop_reason stop = INFERENCE_STOP_NONE;
    int emitted = 0, rc = 0;
    // Speculative decoding (a draft head loaded): a verify pass decoded the last emitted token and the head's
    // drafts after it. Each next token is sampled as always, from the logits after the tokens before it (row i
    // of the pass); while it is the next draft, that draft is already decoded; at the first one that differs the
    // model rolls back to the tokens kept. Either way the tokens are those of plain decoding, sampled from the
    // same logits in the same order.
    SpecPass sp;
    while (stop == INFERENCE_STOP_NONE) {
        if (emitted >= o.max_new_tokens) { stop = INFERENCE_STOP_MAX_TOKENS; break; }
        const float* lg = sp.k > 0 ? qwen_model_verify_logits(m->qwen, sp.i) : qwen_model_logits(m->qwen);
        const int next = sampler_sample(smp, lg, m->vocab_size);
        const bool eog = !o.ignore_eog && tokenizer_is_eog(m->tokenizer, next);
        if (o.logprobs && !eog) {
            fill_logprobs(lg, m->vocab_size, next, o.logprob_top, &m->lp);
            m->lp_valid = true;
        }
        bool decoded = false;
        if (sp.k > 0) {
            if (sp.i < sp.k && next == sp.d[sp.i] && !eog) {
                rc = accept_draft(m, next);
                ++sp.i;
                decoded = true;
            } else {
                if (!eog) spec_observe(m, sp.k, sp.i);  // (an end of generation says nothing about the head)
                if (sp.i < sp.k && qwen_model_rollback(m->qwen, sp.i + 1) != 0) {
                    set_error("rollback failed: %s", qwen_model_last_error());
                    rc = -1;
                }
                sp.k = 0;
            }
            if (rc != 0) break;
        }
        if (eog) { stop = INFERENCE_STOP_EOG; break; }
        sampler_accept(smp, next);
        if (emitted < max_out) out_ids[emitted] = next;
        ++emitted;

        int len = tokenizer_detokenize(m->tokenizer, &next, 1, buf.data(), (int)buf.size());
        if (len >= (int)buf.size()) {
            buf.resize((size_t)len + 1);
            len = tokenizer_detokenize(m->tokenizer, &next, 1, buf.data(), (int)buf.size());
        }
        pending.append(buf.data(), (size_t)std::max(len, 0));

        // Deliver what can no longer become part of a stop string or of a split UTF-8 character
        size_t ready, cut = std::string::npos;
        for (const std::string& st : stops) cut = std::min(cut, pending.find(st));
        if (cut != std::string::npos) {
            ready = cut;
            stop = INFERENCE_STOP_STRING;
        } else {
            ready = pending.size() - std::max(utf8_incomplete_tail(pending), stop_prefix_tail(pending, stops));
        }
        if (o.on_token && o.on_token(o.user, next, pending.data(), (int)ready) != 0 && stop == INFERENCE_STOP_NONE)
            stop = INFERENCE_STOP_CALLBACK;
        pending.erase(0, stop == INFERENCE_STOP_STRING ? pending.size() : ready);

        // Every emitted token joins the sequence, so a later call continues right after it (with a draft head,
        // also verifying the head's drafts of the tokens after it, unless generation stops here)
        if (decoded) continue;
        rc = stop == INFERENCE_STOP_NONE && emitted < o.max_new_tokens ? forward_next_spec(m, next, sp)
                                                                      : forward_next(m, next);
        if (rc == INFERENCE_ERR_CONTEXT_FULL) {
            rc = 0;
            if (stop == INFERENCE_STOP_NONE) stop = INFERENCE_STOP_CONTEXT_FULL;
        }
        if (rc != 0) break;
    }
    if (sp.k > 0 && sp.i < sp.k && qwen_model_rollback(m->qwen, sp.i + 1) != 0 && rc == 0) {  // drafts decoded
        set_error("rollback failed: %s", qwen_model_last_error());
        rc = -1;
    }
    if (rc == 0 && o.on_token && !pending.empty()) (void)o.on_token(o.user, -1, pending.data(), (int)pending.size());
    sampler_free(smp);
    if (n_out) *n_out = emitted;
    if (reason) *reason = stop;
    return rc;
}

// ---- Step-wise generation (inference_stream_*): what inference_generate_stream does, one token per call, so that
// a caller can interleave several sequences (no speculative decoding)
struct inference_stream {
    inference_model_t* m = nullptr;
    int seq = 0;
    inference_gen_options o{};
    std::vector<std::string> stops;
    sampler_t* smp = nullptr;
    std::string pending, out;
    std::vector<char> buf = std::vector<char>(256);
    int emitted = 0;
    inference_stop_reason stop = INFERENCE_STOP_NONE;
    bool done = false;
    inference_logprobs_t lp{};  // logprobs: the record of the last token the stream emitted (lp_valid: it has one)
    bool lp_valid = false;
    // prefill_chunk: the prompt's tokens still to prefill (pp[pp_at ..]), a step's chunk at a time; the recurrent
    // checkpoint goes at pp_ck (as prefill_with_checkpoint), the store snapshot at block snap_at
    std::vector<int32_t> pp;
    size_t pp_at = 0, pp_ck = SIZE_MAX;
    int snap_at = -1;
    // the events of a chunked prompt are those of one prefill (as inference_generate's): begin at stream_begin,
    // progress after each chunk over the whole of pp, end after the last; pp_ms the prefill's time so far (the
    // chunks', not the other sequences' steps between them), store0 the store attachments before the prompt's sync
    double pp_ms = 0.0;
    long long store0 = 0;
};

// The next chunk of a stream's prompt (its sequence selected); the checkpoint when it gets there. An error (a
// cancel by the event handler included) ends the stream: the prompt's tokens so far stay in the sequence
static int stream_prefill_chunk(inference_stream_t* st) {
    inference_model_t* m = st->m;
    const size_t total = st->pp.size();
    size_t n = std::min(total - st->pp_at, (size_t)std::max(st->o.prefill_chunk, 1));
    if (st->pp_ck > st->pp_at) n = std::min(n, st->pp_ck - st->pp_at);
    if (st->pp_at + n < total) n = (size_t)qwen_model_image_cut(m->qwen, m->n_past, (int)n, (int)(total - st->pp_at));
    m->store_snapshot_at = st->snap_at;
    m->evt_base = (int)st->pp_at, m->evt_total = (int)total, m->evt_ms = st->pp_ms;
    const auto t0 = std::chrono::steady_clock::now();
    int rc = inference_prefill(m, st->pp.data() + st->pp_at, (int)n);
    m->evt_base = m->evt_total = 0, m->evt_ms = 0.0;
    st->pp_at += n;
    if (rc == 0 && st->pp_at == st->pp_ck) rc = save_checkpoint(m);
    st->pp_ms += ms_since(t0);
    m->store_snapshot_at = -1;
    if (rc == 0 && m->event_cb) {
        if (st->pp_at < total) {
            if (fire_event(m, INFERENCE_EVT_PREFILL_PROGRESS, (int)st->pp_at, (int)total, st->pp_ms) != 0) {
                set_error("prefill cancelled by the event handler after %zu of %zu tokens", st->pp_at, total);
                rc = INFERENCE_ERR_CANCELLED;
            }
        } else {
            fire_event(m, INFERENCE_EVT_PREFILL_END, (int)total, (int)(m->st_attached - st->store0), st->pp_ms);
        }
    }
    if (rc != 0) {
        st->pp.clear(), st->pp_at = 0;
        st->done = true;
        return rc;
    }
    if (st->pp_at == total) st->pp.clear(), st->pp_at = 0;
    return rc;
}

inference_stream_t* inference_stream_begin(inference_model_t* m, const int32_t* prompt_ids, int n_prompt,
                                           const inference_gen_options* options) {
    clear_error();
    if (!m || !m->qwen || !m->tokenizer || n_prompt < 0 || (n_prompt > 0 && !prompt_ids)) {
        set_error("Invalid state or arguments");
        return nullptr;
    }
    const inference_gen_options o = options ? *options : inference_gen_default_options();
    std::vector<int32_t> keys;  // this prompt's (inference_prompt_keys), and no later one's
    keys.swap(m->next_keys);
    // The whole prompt must fit before anything is written: a prompt too long for the context would fail part way through its
    // prefill chunks, with the first chunks already in the sequence. With reuse_prefix the prompt is the whole sequence.
    const int used = o.reuse_prefix ? 0 : m->n_past;
    if ((long long)used + n_prompt > (long long)m->n_ctx) {
        set_error("prompt of %d tokens does not fit the context (%d tokens, %d in use)", n_prompt, m->n_ctx, used);
        return nullptr;
    }
    const int snap_at = (used + n_prompt) / kv_B(m);
    m->store_snapshot_at = snap_at;
    int rc = 0, from = -1;  // from: prefill_chunk, the prompt's tokens from there on are prefilled by the steps
    const bool chunked = o.prefill_chunk > 0;
    const bool evt = m->event_cb != nullptr;
    const long long store0 = m->st_attached;
    const auto tp0 = std::chrono::steady_clock::now();
    if (evt) fire_event(m, INFERENCE_EVT_PREFILL_BEGIN, n_prompt, 0, 0.0);  // as inference_generate
    if (o.reuse_prefix && n_prompt > 0) {
        rc = sync_prompt(m, prompt_ids, n_prompt, o.checkpoint_tail, std::move(keys), chunked ? &from : nullptr);
    } else if (n_prompt > 0) {
        m->last_reused = m->n_past;
        m->last_prefilled = n_prompt;
        if (chunked) from = 0;
        else rc = prefill_with_checkpoint(m, prompt_ids, n_prompt, o.checkpoint_tail);
    } else if (m->n_past == 0) {
        set_error("nothing to continue: empty prompt and an empty sequence");
        rc = INFERENCE_ERR_INVALID_ARG;
    }
    m->store_snapshot_at = -1;
    if (rc != 0) return nullptr;
    inference_stream_t* st = new inference_stream();
    if (from >= 0 && from < n_prompt) {
        st->pp.assign(prompt_ids + from, prompt_ids + n_prompt);
        const size_t L = st->pp.size(), tail = std::min((size_t)std::max(o.checkpoint_tail, 0), L / 2);
        if (tail > 0 && qwen_model_is_recurrent(m->qwen)) st->pp_ck = L - tail;
        st->snap_at = snap_at;
        st->pp_ms = ms_since(tp0);  // (the sync: the store's blocks mapped)
        st->store0 = store0;
    } else if (evt && n_prompt > 0) {  // all in already: the prefill's end
        fire_event(m, INFERENCE_EVT_PREFILL_END, m->last_prefilled, (int)(m->st_attached - store0), ms_since(tp0));
    }
    st->m = m;
    st->seq = m->cur_seq;
    st->o = o;
    st->o.stop_strings = nullptr;  // copied below
    for (int i = 0; i < o.n_stop_strings; ++i)
        if (o.stop_strings && o.stop_strings[i] && o.stop_strings[i][0]) st->stops.emplace_back(o.stop_strings[i]);
    st->smp = sampler_create(&o.sampler);
    for (int i = 0; i < n_prompt; ++i) sampler_accept(st->smp, prompt_ids[i]);
    return st;
}

// A step's first half: sample the stream's next token and its text (ready in st->out). Returns the token to decode
// into the sequence, or -1 (none: the stream stops)
static int stream_pick(inference_stream_t* st) {
    inference_model_t* m = st->m;
    st->out.clear();
    st->lp_valid = false;
    if (st->done) return -1;
    int next = -1;
    const float* lg = nullptr;
    if (st->emitted >= st->o.max_new_tokens) {
        st->stop = INFERENCE_STOP_MAX_TOKENS;
    } else {
        lg = qwen_model_logits(m->qwen);
        next = sampler_sample(st->smp, lg, m->vocab_size);
        if (!st->o.ignore_eog && tokenizer_is_eog(m->tokenizer, next)) {
            st->stop = INFERENCE_STOP_EOG;
            next = -1;
        }
    }
    if (next < 0) return -1;
    if (st->o.logprobs) {
        fill_logprobs(lg, m->vocab_size, next, st->o.logprob_top, &st->lp);
        st->lp_valid = true;
    }
    sampler_accept(st->smp, next);
    ++st->emitted;
    int len = tokenizer_detokenize(m->tokenizer, &next, 1, st->buf.data(), (int)st->buf.size());
    if (len >= (int)st->buf.size()) {
        st->buf.resize((size_t)len + 1);
        len = tokenizer_detokenize(m->tokenizer, &next, 1, st->buf.data(), (int)st->buf.size());
    }
    st->pending.append(st->buf.data(), (size_t)std::max(len, 0));
    // what can no longer become part of a stop string or of a split UTF-8 character
    size_t ready, cut = std::string::npos;
    for (const std::string& x : st->stops) cut = std::min(cut, st->pending.find(x));
    if (cut != std::string::npos) {
        ready = cut;
        st->stop = INFERENCE_STOP_STRING;
    } else {
        ready = st->pending.size() - std::max(utf8_incomplete_tail(st->pending), stop_prefix_tail(st->pending, st->stops));
    }
    st->out.assign(st->pending, 0, ready);
    st->pending.erase(0, st->stop == INFERENCE_STOP_STRING ? st->pending.size() : ready);
    return next;
}

// The decode of the picked token returned rc: a full context stops the stream
static int stream_decoded(inference_stream_t* st, int rc) {
    if (rc == INFERENCE_ERR_CONTEXT_FULL) {
        if (st->stop == INFERENCE_STOP_NONE) st->stop = INFERENCE_STOP_CONTEXT_FULL;
        return 0;
    }
    return rc;
}

// A step's end: a stopped stream's rest of the text goes with its last step
static int stream_finish(inference_stream_t* st, int32_t* token, int next, const char** text, int* text_len,
                         inference_stop_reason* reason) {
    if (!st->done && st->stop != INFERENCE_STOP_NONE) {
        st->out += st->pending;
        st->pending.clear();
        st->done = true;
    }
    if (token) *token = next;
    if (text) *text = st->out.c_str();
    if (text_len) *text_len = (int)st->out.size();
    if (reason) *reason = st->stop;
    return st->done ? 0 : 1;
}

int inference_stream_step(inference_stream_t* st, int32_t* token, const char** text, int* text_len,
                          inference_stop_reason* reason) {
    clear_error();
    if (token) *token = -1;
    if (text) *text = "";
    if (text_len) *text_len = 0;
    if (!st) { set_error("NULL stream"); return INFERENCE_ERR_INVALID_ARG; }
    inference_model_t* m = st->m;
    if (!st->done && m->cur_seq != st->seq && inference_seq_select(m, st->seq) != 0) return -1;
    if (!st->done && !st->pp.empty()) {  // a chunk of the prompt; the first token once it is all in
        const int rc = stream_prefill_chunk(st);
        if (rc != 0) return rc;
        if (!st->pp.empty()) {
            st->out.clear();
            return stream_finish(st, token, -1, text, text_len, reason);
        }
    }
    const int next = stream_pick(st);
    // every emitted token joins the sequence: a later call continues right after it
    if (next >= 0) {
        const int rc = stream_decoded(st, forward_next(m, next));
        if (rc != 0) return rc;
    }
    return stream_finish(st, token, next, text, text_len, reason);
}

int inference_stream_step_batch(inference_stream_t* const* streams, int n, inference_step_result* results) {
    clear_error();
    if (n <= 0 || !streams || !results) { set_error("Invalid arguments"); return INFERENCE_ERR_INVALID_ARG; }
    inference_model_t* m = streams[0] ? streams[0]->m : nullptr;
    for (int i = 0; i < n; ++i) {
        results[i] = inference_step_result{-1, "", 0, INFERENCE_STOP_NONE, 0};
        bool dup = false;
        for (int j = 0; j < i; ++j) dup |= streams[j] && streams[i] && streams[j]->seq == streams[i]->seq;
        if (!streams[i] || streams[i]->m != m || dup) {
            set_error("stream %d: NULL, of another model, or a second one of its sequence", i);
            return INFERENCE_ERR_INVALID_ARG;
        }
    }
    const int cur = m->cur_seq;
    // pick every stream's token (its sequence's logits), and make the sequences' next positions writable
    std::vector<int> next((size_t)n, -1), rc((size_t)n, 0);
    std::vector<int32_t> toks;
    std::vector<qwen_seq_token> rows;
    std::vector<int> row_of;  // the streams in the batch
    int err = 0;
    for (int i = 0; i < n && !err; ++i) {
        inference_stream_t* st = streams[i];
        if (st->done) continue;
        if (inference_seq_select(m, st->seq) != 0) { err = -1; break; }
        if (!st->pp.empty()) {  // a chunk of its prompt; it joins the batch once the prompt is all in
            if (stream_prefill_chunk(st) != 0) { err = -1; break; }
            if (!st->pp.empty()) {
                st->out.clear();
                continue;
            }
        }
        next[i] = stream_pick(st);
        if (next[i] < 0) continue;
        if (m->n_past >= m->n_ctx) {
            set_error("context full (%d tokens)", m->n_ctx);
            rc[i] = INFERENCE_ERR_CONTEXT_FULL;
        } else if (ensure_writable(m, m->n_past, 1) != 0) {
            err = -1;
        } else {
            toks.push_back(next[i]);
            rows.push_back(qwen_seq_token{st->seq, m->n_past, m->kvc, m->kvc_swa});
            row_of.push_back(i);
        }
    }
    if (!err && inference_seq_select(m, cur) != 0) err = -1;
    // one forward pass for all (or one by one where batched decoding is not there, and for a single one)
    int frc = rows.size() >= 2 && !err ? qwen_model_forward_seqs(m->qwen, toks.data(), rows.data(), (int)rows.size())
                                      : INFERENCE_ERR_NOT_IMPLEMENTED;
    if (frc != 0 && frc != INFERENCE_ERR_NOT_IMPLEMENTED) {
        set_error("batched forward pass failed: %s", qwen_model_last_error());
        err = -1;
    }
    for (size_t r = 0; r < rows.size() && !err; ++r) {
        const int i = row_of[r];
        if (inference_seq_select(m, streams[i]->seq) != 0) { err = -1; break; }
        if (frc == 0) {
            ++m->n_past;
            m->seq.push_back(toks[r]);
            rc[i] = store_after_forward(m);
        } else {
            rc[i] = forward_next(m, toks[r]);
        }
    }
    if (!err && inference_seq_select(m, cur) != 0) err = -1;
    if (err) return err;
    for (int i = 0; i < n; ++i) {
        inference_step_result& o = results[i];
        o.rc = rc[i] ? stream_decoded(streams[i], rc[i]) : 0;
        if (o.rc == 0) o.rc = stream_finish(streams[i], &o.token, next[i], &o.text, &o.text_len, &o.reason);
        else o.text = "";
    }
    return 0;
}

int inference_embedding_dim(const inference_model_t* m) { return m && m->embed_pooling >= 0 ? m->n_embd : 0; }

int inference_embed(inference_model_t* m, const int32_t* tokens, int n, float* out, int normalize) {
    clear_error();
    if (!m || !tokens || !out || n <= 0) { set_error("Invalid arguments"); return INFERENCE_ERR_INVALID_ARG; }
    if (m->embed_pooling < 0) { set_error("not an embedding model"); return INFERENCE_ERR_INVALID_ARG; }
    if (!m->qwen) { set_error("call inference_kv_cache_init first"); return INFERENCE_ERR_INVALID_STATE; }
    const int rc = qwen_model_embed(m->qwen, tokens, n, out);
    if (rc != 0) { set_error("embedding: %s", qwen_model_last_error()); return rc; }
    if (normalize) {
        double ss = 0.0;
        for (int i = 0; i < m->n_embd; ++i) ss += (double)out[i] * out[i];
        const float k = ss > 0.0 ? (float)(1.0 / sqrt(ss)) : 0.0f;
        for (int i = 0; i < m->n_embd; ++i) out[i] *= k;
    }
    return 0;
}

int inference_stream_tokens(const inference_stream_t* st) { return st ? st->emitted : 0; }
int inference_stream_seq(const inference_stream_t* st) { return st ? st->seq : -1; }

int inference_stream_set_prefill_chunk(inference_stream_t* st, int n) {
    clear_error();
    if (!st || n < 1) { set_error("inference_stream_set_prefill_chunk: a stream and a chunk of 1 or more"); return INFERENCE_ERR_INVALID_ARG; }
    if (st->o.prefill_chunk <= 0) { set_error("inference_stream_set_prefill_chunk: the stream was begun without chunks"); return INFERENCE_ERR_INVALID_ARG; }
    st->o.prefill_chunk = n;
    return 0;
}

int inference_stream_last_logprobs(const inference_stream_t* st, inference_logprobs_t* out) {
    if (!st || !out || !st->lp_valid) return -1;
    *out = st->lp;
    return 0;
}

void inference_stream_free(inference_stream_t* st) {
    if (!st) return;
    sampler_free(st->smp);
    delete st;
}

int inference_generate(inference_model_t* model, const int32_t* prompt_ids, int prompt_len, int max_new_tokens,
                       float temperature, int top_k, float top_p, int32_t* out_ids, int* out_len) {
    sampler_params prm = sampler_default_params();
    prm.temperature = temperature;
    prm.top_k = top_k;
    prm.top_p = top_p;
    prm.min_p = 0.0f;
    prm.seed = model ? model->seed : 0;
    return inference_generate_ex(model, prompt_ids, prompt_len, max_new_tokens, &prm, out_ids, out_len);
}

tokenizer_t* inference_get_tokenizer(const inference_model_t* m) {
    if (!m) return nullptr;
    return m->tokenizer;
}
