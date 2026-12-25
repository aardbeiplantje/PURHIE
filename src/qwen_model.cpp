// qwen_model.cpp -- Qwen3.5 single-token forward pass (Phase 20).
//
// Every projection (attention Q/K/V/O, DeltaNet, FFN gate/up/down, LM head) is one qmatvec_launch on the raw
// GGUF blocks, read in place from the pinned file mapping. Activations live in one /dev/shm scratch buffer,
// pinned once, so the GPU reads and writes them without copies. Everything after the embedding row decode
// runs on the GPU: projections, the token mixers (attention.hip, deltanet.hip), norms, residual adds and
// SwiGLU (gpu_ops.hip), queued back to back with one sync per token. qwen_ops holds the CPU reference
// versions of these ops, which tests/forward_verify checks the kernels against.
//
// Both token mixers follow the llama.cpp qwen35 graph: gated full attention (gated Q, q/k RMSNorm, partial
// NeoX RoPE, GQA, sigmoid output gate) and Gated DeltaNet (conv1d with state, L2-normed q/k, gated delta
// rule over a d_state x d_state state per V head, gated RMSNorm). Their state persists across tokens: the
// KV cache for attention, RecurrentState (conv + delta-rule state) for DeltaNet. Phase 20 Steps 4-5.

#include "inference_log.h"
#include "hip_note.h"
#include "qwen_model.h"
#include "inference.h"
#include "inference_internal.h"
#include "kv_cache.h"
#include "attention.h"
#include "deltanet.h"
#include "gpu_ops.h"
#include "glm5_gpu.h"
#include "qsa.h"
#include "glm5_ref.h"
#include "expert_cpu.h"
#include "qmatvec.h"
#include "quant_types.h"

#include <hip/hip_runtime.h>

#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <atomic>
#include <thread>
#include <unistd.h>
#include <initializer_list>
#include <unordered_map>
#include <string>
#include <vector>

// Thread-local error buffer for qwen_model errors
static thread_local char g_qwen_error[1024] = {0};

static void qwen_set_error(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_qwen_error, sizeof(g_qwen_error), fmt, ap);
    va_end(ap);
    INFER_LOG("[qwen] %s\n", g_qwen_error);
}

static bool qwen_debug() {
    static const int on = getenv("QWEN_DEBUG") ? 1 : 0;
    return on;
}

// The file of a region, private to this process: an anonymous file (O_TMPFILE) in path's directory, so that two processes (two
// servers, or a test beside one) never map the same scratch. A fixed name opened with O_TRUNC did that when two loads met: one
// process's activations in the other's, and garbage text in both. A file system without O_TMPFILE gets path with this process's id
// and a counter, created exclusively and unlinked at once. The name only says what the region is. -1 on failure (errno).
static int shm_private_fd(const char* path) {
    const std::string p(path);
    const size_t slash = p.rfind('/');
    const std::string dir = slash == std::string::npos ? "." : slash == 0 ? "/" : p.substr(0, slash);
    int fd = open(dir.c_str(), O_TMPFILE | O_RDWR | O_CLOEXEC, 0600);
    if (fd >= 0) return fd;
    static std::atomic<unsigned> seq{0};
    const std::string name = p + "." + std::to_string((long)getpid()) + "." + std::to_string(seq++);
    fd = open(name.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd >= 0) unlink(name.c_str());
    return fd;
}

// One /dev/shm file (anonymous: shm_private_fd), mmap(MAP_SHARED), hipHostRegister'ed once (project core pattern), carved into
// 256-byte-aligned float arrays.
//
// Registration mode matters on the UMA APU, where both modes are zero-copy views of the same DRAM:
// hipHostRegisterMapped is fine-grained (coherent at every access, so the GPU does not cache it), while
// hipExtHostRegisterCoarseGrained lets the GPU cache it and makes it coherent at kernel boundaries and
// syncs. Activations take coarse-grained: the GPU re-reads x once per output row, and every CPU/GPU
// handoff already goes through a launch or hipDeviceSynchronize. That made the K = 9216 ffn_down matvec
// 5x faster on gfx1151.
struct ShmRegion {
    void* base = nullptr;
    size_t total = 0;

    bool alloc(const char* path, const size_t* sizes, float** const* ptrs, size_t n,
               unsigned flags = hipHostRegisterMapped) {
        std::vector<size_t> off(n);
        total = 0;
        for (size_t i = 0; i < n; ++i) {
            off[i] = total;
            total += (sizes[i] * sizeof(float) + 255) & ~(size_t)255;
        }
        int fd = shm_private_fd(path);
        if (fd < 0) return false;
        const bool sized = ftruncate(fd, (off_t)total) == 0;
        void* p = sized ? mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0) : MAP_FAILED;
        close(fd);
        if (p == MAP_FAILED) return false;
        if (HIP_NOTE_V(hipHostRegister(p, total, flags)) != hipSuccess) {
            munmap(p, total);
            return false;
        }
        base = p;
        for (size_t i = 0; i < n; ++i) *ptrs[i] = (float*)((char*)p + off[i]);
        return true;
    }

    void free() {
        if (!base) return;
        HIP_NOTE(hipHostUnregister(base));
        munmap(base, total);
        base = nullptr;
    }
};

// Arrays whose rows follow the position (GlmState's latents, indexer keys, gates and pooled keys): one file, each array
// starting on a 2 MB boundary, not registered at once. reserve(pos_end) registers each array's rows up to pos_end, in
// 2 MB steps: a context pins the rows its positions use, not all of its n_ctx rows. A GPU read of an unregistered page
// hangs the GPU, so the forward pass calls reserve() before its kernels run.
struct LazyRows {
    static constexpr size_t STEP = (size_t)2 << 20;
    struct Arr {
        float** ptr;          // the array's base (set by alloc)
        size_t row_bytes;     // one row: floats * 4
        size_t div;           // row of position p: p / div (pooled keys: one row per KP positions)
        size_t alloc_bytes;   // the array's bytes, rounded to STEP
        size_t reg = 0;       // bytes registered from its start
    };
    void* base = nullptr;
    size_t total = 0;
    std::vector<Arr> arr;
    std::vector<std::pair<void*, size_t>> regs;  // every registered piece (unregistered by free)

    // floats[i] per row, rows[i] rows, row i of position p is p / div[i]: arrays at ptrs[i]
    bool alloc(const char* path, const std::vector<size_t>& floats, const std::vector<size_t>& rows,
               const std::vector<size_t>& div, const std::vector<float**>& ptrs) {
        std::vector<size_t> off(ptrs.size());
        total = 0;
        for (size_t i = 0; i < ptrs.size(); ++i) {
            off[i] = total;
            total += (rows[i] * floats[i] * sizeof(float) + STEP - 1) / STEP * STEP;
        }
        int fd = shm_private_fd(path);
        if (fd < 0) return false;
        const bool sized = ftruncate(fd, (off_t)total) == 0;
        void* p = sized ? mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0) : MAP_FAILED;
        close(fd);
        if (p == MAP_FAILED) return false;
        base = p;
        arr.clear();
        for (size_t i = 0; i < ptrs.size(); ++i) {
            *ptrs[i] = (float*)((char*)p + off[i]);
            arr.push_back({ptrs[i], floats[i] * sizeof(float), div[i],
                           (rows[i] * floats[i] * sizeof(float) + STEP - 1) / STEP * STEP});
        }
        return true;
    }

    // Registers the rows position pos_end - 1 needs (every array), in 2 MB steps. False: a registration failed
    bool reserve(int pos_end) {
        if (pos_end <= 0) return true;
        for (Arr& a : arr) {
            const size_t rows = (size_t)(pos_end - 1) / a.div + 1;
            const size_t need = std::min(a.alloc_bytes, (rows * a.row_bytes + STEP - 1) / STEP * STEP);
            if (need <= a.reg) continue;
            char* p = (char*)*a.ptr + a.reg;
            if (HIP_NOTE_V(hipHostRegister(p, need - a.reg, hipExtHostRegisterCoarseGrained)) != hipSuccess) return false;
            regs.push_back({p, need - a.reg});
            a.reg = need;
        }
        return true;
    }

    void free() {
        if (!base) return;
        for (const auto& r : regs) HIP_NOTE(hipHostUnregister(r.first));
        regs.clear();
        munmap(base, total);
        base = nullptr;
        arr.clear();
    }
};

// Per-token activations
// Per-forward activations for up to B tokens (one micro-batch of a prefill; B = 1 row is used when
// generating). Each array holds B rows of the per-token size given in brackets.
struct Scratch {
    int B = 0;                // tokens per forward (rows)
    long long part_slots = 0; // attention partial-result slots part_ml / part_acc hold (attention_opts.part_slots)
    float* x = nullptr;       // residual stream [E]
    float* x_alt = nullptr;   // the other residual buffer: add_rmsnorm writes x + add here, then they swap
    float* xn = nullptr;      // normed input to the projections [E]
    float* qfull = nullptr;   // attn_q output, [Q | gate] per head [2 * HQ * HD]
    float* q = nullptr;       // Q after norm + RoPE [HQ * HD]
    float* k = nullptr;       // [HKV * HD]
    float* v = nullptr;       // [HKV * HD]
    float* attn = nullptr;    // gated attention output, input to attn_output [HQ * HD]
    float* proj = nullptr;    // attn_output / ssm_out / ffn_down output [E]
    float* ffg = nullptr;     // ffn_gate output [FF]
    float* ffu = nullptr;     // ffn_up output [FF]
    float* act = nullptr;     // SiLU(gate) * up, input to ffn_down [FF]
    float* logits = nullptr;  // [vocab], one row: only the last token's logits are computed
    // Gated DeltaNet
    float* qkv = nullptr;     // attn_qkv output [conv_dim]
    float* conv = nullptr;    // SiLU(conv1d(qkv)) = [q | k | v] [conv_dim]
    float* z = nullptr;       // attn_gate output [d_inner]
    float* alpha = nullptr;   // ssm_alpha output, then the decay gate [dt_rank]
    float* beta = nullptr;    // ssm_beta output, then sigmoid [dt_rank]
    float* lin = nullptr;     // delta-rule output, then gated-normed: input to ssm_out [d_inner]
    // Mixture of experts (the shared expert uses ffg / ffu / act / proj like a dense FFN)
    float* r_logits = nullptr;  // router logits [n_expert]
    int* ids = nullptr;         // selected experts [n_used]
    // QSA (qsa.h): the indexer's raw queries [rows][QSA_IH * QSA_IDIM] and keys [rows][QSA_IDIM], the block scores of
    // a group of rows (qsa_scores_cap floats), and per row its selected positions [4 * top + 4] and their count
    float* qsa_ixq = nullptr;
    float* qsa_ixk = nullptr;
    float* qsa_scores = nullptr;
    long long qsa_scores_cap = 0;
    int* qsa_sel = nullptr;
    int* qsa_nsel = nullptr;
    float* wts = nullptr;       // their renormalized weights [n_used]
    float* sg = nullptr;        // shared-expert gate [1]
    float* moe_g = nullptr;     // expert gate projections [n_used * n_ff_exp]
    float* moe_u = nullptr;     // expert up projections [n_used * n_ff_exp]
    float* moe_act = nullptr;   // SiLU(gate) * up per expert [n_used * n_ff_exp]
    float* moe_down = nullptr;  // expert down projections [n_used * n_embd]
    float* moe_gu = nullptr;    // Gemma-4: fused expert gate|up projections [n_used * 2 n_ff_exp]
    float* zx = nullptr;        // Nemotron-H: ssm_in's output [z d_inner | xBC conv_dim | dt n_head]
    float* lat = nullptr;       // Nemotron-3-Super: the experts' latent input [lat]
    float* lat2 = nullptr;      // their combined output [lat]
    float* latup = nullptr;     // ffn_latent_up's output [n_embd]
    float* sh_out = nullptr;    // shared expert output [n_embd]
    // MoE prefill grouping (gpu_moe_group): entries sorted by expert, and tiles of up to g_tile of them
    int g_tile = 0;
    int *g_tok = nullptr, *g_pair = nullptr, *g_ntiles = nullptr, *g_tile_e = nullptr, *g_tile_start = nullptr,
        *g_tile_n = nullptr;
    // Attention partial results, per (token, head, 256-position chunk) up to n_ctx (attention.h)
    float* part_ml = nullptr;
    float* part_acc = nullptr;
    // Hyper-connections (qwen4exp; n_hc streams of n_embd, HCD = n_hc * n_embd per token; empty otherwise)
    float* res = nullptr;     // the residual streams [HCD]
    float* res_alt = nullptr; // the other residual buffer: hc_norm's combine writes res + update here, then they swap
    float* hxn = nullptr;     // a mixer's normed streams [HCD], input to its down / inject projections
    float* hlo = nullptr;     // down projection [hc_rank]
    float* hlo_pad = nullptr; // SiLU(hlo / n_hc), zero-padded to hc_rank_pad: the up projection's input
    float* hgate = nullptr;   // up projection: the streams' gate logits [HCD]
    float* inj = nullptr;     // inject projection: the stream weights' logits [n_hc]
    // PLE (qwen4exp)
    float* ple_emb = nullptr;     // the gathered n-gram hash rows [n_embd]
    float* ple_key = nullptr;     // ple_key projection [HCD]
    float* ple_val = nullptr;     // ple_value projection [n_embd]
    float* ple_gated = nullptr;   // value * per-stream gate [HCD]
    float* ple_normed = nullptr;  // its grouped RMSNorm: the conv input [HCD]
    // Quantized copy of the current matmul input for the int8 kernels (qmatvec.h): B rows of up to the
    // largest per-token K, as one flattened vector of q8_max_k values
    float* q8mem = nullptr;
    qmatvec_q8 q8;
    int q8_max_k = 0;
    // The current matmul input rounded to 16 bits for the F16 / BF16 WMMA kernels (qmatvec_launch_batch_h):
    // q8_max_k values
    uint16_t* xh = nullptr;
    size_t xh_bytes = 0;
    // What the producer kernels write through (QwenModel::q8_for): q8 int8 only, q8h int8 and the 16-bit copy into xh,
    // qh the 16-bit copy only (the same buffers; consumers read the int8 forms through q8)
    qmatvec_q8 q8h, qh;

    ShmRegion mem;

    bool alloc(const inference_model* m, int n_ctx, int rows) {
        const int E = m->n_embd, HQ = m->n_head, HKV = m->n_head_kv, HD = m->head_dim, V = m->vocab_size;
        const int FF = std::max(m->n_ff, m->n_ff_shexp);  // dense FFN or the shared expert
        const int conv_dim = 2 * m->ssm_n_group * m->ssm_d_state + m->ssm_d_inner, DI = m->ssm_d_inner;
        const int NV = m->ssm_dt_rank, NE = m->n_expert, NU = m->n_expert_used, FE = m->n_ff_exp;
        const int HCD = m->n_hc * E, NHC = m->n_hc, R = m->hc_rank, PE = m->ple_table.data ? E : 0;
        const int RP = (R + 127) / 128 * 128;  // QwenModel::hc_up_pad
        const int PHCD = m->ple_table.data ? HCD : 0;
        const int GU = m->gemma4 ? 2 * FE : 0;  // Gemma-4's fused gate|up expert rows
        const int ZX = m->nemotron ? DI + conv_dim + NV : 0;  // Nemotron-H's ssm_in rows
        const int LT = m->moe_latent, LU = m->moe_latent > 0 ? E : 0;
        B = rows;
        part_slots = (long long)attention_part_slots(n_ctx, rows);
        // QSA's sparse partials take qsa_nch(top) slots per row (attention.cpp: T * sel_nch <= slots), more than
        // attention_part_slots' 8 per row once top is 2048 or more
        if (m->n_qsa_layers > 0) part_slots = std::max(part_slots, (long long)rows * qsa_nch(m->qsa_top));
        const size_t b = (size_t)rows;
        const int GLM = m->glm5 ? std::max({m->hc_mult * E, m->n_head * m->kda_head_dim, m->n_head * m->v_mla, m->q_lora,
                                            m->n_head * m->kv_lora})
                                : 0;  // GLM-5.3: its widest matvec inputs (the streams, KDA's d_inner, MLA's output)
        q8_max_k = (std::max({E, HQ * HD, DI, FF, NU * FE, HCD, GLM}) + 255) / 256 * 256 * rows;
        // QSA (qsa.h): the indexer's buffers; the block scores of at most 64 rows at a time (of n_ctx / 4 blocks each)
        const bool qsa = m->n_qsa_layers > 0;
        const size_t qsa_vcap = qsa ? (size_t)n_ctx / 4 + 2 : 0;
        const size_t qsa_n_ixq = qsa ? b * QSA_IH * QSA_IDIM : 1, qsa_n_ixk = qsa ? b * QSA_IDIM : 1;
        const size_t qsa_n_scores = qsa ? std::min<size_t>(b, 64) * qsa_vcap : 1;
        const size_t qsa_n_sel = qsa ? b * (size_t)(4 * m->qsa_top + 4) : 1, qsa_n_nsel = qsa ? b : 1;
        const size_t sizes[] = {b * E, b * E, b * E, b * 2 * HQ * HD, b * HQ * HD,
                                b * HKV * HD, b * HKV * HD, b * HQ * HD, b * E,
                                b * FF, b * FF, b * FF, (size_t)V,
                                b * conv_dim, b * conv_dim, b * DI, b * NV, b * NV, b * DI,
                                b * NE, b * NU, b * NU, b, b * NU * FE, b * NU * FE, b * NU * FE, b * NU * E, b * E,
                                b * NU, b * NU, 1, b * NU, b * NU, b * NU,
                                2 * (size_t)part_slots * HQ, (size_t)part_slots * HQ * HD,
                                b * HCD, b * HCD, b * HCD, b * R, b * RP, b * HCD, b * NHC,
                                b * PE, b * PHCD, b * PE, b * PHCD, b * PHCD, b * NU * GU, b * ZX,
                                b * LT, b * LT, b * LU, (qmatvec_q8_bytes(q8_max_k) + 3) / 4,
                                (size_t)q8_max_k / 2, qsa_n_ixq, qsa_n_ixk, qsa_n_scores, qsa_n_sel, qsa_n_nsel};
        float *qsa_sel_f = nullptr, *qsa_nsel_f = nullptr;  // (QSA int buffers: aliased below)
        float *xh_f = nullptr, *ids_f = nullptr, *gt = nullptr, *gp = nullptr, *gn = nullptr, *ge = nullptr, *gs = nullptr, *gc = nullptr;
        float** const ptrs[] = {&x, &x_alt, &xn, &qfull, &q, &k, &v, &attn, &proj, &ffg, &ffu, &act, &logits,
                                &qkv, &conv, &z, &alpha, &beta, &lin,
                                &r_logits, &ids_f, &wts, &sg, &moe_g, &moe_u, &moe_act, &moe_down, &sh_out,
                                &gt, &gp, &gn, &ge, &gs, &gc,
                                &part_ml, &part_acc,
                                &res, &res_alt, &hxn, &hlo, &hlo_pad, &hgate, &inj,
                                &ple_emb, &ple_key, &ple_val, &ple_gated, &ple_normed, &moe_gu, &zx,
                                &lat, &lat2, &latup, &q8mem, &xh_f, &qsa_ixq, &qsa_ixk, &qsa_scores, &qsa_sel_f,
                                &qsa_nsel_f};
        static_assert(sizeof(sizes) / sizeof(sizes[0]) == sizeof(ptrs) / sizeof(ptrs[0]), "scratch table");
        if (!mem.alloc("/dev/shm/qwen_scratch.bin", sizes, ptrs, sizeof(sizes) / sizeof(sizes[0]),
                       hipExtHostRegisterCoarseGrained))
            return false;
        ids = (int*)ids_f;
        qsa_sel = (int*)qsa_sel_f;
        qsa_nsel = (int*)qsa_nsel_f;
        qsa_scores_cap = (long long)(m->n_qsa_layers > 0 ? std::min<size_t>(b, 64) * ((size_t)n_ctx / 4 + 2) : 0);
        g_tok = (int*)gt;
        g_pair = (int*)gp;
        g_ntiles = (int*)gn;
        g_tile_e = (int*)ge;
        g_tile_start = (int*)gs;
        g_tile_n = (int*)gc;
        qmatvec_q8_bind(&q8, q8mem, q8_max_k);
        xh = (uint16_t*)xh_f;
        xh_bytes = (size_t)q8_max_k * 2;
        return true;
    }
};

// Recurrent state of the Gated DeltaNet layers, persisted across tokens like the KV cache: per linear
// layer a conv state [conv_dim][d_conv - 1] and a delta-rule state of dt_rank heads x d_state^2 floats (laid out
// by deltanet_state_index, deltanet.h). One sequence; zeroed when a sequence starts at pos 0. Only the
// GPU touches it (the kernels, and hipMemsetAsync for the reset), so it is registered coarse-grained.
//
// qwen4exp adds, per PLE layer, the PLE conv's input history [(ple_conv - 1) * ple_ngram][n_hc * n_embd], and once
// the last ple_ngram - 1 tokens of the sequence (ple_hist, int32, most recent last), which the CPU hashes the next
// tokens with: kept here so that checkpoints and store snapshots carry them.
struct RecurrentState {
    std::vector<float*> conv, ssm, ple;   // indexed by layer; nullptr where the layer has none
    int32_t* ple_hist = nullptr;
    ShmRegion mem;

    bool alloc(const inference_model* eng) {
        const int conv_dim = 2 * eng->ssm_n_group * eng->ssm_d_state + eng->ssm_d_inner;
        conv.assign(eng->n_layer, nullptr);
        ssm.assign(eng->n_layer, nullptr);
        ple.assign(eng->n_layer, nullptr);
        std::vector<size_t> sizes;
        std::vector<float**> ptrs;
        float* hist = nullptr;
        for (int l = 0; l < eng->n_layer; ++l) {
            if (eng->layers[l].ple) {
                sizes.push_back((size_t)(eng->ple_conv - 1) * eng->ple_ngram * eng->n_hc * eng->n_embd);
                ptrs.push_back(&ple[l]);
            }
            const LayerKind k = eng->layers[l].kind;
            if (k != LAYER_LINEAR_ATTN && k != LAYER_MAMBA2) continue;
            sizes.push_back((size_t)conv_dim * (eng->ssm_d_conv - 1));
            ptrs.push_back(&conv[l]);
            // DeltaNet: dt_rank heads of d_state x d_state; Mamba-2: d_inner rows of d_state
            sizes.push_back(k == LAYER_MAMBA2 ? (size_t)eng->ssm_d_inner * eng->ssm_d_state
                                              : (size_t)eng->ssm_dt_rank * eng->ssm_d_state * eng->ssm_d_state);
            ptrs.push_back(&ssm[l]);
        }
        if (eng->ple_table.data) {
            sizes.push_back((size_t)eng->ple_ngram - 1);
            ptrs.push_back(&hist);
        }
        if (sizes.empty()) return true;
        if (!mem.alloc("/dev/shm/qwen_recurrent_state.bin", sizes.data(), ptrs.data(), sizes.size(),
                       hipExtHostRegisterCoarseGrained))
            return false;
        ple_hist = (int32_t*)hist;
        return true;
    }

    hipError_t reset() {
        return mem.base ? HIP_NOTE_V(hipMemsetAsync(mem.base, 0, mem.total, 0)) : hipSuccess;
    }

    // Snapshots of the whole state (prefix reuse: the recurrent state cannot be rewound, so a sequence can only
    // restart from a position where it was saved). GPU-side copies, queued in order with the forward passes.
    std::vector<ShmRegion> ckpt;

    hipError_t save(int slot) {
        if (!mem.base) return hipSuccess;
        if (slot < 0) return hipErrorInvalidValue;
        if ((int)ckpt.size() <= slot) ckpt.resize((size_t)slot + 1);
        if (!ckpt[slot].base) {
            const size_t floats = mem.total / sizeof(float);
            float* p = nullptr;
            float** const pp[] = {&p};
            if (!ckpt[slot].alloc("/dev/shm/qwen_recurrent_ckpt.bin", &floats, pp, 1, hipExtHostRegisterCoarseGrained))
                return hipErrorOutOfMemory;
        }
        return hipMemcpyAsync(ckpt[slot].base, mem.base, mem.total, hipMemcpyDeviceToDevice, 0);
    }

    hipError_t restore(int slot) {
        if (!mem.base) return hipSuccess;
        if (slot < 0 || slot >= (int)ckpt.size() || !ckpt[slot].base) return hipErrorInvalidValue;
        return hipMemcpyAsync(mem.base, ckpt[slot].base, mem.total, hipMemcpyDeviceToDevice, 0);
    }

    void free() {
        for (ShmRegion& c : ckpt) c.free();
        ckpt.clear();
        mem.free();
    }
};

// Wall-time breakdown of the forward pass (QWEN_PROFILE=1; see qwen_model_profile_print). A token is one GPU
// queue with a single sync, so section times only exist when profiling: then each section ends with a
// hipDeviceSynchronize and lap(c) charges the time since the previous lap to c. Those extra syncs make a
// profiled token a little slower than an unprofiled one.
enum ProfCat { P_EMBED, P_ATTN, P_LIN, P_FFN, P_HEAD, P_COUNT };
static const char* const PROF_NAME[P_COUNT] = {
    "embedding row decode (CPU)",
    "attention: matvecs + norm/RoPE/attention kernels",
    "DeltaNet: matvecs + conv/delta-rule kernels",
    "FFN: residual + norms, gate/up/down matvecs, SwiGLU",
    "LM head matvec + logits out",
};
static const bool PROF_GPU[P_COUNT] = {false, true, true, true, true};

struct Profile {
    bool on = getenv("QWEN_PROFILE") != nullptr;
    double t[P_COUNT] = {};
    double bytes[P_COUNT] = {};   // weight bytes streamed by the GPU sections
    double last = 0.0;
    int tokens = 0;

    static double now() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    void start() { last = now(); }
    void lap(ProfCat c) {
        const double t1 = now();
        t[c] += t1 - last;
        last = t1;
    }
};

// GLM-5.3-Flash (glm5-next): its per-token buffers and its state, in one pinned /dev/shm region (coarse-grained, as
// the scratch: the GPU reads and writes it, the CPU only the embeddings and the indexer's ape). B rows a forward.
// State: per KDA layer its conv windows [3][d_inner][d_conv - 1] and delta-rule matrices [H][hd][hd]; per MLA
// layer the latents [n_ctx][kv_lora], the indexer's keys and pool gates [n_ctx][ix_dim] and its pooled keys
// [n_ctx / kpool][ix_dim]. One sequence.
struct GlmState {
    int B = 0, n_ctx = 0, np = 0, ld_sel = 0, sc_rows = 0;
    float *res = nullptr, *res_alt = nullptr, *mix = nullptr, *post = nullptr, *comb = nullptr, *blk = nullptr;
    float *kproj = nullptr, *kconv = nullptr, *fa = nullptr, *gf = nullptr, *beta = nullptr, *ga = nullptr,
          *g2 = nullptr, *lin = nullptr;
    float *qa = nullptr, *qr = nullptr, *q = nullptr, *qabs = nullptr, *kva = nullptr, *olat = nullptr, *o = nullptr,
          *iq = nullptr, *ikraw = nullptr, *iw = nullptr, *score = nullptr;
    int *sel = nullptr, *nsel = nullptr;
    int* hids = nullptr;  // [B][H]: h in every row, the "experts" of the per-head matvecs (k_b, v_b)
    float *mla_ml = nullptr, *mla_acc = nullptr;  // sparse MLA's split partial results for GLM_MLA_ROWS tokens
    static constexpr int GLM_MLA_ROWS = 64;
    std::vector<float*> conv, S, latent, ik, ig, pooled, ape;  // by layer (nullptr where none)
    ShmRegion mem;
    LazyRows rows_mem;  // latent, ik, ig, pooled: registered by reserve() as the positions reach them

    bool alloc(const inference_model* m, int ctx, int rows) {
        const int E = m->n_embd, HCE = m->hc_mult * E, H = m->n_head, HD = m->kda_head_dim, DI = H * HD;
        const int QL = m->q_lora, KL = m->kv_lora, KM = m->k_mla, VM = m->v_mla, IH = m->ix_heads, ID = m->ix_dim;
        const int KP = m->ix_kpool, NC = m->ssm_d_conv - 1;
        B = rows;
        n_ctx = ctx;
        np = ctx / KP + 1;
        ld_sel = (m->ix_topk / KP) * KP + KP;
        sc_rows = (int)std::max<long long>(1, std::min<long long>(rows, (64LL << 20) / 4 / np));  // the scores' rows
        const size_t b = (size_t)rows;
        std::vector<size_t> sz = {b * HCE, b * HCE, b * 24, b * 4, b * 16, b * E,
                                  3 * b * DI, 3 * b * DI, b * HD, b * DI, b * H, b * HD, b * DI, b * DI,
                                  b * QL, b * QL, b * H * KM, b * H * KL, b * KL, b * H * KL, b * H * VM,
                                  b * IH * ID, b * ID, b * IH, (size_t)sc_rows * np, b * ld_sel, b, b * H,
                                  glm_mla_part_floats(H, GLM_MLA_ROWS, 0), glm_mla_part_floats(H, GLM_MLA_ROWS, KL)};
        std::vector<float**> pt = {&res, &res_alt, &mix, &post, &comb, &blk, &kproj, &kconv, &fa, &gf, &beta,
                                   &ga, &g2, &lin, &qa, &qr, &q, &qabs, &kva, &olat, &o, &iq, &ikraw, &iw,
                                   &score, (float**)&sel, (float**)&nsel, (float**)&hids, &mla_ml, &mla_acc};
        const int L = m->n_layer;
        conv.assign(L, nullptr), S.assign(L, nullptr), latent.assign(L, nullptr), ik.assign(L, nullptr),
            ig.assign(L, nullptr), pooled.assign(L, nullptr), ape.assign(L, nullptr);
        // The rows that follow the position (latents, indexer keys, gates, pooled keys: one row per KP positions for
        // the pooled) are LazyRows: registered as the positions reach them. The rest is registered now.
        std::vector<size_t> lf, lr, ld;
        std::vector<float**> lp;
        auto lazy = [&](size_t floats, size_t n, size_t div, float** p) {
            lf.push_back(floats), lr.push_back(n), ld.push_back(div), lp.push_back(p);
        };
        for (int l = 0; l < L; ++l) {
            const LayerWeights& W = m->layers[l];
            if (W.kind == LAYER_KDA) {
                sz.push_back(3 * (size_t)DI * NC), pt.push_back(&conv[l]);
                sz.push_back((size_t)H * HD * HD), pt.push_back(&S[l]);
            } else if (W.kind == LAYER_MLA_DSA) {
                lazy(KL, (size_t)ctx, 1, &latent[l]);
                if (W.ix_full) {
                    lazy(ID, (size_t)ctx, 1, &ik[l]);
                    lazy(ID, (size_t)ctx, 1, &ig[l]);
                    lazy(ID, (size_t)np, KP, &pooled[l]);
                    sz.push_back((size_t)KP * ID), pt.push_back(&ape[l]);
                }
            }
        }
        if (!mem.alloc("/dev/shm/glm5_state.bin", sz.data(), (float** const*)pt.data(), sz.size(),
                       hipExtHostRegisterCoarseGrained))
            return false;
        if (!rows_mem.alloc("/dev/shm/glm5_state_rows.bin", lf, lr, ld, lp)) return false;
        for (size_t r = 0; r < b; ++r)
            for (int h = 0; h < H; ++h) hids[r * H + h] = h;
        for (int l = 0; l < L; ++l)  // the indexer's ape, decoded once
            if (ape[l])
                for (int j = 0; j < KP; ++j)
                    if (qt_to_float(m->layers[l].W_ix_ape.type, m->layers[l].W_ix_ape.row(j), ape[l] + (size_t)j * ID, ID) != 0)
                        return false;
        return true;
    }

    // A new sequence: the KDA states from zero (the caches are overwritten as positions come)
    hipError_t reset(const inference_model* m) {
        const int H = m->n_head, HD = m->kda_head_dim, DI = H * HD, NC = m->ssm_d_conv - 1;
        for (size_t l = 0; l < conv.size(); ++l)
            if (conv[l]) {
                hipError_t e = HIP_NOTE_V(hipMemsetAsync(conv[l], 0, sizeof(float) * 3 * DI * NC, 0));
                if (e == hipSuccess) e = HIP_NOTE_V(hipMemsetAsync(S[l], 0, sizeof(float) * H * HD * HD, 0));
                if (e != hipSuccess) return e;
            }
        return hipSuccess;
    }

    void free() {
        mem.free();
        rows_mem.free();
    }
};

struct QwenModel {
    inference_model* eng = nullptr;
    Profile prof;
    Scratch s;
    RecurrentState rs;
    GlmState glm;                               // GLM-5.3-Flash's buffers and state (glm5-next only)
    qwen_layer_cb layer_cb = nullptr;
    void* layer_cb_user = nullptr;
    // int8 matvec path: s.q8 holds the quantized form of q8_src[q8_k]; matvec() uses it when its input matches.
    // QWEN_MATVEC_FP32=1 keeps every matvec on the float kernels (A/B and debugging). Off as well when no matrix
    // of the model has int8 kernels (F16 / BF16 / F32 only): the producers then do not quantize for nothing.
    bool use_q8 = getenv("QWEN_MATVEC_FP32") == nullptr;
    const float* q8_src = nullptr;
    int q8_k = 0, q8_t = 0;
    // F16 / BF16 WMMA prefill: producers also write their output rounded to 16 bits into s.xh (of type h_type) when
    // the model has F16 / BF16 matrices; h_src[h_k] for h_t rows is what s.xh holds (NULL: nothing usable)
    bool use_h = false;
    int h_type = 0;
    const float* h_src = nullptr;
    int h_k = 0, h_t = 0;
    // Opt-in Q8_0 copy of a float LM head (qwen_model_set_lm_head_q8), built on the GPU when first enabled
    ShmRegion head_mem;
    int8_t* head_q = nullptr;
    uint16_t* head_d = nullptr;
    bool head_q8 = false;

    // The mixers' up projections (K = hc_rank) zero-padded to a multiple of 128 values, so they run on the int8 /
    // WMMA kernels (ROCmFP4: K % 64 / % 128; the release's rank is 320): one copy of all of them, built at init.
    // Padding blocks are all zero bytes, which decode to 0. Empty when the rank needs no padding or the type
    // has no int8 kernel (then the original weights run on the float path).
    ShmRegion hc_pad_mem;
    std::unordered_map<const HcMix*, QuantWeight> hc_up_pad;

    bool pad_hc_up() {
        std::vector<const HcMix*> mixes;
        for (const LayerWeights& L : eng->layers) mixes.push_back(&L.hc_attn), mixes.push_back(&L.hc_ffn);
        mixes.push_back(&eng->hc_head);
        return pad_hc_up(mixes, hc_pad_mem, "/dev/shm/qwen_hc_up_pad.bin");
    }

    bool pad_hc_up(const std::vector<const HcMix*>& mixes, ShmRegion& mem, const char* path) {
        const int R = eng->hc_rank, RP = (R + 127) / 128 * 128;
        const QuantWeight& U = mixes.back()->up;
        if (RP == R || (U.type != QT_Q4_0_ROCMFP4 && U.type != QT_Q4_0_ROCMFP4_FAST)) return true;
        const size_t prow = qt_row_size(U.type, RP), bytes = prow * U.N;
        size_t floats = (bytes * mixes.size() + 3) / 4;
        float* base = nullptr;
        float** const pp[] = {&base};
        if (!mem.alloc(path, &floats, pp, 1, hipHostRegisterReadOnly)) return false;
        char* p = (char*)base;
        for (const HcMix* M : mixes) {
            const QuantWeight& W = M->up;
            if (W.type != U.type || W.K != R || W.N != U.N) return false;
            for (int n = 0; n < W.N; ++n) {
                memcpy(p + (size_t)n * prow, W.row(n), W.row_bytes);
                memset(p + (size_t)n * prow + W.row_bytes, 0, prow - W.row_bytes);
            }
            QuantWeight P = W;
            P.K = RP;
            P.row_bytes = prow;
            P.data = p;
            hc_up_pad[M] = P;
            p += bytes;
        }
        return true;
    }

    ~QwenModel() {
        if (cur_seq != 0) seq_select(0);  // sequence 0's state and the scratch's own logits back into the model
        gemma_mem.free();
        mtp_free();
        hc_pad_mem.free();
        head_mem.free();
        seqs_logits_mem.free();
        rs.free();
        glm.free();
        s.mem.free();
        if (mpos_dev) HIP_NOTE(hipFree(mpos_dev));
        for (size_t j = 1; j < seqs.size(); ++j) {
            seqs[j].rs.free();
            seqs[j].logits_mem.free();
        }
        // the kernel modules are the process's, shared by every model: unloaded with the last one (freeing one
        // model of two left the other without kernels)
        if (counted && --g_live_models == 0) {
            gpu_ops_free();
            attention_free();
            deltanet_free();
            qmatvec_free();
        }
    }

    static int g_live_models;  // QwenModels initialized and not yet freed (they share the kernel modules)
    bool counted = false;

    // Sequences (inference_seq_*): each its own recurrent state, sliding-window ring mark and last logits; the
    // current one's live in rs / ring_hi / s.logits, the others in their slots (swapped on select, no copy). Slot 0
    // is the default sequence (its own data sits in the model until another one is selected).
    // The image overrides (qwen_model_set_mm) and the RoPE offset are per sequence too: a sequence with image rows
    // decodes at its own offset while another sequence decodes plain, in one batch.
    struct SeqSlot {
        RecurrentState rs;
        int ring_hi = 0;
        float* logits = nullptr;
        ShmRegion logits_mem;
        bool used = false;
        int mm_base = 0, mm_n = 0;
        const float* mm_emb = nullptr;         // (into mm_emb_v: the vector's buffer moves with a swap)
        const unsigned char* mm_use = nullptr;  // (into mm_use_v)
        std::vector<float> mm_emb_v;
        std::vector<unsigned char> mm_use_v;
        std::vector<int32_t> mm_at;
        std::vector<int32_t> mm_pos;
        int rope_delta = 0;
        int mm_span = 0;
    };
    std::vector<SeqSlot> seqs = std::vector<SeqSlot>(1);
    int cur_seq = 0;

    void seq_swap(SeqSlot& o) {
        std::swap(rs, o.rs);
        std::swap(ring_hi, o.ring_hi);
        std::swap(s.logits, o.logits);
        std::swap(mm_base, o.mm_base);
        std::swap(mm_n, o.mm_n);
        std::swap(mm_emb, o.mm_emb);
        std::swap(mm_use, o.mm_use);
        std::swap(mm_emb_v, o.mm_emb_v);
        std::swap(mm_use_v, o.mm_use_v);
        std::swap(mm_at, o.mm_at);
        std::swap(mm_pos, o.mm_pos);
        std::swap(rope_delta, o.rope_delta);
        std::swap(mm_span, o.mm_span);
    }

    int seq_new() {
        size_t j = 1;
        while (j < seqs.size() && seqs[j].used) ++j;
        if (j == seqs.size()) seqs.emplace_back();
        SeqSlot& n = seqs[j];
        const size_t V = (size_t)eng->vocab_size;
        float** const pp[] = {&n.logits};
        if (!n.rs.alloc(eng) || !n.logits_mem.alloc("/dev/shm/qwen_seq_logits.bin", &V, pp, 1)) {
            n.rs.free();
            n.logits_mem.free();
            qwen_set_error("sequence: out of memory");
            return -1;
        }
        n.ring_hi = 0;
        n.used = true;
        return (int)j;
    }

    bool seq_select(int j) {
        if (j < 0 || j >= (int)seqs.size() || (j > 0 && !seqs[j].used)) {
            qwen_set_error("no sequence %d", j);
            return false;
        }
        if (j == cur_seq) return true;
        seq_swap(seqs[cur_seq]);  // the current one back into its slot
        seq_swap(seqs[j]);        // and j's into the model
        cur_seq = j;
        return true;
    }

    bool seq_free(int j) {
        if (j <= 0 || j >= (int)seqs.size() || !seqs[j].used || j == cur_seq) {
            qwen_set_error("cannot free sequence %d", j);
            return false;
        }
        if (!sync()) return false;  // its state may be in use by queued work
        seqs[j].rs.free();
        seqs[j].logits_mem.free();
        seqs[j] = SeqSlot();
        return true;
    }

    bool init(inference_model* model) {
        eng = model;
        ++g_live_models;
        counted = true;
        // M-RoPE sections (Qwen3.5: rope.dimension_sections [11, 11, 10]): the frequency pairs of height and width
        {
            const char* arch = gguf_arch(eng->gguf);
            const std::string key = std::string(arch ? arch : "") + ".rope.dimension_sections";
            int32_t type = 0;
            const void* data = nullptr;
            size_t count = 0;
            if (gguf_kv_get_array(eng->gguf, key.c_str(), &type, &data, &count) == 0 && count >= 3 && data) {
                const int32_t* sec = static_cast<const int32_t*>(data);
                mh_end = 3 * sec[1];
                mw_end = 3 * sec[2];
            }
        }
        if (qmatvec_init("matvec_q.co") != 0 || gpu_ops_init("gpu_ops.co") != 0) {
            qwen_set_error("cannot load matvec_q.co / gpu_ops.co (run from build/co)");
            return false;
        }
        if (use_q8) {  // any 2-D / 3-D tensor of a type with int8 kernels (the per-layer embedding table is read on
                       // the CPU)
            bool any = false;
            for (int64_t i = 0; i < gguf_n_tensors(eng->gguf) && !any; ++i) {
                const int64_t* ne = gguf_tensor_ne(eng->gguf, i);
                any = gguf_tensor_dims(eng->gguf, i) >= 2 &&
                      strcmp(gguf_tensor_name(eng->gguf, i), "per_layer_token_embd.weight") != 0 &&
                      qmatvec_q8_supported(gguf_tensor_type(eng->gguf, i), (int)ne[0]);
            }
            use_q8 = any;
        }
        // Producers write the 16-bit copy only for models whose matrices are all float: with int8 matrices as well
        // (Qwen3.5-0.8B UD-Q8_K_XL: Q8_0 and F16) most producer outputs feed int8 matmuls, and writing the copy for
        // all of them cost more (-2% prefill) than rounding per F16 matmul
        if (!use_q8) {  // F16 / BF16 matrices that prefill runs (not the embeddings, read on the CPU, nor the LM head)
            int nf16 = 0, nbf16 = 0;
            for (int64_t i = 0; i < gguf_n_tensors(eng->gguf); ++i) {
                const char* nm = gguf_tensor_name(eng->gguf, i);
                const int ty = gguf_tensor_type(eng->gguf, i);
                if (gguf_tensor_dims(eng->gguf, i) < 2 || (ty != QT_F16 && ty != QT_BF16) ||
                    strcmp(nm, "token_embd.weight") == 0 || strcmp(nm, "output.weight") == 0 ||
                    strcmp(nm, "per_layer_token_embd.weight") == 0)
                    continue;
                ++(ty == QT_BF16 ? nbf16 : nf16);
            }
            use_h = nf16 + nbf16 > 0;
            h_type = nbf16 >= nf16 ? QT_BF16 : QT_F16;
        }
        bool has_linear = false;
        for (const LayerWeights& L : eng->layers) has_linear |= L.kind == LAYER_LINEAR_ATTN;
        if (has_linear) {
            if (eng->ssm_d_state != DELTANET_HEAD_SIZE) {
                qwen_set_error("ssm.state_size %d: the DeltaNet kernels are built for %d", eng->ssm_d_state,
                               DELTANET_HEAD_SIZE);
                return false;
            }
            if (deltanet_init("deltanet.co") != 0) {
                qwen_set_error("cannot load deltanet.co (run from build/co)");
                return false;
            }
        }
        if (eng->n_kv_layers > 0) {
            const int hd = eng->head_dim;
            if (hd != 64 && hd != 128 && hd != 256 && !(hd == 512 && eng->gemma4)) {
                qwen_set_error("head_dim %d / %d heads: the attention kernels are built for head_dim 64, 128 or 256 "
                               "(and 512 for Gemma-4)", hd, eng->n_head);
                return false;
            }
            if (attention_init("attention.co") != 0) {
                qwen_set_error("cannot load attention.co (run from build/co)");
                return false;
            }
        }
        // Prefill micro-batch: up to prefill_batch_tokens(eng) (2048 for MoE models, else 1024; set_prefill_batch).
        // Bigger batches give each MoE expert more tokens per tile (35B prefill 256 -> 1024 tokens was 845 ->
        // 1,132 tokens/s). Fewer if attention's partial buffers (at most ATTN_MAX_SPLITS slots per token,
        // whatever n_ctx) would exceed ~256 MB per 1024 tokens
        const int n_ctx = kv_cache_n_ctx(eng->kvc);
        const size_t part_per_token =  // ATTN_MAX_SPLITS slots
            attention_part_acc_floats_d(eng->n_head, ATTN_CHUNK * ATTN_MAX_SPLITS, 1, eng->head_dim) * sizeof(float);
        const int cap = prefill_batch_tokens(eng);
        const size_t fit = ((size_t)256 << 20) / 1024 * (size_t)cap / std::max<size_t>(1, part_per_token);
        const int rows = (int)std::max<size_t>(1, std::min<size_t>((size_t)cap, fit));
        if (!s.alloc(eng, n_ctx, rows)) {
            qwen_set_error("scratch allocation failed");
            return false;
        }
        s.q8h = s.q8;
        s.q8h.xh = s.xh;
        s.q8h.xh_bf16 = h_type == QT_BF16;
        memset(&s.qh, 0, sizeof s.qh);
        s.qh.max_k = s.q8_max_k;
        s.qh.xh = s.xh;
        s.qh.xh_bf16 = h_type == QT_BF16;
        if (!rs.alloc(eng)) {
            qwen_set_error("recurrent state allocation failed");
            return false;
        }
        if (eng->n_hc > 0 && !pad_hc_up()) {
            qwen_set_error("hyper-connection up projections: padded copy failed");
            return false;
        }
        if (eng->gemma4 && !gemma_setup()) return false;
        if (eng->n_qsa_layers > 0 && qsa_gpu_init("qsa.co") != 0) {
            qwen_set_error("cannot load qsa.co");
            return false;
        }
        if (eng->glm5) {
            if (glm5_gpu_init("glm5_gpu.co") != 0) {
                qwen_set_error("cannot load glm5_gpu.co");
                return false;
            }
            // INFERENCE_CPU_ONLY: the CPU pass keeps its own state (forward_glm5_cpu): nothing of the GPU's to allocate
            if (eng->cpu_only) {
                glm.n_ctx = n_ctx;
            } else if (!glm.alloc(eng, n_ctx, s.B)) {
                qwen_set_error("GLM-5.3 state allocation failed");
                return false;
            }
        }
        return true;
    }

    // The int8 buffer for a producer kernel to quantize its T rows of K values into, or NULL (float path).
    // K % 256 == 0: both formats. q8_0_rows: also rows of K % 32 == 0 (only Q8_0 is complete per row, which
    // is all the ROCmFP4 kernels read; qmatvec_q8_supported keeps K-quants to K % 256), for the producers that
    // handle them (swiglu, qmatvec_quantize). Prefill batches of models with F16 / BF16 matrices: also (or only)
    // the 16-bit copy, which the WMMA matmuls read (from 32 rows, QMATVEC_WMMA_MIN_T's default).
    const qmatvec_q8* q8_for(int K, int T, bool q8_0_rows = false) const {
        const bool fit = K % (q8_0_rows ? 32 : 256) == 0 && (long long)K * T <= s.q8_max_k;
        const bool i8 = use_q8 && fit, h = use_h && fit && (T >= 32 || inv);
        return i8 ? (h ? &s.q8h : &s.q8) : h ? &s.qh : nullptr;
    }

    // A producer kernel just wrote T rows of x[K], quantized into q (NULL: not quantized); the next matmuls
    // read it. Rows of K % 32 == 0 but not % 256 (Qwen2.5-0.5B's 896), which the producer kernels cannot quantize
    // (their 256-value blocks would span rows), are quantized here in a separate launch for the Q8_0-activation
    // kernels, which beats their float path by far (Qwen2.5-0.5B prefill 2,712 -> 14,442 tok/s)
    void mark(const float* x, int K, int T, const qmatvec_q8* q) {
        if (!q && K % 256 != 0) {
            const qmatvec_q8* q2 = q8_for(K, T, true);
            if (q2 && qmatvec_quantize(x, K * T, q2, 0) == hipSuccess) q = q2;
        }
        q8_src = q && q->qK ? x : nullptr;
        q8_k = K;
        q8_t = T;
        h_src = q && q->xh ? x : nullptr;
        h_k = K;
        h_t = T;
    }

    // T rows of x[K] were written by a kernel that cannot quantize its output: quantize them in a separate launch
    bool produced(const float* x, int K, int T) {
        const qmatvec_q8* q = q8_for(K, T, true);
        if (q && !check(qmatvec_quantize(x, K * T, q, 0), "quantize_q8")) return false;
        mark(x, K, T, q);
        return true;
    }

    // Y[t] = W X[t] for T rows on the GPU (X, Y in pinned memory, rows of W.K / W.N values). c: profile
    // section. Uses the int8 kernels when there is one for the type and s.q8 holds these rows; F16 / BF16 prefill
    // the WMMA kernels on the 16-bit copy in s.xh (written by x's producer, else rounded here: then s.xh no longer
    // holds h_src's); otherwise the float kernels.
    bool matvec(const QuantWeight& W, const float* x, float* y, int T, ProfCat c) {
        prof.bytes[c] += (double)W.row_bytes * W.N;
        const bool q8 = q8_src == x && q8_k == W.K && q8_t == T && qmatvec_q8_supported(W.type, W.K);
        hipError_t e = hipSuccess;
        if (q8 && T == 1 && !inv) e = qmatvec_launch_q8(W.type, W.data, W.row_bytes, &s.q8, y, W.N, W.K, 0);
        else if (q8) e = qmatvec_launch_q8_batch(W.type, W.data, W.row_bytes, &s.q8, y, W.N, W.N, W.K, T, 0);
        else if (qmatvec_half_supported(W.type, W.data, W.row_bytes, W.N, W.K, T) &&
                 (size_t)T * W.K * 2 <= s.xh_bytes) {
            if (h_src != x || h_k != W.K || h_t != T || h_type != W.type) {
                h_src = nullptr;
                e = qmatvec_round_half(W.type, x, s.xh, (long long)T * W.K, 0);
            }
            if (e == hipSuccess) e = qmatvec_launch_batch_hx(W.type, W.data, W.row_bytes, s.xh, y, W.N, W.K, T, 0);
        } else
            e = qmatvec_launch_batch(W.type, W.data, W.row_bytes, x, y, W.N, W.K, T, 0);
        if (e != hipSuccess) {
            qwen_set_error("qmatvec type %d %dx%d (T %d): %s", W.type, W.N, W.K, T, hipGetErrorString(e));
            return false;
        }
        return true;
    }

    // Two matrices on the same input x: one launch when generating (T = 1) on the int8 path and A, B share
    // the type and K; otherwise two matvecs. Each output row has the same arithmetic either way.
    bool matvec_pair(const QuantWeight& A, const QuantWeight& B, const float* x, float* ya, float* yb, int T,
                     ProfCat c) {
        if (T == 1 && !inv && q8_src == x && q8_k == A.K && q8_t == 1 && A.type == B.type && A.K == B.K &&
            A.row_bytes == B.row_bytes && qmatvec_q8_supported(A.type, A.K)) {
            prof.bytes[c] += (double)A.row_bytes * (A.N + B.N);
            return check(qmatvec_launch_q8_pair(A.type, A.data, A.N, ya, B.data, B.N, yb, A.row_bytes, &s.q8, A.K, 0),
                         "matvec pair");
        }
        if (T >= 2 && T <= 4 && !inv) return matvec_multi({{&A, ya}, {&B, yb}}, x, T, c);  // one launch where they match
        return matvec(A, x, ya, T, c) && matvec(B, x, yb, T, c);
    }

    // Several matrices on the same input x (DeltaNet's qkv / z / alpha / beta, attention's q / k / v): generating
    // (T = 1) on the int8 path, one launch per group of up to 4 with the same type and row size; otherwise one
    // matvec each. Every output row has the same arithmetic either way.
    struct MvOut { const QuantWeight* w; float* y; };
    bool matvec_multi(std::initializer_list<MvOut> list, const float* x, int T, ProfCat c) {
        std::vector<MvOut> todo(list);
        while (!todo.empty()) {
            const QuantWeight& A = *todo[0].w;
            if (inv || q8_src != x || q8_k != A.K || q8_t != T || !qmatvec_q8_few_supported(A.type, A.K, T)) {
                if (!matvec(A, x, todo[0].y, T, c)) return false;
                todo.erase(todo.begin());
                continue;
            }
            const void* Ws[4];
            int Ns[4];
            float* ys[4];
            int n = 0;
            for (size_t i = 0; i < todo.size() && n < 4;) {
                const QuantWeight& B = *todo[i].w;
                if (B.type == A.type && B.K == A.K && B.row_bytes == A.row_bytes) {
                    Ws[n] = B.data, Ns[n] = B.N, ys[n] = todo[i].y, ++n;
                    prof.bytes[c] += (double)B.row_bytes * B.N;
                    todo.erase(todo.begin() + (long)i);
                } else {
                    ++i;
                }
            }
            if (!check(qmatvec_launch_q8_multi_t(A.type, n, Ws, Ns, ys, A.row_bytes, &s.q8, A.K, T, 0), "matvec group"))
                return false;
        }
        return true;
    }

    bool check(hipError_t e, const char* what) {
        if (e != hipSuccess) qwen_set_error("%s: %s", what, hipGetErrorString(e));
        return e == hipSuccess;
    }

    bool sync() { return check(hipDeviceSynchronize(), "hipDeviceSynchronize"); }

    // End of a profiled section: only when profiling, sync so the GPU time lands in this section
    bool section(ProfCat c) {
        if (prof.on && !sync()) return false;
        prof.lap(c);
        return true;
    }

    // Gated full attention for T tokens at positions pos0 .., from the normed input s.xn; output in s.proj.
    // q/k norm, RoPE, the KV cache write, causal attention and the output gate are GPU kernels (attention.hip).
    bool full_attention(const LayerWeights& L, int pos0, int T) {
        const int HQ = eng->n_head, HKV = eng->n_head_kv, DQ = HQ * eng->head_dim;
        if (L.qsa) {  // QSA (qsa.h): the indexer's two projections join the batch (a batch's rows: one token each)
            if (!matvec_multi({{&L.Wq, s.qfull}, {&L.Wk, s.k}, {&L.Wv, s.v}, {&L.W_qsa_q, s.qsa_ixq},
                               {&L.W_qsa_k, s.qsa_ixk}},
                              s.xn, T, P_ATTN))
                return false;
        } else if (!matvec_multi({{&L.Wq, s.qfull}, {&L.Wk, s.k}, {&L.Wv, s.v}}, s.xn, T, P_ATTN)) {
            return false;
        }
        if (!attention_rows(L, pos0, T, DQ, [&](size_t r, int pos, int Tr, const qmatvec_q8* q8) {
                inference_kv_cache_t* kvc = kvc_cur ? kvc_cur : eng->kvc;
                __half* K = kv_cache_k_row(kvc, L.kv_slot, 0);
                __half* V = kv_cache_v_row(kvc, L.kv_slot, 0);
                if (!K || !V) { qwen_set_error("no KV cache for KV layer %d", L.kv_slot); return false; }
                attention_opts o = {};
                o.part_slots = s.part_slots;
                o.mpos = mpos_active && !bat ? mpos_dev : nullptr;  // (a batch's rows are one token each: no per-row positions)
                o.rope_delta = rope_delta;
                o.mh_end = mh_end;
                o.mw_end = mw_end;
                o.head_dim = eng->head_dim;
                o.gated = eng->attn_gated ? 1 : 0;
                o.kv_stride = kv_cache_row_halves(kvc);
                o.kv_quant = kv_cache_type(kvc);
                o.no_qk_norm = !L.q_norm;  // Qwen2, Llama: none (Qwen2: biases instead)
                o.bq = L.bq, o.bk = L.bk, o.bv = L.bv;
                o.rope_norm = L.rope_norm ? 1 : 0;
                o.freq_factors = L.rope_ff;
                if (kv_cache_reserve(kvc, pos + Tr) != 0) {
                    qwen_set_error("KV cache: registering the blocks failed");
                    return false;
                }
                if (L.qsa) {  // QSA (qsa.h): the indexer's keys, pools and queries, and the rows' selected positions
                    qsa_index_args ia = {};
                    // the projections above took all rows at once: row r's indexer inputs are row r of them (r is the
                    // batch row, or 0 for a prefill chunk, whose rows are one sequence's tokens)
                    ia.ixk = s.qsa_ixk + r * L.W_qsa_k.N;
                    ia.ixq = s.qsa_ixq + r * L.W_qsa_q.N;
                    ia.qnorm = L.qsa_qnorm;
                    ia.knorm = L.qsa_knorm;
                    ia.I0 = kv_cache_idx_i0(kvc, L.qsa_slot);
                    ia.P0 = kv_cache_idx_p0(kvc, L.qsa_slot);
                    ia.bstride = kv_cache_block_stride(kvc);
                    ia.shift = kv_cache_block_shift(kvc);
                    ia.B = kv_cache_block_tokens(kvc);
                    ia.pos0 = pos;
                    ia.T = Tr;
                    ia.n_rot = eng->n_rot;
                    ia.K = eng->qsa_top;
                    ia.base = eng->rope_freq_base;
                    ia.eps = (float)eng->eps;
                    ia.scores = s.qsa_scores;
                    ia.scores_cap = s.qsa_scores_cap;
                    ia.sel = s.qsa_sel;
                    ia.sel_stride = 4 * eng->qsa_top + 4;
                    ia.nsel = s.qsa_nsel;
                    if (!check(qsa_index(&ia, 0), "QSA indexer")) return false;
                    // QWEN_DUMP_QSA_SEL=1: each QSA layer's selected positions (s.qsa_sel, [rows][sel_stride] int32) and
                    // counts (s.qsa_nsel, [rows]) to $QWEN_DUMP_DIR (default .) as qsa_sel_<layer>.i32 and
                    // qsa_nsel_<layer>.i32, against the fork's indexer_top_k. A long prompt is prefilled in chunks, so
                    // each call's rows go to their own positions (pos), and a later prefill rewrites the same values
                    static const bool seldump = getenv("QWEN_DUMP_QSA_SEL") != nullptr;
                    if (seldump) {
                        if (!sync()) return false;
                        const std::string tag = std::string(getenv("QWEN_DUMP_DIR") ? getenv("QWEN_DUMP_DIR") : ".") + "/";
                        const std::string li = std::to_string((int)(&L - eng->layers.data()));
                        auto put = [](const std::string& path, const void* data, size_t bytes, long long at) {
                            FILE* f = fopen(path.c_str(), "r+b");
                            if (!f) f = fopen(path.c_str(), "wb");
                            if (!f) return;
                            fseek(f, at, SEEK_SET);
                            fwrite(data, 1, bytes, f);
                            fclose(f);
                        };
                        put(tag + "qsa_sel_" + li + ".i32", s.qsa_sel, (size_t)Tr * ia.sel_stride * sizeof(int),
                            (long long)pos * ia.sel_stride * sizeof(int));
                        put(tag + "qsa_nsel_" + li + ".i32", s.qsa_nsel, (size_t)Tr * sizeof(int),
                            (long long)pos * sizeof(int));
                    }
                    o.sel = s.qsa_sel;
                    o.nsel = s.qsa_nsel;
                    o.sel_stride = ia.sel_stride;
                    o.sel_nch = qsa_nch(eng->qsa_top);
                }
                return check(attention_forward_opts(s.qfull + r * L.Wq.N, s.k + r * L.Wk.N, s.v + r * L.Wv.N, L.q_norm,
                                                    L.k_norm, K, V, kv_cache_block_shift(kvc),
                                                    kv_cache_block_stride(kvc), HQ, HKV, eng->n_rot, pos, Tr,
                                                    eng->rope_freq_base, (float)eng->eps, s.q, s.part_ml, s.part_acc,
                                                    s.attn + r * DQ, &o, q8, 0),
                             "attention kernels");
            }))
            return false;
        // QWEN_DUMP_QSA_LAYER=<layer>: once, on the first prefill (pos0 0) of that layer, write the rotated query s.q
        // [T][HQ][HD] and the rotated keys of the cache [T][HKV][HD] as raw floats to $QWEN_DUMP_DIR (default .) as
        // qsa_q.f32 and qsa_k.f32 (debugging against the fork's Qcur-N and Kcur-N ROPE tensors)
        static const char* qdump = getenv("QWEN_DUMP_QSA_LAYER");
        static bool qdumped = false;
        if (qdump && !qdumped && pos0 == 0 && atoi(qdump) == (int)(&L - eng->layers.data())) {
            qdumped = true;
            if (!sync()) return false;
            inference_kv_cache_t* dkvc = kvc_cur ? kvc_cur : eng->kvc;
            const int dk = HKV * eng->head_dim;
            std::vector<float> kf((size_t)T * dk, 0.0f);
            if (kv_cache_row_halves(dkvc) != kv_cache_d_kv(dkvc)) {
                fprintf(stderr, "QWEN_DUMP_QSA_LAYER: the KV cache rows are not F16; keys not written\n");
            } else {
                for (int p = 0; p < T; ++p) {
                    const __half* row = kv_cache_k_row_const(dkvc, L.kv_slot, p);
                    if (!row) break;
                    for (int i = 0; i < dk; ++i) kf[(size_t)p * dk + i] = __half2float(row[i]);
                }
            }
            const char* dir = getenv("QWEN_DUMP_DIR") ? getenv("QWEN_DUMP_DIR") : ".";
            if (FILE* f = fopen((std::string(dir) + "/qsa_q.f32").c_str(), "wb")) {
                fwrite(s.q, sizeof(float), (size_t)T * DQ, f);
                fclose(f);
            }
            if (FILE* f = fopen((std::string(dir) + "/qsa_k.f32").c_str(), "wb")) {
                fwrite(kf.data(), sizeof(float), kf.size(), f);
                fclose(f);
            }
            fprintf(stderr, "QWEN_DUMP_QSA_LAYER: %d rows written to %s\n", T, dir);
        }
        return matvec(L.Wo, s.attn, s.proj, T, P_ATTN);
    }

    // The attention kernels (launch(row, pos, T, q8)) on T rows at pos0 .. (launch(0, pos0, T, ...)), or for a batch
    // of sequences (bat) row by row, each with its sequence selected (launch(r, bat[r].pos, 1, NULL)); the output
    // s.attn [T][DQ] marked (quantized) for the output projection
    template <class F> bool attention_rows(const LayerWeights& L, int pos0, int T, int DQ, F launch) {
        (void)L;
        const qmatvec_q8* q8 = bat ? nullptr : q8_for(DQ, T);
        if (!bat) {
            if (!launch((size_t)0, pos0, T, q8)) return false;
            mark(s.attn, DQ, T, q8);
            return true;
        }
        for (int r = 0; r < T; ++r) {
            use_seq(r);
            if (!launch((size_t)r, bat[r].pos, 1, nullptr)) return false;
        }
        return produced(s.attn, DQ, T);
    }

    // Gated DeltaNet token mixer for T tokens, from s.xn; output in s.proj. Updates the layer's conv and
    // delta-rule state. Follows llama.cpp's qwen35 build_layer_attn_linear (deltanet.hip).
    bool linear_attention(int l, const LayerWeights& L, int T) {
        const int NG = eng->ssm_n_group, NV = eng->ssm_dt_rank;
        const float eps = (float)eng->eps;
        if (!matvec_multi({{&L.W_qkv, s.qkv}, {&L.W_z, s.z}, {&L.W_alpha, s.alpha}, {&L.W_beta, s.beta}}, s.xn, T,
                          P_LIN))
            return false;
        // QWEN_DUMP_DLN=<layer>: on that layer's first call (the prefill), write its qkv and z, then the delta rule's output
        // before the output projection (dln_final), as raw floats [T][N] to $QWEN_DUMP_DIR
        static const char* ldump = getenv("QWEN_DUMP_DLN");
        static bool ldumped = false;
        const bool ldo = ldump && !ldumped && atoi(ldump) == l;
        auto dln_write = [&](const char* file, const float* p, size_t n) {
            if (!sync()) return false;
            const char* dir = getenv("QWEN_DUMP_DIR") ? getenv("QWEN_DUMP_DIR") : ".";
            if (FILE* f = fopen((std::string(dir) + "/" + file).c_str(), "wb")) {
                fwrite(p, sizeof(float), n, f);
                fclose(f);
            }
            return true;
        };
        if (ldo && !(dln_write("dln_qkv.f32", s.qkv, (size_t)T * L.W_qkv.N) &&
                     dln_write("dln_z.f32", s.z, (size_t)T * L.W_z.N)))
            return false;
        if (ldo && !dln_write("dln_xn.f32", s.xn, (size_t)T * eng->n_embd)) return false;  // the block's input (float)
        if (ldo) {  // the int8 form of that input, as the matvecs read it (its producer quantizes it)
            const qmatvec_q8* xq = q8_for(eng->n_embd, T);
            if (q8_src == s.xn && xq && xq->q0 && xq->d0) {
                if (!sync()) return false;
                const char* dir = getenv("QWEN_DUMP_DIR") ? getenv("QWEN_DUMP_DIR") : ".";
                if (FILE* f = fopen((std::string(dir) + "/dln_xn_q0.i8").c_str(), "wb")) {
                    fwrite(xq->q0, 1, (size_t)T * eng->n_embd, f);
                    fclose(f);
                }
                if (FILE* f = fopen((std::string(dir) + "/dln_xn_d0.f32").c_str(), "wb")) {
                    fwrite(xq->d0, sizeof(float), (size_t)T * eng->n_embd / 32, f);
                    fclose(f);
                }
            } else {
                fprintf(stderr, "QWEN_DUMP_DLN: the block input has no int8 form here\n");
            }
        }
        // conv1d + SiLU + q/k L2 norm + gates, then the delta rule + gated norm; alpha/beta become
        // g / sigmoid(beta) in place
        // a verify pass (spec_mid) also keeps the states after its first T - 1 tokens in rs_mid
        const deltanet_mid_states mc = mids(&RecurrentState::conv, l, T), ms = mids(&RecurrentState::ssm, l, T);
        // a batch of sequences (bat): each row on its own sequence's state, as that sequence's one token
        const size_t CD = (size_t)L.W_qkv.N, DI = (size_t)eng->ssm_d_inner;
        for (int r = 0; r < (bat ? T : 1); ++r) {
            if (bat) use_seq(r);
            const int Tr = bat ? 1 : T;
            float *conv = s.conv + r * CD, *g = s.alpha + (size_t)r * NV, *b = s.beta + (size_t)r * NV;
            if (!check(deltanet_pre(s.qkv + r * CD, rs.conv[l], L.ssm_conv1d, eng->ssm_d_conv, conv, NG, NV, g, b,
                                    L.ssm_dt, L.ssm_a, g, b, eps, Tr, spec_mid ? &mc : nullptr, 0),
                       "deltanet_pre") ||
                !check(deltanet_rule(rs.ssm[l], conv, g, b, s.z + r * DI, L.ssm_norm, s.lin + r * DI, NG, NV, eps, Tr,
                                     eng->gdn_sigmoid_gate ? 1 : 0, bat ? nullptr : q8_for(DI, T),
                                     spec_mid ? &ms : nullptr, 0),
                       "deltanet_rule"))
                return false;
        }
        if (bat) { if (!produced(s.lin, (int)DI, T)) return false; }
        else mark(s.lin, (int)DI, T, q8_for((int)DI, T));
        if (ldo && !dln_write("dln_final.f32", s.lin, (size_t)T * L.W_ssm_out.K)) return false;
        if (ldo) {  // the int8 form ssm_out's matvec reads: Q8_0 values, and the FP16-rounded scales per 32 values
            const qmatvec_q8* lq = q8_for((int)DI, T);
            if (lq && lq->q0 && lq->d0) {
                if (!sync()) return false;
                const char* dir = getenv("QWEN_DUMP_DIR") ? getenv("QWEN_DUMP_DIR") : ".";
                if (FILE* f = fopen((std::string(dir) + "/dln_q0.i8").c_str(), "wb")) {
                    fwrite(lq->q0, 1, (size_t)T * (size_t)DI, f);
                    fclose(f);
                }
                if (FILE* f = fopen((std::string(dir) + "/dln_d0.f32").c_str(), "wb")) {
                    fwrite(lq->d0, sizeof(float), (size_t)T * (size_t)DI / 32, f);
                    fclose(f);
                }
            }
        }
        if (ldo) ldumped = true;
        return matvec(L.W_ssm_out, s.lin, s.proj, T, P_LIN);
    }

    // Expert matvecs for T tokens with the experts in s.ids (n_used per token): int8 when s.q8 holds the input
    // rows (T of them, or T * n_used with x_per_slot), else float. W stacks all experts' N rows. With `grouped`
    // (a prefill batch after gpu_moe_group), the expert-tiled matmul: each expert's weights are decoded once
    // per tile of up to s.g_tile of its (token, slot) entries instead of once per entry.
    bool matvec_id(const QuantWeight& W, const float* x, int x_per_slot, float* y, int N, int T, bool grouped,
                   ProfCat c) {
        const int NU = eng->n_expert_used, K = W.K;
        prof.bytes[c] += (double)W.row_bytes * N * NU;
        const int rows_in = x_per_slot ? T * NU : T;
        const bool q8 = q8_src == x && q8_k == K && q8_t == rows_in && qmatvec_q8_supported(W.type, K);
        hipError_t e;
        if (q8 && grouped && qmatvec_q8_id_batch_supported(W.type, K))
            e = qmatvec_launch_q8_id_batch(W.type, W.data, W.row_bytes, &s.q8, y, N, K,
                                           gpu_moe_max_tiles(T, NU, eng->n_expert, s.g_tile), s.g_tile, s.g_ntiles,
                                           s.g_tile_e, s.g_tile_start, s.g_tile_n, x_per_slot ? s.g_pair : s.g_tok,
                                           s.g_pair, 0);
        else if (q8)
            e = qmatvec_launch_q8_id(W.type, W.data, W.row_bytes, s.ids, NU, x_per_slot, &s.q8, y, N, K, T, 0);
        else if (grouped && qmatvec_id_batch_f_supported(W.type))
            e = qmatvec_launch_id_batch_f(W.type, W.data, W.row_bytes, x, y, N, K,
                                          gpu_moe_max_tiles(T, NU, eng->n_expert, s.g_tile), s.g_tile, s.g_ntiles,
                                          s.g_tile_e, s.g_tile_start, s.g_tile_n, x_per_slot ? s.g_pair : s.g_tok,
                                          s.g_pair, 0);
        else
            e = qmatvec_launch_id(W.type, W.data, W.row_bytes, s.ids, NU, x_per_slot, x, y, N, K, T, 0);
        if (e != hipSuccess) {
            qwen_set_error("expert matvec type %d %dx%d (T %d): %s", W.type, N, K, T, hipGetErrorString(e));
            return false;
        }
        return true;
    }

    // The experts' gate and up projections (same input): one launch when generating on the int8 path
    bool matvec_id_gate_up(const QuantWeight& G, const QuantWeight& U, const float* x, float* yg, float* yu, int N,
                           int T, bool grouped, ProfCat c) {
        if (!grouped && q8_src == x && q8_k == G.K && q8_t == T && G.type == U.type && G.K == U.K &&
            G.row_bytes == U.row_bytes && qmatvec_q8_supported(G.type, G.K)) {
            const int NU = eng->n_expert_used;
            prof.bytes[c] += 2.0 * G.row_bytes * N * NU;
            return check(qmatvec_launch_q8_id_pair(G.type, G.data, U.data, G.row_bytes, s.ids, NU, 0, &s.q8, yg, yu, N,
                                                   G.K, T, 0),
                         "expert gate/up matvec");
        }
        return matvec_id(G, x, 0, yg, N, T, grouped, c) && matvec_id(U, x, 0, yu, N, T, grouped, c);
    }

    // Mixture-of-experts FFN (qwen35moe; llama.cpp build_moe_ffn + the gated shared expert), all on the GPU:
    // router logits -> softmax / top-k / renormalized weights + shared gate (moe_router) -> the selected experts'
    // gate/up, SwiGLU, down (expert-indexed matvecs reading s.ids) -> weighted sum + gated shared expert
    // (moe_combine). The residual adds and norms around it are the same as the dense FFN's.
    bool moe_ffn(const LayerWeights& L, const float* next_norm, int T) {
        const int E = eng->n_embd;
        const float eps = (float)eng->eps;
        const qmatvec_q8* qe = q8_for(E, T);
        if (!check(gpu_add_rmsnorm(s.x, s.proj, s.x_alt, L.ffn_norm, s.xn, E, T, eps, qe, 0), "add_rmsnorm"))
            return false;
        std::swap(s.x, s.x_alt);
        mark(s.xn, E, T, qe);
        if (!moe_core(L, T) || !check(gpu_add_rmsnorm(s.x, s.proj, s.x_alt, next_norm, s.xn, E, T, eps, qe, 0),
                                      "add_rmsnorm"))
            return false;
        std::swap(s.x, s.x_alt);
        mark(s.xn, E, T, qe);
        return true;
    }

    // Whether the shared expert can ride along as one more slot of the experts' int8 launches (one token): the
    // same width, type and row size as the experts, and s.xn quantized
    bool shared_as_slot(const LayerWeights& L) const {
        const int E = eng->n_embd, FE = eng->n_ff_exp;
        return L.shexp && s.B >= 2 && eng->n_ff_shexp == FE && q8_src == s.xn && q8_k == E && q8_t == 1 &&
               L.W_gate.type == L.We_gate.type && L.W_up.type == L.We_up.type && L.We_gate.type == L.We_up.type &&
               L.W_down.type == L.We_down.type && L.W_gate.row_bytes == L.We_gate.row_bytes &&
               L.W_down.row_bytes == L.We_down.row_bytes && qmatvec_q8_supported(L.We_gate.type, E) &&
               qmatvec_q8_supported(L.We_down.type, FE);
    }

    // moe_core for one token with the shared expert as slot NU of the experts' launches (ids[NU] = -1 from the
    // router): gate/up, SwiGLU and down of the experts and the shared expert in 3 launches instead of 6. The
    // arithmetic per row is the same, and moe_combine adds the shared output last as before, so the results are
    // the same bit for bit.
    bool moe_core_one(const LayerWeights& L) {
        const int E = eng->n_embd, NE = eng->n_expert, NU = eng->n_expert_used, FE = eng->n_ff_exp, NS = NU + 1;
        prof.bytes[P_FFN] += 2.0 * L.We_gate.row_bytes * FE * NS + (double)L.We_down.row_bytes * E * NS;
        if (!matvec(L.W_router, s.xn, s.r_logits, 1, P_FFN) ||
            !check(gpu_moe_router(s.r_logits, s.xn, L.shexp_gate, s.ids, s.wts, s.sg, NE, NU, E, 1, 0, NS),
                   "moe_router") ||
            !check(qmatvec_launch_q8_id_x(L.We_gate.type, L.We_gate.data, L.We_up.data, L.W_gate.data, L.W_up.data,
                                          L.We_gate.row_bytes, s.ids, NS, 0, &s.q8, s.moe_g, s.moe_u, FE, E, 1, 0),
                   "expert gate/up matvec"))
            return false;
        const qmatvec_q8* qx = q8_for(FE, NS, true);
        if (!check(gpu_swiglu(s.moe_g, s.moe_u, s.moe_act, NS * FE, qx, 0), "swiglu (experts)")) return false;
        mark(s.moe_act, FE, NS, qx);
        if (!qx) {
            qwen_set_error("moe_core_one: no int8 buffer for the expert inputs");
            return false;
        }
        return check(qmatvec_launch_q8_id_x(L.We_down.type, L.We_down.data, nullptr, L.W_down.data, nullptr,
                                            L.We_down.row_bytes, s.ids, NS, 1, &s.q8, s.moe_down, nullptr, E, FE, 1, 0),
                     "expert down matvec") &&
               check(gpu_moe_combine(s.moe_down, s.wts, s.moe_down + (size_t)NU * E, s.sg, s.proj, NU, E, 1, 0),
                     "moe_combine");
    }

    // The MoE FFN itself, from s.xn (marked) to s.proj
    bool moe_core(const LayerWeights& L, int T) {
        const int E = eng->n_embd, NE = eng->n_expert, NU = eng->n_expert_used, FE = eng->n_ff_exp;
        const int FS = eng->n_ff_shexp;
        if (T == 1 && !inv && shared_as_slot(L)) return moe_core_one(L);
        // A prefill batch groups its (token, slot) entries by expert for the expert-tiled matmuls. A few tokens
        // (a speculative verify pass) take the per-token kernels, which give exactly what decoding them one at a
        // time gives
        const bool grouped = T >= 8 || inv;
        if (grouped)  // the largest tile all three expert matrices' kernels take
            s.g_tile = std::min({qmatvec_id_batch_tile(L.We_gate.type, FE, E),
                                 qmatvec_id_batch_tile(L.We_up.type, FE, E),
                                 qmatvec_id_batch_tile(L.We_down.type, E, FE)});
        if (!matvec(L.W_router, s.xn, s.r_logits, T, P_FFN) ||
            !check(gpu_moe_router(s.r_logits, s.xn, L.shexp_gate, s.ids, s.wts, s.sg, NE, NU, E, T, 0, 0),
                   "moe_router") ||
            (grouped && !check(gpu_moe_group(s.ids, T, NU, NE, s.g_tile, s.g_tok, s.g_pair, s.g_ntiles,
                                             s.g_tile_e, s.g_tile_start, s.g_tile_n, 0), "moe_group")) ||
            !matvec_id_gate_up(L.We_gate, L.We_up, s.xn, s.moe_g, s.moe_u, FE, T, grouped, P_FFN) ||
            (L.shexp && !matvec_pair(L.W_gate, L.W_up, s.xn, s.ffg, s.ffu, T, P_FFN)))
            return false;
        // QWEN_DUMP_MOE_LAYER=<layer>: once (the first call of that layer: the prefill), the router logits [T][NE] as raw
        // floats to $QWEN_DUMP_DIR/moe_logits.f32 (debugging against the fork's ffn_moe_logits-N)
        static const char* mdump = getenv("QWEN_DUMP_MOE_LAYER");
        static bool moe_dumped = false;
        if (mdump && !moe_dumped && atoi(mdump) == (int)(&L - eng->layers.data())) {
            moe_dumped = true;
            if (!sync()) return false;
            const char* dir = getenv("QWEN_DUMP_DIR") ? getenv("QWEN_DUMP_DIR") : ".";
            if (FILE* f = fopen((std::string(dir) + "/moe_logits.f32").c_str(), "wb")) {
                fwrite(s.r_logits, sizeof(float), (size_t)T * NE, f);
                fclose(f);
            }
            if (FILE* f = fopen((std::string(dir) + "/moe_xn.f32").c_str(), "wb")) {  // the router's input (float)
                fwrite(s.xn, sizeof(float), (size_t)T * E, f);
                fclose(f);
            }
            fprintf(stderr, "QWEN_DUMP_MOE_LAYER: %d rows of %d router logits written to %s\n", T, NE, dir);
        }

        const qmatvec_q8* qx = q8_for(FE, T * NU, true);
        if (!check(gpu_swiglu(s.moe_g, s.moe_u, s.moe_act, T * NU * FE, qx, 0), "swiglu (experts)")) return false;
        mark(s.moe_act, FE, T * NU, qx);
        if (!matvec_id(L.We_down, s.moe_act, 1, s.moe_down, E, T, grouped, P_FFN)) return false;
        if (!L.shexp)  // qwen3moe: the routed experts only
            return check(gpu_moe_combine(s.moe_down, s.wts, nullptr, nullptr, s.proj, NU, E, T, 0), "moe_combine");

        const qmatvec_q8* qs = q8_for(FS, T, true);
        if (!check(gpu_swiglu(s.ffg, s.ffu, s.act, T * FS, qs, 0), "swiglu (shared expert)")) return false;
        mark(s.act, FS, T, qs);
        return matvec(L.W_down, s.act, s.sh_out, T, P_FFN) &&
               check(gpu_moe_combine(s.moe_down, s.wts, s.sh_out, s.sg, s.proj, NU, E, T, 0), "moe_combine");
    }

    // Residual add of the mixer output, the FFN's RMSNorm, SwiGLU FFN, then the residual add of its output
    // fused with the next RMSNorm (next layer's attn_norm, or output_norm after the last layer)
    bool ffn(const LayerWeights& L, const float* next_norm, int T) {
        if (L.moe) return moe_ffn(L, next_norm, T);
        const int E = eng->n_embd, FF = eng->n_ff;
        const float eps = (float)eng->eps;
        const qmatvec_q8 *qe = q8_for(E, T), *qf = q8_for(FF, T, true);
        if (!check(gpu_add_rmsnorm(s.x, s.proj, s.x_alt, L.ffn_norm, s.xn, E, T, eps, qe, 0), "add_rmsnorm"))
            return false;
        std::swap(s.x, s.x_alt);
        mark(s.xn, E, T, qe);
        if (!matvec_pair(L.W_gate, L.W_up, s.xn, s.ffg, s.ffu, T, P_FFN) ||
            !check(gpu_swiglu(s.ffg, s.ffu, s.act, FF * T, qf, 0), "swiglu"))
            return false;
        mark(s.act, FF, T, qf);
        if (!matvec(L.W_down, s.act, s.proj, T, P_FFN) ||
            !check(gpu_add_rmsnorm(s.x, s.proj, s.x_alt, next_norm, s.xn, E, T, eps, qe, 0), "add_rmsnorm"))
            return false;
        std::swap(s.x, s.x_alt);
        mark(s.xn, E, T, qe);
        return true;
    }

    // A prompt's overrides for a forward of T tokens at pos0 (qwen_model_set_mm), for forward and forward_hc alike: when
    // the rows g0 .. g0 + T - 1 (g0 is the position within the prompt's image span) are image rows, the caller's
    // embeddings replace their tokens' (mm_use), and the M-RoPE positions go to mpos_dev (mpos_active); otherwise the
    // forward uses plain RoPE. Returns 1 when the rows are overridden, 0 when not, -1 on error.
    int setup_mm(int pos0, int T, int64_t& g0) {
        g0 = (int64_t)pos0 - mm_base;
        // (not for a batch of sequences: its rows are decode tokens, each on its own sequence's overrides)
        const bool mm_on = !bat && mm_n > 0 && g0 >= 0 && g0 + T <= mm_n;
        mpos_active = mm_on && !mm_pos.empty();
        if (mpos_active) {
            if (mpos_cap < 3 * T) {
                if (mpos_dev) HIP_NOTE(hipFree(mpos_dev));
                mpos_dev = nullptr;
                mpos_cap = 0;
                if (HIP_NOTE_V(hipMalloc((void**)&mpos_dev, sizeof(int) * 3 * (size_t)T)) != hipSuccess) {
                    qwen_set_error("no memory for the M-RoPE positions");
                    return -1;
                }
                mpos_cap = 3 * T;
            }
            const hipError_t e = HIP_NOTE_V(hipMemcpy(mpos_dev, mm_pos.data() + 3 * g0, sizeof(int) * 3 * (size_t)T, hipMemcpyHostToDevice));
            if (e != hipSuccess) {
                qwen_set_error("cannot upload the M-RoPE positions (%d tokens, g0 %lld, %zu values): %s", T, (long long)g0,
                               mm_pos.size(), hipGetErrorString(e));
                return -1;
            }
        }
        return mm_on ? 1 : 0;
    }

    // T consecutive tokens at positions pos0 .. pos0 + T - 1 (T <= s.B): the CPU decodes their embedding rows into
    // the residual stream, then the whole forward pass is one GPU queue with a single sync before the last
    // token's logits are read (more syncs when profiling or when a layer callback / QWEN_DEBUG wants the residual
    // after each layer). Every kernel computes each token exactly as it would one at a time, so a prefill gives
    // the same results as feeding the tokens one by one.
    int forward(const int* tokens, int T, int pos0, float* logits_out) {
        const int E = eng->n_embd;
        const float eps = (float)eng->eps;
        if (T <= 0 || T > s.B) { qwen_set_error("batch of %d tokens (max %d)", T, s.B); return -1; }
        if (!eng->kvc || pos0 < 0 || pos0 + T > kv_cache_n_ctx(eng->kvc)) {
            qwen_set_error("positions %d..%d out of range", pos0, pos0 + T - 1);
            return -1;
        }

        if (eng->n_hc > 0) return forward_hc(tokens, T, pos0, logits_out);
        if (eng->gemma4) return forward_gemma(tokens, T, pos0, logits_out);
        if (eng->nemotron) return forward_nemotron(tokens, T, pos0, logits_out);
        if (eng->glm5 && eng->cpu_only) return forward_glm5_cpu(tokens, T, pos0, logits_out);
        if (eng->glm5) return forward_glm5(tokens, T, pos0, logits_out);
        prof.start();
        // a prompt's overrides (qwen_model_set_mm): the image rows' embeddings and this batch's M-RoPE positions
        int64_t g0 = 0;
        const int mm_on = setup_mm(pos0, T, g0);
        if (mm_on < 0) return -1;
        for (int t = 0; t < T; ++t) {
            if (tokens[t] < 0 || tokens[t] >= eng->vocab_size) { qwen_set_error("token %d out of range", tokens[t]); return -1; }
            if (mm_on && mm_use[g0 + t]) {  // an image row: the caller's embedding
                memcpy(s.x + (size_t)t * E, mm_row(g0 + t), sizeof(float) * E);
                continue;
            }
            if (qt_to_float(eng->token_embd.type, eng->token_embd.row(tokens[t]), s.x + (size_t)t * E, E) != 0) {
                qwen_set_error("cannot decode token_embd type %d", eng->token_embd.type);
                return -1;
            }
        }
        // A sequence starting at position 0 starts from zero recurrent state (the KV cache needs no reset:
        // attention only reads positions up to its own)
        if (pos0 == 0 && !bat && !check(rs.reset(), "recurrent state reset")) return -1;
        if (!check(gpu_add_rmsnorm(s.x, nullptr, s.x, eng->layers[0].attn_norm, s.xn, E, T, eps, q8_for(E, T), 0),
                   "add_rmsnorm"))
            return -1;
        mark(s.xn, E, T, q8_for(E, T));
        prof.lap(P_EMBED);

        const bool per_layer = layer_cb || qwen_debug();
        for (int l = 0; l < eng->n_layer; ++l) {
            const LayerWeights& L = eng->layers[l];
            const bool attn = L.kind == LAYER_FULL_ATTN;
            if (!(attn ? full_attention(L, pos0, T) : linear_attention(l, L, T)) || !section(attn ? P_ATTN : P_LIN))
                return -1;
            const float* next_norm = l + 1 < eng->n_layer ? eng->layers[l + 1].attn_norm : eng->output_norm;
            if (!ffn(L, next_norm, T) || !section(P_FFN)) return -1;
            if (per_layer) {
                if (!sync()) return -1;
                for (int t = 0; t < T; ++t) {
                    const float* xt = s.x + (size_t)t * E;
                    if (layer_cb) layer_cb(l, pos0 + t, xt, E, layer_cb_user);
                    if (qwen_debug()) {
                        double ss = 0.0;
                        for (int i = 0; i < E; ++i) ss += (double)xt[i] * xt[i];
                        fprintf(stderr, "[qwen] pos %d blk %2d %-6s rms(x)=%.5g x[0..3]=%.5g %.5g %.5g %.5g\n", pos0 + t,
                                l, attn ? "attn" : "linear", sqrt(ss / E), xt[0], xt[1], xt[2], xt[3]);
                    }
                }
                prof.start();  // the callback and debug trace are not charged
            }
        }

        return bat ? lm_head_seqs(T) : lm_head(T, logits_out);
    }

    // ---- Embedding models (qwen_model_embed): one input as one batch from position 0; its output-normed rows (s.xn)
    // pooled into embed_out
    float* embed_out = nullptr;

    bool embed_pool(int T) {
        if (!sync()) return false;
        const int E = eng->n_embd;
        if (eng->embed_pooling == 1) {  // mean (in double: up to the context's rows)
            std::vector<double> acc((size_t)E, 0.0);
            for (int t = 0; t < T; ++t)
                for (int i = 0; i < E; ++i) acc[i] += s.xn[(size_t)t * E + i];
            for (int i = 0; i < E; ++i) embed_out[i] = (float)(acc[i] / T);
        } else {  // first (CLS) or last token
            memcpy(embed_out, s.xn + (size_t)(eng->embed_pooling == 2 ? 0 : T - 1) * E, sizeof(float) * E);
        }
        prof.tokens += T;
        return true;
    }

    int embed(const int32_t* tokens, int n, float* out) {
        if (eng->embed_pooling < 0) { qwen_set_error("not an embedding model"); return -1; }
        if (n <= 0 || n > s.B || n > kv_cache_n_ctx(eng->kvc) || n > 2048) {
            qwen_set_error("embedding input of %d tokens (at most %d)", n, std::min({s.B, kv_cache_n_ctx(eng->kvc), 2048}));
            return INFERENCE_ERR_CONTEXT_FULL;
        }
        embed_out = out;
        const int rc = forward(tokens, n, 0, nullptr);
        embed_out = nullptr;
        return rc;
    }

    // ---- Batched decoding (qwen_model_forward_seqs): row r of a forward pass is one token of sequence bat[r].seq
    // at bat[r].pos, on its KV caches. The matmuls take all rows at once (each weight read once for all
    // sequences); attention and the recurrent layers run row by row, each with its sequence selected (use_seq).
    const qwen_seq_token* bat = nullptr;
    // Prefill (prefill(), not decoding / verify passes / batched decoding): every batch size takes the kernels of a
    // large batch (no one-token or few-token paths), here and in qmatvec / attention (their prefill modes), so that a
    // prompt's tokens get the same sums however it is cut into batches (chunks, a store resume, prefix reuse)
    bool inv = false;
    ShmRegion seqs_logits_mem;  // the LM head's rows, before they go to their sequences' logits
    float* seqs_logits = nullptr;
    int seqs_logits_rows = 0;

    // seqs_logits with room for n rows of logits
    bool logits_rows(int n) {
        if (n <= seqs_logits_rows) return true;
        seqs_logits_mem.free();
        size_t floats = (size_t)n * eng->vocab_size;
        float** const pp[] = {&seqs_logits};
        if (!seqs_logits_mem.alloc("/dev/shm/qwen_seqs_logits.bin", &floats, pp, 1)) {
            seqs_logits_rows = 0;
            qwen_set_error("no memory for %d rows of logits", n);
            return false;
        }
        seqs_logits_rows = n;
        return true;
    }

    // Gemma's image blocks of the overrides: each maximal run of image rows, [s, e] in positions
    struct Blk { int s, e; };
    std::vector<Blk> image_blocks() const {
        std::vector<Blk> blocks;
        if (!eng->gemma4) return blocks;
        for (int i = 0; i < mm_n; ++i) {
            if (!mm_use[i]) continue;
            int j = i;
            while (j + 1 < mm_n && mm_use[j + 1]) ++j;
            blocks.push_back({mm_base + i, mm_base + j});
            i = j;
        }
        return blocks;
    }

    // qwen_model_set_all_logits: while set, the LM head runs on every row of a forward pass (one batched matmul into
    // seqs_logits) and their logits are copied here, row after row; the pointer advances past them (perplexity)
    float* all_out = nullptr;

    // A prompt's overrides (qwen_model_set_mm): the rows [mm_base, mm_base + mm_n) of the positions being prefilled take
    // an image's merged feature where mm_use says (mm_emb holds those rows only, one after the other: mm_at is the row's
    // place among them), and mm_pos ([mm_n][3]) as their M-RoPE positions.
    // rope_delta is added to every RoPE position (a prompt with an image continues its decode at index + delta).
    int mm_base = 0, mm_n = 0;
    const float* mm_emb = nullptr;         // (into mm_emb_v: the caller's buffers are copied)
    const unsigned char* mm_use = nullptr;  // (into mm_use_v)
    std::vector<float> mm_emb_v;
    std::vector<unsigned char> mm_use_v;
    std::vector<int32_t> mm_at;
    std::vector<int32_t> mm_pos;
    void mm_clear() {  // (the rows' memory too: a big picture's are tens of MB)
        mm_emb = nullptr, mm_use = nullptr, mm_n = 0;
        mm_pos.clear(), mm_at.clear(), mm_use_v.clear();
        std::vector<float>().swap(mm_emb_v);
    }
    const float* mm_row(int64_t g) const { return mm_emb + (size_t)mm_at[(size_t)g] * (size_t)eng->n_embd; }
    int rope_delta = 0;
    int mm_span = 0;  // the positions that hold image rows (the end of the longest image prompt; 0: none)
    int mh_end = 0, mw_end = 0;  // M-RoPE sections as frequency pairs (3 x height, 3 x width), from the GGUF
    const int* img_span_dev = nullptr;  // Gemma-4: the prefill's image blocks, [2 p] / [2 p + 1] (attention_opts.img_span)
    bool img_on = false;                // (set while a Gemma-4 prefill runs with image rows)
    int* mpos_dev = nullptr;     // the M-RoPE positions on the device ([T][3] of the current forward, if mpos_active)
    bool mpos_active = false;    // this forward takes mpos_dev (a prompt's image rows); else plain RoPE
    int mpos_cap = 0;            // ints it holds
    int lm_head_all(int T, float* logits_out) {
        const int V = eng->vocab_size;
        if (!logits_rows(T) || !matvec(eng->output, s.xn, seqs_logits, T, P_HEAD)) return -1;
        if (eng->logit_softcap > 0.0f && !check(gpu_softcap(seqs_logits, T * V, eng->logit_softcap, 0), "softcap"))
            return -1;
        if (!sync()) return -1;
        memcpy(all_out, seqs_logits, sizeof(float) * T * V);
        all_out += (size_t)T * V;
        memcpy(s.logits, seqs_logits + (size_t)(T - 1) * V, sizeof(float) * V);
        if (logits_out) memcpy(logits_out, s.logits, sizeof(float) * V);
        prof.lap(P_HEAD);
        prof.tokens += T;
        return 0;
    }

    void use_seq(int r) {
        seq_select(bat[r].seq);
        eng->kvc = bat[r].kvc;
        eng->kvc_swa = bat[r].kvc_swa;
    }

    int forward_seqs(const int32_t* tokens, const qwen_seq_token* rows, int n) {
        if (eng->mtp) {
            qwen_set_error("batched decoding: not for this architecture yet");
            return INFERENCE_ERR_NOT_IMPLEMENTED;
        }
        if (n <= 0 || n > s.B) { qwen_set_error("batch of %d sequences (max %d)", n, s.B); return -1; }
        for (int r = 0; r < n; ++r) {
            bool dup = false;
            for (int q = 0; q < r; ++q) dup |= rows[q].seq == rows[r].seq;
            if (dup || rows[r].seq < 0 || rows[r].seq >= (int)seqs.size() || (rows[r].seq > 0 && !seqs[rows[r].seq].used) ||
                !rows[r].kvc || rows[r].pos <= 0 || rows[r].pos >= kv_cache_n_ctx(rows[r].kvc)) {
                qwen_set_error("batched decoding: row %d (sequence %d at %d)", r, rows[r].seq, rows[r].pos);
                return -1;
            }
        }
        if (!logits_rows(n)) return -1;
        const int cur = cur_seq;
        inference_kv_cache_t *kvc = eng->kvc, *kvc_swa = eng->kvc_swa;
        bat = rows;
        const int rc = forward(tokens, n, 0, nullptr);
        bat = nullptr;
        seq_select(cur);
        eng->kvc = kvc;
        eng->kvc_swa = kvc_swa;
        if (rc != 0) return rc;
        const size_t V = (size_t)eng->vocab_size;
        for (int r = 0; r < n; ++r)
            memcpy(rows[r].seq == cur_seq ? s.logits : seqs[rows[r].seq].logits, seqs_logits + r * V,
                   V * sizeof(float));
        return 0;
    }

    // The LM head on all T rows of s.xn into seqs_logits, then the sync
    int lm_head_seqs(int T) {
        if (!matvec(eng->output, s.xn, seqs_logits, T, P_HEAD) || !sync()) return -1;
        prof.lap(P_HEAD);
        prof.tokens += T;
        return 0;
    }

    // The LM head on the last of T tokens of s.xn (its row of the quantized buffer when s.q8 holds them), then
    // the sync that ends the forward pass; the logits are copied to logits_out if given
    int lm_head(int T, float* logits_out) {
        // a verify pass needs the logits of all its tokens (rows of spec_logits; the last one also in s.logits):
        // one launch on all rows where there is a few-token kernel for the head's type (each row as the
        // single-row launch gives it), else one per row
        if (all_out) return lm_head_all(T, logits_out);
        const QuantWeight& H = eng->output;
        const int E = eng->n_embd, V = eng->vocab_size;
        if (spec_mid && T >= 2 && !head_q8 && q8_src == s.xn && qmatvec_q8_few_supported(H.type, E, T)) {
            qmatvec_q8 rows = s.q8;
            rows.max_k = T * E;
            const void* Ws[] = {H.data};
            const int Ns[] = {V};
            float* ys[] = {spec_logits};
            prof.bytes[P_HEAD] += (double)H.row_bytes * H.N;
            if (!check(qmatvec_launch_q8_multi_t(H.type, 1, Ws, Ns, ys, H.row_bytes, &rows, E, T, 0),
                       "LM head (rows)") ||
                !check(hipMemcpyAsync(s.logits, spec_logits + (size_t)(T - 1) * V, sizeof(float) * V,
                                      hipMemcpyDeviceToDevice, 0),
                       "LM head (rows)") ||
                !sync())
                return -1;
            if (logits_out) memcpy(logits_out, s.logits, sizeof(float) * V);
            prof.lap(P_HEAD);
            prof.tokens += T;
            return 0;
        }
        if (spec_mid)
            for (int r = 0; r + 1 < T; ++r)
                if (lm_head_with(H, spec_logits + (size_t)r * V, T, nullptr, true, r) != 0) return -1;
        return lm_head_with(H, s.logits, T, logits_out, true);
    }

    // The LM head H (the model's, or the MTP head's) on row `row` (default the last) of T rows of s.xn into
    // logits, then the sync
    int lm_head_with(const QuantWeight& H, float* logits, int T, float* logits_out, bool may_q8_copy, int row = -1) {
        const int E = eng->n_embd;
        if (row < 0) row = T - 1;
        // LM head on one token only: its row of s.xn, and its row of the quantized buffer
        const float* xl = s.xn + (size_t)row * E;
        qmatvec_q8 last = s.q8;
        if (q8_src == s.xn) {
            const size_t r = (size_t)row * E;
            last.q0 += r;
            last.qK += r;
            last.d0 += r / 32;
            last.dK += r / 256;
            last.bsK += r / 16;
            last.s0 += r / 32;
            last.max_k = E;
        }
        hipError_t e;
        if (may_q8_copy && head_q8 && q8_src == s.xn) {  // opt-in Q8_0 copy
            prof.bytes[P_HEAD] += (double)H.N * H.K * (1.0 + 2.0 / 32);
            e = qmatvec_launch_q8_0s(head_q, head_d, &last, logits, H.N, E, 0);
        } else {
            prof.bytes[P_HEAD] += (double)H.row_bytes * H.N;
            e = q8_src == s.xn && qmatvec_q8_supported(H.type, E)
                    ? qmatvec_launch_q8(H.type, H.data, H.row_bytes, &last, logits, H.N, E, 0)
                    : qmatvec_launch(H.type, H.data, H.row_bytes, xl, logits, H.N, E, 0);
        }
        if (!check(e, "LM head") || !sync()) return -1;
        if (logits_out) memcpy(logits_out, logits, (size_t)eng->vocab_size * sizeof(float));
        prof.lap(P_HEAD);
        prof.tokens += T;
        return 0;
    }

    // ------------------------------------------------------------ Gemma-4 (gemma4; llama.cpp gemma4.cpp)
    //
    // Per layer, from the residual x: attention on RMSNorm(x) * attn_norm (q / k norms, V normed, RoPE and sliding
    // window per layer, scale 1), x' = x + RMSNorm(attn) * post_attention_norm; the dense GeGLU MLP on
    // RMSNorm(x') * ffn_norm and the experts on RMSNorm(x') * pre_ffw_norm_2 (router input RMSNorm(x') *
    // ffn_gate_inp.scale / sqrt(E); softmax top-k renormalized; fused gate|up; per-expert output scale), each
    // normed, summed and normed again: x = (x' + RMSNorm(mlp_n + moe_n) * post_ffw_norm) * layer_output_scale.
    // The embeddings are scaled by sqrt(E), the logits soft-capped.

    ShmRegion gemma_mem;                 // the router inputs' gammas (ffn_gate_inp.scale / sqrt(E)), per layer
    std::vector<const float*> router_w;  // [n_layer]: into gemma_mem, NULL without experts
    const float* rope_linear = nullptr;  // Gemma 3: [n_rot / 2] of rope_linear (the global layers' freq_factors), into gemma_mem

    bool gemma_setup() {
        const int E = eng->n_embd, NL = eng->n_layer;
        const size_t floats[] = {(size_t)NL * E, (size_t)std::max(1, eng->n_rot / 2)};
        float *base = nullptr, *lin = nullptr;
        float** const pp[] = {&base, &lin};
        if (!gemma_mem.alloc("/dev/shm/qwen_gemma_router.bin", floats, pp, 2, hipExtHostRegisterCoarseGrained)) {
            qwen_set_error("Gemma-4 router gammas: allocation failed");
            return false;
        }
        rope_linear = nullptr;
        if (eng->rope_linear > 0.0f) {  // (Gemma 3's linear RoPE scaling: every pair's frequency divided by the factor)
            for (size_t i = 0; i < floats[1]; ++i) lin[i] = eng->rope_linear;
            rope_linear = lin;
        }
        router_w.assign(NL, nullptr);
        const float inv = 1.0f / sqrtf((float)E);
        for (int l = 0; l < NL; ++l) {
            const LayerWeights& L = eng->layers[l];
            if (!L.moe) continue;
            float* w = base + (size_t)l * E;
            for (int i = 0; i < E; ++i) w[i] = L.router_scale[i] * inv;
            router_w[l] = w;
        }
        return true;
    }

    // Attention for T tokens from s.xn (marked) into s.proj
    bool gemma_attention(const LayerWeights& L, int pos0, int T) {
        const int HQ = eng->n_head, DQ = HQ * L.head_dim;
        if (L.v_from_k ? !matvec_multi({{&L.Wq, s.qfull}, {&L.Wk, s.k}}, s.xn, T, P_ATTN)
                       : !matvec_multi({{&L.Wq, s.qfull}, {&L.Wk, s.k}, {&L.Wv, s.v}}, s.xn, T, P_ATTN))
            return false;
        if (!attention_rows(L, pos0, T, DQ, [&](size_t r, int pos, int Tr, const qmatvec_q8* q8) {
                // the sliding layers' ring (one block of swa_ring positions, block stride 0: position p in slot p % R)
                inference_kv_cache_t* kvc = L.kv_ring ? eng->kvc_swa : eng->kvc;
                __half* K = kv_cache_k_row(kvc, L.kv_slot, 0);
                __half* V = kv_cache_v_row(kvc, L.kv_slot, 0);
                if (!K || !V) { qwen_set_error("no KV cache for KV layer %d", L.kv_slot); return false; }
                attention_opts o = {};
                o.part_slots = s.part_slots;
                o.img_span = img_on ? img_span_dev : nullptr;  // an image's block attends both ways (see prefill)
                o.head_dim = L.head_dim;
                o.kv_stride = kv_cache_row_halves(kvc);
                o.kv_quant = kv_cache_type(kvc);
                o.rot_pairs = L.rot_pairs;
                const bool emb = eng->embed_pooling >= 0;  // EmbeddingGemma: no V norm, 1 / sqrt(D), bidirectional
                // (Gemma 3: no V norm, 1 / sqrt(query_pre_attn_scalar), the global layers' RoPE linearly scaled)
                o.v_norm = emb || eng->gemma3 ? 0 : 1;
                o.window = L.window;
                o.scale = emb ? 0.0f : eng->gemma3 ? eng->attn_scale : 1.0f;
                o.bidir = emb ? 1 : 0;
                if (eng->gemma3 && L.window == 0) o.freq_factors = rope_linear;
                if (kv_cache_reserve(kvc, pos + Tr) != 0) {
                    qwen_set_error("KV cache: registering the blocks failed");
                    return false;
                }
                return check(attention_forward_opts(s.qfull + r * L.Wq.N, s.k + r * L.Wk.N,
                                                    L.v_from_k ? s.k + r * L.Wk.N : s.v + r * L.Wv.N, L.q_norm,
                                                    L.k_norm, K, V, kv_cache_block_shift(kvc),
                                                    L.kv_ring ? 0 : kv_cache_block_stride(kvc), HQ, L.n_head_kv,
                                                    L.n_rot, pos, Tr, L.rope_base, (float)eng->eps, s.q, s.part_ml,
                                                    s.part_acc, s.attn + r * DQ, &o, q8, 0),
                             "attention kernels");
            }))
            return false;
        // GEMMA_DUMP_LAYER=<layer>: write Q (normed, rotated) and the attention output of that layer as raw floats
        // to $GEMMA_DUMP_DIR/{q,attn}.f32 (debugging against llama.cpp's Qcur_pos / kqv_out)
        static const char* dump = getenv("GEMMA_DUMP_LAYER");
        if (dump && atoi(dump) == (int)(&L - eng->layers.data())) {
            if (!sync()) return false;
            const char* dir = getenv("GEMMA_DUMP_DIR") ? getenv("GEMMA_DUMP_DIR") : ".";
            const std::pair<const char*, const float*> outs[] = {{"q", s.q}, {"attn", s.attn}};
            for (const auto& o2 : outs) {
                const std::string path = std::string(dir) + "/" + o2.first + ".f32";
                if (FILE* f = fopen(path.c_str(), "wb")) {
                    fwrite(o2.second, sizeof(float), (size_t)T * DQ, f);
                    fclose(f);
                }
            }
        }
        return matvec(L.Wo, s.attn, s.proj, T, P_ATTN);
    }

    // The layer after attention: s.x (layer input), s.proj (attention output) -> s.x (layer output); s.x_alt holds
    // the post-attention residual
    // Gemma-4's norm chains fused for batches of 32+ tokens (gpu_gemma_attn_post / gpu_gemma_ffn_post: the same
    // bits, fewer passes over the rows and launches); GEMMA_NO_FUSE=1 runs the separate kernels (A/B)
    const bool gemma_fuse = getenv("GEMMA_NO_FUSE") == nullptr;
    bool gemma_xn_ready = false;  // the last gemma_ffn already wrote the next layer's normed, quantized input

    // FFN of layer l from x (s.x) and the attention output (s.proj): x' (s.x_alt), the dense MLP and the experts,
    // then the new residual in s.x; fused, also the next layer's attention input (or the output norm's) in s.xn
    bool gemma_ffn(int l, const LayerWeights& L, int T) {
        const int E = eng->n_embd, FF = eng->n_ff, NE = eng->n_expert, NU = eng->n_expert_used, FE = eng->n_ff_exp;
        const float eps = (float)eng->eps;
        const qmatvec_q8* qe = q8_for(E, T);
        // (a few tokens: the separate norm kernels spread a row over the GPU; one workgroup per row doing the whole
        // chain made generating 11% slower)
        const bool fuse = gemma_fuse && L.moe && (T >= 32 || inv);
        gemma_xn_ready = false;
        // dense MLP -> s.proj (fused: the router's input in s.sh_out too)
        const qmatvec_q8* qf = q8_for(FF, T, true);
        if (fuse) {
            if (!check(gpu_gemma_attn_post(s.x, s.proj, L.post_attn_norm, s.x_alt, L.ffn_norm, s.xn, qe, router_w[l],
                                           s.sh_out, E, T, eps, 0),
                       "gemma_attn_post"))
                return false;
        } else if (!check(gpu_add_normed(s.x, s.proj, L.post_attn_norm, nullptr, s.x_alt, E, T, eps, 0), "add_normed") ||
                   !check(gpu_add_rmsnorm(s.x_alt, nullptr, s.x_alt, L.ffn_norm, s.xn, E, T, eps, qe, 0), "rmsnorm")) {
            return false;
        }
        mark(s.xn, E, T, qe);
        if (!matvec_pair(L.W_gate, L.W_up, s.xn, s.ffg, s.ffu, T, P_FFN) ||
            !check(gpu_geglu(s.ffg, s.ffu, s.act, T, FF, FF, FF, qf, 0), "geglu"))
            return false;
        mark(s.act, FF, T, qf);
        if (!matvec(L.W_down, s.act, s.proj, T, P_FFN)) return false;
        const float* h = s.proj;  // what post_ffw_norm normalizes: the MLP output, or the sum of both normed
        if (L.moe) {
            // router (float: the router is F32) on its own norm of x' -> ids / wts
            if ((!fuse &&
                 !check(gpu_add_rmsnorm(s.x_alt, nullptr, s.x_alt, router_w[l], s.sh_out, E, T, eps, nullptr, 0),
                        "rmsnorm (router)")) ||
                !matvec(L.W_router, s.sh_out, s.r_logits, T, P_FFN) ||
                !check(gpu_moe_router(s.r_logits, s.sh_out, nullptr, s.ids, s.wts, s.sg, NE, NU, E, T, 0, 0),
                       "moe_router"))
                return false;
            const bool grouped = T >= 8 || inv;
            if (grouped)
                s.g_tile = std::min(qmatvec_id_batch_tile(L.We_gate_up.type, 2 * FE, E),
                                    qmatvec_id_batch_tile(L.We_down.type, E, FE));
            if (grouped && !check(gpu_moe_group(s.ids, T, NU, NE, s.g_tile, s.g_tok, s.g_pair, s.g_ntiles, s.g_tile_e,
                                                s.g_tile_start, s.g_tile_n, 0),
                                  "moe_group"))
                return false;
            // experts on x' normed by pre_ffw_norm_2: fused gate|up, GeGLU on the halves, down, combined -> s.sh_out
            if (!check(gpu_add_rmsnorm(s.x_alt, nullptr, s.x_alt, L.pre_ffw_norm2, s.xn, E, T, eps, qe, 0),
                       "rmsnorm (experts)"))
                return false;
            mark(s.xn, E, T, qe);
            if (!matvec_id(L.We_gate_up, s.xn, 0, s.moe_gu, 2 * FE, T, grouped, P_FFN)) return false;
            const qmatvec_q8* qx = q8_for(FE, T * NU, true);
            if (!check(gpu_geglu(s.moe_gu, s.moe_gu + FE, s.moe_act, T * NU, FE, 2 * FE, 2 * FE, qx, 0),
                       "geglu (experts)"))
                return false;
            mark(s.moe_act, FE, T * NU, qx);
            if (fuse) {  // combine, norms, residual and the next layer's input norm in one pass
                const bool last = l + 1 >= eng->n_layer;
                const float* w_next = last ? eng->output_norm : eng->layers[l + 1].attn_norm;
                if (!matvec_id(L.We_down, s.moe_act, 1, s.moe_down, E, T, grouped, P_FFN) ||
                    !check(gpu_gemma_ffn_post(s.x_alt, s.proj, s.moe_down, s.wts, s.ids, L.exp_scale, NU,
                                              L.post_ffw_norm1, L.post_ffw_norm2, L.post_ffw_norm, L.out_scale, s.x,
                                              w_next, s.xn, qe, E, T, eps, 0),
                           "gemma_ffn_post"))
                    return false;
                mark(s.xn, E, T, qe);
                gemma_xn_ready = true;
                return true;
            }
            if (!matvec_id(L.We_down, s.moe_act, 1, s.moe_down, E, T, grouped, P_FFN) ||
                !check(gpu_moe_combine_scaled(s.moe_down, s.wts, nullptr, nullptr, s.ids, L.exp_scale, s.sh_out, NU,
                                              E, T, 0),
                       "moe_combine"))
                return false;
            // h = RMSNorm(mlp) * post_ffw_norm_1 + RMSNorm(moe) * post_ffw_norm_2, in s.attn (free after attn_output)
            if (!check(gpu_add_rmsnorm(s.proj, nullptr, s.proj, L.post_ffw_norm1, s.attn, E, T, eps, nullptr, 0),
                       "rmsnorm (mlp)") ||
                !check(gpu_add_normed(s.attn, s.sh_out, L.post_ffw_norm2, nullptr, s.attn, E, T, eps, 0),
                       "add_normed (experts)"))
                return false;
            h = s.attn;
        }
        return check(gpu_add_normed(s.x_alt, h, L.post_ffw_norm, L.out_scale, s.x, E, T, eps, 0), "add_normed (ffn)");
    }

    // The sliding-window ring's high-water mark: positions below ring_hi - swa_ring have been overwritten. A
    // sequence that starts again at 0 starts it again (later slots hold old positions no token reads).
    int ring_hi = 0;

    int forward_gemma(const int* tokens, int T, int pos0, float* logits_out) {
        const int E = eng->n_embd, V = eng->vocab_size;
        const float eps = (float)eng->eps;
        if (bat) {
            for (int r = 0; r < T; ++r) use_seq(r), ring_hi = std::max(ring_hi, bat[r].pos + 1);
        } else {
            ring_hi = pos0 == 0 ? T : std::max(ring_hi, pos0 + T);
        }
        prof.start();
        for (int t = 0; t < T; ++t) {
            if (tokens[t] < 0 || tokens[t] >= V) { qwen_set_error("token %d out of range", tokens[t]); return -1; }
            float* xt = s.x + (size_t)t * E;
            if (dbg_res_in) {  // qwen_model_run_layers: this residual instead of the embeddings
                memcpy(xt, dbg_res_in + (size_t)t * E, sizeof(float) * E);
                continue;
            }
            // an image row (inference_set_mm): the tower's soft token, as it is (the embedder's output is not scaled)
            const int gi = pos0 + t - mm_base;
            if (mm_n > 0 && gi >= 0 && gi < mm_n && mm_use[gi]) {
                memcpy(xt, mm_row(gi), sizeof(float) * E);
                continue;
            }
            if (qt_to_float(eng->token_embd.type, eng->token_embd.row(tokens[t]), xt, E) != 0) {
                qwen_set_error("cannot decode token_embd type %d", eng->token_embd.type);
                return -1;
            }
            for (int i = 0; i < E; ++i) xt[i] *= eng->embd_scale;
        }
        prof.lap(P_EMBED);
        const bool per_layer = layer_cb || qwen_debug();
        const int l0 = dbg_res_in ? dbg_l0 : 0, l1 = dbg_res_in ? dbg_l1 : eng->n_layer;
        for (int l = l0; l < l1; ++l) {
            const LayerWeights& L = eng->layers[l];
            const qmatvec_q8* qe = q8_for(E, T);
            if (l == l0 || !gemma_xn_ready) {  // else the previous layer's gemma_ffn_post wrote it
                if (!check(gpu_add_rmsnorm(s.x, nullptr, s.x, L.attn_norm, s.xn, E, T, eps, qe, 0), "rmsnorm (attn)"))
                    return -1;
                mark(s.xn, E, T, qe);
            }
            if (!gemma_attention(L, pos0, T) || !section(P_ATTN) || !gemma_ffn(l, L, T) || !section(P_FFN)) return -1;
            if (per_layer) {
                if (!sync()) return -1;
                for (int t = 0; t < T; ++t) {
                    const float* xt = s.x + (size_t)t * E;
                    if (layer_cb) layer_cb(l, pos0 + t, xt, E, layer_cb_user);
                    if (qwen_debug()) {
                        double ss = 0.0;
                        for (int i = 0; i < E; ++i) ss += (double)xt[i] * xt[i];
                        fprintf(stderr, "[gemma] pos %d blk %2d %s rms(x)=%.5g x[0..3]=%.5g %.5g %.5g %.5g\n", pos0 + t, l,
                                L.window ? "swa " : "full", sqrt(ss / E), xt[0], xt[1], xt[2], xt[3]);
                    }
                }
                prof.start();
            }
        }
        if (dbg_res_in) return sync() ? 0 : -1;  // no LM head
        const qmatvec_q8* qe = q8_for(E, T);
        if (!gemma_xn_ready) {  // else the last layer's gemma_ffn_post wrote it
            if (!check(gpu_add_rmsnorm(s.x, nullptr, s.x, eng->output_norm, s.xn, E, T, eps, qe, 0),
                       "rmsnorm (output)"))
                return -1;
            mark(s.xn, E, T, qe);
        }
        if (eng->embed_pooling >= 0) return embed_pool(T) ? 0 : -1;
        if (bat ? lm_head_seqs(T) != 0 : lm_head(T, nullptr) != 0) return -1;
        if (eng->logit_softcap > 0.0f && !all_out &&  // (lm_head_all caps its rows itself)
            (!check(gpu_softcap(bat ? seqs_logits : s.logits, bat ? T * V : V, eng->logit_softcap, 0), "softcap") ||
             !sync()))
            return -1;
        if (logits_out) memcpy(logits_out, s.logits, sizeof(float) * V);
        return 0;
    }

    // ------------------------------------------------------------ Nemotron-H (nemotron_h_moe)
    //
    // One op per block (llama.cpp nemotron-h.cpp): RMSNorm(x) * attn_norm -> Mamba-2 / attention / FFN -> + x. The
    // normed input s.xn is quantized by a separate launch (n_embd 2688 is not a multiple of 256: the Q8_0 rows only).

    bool nemotron_mamba(int l, const LayerWeights& L, int T) {
        const int DI = eng->ssm_d_inner, NG = eng->ssm_n_group, NH = eng->ssm_dt_rank;
        const int conv_dim = DI + 2 * NG * eng->ssm_d_state, ZX = DI + conv_dim + NH;
        const qmatvec_q8* qd = q8_for(DI, T);
        if (!matvec(L.W_ssm_in, s.xn, s.zx, T, P_LIN)) return false;
        // a batch of sequences (bat): the conv and scan row by row, each on its own sequence's state
        for (int r = 0; r < (bat ? T : 1); ++r) {
            if (bat) use_seq(r);
            const int Tr = bat ? 1 : T;
            const float* zx = s.zx + (size_t)r * ZX;
            float* conv = s.conv + (size_t)r * conv_dim;
            if (!check(gpu_mamba_conv(zx, ZX, DI, rs.conv[l], L.ssm_conv1d, L.ssm_conv1d_b, conv, conv_dim,
                                      eng->ssm_d_conv, Tr, 0),
                       "mamba_conv") ||
                !check(gpu_mamba_scan(rs.ssm[l], conv, zx, ZX, DI + conv_dim, L.ssm_dt, L.ssm_a, L.ssm_d,
                                      s.lin + (size_t)r * DI, NH, DI, NG, Tr, 0),
                       "mamba_scan"))
                return false;
        }
        if (!check(gpu_mamba_gnorm(s.lin, s.zx, ZX, L.ssm_norm, s.z, DI, NG, T, (float)eng->eps, qd, 0), "mamba_gnorm"))
            return false;
        mark(s.z, DI, T, qd);
        return matvec(L.W_ssm_out, s.z, s.proj, T, P_LIN);
    }

    bool nemotron_attention(const LayerWeights& L, int pos0, int T) {
        const int HQ = eng->n_head, HD = eng->head_dim, DQ = HQ * HD;
        if (!matvec_multi({{&L.Wq, s.qfull}, {&L.Wk, s.k}, {&L.Wv, s.v}}, s.xn, T, P_ATTN)) return false;
        if (!attention_rows(L, pos0, T, DQ, [&](size_t r, int pos, int Tr, const qmatvec_q8* q8) {
                inference_kv_cache_t* kvc = eng->kvc;
                __half* K = kv_cache_k_row(kvc, L.kv_slot, 0);
                __half* V = kv_cache_v_row(kvc, L.kv_slot, 0);
                if (!K || !V) { qwen_set_error("no KV cache for KV layer %d", L.kv_slot); return false; }
                attention_opts o = {};
                o.part_slots = s.part_slots;
                o.head_dim = HD;
                o.kv_stride = kv_cache_row_halves(kvc);
                o.kv_quant = kv_cache_type(kvc);
                o.no_qk_norm = 1;  // and no RoPE (n_rot 0)
                if (kv_cache_reserve(kvc, pos + Tr) != 0) {
                    qwen_set_error("KV cache: registering the blocks failed");
                    return false;
                }
                return check(attention_forward_opts(s.qfull + r * L.Wq.N, s.k + r * L.Wk.N, s.v + r * L.Wv.N, nullptr,
                                                    nullptr, K, V, kv_cache_block_shift(kvc),
                                                    kv_cache_block_stride(kvc), HQ, L.n_head_kv, 0, pos, Tr,
                                                    eng->rope_freq_base, (float)eng->eps, s.q, s.part_ml, s.part_acc,
                                                    s.attn + r * DQ, &o, q8, 0),
                             "attention kernels");
            }))
            return false;
        return matvec(L.Wo, s.attn, s.proj, T, P_ATTN);
    }

    // Squared-ReLU FFN: dense (up, down), or the experts (sigmoid router with bias, up, down) plus the shared
    // expert, summed without a gate -> s.proj
    bool nemotron_ffn(const LayerWeights& L, int T) {
        const int E = eng->n_embd, NE = eng->n_expert, NU = eng->n_expert_used, FE = eng->n_ff_exp;
        if (!L.moe) {
            const int FF = L.W_up.N;
            const qmatvec_q8* qf = q8_for(FF, T, true);
            if (!matvec(L.W_up, s.xn, s.ffu, T, P_FFN) || !check(gpu_relu2(s.ffu, s.act, T, FF, FF, qf, 0), "relu2"))
                return false;
            mark(s.act, FF, T, qf);
            return matvec(L.W_down, s.act, s.proj, T, P_FFN);
        }
        const int FS = L.W_up.N;
        // Super: the experts work in a latent width ME between ffn_latent_down and ffn_latent_up
        const bool latent = L.W_lat_down.data != nullptr;
        const int ME = latent ? L.W_lat_down.N : E;
        // the shared expert's up, the router (and ffn_latent_down) read s.xn's int8 form: before anything else is
        // quantized
        if (!matvec(L.W_up, s.xn, s.ffu, T, P_FFN) || !matvec(L.W_router, s.xn, s.r_logits, T, P_FFN) ||
            !check(gpu_moe_router_sigmoid(s.r_logits, L.exp_probs_b, s.ids, s.wts, NE, NU, eng->expert_weights_norm,
                                          eng->expert_weights_scale, T, 0),
                   "moe_router_sigmoid"))
            return false;
        const float* xe = s.xn;  // the experts' input
        if (latent) {
            if (!matvec(L.W_lat_down, s.xn, s.lat, T, P_FFN) || !produced(s.lat, ME, T)) return false;
            xe = s.lat;
        }
        const bool grouped = T >= 8 || inv;
        if (grouped) {
            s.g_tile = std::min(qmatvec_id_batch_tile(L.We_up.type, FE, ME), qmatvec_id_batch_tile(L.We_down.type, ME, FE));
            if (!check(gpu_moe_group(s.ids, T, NU, NE, s.g_tile, s.g_tok, s.g_pair, s.g_ntiles, s.g_tile_e,
                                     s.g_tile_start, s.g_tile_n, 0),
                       "moe_group"))
                return false;
        }
        if (!matvec_id(L.We_up, xe, 0, s.moe_u, FE, T, grouped, P_FFN)) return false;
        const qmatvec_q8* qx = q8_for(FE, T * NU, true);
        if (!check(gpu_relu2(s.moe_u, s.moe_act, T * NU, FE, FE, qx, 0), "relu2 (experts)")) return false;
        mark(s.moe_act, FE, T * NU, qx);
        if (!matvec_id(L.We_down, s.moe_act, 1, s.moe_down, ME, T, grouped, P_FFN)) return false;
        const qmatvec_q8* qs = q8_for(FS, T, true);
        if (!check(gpu_relu2(s.ffu, s.act, T, FS, FS, qs, 0), "relu2 (shared)")) return false;
        mark(s.act, FS, T, qs);
        if (!matvec(L.W_down, s.act, s.sh_out, T, P_FFN)) return false;
        if (latent) {  // experts combined in the latent width, ffn_latent_up, then + the shared expert
            if (!check(gpu_moe_combine_scaled(s.moe_down, s.wts, nullptr, nullptr, nullptr, nullptr, s.lat2, NU, ME, T, 0),
                       "moe_combine (latent)") ||
                !produced(s.lat2, ME, T) || !matvec(L.W_lat_up, s.lat2, s.latup, T, P_FFN) ||
                !check(gpu_moe_combine_scaled(s.latup, nullptr, s.sh_out, nullptr, nullptr, nullptr, s.proj, 1, E, T, 0),
                       "moe_combine (+ shared)"))
                return false;
        } else if (!check(gpu_moe_combine_scaled(s.moe_down, s.wts, s.sh_out, nullptr, nullptr, nullptr, s.proj, NU, E,
                                                 T, 0),
                          "moe_combine")) {
            return false;
        }
        // NEMOTRON_DUMP_LAYER=<layer>: its router logits, ids, weights, shared expert and FFN output as raw files in
        // $NEMOTRON_DUMP_DIR (debugging against llama.cpp's ffn_moe_logits / _weights_scaled / ffn_shexp / l_out)
        static const char* dump = getenv("NEMOTRON_DUMP_LAYER");
        if (dump && atoi(dump) == (int)(&L - eng->layers.data())) {
            if (!sync()) return false;
            const char* dir = getenv("NEMOTRON_DUMP_DIR") ? getenv("NEMOTRON_DUMP_DIR") : ".";
            const std::pair<const char*, std::pair<const void*, size_t>> outs[] = {
                {"logits", {s.r_logits, (size_t)T * NE * 4}}, {"ids", {s.ids, (size_t)T * NU * 4}},
                {"wts", {s.wts, (size_t)T * NU * 4}}, {"shexp", {s.sh_out, (size_t)T * E * 4}},
                {"moe_up", {s.moe_u, (size_t)T * NU * FE * 4}}, {"out", {s.proj, (size_t)T * E * 4}}};
            for (const auto& o2 : outs)
                if (FILE* f = fopen((std::string(dir) + "/" + o2.first + ".bin").c_str(), "wb")) {
                    fwrite(o2.second.first, 1, o2.second.second, f);
                    fclose(f);
                }
        }
        return true;
    }

    int forward_nemotron(const int* tokens, int T, int pos0, float* logits_out) {
        const int E = eng->n_embd, V = eng->vocab_size;
        const float eps = (float)eng->eps;
        prof.start();
        for (int t = 0; t < T; ++t) {
            if (tokens[t] < 0 || tokens[t] >= V) { qwen_set_error("token %d out of range", tokens[t]); return -1; }
            float* xt = s.x + (size_t)t * E;
            if (dbg_res_in) {  // qwen_model_run_layers: this residual instead of the embeddings
                memcpy(xt, dbg_res_in + (size_t)t * E, sizeof(float) * E);
                continue;
            }
            if (qt_to_float(eng->token_embd.type, eng->token_embd.row(tokens[t]), xt, E) != 0) {
                qwen_set_error("cannot decode token_embd type %d", eng->token_embd.type);
                return -1;
            }
        }
        // a sequence starting at position 0 starts from zero recurrent state
        if (pos0 == 0 && !bat && !check(rs.reset(), "recurrent state reset")) return -1;
        prof.lap(P_EMBED);
        const int l0 = dbg_res_in ? dbg_l0 : 0, l1 = dbg_res_in ? dbg_l1 : eng->n_layer;
        if (!check(gpu_add_rmsnorm(s.x, nullptr, s.x, eng->layers[l0].attn_norm, s.xn, E, T, eps, nullptr, 0),
                   "rmsnorm") ||
            !produced(s.xn, E, T))
            return -1;
        const bool per_layer = layer_cb || qwen_debug();
        for (int l = l0; l < l1; ++l) {
            const LayerWeights& L = eng->layers[l];
            const bool ok = L.kind == LAYER_MAMBA2      ? nemotron_mamba(l, L, T)
                            : L.kind == LAYER_FULL_ATTN ? nemotron_attention(L, pos0, T)
                                                        : nemotron_ffn(L, T);
            if (!ok || !section(L.kind == LAYER_MAMBA2 ? P_LIN : L.kind == LAYER_FULL_ATTN ? P_ATTN : P_FFN)) return -1;
            // + residual, then the next block's input norm (the output norm after the last)
            const float* w_next = l + 1 < eng->n_layer ? eng->layers[l + 1].attn_norm : eng->output_norm;
            if (!check(gpu_add_rmsnorm(s.x, s.proj, s.x_alt, w_next, s.xn, E, T, eps, nullptr, 0), "add_rmsnorm"))
                return -1;
            std::swap(s.x, s.x_alt);
            if (!produced(s.xn, E, T)) return -1;
            if (per_layer) {
                if (!sync()) return -1;
                for (int t = 0; t < T; ++t) {
                    const float* xt = s.x + (size_t)t * E;
                    if (layer_cb) layer_cb(l, pos0 + t, xt, E, layer_cb_user);
                    if (qwen_debug()) {
                        double ss = 0.0;
                        for (int i = 0; i < E; ++i) ss += (double)xt[i] * xt[i];
                        fprintf(stderr, "[nemotron] pos %d blk %2d kind %d rms(x)=%.5g x[0..3]=%.5g %.5g %.5g %.5g\n",
                                pos0 + t, l, (int)L.kind, sqrt(ss / E), xt[0], xt[1], xt[2], xt[3]);
                    }
                }
                prof.start();
            }
        }
        if (dbg_res_in) return sync() ? 0 : -1;  // no LM head
        if (bat) return lm_head_seqs(T);
        if (lm_head(T, nullptr) != 0) return -1;
        if (logits_out) memcpy(logits_out, s.logits, sizeof(float) * V);
        return 0;
    }

    // ------------------------------------------------------------ GLM-5.3-Flash (glm5-next)
    // The reference is src/glm5_ref.cpp (tests/glm5next_verify.cpp compares the two). Residual: n_hc streams in
    // glm.res; every block: the mHC mixer's input (RMSNorm of all streams, fn, then glm_hc_pre) into glm.blk, its
    // norm into s.xn, the mixer or the FFN into s.proj, glm_hc_post back into the streams.

    // The mHC mixer into the block input and its norm (gamma w) into s.xn, quantized for the next matvecs
    bool glm_hc_in(const HcSinkhorn& h, const float* w, int T, ProfCat c) {
        const int E = eng->n_embd, HCE = eng->hc_mult * E;
        const float eps = (float)eng->eps;
        // fn on the raw streams: glm_hc_pre scales the mixes by their RMS (fn . (x r) = r (fn . x))
        if (!produced(glm.res, HCE, T) || !matvec(h.fn, glm.res, glm.mix, T, c) ||
            !check(glm_hc_pre(glm.mix, h.scale, h.base, glm.res, glm.blk, glm.post, glm.comb, E, T, eng->hc_eps,
                              eng->hc_sinkhorn_iters, eps, 0),
                   "glm_hc_pre"))
            return false;
        const qmatvec_q8* q = E % 256 == 0 ? q8_for(E, T) : nullptr;
        if (!check(gpu_add_rmsnorm(glm.blk, nullptr, glm.blk, w, s.xn, E, T, eps, q, 0), "rmsnorm")) return false;
        if (q) mark(s.xn, E, T, q);
        else if (!produced(s.xn, E, T)) return false;
        return true;
    }

    // The block output in s.proj back into the streams
    bool glm_hc_out(int T) {
        if (!check(glm_hc_post(s.proj, glm.res, glm.post, glm.comb, glm.res_alt, eng->n_embd, T, 0), "glm_hc_post"))
            return false;
        std::swap(glm.res, glm.res_alt);
        return true;
    }

    bool glm_kda(int l, const LayerWeights& L, int T) {
        const int H = eng->n_head, HD = eng->kda_head_dim, DI = H * HD;
        const long long ld = (long long)glm.B * DI;
        if (!matvec_multi({{&L.Wq, glm.kproj}, {&L.Wk, glm.kproj + ld}, {&L.Wv, glm.kproj + 2 * ld}, {&L.W_f_a, glm.fa},
                           {&L.W_g_a, glm.ga}, {&L.W_beta, glm.beta}},
                          s.xn, T, P_LIN) ||
            !check(kda_conv(glm.kproj, glm.kconv, ld, glm.conv[l], L.kda_conv[0], L.kda_conv[1], L.kda_conv[2], DI,
                            eng->ssm_d_conv, T, 0),
                   "kda_conv") ||
            !check(kda_l2(glm.kconv, ld, HD, H, T, 1e-6f, 0), "kda_l2") || !produced(glm.fa, HD, T) ||
            !matvec(L.W_f_b, glm.fa, glm.gf, T, P_LIN) || !produced(glm.ga, HD, T) ||
            !matvec(L.W_g_b, glm.ga, glm.g2, T, P_LIN) ||
            !check(kda_rule(glm.S[l], glm.kconv, ld, glm.gf, L.ssm_dt, L.ssm_a, glm.beta, glm.g2, L.ssm_norm, glm.lin, H,
                            HD, eng->kda_gate_lower_bound, (float)eng->eps, T, 0),
                   "kda_rule") ||
            !produced(glm.lin, DI, T))
            return false;
        return matvec(L.Wo, glm.lin, s.proj, T, P_LIN);
    }

    // y[t][h] = W_h x[t][h] for the n_head heads (W stacks them, N rows each; x, y rows [T][H][..]): an
    // expert-indexed matvec with glm.hids as the experts, int8 when x's rows are quantized
    bool glm_heads_matvec(const QuantWeight& W, const float* x, float* y, int N, int T) {
        const int H = eng->n_head, K = W.K;
        prof.bytes[P_ATTN] += (double)W.row_bytes * W.N;
        const bool q8 = q8_src == x && q8_k == K && q8_t == T * H && qmatvec_q8_supported(W.type, K);
        const hipError_t e = q8 ? qmatvec_launch_q8_id(W.type, W.data, W.row_bytes, glm.hids, H, 1, &s.q8, y, N, K, T, 0)
                                : qmatvec_launch_id(W.type, W.data, W.row_bytes, glm.hids, H, 1, x, y, N, K, T, 0);
        return check(e, "per-head matvec");
    }

    // Sparse MLA attention of T tokens (glm.qabs -> glm.olat), GLM_MLA_ROWS tokens a launch (the partials' room)
    bool glm_attend(const float* lat, int T) {
        const int H = eng->n_head, KL = eng->kv_lora, R = GlmState::GLM_MLA_ROWS;
        for (int t0 = 0; t0 < T; t0 += R) {
            const int n = std::min(R, T - t0);
            const size_t o = (size_t)t0 * H * KL;
            if (!check(glm_mla_attn(glm.qabs + o, lat, glm.sel + (size_t)t0 * glm.ld_sel, glm.ld_sel, glm.nsel + t0,
                                    glm.mla_ml, glm.mla_acc, glm.olat + o, H, n, KL, 1.0f / sqrtf((float)eng->k_mla), 0),
                       "glm_mla_attn"))
                return false;
        }
        return true;
    }

    bool glm_mla(int l, const LayerWeights& L, int pos0, int T) {
        const int H = eng->n_head, QL = eng->q_lora, KL = eng->kv_lora, KM = eng->k_mla, VM = eng->v_mla;
        const int IH = eng->ix_heads, ID = eng->ix_dim, KP = eng->ix_kpool;
        const float eps = (float)eng->eps;
        // the projections of the normed input: q_a, kv_a and the indexer's key, pool gate (straight into its cache
        // rows) and head weights
        float* ig = L.ix_full ? glm.ig[l] + (size_t)pos0 * ID : nullptr;
        if (L.ix_full ? !matvec_multi({{&L.W_q_a, glm.qa}, {&L.W_kv_a, glm.kva}, {&L.W_ix_k, glm.ikraw},
                                       {&L.W_ix_gate, ig}, {&L.W_ix_proj, glm.iw}},
                                      s.xn, T, P_ATTN)
                      : !matvec_pair(L.W_q_a, L.W_kv_a, s.xn, glm.qa, glm.kva, T, P_ATTN))
            return false;
        const qmatvec_q8* qq = QL % 256 == 0 ? q8_for(QL, T) : nullptr;  // (add_rmsnorm quantizes 256-value rows)
        if (!check(gpu_add_rmsnorm(glm.qa, nullptr, glm.qa, L.q_a_norm, glm.qr, QL, T, eps, qq, 0), "rmsnorm (q_a)"))
            return false;
        if (qq) mark(glm.qr, QL, T, qq);
        else if (!produced(glm.qr, QL, T)) return false;
        if (L.ix_full ? !matvec_pair(L.W_q_b, L.W_ix_q_b, glm.qr, glm.q, glm.iq, T, P_ATTN)
                      : !matvec(L.W_q_b, glm.qr, glm.q, T, P_ATTN))
            return false;
        float* lat = glm.latent[l];
        if (!check(gpu_add_rmsnorm(glm.kva, nullptr, glm.kva, L.kv_a_norm, lat + (size_t)pos0 * KL, KL, T, eps, nullptr, 0),
                   "rmsnorm (kv_a)"))
            return false;
        if (L.ix_full) {  // the indexer: keys, the pools completed by these tokens, scores, the selection
            const int j0 = pos0 / KP, j1 = (pos0 + T) / KP;  // pools [j0, j1) complete within pos0 .. pos0 + T - 1
            if (!check(glm_layernorm(glm.ikraw, L.ix_k_norm, L.ix_k_norm_b, glm.ik[l] + (size_t)pos0 * ID, ID, T,
                                     eng->ln_eps, 0),
                       "glm_layernorm") ||
                !check(glm_pool(glm.ik[l], glm.ig[l], glm.ape[l], glm.pooled[l], j0, j1 - j0, KP, ID, 0), "glm_pool"))
                return false;
            const float ws = 1.0f / sqrtf((float)(ID * IH));
            for (int t0 = 0; t0 < T; t0 += glm.sc_rows) {  // the score rows a pass holds
                const int n = std::min(glm.sc_rows, T - t0);
                if (!check(glm_index_score(glm.iq + (size_t)t0 * IH * ID, glm.iw + (size_t)t0 * IH, glm.pooled[l],
                                           glm.score, glm.np, pos0 + t0, n, KP, IH, ID, ws, 0),
                           "glm_index_score") ||
                    !check(glm_index_select(glm.score, glm.np, glm.sel + (size_t)t0 * glm.ld_sel, glm.ld_sel,
                                            glm.nsel + t0, pos0 + t0, n, KP, eng->ix_topk / KP, eng->ix_select_tail, 0),
                           "glm_index_select"))
                    return false;
            }
        }  // else: the selection the MLA layer before it left in glm.sel
        // q absorbed into the latent per head (k_b), attention over the selected latents, out of it per head (v_b):
        // [T][H][..] rows throughout, the heads as the "experts" of an expert-indexed matvec (one launch each)
        if (!produced(glm.q, KM, T * H) || !glm_heads_matvec(L.W_k_b, glm.q, glm.qabs, KL, T) ||
            !glm_attend(lat, T) ||
            !produced(glm.olat, KL, T * H) || !glm_heads_matvec(L.W_v_b, glm.olat, glm.o, VM, T) ||
            !produced(glm.o, H * VM, T))
            return false;
        return matvec(L.Wo, glm.o, s.proj, T, P_ATTN);
    }

    // The experts of this layer that are not registered with the GPU (cpu_ids: slot, expert), on the CPU's threads
    // while the GPU runs what is queued; then their rows of s.moe_down, once the GPU has written its own
    std::vector<unsigned char> on_gpu;
    std::vector<std::pair<int, int>> cpu_ids;
    std::vector<float> cpu_out, cpu_work, cpu_d;
    std::vector<int8_t> cpu_q;
    bool glm_cpu_experts(const LayerWeights& L, int T) {
        const int E = eng->n_embd, NE = eng->n_expert, FE = eng->n_ff_exp, NU = eng->n_expert_used;
        const auto t0 = std::chrono::steady_clock::now();
        const int n = (int)cpu_ids.size();
        const size_t wk = (size_t)4 * FE;
        cpu_out.resize((size_t)n * E);
        cpu_work.resize((size_t)n * wk);
        cpu_q.resize((size_t)T * E);
        cpu_d.resize((size_t)T * (E / 32));
        std::vector<unsigned char> tok(T, 0);
        for (const auto& c : cpu_ids) tok[c.first / NU] = 1;
        for (int t = 0; t < T; ++t)  // s.xn as the GPU quantized it (current: the queue was drained after it)
            if (tok[t]) cpu_q8_0_quantize(s.xn + (size_t)t * E, E, cpu_q.data() + (size_t)t * E, cpu_d.data() + (size_t)t * (E / 32));
        const size_t eg = L.We_gate.row_bytes * (size_t)(L.We_gate.N / NE), ed = L.We_down.row_bytes * (size_t)(L.We_down.N / NE);
        // what of them is not in memory: read ahead, all at once (faults alone read a 2 MB folio at a time, ~1 GB/s
        // of a disk that gives 6)
        const uintptr_t pg = (uintptr_t)sysconf(_SC_PAGESIZE);
        auto ahead = [&](const void* p, size_t len) {
            const uintptr_t b = (uintptr_t)p / pg * pg;
            (void)madvise((void*)b, (uintptr_t)p + len - b, MADV_WILLNEED);
        };
        // by expert: an expert's weights are read once for all the tokens of the batch routed to it (a prefill
        // batch reads each ~13 MB expert once, not once a token: 16 threads streaming it per token are bound by
        // the memory's bandwidth, 0.49 ms an expert of a token against 0.06)
        std::vector<int> ord(n), g0;
        for (int i = 0; i < n; ++i) ord[i] = i;
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return cpu_ids[a].second < cpu_ids[b].second; });
        for (int i = 0; i < n; ++i)  // groups of at most 64 tokens (their activations stay in the core's cache)
            if (i == 0 || cpu_ids[ord[i]].second != cpu_ids[ord[i - 1]].second || i - g0.back() >= 64) g0.push_back(i);
        g0.push_back(n);
        for (size_t gi = 0; gi + 1 < g0.size(); ++gi) {  // (once an expert, not once a token of it: a call walks 1,088 pages)
            const int e = cpu_ids[ord[g0[gi]]].second;
            if (gi > 0 && e == cpu_ids[ord[g0[gi - 1]]].second) continue;
            ahead((const char*)L.We_gate.data + e * eg, eg);
            ahead((const char*)L.We_up.data + e * eg, eg);
            ahead((const char*)L.We_down.data + e * ed, ed);
        }
        cpu_parallel_for((int)g0.size() - 1, [&](int gi) {
            const int a = g0[gi], m = g0[gi + 1] - a, e = cpu_ids[ord[a]].second;
            if (m == 1) {
                const int i = ord[a], t = cpu_ids[i].first / NU;
                cpu_expert_ffn((const char*)L.We_gate.data + e * eg, (const char*)L.We_up.data + e * eg, L.We_gate.row_bytes,
                               (const char*)L.We_down.data + e * ed, L.We_down.row_bytes, FE, E, cpu_q.data() + (size_t)t * E,
                               cpu_d.data() + (size_t)t * (E / 32), L.swiglu_limit, cpu_out.data() + (size_t)i * E,
                               cpu_work.data() + (size_t)i * wk);
                return;
            }
            std::vector<const int8_t*> qp(m);
            std::vector<const float*> dp(m);
            std::vector<float*> op(m);
            for (int k = 0; k < m; ++k) {
                const int i = ord[a + k], t = cpu_ids[i].first / NU;
                qp[k] = cpu_q.data() + (size_t)t * E;
                dp[k] = cpu_d.data() + (size_t)t * (E / 32);
                op[k] = cpu_out.data() + (size_t)i * E;
            }
            cpu_expert_ffn_batch((const char*)L.We_gate.data + e * eg, (const char*)L.We_up.data + e * eg,
                                 L.We_gate.row_bytes, (const char*)L.We_down.data + e * ed, L.We_down.row_bytes, FE, E, m,
                                 qp.data(), dp.data(), L.swiglu_limit, op.data());
        });
        if (!sync()) return false;
        for (int i = 0; i < n; ++i) {
            memcpy(s.moe_down + (size_t)cpu_ids[i].first * E, cpu_out.data() + (size_t)i * E, (size_t)E * sizeof(float));
            s.ids[cpu_ids[i].first] = cpu_ids[i].second;
        }
        eng->pager->st_cpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        cpu_ids.clear();
        return true;
    }

    bool glm_ffn(const LayerWeights& L, int T) {
        const int E = eng->n_embd, NE = eng->n_expert, NU = eng->n_expert_used, FE = eng->n_ff_exp, FF = L.W_gate.N;
        bool gpu_experts = true;
        cpu_ids.clear();
        // the dense FFN, or the shared expert: from s.xn's int8 form before anything else is quantized
        if (!matvec_pair(L.W_gate, L.W_up, s.xn, s.ffg, s.ffu, T, P_FFN)) return false;
        if (L.moe && (!matvec(L.W_router, s.xn, s.r_logits, T, P_FFN) ||
                      !check(gpu_moe_router_sigmoid(s.r_logits, L.exp_probs_b, s.ids, s.wts, NE, NU,
                                                    eng->expert_weights_norm, eng->expert_weights_scale, T, 0),
                             "moe_router_sigmoid")))
            return false;
        bool grouped = false;
        if (L.moe) {
            // experts registered on demand: those the router chose, before anything reads them (the router's ids
            // are needed here, so the queue is drained: nothing then reads an expert the pager releases)
            if (eng->pager && !eng->pager->all_registered()) {
                if (!sync()) return false;
                on_gpu.assign((size_t)T * NU, 0);
                const bool ok = eng->pager->evict ? eng->pager->use(L.pg_unit, 3, NE, s.ids, T * NU)
                                                  : eng->pager->acquire(L.pg_unit, 3, NE, s.ids, T * NU, on_gpu.data());
                if (!ok) {
                    qwen_set_error("glm5-next: an expert could not be registered");
                    return false;
                }
                // (acquire: 1 = on the GPU) the others' slots: on the CPU, their ids kept in cpu_ids; the GPU
                // computes an expert it has in their place (the token's first, else the batch's), overwritten below
                if (!eng->pager->evict) {
                    int any = -1;
                    for (int i = 0; i < T * NU && any < 0; ++i)
                        if (on_gpu[i]) any = s.ids[i];
                    cpu_ids.clear();
                    for (int t = 0; t < T; ++t) {
                        int mine = any;
                        for (int j = 0; j < NU; ++j)
                            if (on_gpu[t * NU + j]) { mine = s.ids[t * NU + j]; break; }
                        for (int j = 0; j < NU; ++j) {
                            const int i = t * NU + j;
                            if (on_gpu[i]) continue;
                            cpu_ids.push_back({i, s.ids[i]});
                            if (mine >= 0) s.ids[i] = mine;
                        }
                    }
                    gpu_experts = any >= 0;
                }
            }
            grouped = T >= 8 || inv;
            if (grouped) {
                s.g_tile = std::min(qmatvec_id_batch_tile(L.We_gate.type, FE, E), qmatvec_id_batch_tile(L.We_down.type, E, FE));
                if (!check(gpu_moe_group(s.ids, T, NU, NE, s.g_tile, s.g_tok, s.g_pair, s.g_ntiles, s.g_tile_e,
                                         s.g_tile_start, s.g_tile_n, 0),
                           "moe_group"))
                    return false;
            }
            if (gpu_experts &&
                (!matvec_id_gate_up(L.We_gate, L.We_up, s.xn, s.moe_g, s.moe_u, FE, T, grouped, P_FFN) ||
                 !check(glm_swiglu_clamp(s.moe_g, s.moe_u, s.moe_act, T * NU, FE, L.swiglu_limit, 0), "swiglu (experts)") ||
                 !produced(s.moe_act, FE, T * NU) || !matvec_id(L.We_down, s.moe_act, 1, s.moe_down, E, T, grouped, P_FFN)))
                return false;
        }
        if (!check(glm_swiglu_clamp(s.ffg, s.ffu, s.act, T, FF, L.swiglu_limit_sh, 0), "swiglu") ||
            !produced(s.act, FF, T) || !matvec(L.W_down, s.act, L.moe ? s.sh_out : s.proj, T, P_FFN))
            return false;
        if (!cpu_ids.empty() && !glm_cpu_experts(L, T)) return false;
        return !L.moe || check(gpu_moe_combine_scaled(s.moe_down, s.wts, s.sh_out, nullptr, nullptr, nullptr, s.proj, NU,
                                                      E, T, 0),
                               "moe_combine");
    }

    // INFERENCE_CPU_ONLY: the CPU pass (glm5_ref.h in its fast mode), which keeps its own state; one sequence.
    // A position before the last one (a kept prompt prefix) replays the tokens up to it: no state checkpoints yet
    Glm5Ref* cpu_ref = nullptr;
    std::vector<int> cpu_hist;
    int forward_glm5_cpu(const int* tokens, int T, int pos0, float* logits_out) {
        if (!cpu_ref) {
            cpu_ref = new Glm5Ref(eng);
            cpu_ref->fast = true;
        }
        if (pos0 > (int)cpu_hist.size()) { qwen_set_error("glm5-next on the CPU: position %d after %zu", pos0, cpu_hist.size()); return -1; }
        if (!sync()) return -1;  // (the logits buffer is the GPU path's)
        if (pos0 < (int)cpu_hist.size()) {
            cpu_ref->reset();
            cpu_hist.resize(pos0);
            for (int p = 0; p < pos0; ++p) cpu_ref->forward(cpu_hist[p], p, nullptr);
        }
        for (int t = 0; t < T; ++t) {
            if (tokens[t] < 0 || tokens[t] >= eng->vocab_size) { qwen_set_error("token %d out of range", tokens[t]); return -1; }
            cpu_ref->forward(tokens[t], pos0 + t, t == T - 1 ? s.logits : nullptr);
            cpu_hist.push_back(tokens[t]);
        }
        if (logits_out) memcpy(logits_out, s.logits, sizeof(float) * eng->vocab_size);
        return 0;
    }

    int forward_glm5(const int* tokens, int T, int pos0, float* logits_out) {
        const int E = eng->n_embd, V = eng->vocab_size, HC = eng->hc_mult;
        if (bat || spec_mid || all_out) { qwen_set_error("glm5-next: batched sequences / drafts not supported yet"); return -1; }
        if (pos0 + T > glm.n_ctx) { qwen_set_error("positions %d..%d past the context", pos0, pos0 + T - 1); return -1; }
        if (!glm.rows_mem.reserve(pos0 + T)) {
            qwen_set_error("GLM-5.3 state: registering its rows failed");
            return -1;
        }
        prof.start();
        if (!sync()) return -1;  // the CPU writes the streams below
        for (int t = 0; t < T; ++t) {
            if (tokens[t] < 0 || tokens[t] >= V) { qwen_set_error("token %d out of range", tokens[t]); return -1; }
            float* r = glm.res + (size_t)t * HC * E;
            if (dbg_res_in) {
                memcpy(r, dbg_res_in + (size_t)t * HC * E, sizeof(float) * HC * E);
                continue;
            }
            if (qt_to_float(eng->token_embd.type, eng->token_embd.row(tokens[t]), r, E) != 0) {
                qwen_set_error("cannot decode token_embd type %d", eng->token_embd.type);
                return -1;
            }
            for (int h = 1; h < HC; ++h) memcpy(r + (size_t)h * E, r, sizeof(float) * E);
        }
        if (pos0 == 0 && !check(glm.reset(eng), "GLM state reset")) return -1;
        prof.lap(P_EMBED);
        const int l0 = dbg_res_in ? dbg_l0 : 0, l1 = dbg_res_in ? dbg_l1 : eng->n_layer;
        for (int l = l0; l < l1; ++l) {
            const LayerWeights& L = eng->layers[l];
            const ProfCat c = L.kind == LAYER_KDA ? P_LIN : P_ATTN;
            if (!glm_hc_in(L.hcs_attn, L.attn_norm, T, c) ||
                !(L.kind == LAYER_KDA ? glm_kda(l, L, T) : glm_mla(l, L, pos0, T)) || !glm_hc_out(T) || !section(c) ||
                !glm_hc_in(L.hcs_ffn, L.ffn_norm, T, P_FFN) || !glm_ffn(L, T) || !glm_hc_out(T) || !section(P_FFN))
                return -1;
            if (layer_cb) {  // the streams after the layer, per token
                if (!sync()) return -1;
                for (int t = 0; t < T; ++t) layer_cb(l, pos0 + t, glm.res + (size_t)t * HC * E, HC * E, layer_cb_user);
                prof.start();
            }
        }
        if (dbg_res_in) return sync() ? 0 : -1;
        // the final mixer: the mean of the streams, output_norm
        if (!check(glm_hc_mean(glm.res, glm.blk, E, T, 0), "glm_hc_mean")) return -1;
        const qmatvec_q8* q = q8_for(E, T);
        if (!check(gpu_add_rmsnorm(glm.blk, nullptr, glm.blk, eng->output_norm, s.xn, E, T, (float)eng->eps, q, 0),
                   "output_norm"))
            return -1;
        mark(s.xn, E, T, q);
        if (lm_head(T, nullptr) != 0) return -1;
        if (logits_out) memcpy(logits_out, s.logits, sizeof(float) * V);
        return 0;
    }

    // ------------------------------------------------------------ hyper-connections (qwen4exp)

    // Combine the block output cur (none: just normalize) into the residual streams with the stream weights in
    // s.inj, then the mixer's per-stream RMSNorm with gamma w into s.hxn (quantized for the down / inject matvecs)
    bool hc_norm(const float* cur, const float* w, int T) {
        const int HCD = eng->n_hc * eng->n_embd;
        const qmatvec_q8* q = q8_for(HCD, T);
        if (!check(gpu_hc_norm(s.res, s.res_alt, cur, s.inj, w, s.hxn, eng->n_embd, eng->n_hc, T, (float)eng->eps, q, 0),
                   "hc_norm"))
            return false;
        if (cur) std::swap(s.res, s.res_alt);
        mark(s.hxn, HCD, T, q);
        return true;
    }

    // The rest of a mixer, from s.hxn: the block input in s.xn (quantized), and s.inj when M has an inject
    bool hc_mix(const HcMix& M, int T, ProfCat c) {
        const int E = eng->n_embd, HC = eng->n_hc, R = eng->hc_rank;
        const auto pad = hc_up_pad.find(&M);
        const QuantWeight& U = pad != hc_up_pad.end() ? pad->second : M.up;
        const qmatvec_q8* ql = q8_for(U.K, T, true);
        if (!(M.inject.data ? matvec_pair(M.down, M.inject, s.hxn, s.hlo, s.inj, T, c)
                            : matvec(M.down, s.hxn, s.hlo, T, c)))
            return false;
        // SiLU, padding and quantizing in the matvec (one token; a 2..4-token version, every workgroup quantizing
        // all rows, was slower than hc_lowrank + the few-token matvec)
        if (T == 1 && !inv && ql && qmatvec_q8_lr_supported(U.type, U.K)) {
            prof.bytes[c] += (double)U.row_bytes * U.N;
            if (!check(qmatvec_launch_q8_lr(U.type, U.data, U.row_bytes, s.hlo, R, U.K, 1.0f / (float)HC, s.hgate,
                                            U.N, 0),
                       "hc up (fused)"))
                return false;
        } else {
            if (!check(gpu_hc_lowrank(s.hlo, s.hlo_pad, R, U.K, T, HC, ql, 0), "hc_lowrank")) return false;
            mark(s.hlo_pad, U.K, T, ql);
            if (!matvec(U, s.hlo_pad, s.hgate, T, c)) return false;
        }
        // QWEN_DUMP_HC=1: the first hyper-connection mix of a prefill (layer 0's attention): the normed streams s.hxn and
        // the gate s.hgate, [T][HCD] floats each, to $QWEN_DUMP_DIR as hc_hxn.f32 and hc_gate.f32
        static bool hcdumped = false;
        if (getenv("QWEN_DUMP_HC") && !hcdumped && T > 1 && !bat) {
            hcdumped = true;
            if (!sync()) return false;
            const char* dir = getenv("QWEN_DUMP_DIR") ? getenv("QWEN_DUMP_DIR") : ".";
            if (FILE* f = fopen((std::string(dir) + "/hc_hxn.f32").c_str(), "wb")) {
                fwrite(s.hxn, sizeof(float), (size_t)T * U.N, f);
                fclose(f);
            }
            if (FILE* f = fopen((std::string(dir) + "/hc_gate.f32").c_str(), "wb")) {
                fwrite(s.hgate, sizeof(float), (size_t)T * U.N, f);
                fclose(f);
            }
            if (FILE* f = fopen((std::string(dir) + "/hc_pre.f32").c_str(), "wb")) {  // the down projection, before SiLU
                fwrite(s.hlo, sizeof(float), (size_t)T * eng->hc_rank, f);
                fclose(f);
            }
            if (FILE* f = fopen((std::string(dir) + "/hc_lo.f32").c_str(), "wb")) {  // SiLU(pre / HC), the up projection's input
                fwrite(s.hlo_pad, sizeof(float), (size_t)T * U.K, f);
                fclose(f);
            }
        }
        const qmatvec_q8* q = q8_for(E, T);
        if (!check(gpu_hc_mix(s.hxn, s.hgate, s.xn, E, HC, T, q, 0), "hc_mix")) return false;
        mark(s.xn, E, T, q);
        return true;
    }

    // The PLE rows of T tokens at pos0 (CPU): each token's n-gram hash rows, decoded into s.ple_emb, and the
    // token history in rs.ple_hist advanced. As llama.cpp's llm_graph_input_ple::set_input: positions before the
    // sequence start read as EOS, and an EOS among a token's predecessors hides the ones before it.
    bool ple_rows(const int* tokens, int T, int pos0) {
        if (bat) {  // a batch of sequences: each row one token after its own sequence's history
            for (int r = 0; r < T; ++r) {
                use_seq(r);
                if (!ple_rows(tokens + r, 1, bat[r].pos, r)) return false;
            }
            return true;
        }
        return ple_rows(tokens, T, pos0, 0);
    }

    // ple_rows for T tokens into rows row0 .. of s.ple_emb. Two passes: the rows' indices (the n-gram hashes), then
    // the rows decoded (a 512-token prefill chunk of Qwen3.8-Flash reads 8192 of its 50.7 GiB table)
    bool ple_rows(const int* tokens, int T, int pos0, int row0) {
        const int NG = eng->ple_ngram, PER = eng->ple_per_ngram, PD = eng->ple_dim, E = eng->n_embd;
        const int64_t eos = eng->ple_eos;
        int32_t* hist = rs.ple_hist;  // NG - 1 tokens before this batch, most recent last
        if (pos0 == 0)
            for (int i = 0; i < NG - 1; ++i) hist[i] = (int32_t)eos;
        const int H = (NG - 1) * PER;
        ple_idx.resize((size_t)T * H);
        for (int t = 0; t < T; ++t) {
            int64_t ctx[8];
            ctx[0] = tokens[t];
            bool cut = false;
            for (int k = 1; k < NG; ++k) {
                const int j = t - k;
                ctx[k] = cut ? eos : j >= 0 ? tokens[j] : hist[NG - 1 + j];
                if (ctx[k] == eos) cut = true;
            }
            for (int n = 2; n <= NG; ++n) {
                uint64_t mixed = (uint64_t)ctx[0] * eng->ple_mult[0];
                for (int k = 1; k < n; ++k) mixed ^= (uint64_t)ctx[k] * eng->ple_mult[k];
                for (int g = 0; g < PER; ++g) {
                    const int h = (n - 2) * PER + g;
                    ple_idx[(size_t)t * H + h] = mixed % eng->ple_vocab[h] + eng->ple_offset[h];
                }
            }
        }
        // decoded on up to ple_threads threads: a cold row's read blocks only its thread, so the NVMe gets a queue
        // of them (Qwen3.8-Flash, cold rows: 77 us a row one at a time, 6.5 us on 16 threads), and a cached
        // table's decode runs in parallel too. Few rows (a decode step's 16): this thread
        const size_t nrow = ple_idx.size();
        std::atomic<bool> bad{false};
        auto decode = [&](size_t i0, size_t i1) {
            for (size_t i = i0; i < i1; ++i) {
                const size_t t = i / H, h = i % H;
                if (qt_to_float(eng->ple_table.type, eng->ple_table.row((int)ple_idx[i]),
                                s.ple_emb + (size_t)(row0 + t) * E + h * PD, PD) != 0)
                    bad = true;
            }
        };
        const int nt = nrow >= 256 ? std::min<int>(ple_threads, (int)(nrow / 64)) : 1;
        if (nt <= 1) {
            decode(0, nrow);
        } else {
            std::vector<std::thread> th;
            th.reserve(nt - 1);
            for (int k = 1; k < nt; ++k) th.emplace_back(decode, nrow * k / nt, nrow * (k + 1) / nt);
            decode(0, nrow / nt);
            for (std::thread& x : th) x.join();
        }
        if (bad) {
            qwen_set_error("cannot decode per_layer_token_embd type %d", eng->ple_table.type);
            return false;
        }
        // the last NG - 1 tokens of (history, batch); a verify pass also keeps them after its first token
        std::vector<int32_t> all(hist, hist + NG - 1);
        all.insert(all.end(), tokens, tokens + T);
        if (spec_mid)  // the history after token j of a verify pass
            for (int j = 0; j + 1 < T && j < SPEC_MAX_DRAFTS; ++j)
                if (rs_mid[j].ple_hist) memcpy(rs_mid[j].ple_hist, all.data() + 1 + j, sizeof(int32_t) * (NG - 1));
        memcpy(hist, all.data() + all.size() - (NG - 1), sizeof(int32_t) * (NG - 1));
        return true;
    }

    // PLE on layer l: residual streams += gated value + SiLU(dilated conv of its grouped norm), from s.ple_emb
    bool ple(int l, const LayerWeights& L, int T) {
        const int E = eng->n_embd, HC = eng->n_hc;
        const deltanet_mid_states mp = mids(&RecurrentState::ple, l, T);
        if (!produced(s.ple_emb, E, T) ||
            !matvec_pair(L.ple_key, L.ple_value, s.ple_emb, s.ple_key, s.ple_val, T, P_LIN) ||
            !check(gpu_ple_gate(s.ple_key, s.ple_val, s.res, L.ple_norm_key, L.ple_norm_query, L.ple_norm_conv,
                                s.ple_gated, s.ple_normed, E, HC, T, (float)eng->eps, 0),
                   "ple_gate"))
            return false;
        // the conv on its input history: a batch of sequences (bat) row by row, each on its own sequence's
        for (int r = 0; r < (bat ? T : 1); ++r) {
            if (bat) use_seq(r);
            const size_t o = (size_t)r * HC * E;
            if (!check(gpu_ple_conv(s.ple_normed + o, s.ple_gated + o, s.res + o, rs.ple[l], L.ple_conv1d, HC * E,
                                    bat ? 1 : T, eng->ple_conv, eng->ple_ngram, spec_mid ? &mp : nullptr, 0),
                       "ple_conv"))
                return false;
        }
        return true;
    }

    // forward() for hyper-connection models: the residual is n_hc streams; each block reads a mixer's output and
    // its result is combined back into every stream (llama.cpp qwen4exp graph)
    // Tests (qwen_model_run_layers): start from res_in instead of the embeddings, run layers [l0, l1) only, no
    // LM head
    const float* dbg_res_in = nullptr;
    int dbg_l0 = 0, dbg_l1 = -1;

    int forward_hc(const int* tokens, int T, int pos0, float* logits_out) {
        const int E = eng->n_embd, HC = eng->n_hc, HCD = HC * E;
        const int l0 = dbg_res_in ? dbg_l0 : 0, l1 = dbg_res_in ? dbg_l1 : eng->n_layer;
        kvc_cur = bat ? nullptr : eng->kvc;  // (a batch: each row's own sequence's, use_seq)
        prof.start();
        if (eng->ple_table.data && (pos0 > 0 || bat) && !sync()) return -1;  // a queued state restore may set ple_hist
        // a prompt's image overrides, as forward takes them (this path is every hyper-connection model: the 35B's
        // image rows went unread until this check was here)
        int64_t g0 = 0;
        const int mm_on = setup_mm(pos0, T, g0);
        if (mm_on < 0) return -1;
        for (int t = 0; t < T; ++t) {
            if (tokens[t] < 0 || tokens[t] >= eng->vocab_size) { qwen_set_error("token %d out of range", tokens[t]); return -1; }
            float* r = s.res + (size_t)t * HCD;  // every stream starts as the embedding
            if (mm_on && mm_use[g0 + t]) {  // an image row: the caller's embedding
                memcpy(r, mm_row(g0 + t), sizeof(float) * E);
            } else if (qt_to_float(eng->token_embd.type, eng->token_embd.row(tokens[t]), r, E) != 0) {
                qwen_set_error("cannot decode token_embd type %d", eng->token_embd.type);
                return -1;
            }
            for (int c = 1; c < HC; ++c) memcpy(r + (size_t)c * E, r, sizeof(float) * E);
        }
        if (dbg_res_in) memcpy(s.res, dbg_res_in, sizeof(float) * (size_t)T * HCD);
        // QWEN_DUMP_EMB=1: on the first forward from position 0, write the residual streams right after the embedding
        // (the fork's hc_init: [T][HC][E] floats) to $QWEN_DUMP_DIR/emb.f32
        static bool edumped = false;
        if (getenv("QWEN_DUMP_EMB") && !edumped && pos0 == 0 && !bat) {
            edumped = true;
            if (!sync()) return -1;
            const char* dir = getenv("QWEN_DUMP_DIR") ? getenv("QWEN_DUMP_DIR") : ".";
            if (FILE* f = fopen((std::string(dir) + "/emb.f32").c_str(), "wb")) {
                fwrite(s.res, sizeof(float), (size_t)T * HCD, f);
                fclose(f);
            }
        }
        // The reset (a GPU memset) also clears ple_hist, which the CPU writes next: wait for it
        if (pos0 == 0 && !bat && (!check(rs.reset(), "recurrent state reset") || (eng->ple_table.data && !sync())))
            return -1;
        if (eng->ple_table.data && !ple_rows(tokens, T, pos0)) return -1;
        prof.lap(P_EMBED);

        const bool per_layer = layer_cb || qwen_debug();
        // QWEN_DUMP_LAYER=<layer>: on the first forward from position 0, write that layer's block outputs: s.proj after
        // its attention or DeltaNet block (blk_attn.f32) and after its FFN (blk_ffn.f32), [T][E] floats, to $QWEN_DUMP_DIR
        static const char* bdump = getenv("QWEN_DUMP_LAYER");
        static bool bdumped = false;
        auto dump_block = [&](int dl, const char* file, const float* p) {
            if (!sync()) return false;
            const char* dir = getenv("QWEN_DUMP_DIR") ? getenv("QWEN_DUMP_DIR") : ".";
            if (FILE* f = fopen((std::string(dir) + "/" + file).c_str(), "wb")) {
                fwrite(p, sizeof(float), (size_t)T * eng->n_embd, f);
                fclose(f);
            }
            fprintf(stderr, "QWEN_DUMP_LAYER %d: %s, %d rows\n", dl, file, T);
            return true;
        };
        for (int l = l0; l < l1; ++l) {
            const LayerWeights& L = eng->layers[l];
            const bool attn = L.kind == LAYER_FULL_ATTN;
            const ProfCat pc = attn ? P_ATTN : P_LIN;
            if (L.ple && !ple(l, L, T)) return -1;
            if ((l == l0 || L.ple) && !hc_norm(nullptr, L.hc_attn.norm, T)) return -1;
            if (!hc_mix(L.hc_attn, T, pc) || !(attn ? full_attention(L, pos0, T) : linear_attention(l, L, T)) ||
                !section(pc))
                return -1;
            const bool bdo = bdump && !bdumped && pos0 == 0 && atoi(bdump) == l;
            if (bdo && !dump_block(l, "blk_attn.f32", s.proj)) return -1;
            const float* next = l + 1 < eng->n_layer ? eng->layers[l + 1].hc_attn.norm : eng->hc_head.norm;
            if (!hc_norm(s.proj, L.hc_ffn.norm, T) || !hc_mix(L.hc_ffn, T, P_FFN) || !ffn_core(L, T)) return -1;
            if (bdo && !dump_block(l, "blk_ffn.f32", s.proj)) return -1;
            if (bdo) bdumped = true;
            if (!hc_norm(s.proj, next, T) || !section(P_FFN)) return -1;
            if (per_layer) {
                if (!sync()) return -1;
                for (int t = 0; t < T; ++t) {
                    const float* xt = s.res + (size_t)t * HCD;
                    if (layer_cb) layer_cb(l, pos0 + t, xt, HCD, layer_cb_user);
                    if (qwen_debug()) {
                        double ss = 0.0;
                        for (int i = 0; i < HCD; ++i) ss += (double)xt[i] * xt[i];
                        fprintf(stderr, "[qwen] pos %d blk %2d %-6s rms(res)=%.5g res[0..3]=%.5g %.5g %.5g %.5g\n",
                                pos0 + t, l, attn ? "attn" : "linear", sqrt(ss / HCD), xt[0], xt[1], xt[2], xt[3]);
                    }
                }
                prof.start();
            }
        }
        if (dbg_res_in) return sync() ? 0 : -1;
        if (bat) return hc_mix(eng->hc_head, T, P_HEAD) ? lm_head_seqs(T) : -1;
        const bool track = eng->mtp && mtp_track(pos0, T);
        if (!hc_mix(eng->hc_head, T, P_HEAD) || lm_head(T, logits_out) != 0) return -1;
        return track && !mtp_process(tokens, T, pos0) ? -1 : 0;
    }

    // ------------------------------------------------------------ MTP draft head (qwen4exp nextn sidecar)
    //
    // The head's row at position p is (token p, the main model's residual streams at p - 1). Every main forward
    // keeps its streams (mtp_h: row 0 = position pos0 - 1, carried from the previous forward; rows 1 .. T = this
    // batch) and runs the head on its rows from mtp_pos on (no LM head), so the head's KV cache follows the
    // sequence; mtp_draft adds the row of the next, not yet decoded token and returns the head's argmax.
    inference_kv_cache_t* kvc_cur = nullptr;     // the KV cache full_attention uses (the model's or the head's)
    ShmRegion mtp_mem, mtp_pad_mem;
    float *mtp_h = nullptr, *mtp_carry = nullptr, *mtp_cat = nullptr, *mtp_logits = nullptr, *spec_logits = nullptr;
    float* mtp_chain = nullptr;                 // the head's output streams, the input of its next chained draft
    bool spec_mid = false;                      // a verify pass: keep the states after its first tokens in rs_mid
    std::vector<uint64_t> ple_idx;              // ple_rows: the batch's table rows, [token][head]
    // ple_rows' threads (PLE_THREADS; 1: one at a time, as before). More than the cores: a thread waiting for the
    // disk takes none (a table on the disk, tools/gen_qwen4exp_tiny.py TINY_PLE_HEAD_ROWS=5500000, 64 wikitext
    // chunks cold: 2,140 tok/s on 1 thread, 6,170 on 16, 6,890 on 32; cached 7,980 / 8,380 / 8,000)
    const int ple_threads = getenv("PLE_THREADS") ? std::max(1, atoi(getenv("PLE_THREADS"))) : 32;
    int spec_n = 0;                            // tokens of the last verify pass (0: none)
    RecurrentState rs_mid[SPEC_MAX_DRAFTS];     // rs_mid[j]: the state after token j of a verify pass

    // The rollback points of layer l's state array `a` for a pass of T tokens (none outside a verify pass)
    deltanet_mid_states mids(std::vector<float*> RecurrentState::*a, int l, int T) const {
        deltanet_mid_states m = {{nullptr, nullptr, nullptr}};
        if (spec_mid)
            for (int j = 0; j + 1 < T && j < SPEC_MAX_DRAFTS; ++j) m.p[j] = (rs_mid[j].*a)[l];
        return m;
    }
    int mtp_carry_pos = -1;                     // position of the streams in mtp_carry (-1: none)
    int mtp_pos = 0;                            // the head's KV cache holds rows 0 .. mtp_pos - 1
    int mtp_h_pos0 = -1, mtp_h_n = 0;           // mtp_h: positions mtp_h_pos0 - 1 .. mtp_h_pos0 + mtp_h_n - 1
    const MtpHead* mtp_ready = nullptr;          // the head the buffers / padded copies were made for

    void mtp_free() {
        mtp_mem.free();
        mtp_pad_mem.free();
        if (mtp_ready) {
            hc_up_pad.erase(&mtp_ready->L.hc_attn);
            hc_up_pad.erase(&mtp_ready->L.hc_ffn);
            hc_up_pad.erase(&mtp_ready->hc_head);
        }
        mtp_ready = nullptr;
        mtp_h = mtp_carry = mtp_cat = mtp_logits = spec_logits = mtp_chain = nullptr;
        for (RecurrentState& r : rs_mid) r.free();
        spec_n = 0;
        mtp_carry_pos = -1;
        mtp_pos = 0;
        mtp_h_n = 0;
    }

    bool mtp_setup() {
        if (mtp_ready == eng->mtp) return true;
        mtp_free();
        const MtpHead* h = eng->mtp;
        const int E = eng->n_embd, HCD = eng->n_hc * E;
        const size_t b = (size_t)s.B;
        const size_t sizes[] = {(b + 1) * HCD, (size_t)HCD, b * HCD * 2, (size_t)eng->vocab_size,
                                (SPEC_MAX_DRAFTS + 1) * (size_t)eng->vocab_size, (size_t)HCD};
        float** const ptrs[] = {&mtp_h, &mtp_carry, &mtp_cat, &mtp_logits, &spec_logits, &mtp_chain};
        bool mids_ok = true;
        for (RecurrentState& r : rs_mid) mids_ok = mids_ok && (r.mem.base || !rs.mem.base || r.alloc(eng));
        if (!mtp_mem.alloc("/dev/shm/qwen_mtp.bin", sizes, ptrs, 6, hipExtHostRegisterCoarseGrained) || !mids_ok ||
            !pad_hc_up({&h->L.hc_attn, &h->L.hc_ffn, &h->hc_head}, mtp_pad_mem, "/dev/shm/qwen_mtp_hc_up_pad.bin")) {
            qwen_set_error("MTP head: buffers");
            mtp_free();
            return false;
        }
        mtp_ready = h;
        return true;
    }

    // Before the head of a main forward of T tokens at pos0: keep its streams after the last layer for the head
    bool mtp_track(int pos0, int T) {
        if (!mtp_setup()) return false;
        const int HCD = eng->n_hc * eng->n_embd;
        const size_t row = sizeof(float) * HCD;
        // row 0: the streams of position pos0 - 1 (zeros at the start, or when they are not known)
        if (pos0 > 0 && mtp_carry_pos == pos0 - 1) {
            if (!check(hipMemcpyAsync(mtp_h, mtp_carry, row, hipMemcpyDeviceToDevice, 0), "MTP streams")) return false;
        } else if (!check(hipMemsetAsync(mtp_h, 0, row, 0), "MTP streams")) {
            return false;
        }
        if (!check(hipMemcpyAsync(mtp_h + HCD, s.res, row * T, hipMemcpyDeviceToDevice, 0), "MTP streams") ||
            !check(hipMemcpyAsync(mtp_carry, s.res + (size_t)(T - 1) * HCD, row, hipMemcpyDeviceToDevice, 0),
                   "MTP streams"))
            return false;
        mtp_h_pos0 = pos0;
        mtp_h_n = T;
        mtp_carry_pos = pos0 + T - 1;
        if (mtp_pos > pos0) mtp_pos = std::max(pos0, std::min(mtp_pos, pos0 + T));  // rows from pos0 on change
        return true;
    }

    // After a main forward: the head's rows mtp_pos .. pos0 + T - 1 (all of them that this batch covers)
    bool mtp_process(const int* tokens, int T, int pos0) {
        const int p0 = std::max(mtp_pos, pos0), n = pos0 + T - p0;
        if (n <= 0) return true;
        // the sync: the next forward's CPU work writes buffers these kernels read
        if (!mtp_forward(tokens + (p0 - pos0), mtp_h + (size_t)(p0 - pos0) * eng->n_hc * eng->n_embd, n, p0, false) ||
            !sync())
            return false;
        mtp_pos = pos0 + T;
        return true;
    }

    // The head on T rows (tokens, streams of the positions before them) at positions pos0 ..; with logits, its LM
    // head on the last row into mtp_logits (and a sync). The rows must not exceed s.B.
    bool mtp_forward(const int* tokens, const float* h, int T, int pos0, bool logits) {
        const MtpHead& M = *eng->mtp;
        const int E = eng->n_embd, HC = eng->n_hc;
        const float eps = (float)eng->eps;
        if (T > s.B) { qwen_set_error("MTP head: %d rows (max %d)", T, s.B); return false; }
        if (!M.kvc) { qwen_set_error("MTP head: no KV cache"); return false; }
        if (pos0 + T > kv_cache_n_ctx(M.kvc)) { qwen_set_error("MTP head: position %d out of range", pos0 + T - 1); return false; }
        // e: RMSNorm(embedding) * enorm (rows decoded on the CPU into s.x; the GPU is done with s.x here)
        for (int t = 0; t < T; ++t)
            if (tokens[t] < 0 || tokens[t] >= eng->vocab_size ||
                qt_to_float(M.token_embd.type, M.token_embd.row(tokens[t]), s.x + (size_t)t * E, E) != 0) {
                qwen_set_error("MTP head: token %d", tokens[t]);
                return false;
            }
        kvc_cur = M.kvc;
        const bool ok =
            check(gpu_add_rmsnorm(s.x, nullptr, s.x, M.enorm, s.xn, E, T, eps, nullptr, 0), "MTP enorm") &&
            // h: per-stream RMSNorm * hnorm, then [e | h] per stream through eh_proj: the block's residual streams
            check(gpu_hc_norm(h, nullptr, nullptr, nullptr, M.hnorm, s.hxn, E, HC, T, eps, nullptr, 0), "MTP hnorm") &&
            check(gpu_mtp_concat(s.xn, s.hxn, mtp_cat, E, HC, T, 0), "MTP concat") &&
            matvec(M.eh_proj, mtp_cat, s.res, T * HC, P_HEAD) &&  // Q8_0: the float path
            // the block, as in forward_hc
            hc_norm(nullptr, M.L.hc_attn.norm, T) && hc_mix(M.L.hc_attn, T, P_HEAD) &&
            full_attention(M.L, pos0, T) && hc_norm(s.proj, M.L.hc_ffn.norm, T) && hc_mix(M.L.hc_ffn, T, P_HEAD) &&
            ffn_core(M.L, T) && hc_norm(s.proj, M.hc_head.norm, T) &&
            (!logits || (hc_mix(M.hc_head, T, P_HEAD) && lm_head_with(M.output, mtp_logits, T, nullptr, false) == 0));
        kvc_cur = eng->kvc;
        return ok;
    }

    // Speculative verify pass: tokens[0] at pos (the next token) and n - 1 drafts after it in one forward; the
    // logits after each (verify_logits) and the states after the first n - 1 kept for rollback()
    int forward_verify(const int* tokens, int n, int pos) {
        if (!eng->mtp || !mtp_setup()) { qwen_set_error("no MTP head"); return -1; }
        if (n < 2 || n > SPEC_MAX_DRAFTS + 1) { qwen_set_error("verify pass of %d tokens", n); return -1; }
        spec_mid = true;
        const int r = forward(tokens, n, pos, nullptr);
        spec_mid = false;
        if (r != 0) return r;
        spec_pos = pos;
        spec_n = n;
        return 0;
    }
    int spec_pos = -1;

    // The logits after token i of the last verify pass (until the next forward)
    const float* verify_logits(int i) const {
        if (spec_n < 2 || i < 0 || i >= spec_n) return nullptr;
        return i == spec_n - 1 ? s.logits : spec_logits + (size_t)i * eng->vocab_size;
    }

    // After forward_verify at pos accepted only its first `keep` tokens (1 <= keep < n): back to the state after the
    // token at pos + keep - 1 (the KV cache needs nothing: the later rows are overwritten by the next tokens)
    int rollback(int keep) {
        if (spec_pos < 0 || keep < 1 || keep >= spec_n) { qwen_set_error("rollback without a verify pass"); return -1; }
        const RecurrentState& mid = rs_mid[keep - 1];
        if (rs.mem.base && !check(hipMemcpyAsync(rs.mem.base, mid.mem.base, rs.mem.total, hipMemcpyDeviceToDevice, 0),
                                  "rollback"))
            return -1;
        const int HCD = eng->n_hc * eng->n_embd;
        if (!check(hipMemcpyAsync(mtp_carry, mtp_h + (size_t)keep * HCD, sizeof(float) * HCD, hipMemcpyDeviceToDevice,
                                  0),
                   "rollback"))
            return -1;
        mtp_carry_pos = spec_pos + keep - 1;
        mtp_pos = std::min(mtp_pos, spec_pos + keep);
        mtp_h_n = keep;
        spec_pos = -1;
        spec_n = 0;
        return sync() ? 0 : -1;
    }

    // The head's drafts for positions pos + 1 .. pos + k, given the token at pos (not decoded yet): its argmax,
    // then (k > 1) the head again on that draft with its own output streams standing in for the model's, and so
    // on. Returns how many (0 when there is no draft: no head, or the streams of pos - 1 are not known).
    int mtp_drafts(int token, int pos, int* drafts, int k) {
        if (!eng->mtp || !mtp_setup() || mtp_carry_pos != pos - 1 || pos < 1 || k < 1) return 0;
        k = std::min(k, SPEC_MAX_DRAFTS);
        // rows before pos the head has not seen (after a jump in the sequence) stay as they are: older rows only
        // make its drafts worse, never the output
        mtp_pos = pos;
        const float* h = mtp_carry;
        int tok = token, n = 0;
        for (; n < k; ++n) {
            if (pos + n + 2 > kv_cache_n_ctx(eng->kvc) || !mtp_forward(&tok, h, 1, pos + n, true)) break;
            int best = 0;
            for (int v = 1; v < eng->vocab_size; ++v)
                if (mtp_logits[v] > mtp_logits[best]) best = v;
            drafts[n] = best;
            if (n + 1 < k &&
                !check(hipMemcpyAsync(mtp_chain, s.res, sizeof(float) * eng->n_hc * eng->n_embd,
                                      hipMemcpyDeviceToDevice, 0),
                       "MTP chain"))
                break;
            h = mtp_chain;
            tok = best;
        }
        // only row pos has the model's streams: the head recomputes the rows after it once they are decoded
        mtp_pos = pos + 1;
        return n;
    }

    // The FFN of a hyper-connection block, from s.xn to s.proj: MoE, or a dense SwiGLU
    bool ffn_core(const LayerWeights& L, int T) {
        if (L.moe) return moe_core(L, T);
        const int FF = eng->n_ff;
        const qmatvec_q8* qf = q8_for(FF, T, true);
        if (!matvec_pair(L.W_gate, L.W_up, s.xn, s.ffg, s.ffu, T, P_FFN) ||
            !check(gpu_swiglu(s.ffg, s.ffu, s.act, FF * T, qf, 0), "swiglu"))
            return false;
        mark(s.act, FF, T, qf);
        return matvec(L.W_down, s.act, s.proj, T, P_FFN);
    }

    // Use (or stop using) the Q8_0 copy of the LM head; builds it the first time. Only for F32 / F16 / BF16
    // heads: returns 1 (nothing done) for a head that is already quantized, -1 on error.
    int set_lm_head_q8(bool on) {
        const QuantWeight& H = eng->output;
        if (!on) { head_q8 = false; return 0; }
        if (!qmatvec_q8_0s_source_supported(H.type, H.K)) return 1;
        if (!head_q) {
            float *q = nullptr, *d = nullptr;
            const size_t sizes[] = {(size_t)H.N * H.K / 4, (size_t)H.N * (H.K / 32) / 2 + 1};
            float** const ptrs[] = {&q, &d};
            if (!head_mem.alloc("/dev/shm/qwen_lm_head_q8.bin", sizes, ptrs, 2, hipExtHostRegisterCoarseGrained)) {
                qwen_set_error("LM head Q8_0 copy: allocation failed");
                return -1;
            }
            head_q = (int8_t*)q;
            head_d = (uint16_t*)d;
            if (!check(qmatvec_quantize_rows_q8_0(H.type, H.data, H.row_bytes, H.N, H.K, head_q, head_d, 0),
                       "LM head Q8_0 copy") ||
                !sync()) {
                head_mem.free();
                head_q = nullptr;
                head_d = nullptr;
                return -1;
            }
        }
        head_q8 = true;
        return 0;
    }

    // A whole prompt (or any n tokens of the sequence) from position pos0, in micro-batches of s.B tokens.
    // Leaves the logits of the last token in s.logits (and logits_out, if given).
    int prefill(const int* tokens, int n, int pos0, float* logits_out) {
        if (n <= 0) { qwen_set_error("empty prefill"); return -1; }
        // the prefill modes (see inv) for these forward passes only
        struct Mode {
            QwenModel* m;
            explicit Mode(QwenModel* q) : m(q) {
                m->inv = !getenv("QMATVEC_PREFILL_SPLIT_VARIANT");
                qmatvec_set_prefill(m->inv);
                attention_set_prefill(m->inv && m->eng->kvc ? kv_cache_n_ctx(m->eng->kvc) : 0);
                // Gemma-4's activations do not survive 16 bits: its prefill keeps the fp32 kernels (no WMMA matmul,
                // no flash attention); its logits then equal token by token decoding's (tests/prefill_vs_decode)
                qmatvec_set_prefill_fp32(m->inv && m->eng->gemma4);
                attention_set_prefill_fp32(m->inv && m->eng->gemma4);
            }
            ~Mode() {
                m->inv = false;
                qmatvec_set_prefill(0);
                attention_set_prefill(0);
                qmatvec_set_prefill_fp32(0);
                attention_set_prefill_fp32(0);
            }
        } mode(this);
        // Gemma-4 with image rows (inference_set_mm): each maximal run of image rows is one block whose tokens attend to
        // each other both ways (img_span, attention.hip). A batch must hold a whole block, so the batches are cut at its
        // start, and a block must fit in one batch
        const std::vector<Blk> blocks = image_blocks();
        struct Span {
            QwenModel* m;
            ~Span() {
                if (m->img_span_dev) HIP_NOTE(hipFree((void*)m->img_span_dev));
                m->img_span_dev = nullptr;
                m->img_on = false;
            }
        } span_guard{this};
        if (!blocks.empty()) {
            const int maxp = pos0 + n;
            std::vector<int> span(2 * (size_t)maxp, -1);
            for (const Blk& b : blocks)
                for (int p = std::max(0, b.s); p <= b.e && p < maxp; ++p) span[2 * (size_t)p] = b.s, span[2 * (size_t)p + 1] = b.e;
            int* dev = nullptr;
            if (HIP_NOTE_V(hipMalloc((void**)&dev, sizeof(int) * span.size())) != hipSuccess) {
                qwen_set_error("image blocks: no device memory for %zu ints", span.size());
                return -1;
            }
            if (HIP_NOTE_V(hipMemcpy(dev, span.data(), sizeof(int) * span.size(), hipMemcpyHostToDevice)) != hipSuccess) {
                HIP_NOTE(hipFree(dev));
                qwen_set_error("image blocks: the span copy failed");
                return -1;
            }
            img_span_dev = dev;
            img_on = true;
        }
        for (int done = 0; done < n;) {
            int T = std::min(s.B, n - done);
            const int a = pos0 + done, e = a + T;
            for (const Blk& b : blocks) {
                if (!(b.s < e && e <= b.e)) continue;  // this batch would end inside the block
                const int nt = b.s > a ? b.s - a : b.e + 1 - a;
                if (nt > s.B) { qwen_set_error("an image block of %d tokens does not fit a prefill batch of %d", b.e + 1 - b.s, s.B); return -1; }
                T = std::min(nt, n - done);
                break;
            }
            if (forward(tokens + done, T, pos0 + done, done + T == n ? logits_out : nullptr) != 0) return -1;
            done += T;
        }
        return 0;
    }
};

extern "C" {

const char* qwen_model_last_error(void) { return g_qwen_error; }

qwen_model_t* qwen_model_create(inference_model_t* engine_model) {
    QwenModel* m = new QwenModel();
    if (!m->init(engine_model)) { delete m; return nullptr; }
    return m;
}

int QwenModel::g_live_models = 0;

void qwen_model_free(qwen_model_t* model) {
    delete model;
}

const float* qwen_model_logits(qwen_model_t* model) {
    return model ? model->s.logits : nullptr;
}

void qwen_model_profile_reset(qwen_model_t* model) {
    if (model) model->prof = Profile();
}

void qwen_model_profile_print(qwen_model_t* model, const char* title) {
    if (!model) return;
    const Profile& p = model->prof;
    const int n = p.tokens > 0 ? p.tokens : 1;
    double total = 0.0, gpu = 0.0, bytes = 0.0;
    for (int c = 0; c < P_COUNT; ++c) {
        total += p.t[c];
        if (PROF_GPU[c]) { gpu += p.t[c]; bytes += p.bytes[c]; }
    }
    fprintf(stderr, "[profile] %s: %d tokens, %.1f ms/token (%.2f tok/s); GPU sections %.0f%%, CPU %.0f%%\n",
            title ? title : "forward", p.tokens, 1e3 * total / n, total > 0 ? n / total : 0.0,
            total > 0 ? 100 * gpu / total : 0.0, total > 0 ? 100 * (total - gpu) / total : 0.0);
    for (int c = 0; c < P_COUNT; ++c) {
        if (p.t[c] == 0.0) continue;
        fprintf(stderr, "[profile]   %-50s %8.2f ms/token %5.1f%%", PROF_NAME[c], 1e3 * p.t[c] / n,
                total > 0 ? 100 * p.t[c] / total : 0.0);
        if (PROF_GPU[c] && p.t[c] > 0)
            fprintf(stderr, "  %7.1f MB/token %6.1f GB/s", p.bytes[c] / n / 1e6, p.bytes[c] / p.t[c] / 1e9);
        fprintf(stderr, "\n");
    }
    if (gpu > 0)
        fprintf(stderr, "[profile]   weights streamed: %.0f MB/token, %.1f GB/s averaged over the GPU sections\n",
                bytes / n / 1e6, bytes / gpu / 1e9);
}

int qwen_model_set_lm_head_q8(qwen_model_t* model, int enable) {
    return model ? model->set_lm_head_q8(enable != 0) : -1;
}

int qwen_model_is_recurrent(const qwen_model_t* model) {
    return model && model->rs.mem.base ? 1 : 0;
}

int qwen_model_ring_reuse_ok(const qwen_model_t* model, int start) {
    if (!model || model->eng->swa_ring <= 0 || start <= 0) return 1;
    return std::max(0, start - model->eng->swa_window) >= model->ring_hi - model->eng->swa_ring ? 1 : 0;
}

void* qwen_model_state_memory(qwen_model_t* model, size_t* bytes) {
    if (bytes) *bytes = model && model->rs.mem.base ? model->rs.mem.total : 0;
    return model ? model->rs.mem.base : nullptr;
}

void* qwen_model_state_slot_memory(qwen_model_t* model, int slot, size_t* bytes) {
    void* p = model && slot >= 0 && slot < (int)model->rs.ckpt.size() ? model->rs.ckpt[slot].base : nullptr;
    if (bytes) *bytes = p ? model->rs.mem.total : 0;
    return p;
}

int qwen_model_sync(qwen_model_t* model) { return model && model->sync() ? 0 : -1; }

// ---- GLM-5.3 on the CPU pass: its state for the block store (qwen_model.h)
static bool glm_on_cpu(const qwen_model_t* model) { return model && model->eng->glm5 && model->eng->cpu_only; }

// The CPU pass's reference state (created on first use, as forward_glm5_cpu creates it)
static Glm5Ref* glm_pass_ref(qwen_model_t* model) {
    if (!model->cpu_ref) {
        model->cpu_ref = new Glm5Ref(model->eng);
        model->cpu_ref->fast = true;
    }
    return model->cpu_ref;
}

// Floats of the KDA state: per KDA layer the three conv windows [(d_conv - 1) x d_inner] and S [H][hd][hd]
static size_t glm_kda_floats(const inference_model* e) {
    const size_t DI = (size_t)e->n_head * e->kda_head_dim, HD = e->kda_head_dim, H = e->n_head, NC = e->ssm_d_conv - 1;
    size_t layers = 0;
    for (int l = 0; l < e->n_layer; ++l) layers += e->layers[l].kind == LAYER_KDA;
    return layers * (3 * NC * DI + H * HD * HD);
}

// Floats of the rows of n positions: per MLA layer its latents, and for an indexer layer its keys and gates and its pools
static size_t glm_rows_floats(const inference_model* e, size_t n) {
    const size_t KL = e->kv_lora, ID = e->ix_dim, KP = e->ix_kpool;
    size_t f = 0;
    for (int l = 0; l < e->n_layer; ++l)
        if (e->layers[l].kind == LAYER_MLA_DSA) f += n * KL + (e->layers[l].ix_full ? 2 * n * ID + n / KP * ID : 0);
    return f;
}

// A range of positions that starts and ends on a pool boundary (the pools are whole in it)
static bool glm_rows_ok(const inference_model* e, int p0, int n) {
    return n > 0 && p0 >= 0 && n % e->ix_kpool == 0 && p0 % e->ix_kpool == 0;
}

// count floats of v from a (copied to out, which advances; left: the bytes the caller still has)
static bool glm_take(const std::vector<float>& v, size_t a, size_t count, float*& out, size_t& left) {
    if (a + count > v.size() || count * sizeof(float) > left) return false;
    memcpy(out, v.data() + a, count * sizeof(float));
    out += count;
    left -= count * sizeof(float);
    return true;
}

// count floats from in (which advances) appended to v, which must hold exactly a floats before them
static bool glm_put(std::vector<float>& v, size_t a, size_t count, const float*& in, size_t& left) {
    if (v.size() != a || count * sizeof(float) > left) return false;
    v.insert(v.end(), in, in + count);
    in += count;
    left -= count * sizeof(float);
    return true;
}

// The whole of v from in (which advances): the size is v's, so a state of another model is refused
static bool glm_load(std::vector<float>& v, const float*& in, size_t& left) {
    if (v.size() * sizeof(float) > left) return false;
    memcpy(v.data(), in, v.size() * sizeof(float));
    in += v.size();
    left -= v.size() * sizeof(float);
    return true;
}

int qwen_model_glm5(const qwen_model_t* model) { return model && model->eng->glm5 ? 1 : 0; }

int qwen_model_glm5_cpu(const qwen_model_t* model) { return glm_on_cpu(model) ? 1 : 0; }

size_t qwen_model_glm_kda_bytes(const qwen_model_t* model) {
    return glm_on_cpu(model) ? sizeof(float) * glm_kda_floats(model->eng) : 0;
}

size_t qwen_model_glm_rows_bytes(const qwen_model_t* model, int n) {
    if (!glm_on_cpu(model) || !glm_rows_ok(model->eng, 0, n)) return 0;
    return sizeof(float) * glm_rows_floats(model->eng, (size_t)n);
}

int qwen_model_glm_begin(qwen_model_t* model) {
    if (!glm_on_cpu(model)) return -1;
    glm_pass_ref(model)->reset();
    model->cpu_hist.clear();
    return 0;
}

int qwen_model_glm_pack_kda(qwen_model_t* model, void* buf, size_t bytes) {
    if (!glm_on_cpu(model) || !buf || bytes != qwen_model_glm_kda_bytes(model)) return -1;
    const inference_model* e = model->eng;
    Glm5Ref* r = glm_pass_ref(model);
    float* out = (float*)buf;
    size_t left = bytes;
    for (int l = 0; l < e->n_layer; ++l) {
        if (e->layers[l].kind != LAYER_KDA) continue;
        const Glm5Ref::LayerState& s = r->st[(size_t)l];
        if (!glm_take(s.conv[0], 0, s.conv[0].size(), out, left) || !glm_take(s.conv[1], 0, s.conv[1].size(), out, left) ||
            !glm_take(s.conv[2], 0, s.conv[2].size(), out, left) || !glm_take(s.S, 0, s.S.size(), out, left))
            return -1;
    }
    return left == 0 ? 0 : -1;
}

int qwen_model_glm_pack_rows(qwen_model_t* model, int p0, int n, void* buf, size_t bytes) {
    if (!glm_on_cpu(model) || !buf || !glm_rows_ok(model->eng, p0, n) || bytes != qwen_model_glm_rows_bytes(model, n) ||
        (size_t)(p0 + n) > model->cpu_hist.size())  // (the positions are computed: the CPU pass has run them)
        return -1;
    const inference_model* e = model->eng;
    const size_t KL = e->kv_lora, ID = e->ix_dim, KP = e->ix_kpool, a = (size_t)p0, c = (size_t)n;
    Glm5Ref* r = glm_pass_ref(model);
    float* out = (float*)buf;
    size_t left = bytes;
    for (int l = 0; l < e->n_layer; ++l) {
        if (e->layers[l].kind != LAYER_MLA_DSA) continue;
        const Glm5Ref::LayerState& s = r->st[(size_t)l];
        if (!glm_take(s.latent, a * KL, c * KL, out, left)) return -1;
        if (e->layers[l].ix_full && (!glm_take(s.ik, a * ID, c * ID, out, left) || !glm_take(s.ig, a * ID, c * ID, out, left) ||
                                     !glm_take(s.pooled, a / KP * ID, c / KP * ID, out, left)))
            return -1;
    }
    return left == 0 ? 0 : -1;
}

int qwen_model_glm_add_rows(qwen_model_t* model, int p0, int n, const void* buf, size_t bytes) {
    if (!glm_on_cpu(model) || !buf || !glm_rows_ok(model->eng, p0, n) || bytes != qwen_model_glm_rows_bytes(model, n))
        return -1;
    const inference_model* e = model->eng;
    const size_t KL = e->kv_lora, ID = e->ix_dim, KP = e->ix_kpool, a = (size_t)p0, c = (size_t)n;
    Glm5Ref* r = glm_pass_ref(model);
    const float* in = (const float*)buf;
    size_t left = bytes;
    for (int l = 0; l < e->n_layer; ++l) {  // in order: each layer's rows are the positions before p0 plus these
        if (e->layers[l].kind != LAYER_MLA_DSA) continue;
        Glm5Ref::LayerState& s = r->st[(size_t)l];
        if (!glm_put(s.latent, a * KL, c * KL, in, left)) return -1;
        if (e->layers[l].ix_full && (!glm_put(s.ik, a * ID, c * ID, in, left) || !glm_put(s.ig, a * ID, c * ID, in, left) ||
                                     !glm_put(s.pooled, a / KP * ID, c / KP * ID, in, left)))
            return -1;
    }
    return left == 0 ? 0 : -1;
}

int qwen_model_glm_restore_kda(qwen_model_t* model, const int* tokens, int n, const void* buf, size_t bytes) {
    if (!glm_on_cpu(model) || !buf || !tokens || n <= 0 || bytes != qwen_model_glm_kda_bytes(model)) return -1;
    const inference_model* e = model->eng;
    const size_t KL = e->kv_lora, ID = e->ix_dim, KP = e->ix_kpool, c = (size_t)n;
    Glm5Ref* r = glm_pass_ref(model);
    for (int l = 0; l < e->n_layer; ++l) {  // the rows of the positions before n are all there (add_rows)
        if (e->layers[l].kind != LAYER_MLA_DSA) continue;
        const Glm5Ref::LayerState& s = r->st[(size_t)l];
        if (s.latent.size() != c * KL) return -1;
        if (e->layers[l].ix_full && (s.ik.size() != c * ID || s.ig.size() != c * ID || s.pooled.size() != c / KP * ID)) return -1;
    }
    const float* in = (const float*)buf;
    size_t left = bytes;
    for (int l = 0; l < e->n_layer; ++l) {
        if (e->layers[l].kind != LAYER_KDA) continue;
        Glm5Ref::LayerState& s = r->st[(size_t)l];
        if (!glm_load(s.conv[0], in, left) || !glm_load(s.conv[1], in, left) || !glm_load(s.conv[2], in, left) ||
            !glm_load(s.S, in, left))
            return -1;
    }
    if (left != 0) return -1;
    model->cpu_hist.assign(tokens, tokens + n);  // the state is at n: the tokens that lead to it
    return 0;
}

int qwen_model_state_save(qwen_model_t* model, int slot) {
    return model && model->check(model->rs.save(slot), "recurrent state checkpoint") ? 0 : -1;
}

int qwen_model_state_restore(qwen_model_t* model, int slot) {
    return model && model->check(model->rs.restore(slot), "recurrent state restore") ? 0 : -1;
}

void qwen_model_set_layer_callback(qwen_model_t* model, qwen_layer_cb cb, void* user) {
    if (!model) return;
    model->layer_cb = cb;
    model->layer_cb_user = user;
}

int qwen_model_forward(qwen_model_t* model, int token_id, int pos, float* logits) {
    if (!model) return -1;
    return model->forward(&token_id, 1, pos, logits);
}

void qwen_model_set_all_logits(qwen_model_t* model, float* logits) {
    if (model) model->all_out = logits;
}

int qwen_model_prefill(qwen_model_t* model, const int* tokens, int n, int pos0, float* logits) {
    if (!model || !tokens) return -1;
    return model->prefill(tokens, n, pos0, logits);
}

// qwen_model_set_mm: the next prefills of rows [base, base + n) take emb's rows where use says (n x n_embd floats) and
// pos3's M-RoPE positions (n x 3 int64: temporal, height, width; NULL: plain); the RoPE offset becomes max + 1 - (base
// + n) (transformers' decode offset). NULL emb clears the overrides (the offset stays until a plain prefill).
int qwen_model_set_mm(qwen_model_t* model, int base, int n, const float* emb, const unsigned char* use,
                      const int64_t* pos3) {
    if (!model) return -1;
    if (!emb) {
        model->mm_clear();
        return 0;
    }
    if (!use || base < 0 || n <= 0) { qwen_set_error("set_mm: rows, base and the use mask"); return -1; }
    const size_t E = (size_t)model->eng->n_embd;
    std::vector<float> rows;  // the image rows alone
    int k = 0;
    for (int i = 0; i < n; ++i)
        if (use[i]) rows.insert(rows.end(), emb + (size_t)i * E, emb + ((size_t)i + 1) * E), ++k;
    return qwen_model_set_mm_rows(model, base, n, rows.data(), k, use, pos3);
}

int qwen_model_set_mm_rows(qwen_model_t* model, int base, int n, const float* rows, int n_rows, const unsigned char* use,
                           const int64_t* pos3) {
    if (!model) return -1;
    QwenModel* m = model;
    if (!use || base < 0 || n <= 0 || n_rows < 0 || (n_rows > 0 && !rows)) {
        qwen_set_error("set_mm: rows, base and the use mask");
        return -1;
    }
    std::vector<int32_t> at((size_t)n, -1);
    int k = 0;
    for (int i = 0; i < n; ++i)
        if (use[i]) at[(size_t)i] = k++;
    if (k != n_rows) { qwen_set_error("set_mm: %d image rows marked, %d given", k, n_rows); return -1; }
    m->mm_base = base;
    m->mm_n = n;
    m->mm_at.swap(at);
    m->mm_emb_v.assign(rows, rows + (size_t)n_rows * (size_t)m->eng->n_embd);
    m->mm_use_v.assign(use, use + n);
    m->mm_emb = m->mm_emb_v.data();
    m->mm_span = std::max(m->mm_span, base + n);
    m->mm_use = m->mm_use_v.data();
    m->mm_pos.clear();
    if (pos3) {
        m->mm_pos.resize((size_t)3 * n);
        int64_t mx = 0;
        for (int i = 0; i < 3 * n; ++i) {
            m->mm_pos[i] = (int32_t)pos3[i];
            mx = std::max<int64_t>(mx, pos3[i]);
        }
        m->rope_delta = (int)(mx + 1 - (base + n));
    }
    return 0;
}

int qwen_model_rope_delta(const qwen_model_t* model) { return model ? model->rope_delta : 0; }

int qwen_model_image_span(const qwen_model_t* model) { return model ? model->mm_span : 0; }

void qwen_model_truncate(qwen_model_t* model, int len) {
    if (model && len < model->mm_span) {  // the sequence loses its image rows: plain RoPE from here on, and the
                                          // overrides go (a text prompt prefilled from 0 must not take their rows)
        model->mm_span = 0;
        model->rope_delta = 0;
        model->mm_clear();
    }
}

int qwen_model_image_cut(const qwen_model_t* model, int pos0, int T, int max_T) {
    if (!model) return T;
    const int e = pos0 + T;
    for (const QwenModel::Blk& b : model->image_blocks())
        if (b.s < e && e <= b.e) return b.s > pos0 ? b.s - pos0 : std::min(b.e + 1 - pos0, max_T);
    return T;
}

int qwen_model_run_layers(qwen_model_t* model, const int* tokens, int n, const float* res_in, int l0, int l1) {
    if (!model || !tokens || !res_in || (model->eng->n_hc <= 0 && !model->eng->gemma4 && !model->eng->nemotron && !model->eng->glm5) || l0 < 0 ||
        l1 > model->eng->n_layer || l0 >= l1 ||
        n > model->s.B) {
        qwen_set_error("qwen_model_run_layers: bad arguments");
        return -1;
    }
    model->dbg_res_in = res_in;
    model->dbg_l0 = l0;
    model->dbg_l1 = l1;
    const int r = model->forward(tokens, n, 0, nullptr);
    model->dbg_res_in = nullptr;
    return r;
}

void qwen_model_mtp_reset(qwen_model_t* model) {
    if (model) model->mtp_free();
}

int qwen_model_mtp_draft(qwen_model_t* model, int token, int pos) {
    int d = -1;
    return model && model->mtp_drafts(token, pos, &d, 1) == 1 ? d : -1;
}

int qwen_model_mtp_drafts(qwen_model_t* model, int token, int pos, int* drafts, int k) {
    return model && drafts ? model->mtp_drafts(token, pos, drafts, k) : 0;
}

int qwen_model_forward_verify(qwen_model_t* model, const int* tokens, int n, int pos) {
    return model && tokens ? model->forward_verify(tokens, n, pos) : -1;
}

const float* qwen_model_verify_logits(const qwen_model_t* model, int i) {
    return model ? model->verify_logits(i) : nullptr;
}

int qwen_model_rollback(qwen_model_t* model, int keep) {
    return model ? model->rollback(keep) : -1;
}

int qwen_model_max_batch(const qwen_model_t* model) {
    return model ? model->s.B : 0;
}

// The old batched path assumed dense full-attention layers and the repacked FP4 weights. It is removed
// until the single-token path matches the reference (Phase 20); batching comes back on top of qmatvec.
int qwen_model_forward_batch(qwen_model_t* model, const int32_t* tokens, const int* positions,
                             const int* seq_lens, int batch_size, int seq_len, float* logits_out) {
    (void)model; (void)tokens; (void)positions; (void)seq_lens; (void)batch_size; (void)seq_len; (void)logits_out;
    qwen_set_error("batched forward is not implemented for the qmatvec path yet");
    return INFERENCE_ERR_NOT_IMPLEMENTED;
}

}

int qwen_model_embed(qwen_model_t* model, const int32_t* tokens, int n, float* out) {
    if (!model || !tokens || !out) { qwen_set_error("NULL argument"); return -1; }
    return model->embed(tokens, n, out);
}

int qwen_model_forward_seqs(qwen_model_t* model, const int32_t* tokens, const qwen_seq_token* rows, int n) {
    if (!model || !tokens || !rows) { qwen_set_error("NULL argument"); return -1; }
    return model->forward_seqs(tokens, rows, n);
}

int qwen_model_seq_new(qwen_model_t* model) { return model ? model->seq_new() : -1; }
int qwen_model_seq_select(qwen_model_t* model, int seq) { return model && model->seq_select(seq) ? 0 : -1; }
int qwen_model_seq_free(qwen_model_t* model, int seq) { return model && model->seq_free(seq) ? 0 : -1; }
