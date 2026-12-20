// The Nemotron speech encoder on the device (PLAN.md item 22, L3): nemotron_asr.cpp's encoder for one chunk, the subsampling and
// the 24 blocks, in the kernels of nemotron_gpu.hip and sddev's products (linear_f32, the layer norm, silu). The weights are read
// in place from the GGUF mapping (registered for the device); the caches and the activations are device-visible memory (sddev
// alloc). The front end (the log-mel) stays on the host, and the chunk's mel goes to the device per chunk. The host reference
// (nemotron_asr.cpp, NEMOTRON_DEVICE=cpu) is the oracle of these steps: the same operations in the same order.
#include "nemotron_asr_internal.h"
#include "hip_note.h"

#include "kernel_loader.h"
#include "sd_device.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

using namespace nemo;

namespace {

struct Kernels {
    hipModule_t mod = nullptr;
    hipFunction_t pad_sub = nullptr, last_row = nullptr, conv3s2 = nullptr, pointwise = nullptr, sinpos = nullptr, bdr = nullptr,
                  rel_attn = nullptr, glu = nullptr, dwconv = nullptr, cache_update = nullptr, axpy = nullptr, copy = nullptr,
                  linear = nullptr;
};

struct DeviceState {
    Kernels k;
    const void* weights = nullptr;  // the GGUF mapping registered for the device
    void* stream = nullptr;          // its own stream (sddev::priority_stream_create): a chat's prefill on the null stream does not hold it
};

// A float buffer of one chunk in device-visible memory: every element is written before it is read, so it is not zeroed.
class Buf {
   public:
    explicit Buf(size_t n) : n_(n), p_(static_cast<float*>(sddev::alloc(n * sizeof(float), false))) {
        if (!p_) throw std::runtime_error("no buffer");
    }
    ~Buf() { sddev::release(p_, n_ * sizeof(float)); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    float* get() const { return p_; }

   private:
    size_t n_;
    float* p_;
};

// one launch on the thread's stream (the encoder's own, sddev::StreamScope): gx x gy blocks of threads threads, shm bytes of shared memory
void launch(hipFunction_t f, unsigned gx, unsigned gy, unsigned threads, unsigned shm, void** args) {
    if (HIP_NOTE_V(hipModuleLaunchKernel(f, gx, gy, 1, threads, 1, 1, shm, static_cast<hipStream_t>(sddev::thread_stream()), args, nullptr)) != hipSuccess)
        throw std::runtime_error("a kernel launch failed");
}

unsigned blocks(long n) { return (unsigned)((n + 255) / 256); }

// A grid over n elements is launched in pieces of at most kPieceElems (8192 blocks), so that no one launch holds the GPU for long
// (AGENTS.md: a launch under about 50 ms). The piece that starts at base has this many elements.
const long kPieceElems = 1L << 21;
long piece_elems(long n, long base) { return n - base < kPieceElems ? n - base : kPieceElems; }

// ---- the kernels' launches (nemotron_gpu.hip) ----

void pad_sub(const Kernels& k, const float* X, int C, int T, int F, int Tb, int pre, const float* cache, int has_cache, float* Y) {
    const long n = (long)C * Tb * (F + 3);
    void* a[] = {(void*)&X, (void*)&C, (void*)&T, (void*)&F, (void*)&Tb, (void*)&pre, (void*)&cache, (void*)&has_cache, (void*)&Y};
    launch(k.pad_sub, blocks(n), 1, 256, 0, a);
}

void last_row(const Kernels& k, const float* Y, int C, int Tb, int Fp, float* dst) {
    const long n = (long)C * Fp;
    void* a[] = {(void*)&Y, (void*)&C, (void*)&Tb, (void*)&Fp, (void*)&dst};
    launch(k.last_row, blocks(n), 1, 256, 0, a);
}

void conv3s2(const Kernels& k, const float* X, int cin, int Tin, int Fin, const float* W, const float* b, int cout, int depthwise, int relu,
             float* Y, int To, int Fo) {
    const long n = (long)cout * To * Fo;
    void* a[] = {(void*)&X, (void*)&cin, (void*)&Tin, (void*)&Fin, (void*)&W, (void*)&b, (void*)&cout, (void*)&depthwise,
                 (void*)&relu, (void*)&Y, (void*)&To, (void*)&Fo};
    launch(k.conv3s2, blocks(n), 1, 256, 0, a);
}

void pointwise(const Kernels& k, const float* X, const float* W, const float* b, int cout, int cin, int T, int F, int relu, int tok,
               float* Y) {
    const long n = (long)cout * T * F;
    for (long base = 0; base < n; base += kPieceElems) {
        void* a[] = {(void*)&X, (void*)&W, (void*)&b, (void*)&cout, (void*)&cin, (void*)&T, (void*)&F, (void*)&relu, (void*)&tok, (void*)&Y,
                     (void*)&base};
        launch(k.pointwise, blocks(piece_elems(n, base)), 1, 256, 0, a);
    }
}

void sinpos(const Kernels& k, float* pos, int S, int Pp) {
    const long n = (long)Pp * (HIDDEN / 2);
    void* a[] = {(void*)&pos, (void*)&S, (void*)&Pp};
    launch(k.sinpos, blocks(n), 1, 256, 0, a);
}

void bdr(const Kernels& k, const float* Q, const float* RK, const float* bv, int T, int Pp, float* out) {
    const long n = (long)HEADS * T * Pp;
    for (long base = 0; base < n; base += kPieceElems) {
        void* a[] = {(void*)&Q, (void*)&RK, (void*)&bv, (void*)&T, (void*)&Pp, (void*)&out, (void*)&base};
        launch(k.bdr, blocks(piece_elems(n, base)), 1, 256, 0, a);
    }
}

void rel_attn(const Kernels& k, const float* Q, const float* Kf, const float* Vf, const float* bd, const float* bu, int T, int S, int P,
              int Pp, int c, int Lc, float scale, float* ctx) {
    void* a[] = {(void*)&Q, (void*)&Kf, (void*)&Vf, (void*)&bd, (void*)&bu, (void*)&T, (void*)&S, (void*)&P, (void*)&Pp,
                 (void*)&c, (void*)&Lc, (void*)&scale, (void*)&ctx};
    // one block per query and head, 128 threads (a head's columns), the query and the S scores in shared memory
    launch(k.rel_attn, (unsigned)T, (unsigned)HEADS, (unsigned)HEAD_DIM, (unsigned)((HEAD_DIM + S) * sizeof(float)), a);
}

void glu(const Kernels& k, const float* A, int T, float* G) {
    const long n = (long)T * HIDDEN;
    void* a[] = {(void*)&A, (void*)&T, (void*)&G};
    launch(k.glu, blocks(n), 1, 256, 0, a);
}

void dwconv(const Kernels& k, const float* cache, const float* G, const float* w, int T, float* D) {
    const long n = (long)T * HIDDEN;
    void* a[] = {(void*)&cache, (void*)&G, (void*)&w, (void*)&T, (void*)&D};
    launch(k.dwconv, blocks(n), 1, 256, 0, a);
}

void cache_update(const Kernels& k, float* cache, const float* G, int T) {
    void* a[] = {(void*)&cache, (void*)&G, (void*)&T};
    launch(k.cache_update, (unsigned)((HIDDEN + 255) / 256), 1, 256, 0, a);
}

// y += alpha x over n values
void axpy(const Kernels& k, float* y, const float* x, float alpha, long n) {
    void* a[] = {(void*)&y, (void*)&x, (void*)&alpha, (void*)&n};
    launch(k.axpy, blocks(n), 1, 256, 0, a);
}

void copy(const Kernels& k, float* dst, const float* src, long n) {
    if (n <= 0) return;
    void* a[] = {(void*)&dst, (void*)&src, (void*)&n};
    launch(k.copy, blocks(n), 1, 256, 0, a);
}

// ---- the encoder ----

// y[T][out] = x W^T + b, with W [out][in] read in place (b may be null): sddev's linear_f32 contract, on nem_linear
void linear_f32(const Kernels& k, const float* x, int T, const float* W, int in, int out, const float* b, float* y) {
    // float4 loads when the row and the input rows are 16-byte aligned (the GGUF's tensors are not guaranteed to be)
    const int vec4 = in % 4 == 0 && reinterpret_cast<uintptr_t>(W) % 16 == 0 && reinterpret_cast<uintptr_t>(x) % 16 == 0;
    void* a[] = {(void*)&x, (void*)&T, (void*)&W, (void*)&b, (void*)&in, (void*)&out, (void*)&y, (void*)&vec4};
    launch(k.linear, (unsigned)(out / 8), 1, 256, 0, a);  // eight rows a block (the wavefronts of 32 lanes)
}

// the feed-forward module on the rows of x (T x HIDDEN): out = linear2(silu(linear1(x))), no biases
void feed_forward(const Kernels& k, const float* w1, const float* w2, const float* x, int T, float* h, float* out) {
    linear_f32(k, x, T, w1, HIDDEN, FFN, nullptr, h);
    sddev::silu(h, (size_t)T * FFN);
    linear_f32(k, h, T, w2, FFN, HIDDEN, nullptr, out);
}

// One stage of the subsampling (layer l = 0, 1) on in [C][T][F]: the padded input (the stage's cache: the previous chunk's last
// row), the depthwise 3 x 3 convolution with stride 2, then the pointwise one with relu; out is [C][To][Fo], or the token rows
// [To][C * Fo] when tok (the subsampling's flatten). To and Fo are returned.
std::unique_ptr<Buf> sub_stage(const Kernels& k, nemotron_asr* m, nemotron_stream* s, int l, const float* in, int T, int F, bool tok,
                               int& To, int& Fo, bool offline) {
    // streamed: the cached last row, and the first chunk's initial pad; offline: the host's pass pads 2 rows before, 1 after
    const int pre = offline ? 2 : (s->chunks == 0 ? 1 : 0);
    const int Fp = F + 3;
    const int Tb = offline ? pre + T + 1 : pre + 1 + T;
    Buf padded((size_t)SUB_C * Tb * Fp);
    pad_sub(k, in, SUB_C, T, F, Tb, pre, offline ? nullptr : s->sub_cache[l + 1], offline ? 0 : 1, padded.get());
    if (!offline) last_row(k, padded.get(), SUB_C, Tb, Fp, s->sub_cache[l + 1]);
    To = (Tb - 3) / 2 + 1;
    Fo = (Fp - 3) / 2 + 1;
    Buf dw((size_t)SUB_C * To * Fo);
    conv3s2(k, padded.get(), SUB_C, Tb, Fp, m->sub_dw_w[l], m->sub_dw_b[l], SUB_C, 1, 0, dw.get(), To, Fo);
    std::unique_ptr<Buf> out(new Buf((size_t)SUB_C * To * Fo));
    pointwise(k, dw.get(), m->sub_pw_w[l], m->sub_pw_b[l], SUB_C, SUB_C, To, Fo, 1, tok ? 1 : 0, out->get());
    return out;
}

// the encoder for M mel frames (mel [M][128], host memory): nemotron_asr.cpp's subsample and encode_blocks. Streamed (offline
// false): one chunk with the stream's caches. Offline: the whole window from no cache, as nemotron_encode_offline's host pass.
// Returns the encoder frames written to out [frames][HIDDEN] (host memory).
int encode(nemotron_asr* m, nemotron_stream* s, const float* mel, int M, float* out, bool offline) {
    const Kernels& k = static_cast<DeviceState*>(m->dev)->k;
    if (M < 1) throw std::runtime_error("the chunk is empty");

    // conv_in on the mel (one channel), then the two stages and the flatten to token rows
    Buf mel_d((size_t)M * N_MELS);
    std::memcpy(mel_d.get(), mel, sizeof(float) * (size_t)M * N_MELS);
    const int pre = offline ? 2 : (s->chunks == 0 ? 1 : 0);
    const int Tb0 = offline ? pre + M + 1 : pre + 1 + M;
    Buf padded0((size_t)Tb0 * (N_MELS + 3));
    pad_sub(k, mel_d.get(), 1, M, N_MELS, Tb0, pre, offline ? nullptr : s->sub_cache[0], offline ? 0 : 1, padded0.get());
    if (!offline) last_row(k, padded0.get(), 1, Tb0, N_MELS + 3, s->sub_cache[0]);
    const int To0 = (Tb0 - 3) / 2 + 1, Fo0 = (N_MELS + 3 - 3) / 2 + 1;
    Buf y0((size_t)SUB_C * To0 * Fo0);
    conv3s2(k, padded0.get(), 1, Tb0, N_MELS + 3, m->conv_in_w, m->conv_in_b, SUB_C, 0, 1, y0.get(), To0, Fo0);
    int To1 = 0, Fo1 = 0, T = 0, Fo2 = 0;
    const std::unique_ptr<Buf> y1 = sub_stage(k, m, s, 0, y0.get(), To0, Fo0, false, To1, Fo1, offline);
    const std::unique_ptr<Buf> flat = sub_stage(k, m, s, 1, y1->get(), To1, Fo1, true, T, Fo2, offline);
    if (Fo2 != SUB_F || T < 1) throw std::runtime_error("the chunk is too short");

    // the linear to the encoder's width: x [T][HIDDEN]
    Buf xa((size_t)T * HIDDEN), xb((size_t)T * HIDDEN);
    float* x = xa.get();
    float* xn = xb.get();
    linear_f32(k, flat->get(), T, m->sub_lin_w, SUB_IN, HIDDEN, m->sub_lin_b, x);

    const int P = offline ? 0 : s->kv_len;  // cached frames per layer (none in the offline pass)
    const int S = P + T;      // keys: the cache, then this chunk
    const int Pp = 2 * S - 1; // relative positions
    const int c = s->look + 1;
    const int Lc = m->left_ctx / c;
    const int keep = S < m->left_ctx ? S : m->left_ctx;
    const float scaling = 1.0f / std::sqrt((float)HEAD_DIM);
    Buf pos((size_t)Pp * HIDDEN), RK((size_t)Pp * HIDDEN), ln((size_t)T * HIDDEN), tmp((size_t)T * HIDDEN), Q((size_t)T * HIDDEN),
        Kf((size_t)S * HIDDEN), Vf((size_t)S * HIDDEN), bd((size_t)HEADS * T * Pp), ctx((size_t)T * HIDDEN),
        A((size_t)T * 2 * HIDDEN), G((size_t)T * HIDDEN), D((size_t)T * HIDDEN), h4((size_t)T * FFN);
    sinpos(k, pos.get(), S, Pp);

    for (int l = 0; l < LAYERS; ++l) {
        const Layer& L = m->layers[l];
        float* kc = s->k_cache + (size_t)l * m->left_ctx * HIDDEN;
        float* vc = s->v_cache + (size_t)l * m->left_ctx * HIDDEN;
        float* cc = s->conv_cache + (size_t)l * (CONV_K - 1) * HIDDEN;

        // the first feed-forward (half step)
        sddev::audio_layer_norm_f32(x, T, HIDDEN, L.ff1_ln_w, L.ff1_ln_b, LN_EPS, ln.get());
        feed_forward(k, L.ff1_w1, L.ff1_w2, ln.get(), T, h4.get(), tmp.get());
        axpy(k, x, tmp.get(), 0.5f, (long)T * HIDDEN);

        // the self-attention: the keys and values of this chunk after the cached ones, the relative positions, the cache update
        sddev::audio_layer_norm_f32(x, T, HIDDEN, L.att_ln_w, L.att_ln_b, LN_EPS, ln.get());
        linear_f32(k, ln.get(), T, L.q_w, HIDDEN, HIDDEN, nullptr, Q.get());
        linear_f32(k, ln.get(), T, L.k_w, HIDDEN, HIDDEN, nullptr, Kf.get() + (size_t)P * HIDDEN);
        linear_f32(k, ln.get(), T, L.v_w, HIDDEN, HIDDEN, nullptr, Vf.get() + (size_t)P * HIDDEN);
        if (P) {
            copy(k, Kf.get(), kc, (long)P * HIDDEN);
            copy(k, Vf.get(), vc, (long)P * HIDDEN);
        }
        linear_f32(k, pos.get(), Pp, L.relk_w, HIDDEN, HIDDEN, nullptr, RK.get());
        copy(k, kc, Kf.get() + (size_t)(S - keep) * HIDDEN, (long)keep * HIDDEN);
        copy(k, vc, Vf.get() + (size_t)(S - keep) * HIDDEN, (long)keep * HIDDEN);
        bdr(k, Q.get(), RK.get(), L.bias_v, T, Pp, bd.get());
        rel_attn(k, Q.get(), Kf.get(), Vf.get(), bd.get(), L.bias_u, T, S, P, Pp, c, Lc, scaling, ctx.get());
        linear_f32(k, ctx.get(), T, L.o_w, HIDDEN, HIDDEN, nullptr, tmp.get());
        axpy(k, x, tmp.get(), 1.0f, (long)T * HIDDEN);

        // the convolution module: pointwise and GLU, the causal depthwise convolution with its cache, norm, silu, pointwise
        sddev::audio_layer_norm_f32(x, T, HIDDEN, L.conv_ln_w, L.conv_ln_b, LN_EPS, ln.get());
        linear_f32(k, ln.get(), T, L.pw1_w, HIDDEN, 2 * HIDDEN, nullptr, A.get());
        glu(k, A.get(), T, G.get());
        dwconv(k, cc, G.get(), L.dw_w, T, D.get());
        cache_update(k, cc, G.get(), T);
        sddev::audio_layer_norm_f32(D.get(), T, HIDDEN, L.conv_norm_w, L.conv_norm_b, LN_EPS, tmp.get());
        sddev::silu(tmp.get(), (size_t)T * HIDDEN);
        linear_f32(k, tmp.get(), T, L.pw2_w, HIDDEN, HIDDEN, nullptr, ln.get());
        axpy(k, x, ln.get(), 1.0f, (long)T * HIDDEN);

        // the second feed-forward (half step) and the block's output norm
        sddev::audio_layer_norm_f32(x, T, HIDDEN, L.ff2_ln_w, L.ff2_ln_b, LN_EPS, ln.get());
        feed_forward(k, L.ff2_w1, L.ff2_w2, ln.get(), T, h4.get(), tmp.get());
        axpy(k, x, tmp.get(), 0.5f, (long)T * HIDDEN);
        sddev::audio_layer_norm_f32(x, T, HIDDEN, L.out_ln_w, L.out_ln_b, LN_EPS, xn);
        std::swap(x, xn);
    }
    if (HIP_NOTE_V(hipStreamSynchronize(static_cast<hipStream_t>(sddev::thread_stream()))) != hipSuccess) throw std::runtime_error("the stream failed");
    s->kv_len = keep;  // the caches are complete: the chunk is done
    std::memcpy(out, x, sizeof(float) * (size_t)T * HIDDEN);
    return T;
}

// the kernels of nemotron_gpu.hip by name
bool load_kernels(Kernels& k) {
    if (kernel_module_load(&k.mod, "nemotron_gpu.co") != hipSuccess) return false;
    struct Entry {
        const char* name;
        hipFunction_t* f;
    };
    const Entry entries[] = {{"nem_pad_sub", &k.pad_sub},        {"nem_last_row", &k.last_row},    {"nem_conv3s2", &k.conv3s2},
                             {"nem_pointwise", &k.pointwise},    {"nem_sinpos", &k.sinpos},        {"nem_bdr", &k.bdr},
                             {"nem_rel_attn", &k.rel_attn},      {"nem_glu", &k.glu},              {"nem_dwconv", &k.dwconv},
                             {"nem_cache_update", &k.cache_update}, {"nem_axpy", &k.axpy},         {"nem_copy", &k.copy},
                             {"nem_linear", &k.linear}};
    for (const Entry& e : entries)
        if (HIP_NOTE_V(hipModuleGetFunction(e.f, k.mod, e.name)) != hipSuccess) return false;
    return true;
}

}  // namespace

bool nemotron_gpu_open(nemotron_asr* m) {
    if (!sddev::enabled()) {
        nemotron_set_error("nemotron device encoder: no device");
        return false;
    }
    size_t bytes = 0;
    const void* base = gguf_map_base(m->g, &bytes);
    if (!base || !sddev::register_weights(base, bytes)) {
        nemotron_set_error("nemotron device encoder: the weights cannot be registered for the device");
        return false;
    }
    std::unique_ptr<DeviceState> d(new DeviceState());
    d->weights = base;
    if (!load_kernels(d->k)) {
        if (d->k.mod) HIP_NOTE(hipModuleUnload(d->k.mod));
        sddev::unregister_weights(base);
        nemotron_set_error("nemotron device encoder: nemotron_gpu.co cannot be loaded");
        return false;
    }
    d->stream = sddev::priority_stream_create();  // (none: the null stream, as before)
    m->dev = d.release();
    return true;
}

void nemotron_gpu_close(nemotron_asr* m) {
    if (!m || !m->dev) return;
    DeviceState* d = static_cast<DeviceState*>(m->dev);
    sddev::wait_device();  // no kernel may still read the weights when they are released (its own stream: synchronized here too)
    sddev::stream_destroy(d->stream);
    sddev::unregister_weights(d->weights);
    if (d->k.mod) HIP_NOTE(hipModuleUnload(d->k.mod));
    delete d;
    m->dev = nullptr;
}

int nemotron_gpu_encode_chunk(nemotron_asr* m, nemotron_stream* s, const float* mel, int n_frames, float* out) {
    try {
        std::lock_guard<std::recursive_mutex> lk(sddev::run_mutex());
        sddev::StreamScope on(static_cast<DeviceState*>(m->dev)->stream);  // its stream: not behind a chat's prefill
        return encode(m, s, mel, n_frames, out, false);
    } catch (const std::exception& e) {
        nemotron_set_error(std::string("nemotron device encoder: ") + e.what());
        return -1;
    }
}

int nemotron_gpu_encode_offline(nemotron_asr* m, nemotron_stream* s, const float* mel, int n_frames, float* out) {
    try {
        std::lock_guard<std::recursive_mutex> lk(sddev::run_mutex());
        sddev::StreamScope on(static_cast<DeviceState*>(m->dev)->stream);  // its stream: not behind a chat's prefill
        return encode(m, s, mel, n_frames, out, true);
    } catch (const std::exception& e) {
        nemotron_set_error(std::string("nemotron device encoder (offline): ") + e.what());
        return -1;
    }
}
