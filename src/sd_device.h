// The image engine's device path (sd.cpp; PLAN.md I6): the activations are float32 in registered UMA memory (Floats), the
// F16 weights are read in place from the GGUF mapping (register_weights), and each op is one of sd_gpu.hip's kernels. The
// host code of sd.cpp is the fallback (SD_DEVICE=cpu, or no device): the same functions, on the same memory.
#ifndef SD_DEVICE_H
#define SD_DEVICE_H

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <utility>
#include <vector>

namespace sddev {

// The device path is on when SD_DEVICE is unset or "gpu", a device is present and the kernels load.
bool enabled();

// The GGUF mapping [base, base + bytes) registered read-only for the device (the weights are read in place). Returns false
// when the registration fails. unregister_weights is the mapping's release (a no-op for an unregistered base).
bool register_weights(const void* base, size_t bytes);
void unregister_weights(const void* base);
// The bytes registered now, of every model (a load's progress reads it: a load registers its weights as it runs). Safe from any thread.
size_t registered_bytes();
// Waits until the device's queued work is done: a registration is released only after the kernels that read it have finished.
void wait_device();

// One sd_model at a time on the device: the callers hold this for a whole UNet or VAE call (the streams sync per op).
std::recursive_mutex& run_mutex();

// A stream of this thread's own (a hipStream_t), for work that must not queue behind the null stream's: while a StreamScope lives,
// the launches of this thread that name no stream go to its stream, and the blocks it releases (release) are kept until the scope
// ends, after the stream is synchronized (a block it may still read is not handed to another thread's work meanwhile). The live
// speech encoder runs on one, so that its chunks are not held behind a chat's prefill on the null stream. Scopes nest.
class StreamScope {
   public:
    explicit StreamScope(void* stream);
    ~StreamScope();  // synchronizes the stream, then releases the blocks kept
    StreamScope(const StreamScope&) = delete;
    StreamScope& operator=(const StreamScope&) = delete;

   private:
    void* stream_;
    StreamScope* outer_;
    std::vector<std::pair<void*, size_t>> held_;  // the blocks released in the scope: released when it ends
    friend void release(void* p, size_t bytes);
    friend void* thread_stream();
};
// The stream this thread's launches go to: its StreamScope's, or the null stream (nullptr)
void* thread_stream();
// A non-blocking stream (it does not wait for the null stream) at the device's highest priority, or nullptr when there is none
void* priority_stream_create();
void stream_destroy(void* stream);

// Float memory (zeroed unless zero is false): pinned and device-visible when the device path is on, else calloc. Pooled.
void* alloc(size_t bytes, bool zero = true);  // zero = false: the caller writes every byte (no memset: a CPU pass)
void release(void* p, size_t bytes);
// The pinned pool's bytes handed out (in use) and released but kept for reuse (cached, at most 16 GiB; the largest go back beyond it).
void pinned_bytes(size_t& in_use, size_t& cached);
// Device-only memory (hipMalloc, pooled): for buffers the host never reads or writes (the GEMM inputs in BF16). Not
// host-visible: the host code must not touch these pointers.
void* dalloc(size_t bytes);
void drelease(void* p, size_t bytes);

// Float32 activations: the memory of alloc, zeroed. Copies are deep (the image's tensors are small next to the weights).
class Floats {
   public:
    Floats() = default;
    explicit Floats(size_t n) : n_(n), p_(n ? static_cast<float*>(alloc(n * sizeof(float))) : nullptr) {}
    ~Floats() { reset(); }
    Floats(const Floats& o) : Floats(o.n_) {
        if (n_) std::memcpy(p_, o.p_, n_ * sizeof(float));
    }
    Floats(Floats&& o) noexcept : n_(o.n_), p_(o.p_) {
        o.n_ = 0;
        o.p_ = nullptr;
    }
    Floats& operator=(const Floats& o) {
        if (this != &o) {
            Floats tmp(o);
            swap(tmp);
        }
        return *this;
    }
    Floats& operator=(Floats&& o) noexcept {
        if (this != &o) {
            reset();
            n_ = o.n_;
            p_ = o.p_;
            o.n_ = 0;
            o.p_ = nullptr;
        }
        return *this;
    }
    float* data() { return p_; }
    const float* data() const { return p_; }
    size_t size() const { return n_; }
    float& operator[](size_t i) { return p_[i]; }
    const float& operator[](size_t i) const { return p_[i]; }
    void swap(Floats& o) noexcept {
        size_t n = n_;
        float* p = p_;
        n_ = o.n_;
        p_ = o.p_;
        o.n_ = n;
        o.p_ = p;
    }

   private:
    void reset() {
        release(p_, n_ * sizeof(float));
        p_ = nullptr;
        n_ = 0;
    }
    size_t n_ = 0;
    float* p_ = nullptr;
};

// The ops. Activations: float32 in alloc'd memory; weights: F16 (uint16_t) in the registered mapping; biases F16 or null.
// Conv: x [cin][H][W] -> y [cout][Ho][Wo], H' = (H + 2p - k) / st + 1. Linear: token rows x[t][in] -> y[t][out]; the
// channel-plane input x[c][t] (linear_cm); the channel-plane output y[o][t] (linear_to_cm, accumulating into y when set).
void conv2d(const float* x, int cin, int H, int W, const uint16_t* w, int cout, const uint16_t* b, int k, int p, int st, float* y,
            int Ho, int Wo);
void linear_tok(const float* x, int T, const uint16_t* W, int in, int out, const uint16_t* b, float* y);
void linear_cm(const float* x, int T, const uint16_t* W, int in, int out, const uint16_t* b, float* y);
// The same with float32 weights and bias (b may be null): y[t][o] = b[o] + sum_i x[t][i] W[o][i]
void linear_f32(const float* x, int T, const float* W, int in, int out, const float* b, float* y);
// linear_f32 on 128 x 128 tiles (the same product; the vision tower's linears)
void linear_f32_tiled(const float* x, int T, const float* W, int in, int out, const float* b, float* y);
// Gemma 4's vision tower (sd_gpu.hip g4v_*): x[t] += tab[0][px] + tab[1][py] (pos -1,-1: padding); y = x / rms(x) * w per
// segment of D values (nseg per row, rows at ld, w NULL: none); RoPE on q / k [N][NH][D] by the positions; attention over the
// non-padding keys for head dim 72, scale 1; the pooler's cell sums (x / 9) and its output (cells * root - bias) * scale
void g4v_pos_add(float* x, int N, int D, const float* tab, int pos_size, const int* pos);
void g4v_rms(const float* x, int ld, int D, int nseg, const float* w, float eps, float* y, int ldy, int rows);
void g4v_rope(float* x, int N, int NH, int D, const int* pos, float base);
void g4v_attn72(const float* q, const float* k, const float* v, const int* pos, int N, int NH, float* out);
void g4v_cell_add(const float* x, int N, int H, const int* pos, int max_x, float* cells);
// Gemma 3's projector pooling (sd_gpu.hip g3v_avg_pool): x [side * side][H] averaged over k x k squares -> out [(side / k)^2][H]
void g3v_avg_pool(const float* x, int side, int k, int H, float* out);
void g4v_pool_out(const float* cells, const int* kept, int nkept, int H, float root, const float* bias, const float* scale,
                  float* out);
// conv2d with F32 weights [cout][cin][k][k] (read in place) and F32 bias; the same im2col + GEMM as conv2d
void conv2d_f32(const float* x, int cin, int H, int W, const float* w, int cout, const float* b, int k, int p, int st, float* y, int Ho, int Wo);
/* the same convolution in FP32 throughout (no BF16 route): the accuracy-checked layers (AudioLDM 2's VAE) */
void conv2d_f32_exact(const float* x, int cin, int H, int W, const float* w, int cout, const float* b, int k, int p, int st, float* y, int Ho, int Wo);
// Qwen-Image's FP8 E4M3 linear (sd_gpu.hip qi_linear_f8): W [out][in] raw bytes read in place, times wscale; the bias is
// bias_kind 0 none, 1 E4M3, 2 BF16 bits, 3 F32. y[t][o] = wscale sum_i x[t][i] W[o][i] + b[o]
void linear_f8(const float* x, int T, const uint8_t* W, float wscale, int in, int out, const void* b, int bias_kind, float* y);
// The same product on the matrix units (sd_gpu.hip qi_linear_f8_wmma): the input rounded to BF16 (as linear_bf16 does), F32 sums.
// Shapes it does not take go to linear_f8.
void linear_f8_mx(const float* x, int T, const uint8_t* W, float wscale, int in, int out, const void* b, int bias_kind, float* y);
// NVFP4 linear (sd_gpu.hip qi_linear_fp4): W [out][in / 2] packed E2M1 codes (the even input in the high nibble), S the E4M3 block scales
// of [out][in / 16] in the checkpoint's blocked (128 x 4 tile) order, s2 the fp32 per-tensor scale, read in place;
// y[t][o] = sum_i x[t][i] fp4(W[o][i]) e4m3(S[o][i / 16]) s2 + b[o]
void linear_fp4(const float* x, int T, const uint8_t* W, const uint8_t* S, float s2, int in, int out, const void* b, int bias_kind,
                float* y);
// The NVFP4 linear on the matrix units (sd_gpu.hip qi_linear_fp4_wmma): the same product as linear_fp4 with the activations as two BF16
// parts (about 16 significant bits), so its output matches linear_fp4 to float32 accumulation error. The shapes it does not take go to linear_fp4.
void linear_fp4_mx(const float* x, int T, const uint8_t* W, const uint8_t* S, float s2, int in, int out, const void* b, int bias_kind,
                   float* y);
// Qwen-Image's norms and elementwise ops (sd_gpu.hip): the RMS norm with E4M3 weights; x[t][c] = x[t][c] (1 + s[c]) + b[c] in
// place; GELU (tanh approximation) in place
void rms_norm_f8(const float* x, int T, int C, const uint8_t* w, float eps, float* y);
void affine(float* x, int T, int C, const float* s, const float* b);
void gelu_tanh(float* x, size_t n);
// Qwen-Image's VAE decoder ops (sd_gpu.hip), token-major x[h][w][c] (H x W pixels, C channels): the channel RMS norm (gamma
// BF16); the convolution patches for the GEMM (mode 1: 2D 3 x 3, K = 9C; mode 3: causal 3 x 3 x 3 on one frame, K = 27C) of the
// pixel rows p0..p0+n-1 into P [n][K]; a BF16 bias added to rows of C; the nearest 2x upsampling
void rms_tok(const float* x, int HW, int C, const uint16_t* g, float* y);
void patches(const float* x, int H, int W, int C, int mode, int p0, int n, float* P);
void bias_tok(float* y, long rows, int C, const uint16_t* b);
void upsample2_tok(const float* x, int H, int W, int C, float* y);
// the BF16 route of those convolutions (Qwen-Image 2.1's VAE; BF16 buffers in device memory): the RMS norm (then SiLU when silu)
// rounded to BF16; the 3 x 3 patches P16 [n][9C] of a BF16 input for the output grid H x W (C even; mode 0: the input is H x W,
// padded by 1; 1: the input is the (H / 2) x (W / 2) grid, read through the nearest 2x upsampling; 2: the input is 2H x 2W, read
// with stride 2 and zero past the right and bottom edges: the encoder's downsampler); y = y16 + b (+ res, when given: another
// buffer than y when rows are written twice) widened to FP32 (rows x C, b BF16); the encoder's average-down shortcut (AvgDown3D of
// one frame: factor_s fs, 1 or 2; factor_t ft, 2 averaging a zero frame in); and hipBLASLt's BF16 product with a BF16 output for any
// shape the library takes (xb: T x in, rows 16-byte aligned: in % 8 == 0; no bias): false when it does not take it (or hipBLASLt is
// off), the caller's FP32 path then
void rms_tok_bf16(const float* x, int HW, int C, const uint16_t* g, bool silu, uint16_t* y);
void patches_bf16(const uint16_t* x16, int H, int W, int C, int mode, int p0, int n, uint16_t* P16);
void from16_bias_tok(const uint16_t* y16, long rows, int C, const uint16_t* b, const float* res, float* y);
void avgdown_tok(const float* x, int Ho, int Wo, int Cin, int Cout, int ft, int fs, float* y);
// the encoder's conv_in: the image [4][H][W] (FP32, channel-major) through BF16 weights [96][4][3][3] and bias [96] (in place) to y [H W][96]
void conv_in4_tok(const float* img, int H, int W, const uint16_t* w, const uint16_t* b, float* y);
bool linear_blt16(const uint16_t* xb, int T, const uint16_t* W, int in, int out, uint16_t* y);
// Qwen-Image 2.1's ConvRot linear (sd_gpu.hip qi_rotate256, qi_linear_i8_wmma): int8 weights W [out][in] in place with per-row
// scales, the input rotated by the regular Hadamard of 256 (normalised) per block; xr: T * in floats of scratch (sddev::alloc), for the
// F32 kernel's path
void linear_convrot(const float* x, int T, const int8_t* W, const float* wscale, int in, int out, float* xr, float* y);
// Qwen-Image 2.1 ops (sd_gpu.hip): the zero-centred RMS norm (BF16 weights, scale w + 1); the per-token modulation gather from the
// two rows [2][C] (sel[j] > 0.5: row 1, the t = 0 row); x *= 1 + s; h += tanh(g) y; the attention with the text causal
void zc_rms(const float* x, int T, int C, const uint16_t* w, float eps, float* y);
void gather_mod(const float* mod, const float* sel, int J, int C, float* out);
void mul_1p(float* x, const float* s, size_t n);
void gated_add(float* h, const float* g, const float* y, size_t n);
void linear_bf16_f32(const float* x, int T, const uint16_t* W, int in, int out, float* y);
// the same for a few rows (T <= 8): a row-vector kernel (the decode); its sums run in another order than linear_bf16_f32. A weight
// whose rows start 8-byte aligned (the checkpoints') takes the skewed kernel, whose order differs from the aligned one's
void linear_bf16_rows(const float* x, int T, const uint16_t* W, int in, int out, float* y);
void dupup(const float* x, int H, int W, int in, int out, int factor_t, float* y);
void attn21_text(const float* q, const float* k, const float* v, int J, int L, int heads, float* out);
// Alpamayo's attention (sd_gpu.hip alp_attn): grouped KV heads, FP32. q [T][H][128], k, v [L][KVH][128], out [T][H][128]. Row t sees the
// keys j < L (causal == false), or, causal, the keys j < base + t + 1 (base: the cache's rows before the prompt). L <= 8192.
void alp_attention(const float* q, int T, const float* k, const float* v, int L, int base, bool causal, int H, int KVH, float* out);
// the same causal rule for the rows [r0, r0 + n): row i sees the keys 0..i (FP32 [rows][heads][128])
void attn21_causal(const float* q, const float* k, const float* v, int r0, int n, int heads, float* out);
// the causal attention of the single last row kmax - 1 (decode): q, out [heads][128] (the row); k, v [kmax][heads][128]
void attn21_row(const float* q, const float* k, const float* v, int kmax, int heads, float* out);
// The same with bfloat16 weights (the checkpoint's BF16, raw bits): y[t][o] = b[o] + sum_i x[t][i] W[o][i]
void linear_bf16(const float* x, int T, const uint16_t* W, int in, int out, const float* b, float* y);
// the same with the input already BF16 (xb: T x in, row-major; device-only memory from dalloc or alloc): no conversion
void linear_bf16_xb(const uint16_t* xb, int T, const uint16_t* W, int in, int out, const float* b, float* y);
// the BF16 product with the input in two BF16 parts (hi = bf16(x), lo = bf16(x - hi)): y = W hi + W lo + zeros; zeros: at least out
// zeros. About 16 mantissa bits of the input instead of 8 (linear_bf16 rounds it once); about twice its tensor-core work
void linear_bf16_split(const float* x, int T, const uint16_t* W, int in, int out, const float* zeros, float* y);
// the same with the output in BF16 (hipBLASLt's BF16 output, the bias as its epilogue): false when the device path does not take
// the shape (out >= 256, T >= 1024, in % 64 == 0, hipBLASLt on): the caller takes the FP32 path
bool linear_bf16_out16(const uint16_t* xb, int T, const uint16_t* W, int in, int out, const float* b, uint16_t* y);
// FP32 in and out through hipBLASLt's BF16 product with a BF16 output, widened back (for the large shapes: the first candidate of the
// BF16 output is a fast algorithm, the FP32 output's about four times slower, and the tuner keeps the first candidate's numerics);
// the output is BF16-rounded. Other shapes: linear_bf16.
void linear_bf16_via16(const float* x, int T, const uint16_t* W, int in, int out, const float* b, float* y);
// Qwen-Image 2.1's BF16 chain: y = BF16(LayerNorm(x) (1 + s)) for rows of C (no affine; s the per-token scale [T][C]); h += tanh(g) y for
// BF16 y; and BF16 values widened to FP32 on the device
void qi21_ln_mod_bf16(const float* x, int T, int C, float eps, const float* s, uint16_t* y);
void qi21_gated_add_bf16(float* h, const float* g, const uint16_t* y, size_t n);
void from_bf16(const uint16_t* x, float* y, size_t n);
// the same with the output always BF16 (the FP32 product rounded when hipBLASLt does not take the shape)
bool linear_bf16_xb16(const uint16_t* xb, int T, const uint16_t* W, int in, int out, const float* b, uint16_t* y16);
// the DiT's BF16 chain: rows of 128 (per token and head): y = rope(rms(x) w), BF16 in and out (y may be x)
void head_norm_rope_bf16(const uint16_t* x, int T, int H, const uint16_t* w, float eps, const float* fr, uint16_t* y);
// x[t] += g (rms(o[t]) w) for BF16 o: the RMS norm and the gated residual, in place on the FP32 x
void rms_gate_add_bf16(float* x, int T, int C, const uint16_t* o, const uint16_t* w, float eps, const float* g);
// y = BF16(x) (n values): an FP32 activation as the next GEMM's BF16 input
void to_bf16(const float* x, uint16_t* y, size_t n);
/* x[i] = BF16(x[i]) in place (the values stay FP32 containers) */
void round_bf16_inplace(float* x, size_t n);
/* AudioLDM 2's GPT-2 (fp32): y = x W + b with x [T][in], W [in][out] (the GPT-2 Conv1D layout), b [out] */
void audio_gemm_f32(const float* x, int T, int in, const float* W, const float* b, int out, float* y);
/* LayerNorm with weight and bias over the last dimension, x [T][C] */
void audio_layer_norm_f32(const float* x, int T, int C, const float* w, const float* b, float eps, float* y);
/* causal attention with 64-wide heads (scale 1/8): qkv [T][3 H 64] -> out [T][H 64] */
void audio_causal_attn_f32(const float* qkv, int T, int H, float* out);
/* multi-head attention (heads of D <= 128 wide, C = H * D): q [Tq][C], k and v [Tk][C] with row stride ld; causal (Tq = Tk) or not; kmask
 * (Tk floats, 0 for a padding key, device-accessible) or null; scores * scale + bias [H][Tq][Tk] (device-accessible) or none; out [Tq][C] */
void audio_attention_f32(const float* q, const float* k, const float* v, int ld, int Tq, int Tk, int H, int D, bool causal, const float* kmask,
                         float scale, const float* bias, float* out);
/* exact GELU (erf), in place */
void audio_gelu_erf(float* x, size_t n);
/* x = RMS norm (T5's: no mean, no bias) over the last dimension: y = x / sqrt(mean(x^2) + eps) * w, x [T][C] */
void audio_rms_norm_f32(const float* x, int T, int C, const float* w, float eps, float* y);
/* a = gelu_new(a) * b, in place (T5's gated GELU) */
void audio_gelu_tanh_mul(float* a, const float* b, size_t n);
/* h[c][p] += t[c] over the HW positions of each channel (h [C][HW]), in place */
void audio_add_channel(float* h, const float* t, int C, int HW);
/* dst[0..n) = src[0..n) (device-accessible buffers) */
void audio_copy(float* dst, const float* src, size_t n);
/* 1-D convolution, stride 1: x [cin][T] -> y [cout][Tout], Tout = T + 2 pad - dil (k - 1); w [cout][cin][k] */
void audio_conv1d(const float* x, int cin, int T, const float* w, const float* b, int cout, int k, int pad, int dil, float* y, int Tout);
/* 1-D transposed convolution: x [cin][T] -> y [cout][Tout], Tout = (T - 1) stride - 2 pad + k; w [cin][cout][k] */
void audio_conv_transpose1d(const float* x, int cin, int T, const float* w, const float* b, int cout, int k, int stride, int pad, float* y,
                            int Tout);
void audio_leaky_relu(float* x, float slope, size_t n);
void audio_scale(float* x, float s, size_t n);
void audio_tanh(float* x, size_t n);
/* nearest resampling of x [C][H][W] to [C][Ho][Wo] (PyTorch's nearest: the source index floor(dst * H / Ho)) */
void audio_upsample_nearest(const float* x, int C, int H, int W, int Ho, int Wo, float* y);
/* the device's BF16 values copied to host memory as float (debugging dumps; not a serving path) */
void download_bf16_as_f32(const uint16_t* d, float* h, size_t n);
// g = BF16(silu(a) b) for BF16 a, b
void swiglu_bf16_in(const uint16_t* a, const uint16_t* b, uint16_t* g, size_t n);
// attention on BF16 q, k, v (T x C row-major, the head width 128): the output in FP32
void attention_bf16(const uint16_t* q, int Tq, const uint16_t* k, const uint16_t* v, int Tk, int C, int heads, float* out);
// y = BF16(rms(x) w s): the RMS norm (w BF16) and the AdaLN scale s (per channel), the GEMM input in BF16
void rms_mod_bf16(const float* x, int T, int C, const uint16_t* w, float eps, const float* s, uint16_t* y);
// g = BF16(silu(a) b), the SwiGLU's gate as the down projection's BF16 input
void swiglu_bf16(const float* a, const float* b, uint16_t* g, size_t n);
void linear_to_cm(const float* x, int T, const uint16_t* W, int in, int out, const uint16_t* b, float* y, bool accumulate);
void group_norm(const float* x, int C, int HW, int groups, const uint16_t* gw, const uint16_t* gb, float eps, float* y);
void silu(float* x, size_t n);
void add(float* out, const float* x, size_t n);
void upsample2(const float* x, int C, int H, int W, float* y);
// zero padding on the bottom and the right: x [C][H][W] -> y [C][H + 1][W + 1] (the input of a stride-2 convolution with pad (0, 1, 0, 1))
void pad_br(const float* x, int C, int H, int W, float* y);
void layer_norm(const float* x, int T, int C, const uint16_t* w, const uint16_t* b, float eps, float* y);
// the same with BF16 weight and bias (sd_gpu.hip qv_layer_norm_bf16; the Qwen3-VL vision tower)
void layer_norm_bf16(const float* x, int T, int C, const uint16_t* w, const uint16_t* b, float eps, float* y);
void rms_norm(const float* x, int T, int C, const uint16_t* w, float eps, float* y);
// Z-Image's block ops (sd_gpu.hip): x[t][c] *= s[c]; out[t][c] += g[c] * y[t][c]; g = silu(a) * b; the RoPE rotation of
// q [T][heads][128] by fr [T][64][2] = (cos, sin) per pair
void modulate(float* x, int T, int C, const float* s);
// LayerNorm of each row without weights: y = (x - mean) rsqrt(var + eps)
void layer_norm_plain(const float* x, int T, int C, float eps, float* y);
// GroupNorm with F32 affine weights on the channel-major [C][HW] x: y = groupnorm(x) * gamma + beta (per channel)
// transposes between channel-major [C][HW] and token-major [HW][C]
// Qwen3's text encoder ops (sd_gpu.hip): RoPE by rotate-half (x [T][heads][128], cos/sin [T][64]); causal attention with
// grouped KV heads (T <= 64): out [T][H][128] from q [T][H][128], k and v [T][KVH][128]
void rope_half(float* x, int T, int heads, const float* cos, const float* sin);
void causal_attn(const float* q, const float* k, const float* v, int T, int H, int KVH, float* out);
void to_tokens(const float* x, int C, int HW, float* y);
void to_chw(const float* x, int C, int HW, float* y);
void group_norm_f32(const float* x, int C, int HW, int groups, const float* gamma, const float* beta, float eps, float* y);
void gate_add(float* out, int T, int C, const float* g, const float* y);
// dst [T][Ca + Cb] = [a | b] row by row (a [T][Ca], b [T][Cb]): the FLUX.2 single block's projection input
void concat2_rows(float* dst, const float* a, int Ca, const float* b, int Cb, int T);
void swiglu(const float* a, const float* b, float* g, size_t n);
void rope(float* q, int T, int heads, const float* fr);  // y = x rsqrt(mean(x^2) + eps) w
void geglu(const float* pj, long rows, int ff, float* g);
// The attention over token rows: q [Tq][C], k and v [Tk][C] (heads of width C / heads), out [Tq][C]; scores scaled by 1/sqrt(D).
// Head width 128 takes the BF16 flash kernel (attention_flash: Q, K and V rounded to BF16, the launches split by rows); other widths take attention_f32.
void attention(const float* q, int Tq, const float* k, const float* v, int Tk, int C, int heads, float* out);
// The same with K, V and P each in two BF16 parts (sd_flash_attn_split: S = Qh Kh + Qh Kl, O = Ph Vh + Ph Vl + Pl Vh; Q is one BF16
// part): five matrix products per key block against the flash kernel's two. Head width 128; the flash kernel without the split kernel.
void attention_split(const float* q, int Tq, const float* k, const float* v, int Tk, int C, int heads, float* out);
// The same in FP32 throughout (no BF16 rounding of Q, K, V; the device path of attention for head widths other than 128, and the
// Qwen-Image DiT, whose 1 % error in the BF16 flash path was measured against the FP32 reference)
void attention_f32(const float* q, int Tq, const float* k, const float* v, int Tk, int C, int heads, float* out);
// The same with row strides: q has Tq rows of ldq floats, k and v have Tk rows of ldk and ldv (the heads are columns of width C /
// heads); out is [Tq][C] (contiguous). The trellis flows take their Q, K, V from one packed [T][3C] projection.
void attention_f32_strided(const float* q, long ldq, int Tq, const float* k, long ldk, const float* v, long ldv, int Tk, int C,
                           int heads, float* out);

// The same over all positions (full attention, no mask) on the tensor cores for head size 64 (sd_gpu.hip attn_wmma_d64): the FP16
// Q, K, V and weights (Q and K split into FP16 parts) with FP32 accumulation, so the results differ from attention_f32_strided's by the FP16 rounding. The vision
// tower's attention; SD_ATTN_WMMA=0 (or another head size) takes attention_f32_strided.
void attention_wmma_f32(const float* q, long ldq, int Tq, const float* k, long ldk, const float* v, long ldv, int Tk, int C, int heads,
                        float* out);

// TRELLIS.2 sparse-structure flow (sd_gpu.hip): x = x * s + sh per channel over [T][C]
void ss_affine(float* x, int T, int C, const float* s, const float* sh);
// The vision tower's position embedding (vision_gpu.cpp; sd_gpu.hip vis_pos_add): x[t][c] += ((p0 + p1) + p2) + p3 with
// p_k = pos[idx4[t][k]][c] * w4[t][k], the four corners of the bilinear interpolation, over [T][C]
void pos_interp_add(float* x, int T, int C, const float* pos, const int* idx4, const float* w4);
// h += g * y per channel over [T][C]
void ss_gate_add(float* h, int T, int C, const float* g, const float* y);
// per token and head (rows of D = 128): x = normalize(x) * sqrt(D) * gamma, then the RoPE pairs by phases [T][D/2][2] when
// phases is not null; x has row stride ld (in place)
void ss_head_norm_rope(float* x, int T, int ld, int H, int D, const float* gamma, const float* phases);

// TRELLIS.2 sparse-structure decoder (sd_gpu.hip), token-major activations [V][C], V = n^3:
// the 3x3x3 im2col of x [V][C] (padding 1) into P [V][C * 27]
void ss_im2col3(const float* x, int C, int n, float* P);
// y[v][o] = b[o] + sum_k P[v][k] W[o][k] over v in [v0, v0 + nv), o in [o0, o0 + no); W fp16 in place, P rows of K
void ss_gemm_f16w(const float* P, long K, const uint16_t* W, const float* b, int Cout, long Vtot, float* y, int v0, int nv, int o0, int no);
// the 3D pixel shuffle: x [(n)^3][Cout * 8] -> y [(2n)^3][Cout]
void ss_pixel_shuffle3(const float* x, int Cout, int n, float* y);

// sparse voxels (sd_gpu.hip, plain C-style kernels): the active voxels as int32 coords [N][4] = (batch, x, y, z).
// sp_hash_build: a hash table of tsize (a power of two) 64-bit keys and values; sp_neighbor_map: nb[i][t] for the 27 offsets;
// sp_subm_conv_f16w: the submanifold 3x3x3 convolution with the fp16 weights (the layout as the flag says), y [N][Cout]
void sp_hash_build(const int* coords, int n, unsigned long long* keys, int* vals, unsigned int tsize);
void sp_neighbor_map(const int* coords, int n, const unsigned long long* keys, const int* vals, unsigned int tsize, int* nb);
void sp_subm_conv_f16w(const float* x, int n, int cin, const int* nb, const uint16_t* W, const float* b, int cout, float* y,
                       int o0, int no, int layout);  // layout 0: [Cout][Cin][27]; 1: [Cout][27][Cin] (FlexGEMM's)

// channel-to-spatial upsampling (factor 2): the children of each voxel where logit > 0, in increasing child index;
// sp_c2s_mask: bits[i] (child bits) and cnt[i]; sp_exclusive_scan: off[0..n] (off[n] the total); sp_c2s_fill: the new coords
// [M][4], idx[p] and subidx[p]; sp_c2s_gather: out[p][j] = src[(idx[p] * 8 + subidx[p]) * cc + j / rep]
void sp_c2s_mask(const float* logit, int n, unsigned char* bits, int* cnt);
void sp_exclusive_scan(const int* cnt, int n, int* off);
void sp_c2s_fill(const int* coords, const unsigned char* bits, const int* off, int n, int* new_coords, int* idx, int* subidx);
void sp_c2s_gather(const float* src, const int* idx, const int* subidx, long M, int cc, int rep, float* out);

// the mesh step of the shape decoder (sd_gpu.hip): the vertices of the voxels; the four voxels of each edge (n * 12 coords);
// a hash lookup (-1 when absent); the valid edges (quads); the quads' voxels in the edges' order; two triangles per quad
void mesh_vertices(const int* coords, const float* feats, int n, float vox, float aabb0, float margin, float* v);
void mesh_edge_queries(const int* coords, int n, int* q);
void sp_lookup(const int* q, int nq, const unsigned long long* keys, const int* vals, unsigned int tsize, int* out);
void mesh_edge_valid(const float* feats, int n, const int* look, int* valid);
void mesh_quads(const int* valid, const int* pos, const int* look, int ne, int* quads);
void mesh_triangles(const int* quads, int L, const float* feats, int* faces);

// DINOv3's rotary embedding on the patch tokens (sd_gpu.hip dino_rope): x [T][C] with the heads of width D, the first `prefix` tokens
// untouched; cs, sn [P][D] (P = T - prefix) are the cosines and sines of each patch's angles.
void dino_rope(float* x, int T, int prefix, int C, int H, int D, const float* cs, const float* sn);

// mesh simplification (sd_gpu.hip simp_*): the quadric of each vertex (qem [V][10]); the cost of each edge collapse (cost [E]); the
// cheapest collapse around each face (prop [F], packed); the collapses under thresh (vkept [V], fkept [F] set to 0 for the removed); the
// compaction by the maps of an exclusive scan of the kept flags (vmap [V+1], fmap [F+1]).
void simp_qem(const float* v, const int* f, const int* v2f, const int* v2f_off, int V, float* qem);
// manifold: an edge whose collapse would not keep a closed manifold one (the link condition, the degrees) costs +inf (the solid's
// surface; off: CuMesh's costs as they are)
void simp_cost(const float* v, const int* f, const int* v2f, const int* v2f_off, const unsigned long long* edges, const unsigned char* vb,
               const float* qem, int E, float lam_len, float lam_sk, float* cost, bool manifold = false);
void simp_propagate(const unsigned long long* edges, const int* v2f, const int* v2f_off, const float* cost, int E, unsigned long long* prop);
// the solid rebuild (sd_gpu.hip solid_*; trellis_solid.cpp drives them, trellis_solid.h says what each step is). Grids of
// gx * gy * gz points, x fastest, distances in cells. The line kernels (edt, flood_sweep) take the lines line0 .. line0 + nlines
// along axis (0 x, 1 y, 2 z); edt's scr holds (3 n + 1) floats per line (n the line's points). The cell kernels take the crossed
// cells as their x (cx) and row (crow = y + (gy - 1) z), the list in row order and x order within a row (row_off: each row's first).
void solid_fill_u32(unsigned int* p, long n, unsigned int val);
void solid_udf(const float* v, const int* f, int f0, int nf, int gx, int gy, int gz, float band, unsigned int* udf);
void solid_sources(const unsigned int* udf, const unsigned char* st, long n, float iso, int mode, float* d);
void solid_edt(float* d, int gx, int gy, int gz, int axis, long line0, int nlines, float* scr);
void solid_flood_init(const float* d1, int gx, int gy, int gz, float r2, unsigned char* st);
void solid_flood_sweep(unsigned char* st, int gx, int gy, int gz, int axis, long line0, int nlines, int* changed);
void solid_field(unsigned int* uf, const float* d2, long n, float iso, float rc);
void solid_reach_init(const unsigned int* uf, long n, unsigned char* st);
void solid_hollow(unsigned int* uf, const float* d2, long n, float depth);
void solid_unreached(unsigned int* uf, const unsigned char* st, long n);
void solid_row_cells(const float* f, int gx, int gy, long row0, int nrows, int write, int* cnt, const int* off, int* cells);
void solid_cell_edges(const float* f, int gx, int gy, const int* cx, const int* crow, int na, unsigned char* emask, int* ecnt);
void solid_edge_verts(const float* f, int gx, int gy, const int* cx, const int* crow, const unsigned char* emask, const int* vbase, int na,
                      float ox, float oy, float oz, float h, float* out);
void solid_cell_tris(const float* f, int gx, int gy, const int* cx, const int* crow, const int* row_off, const unsigned char* emask,
                     const int* vbase, const int* tbase, int na, int write, int* tcnt, int* faces);

void simp_collapse(float* v, int* f, const unsigned long long* edges, const int* v2f, const int* v2f_off, const float* cost,
                   const unsigned long long* prop, const unsigned char* vb, int E, float thresh, int* vkept, int* fkept);
void simp_compress_v(const int* vmap, const float* oldv, int V, float* newv);
void simp_compress_f(const int* fmap, const int* vmap, const int* oldf, int F, int* newf);

// mesh charts (sd_gpu.hip chart_*; trellis_charts.cpp drives them): the face areas and normals; the cone of each chart (cn [C][4]: axis, half
// angle) and area from its faces (coff, cface); the perimeter of each chart from its chart-graph edges (c2e_off, c2e); the cost of each
// chart-graph edge (ek: min << 32 | max; elen its length); the cheapest edge of each chart (prop); the collapse (cmap, flag); the refinement.
// BiRefNet (sd_gpu.hip bir_*; birefnet.cpp drives them). Tokens [T][C]; maps [C][H][W]. The Swin windows: gather (the shifted, padded
// frame: Hp x Wp in whole windows of ws), scatter-add back, the window attention (head size 32, the relative position bias table F16,
// the shift mask), the patch merging's gather. The decoder: the bilinear resize with align_corners, the batch norm's scale and shift
// with the ReLU, the channel means and their broadcast, the sigmoid gate, image2patches, the deformable convolution's columns.
void bir_window_gather(const float* n, int H, int W, int C, int Hp, int Wp, int ws, int shift, float* out);
void bir_window_scatter_add(float* x, int H, int W, int C, int Hp, int Wp, int ws, int shift, const float* src);
void bir_window_attn(const float* qkv, float* out, int Hp, int Wp, int ws, int shift, int heads, int C, const uint16_t* bias, float scale);
void bir_patch_merge(const float* x, int H, int W, int C, float* out);
void bir_resize_ac(const float* x, int C, int Hi, int Wi, int Ho, int Wo, float* y);
void bir_bn_act(float* x, int C, long HW, const float* s, const float* b, bool relu);
void bir_channel_mean(const float* x, int C, long HW, float* out);
void bir_fill_channels(float* y, int C, long HW, const float* v);
void bir_gate(float* p, int C, long HW, const float* g);
void bir_patches(const float* img, int Ci, int H, int W, int hg, int wg, float* out);
void bir_deform_cols(const float* x, int Ci, int H, int W, const float* off, const float* mod, int k, int pad, long r0, int nrows, float* cols);

void chart_face_geom(const float* v, const int* f, int F, float* fn, float* fa);
void chart_cones(const int* coff, const int* cface, const float* fn, const float* fa, int C, float* cn, float* carea);
void chart_perims(const int* c2e_off, const int* c2e, const float* elen, int C, float* perim);
void chart_costs(const unsigned long long* ek, const float* elen, const float* cn, const float* carea, const float* perim, float aw, float pw, int E,
                 float* cost);
void chart_propagate(const int* c2e_off, const int* c2e, const float* cost, int C, unsigned long long* prop);
void chart_collapse(const unsigned long long* ek, const float* cost, const unsigned long long* prop, float thresh, int E, int* cmap, float* cn,
                    int* flag);
void chart_refine(const float* cn, const float* fn, const float* v, const unsigned long long* ek, const int* f2e, const int* e2f,
                  const int* e2f_off, int F, float lam, const int* ids, int* out);

}  // namespace sddev

#endif  // SD_DEVICE_H
