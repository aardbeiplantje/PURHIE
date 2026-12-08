// The Nemotron speech streaming encoder's own kernels (PLAN.md item 22, L3; nemotron_gpu.cpp drives them): the subsampling's
// padding and convolutions, the relative-position attention's positional term and its scores, the convolution module's gate,
// depthwise convolution and caches, and the residual adds and copies. The products are sddev's (linear_f32, the layer norm,
// silu). Activations are float32 in device-visible memory (sddev::alloc); the weights are read in place from the GGUF mapping.
// Each kernel does one step of nemotron_asr.cpp's host reference, in the same order of operations (the sums differ from the
// host's only by float reordering). Every launch covers a small grid, well under the 50 ms of AGENTS.md.
#include <hip/hip_runtime.h>

#define NM_HIDDEN 1024
#define NM_HEADS 8
#define NM_HD 128
#define NM_CACHE 8  // CONV_K - 1: the depthwise convolutions' frames carried between chunks
#define NM_CONV_K 9
#define NM_FFN_HALF 512  // HIDDEN / 2: the sinusoidal positions' frequencies

// Y[c][r][fp] = the subsampling convolution's padded input, fp in [0, F + 3) (two zeros before the frequencies, one after) and
// r in [0, Tb): pre zero rows, then (when has_cache) the cache's row cache[c][fp] (already padded), then the T rows of X[c][t][f].
extern "C" __global__ void __launch_bounds__(256)
nem_pad_sub(const float* __restrict__ X, int C, int T, int F, int Tb, int pre, const float* __restrict__ cache, int has_cache,
            float* __restrict__ Y) {
    const int Fp = F + 3;
    const long n = (long)C * Tb * Fp;
    const long idx = (long)blockIdx.x * 256 + threadIdx.x;
    if (idx >= n) return;
    const int fp = (int)(idx % Fp);
    const int r = (int)((idx / Fp) % Tb);
    const int c = (int)(idx / ((long)Tb * Fp));
    float v = 0.f;
    if (r >= pre) {
        if (has_cache && r == pre) {
            v = cache[(long)c * Fp + fp];
        } else {
            const int t = r - pre - (has_cache ? 1 : 0), f = fp - 2;
            if (t < T && f >= 0 && f < F) v = X[((long)c * T + t) * F + f];
        }
    }
    Y[idx] = v;
}

// dst[c][fp] = Y[c][Tb - 1][fp]: the padded input's last row, the subsampling's cache for the next chunk
extern "C" __global__ void __launch_bounds__(256)
nem_last_row(const float* __restrict__ Y, int C, int Tb, int Fp, float* __restrict__ dst) {
    const long idx = (long)blockIdx.x * 256 + threadIdx.x;
    if (idx >= (long)C * Fp) return;
    const long c = idx / Fp, fp = idx % Fp;
    dst[idx] = Y[(c * Tb + (Tb - 1)) * Fp + fp];
}

// The 3 x 3 convolution with stride 2 on the padded X[c][Tin][Fin]: Y[co][t][f] (To x Fo), the depthwise form reads channel co
// only (W [co][3][3]); otherwise W [cout][cin][3][3] over every input channel. relu clamps the output at zero.
extern "C" __global__ void __launch_bounds__(256)
nem_conv3s2(const float* __restrict__ X, int cin, int Tin, int Fin, const float* __restrict__ W, const float* __restrict__ b,
            int cout, int depthwise, int relu, float* __restrict__ Y, int To, int Fo) {
    const long n = (long)cout * To * Fo;
    const long idx = (long)blockIdx.x * 256 + threadIdx.x;
    if (idx >= n) return;
    const int f = (int)(idx % Fo), t = (int)((idx / Fo) % To), co = (int)(idx / ((long)To * Fo));
    float acc = b[co];
    if (depthwise) {
        for (int kh = 0; kh < 3; ++kh)
            for (int kw = 0; kw < 3; ++kw)
                acc += W[(co * 3 + kh) * 3 + kw] * X[((long)co * Tin + 2 * t + kh) * Fin + 2 * f + kw];
    } else {
        for (int ci = 0; ci < cin; ++ci)
            for (int kh = 0; kh < 3; ++kh)
                for (int kw = 0; kw < 3; ++kw)
                    acc += W[((co * cin + ci) * 3 + kh) * 3 + kw] * X[((long)ci * Tin + 2 * t + kh) * Fin + 2 * f + kw];
    }
    if (relu && acc < 0.f) acc = 0.f;
    Y[idx] = acc;
}

// The 1 x 1 convolution on X[ci][T][F] with W [cout][cin]: out[co][t][f] (tok 0), or the token rows out[t][co][f] (tok 1: the
// subsampling's flatten, [T][cout * F]); relu clamps at zero. The launch covers the elements from base on (pointwise() in
// nemotron_gpu.cpp splits a grid into pieces, each under 50 ms on the device).
extern "C" __global__ void __launch_bounds__(256)
nem_pointwise(const float* __restrict__ X, const float* __restrict__ W, const float* __restrict__ b, int cout, int cin, int T, int F,
              int relu, int tok, float* __restrict__ Y, long base) {
    const long n = (long)cout * T * F;
    const long idx = base + (long)blockIdx.x * 256 + threadIdx.x;
    if (idx >= n) return;
    const int f = (int)(idx % F), t = (int)((idx / F) % T), co = (int)(idx / ((long)T * F));
    float acc = b[co];
    for (int ci = 0; ci < cin; ++ci) acc += W[(long)co * cin + ci] * X[((long)ci * T + t) * F + f];
    if (relu && acc < 0.f) acc = 0.f;
    const long o = tok ? ((long)t * cout + co) * F + f : idx;
    Y[o] = acc;
}

// pos[k][2i] = sin((S - 1 - k) inv_freq[i]), pos[k][2i + 1] = cos(...), for the Pp = 2S - 1 relative positions k and i < 512; inv_freq[i]
// = 10000^(-2i / 1024) (the host's float values)
extern "C" __global__ void __launch_bounds__(256) nem_sinpos(float* __restrict__ pos, int S, int Pp) {
    const long n = (long)Pp * NM_FFN_HALF;
    const long idx = (long)blockIdx.x * 256 + threadIdx.x;
    if (idx >= n) return;
    const int k = (int)(idx / NM_FFN_HALF), i = (int)(idx % NM_FFN_HALF);
    const float inv = (float)pow(10000.0, -2.0 * (double)i / (double)NM_HIDDEN);
    const double ang = (double)(S - 1 - k) * (double)inv;
    pos[(long)k * NM_HIDDEN + 2 * i] = (float)sin(ang);
    pos[(long)k * NM_HIDDEN + 2 * i + 1] = (float)cos(ang);
}

// bdr[h][i][p] = (Q[i] + bias_v) . RK[p] over the head h's 128 columns: the positional term of every query (T x Pp per head). The
// launch covers the elements from base on (bdr() in nemotron_gpu.cpp splits the grid).
extern "C" __global__ void __launch_bounds__(256)
nem_bdr(const float* __restrict__ Q, const float* __restrict__ RK, const float* __restrict__ bv, int T, int Pp, float* __restrict__ bdr,
        long base) {
    const long n = (long)NM_HEADS * T * Pp;
    const long idx = base + (long)blockIdx.x * 256 + threadIdx.x;
    if (idx >= n) return;
    const int p = (int)(idx % Pp), i = (int)((idx / Pp) % T), h = (int)(idx / ((long)Pp * T));
    const int ho = h * NM_HD;
    float acc = 0.f;
    for (int e = 0; e < NM_HD; ++e) acc += (Q[(long)i * NM_HIDDEN + ho + e] + bv[ho + e]) * RK[(long)p * NM_HIDDEN + ho + e];
    bdr[idx] = acc;
}

// The attention of one query row i and head h (grid (T, heads), 128 threads): the scores (Q + bias_u) . K_j plus the positional term
// through transformers' rel_shift (the flat index of the padded (Q, P + 1) matrix; bdr as nem_bdr gives it), the chunked-limited mask
// (the query's chunk less the key's, 0 .. Lc, the chunks c frames long, the query at P + i), the scale, a softmax over the S keys,
// and the context row: sum_j p_j V_j. Shared: the query (128) and the S scores.
extern "C" __global__ void __launch_bounds__(128)
nem_rel_attn(const float* __restrict__ Q, const float* __restrict__ Kf, const float* __restrict__ Vf, const float* __restrict__ bdr,
             const float* __restrict__ bu, int T, int S, int P, int Pp, int c, int Lc, float scale, float* __restrict__ ctx) {
    extern __shared__ float sm[];
    float* qu = sm;           // NM_HD
    float* score = sm + NM_HD;  // S
    const int i = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const int ho = h * NM_HD;
    const float neg_inf = -__builtin_inff();
    qu[d] = Q[(long)i * NM_HIDDEN + ho + d] + bu[ho + d];
    __syncthreads();
    for (int j = d; j < S; j += NM_HD) {
        float ac = 0.f;
        const float* kr = Kf + (long)j * NM_HIDDEN + ho;
        for (int e = 0; e < NM_HD; ++e) ac += qu[e] * kr[e];
        const long mi = (long)i * Pp + j;
        const long r = mi / T, col = mi % T;
        const long e2 = (r + 1) * T + col;
        const long i2 = e2 / (Pp + 1), c2 = e2 % (Pp + 1);
        const float bd = c2 == 0 ? 0.f : bdr[((long)h * T + i2) * Pp + (c2 - 1)];
        const long qc = (long)(P + i) / c, kc = (long)j / c;
        const long dc = qc - kc;
        score[j] = (dc >= 0 && dc <= Lc) ? scale * (ac + bd) : neg_inf;
    }
    __syncthreads();
    if (d == 0) {
        float mx = neg_inf;
        for (int j = 0; j < S; ++j) mx = score[j] > mx ? score[j] : mx;
        float sum = 0.f;
        for (int j = 0; j < S; ++j) {
            score[j] = expf(score[j] - mx);
            sum += score[j];
        }
        for (int j = 0; j < S; ++j) score[j] /= sum;
    }
    __syncthreads();
    float acc = 0.f;
    for (int j = 0; j < S; ++j) acc += score[j] * Vf[(long)j * NM_HIDDEN + ho + d];
    ctx[(long)i * NM_HIDDEN + ho + d] = acc;
}

// G[t][ch] = A[t][ch] sigmoid(A[t][HIDDEN + ch]): the convolution module's GLU (A [T][2 HIDDEN])
extern "C" __global__ void __launch_bounds__(256) nem_glu(const float* __restrict__ A, int T, float* __restrict__ G) {
    const long n = (long)T * NM_HIDDEN;
    const long idx = (long)blockIdx.x * 256 + threadIdx.x;
    if (idx >= n) return;
    const long t = idx / NM_HIDDEN, ch = idx % NM_HIDDEN;
    const float a = A[t * 2 * NM_HIDDEN + ch];
    const float g = A[t * 2 * NM_HIDDEN + NM_HIDDEN + ch];
    G[idx] = a * (1.0f / (1.0f + expf(-g)));
}

// D[t][ch] = sum_k w[ch][k] padded[t + k][ch]: the causal depthwise convolution (kernel 9) over [cache | G] (the cache's 8 frames
// first: cache [8][HIDDEN] is read, not written; nem_cache_update writes it after this kernel)
extern "C" __global__ void __launch_bounds__(256)
nem_dwconv(const float* __restrict__ cache, const float* __restrict__ G, const float* __restrict__ w, int T, float* __restrict__ D) {
    const long n = (long)T * NM_HIDDEN;
    const long idx = (long)blockIdx.x * 256 + threadIdx.x;
    if (idx >= n) return;
    const long t = idx / NM_HIDDEN, ch = idx % NM_HIDDEN;
    float acc = 0.f;
    for (int k = 0; k < NM_CONV_K; ++k) {
        const long r = t + k;
        const float v = r < NM_CACHE ? cache[r * NM_HIDDEN + ch] : G[(r - NM_CACHE) * NM_HIDDEN + ch];
        acc += w[ch * NM_CONV_K + k] * v;
    }
    D[idx] = acc;
}

// the depthwise convolution's cache for the next chunk: its last 8 frames of [cache | G]. A thread owns one channel's column, so the
// column is read in full before it is written.
extern "C" __global__ void __launch_bounds__(256)
nem_cache_update(float* __restrict__ cache, const float* __restrict__ G, int T) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= NM_HIDDEN) return;
    float next[NM_CACHE];
    for (int r = 0; r < NM_CACHE; ++r) {
        const int q = r + T;
        next[r] = q < NM_CACHE ? cache[q * NM_HIDDEN + ch] : G[(q - NM_CACHE) * NM_HIDDEN + ch];
    }
    for (int r = 0; r < NM_CACHE; ++r) cache[r * NM_HIDDEN + ch] = next[r];
}

// y += alpha x (the residual adds: alpha 0.5 for the feed-forward half steps, 1 for the attention and the convolution)
extern "C" __global__ void __launch_bounds__(256) nem_axpy(float* __restrict__ y, const float* __restrict__ x, float alpha, long n) {
    const long idx = (long)blockIdx.x * 256 + threadIdx.x;
    if (idx >= n) return;
    y[idx] += alpha * x[idx];
}

// dst[i] = src[i] (device-visible buffers; the attention caches)
extern "C" __global__ void __launch_bounds__(256) nem_copy(float* __restrict__ dst, const float* __restrict__ src, long n) {
    const long idx = (long)blockIdx.x * 256 + threadIdx.x;
    if (idx >= n) return;
    dst[idx] = src[idx];
}

// y[t][o] = bias[o] + sum_i x[t][i] W[o][i] for the rows t < T (x [T][in], W [out][in] read in place, y [T][out], bias null or
// [out]). The encoder's linears have few rows (T is the chunk's encoder frames: at most 14 at right context 13). A wavefront (32
// lanes: the device is built with -mno-wavefrontsize64) computes one output row: it reads the row once, in coalesced order, and
// holds 16 rows' sums in registers (more rows: the next tile of 16, the row read again from the cache). The block is eight
// wavefronts, eight rows. vec4: the row and the rows of x are 16-byte aligned and in % 4 == 0, so the loads are float4s.
extern "C" __global__ void __launch_bounds__(256)
nem_linear(const float* __restrict__ x, int T, const float* __restrict__ W, const float* __restrict__ bias, int in, int out,
           float* __restrict__ y, int vec4) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int o = blockIdx.x * 8 + wave;
    if (o >= out) return;
    const float* w = W + (long)o * in;
    const float bo = bias ? bias[o] : 0.f;
    for (int t0 = 0; t0 < T; t0 += 16) {
        float acc[16];
        for (int j = 0; j < 16; ++j) acc[j] = 0.f;
        if (vec4) {
            const float4* w4 = reinterpret_cast<const float4*>(w);
            const int n4 = in / 4;
            for (int k = lane; k < n4; k += 32) {
                const float4 wv = w4[k];
                for (int j = 0; j < 16; ++j) {
                    const int t = t0 + j;
                    if (t < T) {
                        const float4 xv = reinterpret_cast<const float4*>(x + (long)t * in)[k];
                        acc[j] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
                    }
                }
            }
        } else {
            for (int k = lane; k < in; k += 32) {
                const float wk = w[k];
                for (int j = 0; j < 16; ++j) {
                    const int t = t0 + j;
                    if (t < T) acc[j] += wk * x[(long)t * in + k];
                }
            }
        }
        for (int j = 0; j < 16; ++j) {
            float v = acc[j];
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
            if (lane == 0 && t0 + j < T) y[(long)(t0 + j) * out + o] = v + bo;
        }
    }
}
