// qsa.hip -- QSA sparse attention (qwen4exp, Qwen3.8-Flash-Next family): the indexer's keys, block pools and queries,
// the top-k block selection, and the partial attention over each row's selected positions. See qsa.h.
//
// Reference: llama.cpp's qwen4exp.cpp build_qsa_top_k / build_attn_qsa and llama-memory-hybrid-idx.cpp set_input_qsa.
// A block b holds positions [4 b, 4 b + 4). Its pooled key is the mean of the members' RAW index_k_proj outputs, then
// RMSNorm (index_k_norm) and RoPE at 4 b. A query's indexer heads are index_q_proj's 4 x 128 values, RMSNorm'd per head
// (index_q_norm) and rotated at its position. A block scores sum over heads of relu(q_h . pooled_b). A row at q sees
// the complete blocks with 4 b + 3 <= q (floor((q + 1) / 4) of them) and the tail [4 floor((q + 1) / 4), q] (<= 3
// positions); it attends to the top K blocks by score plus the tail (all blocks when there are at most K).
//
// KV cache (kv_cache.h): per QSA layer a = the aux segment of each block: its raw keys I (B rows of IDIM halves, row
// p at I0 + (p >> shift) * bstride + (p & (B - 1)) * IDIM) and its pools P (B / 4 rows of IDIM halves, group g at
// P0 + (g >> (shift - 2)) * bstride + (g & (B / 4 - 1)) * IDIM). I0 and P0 are the layer's segment of block 0.
//
// Each launch is short: a row or a group of rows per workgroup (the GPU rule in AGENTS.md).

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#ifndef QSA_IDIM
#define QSA_IDIM 128   // indexer key and query width (indexer.key_length; qsa.h)
#endif
#ifndef QSA_IH
#define QSA_IH 4       // indexer query heads (indexer.head_count; qsa.h)
#endif

// RoPE, NeoX pairs (i, i + n_rot / 2) of the first n_rot values of v (length QSA_IDIM), at position pos. One thread
// per pair: thread i < n_rot / 2 owns values i and i + n_rot / 2 and no other thread touches them.
__device__ __forceinline__ void qsa_rope_pair(float* v, int i, int n_rot, float base, int pos) {
    const int half = n_rot / 2;
    const float theta = (float)pos * powf(base, -2.0f * (float)i / (float)n_rot);
    const float c = cosf(theta), s = sinf(theta);
    const float a = v[i], b = v[i + half];
    v[i] = a * c - b * s;
    v[i + half] = a * s + b * c;
}

// Raw keys of rows 0 .. T - 1 at pos0 ..: I[p][d] = ixk[z][d] (F16). grid (T), block QSA_IDIM.
extern "C" __global__ void qsa_store_raw(const float* ixk, __half* I0, long long bstride, int shift, int B, int pos0) {
    const int z = blockIdx.x, d = threadIdx.x;
    const int p = pos0 + z;
    __half* row = I0 + (size_t)(p >> shift) * (size_t)bstride + (size_t)(p & (B - 1)) * QSA_IDIM;
    row[d] = __float2half(ixk[(size_t)z * QSA_IDIM + d]);
}

// Pools of groups g0 .. g0 + gridDim.x - 1 (all four members in the cache): P[g] = RoPE_{4g}(RMSNorm(mean of I[4g + j]) *
// knorm). grid (groups), block QSA_IDIM.
extern "C" __global__ void qsa_pool(const __half* I0, __half* P0, long long bstride, int shift, int B,
                                    const float* knorm, int n_rot, float base, float eps, int g0) {
    __shared__ float v[QSA_IDIM];
    __shared__ float red[QSA_IDIM];
    const int g = g0 + blockIdx.x, d = threadIdx.x;
    const int p0 = 4 * g;
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int p = p0 + j;
        s += __half2float(I0[(size_t)(p >> shift) * (size_t)bstride + (size_t)(p & (B - 1)) * QSA_IDIM + d]);
    }
    s *= 0.25f;
    red[d] = s * s;
    __syncthreads();
    for (int o = QSA_IDIM / 2; o > 0; o >>= 1) {
        if (d < o) red[d] += red[d + o];
        __syncthreads();
    }
    const float rms = rsqrtf(red[0] / (float)QSA_IDIM + eps);
    v[d] = s * rms * knorm[d];
    __syncthreads();
    if (d < n_rot / 2) qsa_rope_pair(v, d, n_rot, base, p0);
    __syncthreads();
    __half* row = P0 + (size_t)(g >> (shift - 2)) * (size_t)bstride + (size_t)(g & (B / 4 - 1)) * QSA_IDIM;
    row[d] = __float2half(v[d]);
}

// Indexer queries of rows 0 .. T - 1 in place: ixq[z][h][d] = RoPE_{pos0 + z}(RMSNorm_h(ixq[z][h]) * qnorm[d]).
// grid (T), block QSA_IDIM.
extern "C" __global__ void qsa_index_q(float* ixq, const float* qnorm, int n_rot, float base, float eps, int pos0) {
    __shared__ float q[QSA_IH][QSA_IDIM];
    __shared__ float red[QSA_IDIM];
    const int z = blockIdx.x, d = threadIdx.x;
    float* row = ixq + (size_t)z * QSA_IH * QSA_IDIM;
#pragma unroll
    for (int h = 0; h < QSA_IH; ++h) q[h][d] = row[h * QSA_IDIM + d];
    __syncthreads();
#pragma unroll
    for (int h = 0; h < QSA_IH; ++h) {
        red[d] = q[h][d] * q[h][d];
        __syncthreads();
        for (int o = QSA_IDIM / 2; o > 0; o >>= 1) {
            if (d < o) red[d] += red[d + o];
            __syncthreads();
        }
        const float rms = rsqrtf(red[0] / (float)QSA_IDIM + eps);
        const float x = q[h][d] * rms * qnorm[d];
        __syncthreads();
        q[h][d] = x;
        __syncthreads();
    }
    if (d < n_rot / 2)
#pragma unroll
        for (int h = 0; h < QSA_IH; ++h) qsa_rope_pair(q[h], d, n_rot, base, pos0 + z);
    __syncthreads();
#pragma unroll
    for (int h = 0; h < QSA_IH; ++h) row[h * QSA_IDIM + d] = q[h][d];
}

// Block scores of rows zg0 + y (y = blockIdx.y), blocks b < V of that row (V = floor((q + 1) / 4), q its position):
// scores[y * vcap + b] = sum over heads of relu(q_h . P_b). grid (ceil(vcap / QSA_IDIM), G), block QSA_IDIM.
extern "C" __global__ void qsa_score(const float* ixq, const __half* P0, long long bstride, int shift, int B,
                                     float* scores, int vcap, int pos0, int zg0) {
    const int y = blockIdx.y, zt = zg0 + y;
    const int b = blockIdx.x * QSA_IDIM + threadIdx.x;
    const int V = (pos0 + zt + 1) >> 2;
    if (b >= V || b >= vcap) return;
    const float* q = ixq + (size_t)zt * QSA_IH * QSA_IDIM;
    const __half* P = P0 + (size_t)(b >> (shift - 2)) * (size_t)bstride + (size_t)(b & (B / 4 - 1)) * QSA_IDIM;
    float total = 0.0f;
    for (int h = 0; h < QSA_IH; ++h) {
        float dot = 0.0f;
        for (int d = 0; d < QSA_IDIM; ++d) dot += q[h * QSA_IDIM + d] * __half2float(P[d]);
        total += fmaxf(dot, 0.0f);
    }
    scores[(size_t)y * vcap + b] = total;
}

// Count of scores >= thr (bits of non-negative floats order like the floats) over b < V, for all threads of the
// workgroup; returns the count in every thread. cnt is LDS of 256 entries.
__device__ __forceinline__ unsigned qsa_count_ge(const float* sc, int V, unsigned thr, unsigned* cnt) {
    unsigned c = 0;
    for (int b = threadIdx.x; b < V; b += 256) c += __float_as_uint(sc[b]) >= thr;
    cnt[threadIdx.x] = c;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if ((int)threadIdx.x < o) cnt[threadIdx.x] += cnt[threadIdx.x + o];
        __syncthreads();
    }
    const unsigned total = cnt[0];
    __syncthreads();
    return total;
}

// The selected positions of rows zg0 + y: sel[z * sel_stride ..] = the positions of the selected blocks (ascending
// block order), then the tail, and nsel[z] their count. This is the reference's cut, indexer_top_k + 3 cells scored per
// block: with s = (q + 1) mod 4 tail cells, it takes K whole blocks and, unless s = 3, the first 3 - s cells of the next
// block in rank (score, then block index). Rows with at most K visible blocks select them all (the dense case). grid
// (G), block 256.
extern "C" __global__ void qsa_select(const float* scores, int vcap, int K, int* sel, int sel_stride, int* nsel,
                                      int pos0, int zg0) {
    __shared__ unsigned cnt[256];
    __shared__ int ca[256], ce[256], pa[256], pe[256];
    __shared__ unsigned tau_s;
    const int y = blockIdx.x, zt = zg0 + y, t = threadIdx.x;
    const int q = pos0 + zt, V = (q + 1) >> 2;
    const int s = q + 1 - 4 * V;  // the tail: positions 4 V .. q
    const float* sc = scores + (size_t)y * vcap;
    int* out = sel + (size_t)zt * sel_stride;
    int nc = 4 * V;  // cells of the whole blocks, before the tail
    if (V <= K) {
        for (int b = t; b < V; b += 256)
#pragma unroll
            for (int j = 0; j < 4; ++j) out[4 * b + j] = 4 * b + j;
    } else {
        // the blocks touched: K, plus the next in rank unless the tail has 3 cells; last_n cells of the last one
        const int kb = s == 3 ? K : K + 1;
        const int last_n = s == 3 ? 4 : 3 - s;
        // largest tau with count(>= tau) >= kb (count(>= 0) = V >= kb)
        unsigned lo = 0u, hi = 0x7f800000u;
        while (lo < hi) {
            const unsigned mid = lo + (hi - lo + 1) / 2;
            if ((int)qsa_count_ge(sc, V, mid, cnt) >= kb) lo = mid;
            else hi = mid - 1;
        }
        if (t == 0) tau_s = lo;
        __syncthreads();
        const unsigned tau = tau_s;
        const int c_gt = (int)qsa_count_ge(sc, V, tau + 1u, cnt);
        const int ties = kb - c_gt;  // >= 1: the last tie in block order is the one taken in part
        // per-thread ranges of blocks, in order: counts above tau and at tau
        const int chunk = (V + 255) / 256, b0 = t * chunk, b1 = min(V, b0 + chunk);
        int a = 0, e = 0;
        for (int b = b0; b < b1; ++b) {
            const unsigned bits = __float_as_uint(sc[b]);
            a += bits > tau;
            e += bits == tau;
        }
        ca[t] = a;
        ce[t] = e;
        __syncthreads();
        if (t == 0) {
            int sa = 0, se = 0;
            for (int u = 0; u < 256; ++u) {
                pa[u] = sa, pe[u] = se;
                sa += ca[u], se += ce[u];
            }
        }
        __syncthreads();
        // cells written before this thread's first block: whole blocks, plus the partial one if it comes earlier
        int cur = 4 * (pa[t] + min(pe[t], ties - 1)) + (pe[t] >= ties ? last_n : 0), re = 0;
        for (int b = b0; b < b1; ++b) {
            const unsigned bits = __float_as_uint(sc[b]);
            int n = 0;
            if (bits > tau) {
                n = 4;
            } else if (bits == tau) {
                const int gi = pe[t] + re;  // this tie's index among the ties at tau, in block order
                ++re;
                n = gi < ties - 1 ? 4 : (gi == ties - 1 ? last_n : 0);
            }
            for (int j = 0; j < n; ++j) out[cur + j] = 4 * b + j;
            cur += n;
        }
        nc = 4 * (kb - 1) + last_n;
    }
    // the tail: positions 4 V .. q (at most 3)
    const int tail0 = 4 * V;
    for (int j = t; j < s; j += 256) out[nc + j] = tail0 + j;
    if (t == 0) nsel[zt] = nc + s;
}

// Partial attention over the selected positions of rows z (blockIdx.z) for head h (blockIdx.x), chunk c (blockIdx.y:
// entries c * 256 .. c * 256 + 255 of the row's list). The partial (m, l, acc) per (row, head, chunk) is the layout
// attn_combine reads: part_ml[2 ((z n_q + h) nch + c)], part_acc[((z n_q + h) nch + c) D + d]. D is 256 (block size).
extern "C" __global__ void __launch_bounds__(256)
qsa_attn_part(const float* q, const __half* K, const __half* V, int kv_stride, int kv_shift, long long kv_bstride,
              const int* sel, int sel_stride, const int* nsel, int n_q, int n_kv, float scale, int nch,
              float* part_ml, float* part_acc) {
    __shared__ float sw[256], red[256], rsum[256];
    __shared__ int sp[256];
    const int h = blockIdx.x, c = blockIdx.y, z = blockIdx.z, t = threadIdx.x;
    const int kh = h / (n_q / n_kv);
    const int ns = nsel[z];
    const int e = c * 256 + t;
    const float* qz = q + ((size_t)z * n_q + h) * 256;
    int p = -1;
    float s = -INFINITY;
    if (e < ns) {
        p = sel[(size_t)z * sel_stride + e];
        const __half* kr = K + (size_t)(p >> kv_shift) * (size_t)kv_bstride + (size_t)(p & ((1 << kv_shift) - 1)) * kv_stride + kh * 256;
        float a = 0.0f;
        for (int d = 0; d < 256; ++d) a += qz[d] * __half2float(kr[d]);
        s = a * scale;
    }
    sp[t] = p;
    red[t] = s;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (t < o) red[t] = fmaxf(red[t], red[t + o]);
        __syncthreads();
    }
    const float M = red[0];
    const float Mref = M > -INFINITY ? M : 0.0f;
    const float w = p >= 0 ? __expf(s - Mref) : 0.0f;
    sw[t] = w;
    rsum[t] = w;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (t < o) rsum[t] += rsum[t + o];
        __syncthreads();
    }
    const float L = rsum[0];
    float acc = 0.0f;
    for (int i = 0; i < 256; ++i) {
        const int pi = sp[i];
        if (pi >= 0) {
            const __half* vr = V + (size_t)(pi >> kv_shift) * (size_t)kv_bstride + (size_t)(pi & ((1 << kv_shift) - 1)) * kv_stride + kh * 256;
            acc += sw[i] * __half2float(vr[t]);
        }
    }
    const size_t idx = ((size_t)z * n_q + h) * nch + c;
    part_acc[idx * 256 + t] = acc;
    if (t == 0) {
        part_ml[2 * idx] = M;
        part_ml[2 * idx + 1] = L;
    }
}
