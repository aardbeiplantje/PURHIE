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
__device__ __forceinline__ void qsa_unpack8(uint4 v, float* f);

// The block's row queries are staged in LDS once (every thread of the workgroup reads the same ones), and each block's
// key row is read as 16 x 16 bytes into registers. The dot products keep qsa_score's order (heads, then dims in
// ascending order), so the scores are the same bits as the element-wise version.
extern "C" __global__ void qsa_score(const float* ixq, const __half* P0, long long bstride, int shift, int B,
                                     float* scores, int vcap, int pos0, int zg0) {
    __shared__ float qs[QSA_IH * QSA_IDIM];
    const int y = blockIdx.y, zt = zg0 + y;
    const int b = blockIdx.x * QSA_IDIM + threadIdx.x;
    const int V = (pos0 + zt + 1) >> 2;
    const float* q = ixq + (size_t)zt * QSA_IH * QSA_IDIM;
    for (int i = threadIdx.x; i < QSA_IH * QSA_IDIM; i += blockDim.x) qs[i] = q[i];
    __syncthreads();
    if (b >= V || b >= vcap) return;
    const uint4* P = reinterpret_cast<const uint4*>(P0 + (size_t)(b >> (shift - 2)) * (size_t)bstride +
                                                    (size_t)(b & (B / 4 - 1)) * QSA_IDIM);
    uint4 pv[QSA_IDIM / 8];
#pragma unroll
    for (int j = 0; j < QSA_IDIM / 8; ++j) pv[j] = P[j];
    float total = 0.0f;
#pragma unroll
    for (int h = 0; h < QSA_IH; ++h) {
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < QSA_IDIM / 8; ++j) {
            float f[8];
            qsa_unpack8(pv[j], f);
#pragma unroll
            for (int k = 0; k < 8; ++k) dot += qs[h * QSA_IDIM + 8 * j + k] * f[k];
        }
        total += fmaxf(dot, 0.0f);
    }
    scores[(size_t)y * vcap + b] = total;
}

// The selected positions of rows zg0 + y: sel[z * sel_stride ..] = the positions of the selected blocks (ascending
// block order), then the tail, and nsel[z] their count. This is the reference's cut, indexer_top_k + 3 cells scored per
// block: with s = (q + 1) mod 4 tail cells, it takes K whole blocks and, unless s = 3, the first 3 - s cells of the next
// block in rank (score, then block index). Rows with at most K visible blocks select them all (the dense case). grid
// (G), block 256.
extern "C" __global__ void qsa_select(const float* scores, int vcap, int K, int* sel, int sel_stride, int* nsel,
                                      int pos0, int zg0) {
    __shared__ int hist[256], wsum[8];
    __shared__ int ca[256], ce[256], pa[256], pe[256];
    __shared__ unsigned pref_s;  // the radix select's prefix of tau, and the rank k of tau among its entries
    __shared__ int k_s;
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
        // tau, the kb-th largest score (the bits of non-negative floats order like them): a radix select over the 4 bytes
        // of the bits from the top. Each pass histograms the digit of the entries that match the prefix found so far, and
        // takes the digit where the rank k falls. At the end ties = kb - (the entries above tau) >= 1: the rank, among the
        // entries equal to tau, of the one taken in part (the last in block order). 4 passes of ~4 barriers each.
        if (t == 0) {
            pref_s = 0u;
            k_s = kb;
        }
        __syncthreads();
        for (int p = 0; p < 4; ++p) {
            const int sh = 24 - 8 * p;
            const unsigned hmask = p == 0 ? 0u : 0xFFFFFFFFu << (sh + 8), pref = pref_s;
            const int k = k_s;
            hist[t] = 0;
            __syncthreads();
            for (int b = t; b < V; b += 256) {
                const unsigned key = __float_as_uint(sc[b]);
                if ((key & hmask) == pref) atomicAdd(&hist[(key >> sh) & 255u], 1);
            }
            __syncthreads();
            // the entries with a digit >= t: this wave's suffix from lane t, plus the later waves' totals
            int v = hist[t];
            for (int o = 1; o < 32; o <<= 1) {
                const int n = __shfl_down(v, o, 32);
                if ((t & 31) + o < 32) v += n;
            }
            if ((t & 31) == 0) wsum[t >> 5] = v;
            __syncthreads();
            int S = v;
            for (int w = (t >> 5) + 1; w < 8; ++w) S += wsum[w];
            const int Sn = S - hist[t];  // digits > t
            if (Sn < k && k <= S) {      // the digit where the rank falls: exactly one thread
                pref_s = pref | ((unsigned)t << sh);
                k_s = k - Sn;
            }
            __syncthreads();
        }
        const unsigned tau = pref_s;
        const int ties = k_s;  // >= 1: the last tie in block order is the one taken in part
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

// Partial attention over the selected positions, one workgroup per (KV head, chunk, row): grid (n_kv, nch, T), 256
// threads. The G = n_q / n_kv query heads of a KV head share its keys and values, so each selected row is read once for
// all of them (G <= QSA_GQA_MAX). Output per head h: part_ml[2 ((z n_q + h) nch + c)] = (m, l) and
// part_acc[((z n_q + h) nch + c) 256 + d], the layout attn_combine reads.
//
// Scores: the chunk's 256 entries in 16 groups of 16 lanes. Lane l of a group holds dims 16 l .. 16 l + 15 of each head in
// registers, so a row is two 16-byte loads per lane, and the group reduces each head's dot product with 4 shuffles.
// Values: 8 groups of 32 lanes; lane l owns dims 8 l .. 8 l + 7 (one 16-byte load per row), and group w takes rows w,
// w + 8, ..., in batches of 8 rows whose loads are in flight together. The groups' sums meet in LDS, four heads at a time.
// The loads of the scores and values are issued in batches (8 rounds, 8 rows), so a batch costs one memory latency.
//
// The loads are unconditional: an entry past the row's count reads position 0 with weight 0, so no load waits on a
// branch and the loads of a loop can overlap.
#ifndef QSA_GQA_MAX
#define QSA_GQA_MAX 8  // query heads per KV head the kernel takes (qsa.h)
#endif

// v from the lane whose index differs in bits M (M < 16: within the lane's row of 16): DPP row_xmask, an ALU move instead
// of __shfl_xor's ds_bpermute through the LDS crossbar (as attention.hip's row_xor)
template <int M>
__device__ __forceinline__ float row_xor(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x160 | M, 0xf, 0xf, false));
}

__device__ __forceinline__ void qsa_unpack8(uint4 v, float* f) {
    const __half* h = reinterpret_cast<const __half*>(&v);
#pragma unroll
    for (int i = 0; i < 8; ++i) f[i] = __half2float(h[i]);
}

// The 16 bytes of lane `lane` (its 8 dims) of the value row of position p (-1: position 0, whose weight is 0)
__device__ __forceinline__ uint4 qsa_load_v(const __half* V, int p, int kv_shift, long long kv_bstride, int kv_stride,
                                            int kh, int lane) {
    const int pc = p >= 0 ? p : 0, pmask = (1 << kv_shift) - 1;
    return *reinterpret_cast<const uint4*>(V + (size_t)(pc >> kv_shift) * (size_t)kv_bstride +
                                           (size_t)(pc & pmask) * kv_stride + kh * 256 + lane * 8);
}

// One score round of a group: entry ee's 16 dims (kv: the two 16-byte halves of this lane's dims) against each head's
// query registers; the group's lane 0 writes the scores
__device__ __forceinline__ void qsa_score_entry(const uint4 (&kv)[2], const float (&qr)[QSA_GQA_MAX][16], int G, int ee,
                                                bool valid, int l, float scale, float (&sc)[QSA_GQA_MAX][256]) {
    float kf[16];
    qsa_unpack8(kv[0], kf);
    qsa_unpack8(kv[1], kf + 8);
#pragma unroll
    for (int j = 0; j < QSA_GQA_MAX; ++j) {
        if (j < G) {
            float a = 0.0f;
#pragma unroll
            for (int d = 0; d < 16; ++d) a += qr[j][d] * kf[d];
            a += row_xor<8>(a);
            a += row_xor<4>(a);
            a += row_xor<2>(a);
            a += row_xor<1>(a);
            if (l == 0) sc[j][ee] = valid ? a * scale : -INFINITY;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
qsa_attn_part(const float* q, const __half* K, const __half* V, int kv_stride, int kv_shift, long long kv_bstride,
              const int* sel, int sel_stride, const int* nsel, int n_q, int n_kv, float scale, int nch,
              float* part_ml, float* part_acc, int z0) {
    __shared__ float sc[QSA_GQA_MAX][256];   // scores, then weights: [head][entry]
    __shared__ int sp[256];                  // the chunk's positions; -1 past the row's count
    __shared__ float wmax[QSA_GQA_MAX][8];   // per wave: the largest score of each head
    __shared__ float wsum[QSA_GQA_MAX][8];   // per wave: the sum of each head's weights
    __shared__ float vred[8][4][256];        // value sums: [row group][head of a pass][dim]
    const int kh = blockIdx.x, c = blockIdx.y, z = blockIdx.z + z0, t = threadIdx.x;  // z0: the launch's first row
    const int G = n_q / n_kv;
    const int pmask = (1 << kv_shift) - 1;
    const int e0 = c * 256;
    const int g = t >> 4, l = t & 15;      // score groups: 16 lanes per entry
    const int wv = t >> 5, lane = t & 31;  // value groups: 32 lanes per row
    // the row's count and this chunk's entries of its selection, loaded together (one memory latency); an entry past the
    // count is -1 (sel_stride >= the count, so the clamped read stays in the row)
    const int ns = nsel[z];
    if (e0 >= ns) {
        // a chunk past the row's count has no entries: its partial is the empty one the code below writes (max -inf,
        // sum 0, accumulators 0), so the workgroup writes that and skips the rest (uniform: every thread has ns)
        for (int j = 0; j < G; ++j) part_acc[(((size_t)z * n_q + kh * G + j) * nch + c) * 256 + t] = 0.0f;
        if (t == 0) {
            for (int j = 0; j < G; ++j) {
                const size_t idx = ((size_t)z * n_q + kh * G + j) * nch + c;
                part_ml[2 * idx] = -INFINITY;
                part_ml[2 * idx + 1] = 0.0f;
            }
        }
        return;
    }
    const int raw = sel[(size_t)z * sel_stride + min(e0 + t, sel_stride - 1)];
    sp[t] = e0 + t < ns ? raw : -1;

    // this lane's dims of each query head of the KV head (lane l: dims 16 l .. 16 l + 15), in registers
    float qr[QSA_GQA_MAX][16];
#pragma unroll
    for (int j = 0; j < QSA_GQA_MAX; ++j) {
#pragma unroll
        for (int d = 0; d < 16; ++d) qr[j][d] = 0.0f;
        if (j < G) {
            const float* qz = q + ((size_t)z * n_q + kh * G + j) * 256 + (t & 15) * 16;
#pragma unroll
            for (int d = 0; d < 16; ++d) qr[j][d] = qz[d];
        }
    }
    __syncthreads();  // sp

    // Scores: group g takes entries g + 16 r, r = 0 .. 15, in two batches of 8 rounds (a batch's loads in flight together)
#pragma unroll 1
    for (int rb = 0; rb < 16; rb += 8) {
        uint4 kv[8][2];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int p = sp[(rb + i) * 16 + g];
            const int pc = p >= 0 ? p : 0;
            const uint4* kr = reinterpret_cast<const uint4*>(K + (size_t)(pc >> kv_shift) * (size_t)kv_bstride +
                                                             (size_t)(pc & pmask) * kv_stride + kh * 256 + l * 16);
            kv[i][0] = kr[0];
            kv[i][1] = kr[1];
        }
#pragma unroll
        for (int i = 0; i < 8; ++i)
            qsa_score_entry(kv[i], qr, G, (rb + i) * 16 + g, sp[(rb + i) * 16 + g] >= 0, l, scale, sc);
    }
    __syncthreads();

    // softmax over the chunk, per head: the maximum, then exp and the sum. Each wave reduces its 32 entries with shuffles,
    // and the 8 wave results meet in LDS (one barrier each)
#pragma unroll
    for (int j = 0; j < QSA_GQA_MAX; ++j) {
        float m = j < G ? sc[j][t] : -INFINITY;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 32));
        if (lane == 0) wmax[j][wv] = m;
    }
    __syncthreads();
    float Mraw[QSA_GQA_MAX], mref[QSA_GQA_MAX];
#pragma unroll
    for (int j = 0; j < QSA_GQA_MAX; ++j) {
        float m = wmax[j][0];
#pragma unroll
        for (int w8 = 1; w8 < 8; ++w8) m = fmaxf(m, wmax[j][w8]);
        Mraw[j] = m;
        mref[j] = m > -INFINITY ? m : 0.0f;
    }
    const bool valid = sp[t] >= 0;
#pragma unroll
    for (int j = 0; j < QSA_GQA_MAX; ++j) {
        float w = 0.0f;
        if (j < G && valid) w = __expf(sc[j][t] - mref[j]);
        if (j < G) sc[j][t] = w;
        float s = w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor(s, o, 32);
        if (lane == 0) wsum[j][wv] = s;
    }
    __syncthreads();
    float L[QSA_GQA_MAX];
#pragma unroll
    for (int j = 0; j < QSA_GQA_MAX; ++j) {
        float s = wsum[j][0];
#pragma unroll
        for (int w8 = 1; w8 < 8; ++w8) s += wsum[j][w8];
        L[j] = s;
    }

    // values: group wv (8 groups of 32 lanes) takes rows wv + 8 m, m = 0 .. 31, in 4 batches of 8 rows; lane l owns dims
    // 8 l .. 8 l + 7
    float acc[QSA_GQA_MAX][8];
#pragma unroll
    for (int j = 0; j < QSA_GQA_MAX; ++j) {
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[j][k] = 0.0f;
    }
#pragma unroll 1
    for (int b = 0; b < 4; ++b) {
        uint4 vv[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) vv[k] = qsa_load_v(V, sp[wv + 64 * b + 8 * k], kv_shift, kv_bstride, kv_stride, kh, lane);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = wv + 64 * b + 8 * k;
            float vf[8];
            qsa_unpack8(vv[k], vf);
#pragma unroll
            for (int j = 0; j < QSA_GQA_MAX; ++j) {
                if (j < G) {
                    const float w = sc[j][i];
#pragma unroll
                    for (int x = 0; x < 8; ++x) acc[j][x] += w * vf[x];
                }
            }
        }
    }

    // the 8 groups' sums, four heads per pass
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            if (pass * 4 + jj < G) {
#pragma unroll
                for (int k = 0; k < 8; ++k) vred[wv][jj][lane * 8 + k] = acc[pass * 4 + jj][k];
            }
        }
        __syncthreads();
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            if (pass * 4 + jj < G) {
                float s = 0.0f;
#pragma unroll
                for (int w8 = 0; w8 < 8; ++w8) s += vred[w8][jj][t];
                const size_t idx = ((size_t)z * n_q + kh * G + pass * 4 + jj) * nch + c;
                part_acc[idx * 256 + t] = s;
            }
        }
        __syncthreads();
    }
    if (t == 0) {
#pragma unroll
        for (int j = 0; j < QSA_GQA_MAX; ++j) {
            if (j < G) {
                const size_t idx = ((size_t)z * n_q + kh * G + j) * nch + c;
                part_ml[2 * idx] = Mraw[j];
                part_ml[2 * idx + 1] = L[j];
            }
        }
    }
}
