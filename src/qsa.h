// qsa.h -- QSA sparse attention for qwen4exp (llama.cpp's qwen4exp build_qsa_top_k / build_attn_qsa): the indexer of a
// full-attention layer with compress_ratio 4 picks, per row, the top K blocks of 4 positions and the tail, and the
// row attends to those positions only. The math and the cache layout are in qsa.hip.
//
// qsa_index is run for each such layer before its attention (attention_forward_opts with sel / nsel set, which
// runs the sparse partial with qsa_sparse_partial and then the usual combine). Its I and P rows (the raw keys and the
// pools in the KV cache's indexer segments) must be reserved (kv_cache_reserve) for the positions it writes.

#ifndef QSA_H
#define QSA_H

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// The indexer's key and query width and its query heads (indexer.key_length, indexer.head_count of the model)
#ifndef QSA_IDIM
#define QSA_IDIM 128
#endif
#ifndef QSA_IH
#define QSA_IH 4
#endif

// Positions per sparse-partial chunk (one workgroup of 256 threads: one entry each)
#define QSA_CHUNK 256

// Query heads per KV head the sparse partial takes (its workgroup holds them all in registers and LDS)
#define QSA_GQA_MAX 8

// Chunks per row of the sparse partial for top_blocks selected blocks: 4 positions each plus the tail (at most 3)
static inline int qsa_nch(int top_blocks) { return (4 * top_blocks + 3 + QSA_CHUNK - 1) / QSA_CHUNK; }

// Loads qsa.co (kernel_loader: the embedded object, or co_path). 0, or -1 on error. Idempotent.
int qsa_gpu_init(const char* co_path);
void qsa_gpu_free(void);

typedef struct {
    const float* ixk;        // [T][QSA_IDIM] the rows' raw index_k_proj outputs
    float* ixq;              // [T][QSA_IH][QSA_IDIM] the rows' raw index_q_proj outputs in; normed and rotated out
    const float* qnorm;      // [QSA_IDIM] index_q_norm
    const float* knorm;      // [QSA_IDIM] index_k_norm
    __half* I0;              // this layer's raw keys in block 0 (kv_cache_idx_i0)
    __half* P0;              // this layer's pools in block 0 (kv_cache_idx_p0)
    long long bstride;       // the cache's block stride in halves
    int shift;               // log2 of the positions per block (>= 2)
    int B;                   // positions per block
    int pos0;                // position of row 0
    int T;                   // rows
    int n_rot;               // rotated dims of the indexer heads (the model's rope dimensions)
    int K;                   // blocks selected per row (indexer.top_k / 4)
    float base;              // rope frequency base
    float eps;               // RMSNorm epsilon
    float* scores;           // scratch: [scores_cap] floats
    long long scores_cap;
    int* sel;                // [T][sel_stride] the selected positions per row (the sparse partial's input)
    int sel_stride;          // >= 4 K + 4
    int* nsel;               // [T] their counts
} qsa_index_args;

// Stores the rows' raw keys, pools the groups they complete, computes the queries and selects each row's positions
// (into sel / nsel). hipSuccess, or the first failing launch's error.
hipError_t qsa_index(const qsa_index_args* a, hipStream_t stream);

// Partial attention over each row's selected positions: grid (n_kv, nch, rows) per launch, several launches for many
// rows, 256 threads, head_dim 256. The query heads of a KV head (n_q / n_kv of them, at most QSA_GQA_MAX) share one
// workgroup's reads of the keys and values. Writes the partial results attn_combine reads (part_ml [T][n_q][nch][2],
// part_acc [T][n_q][nch][256]). q is [T][n_q][256] as attn_prep leaves it. sel / nsel as qsa_index's. kv_stride and
// kv_bstride are multiples of 8.
hipError_t qsa_sparse_partial(const float* q, const __half* K, const __half* V, int kv_stride, int kv_shift,
                              long long kv_bstride, const int* sel, int sel_stride, const int* nsel, int n_q, int n_kv,
                              float scale, int nch, float* part_ml, float* part_acc, int T, hipStream_t stream);

#ifdef __cplusplus
}
#endif

#endif  // QSA_H
