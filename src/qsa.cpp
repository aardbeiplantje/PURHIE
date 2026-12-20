// qsa.cpp -- see qsa.h. The kernels are in qsa.hip (qsa.co).

#include "qsa.h"
#include "hip_note.h"

#include "inference_log.h"
#include "kernel_loader.h"

#include <algorithm>

static hipModule_t g_mod = nullptr;
static hipFunction_t f_store, f_pool, f_index_q, f_score, f_select, f_part;

int qsa_gpu_init(const char* co_path) {
    if (g_mod) return 0;
    if (kernel_module_load(&g_mod, co_path) != hipSuccess) {
        INFER_LOG("[qsa] cannot load %s\n", co_path);
        g_mod = nullptr;
        return -1;
    }
    const struct { hipFunction_t* f; const char* name; } fs[] = {
        {&f_store, "qsa_store_raw"}, {&f_pool, "qsa_pool"}, {&f_index_q, "qsa_index_q"},
        {&f_score, "qsa_score"},     {&f_select, "qsa_select"}, {&f_part, "qsa_attn_part"}};
    for (const auto& e : fs)
        if (HIP_NOTE_V(hipModuleGetFunction(e.f, g_mod, e.name)) != hipSuccess) {
            INFER_LOG("[qsa] kernel %s missing in %s\n", e.name, co_path);
            qsa_gpu_free();
            return -1;
        }
    return 0;
}

void qsa_gpu_free(void) {
    if (g_mod) HIP_NOTE(hipModuleUnload(g_mod));
    g_mod = nullptr;
}

static const int kIdim = 128;     // QSA_IDIM, QSA_IH in qsa.hip
static const int kPartRows = 512;  // rows per sparse-partial launch

hipError_t qsa_index(const qsa_index_args* a, hipStream_t stream) {
    if (!g_mod) return hipErrorInvalidDeviceFunction;
    if (!a || a->T <= 0 || a->pos0 < 0 || a->shift < 2 || a->B != (1 << a->shift) || a->K <= 0 || a->n_rot <= 0 ||
        a->n_rot > kIdim || a->n_rot % 2 != 0 || a->sel_stride < 4 * a->K + 4)
        return hipErrorInvalidValue;
    // qsa_score reads the pools as 16-byte vectors
    if ((reinterpret_cast<uintptr_t>(a->P0) & 15) != 0 || (a->bstride & 7) != 0) return hipErrorInvalidValue;
    qsa_index_args s = *a;
    const int T = s.T, last = s.pos0 + T - 1;
    // the groups whose last member is in this batch (their earlier members are cached): 4 g + 3 >= pos0, <= last
    const int g_first = s.pos0 / 4, g_last = last >= 3 ? (last - 3) / 4 : -1;
    hipError_t e;
    void* a_store[] = {(void*)&s.ixk, &s.I0, (void*)&s.bstride, (void*)&s.shift, (void*)&s.B, (void*)&s.pos0};
    e = hipModuleLaunchKernel(f_store, (unsigned)T, 1, 1, kIdim, 1, 1, 0, stream, a_store, nullptr);
    if (e != hipSuccess) return e;
    if (g_last >= g_first) {
        const int ng = g_last - g_first + 1;
        void* a_pool[] = {&s.I0, &s.P0, (void*)&s.bstride, (void*)&s.shift, (void*)&s.B, (void*)&s.knorm,
                          (void*)&s.n_rot, (void*)&s.base, (void*)&s.eps, (void*)&g_first};
        e = hipModuleLaunchKernel(f_pool, (unsigned)ng, 1, 1, kIdim, 1, 1, 0, stream, a_pool, nullptr);
        if (e != hipSuccess) return e;
    }
    void* a_q[] = {&s.ixq, (void*)&s.qnorm, (void*)&s.n_rot, (void*)&s.base, (void*)&s.eps, (void*)&s.pos0};
    e = hipModuleLaunchKernel(f_index_q, (unsigned)T, 1, 1, kIdim, 1, 1, 0, stream, a_q, nullptr);
    if (e != hipSuccess) return e;
    // the most visible blocks of any row of the batch; scores are needed only when it exceeds K
    const int vcap = (last + 1) >> 2 > 0 ? (last + 1) >> 2 : 1;
    const bool need_scores = vcap > s.K;
    int G = T;
    if (need_scores) {
        const long long per_row = vcap;
        G = (int)std::max<long long>(1, std::min<long long>(T, s.scores_cap / per_row));
        if (s.scores_cap < per_row) return hipErrorInvalidValue;
    }
    for (int zg0 = 0; zg0 < T; zg0 += G) {
        const int g = std::min(G, T - zg0);
        if (need_scores) {
            void* a_s[] = {&s.ixq, &s.P0, (void*)&s.bstride, (void*)&s.shift, (void*)&s.B, &s.scores,
                           (void*)&vcap, (void*)&s.pos0, (void*)&zg0};
            e = hipModuleLaunchKernel(f_score, (unsigned)((vcap + kIdim - 1) / kIdim), (unsigned)g, 1, kIdim, 1, 1, 0,
                                      stream, a_s, nullptr);
            if (e != hipSuccess) return e;
        }
        void* a_sel[] = {&s.scores, (void*)&vcap, (void*)&s.K, &s.sel, (void*)&s.sel_stride, &s.nsel,
                         (void*)&s.pos0, (void*)&zg0};
        e = hipModuleLaunchKernel(f_select, (unsigned)g, 1, 1, 256, 1, 1, 0, stream, a_sel, nullptr);
        if (e != hipSuccess) return e;
    }
    return hipSuccess;
}

hipError_t qsa_sparse_partial(const float* q, const __half* K, const __half* V, int kv_stride, int kv_shift,
                              long long kv_bstride, const int* sel, int sel_stride, const int* nsel, int n_q, int n_kv,
                              float scale, int nch, float* part_ml, float* part_acc, int T, hipStream_t stream) {
    if (!g_mod) return hipErrorInvalidDeviceFunction;
    if (n_q <= 0 || n_kv <= 0 || n_q % n_kv != 0 || n_q / n_kv > QSA_GQA_MAX || nch <= 0 || T <= 0 ||
        kv_stride <= 0 || kv_stride % 8 != 0 || kv_bstride <= 0 || kv_bstride % 8 != 0)
        return hipErrorInvalidValue;
    // One workgroup per (KV head, chunk, row): a row's keys and values are read once for all its query heads. The rows
    // go in launches of kPartRows (AGENTS.md: a launch stays under about 50 ms)
    for (int z0 = 0; z0 < T; z0 += kPartRows) {
        const int rows = std::min(kPartRows, T - z0);
        void* a[] = {(void*)&q,        (void*)&K,           (void*)&V,        (void*)&kv_stride, (void*)&kv_shift,
                     (void*)&kv_bstride, (void*)&sel,         (void*)&sel_stride, (void*)&nsel, (void*)&n_q,
                     (void*)&n_kv,      (void*)&scale,       (void*)&nch,      &part_ml,          &part_acc,
                     (void*)&z0};
        const hipError_t e = hipModuleLaunchKernel(f_part, (unsigned)n_kv, (unsigned)nch, (unsigned)rows, 256, 1, 1, 0,
                                                   stream, a, nullptr);
        if (e != hipSuccess) return e;
    }
    return hipSuccess;
}
