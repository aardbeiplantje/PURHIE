// qsa_select_verify -- the QSA indexer's selection (qsa_index: the store, pools, queries, scores and qsa_select) against
// a host reference of the cut it implements, on the scores the GPU computed.
//
//   INFERENCE_KERNEL_DIR=build/co qsa_select_verify
//
// Random keys and queries in the indexer's layout (blocks of 256 positions, 4-position pools), and rows at every
// remainder of the position mod 4 (the tail s = 0 .. 3). Scenarios: rows whose visible blocks exceed K (the cut), rows
// at or under K (the dense case), and all-zero queries, which make every score 0 and so every block a tie: the cut then
// takes the first blocks in block order. The reference ranks the blocks by (score descending, block ascending), takes
// K blocks (K + 1 when the tail has fewer than 3 cells), keeps the last of them, in block order, to its first 3 - s cells,
// and appends the tail. Exit 0 when every row's count and positions match.

#include "qsa.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#define CK(x)                                                                             \
    do {                                                                                  \
        hipError_t e_ = (x);                                                              \
        if (e_ != hipSuccess) {                                                           \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(e_));    \
            return 1;                                                                     \
        }                                                                                 \
    } while (0)

static const int SHIFT = 8, B = 1 << SHIFT, IDIM = 128, IH = 4, NROT = 64, MAXT = 4, MAXPOS = 4200;
static const float BASE = 10000.0f, EPS = 1e-6f;
static const int NBLK = MAXPOS / B + 2;
static const long long BSTRIDE = (long long)B * IDIM;  // halves per block

struct Case {
    const char* name;
    int pos0, T, K;
    bool zero_q;
};

// The expected selection of row z (position q = pos0 + z) from the scores of its row (sc: V values, block order)
static void reference(int q, int K, const float* sc, std::vector<int>& cells) {
    const int V = (q + 1) >> 2, s = q + 1 - 4 * V;
    cells.clear();
    if (V <= K) {
        for (int b = 0; b < V; ++b)
            for (int j = 0; j < 4; ++j) cells.push_back(4 * b + j);
    } else {
        const int kb = s == 3 ? K : K + 1, last_n = s == 3 ? 4 : 3 - s;
        std::vector<int> order(V);
        for (int b = 0; b < V; ++b) order[b] = b;
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            float fa = sc[a], fb = sc[b];
            if (fa != fb) return fa > fb;
            return a < b;
        });
        std::vector<int> n(V, 0);
        for (int i = 0; i < kb; ++i) n[order[i]] = i == kb - 1 ? last_n : 4;
        for (int b = 0; b < V; ++b)
            for (int j = 0; j < n[b]; ++j) cells.push_back(4 * b + j);
    }
    for (int j = 0; j < s; ++j) cells.push_back(4 * V + j);
}

int main() {
    if (qsa_gpu_init("qsa.co") != 0) {
        fprintf(stderr, "cannot load qsa.co (set INFERENCE_KERNEL_DIR)\n");
        return 2;
    }
    const Case cases[] = {
        {"cut, random queries", 2100, 4, 512, false},
        {"cut, zero queries (all ties)", 2100, 4, 512, true},
        {"cut, K 64, random", 4000, 4, 64, false},
        {"cut, K 64, zero queries", 4000, 4, 64, true},
        {"dense (V <= K)", 1000, 4, 512, false},
    };
    const int K_MAX = 512, SEL_STRIDE = 4 * K_MAX + 4;
    std::vector<__half> hI((size_t)NBLK * BSTRIDE), hP((size_t)NBLK * BSTRIDE);
    float *dixk, *dixq, *dixk1, *dixq1, *dqn, *dkn, *dsc;
    __half *dI, *dP;
    int *dsel, *dnsel, *dsel1, *dnsel1;
    CK(hipMalloc(&dixk, MAXT * IDIM * sizeof(float)));
    CK(hipMalloc(&dixq, MAXT * IH * IDIM * sizeof(float)));
    CK(hipMalloc(&dixk1, (size_t)MAXPOS * IDIM * sizeof(float)));
    CK(hipMalloc(&dixq1, (size_t)MAXPOS * IH * IDIM * sizeof(float)));
    CK(hipMalloc(&dqn, IDIM * sizeof(float)));
    CK(hipMalloc(&dkn, IDIM * sizeof(float)));
    CK(hipMalloc(&dsc, (size_t)MAXT * (MAXPOS / 4 + 1) * sizeof(float)));
    CK(hipMalloc(&dI, (size_t)NBLK * BSTRIDE * sizeof(__half)));
    CK(hipMalloc(&dP, (size_t)NBLK * BSTRIDE * sizeof(__half)));
    CK(hipMalloc(&dsel, (size_t)MAXT * SEL_STRIDE * sizeof(int)));
    CK(hipMalloc(&dnsel, MAXT * sizeof(int)));
    CK(hipMalloc(&dsel1, (size_t)MAXPOS * SEL_STRIDE * sizeof(int)));
    CK(hipMalloc(&dnsel1, MAXPOS * sizeof(int)));

    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float> ones(IDIM, 1.0f);
    CK(hipMemcpy(dqn, ones.data(), IDIM * sizeof(float), hipMemcpyHostToDevice));
    CK(hipMemcpy(dkn, ones.data(), IDIM * sizeof(float), hipMemcpyHostToDevice));

    int fails = 0;
    for (const Case& c : cases) {
        // The cache first: the keys of positions 0 .. pos0 - 1 (the pools of their groups are what the scores read)
        CK(hipMemset(dI, 0, (size_t)NBLK * BSTRIDE * sizeof(__half)));
        CK(hipMemset(dP, 0, (size_t)NBLK * BSTRIDE * sizeof(__half)));
        std::vector<float> pk((size_t)c.pos0 * IDIM), pq((size_t)c.pos0 * IH * IDIM);
        for (float& v : pk) v = u(rng);
        for (float& v : pq) v = u(rng);
        CK(hipMemcpy(dixk1, pk.data(), pk.size() * sizeof(float), hipMemcpyHostToDevice));
        CK(hipMemcpy(dixq1, pq.data(), pq.size() * sizeof(float), hipMemcpyHostToDevice));
        qsa_index_args p = {};
        p.ixk = dixk1;
        p.ixq = dixq1;
        p.qnorm = dqn;
        p.knorm = dkn;
        p.I0 = dI;
        p.P0 = dP;
        p.bstride = BSTRIDE;
        p.shift = SHIFT;
        p.B = B;
        p.pos0 = 0;
        p.T = c.pos0;
        p.n_rot = NROT;
        p.K = c.K;
        p.base = BASE;
        p.eps = EPS;
        p.scores = dsc;
        p.scores_cap = (long long)MAXT * (MAXPOS / 4 + 1);
        p.sel = dsel1;
        p.sel_stride = SEL_STRIDE;
        p.nsel = dnsel1;
        CK(qsa_index(&p, 0));

        // the rows: their keys and queries, and the selection under test
        std::vector<float> ixk((size_t)c.T * IDIM), ixq((size_t)c.T * IH * IDIM, 0.0f);
        for (float& v : ixk) v = u(rng);
        if (!c.zero_q)
            for (float& v : ixq) v = u(rng);
        CK(hipMemcpy(dixk, ixk.data(), ixk.size() * sizeof(float), hipMemcpyHostToDevice));
        CK(hipMemcpy(dixq, ixq.data(), ixq.size() * sizeof(float), hipMemcpyHostToDevice));
        CK(hipMemset(dsel, 0, (size_t)MAXT * SEL_STRIDE * sizeof(int)));

        qsa_index_args a = {};
        a.ixk = dixk;
        a.ixq = dixq;
        a.qnorm = dqn;
        a.knorm = dkn;
        a.I0 = dI;
        a.P0 = dP;
        a.bstride = BSTRIDE;
        a.shift = SHIFT;
        a.B = B;
        a.pos0 = c.pos0;
        a.T = c.T;
        a.n_rot = NROT;
        a.K = c.K;
        a.base = BASE;
        a.eps = EPS;
        a.scores = dsc;
        a.scores_cap = (long long)MAXT * (MAXPOS / 4 + 1);
        a.sel = dsel;
        a.sel_stride = SEL_STRIDE;
        a.nsel = dnsel;
        CK(qsa_index(&a, 0));
        CK(hipDeviceSynchronize());

        const int last = c.pos0 + c.T - 1, vcap = (last + 1) >> 2 > 0 ? (last + 1) >> 2 : 1;
        std::vector<float> sc((size_t)c.T * vcap, 0.0f);
        CK(hipMemcpy(sc.data(), dsc, sc.size() * sizeof(float), hipMemcpyDeviceToHost));
        std::vector<int> nsel(c.T), sel((size_t)c.T * SEL_STRIDE);
        CK(hipMemcpy(nsel.data(), dnsel, c.T * sizeof(int), hipMemcpyDeviceToHost));
        CK(hipMemcpy(sel.data(), dsel, sel.size() * sizeof(int), hipMemcpyDeviceToHost));

        int bad_rows = 0;
        for (int z = 0; z < c.T; ++z) {
            const int q = c.pos0 + z;
            // the scores of row z are the vcap-stride rows of qsa_score (grid y = the row)
            std::vector<int> want;
            reference(q, c.K, sc.data() + (size_t)z * vcap, want);
            bool ok = nsel[z] == (int)want.size();
            for (size_t i = 0; ok && i < want.size(); ++i) ok = sel[(size_t)z * SEL_STRIDE + i] == want[i];
            if (!ok) {
                ++bad_rows;
                printf("  row %d (q %d, s %d): nsel %d, expected %zu\n", z, q, (q + 1) % 4, nsel[z], want.size());
            }
        }
        fails += bad_rows > 0 ? 1 : 0;
        printf("%-30s: %s (%d of %d rows differ)\n", c.name, bad_rows == 0 ? "ok" : "MISMATCH", bad_rows, c.T);
    }

    (void)hipFree(dixk);
    (void)hipFree(dixq);
    (void)hipFree(dixk1);
    (void)hipFree(dixq1);
    (void)hipFree(dsel1);
    (void)hipFree(dnsel1);
    (void)hipFree(dqn);
    (void)hipFree(dkn);
    (void)hipFree(dsc);
    (void)hipFree(dI);
    (void)hipFree(dP);
    (void)hipFree(dsel);
    (void)hipFree(dnsel);
    printf("%s\n", fails == 0 ? "PASS" : "FAIL");
    return fails == 0 ? 0 : 1;
}
