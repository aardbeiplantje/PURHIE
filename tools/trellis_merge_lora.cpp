/* trellis_merge_lora.cpp -- a LoRA merged into a BF16 safetensors checkpoint, on the host (no GPU). For each pair
 * <prefix>.lora_A.weight [r][in] and <prefix>.lora_B.weight [out][r] (both BF16), the base tensor <prefix>.weight [out][in]
 * becomes bf16(float(base) + (B @ A) * scale), scale = ALPHA / r (ALPHA defaults to r, so scale 1). B @ A is float32 from the
 * BF16 values; the rounding to BF16 is round to nearest, ties to even, NaN kept. Every other base tensor is copied byte for byte,
 * and OUT keeps the base file's header bytes, so only the weights' data differs.
 * Usage: trellis_merge_lora BASE.safetensors LORA.safetensors OUT.safetensors [ALPHA]
 * OUT is written as OUT.part and renamed into place at the end. An existing OUT is refused. Any error exits 1 with a message on
 * stderr and leaves neither OUT nor OUT.part behind. */
#include "safetensors_mmap.h"

#include <fcntl.h>
#include <omp.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

const int kMaxThreads = 16;
const size_t kChunk = (size_t)256 << 20;  /* the base is copied in pieces of this size */
const char kSuffixA[] = ".lora_A.weight";
const char kSuffixB[] = ".lora_B.weight";

/* the file being written: on any error it is closed and removed, so no OUT.part is left behind */
struct OutFile {
    std::string part, final;
    int fd = -1;
    bool created = false;  /* this run made OUT.part (an existing one is not ours to remove) */
};
OutFile g_out;

[[noreturn]] void fail(const std::string& msg) {
    fprintf(stderr, "trellis_merge_lora: %s\n", msg.c_str());
    if (g_out.fd >= 0) close(g_out.fd);
    if (g_out.created) unlink(g_out.part.c_str());
    exit(1);
}

std::string errno_text(const std::string& what) { return what + ": " + strerror(errno); }

bool ends_with(const std::string& s, const char* suffix) {
    const size_t n = strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

/* BF16 bits to float, and back: the rounding adds 0x7fff plus the lowest kept bit (ties to even) */
inline float bf16_to_f(uint16_t b) {
    const uint32_t bits = (uint32_t)b << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

inline uint16_t f_to_bf16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((bits >> 16) | 0x40);  /* a NaN stays a NaN */
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

/* a 16-bit value at a byte address that need not be aligned */
inline uint16_t ld16(const uint8_t* p) {
    uint16_t u;
    memcpy(&u, p, 2);
    return u;
}

/* writes all n bytes at off; a short write is continued, EINTR retried */
void pwrite_all(int fd, const void* buf, size_t n, off_t off) {
    const uint8_t* p = (const uint8_t*)buf;
    while (n > 0) {
        const ssize_t w = pwrite(fd, p, n, off);
        if (w < 0) {
            if (errno == EINTR) continue;
            fail(errno_text("write " + g_out.part));
        }
        if (w == 0) fail("write " + g_out.part + ": no bytes written");
        p += w;
        n -= (size_t)w;
        off += w;
    }
}

/* one LoRA pair with its base tensor: the shapes are checked, the data is read in place */
struct Job {
    std::string prefix;
    const st_tensor_t* base;
    const st_tensor_t* A;  /* [r][in] */
    const st_tensor_t* B;  /* [out][r] */
    size_t out, in, r;
    float scale;
};

/* the merged BF16 weight of one job (row-major [out][in]) */
std::vector<uint16_t> merge(const Job& j) {
    const size_t out = j.out, in = j.in, r = j.r;
    const uint8_t* base = (const uint8_t*)j.base->data;
    const uint8_t* A = (const uint8_t*)j.A->data;
    const uint8_t* B = (const uint8_t*)j.B->data;

    /* both factors as float: A's rows are streamed by the inner loop, so A is converted once */
    std::vector<float> Af(r * in), Bf(out * r);
#pragma omp parallel for schedule(static)
    for (long i = 0; i < (long)(r * in); ++i) Af[(size_t)i] = bf16_to_f(ld16(A + 2 * (size_t)i));
#pragma omp parallel for schedule(static)
    for (long i = 0; i < (long)(out * r); ++i) Bf[(size_t)i] = bf16_to_f(ld16(B + 2 * (size_t)i));

    std::vector<uint16_t> dst(out * in);
    const float scale = j.scale;
#pragma omp parallel
    {
        /* one row of B @ A at a time: acc += B[o][k] * row k of A, a loop over the columns that vectorises */
        std::vector<float> acc(in);
#pragma omp for schedule(static)
        for (long o = 0; o < (long)out; ++o) {
            std::fill(acc.begin(), acc.end(), 0.f);
            for (size_t k = 0; k < r; ++k) {
                const float b = Bf[(size_t)o * r + k];
                const float* ar = Af.data() + k * in;
                for (size_t c = 0; c < in; ++c) acc[c] += b * ar[c];
            }
            const uint8_t* brow = base + 2 * (size_t)o * in;
            uint16_t* drow = dst.data() + (size_t)o * in;
            for (size_t c = 0; c < in; ++c) drow[c] = f_to_bf16(bf16_to_f(ld16(brow + 2 * c)) + acc[c] * scale);
        }
    }
    return dst;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4 && argc != 5) {
        fprintf(stderr, "usage: %s BASE.safetensors LORA.safetensors OUT.safetensors [ALPHA]\n", argv[0]);
        return 1;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const char* base_path = argv[1];
    const char* lora_path = argv[2];
    const char* out_path = argv[3];

    /* the ALPHA argument: a finite number (scale = ALPHA / r) */
    double alpha_arg = 0.0;
    bool have_alpha = argc == 5;
    if (have_alpha) {
        char* end = nullptr;
        alpha_arg = strtod(argv[4], &end);
        if (end == argv[4] || *end != '\0' || !std::isfinite(alpha_arg)) fail(std::string("ALPHA is not a number: ") + argv[4]);
    }

    /* OUT must not exist: stat failing for another reason is an error too */
    struct stat sb;
    if (stat(out_path, &sb) == 0) fail(std::string(out_path) + " exists: refusing to overwrite it");
    if (errno != ENOENT) fail(errno_text(std::string("stat ") + out_path));

    st_model_t* bm = st_open(base_path);
    if (!bm) fail("base: " + std::string(st_last_error()));
    st_model_t* lm = st_open(lora_path);
    if (!lm) fail("LoRA: " + std::string(st_last_error()));

    /* group the LoRA tensors by prefix; a tensor that is neither A nor B is an error */
    struct Pair { int a = -1, b = -1; };
    std::map<std::string, Pair> pairs;
    const int nl = st_n_tensors(lm);
    for (int i = 0; i < nl; ++i) {
        const std::string name = st_tensor_name(lm, i);
        const bool isA = ends_with(name, kSuffixA), isB = ends_with(name, kSuffixB);
        if (!isA && !isB) fail("LoRA tensor " + name + " is neither " + kSuffixA + " nor " + kSuffixB);
        const size_t n = isA ? strlen(kSuffixA) : strlen(kSuffixB);
        Pair& p = pairs[name.substr(0, name.size() - n)];
        int& slot = isA ? p.a : p.b;
        if (slot >= 0) fail("LoRA tensor " + name + " is given twice");
        slot = i;
    }

    /* every pair needs both factors, a base tensor, and shapes that agree: A [r][in], B [out][r], base [out][in] */
    std::vector<Job> jobs;
    for (const auto& kv : pairs) {
        const std::string& prefix = kv.first;
        const Pair& p = kv.second;
        if (p.a < 0) fail("LoRA " + prefix + ".lora_B.weight has no lora_A.weight");
        if (p.b < 0) fail("LoRA " + prefix + ".lora_A.weight has no lora_B.weight");
        const std::string an = prefix + kSuffixA, bn = prefix + kSuffixB, wn = prefix + ".weight";
        const st_tensor_t* A = st_find(lm, an.c_str());
        const st_tensor_t* B = st_find(lm, bn.c_str());
        const st_tensor_t* W = st_find(bm, wn.c_str());
        if (!A || !B) fail("LoRA " + prefix + ": factor not found by name");
        if (!W) fail("base has no tensor " + wn + " for LoRA " + prefix);
        if (strcmp(A->dtype, "BF16") || strcmp(B->dtype, "BF16")) fail("LoRA " + prefix + ": factors must be BF16");
        if (strcmp(W->dtype, "BF16")) fail("base " + wn + " is " + W->dtype + ", not BF16");
        if (A->ndim != 2 || B->ndim != 2) fail("LoRA " + prefix + ": factors must be 2-D");
        if (W->ndim != 2) fail("base " + wn + " must be 2-D");
        const size_t r = (size_t)A->shape[0], in = (size_t)W->shape[1], out = (size_t)W->shape[0];
        if (r == 0) fail("LoRA " + an + " has rank 0");
        if ((size_t)A->shape[1] != in) fail("shape mismatch: " + an + " has in " + std::to_string(A->shape[1]) +
                                            ", base " + wn + " has " + std::to_string(in));
        if ((size_t)B->shape[0] != out || (size_t)B->shape[1] != r)
            fail("shape mismatch: " + bn + " is not [" + std::to_string(out) + "][" + std::to_string(r) + "]");
        if (A->bytes != r * in * 2 || B->bytes != out * r * 2 || W->bytes != out * in * 2)
            fail("malformed: a tensor of " + prefix + " does not hold its shape's bytes");
        Job j;
        j.prefix = prefix;
        j.base = W;
        j.A = A;
        j.B = B;
        j.out = out;
        j.in = in;
        j.r = r;
        j.scale = (float)((have_alpha ? alpha_arg : (double)r) / (double)r);
        jobs.push_back(j);
    }

    /* OUT.part is created exclusively: an existing one is not ours and is left alone (the error names it) */
    g_out.final = out_path;
    g_out.part = std::string(out_path) + ".part";
    g_out.fd = open(g_out.part.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (g_out.fd < 0) fail(errno_text("open " + g_out.part));
    g_out.created = true;

    /* the base file's bytes as they are, then each merged weight over its tensor's bytes */
    size_t base_bytes = 0;
    const uint8_t* base = (const uint8_t*)st_shard_base(bm, 0, &base_bytes);
    if (!base) fail("base: no mapping");
    for (size_t off = 0; off < base_bytes; off += kChunk) {
        const size_t n = std::min(kChunk, base_bytes - off);
        pwrite_all(g_out.fd, base + off, n, (off_t)off);
    }

    omp_set_num_threads(std::min(kMaxThreads, omp_get_max_threads()));
    for (const Job& j : jobs) {
        const std::vector<uint16_t> w = merge(j);
        const off_t off = (off_t)((const uint8_t*)j.base->data - base);
        pwrite_all(g_out.fd, w.data(), w.size() * 2, off);
    }

    if (fsync(g_out.fd) != 0) fail(errno_text("fsync " + g_out.part));
    const int fd = g_out.fd;
    g_out.fd = -1;
    if (close(fd) != 0) fail(errno_text("close " + g_out.part));
    if (rename(g_out.part.c_str(), g_out.final.c_str()) != 0)
        fail(errno_text("rename " + g_out.part + " to " + g_out.final));
    g_out.created = false;

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const size_t copied = (size_t)st_n_tensors(bm) - jobs.size();
    printf("pairs merged: %zu\n", jobs.size());
    printf("tensors copied: %zu\n", copied);
    printf("seconds: %.2f\n", secs);
    return 0;
}
