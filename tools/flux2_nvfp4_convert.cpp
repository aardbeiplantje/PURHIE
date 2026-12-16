/* flux2_nvfp4_convert.cpp -- FLUX.2's BFL checkpoint to the NVFP4 layout the engine reads (src/flux2_dit.cpp's lin(), the U8 branch;
 * tools/flux2_nvfp4_decode.py decodes the same layout). Two commands:
 *   flux2_nvfp4_convert convert SRC.safetensors DST.safetensors
 *       each linear stored as F8_E4M3 with a per-tensor weight_scale becomes NVFP4: weight U8 [out][in / 2] (the high nibble is the even
 *       input), weight_scale F8_E4M3 [out][in / 16] in cuBLAS's blocked order, weight_scale_2 F32 (a scalar). Its input_scale is kept, and
 *       every other tensor is copied byte for byte. out must be a multiple of 128 and in a multiple of 64 (the loader's blocks).
 *   flux2_nvfp4_convert check DST.safetensors SRC.safetensors
 *       decodes DST's NVFP4 linears as the engine does and reports each layer's relative error against SRC (the F8 weights times their
 *       weight_scale, or BF16 as stored), and the ratio of the layer's amax to 6 * 448 * weight_scale_2. Copied tensors must match SRC
 *       byte for byte. A wrong nibble or scale order gives about 1.45; a sound 4-bit layer about 0.1.
 * The quantiser (the NVFP4 rule): weight_scale_2 = amax / (6 * 448) over the tensor; per 16 inputs of a row the block scale is
 * amax_block / (6 * weight_scale_2) rounded to E4M3; each code is the nearest E2M1 value (0 .. 6) of x / (block scale * weight_scale_2),
 * with its sign. A block whose scale rounds to zero quantises to zero.
 * Usage: flux2_nvfp4_convert convert|check A B (run from anywhere; the files are read in place). */
#include "quantize.h"
#include "safetensors_mmap.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

namespace {

const float kE2M1[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
/* the midpoints between neighbouring E2M1 magnitudes: a value above one of them rounds up to the next */
const float kE2M1Mid[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.f};

struct Tables {
    float fp8[256];  /* E4M3 bytes to float (0x7f and 0xff are NaN; the positive values 0x00 .. 0x7e ascend) */
    Tables() {
        for (int b = 0; b < 256; ++b) fp8[b] = qz_fp8_e4m3_to_fp32((uint8_t)b);
    }
};

const Tables& tables() {
    static const Tables t;
    return t;
}

/* the E4M3 byte nearest to x >= 0 (ties to the even byte; values above 448 take 448) */
uint8_t e4m3_nearest(const Tables& t, float x) {
    if (!(x > 0.f)) return 0;
    if (x >= t.fp8[126]) return 126;
    const int h = (int)(std::lower_bound(t.fp8, t.fp8 + 127, x) - t.fp8);  /* the first value >= x; x > 0, so h >= 1 */
    const int l = h - 1;
    const float dl = x - t.fp8[l], dh = t.fp8[h] - x;
    if (dl < dh) return (uint8_t)l;
    if (dh < dl) return (uint8_t)h;
    return (uint8_t)((l & 1) == 0 ? l : h);
}

/* the E2M1 magnitude index nearest to t >= 0 */
int e2m1_nearest(float t) {
    int i = 0;
    while (i < 7 && t > kE2M1Mid[i]) ++i;
    return i;
}

/* the byte of block scale (row r, block column g) in the blocked order: tiles of 128 rows by 4 block columns, 512 bytes each, the
 * tiles row-major over (row / 128, column / 4); a tile's bytes by (row % 32, row / 32 % 4, column % 4) */
size_t scale_offset(size_t r, size_t g, size_t tile_cols) {
    return ((r >> 7) * tile_cols + (g >> 2)) * 512 + (r & 31) * 16 + ((r >> 5) & 3) * 4 + (g & 3);
}

bool nvfp4_shape_ok(size_t out, size_t in) { return out % 128 == 0 && in % 64 == 0; }

bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string json_escape(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
    }
    return out;
}

/* a linear this converter quantises: a 2-D F8_E4M3 weight with a per-tensor F32 weight_scale */
bool is_fp8_linear(const st_model_t* m, const char* name) {
    const st_tensor_t* t = st_find(m, name);
    if (!t || strcmp(t->dtype, "F8_E4M3") || t->ndim != 2 || !ends_with(name, ".weight")) return false;
    const std::string base = std::string(name).substr(0, strlen(name) - 7);
    const st_tensor_t* ws = st_find(m, (base + ".weight_scale").c_str());
    return ws && !strcmp(ws->dtype, "F32");
}

struct Linear {
    size_t out = 0, in = 0;
    std::vector<float> w;  /* [out][in] */
};

/* a linear's weights as float: an F8_E4M3 weight times its per-tensor weight_scale, or a BF16 weight as stored */
bool read_linear(const st_model_t* m, const std::string& base, const Tables& t, Linear& L) {
    const st_tensor_t* wt = st_find(m, (base + ".weight").c_str());
    if (!wt || wt->ndim != 2) return false;
    L.out = (size_t)wt->shape[0];
    L.in = (size_t)wt->shape[1];
    const size_t n = L.out * L.in;
    L.w.assign(n, 0.f);
    if (!strcmp(wt->dtype, "F8_E4M3")) {
        const st_tensor_t* ws = st_find(m, (base + ".weight_scale").c_str());
        if (!ws || strcmp(ws->dtype, "F32") || ws->bytes != 4) return false;
        float s = 1.f;
        memcpy(&s, ws->data, 4);
        const uint8_t* b = (const uint8_t*)wt->data;
#pragma omp parallel for
        for (long i = 0; i < (long)n; ++i) L.w[(size_t)i] = t.fp8[b[i]] * s;
    } else if (!strcmp(wt->dtype, "BF16")) {
        const uint16_t* b = (const uint16_t*)wt->data;
        for (size_t i = 0; i < n; ++i) {
            const uint32_t bits = (uint32_t)b[i] << 16;
            memcpy(&L.w[i], &bits, 4);
        }
    } else {
        return false;
    }
    return true;
}

struct Quant {
    std::vector<uint8_t> codes;   /* [out][in / 2] */
    std::vector<uint8_t> scales;  /* out * in / 16 bytes, blocked */
    float s2 = 1.f;               /* weight_scale_2 */
};

Quant quantize(const Linear& L, const Tables& t) {
    const size_t out = L.out, in = L.in, tc = in / 64;
    Quant q;
    float amax = 0.f;
#pragma omp parallel for reduction(max : amax)
    for (long i = 0; i < (long)(out * in); ++i) amax = std::max(amax, std::fabs(L.w[(size_t)i]));
    q.s2 = amax > 0.f ? amax / (6.f * 448.f) : 1.f;
    q.codes.assign(out * in / 2, 0);
    q.scales.assign(out * in / 16, 0);
#pragma omp parallel for schedule(static)
    for (long r = 0; r < (long)out; ++r) {
        const float* row = L.w.data() + (size_t)r * in;
        uint8_t* crow = q.codes.data() + (size_t)r * (in / 2);
        for (size_t g = 0; g < in / 16; ++g) {
            const float* x = row + 16 * g;
            float ab = 0.f;
            for (int j = 0; j < 16; ++j) ab = std::max(ab, std::fabs(x[j]));
            const uint8_t bs = e4m3_nearest(t, ab / (6.f * q.s2));
            q.scales[scale_offset((size_t)r, g, tc)] = bs;
            const float denom = t.fp8[bs] * q.s2;
            for (int j = 0; j < 16; ++j) {
                uint8_t code = 0;
                if (denom > 0.f) {
                    const int mag = e2m1_nearest(std::fabs(x[j]) / denom);
                    code = (uint8_t)((mag && x[j] < 0.f) ? (8 | mag) : mag);
                }
                const size_t c = 16 * g + (size_t)j;
                crow[c / 2] |= (uint8_t)((c & 1) ? code : (code << 4));  /* the even input is the high nibble */
            }
        }
    }
    return q;
}

/* a code's value: E2M1 (the sign in bit 3) times the block scale and the tensor's weight_scale_2 */
float nvfp4_value(uint8_t code, float block, float s2) {
    const float v = kE2M1[code & 7] * block * s2;
    return (code & 8) ? -v : v;
}

enum class Kind { Copy, Codes, Scales, Scale2 };

struct Item {
    Kind kind;
    std::string name;   /* the output's name (Copy: the source's too) */
    std::string base;   /* Codes, Scales, Scale2: the linear's name without ".weight" */
    std::string dtype;
    std::vector<int64_t> shape;
    size_t bytes;
};

int convert(const char* src_path, const char* dst_path) {
    st_model_t* m = st_open(src_path);
    if (!m) {
        fprintf(stderr, "flux2_nvfp4_convert: %s: %s\n", src_path, st_last_error());
        return 1;
    }
    const Tables& t = tables();
    const int n = st_n_tensors(m);
    std::set<std::string> bases;  /* the linears converted, in the order of the file */
    std::vector<std::string> order;
    for (int i = 0; i < n; ++i) {
        const char* name = st_tensor_name(m, i);
        if (!is_fp8_linear(m, name)) continue;
        const st_tensor_t* wt = st_find(m, name);
        if (!nvfp4_shape_ok((size_t)wt->shape[0], (size_t)wt->shape[1])) {
            fprintf(stderr, "flux2_nvfp4_convert: %s is %lld x %lld, not a multiple of 128 x 64\n", name, (long long)wt->shape[0],
                    (long long)wt->shape[1]);
            return 1;
        }
        const std::string base(name, strlen(name) - 7);
        bases.insert(base);
        order.push_back(base);
    }
    std::vector<Item> items;
    for (int i = 0; i < n; ++i) {
        const char* cname = st_tensor_name(m, i);
        const std::string name(cname);
        if (is_fp8_linear(m, cname)) {
            const st_tensor_t* wt = st_find(m, cname);
            const size_t out = (size_t)wt->shape[0], in = (size_t)wt->shape[1];
            const std::string base = name.substr(0, name.size() - 7);
            items.push_back({Kind::Codes, base + ".weight", base, "U8", {(int64_t)out, (int64_t)(in / 2)}, out * in / 2});
            items.push_back({Kind::Scales, base + ".weight_scale", base, "F8_E4M3", {(int64_t)out, (int64_t)(in / 16)}, out * in / 16});
            items.push_back({Kind::Scale2, base + ".weight_scale_2", base, "F32", {}, 4});
            continue;
        }
        if (ends_with(name, ".weight_scale")) {  /* the FP8's per-tensor scale: folded into the NVFP4 scales, so not kept */
            const std::string part = name.substr(0, name.size() - 13);
            if (bases.count(part)) continue;
        }
        const st_tensor_t* tt = st_find(m, cname);
        std::vector<int64_t> shape(tt->shape, tt->shape + tt->ndim);
        items.push_back({Kind::Copy, name, "", tt->dtype, shape, tt->bytes});
    }
    std::string layers;
    for (const std::string& b : order) {
        if (!layers.empty()) layers += ", ";
        layers += "\\\"" + b + "\\\": {\\\"format\\\": \\\"nvfp4\\\"}";
    }
    std::string hdr = "{\"__metadata__\": {\"_quantization_metadata\": \"{\\\"format_version\\\": \\\"1.0\\\", \\\"layers\\\": {" + layers +
                      "}}\"}";
    size_t off = 0;
    for (const Item& it : items) {
        std::string shape = "[";
        for (size_t k = 0; k < it.shape.size(); ++k) shape += (k ? ", " : "") + std::to_string(it.shape[k]);
        shape += "]";
        hdr += ", \"" + json_escape(it.name) + "\": {\"dtype\": \"" + it.dtype + "\", \"shape\": " + shape + ", \"data_offsets\": [" +
               std::to_string(off) + ", " + std::to_string(off + it.bytes) + "]}";
        off += it.bytes;
    }
    hdr += "}";
    while (hdr.size() % 8) hdr += ' ';

    FILE* f = fopen(dst_path, "wb");
    if (!f) {
        fprintf(stderr, "flux2_nvfp4_convert: cannot write %s\n", dst_path);
        return 1;
    }
    const uint64_t hl = hdr.size();
    bool ok = fwrite(&hl, 8, 1, f) == 1 && fwrite(hdr.data(), 1, hdr.size(), f) == hdr.size();
    Linear L;
    Quant q;
    const auto t0 = std::chrono::steady_clock::now();
    size_t done = 0;
    for (const Item& it : items) {
        if (!ok) break;
        switch (it.kind) {
            case Kind::Copy: {
                const st_tensor_t* tt = st_find(m, it.name.c_str());
                ok = tt && tt->bytes == it.bytes && fwrite(tt->data, 1, it.bytes, f) == it.bytes;
                break;
            }
            case Kind::Codes:
                ok = read_linear(m, it.base, t, L);
                if (ok) {
                    q = quantize(L, t);
                    ok = fwrite(q.codes.data(), 1, q.codes.size(), f) == q.codes.size();
                    ++done;
                    if (done % 16 == 0)
                        fprintf(stderr, "flux2_nvfp4_convert: %zu of %zu linears, %.0f s\n", done, order.size(),
                                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                }
                break;
            case Kind::Scales:
                ok = fwrite(q.scales.data(), 1, q.scales.size(), f) == q.scales.size();
                break;
            case Kind::Scale2:
                ok = fwrite(&q.s2, 1, 4, f) == 4;
                break;
        }
    }
    const long end = ftell(f);
    const bool closed = fclose(f) == 0;
    if (!ok || !closed || end != (long)(8 + hdr.size() + off)) {
        fprintf(stderr, "flux2_nvfp4_convert: writing %s failed\n", dst_path);
        return 1;
    }
    printf("flux2_nvfp4_convert: %zu linears to NVFP4, %zu tensors in all, %.2f GB, %.0f s\n", order.size(), items.size(),
           (double)end / 1e9, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return 0;
}

int check(const char* dst_path, const char* src_path) {
    st_model_t* d = st_open(dst_path);
    if (!d) {
        fprintf(stderr, "flux2_nvfp4_convert: %s: %s\n", dst_path, st_last_error());
        return 1;
    }
    st_model_t* s = st_open(src_path);
    if (!s) {
        fprintf(stderr, "flux2_nvfp4_convert: %s: %s\n", src_path, st_last_error());
        return 1;
    }
    const Tables& t = tables();
    const int n = st_n_tensors(d);
    int layers = 0, bad = 0;
    double rel_sum = 0.0, rel_max = 0.0;
    std::string worst;
    for (int i = 0; i < n; ++i) {
        const std::string name = st_tensor_name(d, i);
        const st_tensor_t* wt = st_find(d, name.c_str());
        if (strcmp(wt->dtype, "U8") || wt->ndim != 2 || !ends_with(name, ".weight")) continue;
        const std::string base = name.substr(0, name.size() - 7);
        const st_tensor_t* bs = st_find(d, (base + ".weight_scale").c_str());
        const st_tensor_t* s2t = st_find(d, (base + ".weight_scale_2").c_str());
        Linear L;
        if (!bs || !s2t || strcmp(bs->dtype, "F8_E4M3") || s2t->bytes != 4 || !read_linear(s, base, t, L)) {
            printf("[FAIL] %s: no source, or no scales in the NVFP4 file\n", base.c_str());
            ++bad;
            continue;
        }
        float s2 = 0.f;
        memcpy(&s2, s2t->data, 4);
        const size_t out = (size_t)wt->shape[0], in = (size_t)wt->shape[1] * 2;
        if (out != L.out || in != L.in || !nvfp4_shape_ok(out, in)) {
            printf("[FAIL] %s: shape %zu x %zu against the source's %zu x %zu\n", base.c_str(), out, in, L.out, L.in);
            ++bad;
            continue;
        }
        const size_t tc = in / 64;
        const uint8_t* codes = (const uint8_t*)wt->data;
        const uint8_t* sc = (const uint8_t*)bs->data;
        double num = 0.0, den = 0.0, amax = 0.0;
#pragma omp parallel for reduction(+ : num, den) reduction(max : amax)
        for (long r = 0; r < (long)out; ++r) {
            for (size_t c = 0; c < in; ++c) {
                const uint8_t b = codes[(size_t)r * (in / 2) + c / 2];
                const uint8_t code = (c & 1) ? (uint8_t)(b & 15) : (uint8_t)(b >> 4);
                const float block = t.fp8[sc[scale_offset((size_t)r, c / 16, tc)]];
                const double v = nvfp4_value(code, block, s2);
                const double w = L.w[(size_t)r * in + c];
                num += (v - w) * (v - w);
                den += w * w;
                amax = std::max(amax, std::fabs(w));
            }
        }
        const double rel = std::sqrt(num / den);
        const double ratio = amax / (6.0 * 448.0 * (double)s2);
        printf("%-48s rel %.4f  amax / (6 * 448 * s2) %.4f\n", base.c_str(), rel, ratio);
        ++layers;
        rel_sum += rel;
        if (rel > rel_max) {
            rel_max = rel;
            worst = base;
        }
    }
    /* the copied tensors: the same bytes as the source's, and no source tensor missing (the converted linears' F8 weights and
     * their per-tensor scales are replaced, not missing) */
    int same = 0, differ = 0, absent = 0, missing = 0;
    std::string first_absent;
    for (int i = 0; i < n; ++i) {
        const std::string name = st_tensor_name(d, i);
        const st_tensor_t* wt = st_find(d, name.c_str());
        if (!strcmp(wt->dtype, "U8") || !strcmp(wt->dtype, "F8_E4M3")) continue;
        if (ends_with(name, ".weight_scale_2")) continue;
        const st_tensor_t* st = st_find(s, name.c_str());
        if (!st) {  /* an NVFP4 input_scale of a BF16 source (the FP8 source has them): not a mismatch */
            if (!absent) first_absent = name;
            ++absent;
        } else if (strcmp(st->dtype, wt->dtype) || st->bytes != wt->bytes || memcmp(st->data, wt->data, wt->bytes) != 0) {
            ++differ;
        } else {
            ++same;
        }
    }
    const int ns = st_n_tensors(s);
    for (int i = 0; i < ns; ++i) {
        const std::string name = st_tensor_name(s, i);
        if (is_fp8_linear(s, name.c_str())) continue;
        if (ends_with(name, ".weight_scale")) {
            const std::string part = name.substr(0, name.size() - 13);
            if (is_fp8_linear(s, (part + ".weight").c_str())) continue;
        }
        if (!st_find(d, name.c_str())) ++missing;
    }
    printf("\n%d NVFP4 linears; relative error mean %.4f, max %.4f (%s)\n", layers, layers ? rel_sum / layers : 0.0, rel_max,
           worst.c_str());
    printf("copied tensors: %d identical, %d differ, %d not in the source (first: %s); source tensors missing from the file: %d\n", same,
           differ, absent, first_absent.c_str(), missing);
    const bool pass = bad == 0 && layers > 0 && differ == 0 && missing == 0 && rel_max < 0.2;
    printf("%s (a layer above 0.2 relative error, or a mismatch, fails)\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 4 && !strcmp(argv[1], "convert")) return convert(argv[2], argv[3]);
    if (argc == 4 && !strcmp(argv[1], "check")) return check(argv[2], argv[3]);
    fprintf(stderr, "usage: %s convert SRC.safetensors DST.safetensors\n       %s check DST.safetensors SRC.safetensors\n", argv[0], argv[0]);
    return 2;
}
