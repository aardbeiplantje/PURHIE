/* The Gemma 4 image processor on the host (see gemma4_preprocess.h). The resize follows Pillow's bicubic (a = -0.5) with
 * antialiasing: the filter's support scales with the reduction, the weights are normalized and held as 22-bit fixed point,
 * and each pass (horizontal, then vertical) rounds and clamps to uint8. */
#include "gemma4_preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace {

thread_local std::string g_err;
const int kPrecision = 22;

double bicubic(double x) {
    const double a = -0.5;
    x = std::fabs(x);
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

/* One axis: for each output index, the first input index and the fixed-point weights (scaled by 2^22). */
struct Axis {
    std::vector<int> xmin, count;
    std::vector<int64_t> weights;  /* [out][max_count] */
    int max_count = 0;
};

double bilinear(double x) {
    x = std::fabs(x);
    return x < 1.0 ? 1.0 - x : 0.0;
}

/* filter: bicubic (support 2) or bilinear (support 1), as Pillow's */
Axis make_axis(int in_n, int out_n, double (*filter)(double) = bicubic, double fsupport = 2.0) {
    Axis ax;
    double scale = (double)in_n / (double)out_n;
    double filterscale = std::max(scale, 1.0);
    double support = fsupport * filterscale;
    ax.max_count = (int)std::ceil(support * 2.0) + 2;
    ax.xmin.resize(out_n);
    ax.count.resize(out_n);
    ax.weights.assign((size_t)out_n * ax.max_count, 0);
    for (int i = 0; i < out_n; i++) {
        double center = scale * (i + 0.5);
        int xmin = (int)(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = (int)(center + support + 0.5);
        if (xmax > in_n) xmax = in_n;
        xmax -= xmin;
        std::vector<double> w(xmax > 0 ? xmax : 0);
        double total = 0.0;
        for (int j = 0; j < xmax; j++) {
            w[j] = filter((j + xmin - center + 0.5) / filterscale);
            total += w[j];
        }
        ax.xmin[i] = xmin;
        ax.count[i] = xmax;
        for (int j = 0; j < xmax; j++) {
            double k = total != 0.0 ? w[j] / total : 0.0;
            double scaled = k * (double)(1 << kPrecision);
            ax.weights[(size_t)i * ax.max_count + j] = (int64_t)(scaled < 0 ? scaled - 0.5 : scaled + 0.5);
        }
    }
    return ax;
}

inline uint8_t clip8(int64_t v) {
    v >>= kPrecision;
    return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
}

/* A plane [rows][cols] of uint8, resized along the columns (horizontal) into [rows][out_cols] */
std::vector<uint8_t> pass_h(const std::vector<uint8_t>& src, int rows, int cols, const Axis& ax, int out_cols) {
    std::vector<uint8_t> dst((size_t)rows * out_cols);
    for (int y = 0; y < rows; y++) {
        const uint8_t* s = src.data() + (size_t)y * cols;
        uint8_t* d = dst.data() + (size_t)y * out_cols;
        for (int i = 0; i < out_cols; i++) {
            int64_t ss = 1LL << (kPrecision - 1);
            const int64_t* w = ax.weights.data() + (size_t)i * ax.max_count;
            for (int j = 0; j < ax.count[i]; j++) ss += (int64_t)s[ax.xmin[i] + j] * w[j];
            d[i] = clip8(ss);
        }
    }
    return dst;
}

/* the same along the rows (vertical) */
std::vector<uint8_t> pass_v(const std::vector<uint8_t>& src, int cols, const Axis& ax, int out_rows) {
    std::vector<uint8_t> dst((size_t)out_rows * cols);
    for (int i = 0; i < out_rows; i++) {
        const int64_t* w = ax.weights.data() + (size_t)i * ax.max_count;
        uint8_t* d = dst.data() + (size_t)i * cols;
        for (int x = 0; x < cols; x++) {
            int64_t ss = 1LL << (kPrecision - 1);
            for (int j = 0; j < ax.count[i]; j++) ss += (int64_t)src[(size_t)(ax.xmin[i] + j) * cols + x] * w[j];
            d[x] = clip8(ss);
        }
    }
    return dst;
}

}  // namespace

const char* g4p_last_error(void) { return g_err.c_str(); }

int g4p_preprocess(const uint8_t* chw, int channels, int height, int width, int patch, int pool, int max_soft,
                   float* pixels, int32_t* pos, int* n_soft) {
    if (!chw || !pixels || !pos || !n_soft || channels != 3 || height <= 0 || width <= 0) {
        g_err = "g4p_preprocess: a NULL argument, or not 3 channels";
        return -1;
    }
    const int64_t max_patches = (int64_t)max_soft * pool * pool;
    const int side = pool * patch;  /* the sizes are multiples of this */

    /* the aspect-ratio-preserving size (get_aspect_ratio_preserving_size) */
    double total_px = (double)height * width;
    double target_px = (double)max_patches * patch * patch;
    double factor = std::sqrt(target_px / total_px);
    int64_t th = (int64_t)std::floor(factor * height / side) * side;
    int64_t tw = (int64_t)std::floor(factor * width / side) * side;
    int64_t max_side = (max_patches / (pool * pool)) * side;
    if (th == 0 && tw == 0) {
        g_err = "g4p_preprocess: the picture is too thin to resize";
        return -1;
    }
    if (th == 0) {
        th = side;
        tw = std::min<int64_t>((int64_t)std::floor((double)width / height) * side, max_side);
    } else if (tw == 0) {
        tw = side;
        th = std::min<int64_t>((int64_t)std::floor((double)height / width) * side, max_side);
    }

    /* resize (only when the size changes), then rescale by 1 / 255 (the processor's float32 factor) */
    std::vector<uint8_t> cur((size_t)channels * height * width);
    std::copy(chw, chw + cur.size(), cur.begin());
    const float rf = (float)0.00392156862745098;
    int64_t out_h = th, out_w = tw;
    std::vector<float> chans((size_t)channels * out_h * out_w);
    for (int c = 0; c < channels; c++) {
        std::vector<uint8_t> p(cur.begin() + (size_t)c * height * width, cur.begin() + (size_t)(c + 1) * height * width);
        if (out_h != height || out_w != width) {
            Axis hx = make_axis(width, (int)out_w);
            p = pass_h(p, height, width, hx, (int)out_w);
            Axis vx = make_axis(height, (int)out_h);
            p = pass_v(p, (int)out_w, vx, (int)out_h);
        }
        for (int64_t i = 0; i < out_h * out_w; i++) chans[(size_t)c * out_h * out_w + i] = p[i] * rf;
    }
    /* patchify: patch (py, px) holds its pixels row by row, the channels last: index (r * patch + c) * channels + ch */
    const int64_t ph = out_h / patch, pw = out_w / patch;
    const int64_t real = ph * pw;
    if (real > max_patches) {
        g_err = "g4p_preprocess: the picture gives " + std::to_string(real) + " patches, more than " +
                std::to_string(max_patches);
        return -1;
    }
    if (real % (pool * pool) != 0) {
        g_err = "g4p_preprocess: the patch grid is not a multiple of the pooling";
        return -1;
    }
    const int pix = patch * patch * channels;
    for (int64_t py = 0; py < ph; py++) {
        for (int64_t px = 0; px < pw; px++) {
            int64_t t = py * pw + px;
            float* dst = pixels + t * pix;
            for (int r = 0; r < patch; r++)
                for (int c = 0; c < patch; c++)
                    for (int ch = 0; ch < channels; ch++)
                        dst[(r * patch + c) * channels + ch] =
                            chans[(size_t)ch * out_h * out_w + (size_t)(py * patch + r) * out_w + (px * patch + c)];
            pos[2 * t] = (int32_t)px;
            pos[2 * t + 1] = (int32_t)py;
        }
    }
    for (int64_t t = real; t < max_patches; t++) {
        std::fill(pixels + t * pix, pixels + (t + 1) * pix, 0.f);
        pos[2 * t] = -1;
        pos[2 * t + 1] = -1;
    }
    *n_soft = (int)(real / (pool * pool));
    return 0;
}

int g3p_preprocess(const uint8_t* chw, int channels, int height, int width, int size, float* out) {
    if (!chw || !out || channels != 3 || height <= 0 || width <= 0 || size <= 0) {
        g_err = "g3p_preprocess: a NULL argument, or not 3 channels";
        return -1;
    }
    /* the bilinear antialiased resize to size x size (the aspect ratio is not kept), then rescale by 1 / 255 (the
     * processor's float32 factor) and normalize with mean 0.5 and std 0.5 */
    const float rf = (float)0.00392156862745098;
    const size_t plane = (size_t)size * size;
    for (int c = 0; c < channels; c++) {
        std::vector<uint8_t> p(chw + (size_t)c * height * width, chw + (size_t)(c + 1) * height * width);
        if (size != height || size != width) {
            Axis hx = make_axis(width, size, bilinear, 1.0);
            p = pass_h(p, height, width, hx, size);
            Axis vx = make_axis(height, size, bilinear, 1.0);
            p = pass_v(p, size, vx, size);
        }
        for (size_t i = 0; i < plane; i++) out[(size_t)c * plane + i] = (p[i] * rf - 0.5f) / 0.5f;
    }
    return 0;
}
