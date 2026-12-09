// nemotron_fuse_verify: the host path of the 40-locale successor (PLAN.md item 22, L1) against one clip's oracle dumps
// (tools/nemotron_oracle.py with NEMO_LANG, the same locale): the mel through the host's offline encoder against encoder.npy
// ([frames][1024]), and the decoder's input (the prompt projector, then encoder_projector) against fused.npy ([frames][640]).
// Both within 1e-3 of the largest value. The decoded text is printed (the oracle's offline.json has the reference).
//
//   nemotron_fuse_verify <model.gguf> <oracle clip dir> [locale]
//
// The host path is forced (NEMOTRON_DEVICE=cpu). Exit 0 when both checks hold, 1 when one does not, 2 on bad arguments or an
// error.
#include "nemotron_asr.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

struct Npy {
    std::vector<long long> shape;
    std::vector<float> data;  // C order
};

[[noreturn]] void die(const char* what, const char* why) {
    std::fprintf(stderr, "%s: %s\n", what, why);
    std::exit(2);
}

// a float32 (<f4) .npy file: C order, or column-major (fortran_order: True, as the oracle saves some features)
Npy load_npy(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) die("cannot read", path.c_str());
    char magic[8];
    f.read(magic, 8);
    if (std::memcmp(magic, "\x93NUMPY", 6) != 0) die("not a .npy", path.c_str());
    uint16_t hl = 0;
    f.read(reinterpret_cast<char*>(&hl), 2);
    std::string hdr(hl, ' ');
    f.read(&hdr[0], hl);
    const size_t d = hdr.find("'descr': '") + 10;
    const std::string descr = hdr.substr(d, hdr.find('\'', d) - d);
    if (descr != "<f4") die("dtype (want <f4)", descr.c_str());
    Npy n;
    const size_t s = hdr.find("'shape': (") + 10;
    std::stringstream ss(hdr.substr(s, hdr.find(')', s) - s));
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.find_first_of("0123456789") != std::string::npos) n.shape.push_back(std::atoll(tok.c_str()));
    }
    long long count = 1;
    for (long long v : n.shape) count *= v;
    std::vector<float> raw((size_t)count);
    f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize)(count * 4));
    const bool fortran = hdr.find("'fortran_order': True") != std::string::npos;
    if (fortran && n.shape.size() == 2) {
        const long long rows = n.shape[0], cols = n.shape[1];
        n.data.resize((size_t)count);
        for (long long i = 0; i < rows; ++i)
            for (long long j = 0; j < cols; ++j) n.data[(size_t)(i * cols + j)] = raw[(size_t)(i + j * rows)];
    } else {
        n.data = std::move(raw);
    }
    return n;
}

// got [frames][width] against the oracle's ref: the same shape, the largest difference within 1e-3 of the largest value
bool compare(const char* what, const float* got, long long frames, long long width, const Npy& ref) {
    if (ref.shape.size() != 2 || ref.shape[0] != frames || ref.shape[1] != width) {
        std::printf("%s: %lld x %lld against the oracle's %lld x %lld: FAIL\n", what, frames, width,
                    ref.shape.size() > 0 ? ref.shape[0] : -1, ref.shape.size() > 1 ? ref.shape[1] : -1);
        return false;
    }
    double worst = 0, scale = 0;
    for (size_t i = 0; i < ref.data.size(); ++i) {
        worst = std::max(worst, (double)std::fabs(got[i] - ref.data[i]));
        scale = std::max(scale, (double)std::fabs(ref.data[i]));
    }
    const double rel = worst / (scale > 0 ? scale : 1.0);
    const bool ok = rel <= 1e-3;
    std::printf("%s: %lld x %lld, the largest difference %.3g of the largest value %.3g (relative %.3g): %s\n", what, frames,
                width, worst, scale, rel, ok ? "ok" : "FAIL");
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3 || argc > 4) {
        std::fprintf(stderr, "usage: nemotron_fuse_verify <model.gguf> <oracle clip dir> [locale]\n");
        return 2;
    }
    setenv("NEMOTRON_DEVICE", "cpu", 1);
    nemotron_asr_t* m = nemotron_asr_open(argv[1]);
    if (!m) die("open", nemotron_asr_last_error());
    const std::string dir = argv[2];
    const Npy mel = load_npy(dir + "/mel.npy");
    const Npy enc_ref = load_npy(dir + "/encoder.npy");
    if (mel.shape.size() != 2 || mel.shape[1] != 128) die("mel.npy", "not [frames][128]");
    const int M = (int)mel.shape[0];
    std::vector<float> enc((size_t)(M / 8 + 2) * 1024);
    const int F = nemotron_encode_offline(m, mel.data.data(), M, enc.data());
    if (F < 0) die("encode", nemotron_asr_last_error());

    bool ok = compare("encoder", enc.data(), F, 1024, enc_ref);

    nemotron_decoder_t* d = nemotron_decoder_new(m);
    if (!d) die("decoder", nemotron_asr_last_error());
    if (argc == 4) {
        const int id = nemotron_asr_prompt_id(m, argv[3]);
        if (id < 0) die("locale", "not in the model's prompt table (or the model has no prompts)");
        if (nemotron_decoder_set_prompt(m, d, id) != 0) die("prompt", nemotron_asr_last_error());
        std::printf("locale %s: prompt %d\n", argv[3], id);
    }
    if (nemotron_asr_prompts(m) > 0) {
        const Npy fused_ref = load_npy(dir + "/fused.npy");
        std::vector<float> fused((size_t)F * 640);
        if (nemotron_project_frames(m, d, enc.data(), F, fused.data()) != F) die("project", nemotron_asr_last_error());
        ok = compare("fused (prompt projector, encoder_projector)", fused.data(), F, 640, fused_ref) && ok;
    } else {
        std::printf("the model has no language prompt: the fused check is skipped\n");
    }

    if (nemotron_decode_frames(m, d, enc.data(), F) < 0) die("decode", nemotron_asr_last_error());
    char text[4096];
    if (nemotron_decoder_text(m, d, text, sizeof text) < 0) die("text", nemotron_asr_last_error());
    std::printf("transcript: %s\n", text);
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    nemotron_decoder_free(d);
    nemotron_asr_close(m);
    return ok ? 0 : 1;
}
