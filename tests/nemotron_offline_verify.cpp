// nemotron_offline_verify: the offline pass on the device (nemotron_encode_offline with the device open, nemotron_gpu.cpp)
// against the host reference (the model opened with NEMOTRON_DEVICE=cpu) on the same audio. Each clip is checked alone, then
// the clips joined with half a second of silence between them (the long-form, past the 13 s window). The checks: the same
// frame count, the encoder frames within 1e-3 of the largest value (relative), and the decoded text equal. The time of each
// pass is printed: the host's is the reference's cost, the device's the path the revision tier would use.
//
//   nemotron_offline_verify <model.gguf> <clip.wav>...
//
// Exit 0 when every check holds; 2 on bad arguments or an error.
#include "audio.h"
#include "nemotron_asr.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

using clock_type = std::chrono::steady_clock;

[[noreturn]] void die(const char* what, const char* why) {
    std::fprintf(stderr, "%s: %s\n", what, why);
    std::exit(2);
}

std::vector<float> read_clip(const char* path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) die("cannot read", path);
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string wav = ss.str();
    float* samples = nullptr;
    size_t n = 0;
    if (audio_decode_wav(reinterpret_cast<const unsigned char*>(wav.data()), wav.size(), 16000, &samples, &n) != 0) {
        die(path, audio_last_error());
    }
    std::vector<float> out(samples, samples + n);
    audio_free(samples);
    return out;
}

struct Pass {
    int frames = 0;
    std::vector<float> enc;  // [frames][1024]
    std::string text;        // the greedy decoder over the frames
    double seconds = 0.0;    // the offline encoder's time
};

// the offline encoder over the whole audio, then the greedy decoder over its frames
Pass run_pass(nemotron_asr_t* m, const std::vector<float>& pcm) {
    const int M = (int)(pcm.size() / 160);
    std::vector<float> mel((size_t)M * 128);
    if (nemotron_log_mel(m, pcm.data(), pcm.size(), 0, M, mel.data()) != 0) die("log-mel", nemotron_asr_last_error());
    std::vector<float> enc((size_t)(M / 8 + 8) * 1024);
    Pass p;
    const auto t0 = clock_type::now();
    p.frames = nemotron_encode_offline(m, mel.data(), M, enc.data());
    p.seconds = std::chrono::duration<double>(clock_type::now() - t0).count();
    if (p.frames < 1) die("offline encoder", nemotron_asr_last_error());
    enc.resize((size_t)p.frames * 1024);
    p.enc = std::move(enc);
    nemotron_decoder_t* d = nemotron_decoder_new(m);
    if (!d || nemotron_decode_frames(m, d, p.enc.data(), p.frames) < 0) die("decoder", nemotron_asr_last_error());
    std::vector<char> text((size_t)p.frames * 256 + 256);
    const int n = nemotron_decoder_text(m, d, text.data(), text.size());
    if (n < 0) die("text", nemotron_asr_last_error());
    p.text.assign(text.data(), (size_t)n);
    nemotron_decoder_free(d);
    return p;
}

// prints the comparison of the device pass with the host's; true when every check holds
bool compare(const std::string& name, const Pass& dev, const Pass& host) {
    const bool same_frames = dev.frames == host.frames;
    double worst = 0.0, scale = 0.0;
    if (same_frames) {
        for (size_t i = 0; i < host.enc.size(); ++i) {
            worst = std::max(worst, (double)std::fabs(dev.enc[i] - host.enc[i]));
            scale = std::max(scale, (double)std::fabs(host.enc[i]));
        }
    }
    const double rel = scale > 0.0 ? worst / scale : 1.0;
    const bool text_same = dev.text == host.text;
    const bool ok = same_frames && rel < 1e-3 && text_same;
    std::printf("%s (%.2f s): frames %d device, %d host; encoder relative %.3g (bar 1e-3); text %s; time device %.2f s, "
                "host %.2f s  %s\n",
                name.c_str(), (double)host.frames * 0.08, dev.frames, host.frames, rel, text_same ? "equal" : "DIFFERS",
                dev.seconds, host.seconds, ok ? "ok" : "FAIL");
    if (!text_same) std::printf("  device: %s\n  host:   %s\n", dev.text.c_str(), host.text.c_str());
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <clip.wav>...\n", argv[0]);
        return 2;
    }
    unsetenv("NEMOTRON_DEVICE");
    nemotron_asr_t* dev = nemotron_asr_open(argv[1]);
    if (!dev) die("open (device)", nemotron_asr_last_error());
    setenv("NEMOTRON_DEVICE", "cpu", 1);
    nemotron_asr_t* host = nemotron_asr_open(argv[1]);
    if (!host) die("open (host)", nemotron_asr_last_error());
    unsetenv("NEMOTRON_DEVICE");

    bool ok = true;
    std::vector<float> joined;
    const std::vector<float> silence(8000, 0.f);  // half a second
    for (int a = 2; a < argc; ++a) {
        const std::vector<float> pcm = read_clip(argv[a]);
        if (!joined.empty()) joined.insert(joined.end(), silence.begin(), silence.end());
        joined.insert(joined.end(), pcm.begin(), pcm.end());
        ok = compare(argv[a], run_pass(dev, pcm), run_pass(host, pcm)) && ok;
    }
    if (argc > 3) ok = compare("joined", run_pass(dev, joined), run_pass(host, joined)) && ok;

    nemotron_asr_close(dev);
    nemotron_asr_close(host);
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
