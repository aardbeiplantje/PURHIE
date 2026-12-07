// nemotron_verify: Nemotron speech streaming on the host (src/nemotron_asr.cpp, PLAN.md item 22, L1) against the oracle's
// dumps for one clip (tools/nemotron_oracle.py, L0):
//
//   nemotron_verify <model.gguf> <clip.wav> <oracle dir>
//
// The oracle dir holds mel.npy (the clip's log-mel, [frames][128]), encoder.npy (the offline encoder's output, [T][1024]),
// offline.json (the offline transcript), stream_r<R>.json (the streamed transcript for each right context R) and
// chunks_r<R>/ (mel_NNN.npy, the features of each streamed chunk, and enc_NNN.npy, the encoder's output for it). Some of
// the .npy files are column-major (fortran_order); they are read in C order.
// It checks, in order: the front end (the clip's log-mel against mel.npy, every frame), the offline encoder (on mel.npy)
// and the greedy decoder on it (the offline transcript), then for each right context the streamed encoder (chunk by chunk,
// on the oracle's features) and its decoder (the streamed transcript).
// Exit 0 when every bar holds: the front end within 1e-3 (log units), each encoder output within 1e-3 of the largest
// value of its reference, and each transcript equal to the oracle's.
#include "audio.h"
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
    std::vector<float> data;
};

// a float32 (<f4) .npy file, C order
Npy load_npy(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::fprintf(stderr, "cannot read %s\n", path.c_str()); std::exit(2); }
    char magic[8];
    f.read(magic, 8);
    if (std::memcmp(magic, "\x93NUMPY", 6) != 0) { std::fprintf(stderr, "%s: not a .npy\n", path.c_str()); std::exit(2); }
    uint16_t hl = 0;
    f.read(reinterpret_cast<char*>(&hl), 2);
    std::string hdr(hl, ' ');
    f.read(&hdr[0], hl);
    Npy n;
    const size_t d = hdr.find("'descr': '") + 10;
    const std::string descr = hdr.substr(d, hdr.find('\'', d) - d);
    if (descr != "<f4") { std::fprintf(stderr, "%s: dtype %s (want <f4)\n", path.c_str(), descr.c_str()); std::exit(2); }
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
    // the oracle saves some arrays column-major ('fortran_order': True, the transposed mel features): element (i, j) of a
    // [rows][cols] array is at i + j * rows on disk; the checks compare C-order arrays
    const bool fortran = hdr.find("'fortran_order': True") != std::string::npos;
    if (fortran && n.shape.size() == 2) {
        const long long rows = n.shape[0], cols = n.shape[1];
        n.data.resize((size_t)count);
        for (long long i = 0; i < rows; ++i)
            for (long long j = 0; j < cols; ++j) n.data[(size_t)(i * cols + j)] = raw[(size_t)(i + j * rows)];
    } else if (fortran && n.shape.size() > 2) {
        std::fprintf(stderr, "%s: column-major arrays of rank %zu are not read\n", path.c_str(), n.shape.size());
        std::exit(2);
    } else {
        n.data = std::move(raw);
    }
    return n;
}

bool exists(const std::string& path) {
    std::ifstream f(path);
    return (bool)f;
}

// the "text" of an oracle JSON file: a string, or the first string of a list (the offline pass decodes a batch)
std::string json_text(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::fprintf(stderr, "cannot read %s\n", path.c_str()); std::exit(2); }
    std::stringstream buf;
    buf << f.rdbuf();
    const std::string s = buf.str();
    size_t p = s.find("\"text\":");
    if (p == std::string::npos) { std::fprintf(stderr, "%s: no text\n", path.c_str()); std::exit(2); }
    p = s.find('"', p + 7);
    std::string out;
    for (size_t i = p + 1; i < s.size() && s[i] != '"'; ++i) {
        if (s[i] == '\\' && i + 1 < s.size()) {
            const char e = s[++i];
            out.push_back(e == 'n' ? '\n' : e == 't' ? '\t' : e);
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

double max_abs(const float* a, size_t n) {
    double m = 0;
    for (size_t i = 0; i < n; ++i) m = std::fabs((double)a[i]) > m ? std::fabs((double)a[i]) : m;
    return m;
}

double max_diff(const float* a, const float* b, size_t n) {
    double m = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs((double)a[i] - (double)b[i]);
        m = d > m ? d : m;
    }
    return m;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s <model.gguf> <clip.wav> <oracle dir>\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[3];
    nemotron_asr_t* m = nemotron_asr_open(argv[1]);
    if (!m) { std::fprintf(stderr, "open: %s\n", nemotron_asr_last_error()); return 2; }

    // the clip (16 kHz mono) as the engine reads it
    std::ifstream wf(argv[2], std::ios::binary);
    std::stringstream wb;
    wb << wf.rdbuf();
    const std::string wav = wb.str();
    float* samples = nullptr;
    size_t n = 0;
    if (audio_decode_wav(reinterpret_cast<const unsigned char*>(wav.data()), wav.size(), 16000, &samples, &n) != 0) {
        std::fprintf(stderr, "wav: %s\n", audio_last_error());
        return 2;
    }
    bool ok = true;

    // 1. the front end: the whole clip's log-mel against the oracle's mel.npy
    const Npy mel_ref = load_npy(dir + "/mel.npy");
    const int F_ref = (int)mel_ref.shape[0];
    const int F = 1 + (int)(n / 160);
    if (F != F_ref) { std::fprintf(stderr, "frames: %d here, %d in mel.npy\n", F, F_ref); return 1; }
    std::vector<float> mel((size_t)F * 128);
    if (nemotron_log_mel(m, samples, n, 0, (size_t)F, mel.data()) != 0) {
        std::fprintf(stderr, "log-mel: %s\n", nemotron_asr_last_error());
        return 1;
    }
    const double mel_diff = max_diff(mel.data(), mel_ref.data.data(), (size_t)F * 128);
    std::printf("front end: %d frames, max |log-mel - oracle| %.3g (bar 1e-3)\n", F, mel_diff);
    if (!(mel_diff <= 1e-3)) ok = false;

    // 2. the offline encoder on the oracle's features, and its greedy decoding
    const Npy enc_ref = load_npy(dir + "/encoder.npy");
    const int T_ref = (int)enc_ref.shape[0];
    std::vector<float> enc((size_t)(F / 8 + 4) * 1024);
    const int T = nemotron_encode_offline(m, mel_ref.data.data(), F_ref, enc.data());
    if (T < 0) { std::fprintf(stderr, "offline: %s\n", nemotron_asr_last_error()); return 1; }
    const double enc_scale = max_abs(enc_ref.data.data(), (size_t)T_ref * 1024);
    const double enc_diff = T == T_ref ? max_diff(enc.data(), enc_ref.data.data(), (size_t)T * 1024) : -1;
    std::printf("offline encoder: %d frames (oracle %d), max |diff| %.3g, largest value %.3g, relative %.3g (bar 1e-3)\n", T,
                T_ref, enc_diff, enc_scale, enc_diff / enc_scale);
    if (T != T_ref || !(enc_diff / enc_scale <= 1e-3)) ok = false;

    nemotron_decoder_t* d = nemotron_decoder_new(m);
    char text[4096];
    if (nemotron_decode_frames(m, d, enc.data(), T) < 0 || nemotron_decoder_text(m, d, text, sizeof text) < 0) {
        std::fprintf(stderr, "decode: %s\n", nemotron_asr_last_error());
        return 1;
    }
    const std::string want_offline = json_text(dir + "/offline.json");
    const bool offline_match = want_offline == text;
    std::printf("offline transcript: %s\n  oracle:  %s  %s\n", text, want_offline.c_str(), offline_match ? "(match)" : "(DIFFERS)");
    if (!offline_match) ok = false;
    nemotron_decoder_free(d);

    // the same from the engine's own features (its log-mel of the clip, not the oracle's): the path a request takes
    std::vector<float> enc_own((size_t)(F / 8 + 4) * 1024);
    const int T_own = nemotron_encode_offline(m, mel.data(), F, enc_own.data());
    nemotron_decoder_t* d_own = nemotron_decoder_new(m);
    if (T_own < 0 || !d_own || nemotron_decode_frames(m, d_own, enc_own.data(), T_own) < 0 ||
        nemotron_decoder_text(m, d_own, text, sizeof text) < 0) {
        std::fprintf(stderr, "offline from the engine's features: %s\n", nemotron_asr_last_error());
        return 1;
    }
    const bool own_match = want_offline == text;
    std::printf("offline transcript from the engine's own features: %s  %s\n", text, own_match ? "(match)" : "(DIFFERS)");
    if (!own_match) ok = false;
    nemotron_decoder_free(d_own);

    // 3. the streams: each right context, the oracle's chunk features through the streamed encoder and decoder
    const int rights[4] = {0, 1, 6, 13};
    for (int right : rights) {
        nemotron_stream_t* s = nemotron_stream_new(m, right);
        nemotron_decoder_t* sd = nemotron_decoder_new(m);
        if (!s || !sd) { std::fprintf(stderr, "stream: %s\n", nemotron_asr_last_error()); return 1; }
        const std::string cdir = dir + "/chunks_r" + std::to_string(right);
        double worst = 0, scale = 0;
        int chunks = 0;
        bool chunk_frames_ok = true;
        for (int i = 0;; ++i) {
            char name[32];
            std::snprintf(name, sizeof name, "/mel_%03d.npy", i);
            if (!exists(cdir + name)) break;
            const Npy cm = load_npy(cdir + name);
            std::snprintf(name, sizeof name, "/enc_%03d.npy", i);
            const Npy ce = load_npy(cdir + name);
            std::vector<float> out((size_t)(cm.shape[0] / 8 + 4) * 1024);
            const int got = nemotron_encode_chunk(m, s, cm.data.data(), (int)cm.shape[0], out.data());
            if (got < 0) { std::fprintf(stderr, "chunk %d: %s\n", i, nemotron_asr_last_error()); return 1; }
            if (got != (int)ce.shape[0]) { chunk_frames_ok = false; }
            const size_t cells = (size_t)std::min<long long>(got, ce.shape[0]) * 1024;
            worst = std::max(worst, max_diff(out.data(), ce.data.data(), cells));
            scale = std::max(scale, max_abs(ce.data.data(), cells));
            if (nemotron_decode_frames(m, sd, out.data(), got) < 0) { std::fprintf(stderr, "decode: %s\n", nemotron_asr_last_error()); return 1; }
            ++chunks;
        }
        nemotron_decoder_text(m, sd, text, sizeof text);
        const std::string want = json_text(dir + "/stream_r" + std::to_string(right) + ".json");
        const bool match = want == text;
        std::printf("right context %2d: %d chunks, frames %s, max |diff| %.3g, largest value %.3g, relative %.3g (bar 1e-3)\n",
                    right, chunks, chunk_frames_ok ? "as the oracle" : "DIFFER", worst, scale, scale > 0 ? worst / scale : 0);
        std::printf("  transcript: %s  %s\n  oracle:     %s\n", text, match ? "(match)" : "(DIFFERS)", want.c_str());
        if (!chunk_frames_ok || !(scale > 0 && worst / scale <= 1e-3) || !match) ok = false;
        nemotron_decoder_free(sd);
        nemotron_stream_free(s);
    }

    audio_free(samples);
    nemotron_asr_close(m);
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
