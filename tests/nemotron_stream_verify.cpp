// nemotron_stream_verify: the live stream session (src/nemotron_asr.cpp, PLAN.md item 22, L2) on one clip, fed the way a client
// sends it: 80 ms of 16 kHz audio per push, the last push flagged as the clip's end. Each push runs on the session's background
// thread (nemotron_session_begin, job, take: the path the server uses), and the time is the thread's.
//
//   nemotron_stream_verify <model.gguf> <clip.wav> <oracle dir> [locale]
//
// The locale (the successor's; the oracle run's NEMO_LANG) sets each session's language prompt.
//
// The oracle dir is the one tools/nemotron_oracle.py writes (the same clip). For each right context R the model supports
// (English 0, 1, 6, 13; the successor 0, 3, 6, 13; set NEMO_LANG in the oracle run for the successor's language) the
// session's chunks, its log-mel and encoder output through the chunk hook, are checked against the oracle's chunks_r<R>/
// (mel_NNN.npy, enc_NNN.npy): the same number of chunks, each within 1e-3 of the largest value. The text the session commits
// is checked against stream_r<R>.json (exact), and against offline.json (reported: the streamed and offline texts may differ).
// The token frames are checked to be in order. The time per push is reported: the encoder's real-time factor on the host.
// Exit 0 when every check holds.
#include "audio.h"
#include "nemotron_asr.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

struct Npy {
    std::vector<long long> shape;
    std::vector<float> data;  // C order
};

// a float32 (<f4) .npy file: C order, or column-major (fortran_order: True, as the oracle saves some features)
Npy load_npy(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "cannot read %s\n", path.c_str());
        std::exit(2);
    }
    char magic[8];
    f.read(magic, 8);
    if (std::memcmp(magic, "\x93NUMPY", 6) != 0) {
        std::fprintf(stderr, "%s: not a .npy\n", path.c_str());
        std::exit(2);
    }
    uint16_t hl = 0;
    f.read(reinterpret_cast<char*>(&hl), 2);
    std::string hdr(hl, ' ');
    f.read(&hdr[0], hl);
    const size_t d = hdr.find("'descr': '") + 10;
    const std::string descr = hdr.substr(d, hdr.find('\'', d) - d);
    if (descr != "<f4") {
        std::fprintf(stderr, "%s: dtype %s (want <f4)\n", path.c_str(), descr.c_str());
        std::exit(2);
    }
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

bool exists(const std::string& path) {
    std::ifstream f(path);
    return (bool)f;
}

// the "text" of an oracle JSON file
std::string json_text(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "cannot read %s\n", path.c_str());
        std::exit(2);
    }
    std::stringstream buf;
    buf << f.rdbuf();
    const std::string s = buf.str();
    size_t p = s.find("\"text\":");
    if (p == std::string::npos) {
        std::fprintf(stderr, "%s: no text\n", path.c_str());
        std::exit(2);
    }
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
    for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs((double)a[i]));
    return m;
}

double max_diff(const float* a, const float* b, size_t n) {
    double m = 0;
    for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs((double)a[i] - (double)b[i]));
    return m;
}

// one push on the session's background thread, waited for (the server's path: begin, then job until done, then take)
int push_background(nemotron_asr_t* m, nemotron_session_t* s, const float* pcm, size_t n, int last) {
    if (nemotron_session_begin(m, s, pcm, n, last) != 0) return -1;
    while (nemotron_session_job(s) == 0) std::this_thread::sleep_for(std::chrono::microseconds(100));
    return nemotron_session_take(s);
}

using Clock = std::chrono::steady_clock;
double seconds_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

// the oracle's chunks for one right context, and what the hook has compared so far
struct Chunks {
    std::string dir;
    int index = 0;         // the next chunk
    int compared = 0;      // chunks with an oracle file
    int shape_bad = 0;     // chunks whose frame counts differ from the oracle's
    int extra = 0;         // chunks the session made beyond the oracle's
    double mel_worst = 0;  // largest |diff| of the log-mel
    double enc_worst = 0;  // largest |diff| of the encoder output
    double enc_scale = 0;  // largest value of the oracle's encoder output
    double hook_seconds = 0;  // the time the checks take (not the session's)
};

void on_chunk(void* user, const float* mel, int n_mel, const float* enc, int n_enc) {
    Chunks* c = static_cast<Chunks*>(user);
    const Clock::time_point t0 = Clock::now();
    char name[32];
    std::snprintf(name, sizeof name, "/mel_%03d.npy", c->index);
    if (!exists(c->dir + name)) {
        ++c->extra;
    } else {
        const Npy om = load_npy(c->dir + name);
        std::snprintf(name, sizeof name, "/enc_%03d.npy", c->index);
        const Npy oe = load_npy(c->dir + name);
        if (om.shape.empty() || oe.shape.empty() || om.shape[0] != n_mel || oe.shape[0] != n_enc) {
            ++c->shape_bad;
        } else {
            c->mel_worst = std::max(c->mel_worst, max_diff(mel, om.data.data(), (size_t)n_mel * 128));
            c->enc_worst = std::max(c->enc_worst, max_diff(enc, oe.data.data(), (size_t)n_enc * 1024));
            c->enc_scale = std::max(c->enc_scale, max_abs(oe.data.data(), (size_t)n_enc * 1024));
        }
        ++c->compared;
    }
    ++c->index;
    c->hook_seconds += seconds_since(t0);
}

int count_oracle_chunks(const std::string& dir) {
    int n = 0;
    char name[32];
    for (;; ++n) {
        std::snprintf(name, sizeof name, "/mel_%03d.npy", n);
        if (!exists(dir + name)) break;
    }
    return n;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4 || argc > 5) {
        std::fprintf(stderr, "usage: %s <model.gguf> <clip.wav> <oracle dir> [locale]\n", argv[0]);
        return 2;
    }
    const char* locale = argc == 5 ? argv[4] : nullptr;  // the successor's language (the oracle run's NEMO_LANG)
    const std::string dir = argv[3];
    nemotron_asr_t* m = nemotron_asr_open(argv[1]);
    if (!m) {
        std::fprintf(stderr, "open: %s\n", nemotron_asr_last_error());
        return 2;
    }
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
    const std::string offline = json_text(dir + "/offline.json");
    const double audio_seconds = (double)n / 16000.0;
    const size_t PIECE = 1280;  // 80 ms
    bool ok = true;

    // the right contexts the model supports (the English checkpoint 0, 1, 6, 13; the 40-locale successor 0, 3, 6, 13)
    const int rights[5] = {0, 1, 3, 6, 13};
    for (int right : rights) {
        if (!nemotron_asr_check_lookahead(m, right)) continue;
        nemotron_session_t* s = nemotron_session_new(m, right);
        if (!s) {
            std::fprintf(stderr, "session (right context %d): %s\n", right, nemotron_asr_last_error());
            return 1;
        }
        if (locale) {
            const int id = nemotron_asr_prompt_id(m, locale);
            if (id < 0 || nemotron_session_set_prompt(m, s, id) != 0) {
                std::fprintf(stderr, "locale %s: %s\n", locale, nemotron_asr_last_error());
                return 1;
            }
        }
        Chunks c;
        c.dir = dir + "/chunks_r" + std::to_string(right);
        nemotron_session_set_chunk_hook(s, on_chunk, &c);
        std::vector<int> token_ids, token_frames;
        double encode_seconds = 0, longest_push = 0;
        int pushes = 0;
        const Clock::time_point t0 = Clock::now();
        for (size_t pos = 0; pos < n; pos += PIECE) {
            const size_t len = std::min(PIECE, n - pos);
            const bool last = pos + len >= n;
            const double hooks_before = c.hook_seconds;
            const Clock::time_point p0 = Clock::now();
            if (push_background(m, s, samples + pos, len, last ? 1 : 0) < 0) {
                std::fprintf(stderr, "push (right context %d): %s\n", right, nemotron_asr_last_error());
                return 1;
            }
            const double push = seconds_since(p0) - (c.hook_seconds - hooks_before);
            encode_seconds += push;
            longest_push = std::max(longest_push, push);
            ++pushes;
            int ids[256], frames[256], got;
            while ((got = nemotron_session_poll(s, ids, frames, 256)) > 0) {
                token_ids.insert(token_ids.end(), ids, ids + got);
                token_frames.insert(token_frames.end(), frames, frames + got);
            }
        }
        const bool ended = nemotron_session_ended(s) == 1;
        char text[4096];
        if (nemotron_session_text(m, s, text, sizeof text) < 0) {
            std::fprintf(stderr, "text: %s\n", nemotron_asr_last_error());
            return 1;
        }
        const std::string want = json_text(dir + "/stream_r" + std::to_string(right) + ".json");
        const int want_chunks = count_oracle_chunks(c.dir);
        const bool in_order = std::is_sorted(token_frames.begin(), token_frames.end());
        if (std::getenv("NEMO_TOKENS")) {  // the session's token ids and their frames (to compare with the oracle's streamer ids)
            std::printf("tokens r%d:", right);
            for (size_t k = 0; k < token_ids.size(); ++k) std::printf(" %d@%d", token_ids[k], token_frames[k]);
            std::printf("\n");
        }
        const bool chunks_ok = c.shape_bad == 0 && c.extra == 0 && c.compared == want_chunks && c.compared > 0;
        const bool mel_ok = c.mel_worst <= 1e-3;
        const bool enc_ok = c.enc_scale > 0 && c.enc_worst / c.enc_scale <= 1e-3;
        const bool text_ok = want == text;
        const bool stream_ok = ended && chunks_ok && mel_ok && enc_ok && text_ok && in_order;
        ok = ok && stream_ok;
        std::printf("right context %2d: %d chunks (oracle %d, %s), log-mel max |diff| %.3g (bar 1e-3), encoder relative %.3g "
                    "(bar 1e-3), tokens %zu in order %s\n",
                    right, c.compared, want_chunks, chunks_ok ? "all compared" : "MISMATCH",
                    c.mel_worst, c.enc_scale > 0 ? c.enc_worst / c.enc_scale : 0.0, token_ids.size(), in_order ? "yes" : "NO");
        std::printf("  text: %s  %s\n  oracle stream: %s\n", text, text_ok ? "(match)" : "(DIFFERS)", want.c_str());
        std::printf("  offline: %s  %s\n", offline == text ? "same" : "differs", offline.c_str());
        std::printf("  time: %.2f s of audio in %d pushes of 80 ms, encoding and decoding %.2f s (real-time factor %.3f, "
                    "%.1f ms a chunk, longest push %.1f ms; total with the checks %.2f s)\n",
                    audio_seconds, pushes, encode_seconds, encode_seconds / audio_seconds,
                    c.compared > 0 ? encode_seconds * 1e3 / c.compared : 0.0, longest_push * 1e3, seconds_since(t0));
        nemotron_session_free(s);
    }
    audio_free(samples);
    nemotron_asr_close(m);
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
