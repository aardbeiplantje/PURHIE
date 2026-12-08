// nemotron_session_revise_verify: the revision tier of the live session (nemotron_session_set_revision, PLAN.md item 22, L4) against
// the measurement test (tests/nemotron_revise_measure.cpp) on the same audio. The clips are joined with the gap, fed in 80 ms
// pieces as the server gets them, and two sessions run: the tier off (its committed text is the live tokens: the live text of the
// measurement) and the tier on with the window (its committed text is the revisions' merged text). Each is compared with the
// measurement's file for it, the tier on's committed text is also read back through poll (the events) and the tentative text is
// empty at the end.
//
//   nemotron_session_revise_verify <model.gguf> <lookahead> <window frames> <gap samples> <live.txt> <merged.txt> <clip.wav>...
//
// Exit 0 when every check holds; 2 on bad arguments or an error; 1 on a mismatch.
#include "audio.h"
#include "nemotron_asr.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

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

// a text file's contents without its final newline
std::string read_text(const char* path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) die("cannot read", path);
    std::stringstream ss;
    ss << f.rdbuf();
    std::string s = ss.str();
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
    return s;
}

std::string session_text(nemotron_asr_t* m, nemotron_session_t* s) {
    std::vector<char> buf(1 << 20);
    const int n = nemotron_session_text(m, s, buf.data(), buf.size());
    if (n < 0) die("text", nemotron_asr_last_error());
    return std::string(buf.data(), (size_t)n);
}

std::string tentative_of(nemotron_asr_t* m, nemotron_session_t* s) {
    std::vector<char> buf(1 << 20);
    const int n = nemotron_session_tentative_text(m, s, buf.data(), buf.size());
    if (n < 0) die("tentative text", nemotron_asr_last_error());
    return std::string(buf.data(), (size_t)n);
}

// the whole audio through a session in 80 ms pieces; the committed tokens polled after each push are counted in polled (their
// number), and the text read back from them at the end is returned with the session's committed text
struct Run {
    std::string text;       // the committed text (nemotron_session_text)
    std::string polled;     // the text of the tokens poll gave, in order
    std::string tentative;  // the tentative text at the end
    std::string mid;        // the committed and the tentative text halfway through the audio (shown, not checked)
    int frames = 0;
};

Run run(nemotron_asr_t* m, int lookahead, int window, const std::vector<float>& pcm) {
    nemotron_session_t* s = nemotron_session_new(m, lookahead);
    if (!s) die("session", nemotron_asr_last_error());
    if (window > 0 && nemotron_session_set_revision(m, s, window) != 0) die("set revision", nemotron_asr_last_error());
    const size_t piece = 1280;  // 80 ms of 16 kHz audio
    std::vector<int> ids;
    int tokb[256], frb[256];
    Run r;
    bool halfway = false;
    for (size_t pos = 0; pos < pcm.size(); pos += piece) {
        const size_t n = std::min(piece, pcm.size() - pos);
        const bool last = pos + n >= pcm.size();
        if (nemotron_session_push(m, s, pcm.data() + pos, n, last ? 1 : 0) < 0) die("push", nemotron_asr_last_error());
        for (int k = nemotron_session_poll(s, tokb, frb, 256); k > 0; k = nemotron_session_poll(s, tokb, frb, 256)) {
            ids.insert(ids.end(), tokb, tokb + k);
        }
        if (!halfway && pos + n >= pcm.size() / 2) {
            halfway = true;
            r.mid = session_text(m, s) + " | " + tentative_of(m, s);
        }
    }
    r.text = session_text(m, s);
    std::vector<char> buf(1 << 20);
    const int n = nemotron_tokens_text(m, ids.data(), (int)ids.size(), buf.data(), buf.size());
    if (n < 0) die("tokens text", nemotron_asr_last_error());
    r.polled.assign(buf.data(), (size_t)n);
    r.tentative = tentative_of(m, s);
    r.frames = nemotron_session_frames(s);
    nemotron_session_free(s);
    return r;
}

bool check(const char* name, bool ok, const std::string& got, const std::string& want) {
    std::printf("%s: %s\n", name, ok ? "ok" : "FAIL");
    if (!ok) std::printf("  got:  %s\n  want: %s\n", got.c_str(), want.c_str());
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 8) {
        std::fprintf(stderr, "usage: %s <model.gguf> <lookahead> <window frames> <gap samples> <live.txt> <merged.txt> <clip.wav>...\n",
                     argv[0]);
        return 2;
    }
    const int lookahead = std::atoi(argv[2]);
    const int window = std::atoi(argv[3]);
    const size_t gap = (size_t)std::strtoull(argv[4], nullptr, 10);
    const std::string live_want = read_text(argv[5]);
    const std::string merged_want = read_text(argv[6]);

    std::vector<float> pcm;
    for (int a = 7; a < argc; ++a) {
        if (a > 7) pcm.insert(pcm.end(), gap, 0.f);
        const std::vector<float> clip = read_clip(argv[a]);
        pcm.insert(pcm.end(), clip.begin(), clip.end());
    }

    unsetenv("NEMOTRON_DEVICE");  // the device, as the server runs
    nemotron_asr_t* m = nemotron_asr_open(argv[1]);
    if (!m) die("open", nemotron_asr_last_error());

    const Run off = run(m, lookahead, 0, pcm);
    const Run on = run(m, lookahead, window, pcm);

    bool ok = true;
    ok = check("tier off: the committed text is the live text", off.text == live_want, off.text, live_want) && ok;
    ok = check("tier off: poll gives the committed text", off.polled == off.text, off.polled, off.text) && ok;
    ok = check("tier off: no tentative text", off.tentative.empty(), off.tentative, "") && ok;
    ok = check("tier on: the committed text is the merged text", on.text == merged_want, on.text, merged_want) && ok;
    ok = check("tier on: poll gives the committed text", on.polled == on.text, on.polled, on.text) && ok;
    ok = check("tier on: the tentative text is empty after the final revision", on.tentative.empty(), on.tentative, "") && ok;
    std::printf("audio %.2f s, %d encoder frames (off) and %d (on), window %d frames\n", (double)pcm.size() / 16000.0, off.frames,
                on.frames, window);
    std::printf("halfway, committed | tentative: %s\n", on.mid.c_str());

    nemotron_asr_close(m);
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
