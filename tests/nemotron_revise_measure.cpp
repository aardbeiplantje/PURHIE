// nemotron_revise_measure: the revision tier (PLAN.md item 22, L4) on clips. A live session (right context = the lookahead)
// is fed 80 ms of audio at a time, as the server gets it. Every REVISE_EVERY encoder frames (2 s) a revision runs the offline
// encoder (its default look-ahead of 13 frames) over the trailing window (up to WINDOW frames, 13 s) and decodes the frames
// from the committed frontier on. The frontier moves to a word start before the last chunk boundary of the coverage, so the
// frames before it have their whole chunk in the audio (the chunks of the offline attention); the words from it to the
// coverage are the tentative tail, which replaces the live words there. The last revision covers the whole audio and commits
// everything.
//
// The decoder: "continuous" keeps a committed decoder, fed only the committed frames, and each revision decodes from a copy of
// its state (so the tail is decoded from the state the whole-clip decode has at the frontier); "fresh" starts each revision's
// decoder at the window's first frame (the state is reset, the case the continuous mode fixes).
//
//   nemotron_revise_measure <model.gguf> <out prefix> <lookahead> <revise every> <gap samples> <continuous|fresh> <clip.wav>...
//
// The clips are joined with <gap samples> of silence between them (0 for a single clip). Writes
//   <prefix>.live.txt    the live session's committed text,
//   <prefix>.merged.txt  the committed text (the revisions' words before the frontier, then the last revision's)
//   <prefix>.offline.txt the whole audio in one offline pass (the offline tier's text),
//   <prefix>.stats       key value lines: the revisions and their time, and the change counts.
// and prints each revision that changed a displayed word. Churn: before each revision, the words on display from the frontier
// on (the previous revision's tail, then the live words since its coverage, a live word that repeats the tail's last words
// not counted twice) against the words the revision puts there; a displayed word it does not keep is changed (the old words
// less their longest common subsequence). Words are normalised as tools/nemotron_check.py does. Exit 0 when the clips are
// decoded; 2 on bad arguments; 1 on an error.
#include "audio.h"
#include "nemotron_asr.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int HOP = 160;           // samples per mel frame
constexpr int MEL_PER_FRAME = 8;   // mel frames per encoder frame (80 ms)
constexpr int WINDOW = 162;        // the revision's window: 162 frames of 80 ms (13 s); NEMOTRON_REVISE_WINDOW overrides it (a test)
constexpr size_t PIECE = 1280;     // 80 ms of 16 kHz audio per push
constexpr int MEL_BINS = 128;
constexpr int HIDDEN = 1024;

struct Tok {
    int id;
    int frame;  // the encoder frame (80 ms) it was emitted in, over the whole audio
};

// The encoder frames [f0, f0 + frames) of the audio's first n samples: the offline encoder over the processor's mel frames.
struct Window {
    int f0 = 0;
    int frames = 0;
    std::vector<float> enc;  // [frames][HIDDEN]
};

using clock_type = std::chrono::steady_clock;

double seconds_since(clock_type::time_point t0) {
    return std::chrono::duration<double>(clock_type::now() - t0).count();
}

[[noreturn]] void die(const char* what, const char* why) {
    std::fprintf(stderr, "%s: %s\n", what, why);
    std::exit(1);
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

// the text of token ids, as the decoder writes it
std::string text_of(const nemotron_asr_t* m, const std::vector<int>& ids) {
    std::vector<char> buf(256 * ids.size() + 256);
    const int n = nemotron_tokens_text(m, ids.data(), (int)ids.size(), buf.data(), buf.size());
    if (n < 0) die("tokens text", nemotron_asr_last_error());
    return std::string(buf.data(), (size_t)n);
}

// the words of a text, normalised as tools/nemotron_check.py does: lower case, punctuation dropped (the apostrophe kept)
std::vector<std::string> words_of(const std::string& s) {
    std::vector<std::string> w;
    std::istringstream is(s);
    std::string x, word;
    while (is >> x) {
        word.clear();
        for (char c : x) {
            const char l = (char)std::tolower((unsigned char)c);
            if ((l >= 'a' && l <= 'z') || (l >= '0' && l <= '9') || l == '\'') word.push_back(l);
        }
        if (!word.empty()) w.push_back(word);
    }
    return w;
}

// the length of the longest common subsequence of two word lists
size_t lcs_len(const std::vector<std::string>& a, const std::vector<std::string>& b) {
    std::vector<size_t> prev(b.size() + 1, 0), cur(b.size() + 1, 0);
    for (size_t i = 1; i <= a.size(); ++i) {
        cur[0] = 0;
        for (size_t j = 1; j <= b.size(); ++j) {
            cur[j] = a[i - 1] == b[j - 1] ? prev[j - 1] + 1 : std::max(prev[j], cur[j - 1]);
        }
        std::swap(prev, cur);
    }
    return prev[b.size()];
}

// the token ids of the tokens with frames in [lo, hi)
std::vector<int> ids_in(const std::vector<Tok>& toks, int lo, int hi) {
    std::vector<int> out;
    for (const Tok& t : toks) {
        if (t.frame >= lo && t.frame < hi) out.push_back(t.id);
    }
    return out;
}

// the offline encoder over the audio's first n samples, from encoder frame f0 to the end of the audio
Window encode_window(nemotron_asr_t* m, const float* pcm, size_t n, int f0) {
    Window w;
    w.f0 = f0;
    const int n_mel = (int)(n / HOP) - MEL_PER_FRAME * f0;  // the processor's mel frames of the audio, from the window's first
    if (n_mel < MEL_PER_FRAME) return w;
    std::vector<float> mel((size_t)n_mel * MEL_BINS);
    if (nemotron_log_mel(m, pcm, n, (size_t)MEL_PER_FRAME * f0, (size_t)n_mel, mel.data()) != 0) {
        die("log-mel", nemotron_asr_last_error());
    }
    w.enc.resize((size_t)(n_mel / MEL_PER_FRAME + 8) * HIDDEN);
    const int T = nemotron_encode_offline(m, mel.data(), n_mel, w.enc.data());
    if (T < 1) die("offline encoder", nemotron_asr_last_error());
    w.frames = T;
    return w;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 8) {
        std::fprintf(stderr,
                     "usage: %s <model.gguf> <out prefix> <lookahead> <revise every> <gap samples> <continuous|fresh> <clip.wav>...\n",
                     argv[0]);
        return 2;
    }
    const std::string prefix = argv[2];
    const int lookahead = std::atoi(argv[3]);
    const int revise_every = std::atoi(argv[4]);
    const size_t gap = (size_t)std::strtoull(argv[5], nullptr, 10);
    const std::string mode = argv[6];
    if (revise_every < 1 || (mode != "continuous" && mode != "fresh")) {
        std::fprintf(stderr, "the revision interval must be at least 1 frame; the decoder is continuous or fresh\n");
        return 2;
    }
    const bool continuous = mode == "continuous";

    std::vector<float> pcm;
    for (int a = 7; a < argc; ++a) {
        if (a > 7) pcm.insert(pcm.end(), gap, 0.f);
        const std::vector<float> clip = read_clip(argv[a]);
        pcm.insert(pcm.end(), clip.begin(), clip.end());
    }
    if (pcm.empty()) die("the audio", "no samples");
    const size_t total = pcm.size();

    nemotron_asr_t* m = nemotron_asr_open(argv[1]);
    if (!m) die("open", nemotron_asr_last_error());
    if (!nemotron_asr_check_lookahead(m, lookahead)) die("lookahead", "not one the checkpoint supports");
    nemotron_session_t* s = nemotron_session_new(m, lookahead);
    if (!s) die("session", nemotron_asr_last_error());
    const int chunk = nemotron_asr_default_lookahead(m) + 1;  // the offline pass's attention chunk (its mask's grid)
    const char* window_env = std::getenv("NEMOTRON_REVISE_WINDOW");
    const int window = window_env ? std::atoi(window_env) : WINDOW;
    if (window < chunk) die("NEMOTRON_REVISE_WINDOW", "shorter than a chunk");
    nemotron_decoder_t* committed_dec = nemotron_decoder_new(m);  // decoded over the committed frames only
    if (!committed_dec) die("decoder", nemotron_asr_last_error());

    std::vector<Tok> live;       // every live token, in emission order
    std::vector<Tok> tail;       // the last revision's tokens from the frontier to its coverage: what is on display there
    std::vector<int> committed;  // the committed tokens, in order
    int cut = 0;                 // the frontier: the tokens before it are committed
    int cover_prev = 0;          // the last revision's coverage (encoder frames)
    int revisions = 0;
    double revision_seconds = 0.0;
    size_t changed = 0;          // displayed words a revision changed, summed over the revisions
    size_t displayed = 0;       // displayed words before the revisions, summed over them
    int longest_window = 0;
    size_t frontier_mismatch = 0;

    // A revision over the audio's first `audio` samples, covering encoder frames up to cover (or all of it, when final).
    auto revise = [&](size_t audio, int cover, bool final_pass) {
        const int hi = final_pass ? INT_MAX : cover;
        // The window starts on the offline pass's attention grid (its chunks are counted from its first frame, so a window off
        // the grid of the whole pass sees different chunks: the frames it decodes would differ from the whole pass's).
        const int f0 = std::max(0, cover - window) / chunk * chunk;
        longest_window = std::max(longest_window, cover - f0);
        const auto t0 = clock_type::now();
        const Window w = encode_window(m, pcm.data(), audio, f0);
        revision_seconds += seconds_since(t0);
        revisions += 1;
        const int end = w.f0 + w.frames;  // the window's encoder frames are [f0, end)

        // The revision's decoder: a copy of the committed state (continuous), or a new one at the window's first frame (fresh).
        nemotron_decoder_t* d = continuous ? nemotron_decoder_clone(committed_dec) : nemotron_decoder_new(m);
        const int from = continuous ? cut : f0;
        if (end > from) {
            if (nemotron_decode_frames(m, d, w.enc.data() + (size_t)(from - f0) * HIDDEN, end - from) < 0) {
                die("decoder", nemotron_asr_last_error());
            }
        }
        // the revision's tokens from the frontier on, with their absolute frames (the continuous decoder counts from frame 0)
        const int offset = continuous ? 0 : f0;
        std::vector<Tok> cand;
        const int count = nemotron_decoder_n_tokens(d);
        const int* ids = nemotron_decoder_tokens(d);
        const int* frs = nemotron_decoder_token_frames(d);
        for (int k = 0; k < count; ++k) {
            if (offset + frs[k] >= cut) cand.push_back(Tok{ids[k], offset + frs[k]});
        }

        // The new frontier. The offline pass's chunked attention gives a frame right context only to the end of its own chunk,
        // so a frame is final when its chunk is whole in the audio: the frontier is at most the last chunk boundary at or before
        // the coverage (target). Before it, the frontier is the last word start (the word starting there is the tail's). With
        // no word start but no token either (silence), the frontier is the target itself: no word straddles it.
        if (continuous && !final_pass && cut < f0) die("frontier", "behind the window: the windows are too short");
        int new_cut = cut;
        if (final_pass) {
            new_cut = INT_MAX;
        } else {
            const int target = std::max(cut, cover / chunk * chunk);
            int last_start = -1;
            bool token_before = false;
            for (const Tok& t : cand) {
                if (t.frame >= target) break;
                token_before = true;
                if (nemotron_token_starts_word(m, t.id) == 1) last_start = t.frame;
            }
            if (last_start >= 0) new_cut = last_start;
            else if (!token_before) new_cut = target;
            else new_cut = cut;
        }

        // The words on display from the frontier on: the last revision's tail, then the live words since its coverage. The live
        // decoder can emit a word the tail already has (its frame is later), so a live word that repeats the tail's last words
        // is not shown twice.
        std::vector<int> tail_ids;
        for (const Tok& t : tail) tail_ids.push_back(t.id);
        const std::vector<std::string> tail_w = words_of(text_of(m, tail_ids));
        const std::vector<std::string> live_w = words_of(text_of(m, ids_in(live, cover_prev, hi)));
        size_t overlap = 0;
        for (size_t j = std::min(tail_w.size(), live_w.size()); j > 0 && overlap == 0; --j) {
            if (std::equal(live_w.begin(), live_w.begin() + j, tail_w.end() - j)) overlap = j;
        }
        std::vector<std::string> bw = tail_w;
        bw.insert(bw.end(), live_w.begin() + overlap, live_w.end());
        std::vector<int> after;
        for (const Tok& t : cand) {
            if (t.frame < hi) after.push_back(t.id);
        }
        const std::vector<std::string> aw = words_of(text_of(m, after));
        displayed += bw.size();
        const size_t changed_here = bw.size() - lcs_len(bw, aw);
        changed += changed_here;
        if (changed_here > 0) {
            auto join = [](const std::vector<std::string>& v) {
                std::string out;
                for (const std::string& x : v) out += (out.empty() ? "" : " ") + x;
                return out;
            };
            std::printf("  revision %d (coverage %d, window %d-%d): %zu displayed words changed\n    displayed: %s\n"
                        "    revised:   %s\n",
                        revisions, cover, f0, end, changed_here, join(bw).c_str(), join(aw).c_str());
        }

        // commit the candidates before the frontier; the tail is the rest up to the coverage
        size_t committed_here = 0;
        for (const Tok& t : cand) {
            if (t.frame < new_cut) {
                committed.push_back(t.id);
                committed_here += 1;
            }
        }
        tail.clear();
        for (const Tok& t : cand) {
            if (t.frame >= new_cut && t.frame < hi) tail.push_back(t);
        }
        if (continuous && !final_pass && new_cut > cut) {
            // the committed decoder moves to the frontier over the same frames: its tokens are the candidates' (checked)
            const int emitted = nemotron_decode_frames(m, committed_dec, w.enc.data() + (size_t)(cut - f0) * HIDDEN, new_cut - cut);
            if (emitted < 0) die("decoder", nemotron_asr_last_error());
            if ((size_t)emitted != committed_here) frontier_mismatch += 1;
        }
        nemotron_decoder_free(d);
        cut = final_pass ? cut : new_cut;
        cover_prev = final_pass ? cover_prev : cover;
    };

    double live_seconds = 0.0;
    for (size_t pos = 0; pos < total; pos += PIECE) {
        const size_t n = std::min(PIECE, total - pos);
        const bool last = pos + n >= total;
        const auto t0 = clock_type::now();
        if (nemotron_session_push(m, s, pcm.data() + pos, n, last ? 1 : 0) < 0) {
            die("push", nemotron_asr_last_error());
        }
        live_seconds += seconds_since(t0);
        int tokb[256], frb[256];
        for (int k = nemotron_session_poll(s, tokb, frb, 256); k > 0; k = nemotron_session_poll(s, tokb, frb, 256)) {
            for (int i = 0; i < k; ++i) live.push_back(Tok{tokb[i], frb[i]});
        }
        const size_t audio = pos + n;
        const int cover = (int)(audio / (HOP * MEL_PER_FRAME));
        if (!last && cover >= cover_prev + revise_every) revise(audio, cover, false);
    }
    revise(total, (int)(total / (HOP * MEL_PER_FRAME)), true);

    // the texts
    std::vector<char> live_buf(1 << 20);
    const int live_n = nemotron_session_text(m, s, live_buf.data(), live_buf.size());
    if (live_n < 0) die("live text", nemotron_asr_last_error());
    const std::string live_text(live_buf.data(), (size_t)live_n);
    const std::string merged_text = text_of(m, committed);
    const Window whole = encode_window(m, pcm.data(), total, 0);
    std::string offline_text;
    {
        nemotron_decoder_t* d = nemotron_decoder_new(m);
        if (whole.frames > 0 && nemotron_decode_frames(m, d, whole.enc.data(), whole.frames) < 0) {
            die("decoder", nemotron_asr_last_error());
        }
        std::vector<int> ids(nemotron_decoder_tokens(d), nemotron_decoder_tokens(d) + nemotron_decoder_n_tokens(d));
        offline_text = text_of(m, ids);
        nemotron_decoder_free(d);
    }

    const std::vector<std::string> lw = words_of(live_text);
    const std::vector<std::string> mw = words_of(merged_text);
    const size_t live_changed = lw.size() - lcs_len(lw, mw);
    {
        std::ofstream(prefix + ".live.txt") << live_text << "\n";
        std::ofstream(prefix + ".merged.txt") << merged_text << "\n";
        std::ofstream(prefix + ".offline.txt") << offline_text << "\n";
        std::ofstream st(prefix + ".stats");
        st << "audio_seconds " << (double)total / 16000.0 << "\n"
           << "lookahead " << lookahead << "\n"
           << "revise_every " << revise_every << "\n"
           << "decoder " << mode << "\n"
           << "revisions " << revisions << "\n"
           << "revision_seconds " << revision_seconds << "\n"
           << "longest_window_frames " << longest_window << "\n"
           << "live_seconds " << live_seconds << "\n"
           << "frontier_mismatches " << frontier_mismatch << "\n"
           << "displayed_words " << displayed << "\n"
           << "changed_words " << changed << "\n"
           << "live_words " << lw.size() << "\n"
           << "merged_words " << mw.size() << "\n"
           << "live_changed_by_merge " << live_changed << "\n";
    }
    nemotron_decoder_free(committed_dec);
    nemotron_session_free(s);
    nemotron_asr_close(m);
    std::printf("%s: %.2f s, %s decoder, %d revisions (%.2f s), churn %zu of %zu displayed words, live changed by the merge "
                "%zu of %zu, frontier mismatches %zu\n",
                argv[7], (double)total / 16000.0, mode.c_str(), revisions, revision_seconds, changed, displayed, live_changed,
                lw.size(), frontier_mismatch);
    return 0;
}
