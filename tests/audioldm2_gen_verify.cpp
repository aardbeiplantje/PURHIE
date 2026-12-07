/* The AudioLDM 2 pipeline by stages (audioldm2::Pipeline::begin_text, step, finish; the server's audio jobs) against the whole run
 * (generate_text) with the same arguments: the samples must be bit-identical. Also the guards (a step past the last one, a finish
 * before it) and the time of one sampler step and of the decode. Usage: audioldm2_gen_verify [steps] [seconds] [guidance] [seed]
 * (defaults: 8 steps, 1 s, guidance 3.5, seed 0). The tokenizers come from the text exports of tools/audioldm2_export_tokenizers.py. */
#include "audioldm2_pipeline.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

static bool read_lines(const std::string& path, std::vector<std::string>& out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::string cur;
    for (int c; (c = std::fgetc(f)) != EOF;) {
        if (c == '\n') { out.push_back(cur); cur.clear(); }
        else cur += (char)c;
    }
    if (!cur.empty()) out.push_back(cur);
    std::fclose(f);
    return true;
}

static double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

int main(int argc, char** argv) {
    const int steps = argc > 1 ? std::atoi(argv[1]) : 8;
    const float seconds = argc > 2 ? (float)std::atof(argv[2]) : 1.0f;
    const float guidance = argc > 3 ? (float)std::atof(argv[3]) : 3.5f;
    const uint64_t seed = argc > 4 ? (uint64_t)std::atoll(argv[4]) : 0;
    const std::string dir = "/data/audioldm2";
    const std::string tdir = "/data/audioldm2-stages/";
    std::vector<std::string> clap_vocab, clap_merges, t5_lines, t5_pieces;
    std::vector<double> t5_scores;
    if (!read_lines(tdir + "clap_vocab.txt", clap_vocab) || !read_lines(tdir + "clap_merges.txt", clap_merges) ||
        !read_lines(tdir + "t5_pieces.tsv", t5_lines)) {
        std::fprintf(stderr, "cannot read the tokenizer exports (tools/audioldm2_export_tokenizers.py)\n");
        return 1;
    }
    for (const auto& l : t5_lines) {
        const size_t tab = l.rfind('\t');
        if (tab == std::string::npos) continue;
        t5_pieces.push_back(l.substr(0, tab));
        t5_scores.push_back(std::atof(l.c_str() + tab + 1));
    }
    audioldm2::Pipeline pipe(dir);
    if (!pipe.ok()) {
        std::fprintf(stderr, "the pipeline: %s\n", pipe.error().c_str());
        return 1;
    }
    if (!pipe.load_tokenizers(clap_vocab, clap_merges, t5_pieces, t5_scores)) {
        std::fprintf(stderr, "the tokenizers\n");
        return 1;
    }
    const std::string prompt = "ocean waves crashing on a beach";
    const std::string negative = "";
    int fails = 0;

    /* the whole run: the reference of the stages */
    std::vector<float> whole;
    if (!pipe.generate_text(prompt, negative, seconds, steps, guidance, seed, whole)) {
        std::fprintf(stderr, "generate_text failed\n");
        return 1;
    }

    /* by stages: the text stage, every step, the decode */
    auto t0 = std::chrono::steady_clock::now();
    std::unique_ptr<audioldm2::Gen> g = pipe.begin_text(prompt, negative, seconds, steps, guidance, seed);
    const double ms_begin = ms_since(t0);
    if (!g) {
        std::fprintf(stderr, "begin_text failed\n");
        return 1;
    }
    if (g->steps != steps || g->done != 0) { std::printf("FAIL: a new generator: %d steps, %d done\n", g->steps, g->done); ++fails; }
    std::vector<float> staged;
    if (!pipe.finish(*g, staged) && g->done == 0) std::printf("ok: finish before the first step is refused\n");
    else { std::printf("FAIL: finish before the first step was accepted\n"); ++fails; }
    double ms_steps = 0.0, ms_max = 0.0;
    while (g->done < g->steps) {
        auto ts = std::chrono::steady_clock::now();
        if (!pipe.step(*g)) {
            std::fprintf(stderr, "step %d failed\n", g->done);
            return 1;
        }
        const double ms = ms_since(ts);
        ms_steps += ms;
        if (ms > ms_max) ms_max = ms;
    }
    if (pipe.step(*g)) { std::printf("FAIL: a step past the last one was accepted\n"); ++fails; }
    else std::printf("ok: a step past the last one is refused\n");
    auto tf = std::chrono::steady_clock::now();
    if (!pipe.finish(*g, staged)) {
        std::fprintf(stderr, "finish failed\n");
        return 1;
    }
    const double ms_finish = ms_since(tf);

    /* the same samples: the stages are the run */
    bool same = whole.size() == staged.size() && !whole.empty();
    for (size_t i = 0; same && i < whole.size(); ++i) same = std::memcmp(&whole[i], &staged[i], sizeof(float)) == 0;
    if (same) std::printf("ok: by stages = generate_text, %zu samples, bit-identical\n", staged.size());
    else { std::printf("FAIL: by stages differ from generate_text (%zu vs %zu samples)\n", staged.size(), whole.size()); ++fails; }

    std::printf("timing: begin %.0f ms (the text stage), %d steps %.0f ms (%.0f ms a step, the slowest %.0f ms), finish %.0f ms\n",
                ms_begin, steps, ms_steps, ms_steps / steps, ms_max, ms_finish);
    std::printf("%s\n", fails ? "FAILED" : "PASSED");
    return fails ? 1 : 0;
}
