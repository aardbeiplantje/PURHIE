// mm_job_verify: the MiniMax-H3-Image job (mm_gen_*: the image on its own thread) against the synchronous pipeline (mm_generate):
// the same prompt, size and seed give the same pixels, the job's log lines come in order, and a cancel stops the job before a step.
//
//   mm_job_verify <text.gguf> <dit.gguf> <pdd.gguf> <vae.gguf> <height> <width> <seed> [prompt]
// Exit 0 when the job's pixels equal the synchronous ones and the cancelled job ends cancelled (-2).
#include "minimax_pipe.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

// the job's state once it is no longer running (polled every 100 ms)
int wait_job(mm_gen_t* g) {
    for (;;) {
        const int st = mm_gen_poll(g);
        if (st != 0) return st;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
}

// the job's log lines, in order, as they are printed
void print_logs(mm_gen_t* g) {
    char ev[64], msg[1024];
    while (mm_gen_next_log(g, ev, sizeof ev, msg, sizeof msg)) std::printf("  log %-8s %s\n", ev, msg);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 8 && argc != 9) {
        std::fprintf(stderr, "usage: %s <text.gguf> <dit.gguf> <pdd.gguf> <vae.gguf> <height> <width> <seed> [prompt]\n", argv[0]);
        return 2;
    }
    const int H = std::atoi(argv[5]), W = std::atoi(argv[6]);
    const unsigned long long seed = std::strtoull(argv[7], nullptr, 10);
    // MM_FAST: 1 (the default, the fast linears) or 0 (the exact path)
    const int fast = std::getenv("MM_FAST") ? std::atoi(std::getenv("MM_FAST")) : 1;
    const char* prompt = argc == 9 ? argv[8] : "a photo of a red fox in the snow";
    mm_pipe_t* p = mm_open(argv[1], argv[2], argv[3], argv[4]);
    if (!p) {
        std::fprintf(stderr, "open: %s\n", mm_last_error());
        return 1;
    }
    const size_t n = (size_t)H * W * 3;
    std::vector<unsigned char> sync_rgb(n), job_rgb(n);

    // 1. the synchronous pipeline
    auto t0 = std::chrono::steady_clock::now();
    if (mm_generate(p, prompt, H, W, seed, sync_rgb.data(), fast) != 0) {
        std::fprintf(stderr, "generate: %s\n", mm_last_error());
        return 1;
    }
    std::printf("sync: %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    // (MM_JOB_RAW=file: the synchronous image's RGB, raw, for a comparison of two builds)
    if (const char* raw = std::getenv("MM_JOB_RAW")) {
        if (FILE* f = std::fopen(raw, "wb")) {
            std::fwrite(sync_rgb.data(), 1, n, f);
            std::fclose(f);
        }
    }

    // 2. the job, the same request (its prompt is cached now: the encoder is not run again)
    t0 = std::chrono::steady_clock::now();
    mm_gen_t* g = mm_gen_start(p, prompt, H, W, seed, fast);
    if (!g) {
        std::fprintf(stderr, "job: %s\n", mm_last_error());
        return 1;
    }
    const int st = wait_job(g);
    print_logs(g);
    if (st != 1 || mm_gen_take(g, job_rgb.data()) != 0) {
        std::fprintf(stderr, "job ended %d: %s\n", st, mm_gen_error(g));
        mm_gen_free(g);
        return 1;
    }
    mm_gen_free(g);
    std::printf("job:  %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    const bool same = std::memcmp(sync_rgb.data(), job_rgb.data(), n) == 0;
    std::printf("job pixels %s the synchronous ones\n", same ? "EQUAL" : "DIFFER from");

    // 3. a cancel: the job is stopped before its next step (-2), and nothing is taken from it
    g = mm_gen_start(p, prompt, H, W, seed + 1, fast);
    if (!g) {
        std::fprintf(stderr, "job: %s\n", mm_last_error());
        return 1;
    }
    mm_gen_cancel(g);
    const int cst = wait_job(g);
    print_logs(g);
    std::printf("cancelled job ends %d (-2 expected)\n", cst);
    mm_gen_free(g);

    mm_close(p);
    return same && cst == -2 ? 0 : 1;
}
