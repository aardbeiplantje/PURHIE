/* The background image job of a Qwen-Image pipe (qi21_start and qi1_start: qwenimage21_pipe.cpp, qwenimage1_pipe.cpp): one job at a time
 * on its own thread, the device's run mutex held while the image is made, the PNG kept for the take. The pipe's make fills the pixels;
 * start is the thread's lifecycle for both pipes (the pipe's poll, take and cancel read its State). */
#ifndef IMAGE_JOB_H
#define IMAGE_JOB_H

#include "sd_device.h"
#include "trellis_bake.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace imagejob {

/* the job's state (a pipe's member): status 0 running, 1 done, -1 failed, 2 none */
struct State {
    std::mutex mu;
    std::thread th;
    int status = 2;
    int step = 0, steps = 0;
    std::string error;
    std::vector<uint8_t> png;
    std::chrono::steady_clock::time_point t0, t1;
    /* a cancel request: the sampler stops after its current step, with the pipe's error "cancelled" */
    std::atomic<bool> cancel{false};
};

/* make(rgba, w, h, progress, user): fills the image's pixels (w x h x channels bytes, rgba resized by make; w and h set by make) and
 * returns "", or the error text. It may throw a std::exception: its what() is the error, with the job's prefix. */
using Make = std::function<std::string(std::vector<unsigned char>& rgba, int& w, int& h, void (*progress)(int, int, void*), void* user)>;

/* the job starts: 0 started, 1 a job is running (none started). prefix: the pipe's error prefix ("qwen-image 2.1: "); channels: 3
 * (RGB) or 4 (RGBA) for the PNG. */
inline int start(State& s, int steps, int channels, const char* prefix, Make make) {
    {
        std::lock_guard<std::mutex> lk(s.mu);
        if (s.status == 0) return 1;
    }
    if (s.th.joinable()) s.th.join();
    {
        std::lock_guard<std::mutex> lk(s.mu);
        s.status = 0;
        s.cancel = false;
        s.step = 0;
        s.steps = steps;
        s.error.clear();
        s.png.clear();
        s.t0 = s.t1 = std::chrono::steady_clock::now();
    }
    s.th = std::thread([&s, channels, prefix, make]() {
        std::vector<unsigned char> rgba;
        std::vector<uint8_t> png;
        std::string err;
        int w = 0, h = 0;
        try {
            {
                /* the device's other users (the image and audio generators, the 3D jobs) wait while the image is made */
                std::lock_guard<std::recursive_mutex> dev(sddev::run_mutex());
                auto progress = [](int step, int, void* user) {
                    State* st = static_cast<State*>(user);
                    std::lock_guard<std::mutex> lk(st->mu);
                    st->step = step;
                };
                err = make(rgba, w, h, progress, &s);
            }
            if (err.empty()) {
                png = trellis::encode_png(rgba, w, h, channels);
                if (png.empty()) err = std::string(prefix) + "the PNG encoder failed";
            }
        } catch (const std::exception& e) {
            err = std::string(prefix) + e.what();
        }
        std::lock_guard<std::mutex> lk(s.mu);
        s.t1 = std::chrono::steady_clock::now();
        s.cancel = false;
        if (err.empty()) {
            s.png = std::move(png);
            s.status = 1;
        } else {
            s.error = err;
            s.status = -1;
        }
    });
    return 0;
}

}  // namespace imagejob

#endif /* IMAGE_JOB_H */
