/* The OCR C API (src/qwen25vl_ocr.h) on the test picture: ocr_open, ocr_transcribe with the OCR prompt, against the oracle's answer.
 * Usage: ocr_api_verify [PICTURE] [SHARD1] [SHARD2] [REF]. Run from build/co (the kernels). */
#include "qwen25vl_ocr.h"

#include <cstdio>
#include <unistd.h>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

static std::vector<std::string> lines(const std::string& path) {
    std::ifstream f(path);
    std::vector<std::string> v;
    std::string s;
    while (std::getline(f, s)) v.push_back(s);
    return v;
}

static std::string trimmed(std::string s) {
    while (!s.empty() && (s.back() == '\n' || s.back() == ' ' || s.back() == '\r')) s.pop_back();
    while (!s.empty() && (s.front() == '\n' || s.front() == ' ' || s.front() == '\r')) s.erase(s.begin());
    return s;
}

int main(int argc, char** argv) {
    const std::string picture = argc > 1 ? argv[1] : "/data/ocr-ref/nanonets-doc-lm/doc_text.png";
    const std::string shard1 = argc > 2 ? argv[2] : "/home/agent/ocr-models/nanonets-ocr2-3b/model-00001-of-00002.safetensors";
    const std::string shard2 = argc > 3 ? argv[3] : "/home/agent/ocr-models/nanonets-ocr2-3b/model-00002-of-00002.safetensors";
    const std::string ref = argc > 4 ? argv[4] : "/data/ocr-ref/nanonets-doc-lm";
    std::ifstream pf(picture, std::ios::binary), af(ref + "/answer.txt", std::ios::binary);
    const std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
    const std::string want((std::istreambuf_iterator<char>(af)), std::istreambuf_iterator<char>());
    const auto vocab_s = lines("/data/zimage-ref/te/vocab.txt"), merges_s = lines("/data/zimage-ref/te/merges.txt");
    std::vector<const char*> vp, mp;
    for (const auto& v : vocab_s) vp.push_back(v.c_str());
    for (const auto& m : merges_s) mp.push_back(m.c_str());
    ocr_model_t* m = ocr_open(shard1.c_str(), shard2.c_str(), vp.data(), vp.size(), mp.data(), mp.size(), 2048);
    if (!m) {
        printf("[FAIL] ocr_open: %s\n", ocr_last_error());
        return 1;
    }
    char* text = nullptr;
    if (ocr_transcribe(m, bytes.data(), bytes.size(), nullptr, 512, &text) != 0) {
        printf("[FAIL] ocr_transcribe: %s\n", ocr_last_error());
        ocr_close(m);
        return 1;
    }
    const bool same = trimmed(text) == trimmed(want);
    printf("[%s] the transcription through the C API: %s the oracle's answer (%zu characters)\n", same ? "PASS" : "FAIL",
           same ? "the same as" : "differs from", trimmed(want).size());
    /* a second picture in the same model: the cache is reset, the answer does not carry over */
    char* again = nullptr;
    const int r2 = ocr_transcribe(m, bytes.data(), bytes.size(), nullptr, 512, &again);
    const bool same2 = r2 == 0 && trimmed(again) == trimmed(text);
    printf("[%s] the same picture again: %s\n", same2 ? "PASS" : "FAIL", same2 ? "the same answer" : "a different answer");
    ocr_free(text);
    ocr_free(again);
    /* the background job: start, poll until it is done (the loop of the server keeps serving meanwhile), take */
    const int started = ocr_start(m, bytes.data(), bytes.size(), nullptr, 512);
    int polls = 0, st = 0;
    while (started == 0 && (st = ocr_poll(m)) == 0) {
        ++polls;
        usleep(200000);
    }
    char* job = nullptr;
    const bool took = started == 0 && st == 1 && ocr_take(m, &job) == 0;
    const bool same3 = took && trimmed(job) == trimmed(want);
    printf("[%s] the background job: %s after %d polls, %s the oracle's answer\n", same3 ? "PASS" : "FAIL", took ? "done" : "not done",
           polls, same3 ? "the same as" : "differs from");
    if (took) ocr_free(job);
    ocr_close(m);
    return same && same2 && same3 ? 0 : 1;
}
