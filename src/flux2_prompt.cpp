/* flux2_prompt.cpp -- see flux2_prompt.h. */
#include "flux2_prompt.h"

#include <algorithm>
#include <vector>

namespace flux2 {

namespace {

/* diffusers' SYSTEM_MESSAGE (diffusers/pipelines/flux2/system_messages.py, the message Flux2Pipeline gives FLUX.2 dev) */
const char kSystemMessage[] =
    "You are an AI that reasons about image descriptions. You give structured responses focusing on object relationships, object\n"
    "attribution and actions without speculation.";

}  // namespace

std::string dev_chat_text(const std::string& prompt) {
    static const std::string img = "[IMG]";
    std::string user;
    user.reserve(prompt.size());
    for (size_t i = 0; i < prompt.size();) {
        if (prompt.compare(i, img.size(), img) == 0) i += img.size();
        else user += prompt[i++];
    }
    return std::string("<s>[SYSTEM_PROMPT]") + kSystemMessage + "[/SYSTEM_PROMPT][INST]" + user + "[/INST]";
}

int dev_prompt_ids(tokenizer_t* tok, const std::string& prompt, int T, int* ids) {
    if (!tok || !ids || T <= 0 || prompt.find('\0') != std::string::npos) return -1;
    const std::string text = dev_chat_text(prompt);
    std::vector<int> all(text.size() + 8);  /* one token per byte at most */
    const int k = tokenizer_encode(tok, text.c_str(), all.data(), (int)all.size());
    if (k < 0) return -1;
    const int n = std::min(k, T);
    std::copy(all.begin(), all.begin() + n, ids);
    std::fill(ids + n, ids + T, kDevPadId);
    return n;
}

}  // namespace flux2
