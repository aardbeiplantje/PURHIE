// kernel_loader.cpp -- see kernel_loader.h.

#include "hip_note.h"
#include "kernel_loader.h"

#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include <string>

// the parts of a kernel file built in pieces (the Makefile's KPARTS; kernels_embed.S embeds each)
#define KPARTS_EXTERN(sym)                                                                                       \
    extern const char sym##_p0[], sym##_p0_end[], sym##_p1[], sym##_p1_end[], sym##_p2[], sym##_p2_end[],         \
        sym##_p3[], sym##_p3_end[], sym##_p4[], sym##_p4_end[], sym##_p5[], sym##_p5_end[], sym##_p6[],          \
        sym##_p6_end[], sym##_p7[], sym##_p7_end[];
#define KPARTS_TABLE(sym, stem)                                                                                  \
    {stem ".p0.co", sym##_p0, sym##_p0_end}, {stem ".p1.co", sym##_p1, sym##_p1_end},                           \
        {stem ".p2.co", sym##_p2, sym##_p2_end}, {stem ".p3.co", sym##_p3, sym##_p3_end},                       \
        {stem ".p4.co", sym##_p4, sym##_p4_end}, {stem ".p5.co", sym##_p5, sym##_p5_end},                       \
        {stem ".p6.co", sym##_p6, sym##_p6_end}, {stem ".p7.co", sym##_p7, sym##_p7_end},

extern "C" {
KPARTS_EXTERN(inference_co_matvec_q)
extern const char inference_co_gpu_ops[], inference_co_gpu_ops_end[];
extern const char inference_co_deltanet[], inference_co_deltanet_end[];
KPARTS_EXTERN(inference_co_attention)
extern const char inference_co_glm5[], inference_co_glm5_end[];
extern const char inference_co_qsa[], inference_co_qsa_end[];
extern const char inference_co_talker[], inference_co_talker_end[];
extern const char inference_co_sd[], inference_co_sd_end[];
extern const char inference_co_minimax_vae[], inference_co_minimax_vae_end[];
extern const char inference_co_codec[], inference_co_codec_end[];
extern const char inference_co_nemotron[], inference_co_nemotron_end[];
}

namespace {
struct Embedded {
    const char* name;
    const char* begin;
    const char* end;
};
const Embedded kEmbedded[] = {
    KPARTS_TABLE(inference_co_matvec_q, "matvec_q")
    {"gpu_ops.co", inference_co_gpu_ops, inference_co_gpu_ops_end},
    {"deltanet.co", inference_co_deltanet, inference_co_deltanet_end},
    KPARTS_TABLE(inference_co_attention, "attention")
    {"glm5_gpu.co", inference_co_glm5, inference_co_glm5_end},
    {"qsa.co", inference_co_qsa, inference_co_qsa_end},
    {"talker_gpu.co", inference_co_talker, inference_co_talker_end},
    {"sd_gpu.co", inference_co_sd, inference_co_sd_end},
    {"minimax_vae.co", inference_co_minimax_vae, inference_co_minimax_vae_end},
    {"codec_gpu.co", inference_co_codec, inference_co_codec_end},
    {"nemotron_gpu.co", inference_co_nemotron, inference_co_nemotron_end},
};

const Embedded* embedded(const char* base) {
    for (const Embedded& e : kEmbedded)
        if (strcmp(e.name, base) == 0 && e.end > e.begin) return &e;
    return nullptr;
}

const char* base_of(const char* name) { return strrchr(name, '/') ? strrchr(name, '/') + 1 : name; }

// a file's modification time (0: no such file)
long long mtime_ns(const std::string& path) {
    struct stat st;
    if (stat(path.c_str(), &st) != 0) return 0;
    return (long long)st.st_mtim.tv_sec * 1000000000LL + st.st_mtim.tv_nsec;
}

// "attention.co" -> "attention.pK.co"
std::string part_name(const char* name, int k) {
    std::string s(name);
    const size_t dot = s.rfind(".co");
    if (dot == std::string::npos || dot + 3 != s.size()) return std::string();
    return s.substr(0, dot) + ".p" + std::to_string(k) + ".co";
}
}  // namespace

hipError_t kernel_module_load(hipModule_t* module, const char* name) {
    const char* base = base_of(name);
    if (const char* dir = getenv("INFERENCE_KERNEL_DIR")) {
        if (dir[0]) return HIP_NOTE_V(hipModuleLoad(module, (std::string(dir) + "/" + base).c_str()));
    }
    if (const Embedded* e = embedded(base)) return HIP_NOTE_V(hipModuleLoadData(module, e->begin));
    return HIP_NOTE_V(hipModuleLoad(module, name));
}

void kernel_set_unload(kernel_set_t* set) {
    for (int i = 0; i < set->n; ++i)
        if (set->mod[i]) HIP_NOTE(hipModuleUnload(set->mod[i]));
    set->n = 0;
}

hipError_t kernel_set_load(kernel_set_t* set, const char* name) {
    set->n = 0;
    const char* base = base_of(name);
    const char* dir = getenv("INFERENCE_KERNEL_DIR");
    // where they are: INFERENCE_KERNEL_DIR's files, else the embedded copies, else the files beside the name (the working
    // directory for a bare name)
    std::string where;
    bool files;
    if (dir && dir[0]) {
        files = true;
        where = std::string(dir) + "/";
    } else if (embedded(base) || embedded(part_name(base, 0).c_str())) {
        files = false;
    } else {
        files = true;
        where = std::string(name, base - name);
    }
    // the whole file: when it is there (as files: when it is newer than the first part, which a rebuild of only the parts
    // leaves older)
    bool whole;
    if (files) {
        const long long w = mtime_ns(where + base), p0 = mtime_ns(where + part_name(base, 0));
        whole = w && w >= p0;
    } else {
        whole = embedded(base) != nullptr;
    }
    if (whole) {
        hipError_t e = files ? HIP_NOTE_V(hipModuleLoad(&set->mod[0], (where + base).c_str()))
                             : HIP_NOTE_V(hipModuleLoadData(&set->mod[0], embedded(base)->begin));
        if (e == hipSuccess) set->n = 1;
        return e;
    }
    for (int k = 0; k < KERNEL_SET_MAX; ++k) {
        const std::string part = part_name(base, k);
        if (part.empty()) break;
        hipError_t e;
        if (files) {
            if (!mtime_ns(where + part)) break;
            e = HIP_NOTE_V(hipModuleLoad(&set->mod[set->n], (where + part).c_str()));
        } else {
            const Embedded* em = embedded(part.c_str());
            if (!em) break;
            e = HIP_NOTE_V(hipModuleLoadData(&set->mod[set->n], em->begin));
        }
        if (e != hipSuccess) {
            kernel_set_unload(set);
            return e;
        }
        set->n++;
    }
    return set->n ? hipSuccess : hipErrorFileNotFound;
}

hipError_t kernel_set_function(hipFunction_t* f, const kernel_set_t* set, const char* kernel) {
    for (int i = 0; i < set->n; ++i)
        if (hipModuleGetFunction(f, set->mod[i], kernel) == hipSuccess) return hipSuccess;
    *f = nullptr;
    return hipErrorNotFound;
}
