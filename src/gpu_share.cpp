// gpu_share.cpp -- libgpushare.so: the share of the GPU a process may use, changed while it runs (ARCHITECTURE.md section 3,
// "Sharing the GPU with another program"). For any ROCm program, with no change to it:
//
//   LD_PRELOAD=/opt/rocm-hip/lib/libgpushare.so GPU_SHARE_FILE=/path/to/file program ...
//
// The file holds a percentage, 1 to 100. It is read 10 times a second; a new value sets the compute units of every compute
// queue of the process (hsa_amd_queue_cu_set_mask), so it holds from then on, in the middle of a run too. Units go in pairs: the
// percentage is rounded to the nearest pair, at least one. A file that is missing at the start is 100%; one that is
// missing or not a percentage later keeps the last value.
//
// It sees the queues because HIP creates them through the HSA functions below, which the preload takes the place of. It
// is not linked with the HSA runtime: a preload goes to child processes too, and a shell or curl must not load ROCm.

#include <dlfcn.h>
#include <errno.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <algorithm>
#include <mutex>
#include <vector>

namespace {

std::mutex mu;  // guards what follows; held while a mask is set, so that no queue is destroyed meanwhile
std::vector<hsa_queue_t*>* queues;  // never freed: the thread outlives the static destructors
int percent = 100;
uint32_t units = 0;

// The runtime's own function: the runtime is loaded (its caller is running), though perhaps not in the global scope
template <class F>
F real(const char* name) {
    static void* lib = dlopen("libhsa-runtime64.so.1", RTLD_NOW | RTLD_NOLOAD);
    F f = lib ? reinterpret_cast<F>(dlsym(lib, name)) : nullptr;
    if (!f) {
        const char* e = dlerror();
        fprintf(stderr, "gpu_share: %s: %s\n", name, e ? e : "the HSA runtime is not loaded");
    }
    return f;
}

// The percentage in GPU_SHARE_FILE, or `last` when there is none
int read_percent(int last) {
    static const char* path = getenv("GPU_SHARE_FILE");
    static int logged = 0;  // the errno logged last
    if (!path || !*path) return last;
    FILE* f = fopen(path, "re");
    if (!f) {
        if (errno != logged) fprintf(stderr, "gpu_share: open %s: %s: the share stays %d%%\n", path, strerror(errno), last);
        logged = errno;
        return last;
    }
    logged = 0;
    int v = 0;
    const bool ok = fscanf(f, "%d", &v) == 1 && v >= 1 && v <= 100;
    if (fclose(f) != 0) fprintf(stderr, "gpu_share: close %s: %s\n", path, strerror(errno));
    return ok ? v : last;
}

uint32_t unit_count() { return std::min(units, std::max(2u, (units * percent + 100) / 200 * 2)); }

void apply(hsa_queue_t* q) {  // mu held
    static auto set = real<decltype(&hsa_amd_queue_cu_set_mask)>("hsa_amd_queue_cu_set_mask");
    if (!set || !units) return;
    const uint32_t n = unit_count(), words = (units + 31) / 32;
    std::vector<uint32_t> mask(words, 0);
    for (uint32_t i = 0; i < n; ++i) mask[i / 32] |= 1u << (i % 32);
    const hsa_status_t s = set(q, words * 32, mask.data());
    // (CU_MASK_REDUCED: HSA_CU_MASK of the process allows fewer: both limits hold)
    if (s != HSA_STATUS_SUCCESS && s != static_cast<hsa_status_t>(HSA_STATUS_CU_MASK_REDUCED))
        fprintf(stderr, "gpu_share: hsa_amd_queue_cu_set_mask(%u of %u units): status 0x%x\n", n, units, s);
}

void* watch(void*) {
    for (;;) {
        usleep(100000);
        std::lock_guard<std::mutex> g(mu);
        const int v = read_percent(percent);
        if (v == percent) continue;
        percent = v;
        for (hsa_queue_t* q : *queues) apply(q);
        fprintf(stderr, "gpu_share: %d%%: %u of %u compute units, %zu queues\n", v, unit_count(), units, queues->size());
    }
    return nullptr;
}

void add(hsa_agent_t agent, hsa_queue_t* q) {
    std::lock_guard<std::mutex> g(mu);
    if (!queues) {
        queues = new std::vector<hsa_queue_t*>;
        auto info = real<decltype(&hsa_agent_get_info)>("hsa_agent_get_info");
        const hsa_status_t s = info ? info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT), &units)
                                    : HSA_STATUS_ERROR;
        if (s != HSA_STATUS_SUCCESS || !units) {
            fprintf(stderr, "gpu_share: the number of compute units is not known (status 0x%x): no limit\n", s);
            units = 0;
        }
        percent = read_percent(100);
        if (units) {
            // (the program's signals are for its own threads: this one blocks them all)
            pthread_t t;
            sigset_t all, old;
            sigfillset(&all);
            pthread_sigmask(SIG_SETMASK, &all, &old);
            const int e = pthread_create(&t, nullptr, watch, nullptr);
            pthread_sigmask(SIG_SETMASK, &old, nullptr);
            if (e) fprintf(stderr, "gpu_share: pthread_create: %s: the share stays %d%%\n", strerror(e), percent);
            else if (const int d = pthread_detach(t)) fprintf(stderr, "gpu_share: pthread_detach: %s\n", strerror(d));
            fprintf(stderr, "gpu_share: %d%%: %u of %u compute units at the start\n", percent, unit_count(), units);
        }
    }
    queues->push_back(q);
    if (percent < 100) apply(q);
}

}  // namespace

extern "C" hsa_status_t hsa_queue_create(hsa_agent_t agent, uint32_t size, hsa_queue_type32_t type,
                                         void (*callback)(hsa_status_t, hsa_queue_t*, void*), void* data,
                                         uint32_t private_size, uint32_t group_size, hsa_queue_t** queue) {
    static auto f = real<decltype(&hsa_queue_create)>("hsa_queue_create");
    if (!f) return HSA_STATUS_ERROR;
    const hsa_status_t s = f(agent, size, type, callback, data, private_size, group_size, queue);
    if (s == HSA_STATUS_SUCCESS) add(agent, *queue);
    return s;
}

extern "C" hsa_status_t hsa_amd_queue_create(hsa_agent_t agent, hsa_amd_queue_create_desc_t* descs, uint32_t n) {
    static auto f = real<decltype(&hsa_amd_queue_create)>("hsa_amd_queue_create");
    if (!f) return HSA_STATUS_ERROR;
    const hsa_status_t s = f(agent, descs, n);
    if (s == HSA_STATUS_SUCCESS)
        for (uint32_t i = 0; i < n; ++i)
            if (descs[i].queue && descs[i].engine_type == HSA_AMD_QUEUE_ENGINE_COMPUTE) add(agent, descs[i].queue);
    return s;
}

extern "C" hsa_status_t hsa_queue_destroy(hsa_queue_t* queue) {
    static auto f = real<decltype(&hsa_queue_destroy)>("hsa_queue_destroy");
    if (!f) return HSA_STATUS_ERROR;
    {
        std::lock_guard<std::mutex> g(mu);
        if (queues) queues->erase(std::remove(queues->begin(), queues->end(), queue), queues->end());
    }
    return f(queue);
}
