/* The registration of a model's weights for the GPU: locked in memory first (mlock), then registered (hipHostRegister).
 *
 * Weights are a file's pages, mapped and read in place by the GPU. A registered page is still page cache: the kernel may reclaim
 * it (or compaction may move it), and when it does, the amdgpu driver stops the GPU's queues, validates the range again on the
 * CPU and starts them again. Under memory pressure that is the GPU idle and one or two cores busy, a block of a step taking
 * seconds to minutes (2026-12-21: FLUX.2 dev next to a chat model, FLUX.2 klein 9B with memory fragmented). Until the host set
 * amdgpu.no_system_mem_limit=1 (2026-12-20) the driver refused a registration past about 29 GB, which kept the memory from
 * filling; without that limit, the lock is what keeps a registered range resident, and what says no when memory is short.
 *
 * A locked page is not reclaimed, and MemAvailable no longer counts it, so the server's memory check (make_room) sees the real
 * room. When there is not enough memory to lock a range, the registration fails, with "registration" in its message: the server
 * then unloads its least recently used idle model and tries again. vm.compact_unevictable_allowed=0 on the host keeps compaction
 * from moving locked pages. INFERENCE_WEIGHTS_MLOCK=0: register without the lock (as before 2026-12-21).
 *
 * Use these for every registration of file-backed weights. The /dev/shm buffers (activations, KV cache) need no lock: they are
 * shmem, and with no swap the kernel cannot reclaim them. */
#ifndef WEIGHTS_PIN_H
#define WEIGHTS_PIN_H

#include <hip/hip_runtime.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>

static inline bool weights_mlock_on() {
    const char* e = getenv("INFERENCE_WEIGHTS_MLOCK");
    return !(e && e[0] == '0');
}

/* before [p, p + n) is read in: each page is locked as it comes in, so none is reclaimed between the read and weights_pin's lock.
 * Read first and locked after, FLUX.2 dev's 35.6 GB text encoder lost 7 GB of its pages to the rest of its own read when memory was
 * short, and mlock faulted them back one by one: the text stage 132 s against 15 (2026-12-24). A failure is logged and harmless (the
 * pages are then only locked by weights_pin). A range that is not pinned after all must be given back with weights_unlock */
static inline void weights_lock_ahead(const void* p, size_t n) {
    if (weights_mlock_on() && mlock2(p, n, MLOCK_ONFAULT) != 0)
        fprintf(stderr, "weights: mlock2(%zu bytes, on fault) failed: %s (locked after the read instead)\n", n, strerror(errno));
}
static inline void weights_unlock(const void* p, size_t n) {
    if (weights_mlock_on() && munlock(p, n) != 0) fprintf(stderr, "weights: munlock(%zu bytes) failed: %s\n", n, strerror(errno));
}

/* locks and registers [p, p + n) (flags: hipHostRegister's); on a failure nothing stays locked or registered, and the reason is
 * logged and, when why is given, written there (at most why_n bytes) */
static inline hipError_t weights_pin(void* p, size_t n, unsigned flags, char* why = nullptr, size_t why_n = 0) {
    const bool lock = weights_mlock_on();
    if (lock && mlock(p, n) != 0) {
        const int err = errno;
        char msg[256];
        snprintf(msg, sizeof msg, "the weights' registration failed: not enough memory to keep %.2f GB resident (mlock: %s)",
                 (double)n / 1e9, strerror(err));
        fprintf(stderr, "weights: %s\n", msg);
        if (why && why_n) snprintf(why, why_n, "%s", msg);
        weights_unlock(p, n);  /* (what it locked before it failed, or weights_lock_ahead did) */
        return hipErrorOutOfMemory;
    }
    const hipError_t e = hipHostRegister(p, n, flags);
    if (e != hipSuccess) {
        char msg[256];
        snprintf(msg, sizeof msg, "the weights' registration (hipHostRegister of %.2f GB) failed: %s (hipError_t %d)", (double)n / 1e9,
                 hipGetErrorString(e), (int)e);
        fprintf(stderr, "weights: %s\n", msg);
        if (why && why_n) snprintf(why, why_n, "%s", msg);
        weights_unlock(p, n);
    }
    return e;
}

/* releases what weights_pin locked and registered (n: the same size) */
static inline void weights_unpin(void* p, size_t n) {
    const hipError_t e = hipHostUnregister(p);
    if (e != hipSuccess)
        fprintf(stderr, "weights: hipHostUnregister(%p) failed: %s (hipError_t %d)\n", p, hipGetErrorString(e), (int)e);
    weights_unlock(p, n);
}

#endif
