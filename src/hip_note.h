/* A HIP call whose failure cannot be returned (teardown, unregistration, a sync that a caller cannot act on): the error is logged with
 * its call, file and line and the HIP error text, not dropped. Use HIP_NOTE(call); for a call whose failure the caller acts on, check
 * the result (HIP_CHECK in the files that have it, or sddev's check). */
#ifndef HIP_NOTE_H
#define HIP_NOTE_H

#include <hip/hip_runtime.h>

#include <cstdio>

#define HIP_NOTE(call)                                                                                           \
    do {                                                                                                         \
        const hipError_t hip_note_e_ = (call);                                                                   \
        if (hip_note_e_ != hipSuccess)                                                                           \
            fprintf(stderr, "hip: %s failed at %s:%d: %s (hipError_t %d)\n", #call, __FILE__, __LINE__,         \
                    hipGetErrorString(hip_note_e_), (int)hip_note_e_);                                           \
    } while (0)

/* HIP_NOTE_V(call): the same report, but the call's result is returned: for `if (HIP_NOTE_V(hipX(...)) != hipSuccess) return ...;`
 * and `return HIP_NOTE_V(hipX(...));`, where the failure is logged once here and the code goes on to the caller as before. */
static inline hipError_t hip_note_result(hipError_t e, const char* call, const char* file, int line) {
    if (e != hipSuccess)
        fprintf(stderr, "hip: %s failed at %s:%d: %s (hipError_t %d)\n", call, file, line, hipGetErrorString(e), (int)e);
    return e;
}
#define HIP_NOTE_V(call) hip_note_result((call), #call, __FILE__, __LINE__)

#endif /* HIP_NOTE_H */
