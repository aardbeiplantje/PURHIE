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

#endif /* HIP_NOTE_H */
