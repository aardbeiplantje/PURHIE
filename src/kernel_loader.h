// kernel_loader.h -- loads the engine's GPU code objects by file name ("matvec_q.co", ...).
//
// By default from the copies embedded in the library (kernels_embed.S), so a host program needs no kernel files
// and no particular working directory. INFERENCE_KERNEL_DIR=<dir> loads <dir>/<name> instead (kernel
// development without relinking). A name that is not embedded is loaded from the working directory.

#ifndef KERNEL_LOADER_H
#define KERNEL_LOADER_H

#include <hip/hip_runtime.h>

#ifdef __cplusplus
extern "C" {
#endif

hipError_t kernel_module_load(hipModule_t* module, const char* name);

// A kernel file built in parts (the Makefile's KPARTS: attention.hip and matvec_q.hip are compiled side by side as
// NAME.p0.co, NAME.p1.co, ...; each part holds some of the kernels) or whole (NAME.co, as before). kernel_set_load
// loads NAME.co when there is one (in INFERENCE_KERNEL_DIR: when it is newer than its parts), else every part;
// kernel_set_function finds a kernel in any of them (hipErrorNotFound: in none).
#define KERNEL_SET_MAX 16
typedef struct {
    hipModule_t mod[KERNEL_SET_MAX];
    int n;
} kernel_set_t;
hipError_t kernel_set_load(kernel_set_t* set, const char* name);
hipError_t kernel_set_function(hipFunction_t* f, const kernel_set_t* set, const char* kernel);
void kernel_set_unload(kernel_set_t* set);

#ifdef __cplusplus
}
#endif

#endif // KERNEL_LOADER_H
