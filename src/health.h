// health.h -- the health sampler: the machine's temperatures, power, load and memory five times a second, kept in
// memory (the last 10 minutes) and on disk (see /data/health/contract.md for the fields and the JSON). CPU only: no HIP here.
//
// The C API (inference_health_*) in inference.h wraps the functions below. The rest is for the tests (tests/health_verify.cpp).

#ifndef HEALTH_H
#define HEALTH_H

#include <stddef.h>
#include <stdint.h>

#include <string>
#include <vector>

namespace health {

// The fields, in the contract's order. Numeric ones first; the activity text follows them everywhere.
enum Field {
    F_T, F_CPU_C, F_GPU_C, F_SOC_C, F_POWER_W, F_GPU_W, F_CORES_W, F_GPU_BUSY, F_GPU_MHZ, F_MEM_MHZ, F_CPU_BUSY,
    F_MEM_AVAIL, F_MEM_TOTAL, F_GTT_USED, F_THROTTLE, F_SSD_C, F_READ_MS,
    F_COUNT
};
extern const char *const kFieldName[F_COUNT];  // "t", "cpu_c", ..., "read_ms"
const int kActivityMax = 120;                  // bytes of the activity text

// One sample: the F_COUNT numbers (NaN = not readable) and the activity at the time.
struct Sample {
    double v[F_COUNT];
    char act[kActivityMax + 1];
};

// A sample (mn = mx = v) or a 10 s rollup (mean, min, max per field; throttle is an OR, kept in mean).
struct Rec {
    double t;
    double mean[F_COUNT], mn[F_COUNT], mx[F_COUNT];
    char act[kActivityMax + 1];
};

// The GPU's gpu_metrics table (format 3, content 0, size 264), decoded. ok false: another version or size.
struct GpuDecoded {
    double soc_c, power_w, gpu_w, cores_w, gpu_busy, gpu_mhz, mem_mhz;  // NaN where the table has none
    uint32_t thr[7];                                                    // prochot, spl, fppt, sppt, thm_core, thm_gfx, thm_soc
};
bool decode_gpu_metrics(const unsigned char *b, size_t n, GpuDecoded *out);

// The throttle bits of the counters that grew: bit i for counter i (1, 2, 4, ... 64). prev NULL: nothing grew.
// A counter at 0xffffffff is not there and gives no bit.
uint32_t throttle_grew(const uint32_t *prev, const uint32_t *cur);

// Start / stop / activity, as the C API. start: 0 when started (even when the directory cannot be used: then
// saving is false and the reason is in saving_note); -1 with err set when it cannot start at all.
int start(const char *dir, std::string *err);
void stop();
void activity(const char *text);

// The JSON of the C API.
std::string now_json();
std::string crashes_json();
std::string history_json(double since, double until, double step, int max_rows);

// History as numbers (the JSON is built from it). models: the runs of an activity, newest last.
struct Model {
    double from, to;
    std::string activity;
};
struct History {
    int step;                                // 0: raw samples; else the bucket width used (seconds)
    bool bucketed;
    std::vector<std::vector<double>> rows, mins, maxs;  // numeric fields (F_COUNT each); empty buckets are left out
    std::vector<std::string> acts;           // the activity of each row
    std::vector<Model> models;
};
bool history(double since, double until, double step, int max_rows, History *out);

// Tests: a delay in the writer per sample (ms), to show that the sampler does not wait for the disk.
void set_debug_writer_delay_ms(int ms);

// Tests: the sysfs and procfs roots this process uses (INFERENCE_HEALTH_SYS, INFERENCE_HEALTH_PROC; defaults /sys, /proc).
const char *sys_root();
const char *proc_root();

}  // namespace health

#endif  // HEALTH_H
