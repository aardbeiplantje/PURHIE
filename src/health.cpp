// health.cpp -- the health sampler (see health.h; the fields, files and JSON: ARCHITECTURE.md, the health section).
//
// Three threads per started sampler:
//   sampler  every 200 ms (absolute deadlines): reads the CPU, memory and /proc figures (never a device), takes the
//            latest GPU figures from the device reader, pushes the sample into the ring (memory, 10 minutes) and into
//            the queue for the writer. It never waits for the disk and never waits for the device.
//   device   every 200 ms: reads the GPU (gpu_metrics, hwmon, gtt) and, every 10 s, the SSD temperatures, and publishes
//            them as one snapshot. A GPU read that hangs holds only this thread: the sampler sees the snapshot grow old
//            (more than 1 s) and writes the GPU fields as null, while the CPU values keep coming. That is why the GPU
//            reads cannot run on the sampler thread.
//   writer   takes the queue, writes the sample lines (fdatasync while the GPU is busy at 10% or more, or an activity
//            is set; else about once a second), accumulates the 10 s rollups and writes them, and retries the directory
//            each minute when it is not usable.
// The writer's queue is bounded (3000 samples); overflow is counted and logged, the sampler drops the sample.
//
// Every OS call is checked and logged with strerror (a repeated failure at most once a minute, per call and path).
// Nothing here exits or aborts: the C API catches exceptions and returns errors.

#include "health.h"

#include "inference.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace health {

const char *const kFieldName[F_COUNT] = {
    "t",        "cpu_c",   "gpu_c",    "soc_c",     "power_w",  "gpu_w",   "cores_w", "gpu_busy", "gpu_mhz",
    "mem_mhz",  "cpu_busy", "mem_avail", "mem_total", "gtt_used", "throttle", "ssd_c",  "read_ms",
};

namespace {

const int kRingMax = 3000;             // 10 minutes at 5 Hz
const int kQueueMax = 3000;
const int64_t kPeriodNs = 200000000;   // 5 Hz
const double kGpuStaleSec = 1.0;       // a GPU snapshot older than this is not used (its read hangs)
const double kRetrySec = 60.0;         // a directory that is not usable is tried again this often
const double kSsdEverySec = 10.0;
const int kKeepSampleDays = 7;         // today and six days before
const int kKeepRollupDays = 90;
const double kCrashSpanSec = 10.0;     // the last part of a crashed run that is kept
const int kCrashFiles = 50;

const char *const kFmt[F_COUNT] = {"%.3f", "%.1f", "%.1f", "%.1f", "%.2f", "%.2f", "%.2f", "%.1f", "%.0f",
                                   "%.0f", "%.1f", "%.0f", "%.0f", "%.0f", "%.0f", "%.1f", "%.2f"};

// ---------------------------------------------------------------- logging, time, errors

std::mutex g_log_mx;
std::map<std::string, double> g_log_last;  // key -> monotonic seconds of its last report

double mono_sec() {
    timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int64_t mono_ns() {
    timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

double wall_now() {
    timespec ts;
    if (clock_gettime(CLOCK_REALTIME, &ts) != 0) return 0;
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

std::string errstr(int e) {
    char b[256];
    const char *r = strerror_r(e, b, sizeof b);
    return r ? std::string(r) : std::string("unknown error");
}

void logline(const std::string &msg) { fprintf(stderr, "health: %s\n", msg.c_str()); }

// An OS call failed: log it with its strerror, at most once a minute for the same call and path.
void log_os(const char *what, const std::string &path, int err) {
    std::string key = std::string(what) + " " + path;
    double now = mono_sec();
    {
        std::lock_guard<std::mutex> lk(g_log_mx);
        auto it = g_log_last.find(key);
        if (it != g_log_last.end() && now - it->second < 60.0) return;
        g_log_last[key] = now;
    }
    fprintf(stderr, "health: %s %s: %s\n", what, path.c_str(), errstr(err).c_str());
}

void sleep_sec(double s) {
    timespec ts;
    ts.tv_sec = (time_t)s;
    ts.tv_nsec = (long)((s - (double)ts.tv_sec) * 1e9);
    if (nanosleep(&ts, nullptr) != 0 && errno != EINTR) log_os("nanosleep", "", errno);
}

// Sleeps to an absolute monotonic deadline (TIMER_ABSTIME), so the rounds do not drift.
void sleep_until_ns(int64_t when) {
    timespec ts;
    ts.tv_sec = when / 1000000000LL;
    ts.tv_nsec = when % 1000000000LL;
    int rc;
    do {
        rc = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr);
    } while (rc == EINTR);
    if (rc != 0) {
        log_os("clock_nanosleep", "", rc);
        sleep_sec(0.2);
    }
}

// Local calendar date of t (Unix seconds).
void ymd_of(double t, int *y, int *m, int *d) {
    time_t s = (time_t)floor(t);
    struct tm tm;
    memset(&tm, 0, sizeof tm);
    if (!localtime_r(&s, &tm)) {
        log_os("localtime_r", "", errno ? errno : EINVAL);
        *y = 1970;
        *m = 1;
        *d = 1;
        return;
    }
    *y = tm.tm_year + 1900;
    *m = tm.tm_mon + 1;
    *d = tm.tm_mday;
}

int ymd_int(double t) {
    int y, m, d;
    ymd_of(t, &y, &m, &d);
    return y * 10000 + m * 100 + d;
}

int ym_int(double t) {
    int y, m, d;
    ymd_of(t, &y, &m, &d);
    return y * 100 + m;
}

// Days since 1970-01-01 of a civil date (proleptic Gregorian).
long long days_from_civil(long long y, unsigned m, unsigned d) {
    y -= m <= 2;
    const long long era = (y >= 0 ? y : y - 399) / 400;
    const unsigned yoe = (unsigned)(y - era * 400);
    const unsigned doy = (153 * (m > 2 ? m - 3 : m + 9) + 2) / 5 + d - 1;
    const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + (long long)doe - 719468;
}

// ---------------------------------------------------------------- file helpers

bool close_checked(int fd, const std::string &path) {
    if (close(fd) != 0) {
        log_os("close", path, errno);
        return false;
    }
    return true;
}

bool fdatasync_checked(int fd, const std::string &path, int *err) {
    if (fdatasync(fd) != 0) {
        *err = errno;
        log_os("fdatasync", path, errno);
        return false;
    }
    return true;
}

bool write_all(int fd, const std::string &data, int *err) {
    const char *p = data.data();
    size_t n = data.size();
    while (n > 0) {
        ssize_t w = write(fd, p, n);
        if (w < 0) {
            if (errno == EINTR) continue;
            *err = errno;
            return false;
        }
        p += w;
        n -= (size_t)w;
    }
    return true;
}

bool read_file(const std::string &path, std::string *out, int *err) {
    out->clear();
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        *err = errno;
        return false;
    }
    char buf[65536];
    for (;;) {
        ssize_t n = read(fd, buf, sizeof buf);
        if (n < 0) {
            if (errno == EINTR) continue;
            *err = errno;
            log_os("read", path, errno);
            close_checked(fd, path);
            return false;
        }
        if (n == 0) break;
        out->append(buf, (size_t)n);
    }
    close_checked(fd, path);
    return true;
}

// Calls fn for each complete line of the file, in order. A last line without its newline (torn) is not given.
// from > 0: the lines are in the order of their time (the first number); starts near the first one of `from`, found by halving.
off_t line_offset(int fd, const std::string &path, double from) {
    struct stat st;
    if (fstat(fd, &st) != 0) {
        log_os("fstat", path, errno);
        return 0;
    }
    off_t lo = 0, hi = st.st_size;  // a line at or before lo is earlier than from
    char b[4097];
    while (hi - lo > 65536) {
        off_t mid = lo + (hi - lo) / 2;
        ssize_t n = pread(fd, b, sizeof b - 1, mid);
        if (n < 0) {
            log_os("pread", path, errno);
            return 0;
        }
        b[n] = 0;
        double t = NAN;
        off_t at = mid;
        for (char *p = strchr(b, '\n'); p; p = strchr(p + 1, '\n')) {  // the first whole sample line after mid
            char *e = nullptr;
            double v = strtod(p + 1, &e);
            if (e == p + 1 || *e != '\t') continue;
            t = v;
            at = mid + (p + 1 - b);
            break;
        }
        if (isnan(t) || t >= from) hi = mid;
        else lo = at;
    }
    return lo;
}

template <class Fn>
bool each_line(const std::string &path, Fn fn, double from = 0) {
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        if (errno != ENOENT) log_os("open", path, errno);
        return false;
    }
    if (from > 0) {
        off_t at = line_offset(fd, path, from);
        if (at > 0 && lseek(fd, at, SEEK_SET) < 0) log_os("lseek", path, errno);
    }
    std::string carry;
    char buf[65536];
    for (;;) {
        ssize_t n = read(fd, buf, sizeof buf);
        if (n < 0) {
            if (errno == EINTR) continue;
            log_os("read", path, errno);
            break;
        }
        if (n == 0) break;
        carry.append(buf, (size_t)n);
        size_t p = 0, q;
        while ((q = carry.find('\n', p)) != std::string::npos) {
            fn(carry.substr(p, q - p));
            p = q + 1;
        }
        carry.erase(0, p);
    }
    close_checked(fd, path);
    return true;
}

void split_tabs(const std::string &line, std::vector<std::string> *out) {
    out->clear();
    size_t p = 0;
    for (;;) {
        size_t q = line.find('\t', p);
        if (q == std::string::npos) {
            out->push_back(line.substr(p));
            break;
        }
        out->push_back(line.substr(p, q - p));
        p = q + 1;
    }
}

// A number of a file (a "-" is NaN). False when the text is not a number.
bool parse_num(const std::string &s, double *v) {
    if (s == "-") {
        *v = NAN;
        return true;
    }
    if (s.empty()) return false;
    char *e = nullptr;
    *v = strtod(s.c_str(), &e);
    return e && *e == '\0';
}

// A sample line (the contract's order, the activity last). False for an event or a damaged line.
bool parse_sample_line(const std::string &line, Rec *r) {
    if (line.empty() || line[0] == '#') return false;
    std::vector<std::string> tok;
    split_tabs(line, &tok);
    if ((int)tok.size() != F_COUNT + 1) return false;
    for (int i = 0; i < F_COUNT; i++) {
        double v;
        if (!parse_num(tok[i], &v)) return false;
        r->mean[i] = r->mn[i] = r->mx[i] = v;
    }
    if (!isfinite(r->mean[F_T])) return false;
    r->t = r->mean[F_T];
    memset(r->act, 0, sizeof r->act);
    strncpy(r->act, tok[F_COUNT].c_str(), kActivityMax);
    return true;
}

// A rollup line: t, then mean, min, max per field (throttle: one OR column), then the activity.
const int kRollFields = 1 + (F_COUNT - 2) * 3 + 1 + 1;  // 48

bool parse_rollup_line(const std::string &line, Rec *r) {
    if (line.empty() || line[0] == '#') return false;
    std::vector<std::string> tok;
    split_tabs(line, &tok);
    if ((int)tok.size() != kRollFields) return false;
    double v;
    if (!parse_num(tok[0], &v) || !isfinite(v)) return false;
    r->t = v;
    r->mean[F_T] = r->mn[F_T] = r->mx[F_T] = v;
    int k = 1;
    for (int i = 1; i < F_COUNT; i++) {
        if (i == F_THROTTLE) {
            if (!parse_num(tok[k++], &v)) return false;
            r->mean[i] = r->mn[i] = r->mx[i] = v;
            continue;
        }
        if (!parse_num(tok[k], &r->mean[i]) || !parse_num(tok[k + 1], &r->mn[i]) || !parse_num(tok[k + 2], &r->mx[i]))
            return false;
        k += 3;
    }
    memset(r->act, 0, sizeof r->act);
    strncpy(r->act, tok[k].c_str(), kActivityMax);
    return true;
}

std::string num_text(int field, double v) {
    if (isnan(v)) return "-";
    char b[64];
    snprintf(b, sizeof b, kFmt[field], v);
    return b;
}

std::string sample_line(const double *v, const char *act) {
    std::string s;
    for (int i = 0; i < F_COUNT; i++) {
        s += num_text(i, v[i]);
        s += '\t';
    }
    s += act;
    s += '\n';
    return s;
}

// The rollup line of a bucket: the mean, min and max of each field, the throttle OR, the activity.
std::string rollup_line(const Rec &r) {
    std::string s = num_text(F_T, r.t);
    for (int i = 1; i < F_COUNT; i++) {
        if (i == F_THROTTLE) {
            s += '\t';
            s += num_text(i, r.mean[i]);
            continue;
        }
        s += '\t' + num_text(i, r.mean[i]) + '\t' + num_text(i, r.mn[i]) + '\t' + num_text(i, r.mx[i]);
    }
    s += '\t';
    s += r.act;
    s += '\n';
    return s;
}

std::string rollup_header() {
    return "# rollup: 10 s buckets (start time, then mean min max per field, throttle OR, the last activity)\n";
}

// ---------------------------------------------------------------- JSON

std::string json_str(const std::string &s) {
    std::string o = "\"";
    for (unsigned char ch : s) {
        if (ch == '"' || ch == '\\') {
            o += '\\';
            o += (char)ch;
        } else if (ch < 0x20) {
            char b[8];
            snprintf(b, sizeof b, "\\u%04x", ch);
            o += b;
        } else {
            o += (char)ch;
        }
    }
    return o + "\"";
}

std::string json_num(int field, double v) {
    if (!isfinite(v)) return "null";
    char b[64];
    if (field == F_T) snprintf(b, sizeof b, "%.3f", v);
    else snprintf(b, sizeof b, "%.10g", v);
    return b;
}

std::string json_row(const double *v, const std::string &act) {
    std::string s = "[";
    for (int i = 0; i < F_COUNT; i++) {
        if (i) s += ',';
        s += json_num(i, v[i]);
    }
    return s + ',' + json_str(act) + ']';
}

std::string json_rows(const std::vector<std::vector<double>> &rows, const std::vector<std::string> &acts) {
    std::string s = "[";
    for (size_t i = 0; i < rows.size(); i++) {
        if (i) s += ',';
        s += json_row(rows[i].data(), i < acts.size() ? acts[i] : std::string());
    }
    return s + "]";
}

std::string json_fields() {
    std::string s = "[";
    for (int i = 0; i < F_COUNT; i++) s += json_str(kFieldName[i]) + ",";
    return s + "\"activity\"]";
}

// ---------------------------------------------------------------- records and aggregation

Rec rec_of(const Sample &s) {
    Rec r;
    r.t = s.v[F_T];
    for (int i = 0; i < F_COUNT; i++) r.mean[i] = r.mn[i] = r.mx[i] = s.v[i];
    memcpy(r.act, s.act, sizeof r.act);
    return r;
}

// Accumulates records into one bucket: the mean of the means (unweighted for rollups), the min of the mins, the
// max of the maxes, the OR of the throttle, and the last activity.
struct Agg {
    bool open = false;
    double t0 = 0;
    long cnt[F_COUNT];
    double sum[F_COUNT], mn[F_COUNT], mx[F_COUNT];
    bool thr_any = false;
    uint32_t thr = 0;
    char act[kActivityMax + 1];

    void reset(double t) {
        open = true;
        t0 = t;
        for (int i = 0; i < F_COUNT; i++) {
            cnt[i] = 0;
            sum[i] = 0;
            mn[i] = INFINITY;
            mx[i] = -INFINITY;
        }
        thr_any = false;
        thr = 0;
        act[0] = 0;
    }
    void add(const Rec &r) {
        for (int i = 1; i < F_COUNT; i++) {
            if (i == F_THROTTLE) {
                if (!isnan(r.mean[i])) {
                    thr |= (uint32_t)r.mean[i];
                    thr_any = true;
                }
                continue;
            }
            if (isnan(r.mean[i])) continue;
            cnt[i]++;
            sum[i] += r.mean[i];
            mn[i] = std::min(mn[i], r.mn[i]);
            mx[i] = std::max(mx[i], r.mx[i]);
        }
        memcpy(act, r.act, sizeof act);
    }
    void result(Rec *o) const {
        o->t = t0;
        o->mean[F_T] = o->mn[F_T] = o->mx[F_T] = t0;
        for (int i = 1; i < F_COUNT; i++) {
            if (i == F_THROTTLE) {
                double v = thr_any ? (double)thr : NAN;
                o->mean[i] = o->mn[i] = o->mx[i] = v;
            } else if (cnt[i]) {
                o->mean[i] = sum[i] / cnt[i];
                o->mn[i] = mn[i];
                o->mx[i] = mx[i];
            } else {
                o->mean[i] = o->mn[i] = o->mx[i] = NAN;
            }
        }
        memcpy(o->act, act, sizeof o->act);
    }
};

// What ran, without its phase and step ("M decode", "M job step 7/28" -> "M", "M job"): else each step were a run of its own.
std::string run_name(const char *act) {
    std::string out, s = act;
    size_t p = 0;
    for (;;) {
        size_t q = s.find(" + ", p);
        std::string x = s.substr(p, q == std::string::npos ? std::string::npos : q - p);
        size_t k = x.find(" step ");
        if (k != std::string::npos) x.erase(k);
        for (const char *e : {" prefill", " decode"}) {
            size_t n = strlen(e);
            if (x.size() > n && x.compare(x.size() - n, n, e) == 0) x.erase(x.size() - n);
        }
        out += (out.empty() ? "" : " + ") + x;
        if (q == std::string::npos) return out;
        p = q + 3;
    }
}

// The runs of one activity (records in a row with the same run_name, none more than 30 s after the last); the newest 500.
struct ModelTrack {
    std::vector<Model> list;
    bool open = false;
    Model cur;
    void close() {
        if (open) list.push_back(cur);
        open = false;
    }
    void feed(const Rec &r) {
        if (r.act[0]) {
            std::string name = run_name(r.act);
            if (open && cur.activity == name && r.t - cur.to <= 30.0) {
                cur.to = r.t;
            } else {
                close();
                cur = Model{r.t, r.t, name};
                open = true;
            }
        } else {
            close();
        }
    }
    void finish() {
        close();
        if (list.size() > 500) list.erase(list.begin(), list.begin() + (list.size() - 500));
    }
};

// ---------------------------------------------------------------- readers (one file, kept open, read at 0)

class Reader {
public:
    void set(const std::string &path) { path_ = path; }
    ~Reader() {
        if (fd_ >= 0) close_checked(fd_, path_);
    }
    // The file's content from its start (at most cap bytes); -1 when it cannot be read now.
    long read(char *buf, size_t cap) {
        if (path_.empty()) return -1;
        double now = mono_sec();
        if (fd_ < 0) {
            if (now < retry_at_) return -1;
            fd_ = open(path_.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd_ < 0) {
                log_os("open", path_, errno);
                retry_at_ = now + 5.0;
                return -1;
            }
        }
        ssize_t n = pread(fd_, buf, cap - 1, 0);
        if (n < 0) {
            log_os("pread", path_, errno);
            close_checked(fd_, path_);
            fd_ = -1;
            retry_at_ = now + 1.0;
            return -1;
        }
        buf[n] = 0;
        return (long)n;
    }

private:
    std::string path_;
    int fd_ = -1;
    double retry_at_ = 0;
};

bool parse_ll(const char *s, long long *v) {
    char *e = nullptr;
    while (*s == ' ' || *s == '\n') s++;
    *v = strtoll(s, &e, 10);
    return e && e != s;
}

bool parse_ull(const char *s, unsigned long long *v, const char **end) {
    char *e = nullptr;
    *v = strtoull(s, &e, 10);
    if (!e || e == s) return false;
    *end = e;
    return true;
}

// The first line "cpu  user nice system idle iowait irq softirq steal": total and idle jiffies.
bool parse_stat(const char *buf, unsigned long long *total, unsigned long long *idle) {
    if (strncmp(buf, "cpu ", 4) != 0) return false;
    const char *p = buf + 4;
    unsigned long long f[8];
    for (int i = 0; i < 8; i++) {
        const char *e;
        if (!parse_ull(p, &f[i], &e)) return false;
        p = e;
    }
    *total = 0;
    for (int i = 0; i < 8; i++) *total += f[i];
    *idle = f[3] + f[4];
    return true;
}

// MemTotal and MemAvailable of /proc/meminfo, in bytes.
bool parse_meminfo(const char *buf, double *total, double *avail) {
    bool t = false, a = false;
    const char *p = buf;
    while (p && *p) {
        const char *eol = strchr(p, '\n');
        std::string line = eol ? std::string(p, eol - p) : std::string(p);
        unsigned long long kb;
        const char *e;
        if (line.compare(0, 9, "MemTotal:") == 0 && parse_ull(line.c_str() + 9, &kb, &e)) {
            *total = kb * 1024.0;
            t = true;
        } else if (line.compare(0, 13, "MemAvailable:") == 0 && parse_ull(line.c_str() + 13, &kb, &e)) {
            *avail = kb * 1024.0;
            a = true;
        }
        p = eol ? eol + 1 : nullptr;
    }
    return t && a;
}

// ---------------------------------------------------------------- the state of one started sampler

struct GpuSnap {
    unsigned long long seq = 0;
    double done = 0;        // monotonic seconds when the snapshot's reads were complete
    double read_ms = NAN;
    bool thr = false;       // the throttle counters are there (gpu_metrics v3.0)
    double gpu_c = NAN, soc_c = NAN, power_w = NAN, gpu_w = NAN, cores_w = NAN, gpu_busy = NAN, gpu_mhz = NAN,
           mem_mhz = NAN, gtt_used = NAN;
    uint32_t ctr[7] = {0, 0, 0, 0, 0, 0, 0};
};

struct Writer {
    bool saving = false;       // writer-owned copy of the state (the API reads Core::sv_*)
    int lock_fd = -1;
    int samp_fd = -1;
    int samp_day = 0;          // YYYYMMDD of samp_fd
    int roll_fd = -1;
    int roll_ym = 0;           // YYYYMM of roll_fd
    bool dirty = false;        // written since the last fdatasync
    double last_sync = 0;
    double retry_at = 0;
    int prune_day = 0;         // the day of the last retention run
    Agg agg;                   // the rollup bucket being filled
    long long agg_key = 0;     // its index (start / 10 s)
};

struct Core {
    std::string dir, sys, proc, boot;
    double since = 0;

    // sampler thread
    Reader cpu_temp, proc_stat, meminfo;
    // device thread
    Reader gpu_metrics, gpu_temp, gpu_power, gpu_freq, gpu_busy, gtt;
    std::vector<std::unique_ptr<Reader>> nvme;

    std::mutex snap_mx;     // the snapshots below
    GpuSnap gpu;
    double ssd_c = NAN;

    std::mutex ring_mx;     // the ring of the last 10 minutes
    std::vector<Sample> ring;
    size_t ring_next = 0, ring_n = 0;

    std::mutex q_mx;        // sampler -> writer
    std::condition_variable q_cv;
    std::deque<Sample> q;
    bool stop_req = false;  // under q_mx: the writer drains and stops
    unsigned long long dropped = 0;
    double last_drop_log = -1e9;

    std::atomic<bool> sampler_stop{false}, dev_stop{false}, dev_done{false};

    std::mutex sv_mx;       // what the API reports
    bool sv_saving = false;
    std::string sv_note = "not started";

    Writer w;               // the writer thread's (and start's, before the threads)

    std::thread t_sampler, t_device, t_writer;
};

std::mutex g_api_mx;                 // g_core and its start and stop
std::shared_ptr<Core> g_core;
std::mutex g_act_mx;                 // the activity: set at any time, before a start too
char g_act[kActivityMax + 1] = "";
std::atomic<int> g_debug_delay_ms{0};

std::shared_ptr<Core> get_core() {
    std::lock_guard<std::mutex> lk(g_api_mx);
    return g_core;
}

void set_saving(Core &c, bool on, const std::string &note) {
    bool changed;
    {
        std::lock_guard<std::mutex> lk(c.sv_mx);
        changed = (on != c.sv_saving) || (note != c.sv_note);
        c.sv_saving = on;
        c.sv_note = note;
    }
    c.w.saving = on;
    if (changed) {
        if (on) logline("saving to " + c.dir);
        else logline("not saving: " + note);
    }
}

// ---------------------------------------------------------------- the directory: names, retention, crash check

bool is_digits(const char *s, size_t n) {
    if (n == 0) return false;
    for (size_t i = 0; i < n; i++)
        if (s[i] < '0' || s[i] > '9') return false;
    return true;
}

// samples-YYYYMMDD.tsv -> YYYYMMDD
bool samples_name(const char *name, int *ymd) {
    size_t n = strlen(name);
    if (n != 20 || strncmp(name, "samples-", 8) != 0 || strcmp(name + 16, ".tsv") != 0) return false;
    if (!is_digits(name + 8, 8)) return false;
    *ymd = atoi(std::string(name + 8, 8).c_str());
    return true;
}

// rollup-YYYYMM.tsv -> YYYYMM
bool rollup_name(const char *name, int *ym) {
    size_t n = strlen(name);
    if (n != 17 || strncmp(name, "rollup-", 7) != 0 || strcmp(name + 13, ".tsv") != 0) return false;
    if (!is_digits(name + 7, 6)) return false;
    *ym = atoi(std::string(name + 7, 6).c_str());
    return true;
}

// crash-<t>.tsv or crash-<t>-<n>.tsv
bool crash_name(const char *name) {
    size_t n = strlen(name);
    if (n < 11 || strncmp(name, "crash-", 6) != 0 || strcmp(name + n - 4, ".tsv") != 0) return false;
    std::string mid(name + 6, n - 10);
    size_t dash = mid.find('-');
    std::string a = dash == std::string::npos ? mid : mid.substr(0, dash);
    if (!is_digits(a.data(), a.size())) return false;
    if (dash != std::string::npos && !is_digits(mid.data() + dash + 1, mid.size() - dash - 1)) return false;
    return true;
}

std::vector<std::string> list_dir(const std::string &dir) {
    std::vector<std::string> names;
    DIR *d = opendir(dir.c_str());
    if (!d) {
        log_os("opendir", dir, errno);
        return names;
    }
    errno = 0;
    while (dirent *e = readdir(d)) names.push_back(e->d_name);
    if (errno) log_os("readdir", dir, errno);
    if (closedir(d) != 0) log_os("closedir", dir, errno);
    return names;
}

// Keeps the samples of the last 7 days and the rollups of the last 90 (a month's file is kept while its last day is
// within that). Deletes only files whose whole name matches; nothing else in the directory is touched.
void prune(Core &c, double now) {
    int y, m, d;
    ymd_of(now, &y, &m, &d);
    long long today = days_from_civil(y, m, d);
    for (const std::string &name : list_dir(c.dir)) {
        int v;
        std::string path = c.dir + "/" + name;
        if (samples_name(name.c_str(), &v)) {
            long long day = days_from_civil(v / 10000, (v / 100) % 100, v % 100);
            if (day < today - (kKeepSampleDays - 1)) {
                if (unlink(path.c_str()) != 0) log_os("unlink", path, errno);
                else logline("deleted " + path + " (older than " + std::to_string(kKeepSampleDays) + " days)");
            }
        } else if (rollup_name(name.c_str(), &v)) {
            int ny = v / 100, nm = v % 100 + 1;
            if (nm == 13) {
                ny++;
                nm = 1;
            }
            long long last = days_from_civil(ny, (unsigned)nm, 1) - 1;
            if (last < today - kKeepRollupDays) {
                if (unlink(path.c_str()) != 0) log_os("unlink", path, errno);
                else logline("deleted " + path + " (older than " + std::to_string(kKeepRollupDays) + " days)");
            }
        }
    }
}

// The newest samples file of the directory: a run that wrote no "# stop" (after its last "# boot") crashed. The last
// 10 s of its complete lines go to crash-<t>.tsv, with a header line.
void crash_check(Core &c, double now) {
    std::string newest;
    for (const std::string &name : list_dir(c.dir)) {
        int v;
        if (samples_name(name.c_str(), &v) && name > newest) newest = name;
    }
    if (newest.empty()) return;
    // a day's file has up to 432,000 lines: read once, only its last lines kept (10 s at 5 Hz, and some to spare)
    std::string path = c.dir + "/" + newest, last_event, prev_boot;
    std::deque<std::string> tail;
    each_line(path, [&](const std::string &l) {
        if (l.empty()) return;
        if (l[0] != '#') {
            tail.push_back(l);
            if (tail.size() > 100) tail.pop_front();
            return;
        }
        last_event = l;
        if (l.compare(0, 7, "# boot ") == 0) {
            size_t sp = l.find(' ', 7);
            prev_boot = l.substr(7, sp == std::string::npos ? std::string::npos : sp - 7);
            tail.clear();  // (a new run: the lines before it are another's)
        }
    });
    std::vector<std::string> lines;
    std::vector<Rec> recs;
    for (const std::string &l : tail) {
        Rec r;
        if (!parse_sample_line(l, &r)) continue;
        lines.push_back(l);
        recs.push_back(r);
    }
    if (last_event.compare(0, 6, "# stop") == 0) return;  // a clean stop
    if (last_event.empty() && lines.empty()) return;

    std::string kind = (prev_boot == c.boot) ? "server" : "machine";
    bool has_last = !lines.empty();
    double last_t = has_last ? recs.back().t : NAN;
    std::string body;
    if (has_last) {
        for (size_t i = 0; i < lines.size(); i++)
            if (recs[i].t >= last_t - kCrashSpanSec) body += lines[i] + "\n";
    }
    std::string head = "# kind " + kind + " boot " + (prev_boot.empty() ? std::string("unknown") : prev_boot) + " last " +
                       (has_last ? num_text(F_T, last_t) : std::string("-")) + " started " + num_text(F_T, now) + "\n";

    // the file: crash-<started>.tsv, or -2, -3 ... when a crash was already recorded that second
    std::string cpath;
    int fd = -1;
    for (int k = 1; k < 10 && fd < 0; k++) {
        std::string base = "crash-" + std::to_string((long long)floor(now));
        cpath = c.dir + "/" + base + (k == 1 ? "" : "-" + std::to_string(k)) + ".tsv";
        fd = open(cpath.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
        if (fd < 0 && errno != EEXIST) {
            log_os("open", cpath, errno);
            return;
        }
    }
    if (fd < 0) return;
    int we = 0;
    if (!write_all(fd, head + body, &we) || fdatasync(fd) != 0) {
        log_os("write", cpath, we ? we : errno);
    }
    close_checked(fd, cpath);

    std::string act = has_last ? recs.back().act : std::string();
    std::string last_line = has_last ? lines.back() : std::string("(no sample)");
    logline("crash: kind " + kind + " (boot " + (prev_boot.empty() ? std::string("unknown") : prev_boot) +
            "), last sample " + (has_last ? num_text(F_T, last_t) : std::string("-")) + ", activity \"" + act +
            "\": " + last_line + " -> " + cpath);
}

// ---------------------------------------------------------------- the writer (its thread, and start before it)

// Opens today's samples file (or the one of t's day), with its torn last line ended, and writes the boot line: each file says whose
// lines follow, also the one that a new day starts.
bool w_open_samples(Core &c, double t) {
    Writer &w = c.w;
    int day = ymd_int(t);
    if (w.samp_fd >= 0 && w.samp_day == day) return true;
    if (w.samp_fd >= 0) {
        close_checked(w.samp_fd, c.dir);
        w.samp_fd = -1;
    }
    std::string path = c.dir + "/samples-" + std::to_string(day) + ".tsv";
    int fd = open(path.c_str(), O_RDWR | O_CREAT | O_APPEND | O_CLOEXEC, 0644);  // read: the torn last line
    if (fd < 0) {
        int e = errno;
        log_os("open", path, e);
        set_saving(c, false, "cannot write " + path + ": " + errstr(e));
        w.retry_at = t + kRetrySec;
        return false;
    }
    int err = 0;
    struct stat st;
    std::string fail;
    if (fstat(fd, &st) != 0) {
        fail = "cannot stat " + path + ": " + errstr(errno);
    } else if (st.st_size > 0) {
        char b = 0;
        if (pread(fd, &b, 1, st.st_size - 1) != 1) {
            fail = "cannot read " + path + ": " + errstr(errno);
        } else if (b != '\n' && !write_all(fd, "\n", &err)) {
            fail = "cannot write " + path + ": " + errstr(err);
        }
    }
    if (fail.empty()) {
        std::string line = "# boot " + c.boot + " start " + num_text(F_T, t) + "\n";
        if (!write_all(fd, line, &err)) fail = "cannot write " + path + ": " + errstr(err);
    }
    if (!fail.empty()) {
        log_os("write", path, err ? err : errno);
        close_checked(fd, path);
        set_saving(c, false, fail);
        w.retry_at = t + kRetrySec;
        return false;
    }
    w.samp_fd = fd;
    w.samp_day = day;
    w.dirty = false;
    w.last_sync = t;
    if (day != w.prune_day) {
        w.prune_day = day;
        prune(c, t);
    }
    return true;
}

// The writer stops saving: the files are closed, the reason is kept, and the directory is tried again in a minute.
void save_failed(Core &c, double now, const std::string &note) {
    Writer &w = c.w;
    if (w.samp_fd >= 0) {
        close_checked(w.samp_fd, c.dir);
        w.samp_fd = -1;
    }
    if (w.roll_fd >= 0) {
        close_checked(w.roll_fd, c.dir);
        w.roll_fd = -1;
    }
    w.dirty = false;
    set_saving(c, false, note);
    w.retry_at = now + kRetrySec;
}

// Opens the lock (and the directory), and when they are free, the crash check, the retention and today's file.
void writer_try(Core &c, double now) {
    Writer &w = c.w;
    if (c.dir.empty()) return;
    if (w.lock_fd < 0) {
        if (mkdir(c.dir.c_str(), 0755) != 0 && errno != EEXIST) {
            int e = errno;
            log_os("mkdir", c.dir, e);
            save_failed(c, now, "cannot create " + c.dir + ": " + errstr(e));
            return;
        }
        std::string lp = c.dir + "/lock";
        int fd = open(lp.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        if (fd < 0) {
            int e = errno;
            log_os("open", lp, e);
            save_failed(c, now, "cannot open " + lp + ": " + errstr(e));
            return;
        }
        if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
            int e = errno;
            close_checked(fd, lp);
            if (e == EWOULDBLOCK) save_failed(c, now, "another process holds the lock in " + c.dir);
            else {
                log_os("flock", lp, e);
                save_failed(c, now, "cannot lock " + lp + ": " + errstr(e));
            }
            return;
        }
        w.lock_fd = fd;
        crash_check(c, now);  // (once: the lock is kept until the stop)
    }
    if (!w_open_samples(c, now)) return;
    set_saving(c, true, "");
}

// A rollup bucket is complete: written to its month's file.
void w_rollup_emit(Core &c, const Agg &a, double now) {
    Writer &w = c.w;
    if (!w.saving) return;
    Rec r;
    a.result(&r);
    int ym = ym_int(r.t);
    if (w.roll_fd >= 0 && w.roll_ym != ym) {
        close_checked(w.roll_fd, c.dir);
        w.roll_fd = -1;
    }
    if (w.roll_fd < 0) {
        std::string path = c.dir + "/rollup-" + std::to_string(ym) + ".tsv";
        int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
        if (fd < 0) {
            int e = errno;
            log_os("open", path, e);
            save_failed(c, now, "cannot write " + path + ": " + errstr(e));
            return;
        }
        struct stat st;
        int err = 0;
        if (fstat(fd, &st) != 0) {
            err = errno;
            log_os("fstat", path, err);
            close_checked(fd, path);
            save_failed(c, now, "cannot stat " + path + ": " + errstr(err));
            return;
        }
        if (st.st_size == 0 && !write_all(fd, rollup_header(), &err)) {
            log_os("write", path, err);
            close_checked(fd, path);
            save_failed(c, now, "cannot write " + path + ": " + errstr(err));
            return;
        }
        w.roll_fd = fd;
        w.roll_ym = ym;
    }
    int err = 0;
    if (!write_all(w.roll_fd, rollup_line(r), &err) || !fdatasync_checked(w.roll_fd, c.dir, &err)) {
        save_failed(c, now, "cannot write the rollups: " + errstr(err ? err : EIO));
    }
}

void w_sample(Core &c, const Sample &s, double now) {
    Writer &w = c.w;
    if (!w.saving) return;
    double t = s.v[F_T];
    if (!w_open_samples(c, t)) return;
    int err = 0;
    if (!write_all(w.samp_fd, sample_line(s.v, s.act), &err)) {
        log_os("write", c.dir, err);
        save_failed(c, now, "cannot write the samples: " + errstr(err));
        return;
    }
    double busy = s.v[F_GPU_BUSY];
    if ((!isnan(busy) && busy >= 10.0) || s.act[0]) {
        if (!fdatasync_checked(w.samp_fd, c.dir, &err)) {
            save_failed(c, now, "cannot sync the samples: " + errstr(err));
            return;
        }
        w.dirty = false;
        w.last_sync = now;
    } else {
        w.dirty = true;
    }
    long long key = (long long)floor(t / 10.0);
    if (w.agg.open && key != w.agg_key) {
        w_rollup_emit(c, w.agg, now);
        w.agg.open = false;
    }
    if (!w.agg.open) {
        w.agg.reset(key * 10.0);
        w.agg_key = key;
    }
    w.agg.add(rec_of(s));
}

// Once a loop: the retry, the once-a-second sync, the rollup bucket that is complete.
void w_tick(Core &c, double now) {
    Writer &w = c.w;
    if (!w.saving) {
        if (now >= w.retry_at) {
            w.retry_at = now + kRetrySec;
            writer_try(c, now);
        }
        return;
    }
    if (w.dirty && now - w.last_sync >= 1.0) {
        int err = 0;
        if (!fdatasync_checked(w.samp_fd, c.dir, &err)) {
            save_failed(c, now, "cannot sync the samples: " + errstr(err));
            return;
        }
        w.dirty = false;
        w.last_sync = now;
    }
    if (w.agg.open && now >= w.agg.t0 + 11.0) {
        w_rollup_emit(c, w.agg, now);
        w.agg.open = false;
    }
}

// The clean stop: the last bucket, the "# stop" line, a sync, and the files closed (the lock with them).
void w_close(Core &c, double now) {
    Writer &w = c.w;
    if (w.saving) {
        if (w.agg.open) {
            w_rollup_emit(c, w.agg, now);
            w.agg.open = false;
        }
        if (w_open_samples(c, now)) {
            int err = 0;
            if (write_all(w.samp_fd, "# stop " + num_text(F_T, now) + "\n", &err)) {
                fdatasync_checked(w.samp_fd, c.dir, &err);
            } else {
                log_os("write", c.dir, err);
            }
        }
    }
    if (w.samp_fd >= 0) {
        close_checked(w.samp_fd, c.dir);
        w.samp_fd = -1;
    }
    if (w.roll_fd >= 0) {
        close_checked(w.roll_fd, c.dir);
        w.roll_fd = -1;
    }
    if (w.lock_fd >= 0) {
        close_checked(w.lock_fd, c.dir + "/lock");
        w.lock_fd = -1;
    }
}

void writer_main(std::shared_ptr<Core> c) {
    try {
        for (;;) {
            std::deque<Sample> batch;
            bool stop;
            {
                std::unique_lock<std::mutex> lk(c->q_mx);
                c->q_cv.wait_for(lk, std::chrono::milliseconds(200), [&] { return !c->q.empty() || c->stop_req; });
                batch.swap(c->q);
                stop = c->stop_req;
            }
            for (const Sample &s : batch) {
                int d = g_debug_delay_ms.load();
                if (d > 0) sleep_sec(d / 1000.0);
                w_sample(*c, s, wall_now());
            }
            w_tick(*c, wall_now());
            if (stop) break;
        }
    } catch (...) {
        logline("writer: out of memory; saving stops");
    }
    w_close(*c, wall_now());
}

// ---------------------------------------------------------------- the device reader

std::vector<std::string> hwmons_named(const std::string &sys, const char *name) {
    std::vector<std::string> out;
    std::string base = sys + "/class/hwmon";
    std::vector<std::string> names = list_dir(base);
    std::sort(names.begin(), names.end());
    for (const std::string &n : names) {
        if (n.compare(0, 5, "hwmon") != 0) continue;
        std::string path = base + "/" + n;
        std::string v;
        int err = 0;
        if (!read_file(path + "/name", &v, &err)) continue;
        while (!v.empty() && (v.back() == '\n' || v.back() == ' ')) v.pop_back();
        if (v == name) out.push_back(path);
    }
    return out;
}

// The driver's card: the first sys/class/drm/cardN whose device has gpu_metrics or gpu_busy_percent.
std::string find_card(const std::string &sys) {
    std::string base = sys + "/class/drm";
    std::vector<std::string> names = list_dir(base);
    std::sort(names.begin(), names.end());
    std::string first;
    for (const std::string &n : names) {
        if (n.compare(0, 4, "card") != 0 || !is_digits(n.c_str() + 4, n.size() - 4)) continue;
        std::string dev = base + "/" + n + "/device";
        if (first.empty()) first = base + "/" + n;
        struct stat st;
        if (stat((dev + "/gpu_metrics").c_str(), &st) == 0 || stat((dev + "/gpu_busy_percent").c_str(), &st) == 0)
            return base + "/" + n;
    }
    return first;
}

void setup_readers(Core &c) {
    std::vector<std::string> k10 = hwmons_named(c.sys, "k10temp");
    c.cpu_temp.set(k10.empty() ? "" : k10[0] + "/temp1_input");
    c.proc_stat.set(c.proc + "/stat");
    c.meminfo.set(c.proc + "/meminfo");

    std::vector<std::string> amd = hwmons_named(c.sys, "amdgpu");
    std::string hw = amd.empty() ? "" : amd[0];
    c.gpu_temp.set(hw.empty() ? "" : hw + "/temp1_input");
    c.gpu_power.set(hw.empty() ? "" : hw + "/power1_average");
    c.gpu_freq.set(hw.empty() ? "" : hw + "/freq1_input");

    std::string card = find_card(c.sys);
    std::string dev = card.empty() ? "" : card + "/device";
    c.gpu_metrics.set(dev.empty() ? "" : dev + "/gpu_metrics");
    c.gpu_busy.set(dev.empty() ? "" : dev + "/gpu_busy_percent");
    c.gtt.set(dev.empty() ? "" : dev + "/mem_info_gtt_used");

    for (const std::string &h : hwmons_named(c.sys, "nvme")) {
        c.nvme.emplace_back(new Reader());
        c.nvme.back()->set(h + "/temp1_input");
    }
}

GpuSnap read_gpu(Core &c) {
    GpuSnap g;
    char buf[4096];
    long n = c.gpu_metrics.read(buf, sizeof buf);
    GpuDecoded d;
    bool metrics = n > 0 && decode_gpu_metrics((const unsigned char *)buf, (size_t)n, &d);
    if (metrics) {
        g.thr = true;
        g.soc_c = d.soc_c;
        g.power_w = d.power_w;
        g.gpu_w = d.gpu_w;
        g.cores_w = d.cores_w;
        g.gpu_busy = d.gpu_busy;
        g.gpu_mhz = d.gpu_mhz;
        g.mem_mhz = d.mem_mhz;
        memcpy(g.ctr, d.thr, sizeof g.ctr);
    }
    long long v;
    n = c.gpu_temp.read(buf, sizeof buf);
    if (n > 0 && parse_ll(buf, &v)) g.gpu_c = v / 1000.0;
    if (!metrics) {
        n = c.gpu_power.read(buf, sizeof buf);
        if (n > 0 && parse_ll(buf, &v)) g.power_w = v / 1e6;
        n = c.gpu_freq.read(buf, sizeof buf);
        if (n > 0 && parse_ll(buf, &v)) g.gpu_mhz = v / 1e6;
        n = c.gpu_busy.read(buf, sizeof buf);
        if (n > 0 && parse_ll(buf, &v)) g.gpu_busy = (double)v;
    }
    n = c.gtt.read(buf, sizeof buf);
    if (n > 0 && parse_ll(buf, &v)) g.gtt_used = (double)v;
    return g;
}

double read_ssd(Core &c) {
    double hottest = NAN;
    char buf[256];
    for (auto &r : c.nvme) {
        long n = r->read(buf, sizeof buf);
        long long v;
        if (n > 0 && parse_ll(buf, &v)) {
            double t = v / 1000.0;
            if (isnan(hottest) || t > hottest) hottest = t;
        }
    }
    return hottest;
}

void device_main(std::shared_ptr<Core> c) {
    try {
        int64_t next = mono_ns();
        double next_ssd = 0;
        while (!c->dev_stop) {
            next += kPeriodNs;
            if (mono_ns() - next > 1000000000LL) next = mono_ns();
            sleep_until_ns(next);
            if (c->dev_stop) break;
            double t0 = mono_sec();
            GpuSnap g = read_gpu(*c);
            double t1 = mono_sec();
            g.read_ms = (t1 - t0) * 1000.0;
            g.done = t1;
            {
                std::lock_guard<std::mutex> lk(c->snap_mx);
                g.seq = c->gpu.seq + 1;
                c->gpu = g;
            }
            if (t1 >= next_ssd) {
                double v = read_ssd(*c);
                std::lock_guard<std::mutex> lk(c->snap_mx);
                c->ssd_c = v;
                next_ssd = t1 + kSsdEverySec;
            }
        }
    } catch (...) {
        logline("device reader: out of memory; the GPU fields stop");
    }
    c->dev_done = true;
}

// ---------------------------------------------------------------- the sampler

struct SamplerState {
    bool have_cpu = false;
    unsigned long long total = 0, idle = 0;
    bool have_thr = false;
    uint32_t prev_thr[7] = {0, 0, 0, 0, 0, 0, 0};
    unsigned long long last_seq = 0;
    double bits_now = 0;
};

void push_sample(Core &c, const Sample &s) {
    {
        std::lock_guard<std::mutex> lk(c.ring_mx);
        c.ring[c.ring_next] = s;
        c.ring_next = (c.ring_next + 1) % c.ring.size();
        if (c.ring_n < c.ring.size()) c.ring_n++;
    }
    bool notify = false;
    {
        std::lock_guard<std::mutex> lk(c.q_mx);
        if ((int)c.q.size() >= kQueueMax) {
            c.dropped++;
            double now = mono_sec();
            if (now - c.last_drop_log >= 10.0) {
                logline("queue full: the writer is behind; " + std::to_string(c.dropped) + " samples dropped so far");
                c.last_drop_log = now;
            }
        } else {
            c.q.push_back(s);
            notify = true;
        }
    }
    if (notify) c.q_cv.notify_one();
}

void sample_round(Core &c, SamplerState &st) {
    Sample s;
    for (double &x : s.v) x = NAN;
    s.act[0] = 0;
    s.v[F_T] = wall_now();
    double t0 = mono_sec();
    char buf[4096];
    long long v;

    long n = c.cpu_temp.read(buf, sizeof buf);
    if (n > 0 && parse_ll(buf, &v)) s.v[F_CPU_C] = v / 1000.0;

    n = c.proc_stat.read(buf, sizeof buf);
    unsigned long long total = 0, idle = 0;
    if (n > 0 && parse_stat(buf, &total, &idle)) {
        if (st.have_cpu && total > st.total) {
            double dt = (double)(total - st.total), di = (double)(idle - st.idle);
            if (dt > 0) s.v[F_CPU_BUSY] = 100.0 * (dt - di) / dt;
        }
        st.total = total;
        st.idle = idle;
        st.have_cpu = true;
    }

    n = c.meminfo.read(buf, sizeof buf);
    if (n > 0) parse_meminfo(buf, &s.v[F_MEM_TOTAL], &s.v[F_MEM_AVAIL]);
    double cpu_ms = (mono_sec() - t0) * 1000.0;

    GpuSnap g;
    double ssd;
    {
        std::lock_guard<std::mutex> lk(c.snap_mx);
        g = c.gpu;
        ssd = c.ssd_c;
    }
    s.v[F_SSD_C] = ssd;
    double now = mono_sec();
    bool gpu_ok = g.seq > 0 && now - g.done < kGpuStaleSec;
    double read_ms = cpu_ms;
    if (gpu_ok) {
        s.v[F_GPU_C] = g.gpu_c;
        s.v[F_SOC_C] = g.soc_c;
        s.v[F_POWER_W] = g.power_w;
        s.v[F_GPU_W] = g.gpu_w;
        s.v[F_CORES_W] = g.cores_w;
        s.v[F_GPU_BUSY] = g.gpu_busy;
        s.v[F_GPU_MHZ] = g.gpu_mhz;
        s.v[F_MEM_MHZ] = g.mem_mhz;
        s.v[F_GTT_USED] = g.gtt_used;
        if (!isnan(g.read_ms)) read_ms = std::max(read_ms, g.read_ms);
        if (g.thr) {
            if (g.seq != st.last_seq) {
                st.bits_now = st.have_thr ? (double)throttle_grew(st.prev_thr, g.ctr) : 0.0;
                memcpy(st.prev_thr, g.ctr, sizeof st.prev_thr);
                st.have_thr = true;
                st.last_seq = g.seq;
            } else {
                st.bits_now = 0.0;  // no new reading since the last sample: nothing grew
            }
            s.v[F_THROTTLE] = st.bits_now;
        }
    }
    s.v[F_READ_MS] = read_ms;
    {
        std::lock_guard<std::mutex> lk(g_act_mx);
        memcpy(s.act, g_act, sizeof s.act);
    }
    push_sample(c, s);
}

void sampler_main(std::shared_ptr<Core> c) {
    try {
        SamplerState st;
        int64_t next = mono_ns();
        while (!c->sampler_stop) {
            next += kPeriodNs;
            if (mono_ns() - next > 1000000000LL) next = mono_ns();
            sleep_until_ns(next);
            if (c->sampler_stop) break;
            sample_round(*c, st);
        }
    } catch (...) {
        logline("sampler: out of memory; sampling stops");
    }
}

// ---------------------------------------------------------------- start, stop, history, crashes

std::string read_boot(const std::string &proc) {
    std::string v;
    int err = 0;
    if (!read_file(proc + "/sys/kernel/random/boot_id", &v, &err)) return "unknown";
    while (!v.empty() && (v.back() == '\n' || v.back() == ' ')) v.pop_back();
    return v.empty() ? std::string("unknown") : v;
}

int start_impl(const char *dir, std::string *err) {
    std::lock_guard<std::mutex> lk(g_api_mx);
    if (g_core) {
        if (err) *err = "already started";
        return -1;
    }
    auto c = std::make_shared<Core>();
    c->sys = sys_root();
    c->proc = proc_root();
    c->dir = (dir && *dir) ? dir : "";
    c->boot = read_boot(c->proc);
    c->since = wall_now();
    c->ring.resize(kRingMax);
    setup_readers(*c);
    if (c->dir.empty()) {
        set_saving(*c, false, "no directory: memory only");
    } else {
        writer_try(*c, wall_now());
    }
    try {
        c->t_writer = std::thread(writer_main, c);
        c->t_sampler = std::thread(sampler_main, c);
        c->t_device = std::thread(device_main, c);
    } catch (const std::exception &e) {
        c->sampler_stop = true;
        c->dev_stop = true;
        {
            std::lock_guard<std::mutex> q(c->q_mx);
            c->stop_req = true;
        }
        c->q_cv.notify_all();
        if (c->t_sampler.joinable()) c->t_sampler.join();
        if (c->t_writer.joinable()) c->t_writer.join();
        if (c->t_device.joinable()) c->t_device.detach();
        if (err) *err = std::string("cannot start the threads: ") + e.what();
        return -1;
    }
    g_core = c;
    return 0;
}

void stop_impl() {
    std::shared_ptr<Core> c;
    {
        std::lock_guard<std::mutex> lk(g_api_mx);
        c = g_core;
        g_core.reset();
    }
    if (!c) return;
    c->sampler_stop = true;
    if (c->t_sampler.joinable()) c->t_sampler.join();
    {
        std::lock_guard<std::mutex> q(c->q_mx);
        c->stop_req = true;
    }
    c->q_cv.notify_all();
    if (c->t_writer.joinable()) c->t_writer.join();
    c->dev_stop = true;
    for (int i = 0; i < 100 && !c->dev_done; i++) sleep_sec(0.01);
    if (c->t_device.joinable()) {
        if (c->dev_done) {
            c->t_device.join();
        } else {
            // a GPU read is held: the thread keeps its own reference to the state and ends when the read returns
            c->t_device.detach();
            logline("the GPU reader is still in a read: detached");
        }
    }
}

// The ring's records in [since, until], oldest first.
std::vector<Rec> ring_records(Core &c, double since, double until) {
    std::vector<Rec> out;
    std::lock_guard<std::mutex> lk(c.ring_mx);
    size_t cap = c.ring.size();
    for (size_t i = 0; i < c.ring_n; i++) {
        const Sample &s = c.ring[(c.ring_next + cap - c.ring_n + i) % cap];
        double t = s.v[F_T];
        if (t >= since && t <= until) out.push_back(rec_of(s));
    }
    return out;
}

bool ring_covers(Core &c, double since) {
    std::lock_guard<std::mutex> lk(c.ring_mx);
    if (c.ring_n == 0) return false;
    size_t cap = c.ring.size();
    return c.ring[(c.ring_next + cap - c.ring_n) % cap].v[F_T] <= since;
}

// Calls fn with each record of the samples files (local days from `since`'s to `until`'s) in [since, until].
template <class Fn>
void each_sample_record(Core &c, double since, double until, Fn fn) {
    int d0 = ymd_int(since), d1 = ymd_int(until);
    std::vector<std::string> names = list_dir(c.dir);
    std::sort(names.begin(), names.end());
    for (const std::string &name : names) {
        int day;
        if (!samples_name(name.c_str(), &day) || day < d0 || day > d1) continue;
        each_line(c.dir + "/" + name, [&](const std::string &line) {
            Rec r;
            if (parse_sample_line(line, &r) && r.t >= since && r.t <= until) fn(r);
        }, since);
    }
}

template <class Fn>
void each_rollup_record(Core &c, double since, double until, Fn fn) {
    int y0 = ym_int(since), y1 = ym_int(until);
    std::vector<std::string> names = list_dir(c.dir);
    std::sort(names.begin(), names.end());
    double lo = floor(since / 10.0) * 10.0;
    for (const std::string &name : names) {
        int ym;
        if (!rollup_name(name.c_str(), &ym) || ym < y0 || ym > y1) continue;
        each_line(c.dir + "/" + name, [&](const std::string &line) {
            Rec r;
            if (parse_rollup_line(line, &r) && r.t >= lo && r.t <= until) fn(r);
        }, lo);
    }
}

}  // namespace

// ---------------------------------------------------------------- public

const char *sys_root() {
    const char *s = getenv("INFERENCE_HEALTH_SYS");
    return (s && *s) ? s : "/sys";
}

const char *proc_root() {
    const char *s = getenv("INFERENCE_HEALTH_PROC");
    return (s && *s) ? s : "/proc";
}

void set_debug_writer_delay_ms(int ms) { g_debug_delay_ms = ms < 0 ? 0 : ms; }

bool decode_gpu_metrics(const unsigned char *b, size_t n, GpuDecoded *o) {
    if (!b || !o || n < 264) return false;
    uint16_t size = (uint16_t)(b[0] | (b[1] << 8));
    if (size != 264 || b[2] != 3 || b[3] != 0) return false;
    auto u16 = [&](size_t off) { return (uint16_t)(b[off] | (b[off + 1] << 8)); };
    auto u32 = [&](size_t off) {
        return (uint32_t)b[off] | ((uint32_t)b[off + 1] << 8) | ((uint32_t)b[off + 2] << 16) | ((uint32_t)b[off + 3] << 24);
    };
    auto t16 = [&](size_t off, double scale) { uint16_t v = u16(off); return v == 0xffff ? NAN : v * scale; };
    auto p32 = [&](size_t off) { uint32_t v = u32(off); return v == 0xffffffffu ? NAN : v / 1000.0; };
    o->soc_c = t16(6, 0.01);
    o->gpu_busy = t16(42, 1.0);
    o->power_w = p32(112);
    o->gpu_w = p32(124);
    o->cores_w = p32(132);
    o->gpu_mhz = t16(174, 1.0);
    o->mem_mhz = t16(186, 1.0);
    for (int i = 0; i < 7; i++) o->thr[i] = u32(228 + 4 * (size_t)i);
    return true;
}

uint32_t throttle_grew(const uint32_t *prev, const uint32_t *cur) {
    uint32_t bits = 0;
    if (!cur) return 0;
    for (int i = 0; i < 7; i++) {
        if (cur[i] == 0xffffffffu) continue;
        if (!prev || prev[i] == 0xffffffffu) continue;
        if (cur[i] > prev[i]) bits |= 1u << i;
    }
    return bits;
}

int start(const char *dir, std::string *err) {
    try {
        return start_impl(dir, err);
    } catch (...) {
        if (err) *err = "out of memory";
        return -1;
    }
}

void stop() {
    try {
        stop_impl();
    } catch (...) {
        logline("stop: out of memory; the threads may still be running");
    }
}

void activity(const char *text) {
    char b[kActivityMax + 1];
    size_t n = 0;
    if (text) {
        for (const char *p = text; *p && n < (size_t)kActivityMax; p++) {
            char ch = *p;
            b[n++] = (ch == '\t' || ch == '\n' || ch == '\r') ? ' ' : ch;
        }
        // back off to a character boundary (UTF-8 continuation bytes are 10xxxxxx)
        while (n > 0 && n < strlen(text) && (((unsigned char)text[n]) & 0xC0) == 0x80) n--;
    }
    b[n] = 0;
    std::lock_guard<std::mutex> lk(g_act_mx);
    memcpy(g_act, b, sizeof g_act);
}

std::string now_json() {
    std::shared_ptr<Core> c = get_core();
    std::string row;
    std::string saving_note = "not started";
    bool saving = false;
    std::string boot = "unknown";
    double since = 0;
    if (c) {
        Sample s;
        bool have = false;
        {
            std::lock_guard<std::mutex> lk(c->ring_mx);
            if (c->ring_n > 0) {
                s = c->ring[(c->ring_next + c->ring.size() - 1) % c->ring.size()];
                have = true;
            }
        }
        if (!have) {
            for (double &x : s.v) x = NAN;
            s.v[F_T] = wall_now();
            s.act[0] = 0;
        }
        row = json_row(s.v, s.act);
        {
            std::lock_guard<std::mutex> lk(c->sv_mx);
            saving = c->sv_saving;
            saving_note = c->sv_note;
        }
        boot = c->boot;
        since = c->since;
    } else {
        double v[F_COUNT];
        for (double &x : v) x = NAN;
        v[F_T] = wall_now();
        row = json_row(v, "");
    }
    return "{\"object\":\"health\",\"fields\":" + json_fields() + ",\"now\":" + row + ",\"rate_hz\":5,\"saving\":" +
           (saving ? "true" : "false") + ",\"saving_note\":" + json_str(saving_note) + ",\"boot\":" + json_str(boot) +
           ",\"since\":" + json_num(F_T, since) + "}";
}

bool history(double since, double until, double step, int max_rows, History *out) {
    out->step = 0;
    out->bucketed = false;
    out->rows.clear();
    out->mins.clear();
    out->maxs.clear();
    out->acts.clear();
    out->models.clear();
    std::shared_ptr<Core> c = get_core();
    if (!c) return false;
    if (until <= 0) until = wall_now();
    if (since <= 0) since = until - 600.0;
    int N = max_rows <= 0 ? 3000 : std::min(max_rows, 3000);
    N = std::max(N, 2);
    int st = (!isnan(step) && step >= 1.0) ? (int)ceil(std::min(step, 1e8)) : 0;
    if (since > until) return true;

    double range = until - since;
    bool ring_ok = ring_covers(*c, since);
    // the step the rows need; from 10 s on the rollups are read, never the samples (50 MB a day)
    double smin = N > 2 ? ceil(range / (N - 2)) : ceil(range);
    double S = std::max((double)std::max(st, 1), smin);
    bool roll_ok = !ring_ok && S >= 10 && (st > 0 || range * 5.0 + 2.0 > N);
    enum { SRC_RING, SRC_ROLL, SRC_FILES } src = ring_ok ? SRC_RING : (roll_ok ? SRC_ROLL : SRC_FILES);

    std::vector<Rec> ring_recs;
    bool raw = false;
    if (src == SRC_RING) ring_recs = ring_records(*c, since, until);
    if (st == 0) {
        if (src == SRC_RING) {
            raw = (int)ring_recs.size() <= N;
        } else {
            raw = range * 5.0 + 2.0 <= N;  // 5 Hz: the count from the time
        }
    }
    out->bucketed = !raw;
    out->step = raw ? 0 : (int)S;

    Agg agg;
    long long agg_key = 0;
    ModelTrack mt;
    auto emit = [&]() {
        Rec r;
        agg.result(&r);
        std::vector<double> m(r.mean, r.mean + F_COUNT), lo(r.mn, r.mn + F_COUNT), hi(r.mx, r.mx + F_COUNT);
        out->rows.push_back(m);
        out->mins.push_back(lo);
        out->maxs.push_back(hi);
        out->acts.push_back(std::string(r.act));
    };
    auto feed = [&](const Rec &r) {
        mt.feed(r);
        if (raw) {
            if ((int)out->rows.size() < N) {
                out->rows.emplace_back(r.mean, r.mean + F_COUNT);
                out->acts.push_back(std::string(r.act));
            }
            return;
        }
        long long k = (long long)floor(r.t / S);
        if (!agg.open || k != agg_key) {
            if (agg.open) emit();
            agg.reset(k * S);
            agg_key = k;
        }
        agg.add(r);
    };
    switch (src) {
        case SRC_RING:
            for (const Rec &r : ring_recs) feed(r);
            break;
        case SRC_ROLL:
            each_rollup_record(*c, since, until, feed);
            break;
        case SRC_FILES:
            each_sample_record(*c, since, until, feed);
            break;
    }
    if (!raw && agg.open) emit();
    mt.finish();
    out->models = mt.list;
    return true;
}

std::string history_json(double since, double until, double step, int max_rows) {
    History h;
    history(since, until, step, max_rows, &h);
    std::string s = "{\"object\":\"health.history\",\"step\":" + std::to_string(h.step) + ",\"fields\":" + json_fields() +
                    ",\"rows\":" + json_rows(h.rows, h.acts);
    if (h.bucketed) s += ",\"min\":" + json_rows(h.mins, h.acts) + ",\"max\":" + json_rows(h.maxs, h.acts);
    s += ",\"models\":[";
    for (size_t i = 0; i < h.models.size(); i++) {
        if (i) s += ',';
        s += "{\"from\":" + json_num(F_T, h.models[i].from) + ",\"to\":" + json_num(F_T, h.models[i].to) +
             ",\"activity\":" + json_str(h.models[i].activity) + "}";
    }
    return s + "]}";
}

std::string crashes_json() {
    std::shared_ptr<Core> c = get_core();
    struct Entry {
        std::string id, kind, boot, activity;
        double last = NAN, started = 0;
        std::vector<std::vector<double>> rows;
        std::vector<std::string> acts;
    };
    std::vector<Entry> list;
    if (c) {
        for (const std::string &name : list_dir(c->dir)) {
            if (!crash_name(name.c_str())) continue;
            std::string text;
            int err = 0;
            if (!read_file(c->dir + "/" + name, &text, &err)) continue;
            Entry e;
            e.id = name.substr(0, name.size() - 4);
            size_t nl = text.find('\n');
            std::string head = text.substr(0, nl);
            std::vector<std::string> tok;
            size_t p = 0;
            while (p <= head.size()) {
                size_t q = head.find(' ', p);
                if (q == std::string::npos) q = head.size();
                if (q > p) tok.push_back(head.substr(p, q - p));
                p = q + 1;
            }
            for (size_t i = 0; i + 1 < tok.size(); i++) {
                if (tok[i] == "kind") e.kind = tok[i + 1];
                else if (tok[i] == "boot") e.boot = tok[i + 1];
                else if (tok[i] == "last") parse_num(tok[i + 1], &e.last);
                else if (tok[i] == "started") parse_num(tok[i + 1], &e.started);
            }
            if (nl != std::string::npos) {
                size_t a = nl + 1;
                while (a < text.size()) {
                    size_t b = text.find('\n', a);
                    if (b == std::string::npos) break;
                    Rec r;
                    if (parse_sample_line(text.substr(a, b - a), &r)) {
                        e.rows.emplace_back(r.mean, r.mean + F_COUNT);
                        e.acts.push_back(std::string(r.act));
                    }
                    a = b + 1;
                }
            }
            if (!e.acts.empty()) e.activity = e.acts.back();
            list.push_back(e);
        }
    }
    std::sort(list.begin(), list.end(), [](const Entry &a, const Entry &b) { return a.started > b.started; });
    if ((int)list.size() > kCrashFiles) list.resize(kCrashFiles);
    std::string s = "{\"object\":\"health.crashes\",\"crashes\":[";
    for (size_t i = 0; i < list.size(); i++) {
        const Entry &e = list[i];
        if (i) s += ',';
        s += "{\"id\":" + json_str(e.id) + ",\"t\":" + json_num(F_T, e.last) + ",\"started\":" +
             json_num(F_T, e.started) + ",\"kind\":" + json_str(e.kind) + ",\"activity\":" + json_str(e.activity) +
             ",\"last\":{\"fields\":" + json_fields() + ",\"rows\":" + json_rows(e.rows, e.acts) + "}}";
    }
    return s + "]}";
}

}  // namespace health

// ---------------------------------------------------------------- the C API (inference.h)

namespace {
char *dup_json(const std::string &s) {
    char *p = (char *)malloc(s.size() + 1);
    if (!p) {
        health::logline("out of memory for a health answer");
        return nullptr;
    }
    memcpy(p, s.c_str(), s.size() + 1);
    return p;
}
}  // namespace

extern "C" {

int inference_health_start(const char *dir, char *err, size_t errlen) {
    std::string e;
    int rc;
    try {
        rc = health::start(dir, &e);
    } catch (...) {
        rc = -1;
        e = "out of memory";
    }
    if (err && errlen > 0) {
        snprintf(err, errlen, "%s", e.c_str());
    }
    return rc;
}

void inference_health_stop(void) { health::stop(); }

void inference_health_activity(const char *text) {
    try {
        health::activity(text);
    } catch (...) {
    }
}

char *inference_health_now_json(void) {
    try {
        return dup_json(health::now_json());
    } catch (...) {
        return nullptr;
    }
}

char *inference_health_history_json(double since, double until, double step, int max_rows) {
    try {
        return dup_json(health::history_json(since, until, step, max_rows));
    } catch (...) {
        return nullptr;
    }
}

char *inference_health_crashes_json(void) {
    try {
        return dup_json(health::crashes_json());
    } catch (...) {
        return nullptr;
    }
}

void inference_health_free(char *p) { free(p); }

}  // extern "C"
