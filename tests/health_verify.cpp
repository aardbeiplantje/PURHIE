// health_verify -- checks of the health sampler (src/health.cpp) against a fake /sys and /proc in a scratch directory.
//
//   health_verify               the checks (about 45 s); prints "ok N - name" / "not ok N - name"; exit 1 on any failure
//   health_verify --real DIR S  S seconds against the real /sys and /proc, then the last two rows (DIR: a scratch folder)
//
// The scratch root: $HEALTH_VERIFY_TMP, else /data/health/tmp. Forked children take the sampler's files for a crash
// (SIGKILL), and a holder of the directory's lock. Needs no GPU.

#include "health.h"

#include <fcntl.h>
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using health::F_COUNT;

static int g_n = 0, g_fail = 0;

static void check(bool ok, const std::string &name) {
    ++g_n;
    if (!ok) ++g_fail;
    printf("%s %d - %s\n", ok ? "ok" : "not ok", g_n, name.c_str());
    fflush(stdout);
}

static double wall() {
    timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void sleep_s(double s) {
    timespec ts;
    ts.tv_sec = (time_t)s;
    ts.tv_nsec = (long)((s - (double)ts.tv_sec) * 1e9);
    nanosleep(&ts, nullptr);
}

static std::string ymd_str(double t) {
    time_t s = (time_t)floor(t);
    struct tm tm;
    localtime_r(&s, &tm);
    char b[16];
    snprintf(b, sizeof b, "%04d%02d%02d", tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday);
    return b;
}

static std::string ym_str(double t) { return ymd_str(t).substr(0, 6); }

static void put(const std::string &path, const std::string &text) {
    fs::create_directories(fs::path(path).parent_path());
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f << text;
}

static std::string get(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static std::vector<std::string> lines_of(const std::string &text) {
    std::vector<std::string> out;
    std::istringstream is(text);
    std::string l;
    while (std::getline(is, l)) out.push_back(l);
    return out;
}

static std::vector<std::string> tabs(const std::string &l) {
    std::vector<std::string> out;
    size_t p = 0;
    for (;;) {
        size_t q = l.find('\t', p);
        if (q == std::string::npos) {
            out.push_back(l.substr(p));
            break;
        }
        out.push_back(l.substr(p, q - p));
        p = q + 1;
    }
    return out;
}

static double num(const std::string &s) { return s == "-" ? NAN : atof(s.c_str()); }

// The contract's field order: 17 numbers and the activity.
static std::vector<double> nums(const std::vector<std::string> &tok) {
    std::vector<double> v;
    for (int i = 0; i < F_COUNT; i++) v.push_back(num(tok[i]));
    return v;
}

static std::vector<std::string> sample_lines(const std::string &text) {
    std::vector<std::string> out;
    for (const std::string &l : lines_of(text))
        if (!l.empty() && l[0] != '#') out.push_back(l);
    return out;
}

static bool valid_json(const std::string &path) {
    std::string cmd = "perl -MJSON::PP -e 'local $/; my $s = <STDIN>; JSON::PP->new->decode($s)' < '" + path + "' >/dev/null 2>&1";
    return system(cmd.c_str()) == 0;
}

static std::string root() {
    const char *e = getenv("HEALTH_VERIFY_TMP");
    std::string r = (e && *e) ? e : "/data/health/tmp";
    std::string d = r + "/hv." + std::to_string((long long)getpid());
    fs::create_directories(d);
    return d;
}

// ---------------------------------------------------------------- the fake machine

static std::string g_sys, g_proc;

static void put_u16(std::string &b, size_t off, uint16_t v) {
    b[off] = (char)(v & 0xff);
    b[off + 1] = (char)(v >> 8);
}

static void put_u32(std::string &b, size_t off, uint32_t v) {
    for (int i = 0; i < 4; i++) b[off + i] = (char)((v >> (8 * i)) & 0xff);
}

// gpu_metrics v3.0, 264 bytes: soc 51.23 C, activity 37%, socket 15.5 W, gfx 9 W, cores 4 W, gfxclk 2900, uclk 2000,
// the throttle counters with prochot = prochot.
static std::string gpu_metrics(int version, uint32_t prochot) {
    std::string b(264, '\0');
    put_u16(b, 0, 264);
    b[2] = (char)version;
    b[3] = 0;
    put_u16(b, 6, 5123);
    put_u16(b, 42, 37);
    put_u32(b, 112, 15500);
    put_u32(b, 124, 9000);
    put_u32(b, 132, 4000);
    put_u16(b, 174, 2900);
    put_u16(b, 186, 2000);
    put_u32(b, 228, prochot);
    for (int i = 1; i < 7; i++) put_u32(b, 228 + 4 * i, 0);
    return b;
}

static void write_gpu(int version, uint32_t prochot) {
    std::string path = g_sys + "/class/drm/card1/device/gpu_metrics";
    fs::create_directories(fs::path(path).parent_path());
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    std::string b = gpu_metrics(version, prochot);
    f.write(b.data(), (std::streamsize)b.size());
}

// A machine: CPU sensor, the GPU (its hwmon, card, gpu_metrics unless gpu is false), an SSD.
static void build_machine(bool gpu, int version = 3) {
    fs::remove_all(g_sys);
    fs::remove_all(g_proc);
    put(g_sys + "/class/hwmon/hwmon0/name", "k10temp\n");
    put(g_sys + "/class/hwmon/hwmon0/temp1_input", "45000\n");
    put(g_sys + "/class/hwmon/hwmon2/name", "nvme\n");
    put(g_sys + "/class/hwmon/hwmon2/temp1_input", "38000\n");
    if (gpu) {
        put(g_sys + "/class/hwmon/hwmon1/name", "amdgpu\n");
        put(g_sys + "/class/hwmon/hwmon1/temp1_input", "50000\n");
        put(g_sys + "/class/hwmon/hwmon1/power1_average", "12000000\n");
        put(g_sys + "/class/hwmon/hwmon1/freq1_input", "800000000\n");
        put(g_sys + "/class/drm/card1/device/gpu_busy_percent", "7\n");
        put(g_sys + "/class/drm/card1/device/mem_info_gtt_used", "1073741824\n");
        write_gpu(version, 0);
    }
    put(g_proc + "/stat", "cpu  1000 0 500 8000 100 0 0 0 0 0\ncpu0 1000 0 500 8000 100 0 0 0 0 0\n");
    put(g_proc + "/meminfo", "MemTotal:       131072000 kB\nMemAvailable:   100000000 kB\n");
}

static void set_boot(const std::string &id) {
    put(g_proc + "/sys/kernel/random/boot_id", id + "\n");
}

// The contract's sample line, with the given t, gpu_c and activity; the other numbers are null.
static std::string synth_line(double t, double gpu_c, const std::string &act) {
    std::vector<std::string> f(F_COUNT, "-");  // the 17 numbers
    char b[64];
    snprintf(b, sizeof b, "%.3f", t);
    f[0] = b;
    f[1] = "40.0";
    snprintf(b, sizeof b, "%.1f", gpu_c);
    f[2] = b;
    f[health::F_THROTTLE] = "0";
    f[health::F_READ_MS] = "0.10";
    std::string s;
    for (const std::string &x : f) s += x + "\t";
    return s + act + "\n";
}

static std::string synth_rollup(double t, double gpu_c) {
    char b[64];
    snprintf(b, sizeof b, "%.3f", t);
    std::string s = b;
    for (int i = 1; i < F_COUNT; i++) {
        if (i == health::F_THROTTLE) {
            s += "\t0";
            continue;
        }
        if (i == health::F_GPU_C) {
            snprintf(b, sizeof b, "%.1f", gpu_c);
            s += std::string("\t") + b + "\t" + b + "\t" + b;
        } else {
            s += "\t-\t-\t-";
        }
    }
    return s + "\t\n";
}

// ---------------------------------------------------------------- the children (crash, lock)

static pid_t spawn_sampler(const std::string &dir) {
    pid_t pid = fork();
    if (pid == 0) {
        std::string e;
        health::start(dir.c_str(), &e);
        for (;;) pause();
    }
    return pid;
}

static void kill_child(pid_t pid) {
    kill(pid, SIGKILL);
    int st = 0;
    waitpid(pid, &st, 0);
}

static std::vector<std::string> crash_files(const std::string &dir) {
    std::vector<std::string> out;
    for (auto &e : fs::directory_iterator(dir))
        if (e.path().filename().string().rfind("crash-", 0) == 0) out.push_back(e.path().string());
    return out;
}

// Decimals of each field's output (its %.Nf), for the rollup check.
static int decimals(int field) {
    static const int d[F_COUNT] = {3, 1, 1, 1, 2, 2, 2, 1, 0, 0, 1, 0, 0, 0, 0, 1, 2};
    return d[field];
}

// ---------------------------------------------------------------- the checks

static void check_decode() {
    health::GpuDecoded d;
    std::string b = gpu_metrics(3, 5);
    bool ok = health::decode_gpu_metrics((const unsigned char *)b.data(), b.size(), &d);
    check(ok, "gpu_metrics v3.0 decodes");
    check(ok && fabs(d.soc_c - 51.23) < 1e-9 && fabs(d.gpu_busy - 37) < 1e-9, "decoded soc temperature and activity");
    check(ok && fabs(d.power_w - 15.5) < 1e-9 && fabs(d.gpu_w - 9.0) < 1e-9 && fabs(d.cores_w - 4.0) < 1e-9,
          "decoded socket, gfx and cores power (mW to W)");
    check(ok && d.gpu_mhz == 2900 && d.mem_mhz == 2000 && d.thr[0] == 5, "decoded clocks and the prochot counter");
    std::string sec = b;
    sec[42] = (char)0xff;
    sec[43] = (char)0xff;
    health::GpuDecoded d2;
    check(health::decode_gpu_metrics((const unsigned char *)sec.data(), sec.size(), &d2) && isnan(d2.gpu_busy),
          "0xffff in a field is null");
    std::string v2 = b;
    v2[2] = 2;
    check(!health::decode_gpu_metrics((const unsigned char *)v2.data(), v2.size(), &d2), "another version is refused");
    std::string sz = b;
    sz[0] = 100;
    check(!health::decode_gpu_metrics((const unsigned char *)sz.data(), sz.size(), &d2), "another size is refused");
}

static void check_throttle_pure() {
    uint32_t prev[7] = {1, 1, 1, 1, 1, 1, 1};
    uint32_t cur[7] = {2, 1, 0xffffffffu, 1, 1, 9, 1};
    check(health::throttle_grew(prev, cur) == 1 + 32, "throttle bits: counters that grew, 0xffffffff gives none");
    check(health::throttle_grew(nullptr, cur) == 0, "throttle bits: nothing without a previous reading");
}

// The rate, the writer slowed, the GPU's throttle bit, the activity, the rollups against a direct calculation.
// A GPU read that never returns: gpu_metrics is a FIFO nobody writes. The sampler keeps its 5 Hz, the CPU values
// go on, and the GPU fields are null once the last reading is more than a second old.
static void check_hung_gpu() {
    std::string dh = root() + "/hung";
    build_machine(true);
    set_boot("ffffffff-0000-0000-0000-000000000001");
    std::string gm = g_sys + "/class/drm/card1/device/gpu_metrics";
    unlink(gm.c_str());
    if (mkfifo(gm.c_str(), 0644) != 0) {
        check(false, "a FIFO for a GPU read that hangs");
        return;
    }
    std::string e;
    double t0 = wall();
    health::start(dh.c_str(), &e);
    sleep_s(3.0);
    health::stop();
    std::vector<std::string> s = sample_lines(get(dh + "/samples-" + ymd_str(wall()) + ".tsv"));
    int in2 = 0, cpu_ok = 0, gpu_null_late = 0, gpu_seen_early = 0;
    for (const std::string &l : s) {
        std::vector<std::string> tk = tabs(l);
        double t = num(tk[0]);
        if (t < t0 + 2.0) in2++;
        if (tk[health::F_CPU_C] != "-" && tk[health::F_MEM_AVAIL] != "-") cpu_ok++;
        if (t > t0 + 1.6 && tk[health::F_GPU_BUSY] == "-") gpu_null_late++;
        if (t < t0 + 0.5 && tk[health::F_GPU_BUSY] == "-") gpu_seen_early++;
    }
    check(in2 >= 9 && in2 <= 11, "a GPU read that hangs: the sampler keeps 5 Hz (" + std::to_string(in2) + " samples in 2 s)");
    check(cpu_ok == (int)s.size() && !s.empty(), "a GPU read that hangs: every sample keeps the CPU values");
    check(gpu_null_late > 0 && s.size() > 0, "a GPU read that hangs: the GPU fields are null after a second (" +
                                               std::to_string(gpu_null_late) + " samples)");
    (void)gpu_seen_early;
    unlink(gm.c_str());
}

static void check_live_run(const std::string &dir, const std::string &day_file, const std::string &roll_file) {
    build_machine(true);
    set_boot("aaaaaaaa-0000-0000-0000-000000000001");
    health::set_debug_writer_delay_ms(60);
    health::activity("test job");
    std::string e;
    check(health::start(dir.c_str(), &e) == 0, "start with the fake machine (writer slowed 60 ms a sample): " + e);
    double t0 = wall();
    bool thr_set = false, act_clear = false;
    while (wall() - t0 < 22.0) {
        double el = wall() - t0;
        if (!thr_set && el > 5.0) {
            write_gpu(3, 3);  // prochot grows by 3: the throttle bit 1
            thr_set = true;
        }
        if (!act_clear && el > 11.0) {
            health::activity("");
            act_clear = true;
        }
        sleep_s(0.05);
    }
    std::string nj = health::now_json();
    check(nj.find("\"rate_hz\":5") != std::string::npos && nj.find("\"saving\":true") != std::string::npos,
          "now: 5 Hz and saving");
    check(valid_json([&] {
              std::string p = dir + "/now.json";
              put(p, nj);
              return p;
          }()),
          "now is valid JSON");
    health::stop();

    std::string text = get(day_file);
    std::vector<std::string> samples = sample_lines(text);
    std::vector<std::string> all = lines_of(text);
    check(!all.empty() && all.back().rfind("# stop", 0) == 0, "clean stop: the file ends with the stop line");
    int in10 = 0;
    for (const std::string &l : samples) {
        double t = num(tabs(l)[0]);
        if (t >= t0 && t < t0 + 10.0) in10++;
    }
    check(in10 >= 49 && in10 <= 51, "rate: " + std::to_string(in10) + " samples in 10 s (50 +- 1) with the writer slowed");

    // the first sample: the GPU and memory figures of the fake machine
    std::vector<std::string> f = tabs(samples[samples.size() / 2]);
    std::vector<double> v = nums(f);
    check(fabs(v[health::F_GPU_C] - 50.0) < 1e-9 && fabs(v[health::F_CPU_C] - 45.0) < 1e-9,
          "temperatures: gpu_c 50.0 (hwmon), cpu_c 45.0 (k10temp)");
    check(fabs(v[health::F_POWER_W] - 15.5) < 1e-9 && fabs(v[health::F_SOC_C] - 51.2) < 1e-9 &&
              fabs(v[health::F_GPU_BUSY] - 37) < 1e-9 && fabs(v[health::F_GPU_MHZ] - 2900) < 1e-9,
          "gpu_metrics: socket power, soc temperature, activity, clock");
    check(fabs(v[health::F_MEM_TOTAL] - 131072000.0 * 1024) < 1 && fabs(v[health::F_GTT_USED] - 1073741824.0) < 1,
          "memory: MemTotal and gtt_used in bytes");
    check(fabs(v[health::F_SSD_C] - 38.0) < 1e-9, "ssd_c 38.0 (nvme)");

    int thr1 = 0, thr_bad = 0;
    for (const std::string &l : samples) {
        double th = num(tabs(l)[health::F_THROTTLE]);
        if (isnan(th)) continue;  // before the first GPU reading
        if (th == 1) thr1++;
        else if (th != 0) thr_bad++;
    }
    check(thr1 >= 1 && thr_bad == 0, "throttle: the prochot growth shows as bit 1 (" + std::to_string(thr1) + " samples), no other bit");

    int act_on = 0, act_off_after = 0;
    for (const std::string &l : samples) {
        std::vector<std::string> tk = tabs(l);
        if (tk.back() == "test job") act_on++;
    }
    for (size_t i = samples.size() - 5; i < samples.size(); i++)
        if (tabs(samples[i]).back().empty()) act_off_after++;
    check(act_on >= 40 && act_off_after == 5, "activity: the text on its samples, cleared after it");

    // rollups against a direct calculation over the samples of each 10 s bucket
    std::vector<std::string> rl = sample_lines(get(roll_file));
    check(rl.size() >= 2, "rollups: at least two 10 s buckets written (" + std::to_string(rl.size()) + ")");
    bool all_ok = true;
    std::string first_bad;
    for (const std::string &r : rl) {
        std::vector<std::string> tk = tabs(r);
        double bt = num(tk[0]);
        // expected: from the samples in [bt, bt + 10)
        std::vector<std::vector<double>> in;
        std::vector<std::string> acts;
        for (const std::string &l : samples) {
            std::vector<std::string> s = tabs(l);
            double t = num(s[0]);
            if (t >= bt && t < bt + 10.0) {
                in.push_back(nums(s));
                acts.push_back(s.back());
            }
        }
        if (in.empty()) continue;
        size_t k = 1;
        for (int i = 1; i < F_COUNT; i++) {
            if (i == health::F_THROTTLE) {
                uint32_t orv = 0;
                bool any = false;
                for (auto &row : in)
                    if (!isnan(row[i])) {
                        orv |= (uint32_t)row[i];
                        any = true;
                    }
                double got = num(tk[k++]);
                if (any ? got != orv : !isnan(got)) {
                    all_ok = false;
                    first_bad = "throttle OR";
                }
                continue;
            }
            double sum = 0, mn = INFINITY, mx = -INFINITY;
            int n = 0;
            for (auto &row : in) {
                if (isnan(row[i])) continue;
                sum += row[i];
                mn = std::min(mn, row[i]);
                mx = std::max(mx, row[i]);
                n++;
            }
            double tol = 1.01 * pow(10.0, -decimals(i));
            double gm = num(tk[k]), gn = num(tk[k + 1]), gx = num(tk[k + 2]);
            k += 3;
            if (n == 0) {
                if (!isnan(gm)) {
                    all_ok = false;
                    first_bad = std::string("empty ") + health::kFieldName[i];
                }
                continue;
            }
            if (fabs(gm - sum / n) > tol || fabs(gn - mn) > tol || fabs(gx - mx) > tol) {
                all_ok = false;
                first_bad = std::string(health::kFieldName[i]) + " mean " + std::to_string(gm) + " vs " +
                            std::to_string(sum / n);
            }
        }
        std::string last_act = acts.back();
        if (tk.back() != last_act) {
            all_ok = false;
            first_bad = "activity of the bucket";
        }
    }
    check(all_ok, "rollup mean, min, max, throttle OR and activity match a direct calculation" +
                      (first_bad.empty() ? std::string() : " (first bad: " + first_bad + ")"));

    // the clean stop: a new start after it finds no crash
    size_t crashes_before = crash_files(dir).size();
    set_boot("aaaaaaaa-0000-0000-0000-000000000001");
    std::string e2;
    health::start(dir.c_str(), &e2);
    health::stop();
    check(crash_files(dir).size() == crashes_before, "clean stop: a start after it records no crash");
    health::set_debug_writer_delay_ms(0);
}

static void check_missing_and_version() {
    // no GPU at all: the GPU fields are null, the CPU values are not
    std::string d1 = root() + "/nogpu";
    build_machine(false);
    set_boot("bbbbbbbb-0000-0000-0000-000000000001");
    std::string e;
    health::start(d1.c_str(), &e);
    sleep_s(1.1);
    health::stop();
    std::vector<std::string> s = sample_lines(get(d1 + "/samples-" + ymd_str(wall()) + ".tsv"));
    std::vector<std::string> tk = tabs(s.back());
    check(tk[health::F_GPU_C] == "-" && tk[health::F_GPU_BUSY] == "-" && tk[health::F_POWER_W] == "-" &&
              tk[health::F_GTT_USED] == "-" && tk[health::F_THROTTLE] == "-",
          "missing GPU files: the GPU fields are null");
    check(tk[health::F_CPU_C] == "45.0" && tk[health::F_MEM_AVAIL] != "-", "missing GPU files: the CPU values are kept");

    // another gpu_metrics version: the hwmon and busy fallbacks, the rest null
    std::string d2 = root() + "/v2";
    build_machine(true, 2);
    health::start(d2.c_str(), &e);
    sleep_s(1.1);
    health::stop();
    tk = tabs(sample_lines(get(d2 + "/samples-" + ymd_str(wall()) + ".tsv")).back());
    check(tk[health::F_SOC_C] == "-" && tk[health::F_THROTTLE] == "-" && tk[health::F_CORES_W] == "-",
          "gpu_metrics v2: soc, cores and throttle are null");
    check(tk[health::F_GPU_BUSY] == "7.0" && tk[health::F_POWER_W] == "12.00" && tk[health::F_GPU_MHZ] == "800",
          "gpu_metrics v2: busy, power and clock from the hwmon and drm files");
}

static void check_crashes() {
    std::string dir = root() + "/crash";
    std::string procA = g_proc, bootA = "cccccccc-0000-0000-0000-00000000000a";
    build_machine(true);
    set_boot(bootA);

    // a child with its sampler, killed with SIGKILL: the same boot id after the restart gives kind server
    pid_t c1 = spawn_sampler(dir);
    sleep_s(2.0);
    kill_child(c1);
    size_t child_lines = sample_lines(get(dir + "/samples-" + ymd_str(wall()) + ".tsv")).size();

    std::string e;
    check(health::start(dir.c_str(), &e) == 0, "start after the killed sampler (same boot)");
    std::vector<std::string> cf = crash_files(dir);
    check(cf.size() == 1, "one crash recorded");
    std::vector<std::string> cl = lines_of(get(cf.empty() ? "" : cf[0]));
    check(!cl.empty() && cl[0].find("kind server") != std::string::npos, "kind server (same boot, no clean stop)");
    size_t rows = cl.size() - 1;
    check(child_lines >= rows && child_lines - rows <= 2,
          "the crash keeps the last lines: " + std::to_string(rows) + " of " + std::to_string(child_lines) + " lines");
    std::string cj = dir + "/crashes.json", hj = dir + "/history.json";
    put(cj, health::crashes_json());
    put(hj, health::history_json(wall() - 5, wall(), 0, 100));
    check(valid_json(cj) && valid_json(hj), "crashes and history JSON are valid");
    health::stop();

    // a second child, then a start with another boot id: kind machine
    pid_t c2 = spawn_sampler(dir);
    sleep_s(1.5);
    kill_child(c2);
    set_boot("dddddddd-0000-0000-0000-00000000000b");
    health::start(dir.c_str(), &e);
    health::stop();
    bool machine = false;
    for (const std::string &p : crash_files(dir)) {
        std::vector<std::string> l = lines_of(get(p));
        if (!l.empty() && l[0].find("kind machine") != std::string::npos) machine = true;
    }
    check(machine && crash_files(dir).size() == 2, "kind machine (another boot id)");

    // a torn last line: a crashed file with half a line, the new data starts on a fresh line
    std::string dt = root() + "/torn";
    double now = wall();
    std::string tf = dt + "/samples-" + ymd_str(now) + ".tsv";
    std::string body = "# boot " + bootA + " start " + std::to_string(now - 3) + "\n";
    body += synth_line(now - 2, 50.0, "");
    body += synth_line(now - 1, 51.0, "");
    body += "12345.6\t1";
    put(tf, body);
    set_boot(bootA);
    health::start(dt.c_str(), &e);
    health::stop();
    std::string after = get(tf);
    std::vector<std::string> tl = crash_files(dt).size() == 1 ? lines_of(get(crash_files(dt)[0])) : std::vector<std::string>();
    check(tl.size() == 3 && tl[0].find("kind server") != std::string::npos,
          "torn last line: the crash has the two whole lines only");
    check(after.find("12345.6\t1\n# boot ") != std::string::npos, "torn last line: the new data starts on a fresh line");
    health::set_debug_writer_delay_ms(0);
}

static void check_lock_and_dir() {
    std::string dl = root() + "/locked";
    fs::create_directories(dl);
    pid_t holder = fork();
    if (holder == 0) {
        int fd = open((dl + "/lock").c_str(), O_RDWR | O_CREAT, 0644);
        if (fd >= 0) flock(fd, LOCK_EX);
        for (;;) pause();
    }
    sleep_s(0.3);
    build_machine(true);
    std::string e;
    check(health::start(dl.c_str(), &e) == 0, "start while another process holds the lock returns 0");
    std::string nj = health::now_json();
    check(nj.find("\"saving\":false") != std::string::npos && nj.find("holds the lock") != std::string::npos,
          "the lock held elsewhere: saving false with the reason");
    sleep_s(0.5);
    health::stop();
    kill_child(holder);

    std::string blocker = root() + "/afile";
    put(blocker, "not a directory\n");
    check(health::start((blocker + "/sub").c_str(), &e) == 0, "an unusable directory: start still returns 0");
    check(health::now_json().find("cannot create") != std::string::npos, "an unusable directory: the reason is reported");
    sleep_s(0.3);
    health::stop();
}

static void check_retention() {
    std::string dr = root() + "/retain";
    double now = wall();
    auto day_of = [&](int back) { return ymd_str(now - back * 86400.0); };
    put(dr + "/samples-" + day_of(8) + ".tsv", "# stop 1\n");   // older than 7 days: deleted
    put(dr + "/samples-" + day_of(6) + ".tsv", "# stop 1\n");   // kept
    put(dr + "/samples-20200101.tsv.bak", "x\n");               // not a samples file: kept
    put(dr + "/rollup-190001.tsv", "x\n");                      // older than 90 days: deleted
    put(dr + "/rollup-" + ym_str(now - 150 * 86400.0) + ".tsv", "x\n");  // deleted
    put(dr + "/rollup-" + ym_str(now - 60 * 86400.0) + ".tsv", "x\n");   // kept
    put(dr + "/rollup-junk.tsv", "x\n");                                 // kept
    set_boot("eeeeeeee-0000-0000-0000-000000000001");
    std::string e;
    health::start(dr.c_str(), &e);
    health::stop();
    check(!fs::exists(dr + "/samples-" + day_of(8) + ".tsv"), "retention: a samples file of 8 days is deleted");
    check(fs::exists(dr + "/samples-" + day_of(6) + ".tsv"), "retention: a samples file of 6 days is kept");
    check(fs::exists(dr + "/samples-20200101.tsv.bak") && fs::exists(dr + "/rollup-junk.tsv"),
          "retention: names that do not match are kept");
    check(!fs::exists(dr + "/rollup-190001.tsv") && !fs::exists(dr + "/rollup-" + ym_str(now - 150 * 86400.0) + ".tsv"),
          "retention: rollups older than 90 days are deleted");
    check(fs::exists(dr + "/rollup-" + ym_str(now - 60 * 86400.0) + ".tsv"), "retention: rollups of 60 days are kept");
}

static void check_history() {
    std::string dh = root() + "/history";
    double base = [] {
        time_t t = (time_t)wall() - 2 * 86400;
        struct tm tm;
        localtime_r(&t, &tm);
        tm.tm_hour = 12;
        tm.tm_min = 0;
        tm.tm_sec = 0;
        return (double)mktime(&tm);
    }();
    // 1 Hz for 1200 s, the gap [300, 400), the activity "job A" on the first 100 s; gpu_c = 50 + i % 10
    std::string body;
    for (int i = 0; i < 1200; i++) {
        if (i >= 300 && i < 400) continue;
        body += synth_line(base + i, 50.0 + i % 10, i < 100 ? "job A" : "");
    }
    body += "# stop " + std::to_string(base + 1200) + "\n";
    put(dh + "/samples-" + ymd_str(base) + ".tsv", body);
    std::string roll;
    for (int b = 0; b < 120; b++) {
        if (b >= 30 && b < 40) continue;
        roll += synth_rollup(floor(base / 10.0) * 10.0 + b * 10.0, 50.0);
    }
    put(dh + "/rollup-" + ym_str(base) + ".tsv", "# rollup\n" + roll);

    std::string e;
    health::start(dh.c_str(), &e);
    health::History h;
    health::history(base, base + 1200, 1, 3000, &h);
    check(h.step == 1 && h.bucketed && h.rows.size() == 1100, "history: step 1 gives one row per second without the gap (" +
                                                               std::to_string(h.rows.size()) + " rows)");
    bool gap = false;
    for (auto &r : h.rows)
        if (r[0] >= base + 300 && r[0] < base + 400) gap = true;
    check(!gap && !h.rows.empty() && fabs(h.rows[0][health::F_GPU_C] - 50.0) < 1e-9 && h.mins.size() == h.rows.size(),
          "history: the gap is left out, values and min/max rows");

    health::History m;
    health::history(base, base + 1200, 0, 100, &m);
    bool mult = true;
    for (auto &r : m.rows)
        if (fmod(r[0], (double)m.step) != 0) mult = false;
    check(m.step == 13 && m.rows.size() <= 100 && !m.rows.empty() && mult,
          "history: max rows 100 raises the step to " + std::to_string(m.step) + " (" + std::to_string(m.rows.size()) + " rows)");

    health::History raw;
    health::history(base, base + 9.5, 0, 3000, &raw);
    check(!raw.bucketed && raw.step == 0 && raw.rows.size() == 10 && raw.mins.empty() &&
              fabs(raw.rows[3][health::F_GPU_C] - 53.0) < 1e-9,
          "history: raw samples for 10 s, no min and max");

    health::History ro;
    health::history(base, base + 1200, 60, 3000, &ro);
    check(ro.step == 60 && ro.rows.size() == 19 && fabs(ro.rows[0][health::F_GPU_C] - 50.0) < 1e-9,
          "history: step 60 from the rollups, the empty bucket left out (" + std::to_string(ro.rows.size()) + " rows)");

    health::History mod;
    health::history(base, base + 1200, 1, 3000, &mod);
    check(mod.models.size() == 1 && mod.models[0].activity == "job A" && fabs(mod.models[0].to - (base + 99)) < 1e-6,
          "history: the models: one run of \"job A\" for its 100 s");

    std::string hj = dh + "/h.json";
    put(hj, health::history_json(base, base + 1200, 60, 50));
    check(valid_json(hj), "history JSON is valid");
    health::stop();
}

// Full-size files: a day's samples of a run that was killed after midnight, and a month of rollups
static std::string trim_boot() {
    std::string v = get(g_proc + "/sys/kernel/random/boot_id");
    while (!v.empty() && isspace((unsigned char)v.back())) v.pop_back();
    return v;
}

static void check_big() {
    std::string d = root() + "/big";
    double now = wall(), end = now - 120;
    std::string b1;
    b1.reserve(60 << 20);
    b1 = "# boot 11111111-0000-0000-0000-000000000001 start 1\n";
    const int N = 432000;
    b1 += "# boot " + trim_boot() + " start 2\n";
    for (int i = 0; i < N; i++) b1 += synth_line(end - (N - 1 - i) * 0.2, 50.0 + i % 10, "m decode");
    put(d + "/samples-" + ymd_str(end) + ".tsv", b1);
    std::string e;
    double t0 = wall();
    health::start(d.c_str(), &e);
    double took = wall() - t0;
    std::vector<std::string> cf = crash_files(d);
    std::vector<std::string> cl = cf.empty() ? std::vector<std::string>() : lines_of(get(cf[0]));
    check(cl.size() == 52 && cl[0].find("kind server") != std::string::npos,
          "a whole day's file: kind server, its last 10 s (" + std::to_string((int)cl.size() - 1) + " lines)");
    check(took < 2.0, "a whole day's file: the start took " + std::to_string(took) + " s");
    std::string day = get(d + "/samples-" + ymd_str(wall()) + ".tsv");
    check(day.rfind("# boot " + trim_boot()) != std::string::npos && day.rfind("# boot") + 200 > day.size() - 400,
          "the new run's boot line is in the file");

    double w0 = floor((now - 7 * 86400) / 600) * 600;
    std::string key, roll;
    for (double t = w0 - 14 * 86400; t < now - 20; t += 10) {
        std::string k = ym_str(t);
        if (k != key) {
            if (!key.empty()) put(d + "/rollup-" + key + ".tsv", roll);
            key = k;
            roll = "# rollup\n";
        }
        roll += synth_rollup(t, t < w0 ? 10.0 : 50.0);
    }
    put(d + "/rollup-" + key + ".tsv", roll);
    health::History h;
    t0 = wall();
    health::history(w0, now, 600, 3000, &h);
    took = wall() - t0;
    bool ok = h.rows.size() >= 1008 && fabs(h.rows[0][0] - w0) < 1e-6;
    for (auto &r : h.rows)
        if (fabs(r[health::F_GPU_C] - 50.0) > 1e-9) ok = false;
    check(ok, "a week from the rollups: " + std::to_string(h.rows.size()) + " rows, none of the time before");
    printf("a week's history took %.0f ms\n", took * 1000);
    check(took < 0.5, "a week's history is quick");
    t0 = wall();
    health::history(end - 3600, end - 3590, 0, 3000, &h);
    took = wall() - t0;
    check(h.rows.size() >= 50 && h.rows.size() <= 51 && took < 0.1, "10 s out of a whole day's file: " + std::to_string(h.rows.size()) + " rows in " + std::to_string(took * 1000) + " ms");
    health::stop();

    std::string d2 = root() + "/runs", body;
    const char *acts[] = {"m prefill", "m decode", "m decode + x job step 1/4", "m decode + x job step 2/4", "x job step 3/4", ""};
    double b = floor(now / 10) * 10 - 86400;
    for (int i = 0; i < 6; i++) body += synth_line(b + i, 50, acts[i]);
    body += "# stop 1\n";
    put(d2 + "/samples-" + ymd_str(b) + ".tsv", body);
    health::start(d2.c_str(), &e);
    health::history(b, b + 9, 0, 3000, &h);
    health::stop();
    check(h.models.size() == 3 && h.models[0].activity == "m" && h.models[1].activity == "m + x job" && h.models[2].activity == "x job",
          "the runs: without the phase and the step (" + std::to_string(h.models.size()) + ")");
}

// ---------------------------------------------------------------- main

static int real_run(const std::string &dir, double secs) {
    unsetenv("INFERENCE_HEALTH_SYS");
    unsetenv("INFERENCE_HEALTH_PROC");
    std::string e;
    if (health::start(dir.c_str(), &e) != 0) {
        fprintf(stderr, "start: %s\n", e.c_str());
        return 1;
    }
    sleep_s(secs);
    health::stop();
    std::vector<std::string> s = sample_lines(get(dir + "/samples-" + ymd_str(wall()) + ".tsv"));
    printf("samples: %zu lines in %.1f s\n", s.size(), secs);
    for (size_t i = s.size() >= 2 ? s.size() - 2 : 0; i < s.size(); i++) printf("%s\n", s[i].c_str());
    return s.empty() ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc >= 4 && strcmp(argv[1], "--real") == 0) return real_run(argv[2], atof(argv[3]));

    std::string base = root();
    g_sys = base + "/sys";
    g_proc = base + "/proc";
    setenv("INFERENCE_HEALTH_SYS", g_sys.c_str(), 1);
    setenv("INFERENCE_HEALTH_PROC", g_proc.c_str(), 1);
    build_machine(true);

    // forks first: no sampler thread exists in this process yet
    check_decode();
    check_throttle_pure();
    check_crashes();
    check_lock_and_dir();
    check_hung_gpu();
    check_live_run(base + "/live", base + "/live/samples-" + ymd_str(wall()) + ".tsv",
                   base + "/live/rollup-" + ym_str(wall()) + ".tsv");
    check_missing_and_version();
    check_retention();
    check_history();
    check_big();

    printf("%d checks, %d failed\n", g_n, g_fail);
    fs::remove_all(base);
    return g_fail ? 1 : 0;
}
