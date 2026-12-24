// weights_lock_verify FILE.safetensors: a checkpoint's registration locks its pages as they are read in (weights_lock_ahead) and gives
// every lock back: registered, released, registered again, two tensors registered on their own, and a registration that is refused.
#include "zimage_dit.h"
#include "sd_device.h"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <sys/resource.h>

using zimage::SafeTensors;

static double locked_mb() {
    FILE* f = fopen("/proc/self/status", "r");
    if (!f) { perror("/proc/self/status"); return -1; }
    char line[256];
    long kb = -1;
    while (fgets(line, sizeof line, f)) if (sscanf(line, "VmLck: %ld", &kb) == 1) break;
    if (fclose(f) != 0) perror("/proc/self/status");
    return kb / 1024.0;
}

static int bad = 0;
static void check(bool ok, const char* what) {
    printf("%s  %s (locked %.0f MB)\n", ok ? "ok  " : "FAIL", what, locked_mb());
    if (!ok) ++bad;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s FILE.safetensors\n", argv[0]); return 2; }
    if (!sddev::enabled()) { fprintf(stderr, "no device\n"); return 2; }
    const double before = locked_mb();
    {
        SafeTensors st(argv[1]);
        if (!st.error().empty()) { fprintf(stderr, "%s\n", st.error().c_str()); return 2; }
        check(st.register_device() && locked_mb() > before + 100, "registered: its pages are locked");
        check(st.release_device() && locked_mb() < before + 1, "released: no lock left");
        check(st.register_device() && locked_mb() > before + 100, "registered again");
    }
    check(locked_mb() < before + 1, "closed while registered: no lock left");
    {
        /* two BF16 tensors, the larger one first in the file and more than 64 MB before the other: two runs */
        SafeTensors st(argv[1]);
        std::string big, small;
        size_t big_n = 0;
        const uint16_t *bp = nullptr, *p = nullptr;
        std::vector<size_t> shape;
        auto count = [&] { size_t n = 1; for (size_t d : shape) n *= d; return n; };
        for (const auto& n : st.names())
            if (st.bf16_in_place(n, p, shape) && count() > big_n) { big = n; big_n = count(); bp = p; }
        for (const auto& n : st.names())
            if (st.bf16_in_place(n, p, shape) && p > bp + big_n + (32 << 20) && count() * 2 > (1 << 20) && count() * 4 < big_n) { small = n; break; }
        if (small.empty()) { fprintf(stderr, "no pair of BF16 tensors to test with\n"); return 2; }
        const double big_mb = big_n * 2 / 1048576.0;
        check(st.register_tensors({big, small}) && locked_mb() > before + big_mb, "two tensors registered: their pages are locked");
        st.release_registered();
        check(locked_mb() < before + 1, "two tensors released: no lock left");
        /* a lock limit the small one fits and the large one does not: the large one's registration is refused, and the small one,
         * locked ahead by then, must be given back */
        struct rlimit old, lim;
        if (getrlimit(RLIMIT_MEMLOCK, &old) != 0) { perror("getrlimit"); return 2; }
        lim = old;
        lim.rlim_cur = (rlim_t)((before + big_mb / 2) * 1048576.0);
        if (setrlimit(RLIMIT_MEMLOCK, &lim) != 0) { perror("setrlimit"); return 2; }
        const bool refused = !st.register_tensors({big, small});
        check(refused && locked_mb() < before + 1, "tensors refused by the lock limit: no lock left");
        const bool refused_whole = !st.register_device();
        check(refused_whole && locked_mb() < before + 1, "the file refused by the lock limit: no lock left");
        if (setrlimit(RLIMIT_MEMLOCK, &old) != 0) { perror("setrlimit"); return 2; }
        check(st.register_device() && locked_mb() > before + 100, "registered after the refusals");
    }
    check(locked_mb() < before + 1, "closed: no lock left");
    printf("%s\n", bad ? "FAILED" : "PASSED");
    return bad ? 1 : 0;
}
