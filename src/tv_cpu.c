#include "tv_internal.h"
#ifdef _WIN32
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
#else
  #include <unistd.h>
#endif

#if defined(__linux__) && (defined(__aarch64__) || defined(__arm__))
  #include <sys/auxv.h>
  #if defined(__aarch64__)
    #ifndef HWCAP_ASIMD
      #define HWCAP_ASIMD (1UL << 1)
    #endif
    #ifndef HWCAP_FPHP
      #define HWCAP_FPHP (1UL << 9)
    #endif
    #ifndef HWCAP_ASIMDHP
      #define HWCAP_ASIMDHP (1UL << 10)
    #endif
    #ifndef HWCAP_ASIMDDP
      #define HWCAP_ASIMDDP (1UL << 20)
    #endif
    #ifndef AT_HWCAP2
      #define AT_HWCAP2 26
    #endif
    #ifndef HWCAP2_I8MM
      #define HWCAP2_I8MM (1UL << 13)
    #endif
  #elif defined(__arm__)
    #ifndef HWCAP_NEON
      #define HWCAP_NEON (1UL << 12)
    #endif
  #endif
#endif

static tinyvoice_cpu_info g_cached_cpu;
static volatile int g_cpu_init = 0;

static void probe_cpu_topology(uint32_t *out_cores, uint32_t *out_big, uint32_t *out_max_khz) {
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    long online = (long)si.dwNumberOfProcessors;
#else
    long online = sysconf(_SC_NPROCESSORS_ONLN);
#endif
    if (online <= 0) online = 1;
    if (online > 64) online = 64;
    uint32_t cores = (uint32_t)online;

    uint32_t freqs[64];
    uint32_t max_khz = 0;
    uint32_t min_khz = 0xffffffffu;
    uint32_t valid_freqs = 0;

    for (uint32_t c = 0; c < cores; c++) {
        freqs[c] = 0;
        char path[128];
        snprintf(path, sizeof(path),
                 "/sys/devices/system/cpu/cpu%u/cpufreq/cpuinfo_max_freq", c);
        FILE *fp = fopen(path, "r");
        if (fp) {
            unsigned long f = 0;
            if (fscanf(fp, "%lu", &f) == 1 && f > 0 && f < 10000000UL) {
                freqs[c] = (uint32_t)f;
                valid_freqs++;
                if (freqs[c] > max_khz) max_khz = freqs[c];
                if (freqs[c] < min_khz) min_khz = freqs[c];
            }
            fclose(fp);
        }
    }

    uint32_t big = cores;
    if (valid_freqs >= 2 && max_khz > 0 && min_khz < max_khz) {
        /* Heterogeneous big.LITTLE topology: count cores >= 80% of max freq. */
        uint32_t thresh = (max_khz * 80u) / 100u;
        uint32_t count = 0;
        for (uint32_t c = 0; c < cores; c++) {
            if (freqs[c] >= thresh) count++;
        }
        if (count > 0) big = count;
    }

    *out_cores = cores;
    *out_big = big;
    *out_max_khz = max_khz;
}

static uint32_t probe_simd_flags(char arch[24]) {
    uint32_t flags = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
    snprintf(arch, 24, "arm64");
    flags |= TV_SIMD_NEON;
  #if defined(__linux__)
    unsigned long hw = getauxval(AT_HWCAP);
    if (hw & HWCAP_ASIMDDP) flags |= TV_SIMD_DOTPROD;
    if ((hw & HWCAP_FPHP) || (hw & HWCAP_ASIMDHP)) flags |= TV_SIMD_FP16;
    unsigned long hw2 = getauxval(AT_HWCAP2);
    if (hw2 & HWCAP2_I8MM) flags |= TV_SIMD_I8MM;
  #elif defined(__APPLE__)
    /* Apple Silicon ARM64 supports NEON, dotprod, and FP16 across all devices. */
    flags |= TV_SIMD_DOTPROD | TV_SIMD_FP16;
  #else
    #if defined(__ARM_FEATURE_DOTPROD)
      flags |= TV_SIMD_DOTPROD;
    #endif
    #if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
      flags |= TV_SIMD_FP16;
    #endif
    #if defined(__ARM_FEATURE_MATMUL_INT8)
      flags |= TV_SIMD_I8MM;
    #endif
  #endif
#elif defined(__arm__)
    snprintf(arch, 24, "armv7");
  #if defined(__linux__)
    unsigned long hw = getauxval(AT_HWCAP);
    if (hw & HWCAP_NEON) flags |= TV_SIMD_NEON;
  #elif defined(__ARM_NEON)
    flags |= TV_SIMD_NEON;
  #endif
#elif defined(__x86_64__) || defined(_M_X64)
    snprintf(arch, 24, "x86_64");
  #if (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2")) flags |= TV_SIMD_AVX2;
    if (__builtin_cpu_supports("fma")) flags |= TV_SIMD_FMA;
  #else
    #if defined(__AVX2__)
      flags |= TV_SIMD_AVX2;
    #endif
    #if defined(__FMA__)
      flags |= TV_SIMD_FMA;
    #endif
  #endif
#elif defined(__wasm_simd128__)
    snprintf(arch, 24, "wasm");
#else
    snprintf(arch, 24, "scalar");
#endif
    return flags;
}

static void init_cpu_info(void) {
    if (__atomic_load_n(&g_cpu_init, __ATOMIC_ACQUIRE) == 2) return;

    tinyvoice_cpu_info info;
    memset(&info, 0, sizeof(info));
    probe_cpu_topology(&info.cpu_cores, &info.big_cores, &info.max_khz);
    info.simd_flags = probe_simd_flags(info.arch);

    int is_arm64 = (strcmp(info.arch, "arm64") == 0);
    int is_armv7 = (strcmp(info.arch, "armv7") == 0);
    int is_x86_64 = (strcmp(info.arch, "x86_64") == 0);
    int has_fast_int4 = ((info.simd_flags & TV_SIMD_DOTPROD) != 0) ||
                        ((info.simd_flags & TV_SIMD_AVX2) != 0);

    if (is_armv7 || info.cpu_cores <= 2) {
        info.recommended_tier = TV_TIER_ULTRA_LOW;
        info.recommended_threads = 1;
        info.recommended_beam = 1;
        info.recommended_instant_ms = 0;
    } else if (!has_fast_int4 || info.cpu_cores <= 4) {
        info.recommended_tier = TV_TIER_LOW;
        info.recommended_threads = 1;
        info.recommended_beam = 2;
        info.recommended_instant_ms = 0;
    } else if ((is_arm64 && (info.simd_flags & TV_SIMD_I8MM)) ||
               (is_arm64 && info.big_cores >= 3 && info.max_khz >= 2500000u) ||
               (is_x86_64 && info.cpu_cores >= 4)) {
        info.recommended_tier = TV_TIER_HIGH;
        info.recommended_threads = info.big_cores >= 2 ? 2u : 1u;
        info.recommended_beam = 4;
        info.recommended_instant_ms = 80;
    } else {
        info.recommended_tier = TV_TIER_MID;
        info.recommended_threads = info.big_cores >= 2 ? 2u : 1u;
        info.recommended_beam = 3;
        info.recommended_instant_ms = 120;
    }

    int expected = 0;
    if (__atomic_compare_exchange_n(&g_cpu_init, &expected, 1, 0,
                                    __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        g_cached_cpu = info;
        __atomic_store_n(&g_cpu_init, 2, __ATOMIC_RELEASE);
    } else {
        while (__atomic_load_n(&g_cpu_init, __ATOMIC_ACQUIRE) != 2) {
            /* brief wait for concurrent first-time probe */
        }
    }
}

void tinyvoice_detect_cpu(tinyvoice_cpu_info *out) {
    if (!out) return;
    init_cpu_info();
    *out = g_cached_cpu;
}

int tv_cpu_has_dotprod(void) {
    init_cpu_info();
    return (g_cached_cpu.simd_flags & TV_SIMD_DOTPROD) != 0;
}

int tv_cpu_has_i8mm(void) {
    init_cpu_info();
    return (g_cached_cpu.simd_flags & TV_SIMD_I8MM) != 0;
}
