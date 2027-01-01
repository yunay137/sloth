#if defined(__ANDROID__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "tv_internal.h"
#include <pthread.h>
#if defined(__ANDROID__)
#include <sched.h>
#include <unistd.h>
#endif

static inline void cpu_relax(void) {
#if defined(__x86_64__) || defined(_M_X64)
    __asm__ __volatile__("pause" ::: "memory");
#elif defined(__aarch64__) || defined(_M_ARM64)
    __asm__ __volatile__("yield" ::: "memory");
#endif
}

struct tv_pool {
    pthread_t *threads;
    uint32_t n_extra;
    uint32_t n_total;
    volatile int power_mode; /* tinyvoice_power_mode */

    tinyasr_parallel_for user_fn;
    void *user_ctx;

    pthread_mutex_t mu;
    pthread_cond_t cv_start;
    pthread_cond_t cv_done;
    int shutdown;
    volatile uint64_t gen;
    volatile uint32_t done;
    volatile int sleeping;
#if defined(__ANDROID__)
    volatile int next_cpu_slot;
#endif

    tinyasr_task task;
    void *task_ctx;
    size_t task_count;
    volatile size_t next_idx;
};

static inline int pool_spin_iters(const tv_pool *p) {
    int mode = __atomic_load_n(&p->power_mode, __ATOMIC_RELAXED);
    if (mode == TV_POWER_BATTERY_SAVER) return 0;
#if defined(__ANDROID__)
    return (mode == TV_POWER_PERFORMANCE) ? 4000 : 1000;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return (mode == TV_POWER_PERFORMANCE) ? 12000 : 4000;
#else
    return (mode == TV_POWER_PERFORMANCE) ? 40000 : 8000;
#endif
}

#if defined(__ANDROID__)
static int tv_android_prime_cpus(int *out_cpus, int max_n) {
    struct {
        int cpu;
        long freq;
    } list[64];
    int n_cpus = 0;
    long online = sysconf(_SC_NPROCESSORS_CONF);
    if (online <= 0) online = 8;
    if (online > 64) online = 64;
    for (int c = 0; c < (int)online; c++) {
        char path[128];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
        FILE *fp = fopen(path, "r");
        long f = 0;
        if (fp) {
            if (fscanf(fp, "%ld", &f) != 1) f = 0;
            fclose(fp);
        }
        list[n_cpus].cpu = c;
        list[n_cpus].freq = f;
        n_cpus++;
    }
    for (int i = 0; i < n_cpus; i++) {
        for (int j = i + 1; j < n_cpus; j++) {
            if (list[j].freq > list[i].freq) {
                int tc = list[i].cpu;
                long tf = list[i].freq;
                list[i].cpu = list[j].cpu;
                list[i].freq = list[j].freq;
                list[j].cpu = tc;
                list[j].freq = tf;
            }
        }
    }
    int take = n_cpus < max_n ? n_cpus : max_n;
    for (int i = 0; i < take; i++) out_cpus[i] = list[i].cpu;
    return take;
}

static void tv_android_pin_cpu(int cpu_id) {
    if (cpu_id < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    (void)sched_setaffinity(0, sizeof(set), &set);
}
#endif

static void *worker_main(void *arg) {
    tv_pool *p = (tv_pool *)arg;
#if defined(__ANDROID__)
    if (__atomic_load_n(&p->power_mode, __ATOMIC_RELAXED) == TV_POWER_PERFORMANCE) {
        int cpus[16];
        int nc = tv_android_prime_cpus(cpus, 16);
        int slot = __atomic_fetch_add(&p->next_cpu_slot, 1, __ATOMIC_RELAXED);
        if (nc > 0) tv_android_pin_cpu(cpus[slot % nc]);
    }
#endif
    uint64_t my_gen = 0;
    for (;;) {
        int woke = 0;
        int max_spin = pool_spin_iters(p);
        for (int spin = 0; spin < max_spin; spin++) {
            if (__atomic_load_n(&p->gen, __ATOMIC_ACQUIRE) != my_gen ||
                __atomic_load_n(&p->shutdown, __ATOMIC_ACQUIRE)) {
                woke = 1;
                break;
            }
            cpu_relax();
        }
        if (!woke) {
            pthread_mutex_lock(&p->mu);
            __atomic_add_fetch(&p->sleeping, 1, __ATOMIC_RELEASE);
            while (!p->shutdown && __atomic_load_n(&p->gen, __ATOMIC_ACQUIRE) == my_gen) {
                pthread_cond_wait(&p->cv_start, &p->mu);
            }
            __atomic_sub_fetch(&p->sleeping, 1, __ATOMIC_RELEASE);
            pthread_mutex_unlock(&p->mu);
        }
        if (__atomic_load_n(&p->shutdown, __ATOMIC_ACQUIRE)) {
            break;
        }
        my_gen = __atomic_load_n(&p->gen, __ATOMIC_ACQUIRE);
        tinyasr_task task = p->task;
        void *ctx = p->task_ctx;
        size_t count = p->task_count;

        for (;;) {
            size_t i = __atomic_fetch_add(&p->next_idx, 1, __ATOMIC_RELAXED);
            if (i >= count) break;
            task(ctx, i);
        }

        uint32_t d = __atomic_add_fetch(&p->done, 1, __ATOMIC_ACQ_REL);
        if (d == p->n_extra && __atomic_load_n(&p->sleeping, __ATOMIC_ACQUIRE) >= 0) {
            if (d == p->n_extra) {
                pthread_mutex_lock(&p->mu);
                pthread_cond_signal(&p->cv_done);
                pthread_mutex_unlock(&p->mu);
            }
        }
    }
    return NULL;
}

static void stop_workers(tv_pool *p) {
    if (!p->threads || p->n_extra == 0) return;
    pthread_mutex_lock(&p->mu);
    __atomic_store_n(&p->shutdown, 1, __ATOMIC_RELEASE);
    pthread_cond_broadcast(&p->cv_start);
    pthread_mutex_unlock(&p->mu);
    for (uint32_t i = 0; i < p->n_extra; i++) {
        pthread_join(p->threads[i], NULL);
    }
    free(p->threads);
    p->threads = NULL;
    p->n_extra = 0;
    p->shutdown = 0;
}

tv_pool *tv_pool_create(uint32_t threads) {
    tv_pool *p = (tv_pool *)tv_calloc(1, sizeof(*p));
    if (!p) return NULL;
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_start, NULL);
    pthread_cond_init(&p->cv_done, NULL);
    p->n_total = threads > 1 ? threads : 1;
    p->power_mode = TV_POWER_BALANCED;
    return p;
}

void tv_pool_destroy(tv_pool *p) {
    if (!p) return;
    stop_workers(p);
    pthread_cond_destroy(&p->cv_done);
    pthread_cond_destroy(&p->cv_start);
    pthread_mutex_destroy(&p->mu);
    free(p);
}

void tv_pool_set_threads(tv_pool *p, uint32_t threads) {
    if (!p) return;
    stop_workers(p);
    p->user_fn = NULL;
    p->user_ctx = NULL;
    p->n_total = threads > 1 ? threads : 1;
}

void tv_pool_set_callback(tv_pool *p, tinyasr_parallel_for fn, void *user, uint32_t threads) {
    if (!p) return;
    stop_workers(p);
    p->user_fn = fn;
    p->user_ctx = user;
    p->n_total = fn ? (threads > 1 ? threads : 1) : 1;
}

void tv_pool_set_power_mode(tv_pool *p, int mode) {
    if (!p) return;
    if (mode < TV_POWER_PERFORMANCE) mode = TV_POWER_PERFORMANCE;
    if (mode > TV_POWER_BATTERY_SAVER) mode = TV_POWER_BATTERY_SAVER;
    __atomic_store_n(&p->power_mode, mode, __ATOMIC_RELEASE);
}

int tv_pool_get_power_mode(const tv_pool *p) {
    if (!p) return TV_POWER_BALANCED;
    return __atomic_load_n(&p->power_mode, __ATOMIC_RELAXED);
}

uint32_t tv_pool_threads(const tv_pool *p) { return p ? p->n_total : 1; }

static void start_workers_if_needed(tv_pool *p) {
    if (p->user_fn || p->n_total <= 1 || p->threads) return;
#if defined(__ANDROID__)
    if (__atomic_load_n(&p->power_mode, __ATOMIC_RELAXED) == TV_POWER_PERFORMANCE) {
        int cpus[16];
        if (tv_android_prime_cpus(cpus, 16) > 0) tv_android_pin_cpu(cpus[0]);
        p->next_cpu_slot = 1;
    }
#endif
    p->n_extra = p->n_total - 1;
    p->threads = (pthread_t *)tv_malloc(p->n_extra * sizeof(pthread_t));
    if (!p->threads) {
        p->n_extra = 0;
        p->n_total = 1;
        return;
    }
    for (uint32_t i = 0; i < p->n_extra; i++) {
        pthread_create(&p->threads[i], NULL, worker_main, p);
    }
}

void tv_pool_run(tv_pool *p, size_t count, size_t work, tinyasr_task task, void *ctx) {
    if (count == 0) return;
    if (!p || count <= 1 || p->n_total <= 1 || work < 131072) {
        for (size_t i = 0; i < count; i++) task(ctx, i);
        return;
    }
    if (p->user_fn) {
        p->user_fn(p->user_ctx, count, task, ctx);
        return;
    }
    start_workers_if_needed(p);

    p->task = task;
    p->task_ctx = ctx;
    p->task_count = count;
    __atomic_store_n(&p->next_idx, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&p->done, 0, __ATOMIC_RELAXED);
    __atomic_add_fetch(&p->gen, 1, __ATOMIC_RELEASE);

    if (__atomic_load_n(&p->sleeping, __ATOMIC_ACQUIRE) > 0) {
        pthread_mutex_lock(&p->mu);
        pthread_cond_broadcast(&p->cv_start);
        pthread_mutex_unlock(&p->mu);
    }

    for (;;) {
        size_t i = __atomic_fetch_add(&p->next_idx, 1, __ATOMIC_RELAXED);
        if (i >= count) break;
        task(ctx, i);
    }

    int max_spin = pool_spin_iters(p);
    for (int spin = 0; spin < max_spin; spin++) {
        if (__atomic_load_n(&p->done, __ATOMIC_ACQUIRE) >= p->n_extra) return;
        cpu_relax();
    }
    pthread_mutex_lock(&p->mu);
    while (__atomic_load_n(&p->done, __ATOMIC_ACQUIRE) < p->n_extra) {
        pthread_cond_wait(&p->cv_done, &p->mu);
    }
    pthread_mutex_unlock(&p->mu);
}
