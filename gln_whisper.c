/*
 * gln_whisper.c — Standalone Cross-Architecture Pure-C Engine for GLN-Compressed Whisper-tiny
 *
 * ZERO external dependencies (standard C + optional SIMD intrinsics + Win32 / POSIX pthreads).
 * Runs on ANY hardware with compile-time SIMD backends:
 *   - x86-64 AVX2 + FMA + F16C  (modern Intel/AMD PCs & servers)
 *   - ARM64 NEON                (Apple Silicon M1-M4, Raspberry Pi 4/5, Linux/Windows ARM64)
 *   - Portable C99 Scalar       (older x86-64/SSE2, x86, RISC-V, ARMv7, PowerPC, etc.)
 *
 * Loads flat binary `.glnc` file directly into a single 64-byte aligned buffer and runs full
 * Whisper-tiny inference (WAV -> STFT Log-Mel -> 4-layer Encoder -> KV-cached 4-layer Decoder
 * -> UTF-8 text) WITHOUT expanding compressed weights into full FP16/FP32 matrices in RAM.
 */
#define _CRT_SECURE_NO_WARNINGS
#if !defined(_WIN32) && !defined(__APPLE__)
#define _POSIX_C_SOURCE 200809L
#endif

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Architecture & SIMD Backend Selection
 * ========================================================================= */
#if !defined(GLN_FORCE_SCALAR) && defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#define GLN_SIMD_AVX2 1
#define GLN_BACKEND_NAME "x86_64-AVX2+FMA+F16C"
#include <immintrin.h>
#elif !defined(GLN_FORCE_SCALAR) && (defined(__aarch64__) || defined(_M_ARM64))
#define GLN_SIMD_NEON 1
#define GLN_BACKEND_NAME "ARM64-NEON"
#include <arm_neon.h>
#elif !defined(GLN_FORCE_SCALAR) && defined(__wasm_simd128__)
#define GLN_SIMD_WASM 1
#define GLN_BACKEND_NAME "WASM-SIMD128"
#include <wasm_simd128.h>
#else
#define GLN_SIMD_SCALAR 1
#if defined(__EMSCRIPTEN__) || defined(__wasm__)
#define GLN_BACKEND_NAME "WASM-Scalar"
#elif defined(__x86_64__) || defined(_M_X64)
#define GLN_BACKEND_NAME "x86_64-Portable"
#elif defined(__aarch64__) || defined(_M_ARM64)
#define GLN_BACKEND_NAME "ARM64-Portable"
#elif defined(__riscv)
#define GLN_BACKEND_NAME "RISC-V-Portable"
#else
#define GLN_BACKEND_NAME "Portable-Scalar"
#endif
#endif

#if defined(__EMSCRIPTEN__)
#include <emscripten.h>
#elif defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <emmintrin.h>
#endif

#ifndef __EMSCRIPTEN__
static inline void cpu_pause(void) {
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#elif defined(_M_ARM64)
    __yield();
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    /* portable no-op */
#endif
}
#endif

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static double now_ms(void) {
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER t;
    if (!freq.QuadPart) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t);
    return 1000.0 * (double)t.QuadPart / (double)freq.QuadPart;
}
static void *aligned_alloc64(size_t sz) {
    size_t n = (sz + 63) & ~(size_t)63;
    return _aligned_malloc(n ? n : 64, 64);
}
static void aligned_free64(void *p) { _aligned_free(p); }
#elif defined(__EMSCRIPTEN__)
static double now_ms(void) { return emscripten_get_now(); }
static void *aligned_alloc64(size_t sz) {
    void *p = NULL;
    size_t n = (sz + 63) & ~(size_t)63;
    if (posix_memalign(&p, 64, n ? n : 64) != 0) return NULL;
    return p;
}
static void aligned_free64(void *p) { free(p); }
#else
#include <pthread.h>
#include <time.h>
#include <unistd.h>
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return 1000.0 * (double)ts.tv_sec + 1e-6 * (double)ts.tv_nsec;
}
static void *aligned_alloc64(size_t sz) {
    void *p = NULL;
    size_t n = (sz + 63) & ~(size_t)63;
    if (posix_memalign(&p, 64, n ? n : 64) != 0) return NULL;
    return p;
}
static void aligned_free64(void *p) { free(p); }
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* =========================================================================
 * 0. Lightweight Persistent Spin-Wait Thread Pool (Win32 + POSIX pthreads)
 *    - <1 us wakeup during active inference, 0% CPU when idle (--serve mode)
 *    - Full SEQ_CST memory barriers for weakly-ordered ARM64 CPUs
 * ========================================================================= */
typedef void (*ParallelFn)(int tid, int start, int end, void *ctx);

#define MAX_THREADS 32

#ifdef _WIN32
typedef struct {
    int n_threads;
    HANDLE handles[MAX_THREADS];
    SRWLOCK lock;
    CONDITION_VARIABLE cv_start;
    ParallelFn fn;
    void *ctx;
    int total_items;
    int chunk_size;
    volatile LONG gen;
    volatile LONG sleeping_workers;
    volatile LONG shutdown;
    char pad0[64];
    volatile LONG next_idx;
    char pad1[64];
    volatile LONG active_workers;
} ThreadPool;

static ThreadPool g_tp;

static void tp_run_worker_body(int tid) {
    ParallelFn fn = g_tp.fn;
    void *ctx = g_tp.ctx;
    int total = g_tp.total_items;
    int chunk = g_tp.chunk_size;
    for (;;) {
        LONG end = InterlockedAdd(&g_tp.next_idx, chunk);
        LONG start = end - chunk;
        if (start >= total) break;
        if (end > total) end = total;
        fn(tid, (int)start, (int)end, ctx);
    }
}

static DWORD WINAPI tp_worker_proc(LPVOID arg) {
    int tid = (int)(intptr_t)arg;
    LONG my_gen = 0;
    for (;;) {
        int spins = 0;
        while (g_tp.gen == my_gen && !g_tp.shutdown) {
            if (spins < 100000) {
                ++spins;
                cpu_pause();
            } else {
                AcquireSRWLockExclusive(&g_tp.lock);
                InterlockedIncrement(&g_tp.sleeping_workers);
                if (g_tp.gen == my_gen && !g_tp.shutdown) {
                    SleepConditionVariableSRW(&g_tp.cv_start, &g_tp.lock, 50, 0);
                }
                InterlockedDecrement(&g_tp.sleeping_workers);
                ReleaseSRWLockExclusive(&g_tp.lock);
            }
        }
        if (g_tp.shutdown) return 0;
        my_gen = g_tp.gen;
        tp_run_worker_body(tid);
        InterlockedDecrement(&g_tp.active_workers);
    }
}

static void tp_init(int n_threads) {
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    int hw = (int)si.dwNumberOfProcessors;
    if (n_threads <= 0) n_threads = hw > 16 ? 16 : hw;
    if (n_threads > MAX_THREADS) n_threads = MAX_THREADS;
    if (n_threads < 1) n_threads = 1;
    memset(&g_tp, 0, sizeof(g_tp));
    g_tp.n_threads = n_threads;
    InitializeSRWLock(&g_tp.lock);
    InitializeConditionVariable(&g_tp.cv_start);
    for (int i = 1; i < n_threads; ++i) {
        g_tp.handles[i] = CreateThread(NULL, 0, tp_worker_proc, (LPVOID)(intptr_t)i, 0, NULL);
    }
}

static void tp_parallel_for(int n_items, int chunk, ParallelFn fn, void *ctx) {
    if (n_items <= 0) return;
    if (g_tp.n_threads <= 1 || n_items <= chunk) {
        fn(0, 0, n_items, ctx);
        return;
    }
    g_tp.fn = fn;
    g_tp.ctx = ctx;
    g_tp.total_items = n_items;
    g_tp.chunk_size = chunk > 0 ? chunk : 1;
    g_tp.next_idx = 0;
    g_tp.active_workers = g_tp.n_threads - 1;
    MemoryBarrier();
    InterlockedIncrement(&g_tp.gen);
    MemoryBarrier();
    if (g_tp.sleeping_workers > 0) {
        AcquireSRWLockExclusive(&g_tp.lock);
        WakeAllConditionVariable(&g_tp.cv_start);
        ReleaseSRWLockExclusive(&g_tp.lock);
    }
    tp_run_worker_body(0);
    while (g_tp.active_workers > 0) cpu_pause();
}

static void tp_destroy(void) {
    if (g_tp.n_threads <= 1) return;
    AcquireSRWLockExclusive(&g_tp.lock);
    g_tp.shutdown = 1;
    WakeAllConditionVariable(&g_tp.cv_start);
    ReleaseSRWLockExclusive(&g_tp.lock);
    for (int i = 1; i < g_tp.n_threads; ++i) {
        if (g_tp.handles[i]) {
            WaitForSingleObject(g_tp.handles[i], INFINITE);
            CloseHandle(g_tp.handles[i]);
        }
    }
}
#elif defined(__EMSCRIPTEN__)
typedef struct { int n_threads; } ThreadPool;
static ThreadPool g_tp;
static void tp_init(int n_threads) { (void)n_threads; g_tp.n_threads = 1; }
static void tp_parallel_for(int n_items, int chunk, ParallelFn fn, void *ctx) {
    (void)chunk;
    if (n_items > 0) fn(0, 0, n_items, ctx);
}
#else
typedef struct {
    int n_threads;
    pthread_t handles[MAX_THREADS];
    pthread_mutex_t lock;
    pthread_cond_t cv_start;
    ParallelFn fn;
    void *ctx;
    int total_items;
    int chunk_size;
    volatile int gen;
    volatile int sleeping_workers;
    volatile int shutdown;
    char pad0[64];
    volatile int next_idx;
    char pad1[64];
    volatile int active_workers;
} ThreadPool;

static ThreadPool g_tp;

static void tp_run_worker_body(int tid) {
    ParallelFn fn = g_tp.fn;
    void *ctx = g_tp.ctx;
    int total = g_tp.total_items;
    int chunk = g_tp.chunk_size;
    for (;;) {
        int start = __atomic_fetch_add(&g_tp.next_idx, chunk, __ATOMIC_RELAXED);
        if (start >= total) break;
        int end = start + chunk;
        if (end > total) end = total;
        fn(tid, start, end, ctx);
    }
}

static void *tp_worker_proc(void *arg) {
    int tid = (int)(intptr_t)arg;
    int my_gen = 0;
    for (;;) {
        int spins = 0;
        while (__atomic_load_n(&g_tp.gen, __ATOMIC_ACQUIRE) == my_gen &&
               !__atomic_load_n(&g_tp.shutdown, __ATOMIC_ACQUIRE)) {
            if (spins < 100000) {
                ++spins;
                cpu_pause();
            } else {
                pthread_mutex_lock(&g_tp.lock);
                __atomic_add_fetch(&g_tp.sleeping_workers, 1, __ATOMIC_SEQ_CST);
                if (__atomic_load_n(&g_tp.gen, __ATOMIC_SEQ_CST) == my_gen &&
                    !__atomic_load_n(&g_tp.shutdown, __ATOMIC_ACQUIRE)) {
                    pthread_cond_wait(&g_tp.cv_start, &g_tp.lock);
                }
                __atomic_sub_fetch(&g_tp.sleeping_workers, 1, __ATOMIC_SEQ_CST);
                pthread_mutex_unlock(&g_tp.lock);
            }
        }
        if (__atomic_load_n(&g_tp.shutdown, __ATOMIC_ACQUIRE)) return NULL;
        my_gen = __atomic_load_n(&g_tp.gen, __ATOMIC_ACQUIRE);
        tp_run_worker_body(tid);
        __atomic_sub_fetch(&g_tp.active_workers, 1, __ATOMIC_RELEASE);
    }
}

static void tp_init(int n_threads) {
    long hw = sysconf(_SC_NPROCESSORS_ONLN);
    if (n_threads <= 0) n_threads = (hw > 16) ? 16 : (int)(hw > 0 ? hw : 4);
    if (n_threads > MAX_THREADS) n_threads = MAX_THREADS;
    if (n_threads < 1) n_threads = 1;
    memset(&g_tp, 0, sizeof(g_tp));
    g_tp.n_threads = n_threads;
    pthread_mutex_init(&g_tp.lock, NULL);
    pthread_cond_init(&g_tp.cv_start, NULL);
    for (int i = 1; i < n_threads; ++i) {
        pthread_create(&g_tp.handles[i], NULL, tp_worker_proc, (void *)(intptr_t)i);
    }
}

static void tp_parallel_for(int n_items, int chunk, ParallelFn fn, void *ctx) {
    if (n_items <= 0) return;
    if (g_tp.n_threads <= 1 || n_items <= chunk) {
        fn(0, 0, n_items, ctx);
        return;
    }
    g_tp.fn = fn;
    g_tp.ctx = ctx;
    g_tp.total_items = n_items;
    g_tp.chunk_size = chunk > 0 ? chunk : 1;
    __atomic_store_n(&g_tp.next_idx, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&g_tp.active_workers, g_tp.n_threads - 1, __ATOMIC_RELAXED);
    __atomic_add_fetch(&g_tp.gen, 1, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&g_tp.sleeping_workers, __ATOMIC_SEQ_CST) > 0) {
        pthread_mutex_lock(&g_tp.lock);
        pthread_cond_broadcast(&g_tp.cv_start);
        pthread_mutex_unlock(&g_tp.lock);
    }
    tp_run_worker_body(0);
    while (__atomic_load_n(&g_tp.active_workers, __ATOMIC_ACQUIRE) > 0) cpu_pause();
}

static void tp_destroy(void) {
    if (g_tp.n_threads <= 1) return;
    pthread_mutex_lock(&g_tp.lock);
    __atomic_store_n(&g_tp.shutdown, 1, __ATOMIC_SEQ_CST);
    pthread_cond_broadcast(&g_tp.cv_start);
    pthread_mutex_unlock(&g_tp.lock);
    for (int i = 1; i < g_tp.n_threads; ++i) pthread_join(g_tp.handles[i], NULL);
    pthread_cond_destroy(&g_tp.cv_start);
    pthread_mutex_destroy(&g_tp.lock);
}
#endif

/* =========================================================================
 * 1. Binary Format (.glnc), Exact IEEE-754 FP16 Table & Lookup Tables
 * ========================================================================= */
enum {
    KIND_FP16_RAW = 0,
    KIND_SINUSOID = 1,
    KIND_HN_HEAD_ONLY = 2,
    KIND_PACKED_BLAT = 3,
    KIND_PACKED_HN_SPLIT = 4
};

enum {
    SCH_TRIT5 = 0,
    SCH_QUINT3 = 1,
    SCH_BIT3 = 2,
    SCH_BIT4 = 3,
    SCH_BIT5 = 4
};

static const int BYTES_PER_BUBBLE[5] = {13, 22, 24, 32, 40};

#pragma pack(push, 1)
typedef struct {
    char magic[4];
    uint32_t version;
    uint32_t n_tensors;
    uint32_t n_vocab;
    uint32_t n_mels;
    uint32_t audio_ctx;
    uint32_t audio_state;
    uint32_t audio_head;
    uint32_t audio_layer;
    uint32_t text_ctx;
    uint32_t text_layer;
    uint64_t mel_offset;
    uint64_t vocab_offset;
    uint32_t reserved;
} GlncHeader;

typedef struct {
    char name[64];
    uint32_t kind, d0, d1, d2, r, bs, scheme, pad;
    uint64_t data_offset, data_bytes;
    uint8_t reserved[16];
} GlncTensorDir;
#pragma pack(pop)

static int8_t LUT_TRIT5[256][5];
static uint64_t LUT_TRIT5_U64[256];
static int8_t LUT_QUINT3[256][3];
static uint32_t LUT_QUINT3_U32[256];

#ifndef GLN_SIMD_AVX2
static float FP16_LUT[65536];

static float fp16_bits_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}
#endif

static inline float fp16_to_f32(uint16_t h) {
#ifdef GLN_SIMD_AVX2
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
#else
    return FP16_LUT[h];
#endif
}

static void init_luts(void) {
    memset(LUT_TRIT5, 0, sizeof(LUT_TRIT5));
    memset(LUT_TRIT5_U64, 0, sizeof(LUT_TRIT5_U64));
    memset(LUT_QUINT3, 0, sizeof(LUT_QUINT3));
    memset(LUT_QUINT3_U32, 0, sizeof(LUT_QUINT3_U32));
    for (int i = 0; i < 243; ++i) {
        int v = i;
        uint8_t tmp[8] = {0};
        for (int j = 0; j < 5; ++j) {
            int8_t d = (int8_t)((v % 3) - 1);
            LUT_TRIT5[i][j] = d;
            tmp[j] = (uint8_t)d;
            v /= 3;
        }
        memcpy(&LUT_TRIT5_U64[i], tmp, 8);
    }
    for (int i = 0; i < 125; ++i) {
        int v = i;
        uint8_t tmp[4] = {0};
        for (int j = 0; j < 3; ++j) {
            int8_t d = (int8_t)((v % 5) - 2);
            LUT_QUINT3[i][j] = d;
            tmp[j] = (uint8_t)d;
            v /= 5;
        }
        memcpy(&LUT_QUINT3_U32[i], tmp, 4);
    }
#ifndef GLN_SIMD_AVX2
    for (int h = 0; h < 65536; ++h) FP16_LUT[h] = fp16_bits_to_f32((uint16_t)h);
#endif
}

/* =========================================================================
 * Vector Math Helpers (AVX2 / NEON / Scalar)
 * ========================================================================= */
static inline float gelu_scalar(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
}

#ifdef GLN_SIMD_AVX2
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static inline __m256 exp256_ps(__m256 x) {
    const __m256 lo = _mm256_set1_ps(-87.33654475f);
    const __m256 hi = _mm256_set1_ps(88.3762626647949f);
    x = _mm256_max_ps(lo, _mm256_min_ps(hi, x));
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, ln2_hi, x);
    r = _mm256_fnmadd_ps(fx, ln2_lo, r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    __m256i emm0 = _mm256_add_epi32(_mm256_cvttps_epi32(fx), _mm256_set1_epi32(0x7f));
    __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(emm0, 23));
    return _mm256_mul_ps(p, pow2n);
}

static inline __m256 gelu256_ps(__m256 x) {
    const __m256 inv_sqrt2 = _mm256_set1_ps(0.7071067811865475244f);
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 half = _mm256_set1_ps(0.5f);
    __m256 z = _mm256_mul_ps(x, inv_sqrt2);
    __m256 sign = _mm256_and_ps(z, sign_mask);
    __m256 az = _mm256_andnot_ps(sign_mask, z);
    __m256 t = _mm256_div_ps(one, _mm256_fmadd_ps(_mm256_set1_ps(0.3275911f), az, one));
    __m256 poly = _mm256_set1_ps(1.061405429f);
    poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(-1.453152027f));
    poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(1.421413741f));
    poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(-0.284496736f));
    poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(0.254829592f));
    poly = _mm256_mul_ps(poly, t);
    __m256 neg_z2 = _mm256_sub_ps(_mm256_setzero_ps(), _mm256_mul_ps(az, az));
    __m256 erf_az = _mm256_fnmadd_ps(poly, exp256_ps(neg_z2), one);
    __m256 erf_z = _mm256_or_ps(erf_az, sign);
    return _mm256_mul_ps(half, _mm256_mul_ps(x, _mm256_add_ps(one, erf_z)));
}
#elif defined(GLN_SIMD_NEON)
static inline float32x4_t exp_f32x4(float32x4_t x) {
    x = vmaxq_f32(vdupq_n_f32(-87.33654475f), vminq_f32(vdupq_n_f32(88.3762626647949f), x));
    float32x4_t fx = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.44269504088896341f)));
    float32x4_t r = vfmsq_f32(x, fx, vdupq_n_f32(0.693359375f));
    r = vfmsq_f32(r, fx, vdupq_n_f32(-2.12194440e-4f));
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    p = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1.0f)), p, vmulq_f32(r, r));
    int32x4_t emm0 = vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(0x7f));
    float32x4_t pow2n = vreinterpretq_f32_s32(vshlq_n_s32(emm0, 23));
    return vmulq_f32(p, pow2n);
}

static inline float32x4_t gelu_f32x4(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t z = vmulq_f32(x, vdupq_n_f32(0.7071067811865475244f));
    uint32x4_t sign = vandq_u32(vreinterpretq_u32_f32(z), vdupq_n_u32(0x80000000u));
    float32x4_t az = vabsq_f32(z);
    float32x4_t t = vdivq_f32(one, vfmaq_f32(one, vdupq_n_f32(0.3275911f), az));
    float32x4_t poly = vdupq_n_f32(1.061405429f);
    poly = vfmaq_f32(vdupq_n_f32(-1.453152027f), poly, t);
    poly = vfmaq_f32(vdupq_n_f32(1.421413741f), poly, t);
    poly = vfmaq_f32(vdupq_n_f32(-0.284496736f), poly, t);
    poly = vfmaq_f32(vdupq_n_f32(0.254829592f), poly, t);
    poly = vmulq_f32(poly, t);
    float32x4_t erf_az = vfmsq_f32(one, poly, exp_f32x4(vnegq_f32(vmulq_f32(az, az))));
    float32x4_t erf_z = vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(erf_az), sign));
    return vmulq_f32(vdupq_n_f32(0.5f), vmulq_f32(x, vaddq_f32(one, erf_z)));
}
#elif defined(GLN_SIMD_WASM)
static inline float hsum_v128_f32(v128_t v) {
    v128_t s = wasm_f32x4_add(v, wasm_i32x4_shuffle(v, v, 2, 3, 0, 1));
    s = wasm_f32x4_add(s, wasm_i32x4_shuffle(s, s, 1, 0, 3, 2));
    return wasm_f32x4_extract_lane(s, 0);
}

static inline v128_t exp_v128_f32(v128_t x) {
    x = wasm_f32x4_max(wasm_f32x4_splat(-87.33654475f), wasm_f32x4_min(wasm_f32x4_splat(88.3762626647949f), x));
    v128_t fx = wasm_f32x4_nearest(wasm_f32x4_mul(x, wasm_f32x4_splat(1.44269504088896341f)));
    v128_t r = wasm_f32x4_sub(x, wasm_f32x4_mul(fx, wasm_f32x4_splat(0.693359375f)));
    r = wasm_f32x4_sub(r, wasm_f32x4_mul(fx, wasm_f32x4_splat(-2.12194440e-4f)));
    v128_t p = wasm_f32x4_splat(1.9875691500e-4f);
    p = wasm_f32x4_add(wasm_f32x4_mul(p, r), wasm_f32x4_splat(1.3981999507e-3f));
    p = wasm_f32x4_add(wasm_f32x4_mul(p, r), wasm_f32x4_splat(8.3334519073e-3f));
    p = wasm_f32x4_add(wasm_f32x4_mul(p, r), wasm_f32x4_splat(4.1665795894e-2f));
    p = wasm_f32x4_add(wasm_f32x4_mul(p, r), wasm_f32x4_splat(1.6666665459e-1f));
    p = wasm_f32x4_add(wasm_f32x4_mul(p, r), wasm_f32x4_splat(5.0000001201e-1f));
    p = wasm_f32x4_add(wasm_f32x4_mul(p, wasm_f32x4_mul(r, r)), wasm_f32x4_add(r, wasm_f32x4_splat(1.0f)));
    v128_t emm0 = wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(fx), wasm_i32x4_splat(0x7f));
    v128_t pow2n = wasm_i32x4_shl(emm0, 23);
    return wasm_f32x4_mul(p, pow2n);
}

static inline v128_t gelu_v128_f32(v128_t x) {
    const v128_t one = wasm_f32x4_splat(1.0f);
    v128_t z = wasm_f32x4_mul(x, wasm_f32x4_splat(0.7071067811865475244f));
    v128_t sign = wasm_v128_and(z, wasm_i32x4_splat((int32_t)0x80000000u));
    v128_t az = wasm_f32x4_abs(z);
    v128_t t = wasm_f32x4_div(one, wasm_f32x4_add(wasm_f32x4_mul(wasm_f32x4_splat(0.3275911f), az), one));
    v128_t poly = wasm_f32x4_splat(1.061405429f);
    poly = wasm_f32x4_add(wasm_f32x4_mul(poly, t), wasm_f32x4_splat(-1.453152027f));
    poly = wasm_f32x4_add(wasm_f32x4_mul(poly, t), wasm_f32x4_splat(1.421413741f));
    poly = wasm_f32x4_add(wasm_f32x4_mul(poly, t), wasm_f32x4_splat(-0.284496736f));
    poly = wasm_f32x4_add(wasm_f32x4_mul(poly, t), wasm_f32x4_splat(0.254829592f));
    poly = wasm_f32x4_mul(poly, t);
    v128_t erf_az = wasm_f32x4_sub(one, wasm_f32x4_mul(poly, exp_v128_f32(wasm_f32x4_neg(wasm_f32x4_mul(az, az)))));
    v128_t erf_z = wasm_v128_or(erf_az, sign);
    return wasm_f32x4_mul(wasm_f32x4_splat(0.5f), wasm_f32x4_mul(x, wasm_f32x4_add(one, erf_z)));
}
#endif

typedef struct {
    uint32_t kind, d0, d1, d2, r, bs, scheme, pad;
    const uint8_t *raw;
    const uint16_t *A_scale_fp16;
    const int8_t   *A_Q;
    const uint16_t *B_scale_fp16;
    const int8_t   *B_Q;
    const uint16_t *step_fp16;
    const uint8_t  *packed;
    float *f32_1d;
    float sin_base;
} TensorView;

static inline size_t align_up(size_t x, size_t a) { return (x + a - 1) & ~(a - 1); }

static void parse_tensor_view(TensorView *tv, const GlncTensorDir *dir, const uint8_t *buf) {
    memset(tv, 0, sizeof(*tv));
    tv->kind = dir->kind;
    tv->d0 = dir->d0; tv->d1 = dir->d1; tv->d2 = dir->d2;
    tv->r = dir->r; tv->bs = dir->bs; tv->scheme = dir->scheme; tv->pad = dir->pad;
    tv->raw = buf + dir->data_offset;

    if (tv->kind == KIND_FP16_RAW) {
        if (tv->d1 == 1 && tv->d2 == 1) {
            tv->f32_1d = (float *)aligned_alloc64(tv->d0 * sizeof(float));
            const uint16_t *src = (const uint16_t *)tv->raw;
            for (uint32_t i = 0; i < tv->d0; ++i) tv->f32_1d[i] = fp16_to_f32(src[i]);
        }
    } else if (tv->kind == KIND_SINUSOID) {
        memcpy(&tv->sin_base, tv->raw, sizeof(float));
    } else if (tv->kind == KIND_HN_HEAD_ONLY) {
        size_t sc_bytes = align_up((size_t)tv->r * 2, 4);
        size_t fa_bytes = sc_bytes + (size_t)tv->r * tv->d0;
        tv->A_scale_fp16 = (const uint16_t *)tv->raw;
        tv->A_Q = (const int8_t *)(tv->raw + sc_bytes);
        tv->B_scale_fp16 = (const uint16_t *)(tv->raw + fa_bytes);
        tv->B_Q = (const int8_t *)(tv->raw + fa_bytes + sc_bytes);
    } else if (tv->kind == KIND_PACKED_BLAT) {
        size_t n_elems = (size_t)tv->d0 * tv->d1 * tv->d2;
        size_t n_blocks = (n_elems + tv->pad) / tv->bs;
        size_t st_bytes = align_up(n_blocks * 2, 16);
        tv->step_fp16 = (const uint16_t *)tv->raw;
        tv->packed = tv->raw + st_bytes;
    } else if (tv->kind == KIND_PACKED_HN_SPLIT) {
        size_t sc_bytes = align_up((size_t)tv->r * 2, 4);
        size_t fa_bytes = align_up(sc_bytes + (size_t)tv->r * tv->d0, 16);
        size_t fb_bytes = align_up(sc_bytes + (size_t)tv->r * tv->d1, 16);
        size_t n_elems = (size_t)tv->d0 * tv->d1;
        size_t n_blocks = (n_elems + tv->pad) / tv->bs;
        size_t st_bytes = align_up(n_blocks * 2, 16);
        tv->A_scale_fp16 = (const uint16_t *)tv->raw;
        tv->A_Q = (const int8_t *)(tv->raw + sc_bytes);
        tv->B_scale_fp16 = (const uint16_t *)(tv->raw + fa_bytes);
        tv->B_Q = (const int8_t *)(tv->raw + fa_bytes + sc_bytes);
        tv->step_fp16 = (const uint16_t *)(tv->raw + fa_bytes + fb_bytes);
        tv->packed = tv->raw + fa_bytes + fb_bytes + st_bytes;
    }
}

/* =========================================================================
 * 2. Model Container
 * ========================================================================= */
typedef struct {
    TensorView attn_ln_w, attn_ln_b;
    TensorView q_w, q_b, k_w, v_w, v_b, out_w, out_b;
    TensorView cross_ln_w, cross_ln_b;
    TensorView cq_w, cq_b, ck_w, cv_w, cv_b, cout_w, cout_b;
    TensorView mlp_ln_w, mlp_ln_b;
    TensorView mlp0_w, mlp0_b, mlp2_w, mlp2_b;
} BlockWeights;

typedef struct {
    uint8_t *file_buf;
    size_t file_bytes;
    GlncHeader hdr;
    const float *mel_filters;
    const uint32_t *vocab_off;
    const char *vocab_bytes;

    TensorView conv1_w, conv1_b, conv2_w, conv2_b;
    TensorView enc_pos, enc_ln_w, enc_ln_b;
    BlockWeights enc_blocks[4];

    TensorView tok_emb, dec_pos, dec_ln_w, dec_ln_b;
    BlockWeights dec_blocks[4];
} WhisperModel;

static const GlncTensorDir *find_dir(const GlncTensorDir *dirs, uint32_t n, const char *name) {
    for (uint32_t i = 0; i < n; ++i) {
        if (strcmp(dirs[i].name, name) == 0) return &dirs[i];
    }
    fprintf(stderr, "FATAL: Missing tensor '%s'\n", name);
    exit(1);
}

static TensorView load_tv(const GlncTensorDir *dirs, uint32_t n, const uint8_t *buf, const char *name) {
    TensorView tv;
    parse_tensor_view(&tv, find_dir(dirs, n, name), buf);
    return tv;
}

static void free_tv(TensorView *tv) {
    if (tv->f32_1d) { aligned_free64(tv->f32_1d); tv->f32_1d = NULL; }
}

static void free_block_weights(BlockWeights *bw) {
    free_tv(&bw->attn_ln_w); free_tv(&bw->attn_ln_b);
    free_tv(&bw->q_w); free_tv(&bw->q_b); free_tv(&bw->k_w);
    free_tv(&bw->v_w); free_tv(&bw->v_b); free_tv(&bw->out_w); free_tv(&bw->out_b);
    free_tv(&bw->cross_ln_w); free_tv(&bw->cross_ln_b);
    free_tv(&bw->cq_w); free_tv(&bw->cq_b); free_tv(&bw->ck_w);
    free_tv(&bw->cv_w); free_tv(&bw->cv_b); free_tv(&bw->cout_w); free_tv(&bw->cout_b);
    free_tv(&bw->mlp_ln_w); free_tv(&bw->mlp_ln_b);
    free_tv(&bw->mlp0_w); free_tv(&bw->mlp0_b); free_tv(&bw->mlp2_w); free_tv(&bw->mlp2_b);
}

static void free_model(WhisperModel *m) {
    free_tv(&m->conv1_w); free_tv(&m->conv1_b); free_tv(&m->conv2_w); free_tv(&m->conv2_b);
    free_tv(&m->enc_pos); free_tv(&m->enc_ln_w); free_tv(&m->enc_ln_b);
    free_tv(&m->tok_emb); free_tv(&m->dec_pos); free_tv(&m->dec_ln_w); free_tv(&m->dec_ln_b);
    for (int i = 0; i < 4; ++i) {
        free_block_weights(&m->enc_blocks[i]);
        free_block_weights(&m->dec_blocks[i]);
    }
    if (m->file_buf) { aligned_free64(m->file_buf); m->file_buf = NULL; }
    memset(m, 0, sizeof(*m));
}

static int init_model_from_buf(WhisperModel *m, const char *label) {
    if (!m->file_buf || m->file_bytes < sizeof(GlncHeader)) {
        fprintf(stderr, "Invalid model buffer in %s\n", label);
        return -1;
    }
    memcpy(&m->hdr, m->file_buf, sizeof(GlncHeader));
    if (memcmp(m->hdr.magic, "GLNC", 4) != 0) {
        fprintf(stderr, "Bad magic in %s\n", label);
        return -1;
    }

    const GlncTensorDir *dirs = (const GlncTensorDir *)(m->file_buf + sizeof(GlncHeader));
    uint32_t nt = m->hdr.n_tensors;
    const uint8_t *b = m->file_buf;

    m->mel_filters = (const float *)(b + m->hdr.mel_offset);
    m->vocab_off = (const uint32_t *)(b + m->hdr.vocab_offset);
    m->vocab_bytes = (const char *)(b + m->hdr.vocab_offset + (size_t)(m->hdr.n_vocab + 1) * sizeof(uint32_t));

    m->conv1_w = load_tv(dirs, nt, b, "encoder.conv1.weight");
    m->conv1_b = load_tv(dirs, nt, b, "encoder.conv1.bias");
    m->conv2_w = load_tv(dirs, nt, b, "encoder.conv2.weight");
    m->conv2_b = load_tv(dirs, nt, b, "encoder.conv2.bias");
    m->enc_pos = load_tv(dirs, nt, b, "encoder.positional_embedding");
    m->enc_ln_w = load_tv(dirs, nt, b, "encoder.ln_post.weight");
    m->enc_ln_b = load_tv(dirs, nt, b, "encoder.ln_post.bias");

    char nm[96];
    for (int i = 0; i < 4; ++i) {
        BlockWeights *bw = &m->enc_blocks[i];
        snprintf(nm, sizeof(nm), "encoder.blocks.%d.attn_ln.weight", i); bw->attn_ln_w = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "encoder.blocks.%d.attn_ln.bias", i);   bw->attn_ln_b = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "encoder.blocks.%d.attn.query.weight", i); bw->q_w = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "encoder.blocks.%d.attn.query.bias", i);   bw->q_b = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "encoder.blocks.%d.attn.key.weight", i);   bw->k_w = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "encoder.blocks.%d.attn.value.weight", i); bw->v_w = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "encoder.blocks.%d.attn.value.bias", i);   bw->v_b = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "encoder.blocks.%d.attn.out.weight", i);   bw->out_w = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "encoder.blocks.%d.attn.out.bias", i);     bw->out_b = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "encoder.blocks.%d.mlp_ln.weight", i);  bw->mlp_ln_w = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "encoder.blocks.%d.mlp_ln.bias", i);    bw->mlp_ln_b = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "encoder.blocks.%d.mlp.0.weight", i);   bw->mlp0_w = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "encoder.blocks.%d.mlp.0.bias", i);     bw->mlp0_b = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "encoder.blocks.%d.mlp.2.weight", i);   bw->mlp2_w = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "encoder.blocks.%d.mlp.2.bias", i);     bw->mlp2_b = load_tv(dirs, nt, b, nm);
    }

    m->tok_emb = load_tv(dirs, nt, b, "decoder.token_embedding.weight");
    m->dec_pos = load_tv(dirs, nt, b, "decoder.positional_embedding");
    m->dec_ln_w = load_tv(dirs, nt, b, "decoder.ln.weight");
    m->dec_ln_b = load_tv(dirs, nt, b, "decoder.ln.bias");

    for (int i = 0; i < 4; ++i) {
        BlockWeights *bw = &m->dec_blocks[i];
        snprintf(nm, sizeof(nm), "decoder.blocks.%d.attn_ln.weight", i); bw->attn_ln_w = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "decoder.blocks.%d.attn_ln.bias", i);   bw->attn_ln_b = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "decoder.blocks.%d.attn.query.weight", i); bw->q_w = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "decoder.blocks.%d.attn.query.bias", i);   bw->q_b = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "decoder.blocks.%d.attn.key.weight", i);   bw->k_w = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "decoder.blocks.%d.attn.value.weight", i); bw->v_w = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "decoder.blocks.%d.attn.value.bias", i);   bw->v_b = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "decoder.blocks.%d.attn.out.weight", i);   bw->out_w = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "decoder.blocks.%d.attn.out.bias", i);     bw->out_b = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "decoder.blocks.%d.cross_attn_ln.weight", i); bw->cross_ln_w = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "decoder.blocks.%d.cross_attn_ln.bias", i);   bw->cross_ln_b = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "decoder.blocks.%d.cross_attn.query.weight", i); bw->cq_w = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "decoder.blocks.%d.cross_attn.query.bias", i);   bw->cq_b = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "decoder.blocks.%d.cross_attn.key.weight", i);   bw->ck_w = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "decoder.blocks.%d.cross_attn.value.weight", i); bw->cv_w = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "decoder.blocks.%d.cross_attn.value.bias", i);   bw->cv_b = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "decoder.blocks.%d.cross_attn.out.weight", i);   bw->cout_w = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "decoder.blocks.%d.cross_attn.out.bias", i);     bw->cout_b = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "decoder.blocks.%d.mlp_ln.weight", i);  bw->mlp_ln_w = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "decoder.blocks.%d.mlp_ln.bias", i);    bw->mlp_ln_b = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "decoder.blocks.%d.mlp.0.weight", i);   bw->mlp0_w = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "decoder.blocks.%d.mlp.0.bias", i);     bw->mlp0_b = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "decoder.blocks.%d.mlp.2.weight", i);   bw->mlp2_w = load_tv(dirs, nt, b, nm);
        snprintf(nm, sizeof(nm), "decoder.blocks.%d.mlp.2.bias", i);     bw->mlp2_b = load_tv(dirs, nt, b, nm);
    }
    return 0;
}

#ifndef __EMSCRIPTEN__
static int load_model(WhisperModel *m, const char *path) {
    memset(m, 0, sizeof(*m));
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); return -1; }
    fseek(f, 0, SEEK_END);
    m->file_bytes = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    m->file_buf = (uint8_t *)aligned_alloc64(m->file_bytes);
    if (!m->file_buf || fread(m->file_buf, 1, m->file_bytes, f) != m->file_bytes) {
        fclose(f);
        free_model(m);
        return -1;
    }
    fclose(f);
    if (init_model_from_buf(m, path) != 0) { free_model(m); return -1; }
    return 0;
}
#endif

/* =========================================================================
 * 3. Bubble-64 Unpacking & Fused Dot-Product / GEMM Kernels
 * ========================================================================= */
static inline void unpack_bubble64_i8(uint32_t scheme, const uint8_t *src, int8_t *dst) {
    if (scheme == SCH_TRIT5) {
        for (int g = 0; g < 13; ++g) memcpy(dst + g * 5, &LUT_TRIT5_U64[src[g]], 8);
    } else if (scheme == SCH_QUINT3) {
        for (int g = 0; g < 22; ++g) memcpy(dst + g * 3, &LUT_QUINT3_U32[src[g]], 4);
    } else if (scheme == SCH_BIT3) {
        for (int g = 0; g < 8; ++g) {
            uint32_t b = (uint32_t)src[g * 3] | ((uint32_t)src[g * 3 + 1] << 8) | ((uint32_t)src[g * 3 + 2] << 16);
            dst[g * 8 + 0] = (int8_t)((b & 7u) - 3);
            dst[g * 8 + 1] = (int8_t)(((b >> 3) & 7u) - 3);
            dst[g * 8 + 2] = (int8_t)(((b >> 6) & 7u) - 3);
            dst[g * 8 + 3] = (int8_t)(((b >> 9) & 7u) - 3);
            dst[g * 8 + 4] = (int8_t)(((b >> 12) & 7u) - 3);
            dst[g * 8 + 5] = (int8_t)(((b >> 15) & 7u) - 3);
            dst[g * 8 + 6] = (int8_t)(((b >> 18) & 7u) - 3);
            dst[g * 8 + 7] = (int8_t)(((b >> 21) & 7u) - 3);
        }
    } else if (scheme == SCH_BIT4) {
#ifdef GLN_SIMD_AVX2
        const __m256i mask = _mm256_set1_epi8(0x0F);
        const __m256i seven = _mm256_set1_epi8(7);
        __m256i p = _mm256_loadu_si256((const __m256i *)src);
        __m256i lo = _mm256_sub_epi8(_mm256_and_si256(p, mask), seven);
        __m256i hi = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(p, 4), mask), seven);
        __m256i a0 = _mm256_unpacklo_epi8(lo, hi);
        __m256i a1 = _mm256_unpackhi_epi8(lo, hi);
        __m256i r0 = _mm256_permute2x128_si256(a0, a1, 0x20);
        __m256i r1 = _mm256_permute2x128_si256(a0, a1, 0x31);
        _mm256_storeu_si256((__m256i *)dst, r0);
        _mm256_storeu_si256((__m256i *)(dst + 32), r1);
#elif defined(GLN_SIMD_NEON)
        const uint8x16_t mask = vdupq_n_u8(0x0F);
        const int8x16_t seven = vdupq_n_s8(7);
        for (int blk = 0; blk < 2; ++blk) {
            uint8x16_t p = vld1q_u8(src + blk * 16);
            int8x16x2_t pair;
            pair.val[0] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p, mask)), seven);
            pair.val[1] = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p, 4)), seven);
            vst2q_s8(dst + blk * 32, pair);
        }
#elif defined(GLN_SIMD_WASM)
        const v128_t mask = wasm_u8x16_splat(0x0F);
        const v128_t seven = wasm_i8x16_splat(7);
        for (int blk = 0; blk < 2; ++blk) {
            v128_t p = wasm_v128_load(src + blk * 16);
            v128_t lo = wasm_i8x16_sub(wasm_v128_and(p, mask), seven);
            v128_t hi = wasm_i8x16_sub(wasm_u8x16_shr(p, 4), seven);
            v128_t r0 = wasm_i8x16_shuffle(lo, hi, 0,16, 1,17, 2,18, 3,19, 4,20, 5,21, 6,22, 7,23);
            v128_t r1 = wasm_i8x16_shuffle(lo, hi, 8,24, 9,25, 10,26, 11,27, 12,28, 13,29, 14,30, 15,31);
            wasm_v128_store(dst + blk * 32 + 0, r0);
            wasm_v128_store(dst + blk * 32 + 16, r1);
        }
#else
        for (int j = 0; j < 32; ++j) {
            uint8_t b = src[j];
            dst[2 * j + 0] = (int8_t)((b & 0x0Fu) - 7);
            dst[2 * j + 1] = (int8_t)((b >> 4) - 7);
        }
#endif
    } else {
        for (int g = 0; g < 8; ++g) {
            const uint8_t *p = src + g * 5;
            uint64_t b = (uint64_t)p[0] | ((uint64_t)p[1] << 8) | ((uint64_t)p[2] << 16)
                       | ((uint64_t)p[3] << 24) | ((uint64_t)p[4] << 32);
            for (int j = 0; j < 8; ++j) dst[g * 8 + j] = (int8_t)(((b >> (5 * j)) & 31u) - 15);
        }
    }
}

static inline float dot64_i8_f32(const int8_t *w64, const float *x64) {
#ifdef GLN_SIMD_AVX2
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (int k = 0; k < 64; k += 16) {
        __m128i w0 = _mm_loadl_epi64((const __m128i *)(w64 + k));
        __m128i w1 = _mm_loadl_epi64((const __m128i *)(w64 + k + 8));
        __m256 wf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w0));
        __m256 wf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w1));
        acc0 = _mm256_fmadd_ps(wf0, _mm256_loadu_ps(x64 + k), acc0);
        acc1 = _mm256_fmadd_ps(wf1, _mm256_loadu_ps(x64 + k + 8), acc1);
    }
    return hsum256_ps(_mm256_add_ps(acc0, acc1));
#elif defined(GLN_SIMD_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (int k = 0; k < 64; k += 8) {
        int16x8_t w16 = vmovl_s8(vld1_s8(w64 + k));
        float32x4_t wf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w16)));
        float32x4_t wf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w16)));
        acc0 = vfmaq_f32(acc0, wf0, vld1q_f32(x64 + k));
        acc1 = vfmaq_f32(acc1, wf1, vld1q_f32(x64 + k + 4));
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
#elif defined(GLN_SIMD_WASM)
    v128_t acc0 = wasm_f32x4_splat(0.0f);
    v128_t acc1 = wasm_f32x4_splat(0.0f);
    for (int k = 0; k < 64; k += 8) {
        v128_t w16 = wasm_i16x8_extend_low_i8x16(wasm_v128_load64_zero(w64 + k));
        v128_t wf0 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(w16));
        v128_t wf1 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(w16));
        acc0 = wasm_f32x4_add(acc0, wasm_f32x4_mul(wf0, wasm_v128_load(x64 + k)));
        acc1 = wasm_f32x4_add(acc1, wasm_f32x4_mul(wf1, wasm_v128_load(x64 + k + 4)));
    }
    return hsum_v128_f32(wasm_f32x4_add(acc0, acc1));
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int k = 0; k < 64; k += 4) {
        s0 += (float)w64[k + 0] * x64[k + 0];
        s1 += (float)w64[k + 1] * x64[k + 1];
        s2 += (float)w64[k + 2] * x64[k + 2];
        s3 += (float)w64[k + 3] * x64[k + 3];
    }
    return (s0 + s1) + (s2 + s3);
#endif
}

static inline void unpack_row_f32(const TensorView *tv, int row, float *dst, int N) {
    if (tv->kind == KIND_FP16_RAW) {
        const uint16_t *src = ((const uint16_t *)tv->raw) + (size_t)row * N;
#ifdef GLN_SIMD_AVX2
        for (int j = 0; j < N; j += 8) {
            __m128i h = _mm_loadu_si128((const __m128i *)(src + j));
            _mm256_storeu_ps(dst + j, _mm256_cvtph_ps(h));
        }
#else
        for (int j = 0; j < N; ++j) dst[j] = fp16_to_f32(src[j]);
#endif
        return;
    }
    int nb_row = N / 64;
    int bpb = BYTES_PER_BUBBLE[tv->scheme];
    const uint16_t *st_row = tv->step_fp16 + (size_t)row * nb_row;
    const uint8_t *pk_row = tv->packed + (size_t)row * nb_row * bpb;
    int8_t w64[72];
    for (int b = 0; b < nb_row; ++b) {
        unpack_bubble64_i8(tv->scheme, pk_row + b * bpb, w64);
        float sc_f = fp16_to_f32(st_row[b]);
        float *out = dst + b * 64;
#ifdef GLN_SIMD_AVX2
        __m256 sc = _mm256_set1_ps(sc_f);
        for (int k = 0; k < 64; k += 8) {
            __m128i wi = _mm_loadl_epi64((const __m128i *)(w64 + k));
            __m256 wf = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wi)), sc);
            _mm256_storeu_ps(out + k, wf);
        }
#elif defined(GLN_SIMD_NEON)
        float32x4_t sc = vdupq_n_f32(sc_f);
        for (int k = 0; k < 64; k += 8) {
            int16x8_t w16 = vmovl_s8(vld1_s8(w64 + k));
            vst1q_f32(out + k + 0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w16))), sc));
            vst1q_f32(out + k + 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w16))), sc));
        }
#elif defined(GLN_SIMD_WASM)
        v128_t sc = wasm_f32x4_splat(sc_f);
        for (int k = 0; k < 64; k += 8) {
            v128_t w16 = wasm_i16x8_extend_low_i8x16(wasm_v128_load64_zero(w64 + k));
            wasm_v128_store(out + k + 0, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(w16)), sc));
            wasm_v128_store(out + k + 4, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(w16)), sc));
        }
#else
        for (int k = 0; k < 64; ++k) out[k] = (float)w64[k] * sc_f;
#endif
    }
}

typedef struct {
    const float *X;
    const TensorView *W;
    const float *bias;
    float *Y;
    const float *steep_tmp;
    int M, N, r;
} GemvCtx;

static void gemv_fp16_worker(int tid, int m0, int m1, void *arg) {
    (void)tid;
    GemvCtx *c = (GemvCtx *)arg;
    const uint16_t *wraw = (const uint16_t *)c->W->raw;
    int N = c->N;
    for (int m = m0; m < m1; ++m) {
        const uint16_t *wr = wraw + (size_t)m * N;
#ifdef GLN_SIMD_AVX2
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        for (int j = 0; j < N; j += 16) {
            __m256 wf0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wr + j)));
            __m256 wf1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wr + j + 8)));
            acc0 = _mm256_fmadd_ps(wf0, _mm256_loadu_ps(c->X + j), acc0);
            acc1 = _mm256_fmadd_ps(wf1, _mm256_loadu_ps(c->X + j + 8), acc1);
        }
        float s = hsum256_ps(_mm256_add_ps(acc0, acc1));
#else
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int j = 0;
        for (; j + 3 < N; j += 4) {
            s0 += fp16_to_f32(wr[j + 0]) * c->X[j + 0];
            s1 += fp16_to_f32(wr[j + 1]) * c->X[j + 1];
            s2 += fp16_to_f32(wr[j + 2]) * c->X[j + 2];
            s3 += fp16_to_f32(wr[j + 3]) * c->X[j + 3];
        }
        float s = (s0 + s1) + (s2 + s3);
        for (; j < N; ++j) s += fp16_to_f32(wr[j]) * c->X[j];
#endif
        c->Y[m] = c->bias ? (s + c->bias[m]) : s;
    }
}

static void gemv_packed_worker(int tid, int m0, int m1, void *arg) {
    (void)tid;
    GemvCtx *c = (GemvCtx *)arg;
    const TensorView *W = c->W;
    int M = c->M, N = c->N, r = c->r;
    int nb_row = N / 64;
    int bpb = BYTES_PER_BUBBLE[W->scheme];
    int8_t w64[72];
    for (int m = m0; m < m1; ++m) {
        const uint16_t *st_row = W->step_fp16 + (size_t)m * nb_row;
        const uint8_t *pk_row = W->packed + (size_t)m * nb_row * bpb;
        float sum = c->bias ? c->bias[m] : 0.0f;
        for (int b = 0; b < nb_row; ++b) {
            unpack_bubble64_i8(W->scheme, pk_row + b * bpb, w64);
            sum += dot64_i8_f32(w64, c->X + b * 64) * fp16_to_f32(st_row[b]);
        }
        c->Y[m] = sum;
    }
    if (r > 0) {
        for (int k = 0; k < r; ++k) {
            float tk = c->steep_tmp[k];
            const int8_t *ak = W->A_Q + (size_t)k * M;
            int m = m0;
#ifdef GLN_SIMD_AVX2
            __m256 vtk = _mm256_set1_ps(tk);
            for (; m + 7 < m1; m += 8) {
                __m128i aq = _mm_loadl_epi64((const __m128i *)(ak + m));
                __m256 af = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(aq));
                __m256 yv = _mm256_loadu_ps(c->Y + m);
                _mm256_storeu_ps(c->Y + m, _mm256_fmadd_ps(vtk, af, yv));
            }
#elif defined(GLN_SIMD_NEON)
            float32x4_t vtk = vdupq_n_f32(tk);
            for (; m + 7 < m1; m += 8) {
                int16x8_t a16 = vmovl_s8(vld1_s8(ak + m));
                float32x4_t af0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(a16)));
                float32x4_t af1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(a16)));
                vst1q_f32(c->Y + m + 0, vfmaq_f32(vld1q_f32(c->Y + m + 0), vtk, af0));
                vst1q_f32(c->Y + m + 4, vfmaq_f32(vld1q_f32(c->Y + m + 4), vtk, af1));
            }
#elif defined(GLN_SIMD_WASM)
            v128_t vtk = wasm_f32x4_splat(tk);
            for (; m + 7 < m1; m += 8) {
                v128_t a16 = wasm_i16x8_extend_low_i8x16(wasm_v128_load64_zero(ak + m));
                v128_t af0 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(a16));
                v128_t af1 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(a16));
                wasm_v128_store(c->Y + m + 0, wasm_f32x4_add(wasm_v128_load(c->Y + m + 0), wasm_f32x4_mul(vtk, af0)));
                wasm_v128_store(c->Y + m + 4, wasm_f32x4_add(wasm_v128_load(c->Y + m + 4), wasm_f32x4_mul(vtk, af1)));
            }
#endif
            for (; m < m1; ++m) c->Y[m] += tk * (float)ak[m];
        }
    }
}

typedef struct {
    const float *X;
    const TensorView *W;
    const float *bias;
    const float *B_f32;
    float *Y;
    int T, M, N, r;
} GemmCtx;

static void gemm_tile_worker(int tid, int tile0, int tile1, void *arg) {
    (void)tid;
    GemmCtx *c = (GemmCtx *)arg;
    int T = c->T, M = c->M, N = c->N, r = c->r;
    const TensorView *W = c->W;
    float *W_tile = (float *)aligned_alloc64(16 * (size_t)N * sizeof(float));

    for (int tile = tile0; tile < tile1; ++tile) {
        int m0 = tile * 16;
        int bm = (m0 + 16 <= M) ? 16 : (M - m0);
        for (int i = 0; i < bm; ++i) {
            float *wi = W_tile + (size_t)i * N;
            unpack_row_f32(W, m0 + i, wi, N);
            if (r > 0) {
                for (int k = 0; k < r; ++k) {
                    float aik = (float)W->A_Q[(size_t)k * M + (m0 + i)];
                    const float *bk = c->B_f32 + (size_t)k * N;
#ifdef GLN_SIMD_AVX2
                    __m256 va = _mm256_set1_ps(aik);
                    for (int j = 0; j < N; j += 8) {
                        __m256 wv = _mm256_loadu_ps(wi + j);
                        _mm256_storeu_ps(wi + j, _mm256_fmadd_ps(va, _mm256_loadu_ps(bk + j), wv));
                    }
#elif defined(GLN_SIMD_NEON)
                    float32x4_t va = vdupq_n_f32(aik);
                    for (int j = 0; j < N; j += 4) {
                        vst1q_f32(wi + j, vfmaq_f32(vld1q_f32(wi + j), va, vld1q_f32(bk + j)));
                    }
#elif defined(GLN_SIMD_WASM)
                    v128_t va = wasm_f32x4_splat(aik);
                    for (int j = 0; j < N; j += 4) {
                        wasm_v128_store(wi + j, wasm_f32x4_add(wasm_v128_load(wi + j), wasm_f32x4_mul(va, wasm_v128_load(bk + j))));
                    }
#else
                    for (int j = 0; j < N; ++j) wi[j] += aik * bk[j];
#endif
                }
            }
        }

        int t = 0;
        for (; t + 2 < T; t += 3) {
            const float *x0 = c->X + (size_t)(t + 0) * N;
            const float *x1 = c->X + (size_t)(t + 1) * N;
            const float *x2 = c->X + (size_t)(t + 2) * N;
            float *y0 = c->Y + (size_t)(t + 0) * M + m0;
            float *y1 = c->Y + (size_t)(t + 1) * M + m0;
            float *y2 = c->Y + (size_t)(t + 2) * M + m0;
            int i = 0;
            for (; i + 3 < bm; i += 4) {
                const float *w0 = W_tile + (size_t)(i + 0) * N;
                const float *w1 = W_tile + (size_t)(i + 1) * N;
                const float *w2 = W_tile + (size_t)(i + 2) * N;
                const float *w3 = W_tile + (size_t)(i + 3) * N;
                float b0 = c->bias ? c->bias[m0 + i + 0] : 0.0f;
                float b1 = c->bias ? c->bias[m0 + i + 1] : 0.0f;
                float b2 = c->bias ? c->bias[m0 + i + 2] : 0.0f;
                float b3 = c->bias ? c->bias[m0 + i + 3] : 0.0f;
#ifdef GLN_SIMD_AVX2
                __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
                __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
                __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps(), a22 = _mm256_setzero_ps(), a23 = _mm256_setzero_ps();
                for (int j = 0; j < N; j += 8) {
                    __m256 xv0 = _mm256_loadu_ps(x0 + j);
                    __m256 xv1 = _mm256_loadu_ps(x1 + j);
                    __m256 xv2 = _mm256_loadu_ps(x2 + j);
                    __m256 wv0 = _mm256_loadu_ps(w0 + j);
                    a00 = _mm256_fmadd_ps(xv0, wv0, a00); a10 = _mm256_fmadd_ps(xv1, wv0, a10); a20 = _mm256_fmadd_ps(xv2, wv0, a20);
                    __m256 wv1 = _mm256_loadu_ps(w1 + j);
                    a01 = _mm256_fmadd_ps(xv0, wv1, a01); a11 = _mm256_fmadd_ps(xv1, wv1, a11); a21 = _mm256_fmadd_ps(xv2, wv1, a21);
                    __m256 wv2 = _mm256_loadu_ps(w2 + j);
                    a02 = _mm256_fmadd_ps(xv0, wv2, a02); a12 = _mm256_fmadd_ps(xv1, wv2, a12); a22 = _mm256_fmadd_ps(xv2, wv2, a22);
                    __m256 wv3 = _mm256_loadu_ps(w3 + j);
                    a03 = _mm256_fmadd_ps(xv0, wv3, a03); a13 = _mm256_fmadd_ps(xv1, wv3, a13); a23 = _mm256_fmadd_ps(xv2, wv3, a23);
                }
                y0[i + 0] = hsum256_ps(a00) + b0; y0[i + 1] = hsum256_ps(a01) + b1; y0[i + 2] = hsum256_ps(a02) + b2; y0[i + 3] = hsum256_ps(a03) + b3;
                y1[i + 0] = hsum256_ps(a10) + b0; y1[i + 1] = hsum256_ps(a11) + b1; y1[i + 2] = hsum256_ps(a12) + b2; y1[i + 3] = hsum256_ps(a13) + b3;
                y2[i + 0] = hsum256_ps(a20) + b0; y2[i + 1] = hsum256_ps(a21) + b1; y2[i + 2] = hsum256_ps(a22) + b2; y2[i + 3] = hsum256_ps(a23) + b3;
#elif defined(GLN_SIMD_NEON)
                float32x4_t a00 = vdupq_n_f32(0.0f), a01 = vdupq_n_f32(0.0f), a02 = vdupq_n_f32(0.0f), a03 = vdupq_n_f32(0.0f);
                float32x4_t a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f), a12 = vdupq_n_f32(0.0f), a13 = vdupq_n_f32(0.0f);
                float32x4_t a20 = vdupq_n_f32(0.0f), a21 = vdupq_n_f32(0.0f), a22 = vdupq_n_f32(0.0f), a23 = vdupq_n_f32(0.0f);
                for (int j = 0; j < N; j += 4) {
                    float32x4_t xv0 = vld1q_f32(x0 + j);
                    float32x4_t xv1 = vld1q_f32(x1 + j);
                    float32x4_t xv2 = vld1q_f32(x2 + j);
                    float32x4_t wv0 = vld1q_f32(w0 + j);
                    a00 = vfmaq_f32(a00, xv0, wv0); a10 = vfmaq_f32(a10, xv1, wv0); a20 = vfmaq_f32(a20, xv2, wv0);
                    float32x4_t wv1 = vld1q_f32(w1 + j);
                    a01 = vfmaq_f32(a01, xv0, wv1); a11 = vfmaq_f32(a11, xv1, wv1); a21 = vfmaq_f32(a21, xv2, wv1);
                    float32x4_t wv2 = vld1q_f32(w2 + j);
                    a02 = vfmaq_f32(a02, xv0, wv2); a12 = vfmaq_f32(a12, xv1, wv2); a22 = vfmaq_f32(a22, xv2, wv2);
                    float32x4_t wv3 = vld1q_f32(w3 + j);
                    a03 = vfmaq_f32(a03, xv0, wv3); a13 = vfmaq_f32(a13, xv1, wv3); a23 = vfmaq_f32(a23, xv2, wv3);
                }
                y0[i + 0] = vaddvq_f32(a00) + b0; y0[i + 1] = vaddvq_f32(a01) + b1; y0[i + 2] = vaddvq_f32(a02) + b2; y0[i + 3] = vaddvq_f32(a03) + b3;
                y1[i + 0] = vaddvq_f32(a10) + b0; y1[i + 1] = vaddvq_f32(a11) + b1; y1[i + 2] = vaddvq_f32(a12) + b2; y1[i + 3] = vaddvq_f32(a13) + b3;
                y2[i + 0] = vaddvq_f32(a20) + b0; y2[i + 1] = vaddvq_f32(a21) + b1; y2[i + 2] = vaddvq_f32(a22) + b2; y2[i + 3] = vaddvq_f32(a23) + b3;
#elif defined(GLN_SIMD_WASM)
                v128_t a00 = wasm_f32x4_splat(0.0f), a01 = wasm_f32x4_splat(0.0f), a02 = wasm_f32x4_splat(0.0f), a03 = wasm_f32x4_splat(0.0f);
                v128_t a10 = wasm_f32x4_splat(0.0f), a11 = wasm_f32x4_splat(0.0f), a12 = wasm_f32x4_splat(0.0f), a13 = wasm_f32x4_splat(0.0f);
                v128_t a20 = wasm_f32x4_splat(0.0f), a21 = wasm_f32x4_splat(0.0f), a22 = wasm_f32x4_splat(0.0f), a23 = wasm_f32x4_splat(0.0f);
                for (int j = 0; j < N; j += 4) {
                    v128_t xv0 = wasm_v128_load(x0 + j);
                    v128_t xv1 = wasm_v128_load(x1 + j);
                    v128_t xv2 = wasm_v128_load(x2 + j);
                    v128_t wv0 = wasm_v128_load(w0 + j);
                    a00 = wasm_f32x4_add(a00, wasm_f32x4_mul(xv0, wv0)); a10 = wasm_f32x4_add(a10, wasm_f32x4_mul(xv1, wv0)); a20 = wasm_f32x4_add(a20, wasm_f32x4_mul(xv2, wv0));
                    v128_t wv1 = wasm_v128_load(w1 + j);
                    a01 = wasm_f32x4_add(a01, wasm_f32x4_mul(xv0, wv1)); a11 = wasm_f32x4_add(a11, wasm_f32x4_mul(xv1, wv1)); a21 = wasm_f32x4_add(a21, wasm_f32x4_mul(xv2, wv1));
                    v128_t wv2 = wasm_v128_load(w2 + j);
                    a02 = wasm_f32x4_add(a02, wasm_f32x4_mul(xv0, wv2)); a12 = wasm_f32x4_add(a12, wasm_f32x4_mul(xv1, wv2)); a22 = wasm_f32x4_add(a22, wasm_f32x4_mul(xv2, wv2));
                    v128_t wv3 = wasm_v128_load(w3 + j);
                    a03 = wasm_f32x4_add(a03, wasm_f32x4_mul(xv0, wv3)); a13 = wasm_f32x4_add(a13, wasm_f32x4_mul(xv1, wv3)); a23 = wasm_f32x4_add(a23, wasm_f32x4_mul(xv2, wv3));
                }
                y0[i + 0] = hsum_v128_f32(a00) + b0; y0[i + 1] = hsum_v128_f32(a01) + b1; y0[i + 2] = hsum_v128_f32(a02) + b2; y0[i + 3] = hsum_v128_f32(a03) + b3;
                y1[i + 0] = hsum_v128_f32(a10) + b0; y1[i + 1] = hsum_v128_f32(a11) + b1; y1[i + 2] = hsum_v128_f32(a12) + b2; y1[i + 3] = hsum_v128_f32(a13) + b3;
                y2[i + 0] = hsum_v128_f32(a20) + b0; y2[i + 1] = hsum_v128_f32(a21) + b1; y2[i + 2] = hsum_v128_f32(a22) + b2; y2[i + 3] = hsum_v128_f32(a23) + b3;
#else
                float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
                float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
                float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f;
                for (int j = 0; j < N; ++j) {
                    float xv0 = x0[j], xv1 = x1[j], xv2 = x2[j];
                    float wv0 = w0[j], wv1 = w1[j], wv2 = w2[j], wv3 = w3[j];
                    a00 += xv0 * wv0; a10 += xv1 * wv0; a20 += xv2 * wv0;
                    a01 += xv0 * wv1; a11 += xv1 * wv1; a21 += xv2 * wv1;
                    a02 += xv0 * wv2; a12 += xv1 * wv2; a22 += xv2 * wv2;
                    a03 += xv0 * wv3; a13 += xv1 * wv3; a23 += xv2 * wv3;
                }
                y0[i + 0] = a00 + b0; y0[i + 1] = a01 + b1; y0[i + 2] = a02 + b2; y0[i + 3] = a03 + b3;
                y1[i + 0] = a10 + b0; y1[i + 1] = a11 + b1; y1[i + 2] = a12 + b2; y1[i + 3] = a13 + b3;
                y2[i + 0] = a20 + b0; y2[i + 1] = a21 + b1; y2[i + 2] = a22 + b2; y2[i + 3] = a23 + b3;
#endif
            }
            for (; i < bm; ++i) {
                const float *wi = W_tile + (size_t)i * N;
                float bi = c->bias ? c->bias[m0 + i] : 0.0f;
#ifdef GLN_SIMD_AVX2
                __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps();
                for (int j = 0; j < N; j += 8) {
                    __m256 wv = _mm256_loadu_ps(wi + j);
                    c0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + j), wv, c0);
                    c1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + j), wv, c1);
                    c2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + j), wv, c2);
                }
                y0[i] = hsum256_ps(c0) + bi; y1[i] = hsum256_ps(c1) + bi; y2[i] = hsum256_ps(c2) + bi;
#elif defined(GLN_SIMD_NEON)
                float32x4_t c0 = vdupq_n_f32(0.0f), c1 = vdupq_n_f32(0.0f), c2 = vdupq_n_f32(0.0f);
                for (int j = 0; j < N; j += 4) {
                    float32x4_t wv = vld1q_f32(wi + j);
                    c0 = vfmaq_f32(c0, vld1q_f32(x0 + j), wv);
                    c1 = vfmaq_f32(c1, vld1q_f32(x1 + j), wv);
                    c2 = vfmaq_f32(c2, vld1q_f32(x2 + j), wv);
                }
                y0[i] = vaddvq_f32(c0) + bi; y1[i] = vaddvq_f32(c1) + bi; y2[i] = vaddvq_f32(c2) + bi;
#elif defined(GLN_SIMD_WASM)
                v128_t c0 = wasm_f32x4_splat(0.0f), c1 = wasm_f32x4_splat(0.0f), c2 = wasm_f32x4_splat(0.0f);
                for (int j = 0; j < N; j += 4) {
                    v128_t wv = wasm_v128_load(wi + j);
                    c0 = wasm_f32x4_add(c0, wasm_f32x4_mul(wasm_v128_load(x0 + j), wv));
                    c1 = wasm_f32x4_add(c1, wasm_f32x4_mul(wasm_v128_load(x1 + j), wv));
                    c2 = wasm_f32x4_add(c2, wasm_f32x4_mul(wasm_v128_load(x2 + j), wv));
                }
                y0[i] = hsum_v128_f32(c0) + bi; y1[i] = hsum_v128_f32(c1) + bi; y2[i] = hsum_v128_f32(c2) + bi;
#else
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
                for (int j = 0; j < N; ++j) { float wv = wi[j]; c0 += x0[j] * wv; c1 += x1[j] * wv; c2 += x2[j] * wv; }
                y0[i] = c0 + bi; y1[i] = c1 + bi; y2[i] = c2 + bi;
#endif
            }
        }
        for (; t < T; ++t) {
            const float *xt = c->X + (size_t)t * N;
            float *yt = c->Y + (size_t)t * M + m0;
            for (int i = 0; i < bm; ++i) {
                const float *wi = W_tile + (size_t)i * N;
                float bi = c->bias ? c->bias[m0 + i] : 0.0f;
#ifdef GLN_SIMD_AVX2
                __m256 c0 = _mm256_setzero_ps();
                for (int j = 0; j < N; j += 8) c0 = _mm256_fmadd_ps(_mm256_loadu_ps(xt + j), _mm256_loadu_ps(wi + j), c0);
                yt[i] = hsum256_ps(c0) + bi;
#elif defined(GLN_SIMD_NEON)
                float32x4_t c0 = vdupq_n_f32(0.0f);
                for (int j = 0; j < N; j += 4) c0 = vfmaq_f32(c0, vld1q_f32(xt + j), vld1q_f32(wi + j));
                yt[i] = vaddvq_f32(c0) + bi;
#elif defined(GLN_SIMD_WASM)
                v128_t c0 = wasm_f32x4_splat(0.0f);
                for (int j = 0; j < N; j += 4) c0 = wasm_f32x4_add(c0, wasm_f32x4_mul(wasm_v128_load(xt + j), wasm_v128_load(wi + j)));
                yt[i] = hsum_v128_f32(c0) + bi;
#else
                float c0 = 0.0f;
                for (int j = 0; j < N; ++j) c0 += xt[j] * wi[j];
                yt[i] = c0 + bi;
#endif
            }
        }
    }
    aligned_free64(W_tile);
}

static void linear_forward(const float *X, int T, const TensorView *W, const float *bias, float *Y) {
    int M = (int)W->d0, N = (int)W->d1;
    int r = (W->kind == KIND_PACKED_HN_SPLIT) ? (int)W->r : 0;

    if (T == 1) {
        float steep_tmp[64];
        if (r > 0) {
            for (int k = 0; k < r; ++k) {
                const int8_t *bq = W->B_Q + (size_t)k * N;
#ifdef GLN_SIMD_AVX2
                __m256 acc = _mm256_setzero_ps();
                for (int j = 0; j < N; j += 8) {
                    __m128i wi = _mm_loadl_epi64((const __m128i *)(bq + j));
                    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wi)), _mm256_loadu_ps(X + j), acc);
                }
                float dot = hsum256_ps(acc);
#elif defined(GLN_SIMD_NEON)
                float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
                for (int j = 0; j < N; j += 8) {
                    int16x8_t w16 = vmovl_s8(vld1_s8(bq + j));
                    acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w16))), vld1q_f32(X + j));
                    acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(w16))), vld1q_f32(X + j + 4));
                }
                float dot = vaddvq_f32(vaddq_f32(acc0, acc1));
#elif defined(GLN_SIMD_WASM)
                v128_t acc0 = wasm_f32x4_splat(0.0f), acc1 = wasm_f32x4_splat(0.0f);
                for (int j = 0; j < N; j += 8) {
                    v128_t w16 = wasm_i16x8_extend_low_i8x16(wasm_v128_load64_zero(bq + j));
                    acc0 = wasm_f32x4_add(acc0, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(w16)), wasm_v128_load(X + j)));
                    acc1 = wasm_f32x4_add(acc1, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(w16)), wasm_v128_load(X + j + 4)));
                }
                float dot = hsum_v128_f32(wasm_f32x4_add(acc0, acc1));
#else
                float dot = 0.0f;
                for (int j = 0; j < N; ++j) dot += (float)bq[j] * X[j];
#endif
                steep_tmp[k] = dot * fp16_to_f32(W->B_scale_fp16[k]) * fp16_to_f32(W->A_scale_fp16[k]);
            }
        }
        GemvCtx ctx = {X, W, bias, Y, steep_tmp, M, N, r};
        ParallelFn fn = (W->kind == KIND_FP16_RAW) ? gemv_fp16_worker : gemv_packed_worker;
        if ((size_t)M * (size_t)N < 80000) {
            fn(0, 0, M, &ctx);
        } else {
            int chunk = (M > 4096) ? 1024 : 48;
            tp_parallel_for(M, chunk, fn, &ctx);
        }
        return;
    }

    float *B_f32 = NULL;
    if (r > 0) {
        B_f32 = (float *)aligned_alloc64((size_t)r * N * sizeof(float));
        for (int k = 0; k < r; ++k) {
            float sc = fp16_to_f32(W->B_scale_fp16[k]) * fp16_to_f32(W->A_scale_fp16[k]);
            const int8_t *bq = W->B_Q + (size_t)k * N;
            float *bd = B_f32 + (size_t)k * N;
            for (int j = 0; j < N; ++j) bd[j] = (float)bq[j] * sc;
        }
    }

    int n_tiles = (M + 15) / 16;
    GemmCtx gctx = {X, W, bias, B_f32, Y, T, M, N, r};
    tp_parallel_for(n_tiles, 2, gemm_tile_worker, &gctx);
    if (B_f32) aligned_free64(B_f32);
}

/* =========================================================================
 * 4. Standard Whisper Ops: LayerNorm, GELU, Conv1D, Positional & Token Embed
 * ========================================================================= */
typedef struct { const float *X, *w, *b; float *Y; int D; } LnCtx;
static void ln_worker(int tid, int t0, int t1, void *arg) {
    (void)tid;
    LnCtx *c = (LnCtx *)arg;
    int D = c->D;
    for (int t = t0; t < t1; ++t) {
        const float *xt = c->X + (size_t)t * D;
        float *yt = c->Y + (size_t)t * D;
        float sum = 0.0f;
        for (int j = 0; j < D; ++j) sum += xt[j];
        float mean = sum / (float)D;
        float vsum = 0.0f;
        for (int j = 0; j < D; ++j) { float d = xt[j] - mean; vsum += d * d; }
        float inv = 1.0f / sqrtf(vsum / (float)D + 1e-5f);
        for (int j = 0; j < D; ++j) yt[j] = (xt[j] - mean) * inv * c->w[j] + c->b[j];
    }
}
static void layernorm_forward(const float *X, int T, int D, const float *w, const float *b, float *Y) {
    LnCtx ctx = {X, w, b, Y, D};
    if (T > 32) tp_parallel_for(T, 64, ln_worker, &ctx);
    else ln_worker(0, 0, T, &ctx);
}

static void gelu_worker(int tid, int i0, int i1, void *arg) {
    (void)tid;
    float *X = (float *)arg;
    int i = i0;
#ifdef GLN_SIMD_AVX2
    for (; i + 7 < i1; i += 8) _mm256_storeu_ps(X + i, gelu256_ps(_mm256_loadu_ps(X + i)));
#elif defined(GLN_SIMD_NEON)
    for (; i + 3 < i1; i += 4) vst1q_f32(X + i, gelu_f32x4(vld1q_f32(X + i)));
#elif defined(GLN_SIMD_WASM)
    for (; i + 3 < i1; i += 4) wasm_v128_store(X + i, gelu_v128_f32(wasm_v128_load(X + i)));
#endif
    for (; i < i1; ++i) X[i] = gelu_scalar(X[i]);
}
static void gelu_inplace(float *X, int n) {
    if (n > 8192) tp_parallel_for(n, 16384, gelu_worker, X);
    else gelu_worker(0, 0, n, X);
}

static void unpack_conv_weight(const TensorView *W, float *dst) {
    size_t total = (size_t)W->d0 * W->d1 * W->d2;
    if (W->kind == KIND_FP16_RAW) {
        const uint16_t *src = (const uint16_t *)W->raw;
        for (size_t i = 0; i < total; ++i) dst[i] = fp16_to_f32(src[i]);
        return;
    }
    size_t nb = (total + W->pad) / 64;
    int bpb = BYTES_PER_BUBBLE[W->scheme];
    int8_t w64[72];
    for (size_t b = 0; b < nb; ++b) {
        unpack_bubble64_i8(W->scheme, W->packed + b * bpb, w64);
        float sc = fp16_to_f32(W->step_fp16[b]);
        for (int k = 0; k < 64; ++k) {
            size_t idx = b * 64 + (size_t)k;
            if (idx < total) dst[idx] = (float)w64[k] * sc;
        }
    }
}

typedef struct {
    const float *X, *w_mat, *bias;
    float *cols, *Y;
    int c_in, c_out, L, L_out, stride, K;
} ConvCtx;

static void conv_im2col_worker(int tid, int t0, int t1, void *arg) {
    (void)tid;
    ConvCtx *c = (ConvCtx *)arg;
    for (int t = t0; t < t1; ++t) {
        float *ct = c->cols + (size_t)t * c->K;
        int p0 = t * c->stride - 1;
        for (int kk = 0; kk < 3; ++kk) {
            int pos = p0 + kk;
            float *dst = ct + kk * c->c_in;
            if (pos < 0 || pos >= c->L) memset(dst, 0, (size_t)c->c_in * sizeof(float));
            else for (int ic = 0; ic < c->c_in; ++ic) dst[ic] = c->X[(size_t)ic * c->L + pos];
        }
    }
}

static void conv_gemm_worker(int tid, int oc0, int oc1, void *arg) {
    (void)tid;
    ConvCtx *c = (ConvCtx *)arg;
    int K = c->K, L_out = c->L_out;
    for (int oc = oc0; oc < oc1; ++oc) {
        const float *wo = c->w_mat + (size_t)oc * K;
        float bo = c->bias[oc];
        float *yo = c->Y + (size_t)oc * L_out;
        for (int t = 0; t < L_out; ++t) {
            const float *ct = c->cols + (size_t)t * K;
            int j = 0;
#ifdef GLN_SIMD_AVX2
            __m256 acc = _mm256_setzero_ps();
            for (; j + 7 < K; j += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(wo + j), _mm256_loadu_ps(ct + j), acc);
            float s = hsum256_ps(acc) + bo;
#elif defined(GLN_SIMD_NEON)
            float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
            for (; j + 7 < K; j += 8) {
                acc0 = vfmaq_f32(acc0, vld1q_f32(wo + j), vld1q_f32(ct + j));
                acc1 = vfmaq_f32(acc1, vld1q_f32(wo + j + 4), vld1q_f32(ct + j + 4));
            }
            float s = vaddvq_f32(vaddq_f32(acc0, acc1)) + bo;
#elif defined(GLN_SIMD_WASM)
            v128_t acc0 = wasm_f32x4_splat(0.0f), acc1 = wasm_f32x4_splat(0.0f);
            for (; j + 7 < K; j += 8) {
                acc0 = wasm_f32x4_add(acc0, wasm_f32x4_mul(wasm_v128_load(wo + j), wasm_v128_load(ct + j)));
                acc1 = wasm_f32x4_add(acc1, wasm_f32x4_mul(wasm_v128_load(wo + j + 4), wasm_v128_load(ct + j + 4)));
            }
            float s = hsum_v128_f32(wasm_f32x4_add(acc0, acc1)) + bo;
#else
            float s = bo;
#endif
            for (; j < K; ++j) s += wo[j] * ct[j];
            yo[t] = s;
        }
        int t = 0;
#ifdef GLN_SIMD_AVX2
        for (; t + 7 < L_out; t += 8) _mm256_storeu_ps(yo + t, gelu256_ps(_mm256_loadu_ps(yo + t)));
#elif defined(GLN_SIMD_NEON)
        for (; t + 3 < L_out; t += 4) vst1q_f32(yo + t, gelu_f32x4(vld1q_f32(yo + t)));
#elif defined(GLN_SIMD_WASM)
        for (; t + 3 < L_out; t += 4) wasm_v128_store(yo + t, gelu_v128_f32(wasm_v128_load(yo + t)));
#endif
        for (; t < L_out; ++t) yo[t] = gelu_scalar(yo[t]);
    }
}

static void conv1d_k3(const float *X, int c_in, int L, const TensorView *W_tv, const float *bias, int stride, float *Y) {
    int c_out = (int)W_tv->d0;
    int L_out = (L + 2 - 3) / stride + 1;
    int K = c_in * 3;
    float *w_raw = (float *)aligned_alloc64((size_t)c_out * c_in * 3 * sizeof(float));
    unpack_conv_weight(W_tv, w_raw);
    float *w_mat = (float *)aligned_alloc64((size_t)c_out * K * sizeof(float));
    for (int oc = 0; oc < c_out; ++oc) {
        for (int ic = 0; ic < c_in; ++ic) {
            const float *src = w_raw + ((size_t)oc * c_in + ic) * 3;
            w_mat[(size_t)oc * K + 0 * c_in + ic] = src[0];
            w_mat[(size_t)oc * K + 1 * c_in + ic] = src[1];
            w_mat[(size_t)oc * K + 2 * c_in + ic] = src[2];
        }
    }
    aligned_free64(w_raw);
    float *cols = (float *)aligned_alloc64((size_t)L_out * K * sizeof(float));
    ConvCtx ctx = {X, w_mat, bias, cols, Y, c_in, c_out, L, L_out, stride, K};
    tp_parallel_for(L_out, 128, conv_im2col_worker, &ctx);
    tp_parallel_for(c_out, 16, conv_gemm_worker, &ctx);
    aligned_free64(cols);
    aligned_free64(w_mat);
}

static void add_pos_embed(float *X, int T, int D, const TensorView *pos, int pos_offset) {
    if (pos->kind == KIND_SINUSOID) {
        int half = D / 2;
        double log_ts = log((double)pos->sin_base) / (double)(half - 1);
        for (int t = 0; t < T; ++t) {
            double tp = (double)(pos_offset + t);
            float *xt = X + (size_t)t * D;
            for (int j = 0; j < half; ++j) {
                double ang = tp * exp(-log_ts * (double)j);
                xt[j] += (float)sin(ang);
                xt[j + half] += (float)cos(ang);
            }
        }
    } else if (pos->kind == KIND_HN_HEAD_ONLY) {
        int r = (int)pos->r, L = (int)pos->d0;
        for (int t = 0; t < T; ++t) {
            int p = pos_offset + t;
            float *xt = X + (size_t)t * D;
            for (int k = 0; k < r; ++k) {
                float ak = (float)pos->A_Q[(size_t)k * L + p] * fp16_to_f32(pos->A_scale_fp16[k]) * fp16_to_f32(pos->B_scale_fp16[k]);
                const int8_t *bq = pos->B_Q + (size_t)k * D;
                for (int j = 0; j < D; ++j) xt[j] += ak * (float)bq[j];
            }
        }
    } else {
        float row[512];
        for (int t = 0; t < T; ++t) {
            unpack_row_f32(pos, pos_offset + t, row, D);
            float *xt = X + (size_t)t * D;
            for (int j = 0; j < D; ++j) xt[j] += row[j];
        }
    }
}

static void token_embed_lookup(int tid, const TensorView *emb, float *dst) {
    int V = (int)emb->d0, D = (int)emb->d1;
    unpack_row_f32(emb, tid, dst, D);
    if (emb->kind == KIND_PACKED_HN_SPLIT) {
        int r = (int)emb->r;
        for (int k = 0; k < r; ++k) {
            float ak = (float)emb->A_Q[(size_t)k * V + tid] * fp16_to_f32(emb->A_scale_fp16[k]) * fp16_to_f32(emb->B_scale_fp16[k]);
            const int8_t *bq = emb->B_Q + (size_t)k * D;
            for (int j = 0; j < D; ++j) dst[j] += ak * (float)bq[j];
        }
    }
}

/* =========================================================================
 * 5. Multi-Head Attention (Unrolled dh=64 for AVX2 / NEON / Scalar)
 * ========================================================================= */
typedef struct {
    const float *Q, *K, *V;
    float *Out;
    int H, Tq, Tk, causal_offset;
} MhaCtx;

static void mha_worker(int tid, int idx0, int idx1, void *arg) {
    (void)tid;
    MhaCtx *c = (MhaCtx *)arg;
    const float inv_sqrt_d = 0.125f;
    float *scores = (float *)aligned_alloc64((size_t)(c->Tk > 16 ? c->Tk : 16) * sizeof(float));
    for (int idx = idx0; idx < idx1; ++idx) {
        int h = idx / c->Tq;
        int t = idx % c->Tq;
        const float *qh = c->Q + ((size_t)h * c->Tq + t) * 64;
        const float *kh = c->K + (size_t)h * c->Tk * 64;
        const float *vh = c->V + (size_t)h * c->Tk * 64;
        int limit = (c->causal_offset >= 0) ? (c->causal_offset + t + 1) : c->Tk;
        if (limit > c->Tk) limit = c->Tk;
        float *dst = c->Out + (size_t)t * (c->H * 64) + h * 64;

#ifdef GLN_SIMD_AVX2
        __m256 vs = _mm256_set1_ps(inv_sqrt_d);
        __m256 q0 = _mm256_mul_ps(_mm256_loadu_ps(qh +  0), vs);
        __m256 q1 = _mm256_mul_ps(_mm256_loadu_ps(qh +  8), vs);
        __m256 q2 = _mm256_mul_ps(_mm256_loadu_ps(qh + 16), vs);
        __m256 q3 = _mm256_mul_ps(_mm256_loadu_ps(qh + 24), vs);
        __m256 q4 = _mm256_mul_ps(_mm256_loadu_ps(qh + 32), vs);
        __m256 q5 = _mm256_mul_ps(_mm256_loadu_ps(qh + 40), vs);
        __m256 q6 = _mm256_mul_ps(_mm256_loadu_ps(qh + 48), vs);
        __m256 q7 = _mm256_mul_ps(_mm256_loadu_ps(qh + 56), vs);

        float mx = -1e30f;
        for (int s = 0; s < limit; ++s) {
            const float *ks = kh + (size_t)s * 64;
            __m256 d0 = _mm256_mul_ps(q0, _mm256_loadu_ps(ks +  0));
            __m256 d1 = _mm256_mul_ps(q1, _mm256_loadu_ps(ks +  8));
            __m256 d2 = _mm256_mul_ps(q2, _mm256_loadu_ps(ks + 16));
            __m256 d3 = _mm256_mul_ps(q3, _mm256_loadu_ps(ks + 24));
            d0 = _mm256_fmadd_ps(q4, _mm256_loadu_ps(ks + 32), d0);
            d1 = _mm256_fmadd_ps(q5, _mm256_loadu_ps(ks + 40), d1);
            d2 = _mm256_fmadd_ps(q6, _mm256_loadu_ps(ks + 48), d2);
            d3 = _mm256_fmadd_ps(q7, _mm256_loadu_ps(ks + 56), d3);
            float v = hsum256_ps(_mm256_add_ps(_mm256_add_ps(d0, d1), _mm256_add_ps(d2, d3)));
            scores[s] = v;
            if (v > mx) mx = v;
        }
        __m256 vmx = _mm256_set1_ps(mx);
        __m256 vsum = _mm256_setzero_ps();
        int s = 0;
        for (; s + 7 < limit; s += 8) {
            __m256 ev = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(scores + s), vmx));
            _mm256_storeu_ps(scores + s, ev);
            vsum = _mm256_add_ps(vsum, ev);
        }
        float sum = hsum256_ps(vsum);
        for (; s < limit; ++s) {
            float e = expf(scores[s] - mx);
            scores[s] = e;
            sum += e;
        }
        float inv_s = 1.0f / sum;
        __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps();
        __m256 o2 = _mm256_setzero_ps(), o3 = _mm256_setzero_ps();
        __m256 o4 = _mm256_setzero_ps(), o5 = _mm256_setzero_ps();
        __m256 o6 = _mm256_setzero_ps(), o7 = _mm256_setzero_ps();
        for (int s2 = 0; s2 < limit; ++s2) {
            __m256 w = _mm256_set1_ps(scores[s2] * inv_s);
            const float *vs_row = vh + (size_t)s2 * 64;
            o0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vs_row +  0), o0);
            o1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vs_row +  8), o1);
            o2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vs_row + 16), o2);
            o3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vs_row + 24), o3);
            o4 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vs_row + 32), o4);
            o5 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vs_row + 40), o5);
            o6 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vs_row + 48), o6);
            o7 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vs_row + 56), o7);
        }
        _mm256_storeu_ps(dst +  0, o0); _mm256_storeu_ps(dst +  8, o1);
        _mm256_storeu_ps(dst + 16, o2); _mm256_storeu_ps(dst + 24, o3);
        _mm256_storeu_ps(dst + 32, o4); _mm256_storeu_ps(dst + 40, o5);
        _mm256_storeu_ps(dst + 48, o6); _mm256_storeu_ps(dst + 56, o7);
#elif defined(GLN_SIMD_NEON)
        float32x4_t vs = vdupq_n_f32(inv_sqrt_d);
        float32x4_t qv[16];
        for (int k = 0; k < 16; ++k) qv[k] = vmulq_f32(vld1q_f32(qh + k * 4), vs);
        float mx = -1e30f;
        for (int s = 0; s < limit; ++s) {
            const float *ks = kh + (size_t)s * 64;
            float32x4_t d0 = vmulq_f32(qv[0], vld1q_f32(ks +  0));
            float32x4_t d1 = vmulq_f32(qv[1], vld1q_f32(ks +  4));
            float32x4_t d2 = vmulq_f32(qv[2], vld1q_f32(ks +  8));
            float32x4_t d3 = vmulq_f32(qv[3], vld1q_f32(ks + 12));
            for (int k = 4; k < 16; k += 4) {
                d0 = vfmaq_f32(d0, qv[k + 0], vld1q_f32(ks + (k + 0) * 4));
                d1 = vfmaq_f32(d1, qv[k + 1], vld1q_f32(ks + (k + 1) * 4));
                d2 = vfmaq_f32(d2, qv[k + 2], vld1q_f32(ks + (k + 2) * 4));
                d3 = vfmaq_f32(d3, qv[k + 3], vld1q_f32(ks + (k + 3) * 4));
            }
            float v = vaddvq_f32(vaddq_f32(vaddq_f32(d0, d1), vaddq_f32(d2, d3)));
            scores[s] = v;
            if (v > mx) mx = v;
        }
        float32x4_t vmx = vdupq_n_f32(mx);
        float32x4_t vsum = vdupq_n_f32(0.0f);
        int s = 0;
        for (; s + 3 < limit; s += 4) {
            float32x4_t ev = exp_f32x4(vsubq_f32(vld1q_f32(scores + s), vmx));
            vst1q_f32(scores + s, ev);
            vsum = vaddq_f32(vsum, ev);
        }
        float sum = vaddvq_f32(vsum);
        for (; s < limit; ++s) {
            float e = expf(scores[s] - mx);
            scores[s] = e;
            sum += e;
        }
        float inv_s = 1.0f / sum;
        float32x4_t ov[16];
        for (int k = 0; k < 16; ++k) ov[k] = vdupq_n_f32(0.0f);
        for (int s2 = 0; s2 < limit; ++s2) {
            float32x4_t w = vdupq_n_f32(scores[s2] * inv_s);
            const float *vs_row = vh + (size_t)s2 * 64;
            for (int k = 0; k < 16; ++k) ov[k] = vfmaq_f32(ov[k], w, vld1q_f32(vs_row + k * 4));
        }
        for (int k = 0; k < 16; ++k) vst1q_f32(dst + k * 4, ov[k]);
#elif defined(GLN_SIMD_WASM)
        v128_t vs = wasm_f32x4_splat(inv_sqrt_d);
        v128_t qv[16];
        for (int k = 0; k < 16; ++k) qv[k] = wasm_f32x4_mul(wasm_v128_load(qh + k * 4), vs);
        float mx = -1e30f;
        for (int s = 0; s < limit; ++s) {
            const float *ks = kh + (size_t)s * 64;
            v128_t d0 = wasm_f32x4_mul(qv[0], wasm_v128_load(ks +  0));
            v128_t d1 = wasm_f32x4_mul(qv[1], wasm_v128_load(ks +  4));
            v128_t d2 = wasm_f32x4_mul(qv[2], wasm_v128_load(ks +  8));
            v128_t d3 = wasm_f32x4_mul(qv[3], wasm_v128_load(ks + 12));
            for (int k = 4; k < 16; k += 4) {
                d0 = wasm_f32x4_add(d0, wasm_f32x4_mul(qv[k + 0], wasm_v128_load(ks + (k + 0) * 4)));
                d1 = wasm_f32x4_add(d1, wasm_f32x4_mul(qv[k + 1], wasm_v128_load(ks + (k + 1) * 4)));
                d2 = wasm_f32x4_add(d2, wasm_f32x4_mul(qv[k + 2], wasm_v128_load(ks + (k + 2) * 4)));
                d3 = wasm_f32x4_add(d3, wasm_f32x4_mul(qv[k + 3], wasm_v128_load(ks + (k + 3) * 4)));
            }
            float v = hsum_v128_f32(wasm_f32x4_add(wasm_f32x4_add(d0, d1), wasm_f32x4_add(d2, d3)));
            scores[s] = v;
            if (v > mx) mx = v;
        }
        v128_t vmx = wasm_f32x4_splat(mx);
        v128_t vsum = wasm_f32x4_splat(0.0f);
        int s = 0;
        for (; s + 3 < limit; s += 4) {
            v128_t ev = exp_v128_f32(wasm_f32x4_sub(wasm_v128_load(scores + s), vmx));
            wasm_v128_store(scores + s, ev);
            vsum = wasm_f32x4_add(vsum, ev);
        }
        float sum = hsum_v128_f32(vsum);
        for (; s < limit; ++s) {
            float e = expf(scores[s] - mx);
            scores[s] = e;
            sum += e;
        }
        float inv_s = 1.0f / sum;
        v128_t ov[16];
        for (int k = 0; k < 16; ++k) ov[k] = wasm_f32x4_splat(0.0f);
        for (int s2 = 0; s2 < limit; ++s2) {
            v128_t w = wasm_f32x4_splat(scores[s2] * inv_s);
            const float *vs_row = vh + (size_t)s2 * 64;
            for (int k = 0; k < 16; ++k) ov[k] = wasm_f32x4_add(ov[k], wasm_f32x4_mul(w, wasm_v128_load(vs_row + k * 4)));
        }
        for (int k = 0; k < 16; ++k) wasm_v128_store(dst + k * 4, ov[k]);
#else
        float q_sc[64];
        for (int k = 0; k < 64; ++k) q_sc[k] = qh[k] * inv_sqrt_d;
        float mx = -1e30f;
        for (int s = 0; s < limit; ++s) {
            const float *ks = kh + (size_t)s * 64;
            float v = 0.0f;
            for (int k = 0; k < 64; ++k) v += q_sc[k] * ks[k];
            scores[s] = v;
            if (v > mx) mx = v;
        }
        float sum = 0.0f;
        for (int s = 0; s < limit; ++s) {
            float e = expf(scores[s] - mx);
            scores[s] = e;
            sum += e;
        }
        float inv_s = 1.0f / sum;
        memset(dst, 0, 64 * sizeof(float));
        for (int s2 = 0; s2 < limit; ++s2) {
            float w = scores[s2] * inv_s;
            const float *vs_row = vh + (size_t)s2 * 64;
            for (int k = 0; k < 64; ++k) dst[k] += w * vs_row[k];
        }
#endif
    }
    aligned_free64(scores);
}

static void mha_core_64(const float *Q, const float *K, const float *V, int H, int Tq, int Tk, int causal_offset, float *Out) {
    MhaCtx ctx = {Q, K, V, Out, H, Tq, Tk, causal_offset};
    int total = H * Tq;
    if (total * Tk > 4096) tp_parallel_for(total, (Tq > 64) ? 64 : 1, mha_worker, &ctx);
    else mha_worker(0, 0, total, &ctx);
}

static void split_heads(const float *src, int T, int H, float *dst) {
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            memcpy(dst + ((size_t)h * T + t) * 64, src + (size_t)t * (H * 64) + h * 64, 64 * sizeof(float));
        }
    }
}

/* =========================================================================
 * 6. Encoder & KV-Cached Decoder
 * ========================================================================= */
static double g_ms_conv = 0, g_ms_enc_gemm = 0, g_ms_enc_mha = 0, g_ms_dec_kv = 0, g_ms_dec_blk = 0, g_ms_dec_emb = 0;

static void whisper_encode(const WhisperModel *m, const float *mel, float *audio_feat) {
    const int L1 = 3000, L2 = 1500, D = 384, H = 6;
    double tc0 = now_ms();
    float *c1 = (float *)aligned_alloc64((size_t)D * L1 * sizeof(float));
    float *c2 = (float *)aligned_alloc64((size_t)D * L2 * sizeof(float));
    conv1d_k3(mel, 80, L1, &m->conv1_w, m->conv1_b.f32_1d, 1, c1);
    conv1d_k3(c1, D, L1, &m->conv2_w, m->conv2_b.f32_1d, 2, c2);
    aligned_free64(c1);
    g_ms_conv += now_ms() - tc0;

    float *x = (float *)aligned_alloc64((size_t)L2 * D * sizeof(float));
    for (int t = 0; t < L2; ++t)
        for (int d = 0; d < D; ++d) x[(size_t)t * D + d] = c2[(size_t)d * L2 + t];
    aligned_free64(c2);

    add_pos_embed(x, L2, D, &m->enc_pos, 0);

    float *ln = (float *)aligned_alloc64((size_t)L2 * D * sizeof(float));
    float *tmp = (float *)aligned_alloc64((size_t)L2 * D * sizeof(float));
    float *Q = (float *)aligned_alloc64((size_t)L2 * D * sizeof(float));
    float *K = (float *)aligned_alloc64((size_t)L2 * D * sizeof(float));
    float *V = (float *)aligned_alloc64((size_t)L2 * D * sizeof(float));
    float *mlp_h = (float *)aligned_alloc64((size_t)L2 * 1536 * sizeof(float));

    for (int i = 0; i < 4; ++i) {
        const BlockWeights *bw = &m->enc_blocks[i];
        double t0 = now_ms();
        layernorm_forward(x, L2, D, bw->attn_ln_w.f32_1d, bw->attn_ln_b.f32_1d, ln);
        linear_forward(ln, L2, &bw->q_w, bw->q_b.f32_1d, tmp); split_heads(tmp, L2, H, Q);
        linear_forward(ln, L2, &bw->k_w, NULL,           tmp); split_heads(tmp, L2, H, K);
        linear_forward(ln, L2, &bw->v_w, bw->v_b.f32_1d, tmp); split_heads(tmp, L2, H, V);
        double t1 = now_ms();
        mha_core_64(Q, K, V, H, L2, L2, -1, tmp);
        double t2 = now_ms();
        linear_forward(tmp, L2, &bw->out_w, bw->out_b.f32_1d, ln);
        for (int n = 0; n < L2 * D; ++n) x[n] += ln[n];

        layernorm_forward(x, L2, D, bw->mlp_ln_w.f32_1d, bw->mlp_ln_b.f32_1d, ln);
        linear_forward(ln, L2, &bw->mlp0_w, bw->mlp0_b.f32_1d, mlp_h);
        gelu_inplace(mlp_h, L2 * 1536);
        linear_forward(mlp_h, L2, &bw->mlp2_w, bw->mlp2_b.f32_1d, ln);
        for (int n = 0; n < L2 * D; ++n) x[n] += ln[n];
        double t3 = now_ms();
        g_ms_enc_gemm += (t1 - t0) + (t3 - t2);
        g_ms_enc_mha += (t2 - t1);
    }

    layernorm_forward(x, L2, D, m->enc_ln_w.f32_1d, m->enc_ln_b.f32_1d, audio_feat);
    aligned_free64(mlp_h); aligned_free64(V); aligned_free64(K); aligned_free64(Q);
    aligned_free64(tmp); aligned_free64(ln); aligned_free64(x);
}

#define MAX_DEC_CTX 224
typedef struct {
    float *cross_K[4], *cross_V[4];
    float *self_K[4], *self_V[4];
    float *K_cur, *V_cur;
    int self_len;
} DecoderCache;

static void decoder_cache_init(DecoderCache *c, const WhisperModel *m, const float *audio_feat) {
    const int S = 1500, D = 384, H = 6;
    float *tmp = (float *)aligned_alloc64((size_t)S * D * sizeof(float));
    c->self_len = 0;
    c->K_cur = (float *)aligned_alloc64((size_t)MAX_DEC_CTX * D * sizeof(float));
    c->V_cur = (float *)aligned_alloc64((size_t)MAX_DEC_CTX * D * sizeof(float));
    for (int i = 0; i < 4; ++i) {
        c->cross_K[i] = (float *)aligned_alloc64((size_t)S * D * sizeof(float));
        c->cross_V[i] = (float *)aligned_alloc64((size_t)S * D * sizeof(float));
        c->self_K[i]  = (float *)aligned_alloc64((size_t)MAX_DEC_CTX * D * sizeof(float));
        c->self_V[i]  = (float *)aligned_alloc64((size_t)MAX_DEC_CTX * D * sizeof(float));
        linear_forward(audio_feat, S, &m->dec_blocks[i].ck_w, NULL, tmp);
        split_heads(tmp, S, H, c->cross_K[i]);
        linear_forward(audio_feat, S, &m->dec_blocks[i].cv_w, m->dec_blocks[i].cv_b.f32_1d, tmp);
        split_heads(tmp, S, H, c->cross_V[i]);
    }
    aligned_free64(tmp);
}

static void decoder_cache_free(DecoderCache *c) {
    aligned_free64(c->K_cur);
    aligned_free64(c->V_cur);
    for (int i = 0; i < 4; ++i) {
        aligned_free64(c->cross_K[i]); aligned_free64(c->cross_V[i]);
        aligned_free64(c->self_K[i]);  aligned_free64(c->self_V[i]);
    }
}

static void whisper_decode_step(const WhisperModel *m, DecoderCache *c, const int *new_toks, int T_new, float *logits_out) {
    const int D = 384, H = 6, S_audio = 1500;
    int pos0 = c->self_len, new_len = pos0 + T_new;
    float x[16 * 384], ln[16 * 384], tmp[16 * 384], Q[16 * 384];
    float mlp_h[16 * 1536];

    double t_b0 = now_ms();
    for (int t = 0; t < T_new; ++t) token_embed_lookup(new_toks[t], &m->tok_emb, x + t * D);
    add_pos_embed(x, T_new, D, &m->dec_pos, pos0);

    for (int i = 0; i < 4; ++i) {
        const BlockWeights *bw = &m->dec_blocks[i];
        layernorm_forward(x, T_new, D, bw->attn_ln_w.f32_1d, bw->attn_ln_b.f32_1d, ln);
        linear_forward(ln, T_new, &bw->q_w, bw->q_b.f32_1d, tmp); split_heads(tmp, T_new, H, Q);

        linear_forward(ln, T_new, &bw->k_w, NULL, tmp);
        for (int t = 0; t < T_new; ++t)
            for (int h = 0; h < H; ++h)
                memcpy(c->self_K[i] + ((size_t)h * MAX_DEC_CTX + pos0 + t) * 64, tmp + t * D + h * 64, 64 * sizeof(float));
        linear_forward(ln, T_new, &bw->v_w, bw->v_b.f32_1d, tmp);
        for (int t = 0; t < T_new; ++t)
            for (int h = 0; h < H; ++h)
                memcpy(c->self_V[i] + ((size_t)h * MAX_DEC_CTX + pos0 + t) * 64, tmp + t * D + h * 64, 64 * sizeof(float));

        for (int h = 0; h < H; ++h) {
            memcpy(c->K_cur + (size_t)h * new_len * 64, c->self_K[i] + (size_t)h * MAX_DEC_CTX * 64, (size_t)new_len * 64 * sizeof(float));
            memcpy(c->V_cur + (size_t)h * new_len * 64, c->self_V[i] + (size_t)h * MAX_DEC_CTX * 64, (size_t)new_len * 64 * sizeof(float));
        }
        mha_core_64(Q, c->K_cur, c->V_cur, H, T_new, new_len, pos0, tmp);
        linear_forward(tmp, T_new, &bw->out_w, bw->out_b.f32_1d, ln);
        for (int n = 0; n < T_new * D; ++n) x[n] += ln[n];

        layernorm_forward(x, T_new, D, bw->cross_ln_w.f32_1d, bw->cross_ln_b.f32_1d, ln);
        linear_forward(ln, T_new, &bw->cq_w, bw->cq_b.f32_1d, tmp); split_heads(tmp, T_new, H, Q);
        mha_core_64(Q, c->cross_K[i], c->cross_V[i], H, T_new, S_audio, -1, tmp);
        linear_forward(tmp, T_new, &bw->cout_w, bw->cout_b.f32_1d, ln);
        for (int n = 0; n < T_new * D; ++n) x[n] += ln[n];

        layernorm_forward(x, T_new, D, bw->mlp_ln_w.f32_1d, bw->mlp_ln_b.f32_1d, ln);
        linear_forward(ln, T_new, &bw->mlp0_w, bw->mlp0_b.f32_1d, mlp_h);
        gelu_inplace(mlp_h, T_new * 1536);
        linear_forward(mlp_h, T_new, &bw->mlp2_w, bw->mlp2_b.f32_1d, ln);
        for (int n = 0; n < T_new * D; ++n) x[n] += ln[n];
    }
    c->self_len = new_len;

    float x_last[384];
    layernorm_forward(x + (T_new - 1) * D, 1, D, m->dec_ln_w.f32_1d, m->dec_ln_b.f32_1d, x_last);
    double t_e0 = now_ms();
    g_ms_dec_blk += t_e0 - t_b0;
    linear_forward(x_last, 1, &m->tok_emb, NULL, logits_out);
    g_ms_dec_emb += now_ms() - t_e0;
}

/* =========================================================================
 * 7. Universal WAV Loader (PCM16/24/32/Float, Mono/Stereo, Auto-Resample)
 *    + Exact Whisper STFT Log-Mel Spectrogram
 * ========================================================================= */
static float DFT_COS[201][400];
static float DFT_SIN[201][400];
static int g_dft_ready = 0;

static void init_dft_tables(void) {
    if (g_dft_ready) return;
    for (int k = 0; k <= 200; ++k) {
        for (int n = 0; n < 400; ++n) {
            double hann = 0.5 * (1.0 - cos(2.0 * M_PI * n / 400.0));
            double ang = 2.0 * M_PI * k * n / 400.0;
            DFT_COS[k][n] = (float)(cos(ang) * hann);
            DFT_SIN[k][n] = (float)(-sin(ang) * hann);
        }
    }
    g_dft_ready = 1;
}

#ifndef __EMSCRIPTEN__
static uint16_t rd_u16_le(const uint8_t *p) { return (uint16_t)p[0] | ((uint16_t)p[1] << 8); }
static uint32_t rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static int load_wav_16k(const char *path, float *out480k) {
    memset(out480k, 0, 480000 * sizeof(float));
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open WAV %s\n", path); return -1; }
    uint8_t hdr[12];
    if (fread(hdr, 1, 12, f) != 12 || memcmp(hdr, "RIFF", 4) != 0 || memcmp(hdr + 8, "WAVE", 4) != 0) {
        fclose(f);
        return -1;
    }

    uint16_t audio_fmt = 1, channels = 1, bits = 16;
    uint32_t sample_rate = 16000;
    while (1) {
        uint8_t ch[8];
        if (fread(ch, 1, 8, f) != 8) { fclose(f); return -1; }
        uint32_t csz = rd_u32_le(ch + 4);
        if (memcmp(ch, "fmt ", 4) == 0 && csz >= 16) {
            uint8_t fmt[40];
            uint32_t to_read = csz < sizeof(fmt) ? csz : (uint32_t)sizeof(fmt);
            if (fread(fmt, 1, to_read, f) != to_read) { fclose(f); return -1; }
            audio_fmt = rd_u16_le(fmt + 0);
            channels = rd_u16_le(fmt + 2);
            sample_rate = rd_u32_le(fmt + 4);
            bits = rd_u16_le(fmt + 14);
            if (audio_fmt == 0xFFFE && to_read >= 26) audio_fmt = rd_u16_le(fmt + 24);
            if (csz > to_read) fseek(f, (long)(csz - to_read), SEEK_CUR);
            if (csz & 1u) fseek(f, 1, SEEK_CUR);
            continue;
        }
        if (memcmp(ch, "data", 4) == 0) {
            if (channels == 0 || sample_rate == 0 || (bits != 16 && bits != 24 && bits != 32)) {
                fprintf(stderr, "Unsupported WAV format (fmt=%u ch=%u sr=%u bits=%u)\n",
                        audio_fmt, channels, sample_rate, bits);
                fclose(f);
                return -1;
            }
            size_t bytes_per_samp = bits / 8;
            size_t frame_bytes = bytes_per_samp * channels;
            size_t total_frames = csz / frame_bytes;
            /* Fast exact path: 16 kHz mono PCM16 */
            if (audio_fmt == 1 && channels == 1 && sample_rate == 16000 && bits == 16) {
                size_t n_samp = total_frames > 480000 ? 480000 : total_frames;
                int16_t *pcm = (int16_t *)malloc(n_samp * sizeof(int16_t));
                size_t rd = fread(pcm, 2, n_samp, f);
                for (size_t i = 0; i < rd; ++i) out480k[i] = (float)pcm[i] / 32768.0f;
                free(pcm);
                fclose(f);
                return 0;
            }
            /* General WAV path: decode up to 30 s, downmix to mono, linear-resample to 16 kHz */
            size_t max_in_frames = (size_t)sample_rate * 30;
            if (total_frames > max_in_frames) total_frames = max_in_frames;
            uint8_t *raw = (uint8_t *)malloc(total_frames * frame_bytes);
            size_t rd_frames = raw ? fread(raw, frame_bytes, total_frames, f) : 0;
            fclose(f);
            if (!raw || rd_frames == 0) { free(raw); return -1; }
            float *mono = (float *)malloc(rd_frames * sizeof(float));
            float inv_ch = 1.0f / (float)channels;
            for (size_t i = 0; i < rd_frames; ++i) {
                float acc = 0.0f;
                const uint8_t *fp = raw + i * frame_bytes;
                for (uint16_t c = 0; c < channels; ++c) {
                    const uint8_t *sp = fp + (size_t)c * bytes_per_samp;
                    if (audio_fmt == 3 && bits == 32) {
                        float v; memcpy(&v, sp, 4); acc += v;
                    } else if (bits == 16) {
                        int16_t v = (int16_t)rd_u16_le(sp); acc += (float)v / 32768.0f;
                    } else if (bits == 24) {
                        int32_t v = (int32_t)((uint32_t)sp[0] | ((uint32_t)sp[1] << 8) | ((uint32_t)sp[2] << 16));
                        if (v & 0x800000) v |= ~0xFFFFFF;
                        acc += (float)v / 8388608.0f;
                    } else {
                        int32_t v = (int32_t)rd_u32_le(sp); acc += (float)((double)v / 2147483648.0);
                    }
                }
                mono[i] = acc * inv_ch;
            }
            free(raw);
            if (sample_rate == 16000) {
                size_t n = rd_frames > 480000 ? 480000 : rd_frames;
                memcpy(out480k, mono, n * sizeof(float));
            } else {
                double ratio = (double)sample_rate / 16000.0;
                size_t out_n = (size_t)((double)rd_frames / ratio);
                if (out_n > 480000) out_n = 480000;
                for (size_t i = 0; i < out_n; ++i) {
                    double pos = (double)i * ratio;
                    size_t i0 = (size_t)pos;
                    size_t i1 = (i0 + 1 < rd_frames) ? (i0 + 1) : (rd_frames - 1);
                    float frac = (float)(pos - (double)i0);
                    out480k[i] = mono[i0] * (1.0f - frac) + mono[i1] * frac;
                }
            }
            free(mono);
            return 0;
        }
        fseek(f, (long)((csz + 1u) & ~1u), SEEK_CUR);
    }
}
#endif

typedef struct { const float *pad, *filters; float *mag, *mel; } MelCtx;

static void stft_worker(int tid, int f0, int f1, void *arg) {
    (void)tid;
    MelCtx *c = (MelCtx *)arg;
    for (int f = f0; f < f1; ++f) {
        const float *fr = c->pad + f * 160;
        float *mf = c->mag + (size_t)f * 201;
        float e = 0.0f;
#ifdef GLN_SIMD_AVX2
        __m256 ev = _mm256_setzero_ps();
        for (int n = 0; n < 400; n += 8) {
            __m256 v = _mm256_loadu_ps(fr + n);
            ev = _mm256_fmadd_ps(v, v, ev);
        }
        e = hsum256_ps(ev);
#elif defined(GLN_SIMD_NEON)
        float32x4_t ev = vdupq_n_f32(0.0f);
        for (int n = 0; n < 400; n += 4) {
            float32x4_t v = vld1q_f32(fr + n);
            ev = vfmaq_f32(ev, v, v);
        }
        e = vaddvq_f32(ev);
#elif defined(GLN_SIMD_WASM)
        v128_t ev = wasm_f32x4_splat(0.0f);
        for (int n = 0; n < 400; n += 4) {
            v128_t v = wasm_v128_load(fr + n);
            ev = wasm_f32x4_add(ev, wasm_f32x4_mul(v, v));
        }
        e = hsum_v128_f32(ev);
#else
        for (int n = 0; n < 400; ++n) e += fr[n] * fr[n];
#endif
        if (e == 0.0f) { memset(mf, 0, 201 * sizeof(float)); continue; }
        for (int k = 0; k <= 200; ++k) {
            const float *cc = DFT_COS[k], *ss = DFT_SIN[k];
#ifdef GLN_SIMD_AVX2
            __m256 re = _mm256_setzero_ps(), im = _mm256_setzero_ps();
            for (int n = 0; n < 400; n += 8) {
                __m256 xv = _mm256_loadu_ps(fr + n);
                re = _mm256_fmadd_ps(xv, _mm256_loadu_ps(cc + n), re);
                im = _mm256_fmadd_ps(xv, _mm256_loadu_ps(ss + n), im);
            }
            float r = hsum256_ps(re), imv = hsum256_ps(im);
#elif defined(GLN_SIMD_NEON)
            float32x4_t re = vdupq_n_f32(0.0f), im = vdupq_n_f32(0.0f);
            for (int n = 0; n < 400; n += 4) {
                float32x4_t xv = vld1q_f32(fr + n);
                re = vfmaq_f32(re, xv, vld1q_f32(cc + n));
                im = vfmaq_f32(im, xv, vld1q_f32(ss + n));
            }
            float r = vaddvq_f32(re), imv = vaddvq_f32(im);
#elif defined(GLN_SIMD_WASM)
            v128_t re = wasm_f32x4_splat(0.0f), im = wasm_f32x4_splat(0.0f);
            for (int n = 0; n < 400; n += 4) {
                v128_t xv = wasm_v128_load(fr + n);
                re = wasm_f32x4_add(re, wasm_f32x4_mul(xv, wasm_v128_load(cc + n)));
                im = wasm_f32x4_add(im, wasm_f32x4_mul(xv, wasm_v128_load(ss + n)));
            }
            float r = hsum_v128_f32(re), imv = hsum_v128_f32(im);
#else
            float r = 0.0f, imv = 0.0f;
            for (int n = 0; n < 400; ++n) { r += fr[n] * cc[n]; imv += fr[n] * ss[n]; }
#endif
            mf[k] = r * r + imv * imv;
        }
    }
}

static void mel_proj_worker(int tid, int m0, int m1, void *arg) {
    (void)tid;
    MelCtx *c = (MelCtx *)arg;
    for (int mb = m0; mb < m1; ++mb) {
        const float *flt = c->filters + mb * 201;
        float *out = c->mel + mb * 3000;
        for (int f = 0; f < 3000; ++f) {
            const float *mf = c->mag + (size_t)f * 201;
            int k = 0;
#ifdef GLN_SIMD_AVX2
            __m256 acc = _mm256_setzero_ps();
            for (; k + 7 < 201; k += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(flt + k), _mm256_loadu_ps(mf + k), acc);
            float s = hsum256_ps(acc);
#elif defined(GLN_SIMD_NEON)
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (; k + 3 < 201; k += 4) acc = vfmaq_f32(acc, vld1q_f32(flt + k), vld1q_f32(mf + k));
            float s = vaddvq_f32(acc);
#elif defined(GLN_SIMD_WASM)
            v128_t acc = wasm_f32x4_splat(0.0f);
            for (; k + 3 < 201; k += 4) acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_v128_load(flt + k), wasm_v128_load(mf + k)));
            float s = hsum_v128_f32(acc);
#else
            float s = 0.0f;
#endif
            for (; k < 201; ++k) s += flt[k] * mf[k];
            if (s < 1e-10f) s = 1e-10f;
            out[f] = log10f(s);
        }
    }
}

static void compute_log_mel(const WhisperModel *m, const float *audio480k, float *mel_80x3000) {
    init_dft_tables();
    float *pad = (float *)aligned_alloc64(480400 * sizeof(float));
    for (int i = 0; i < 200; ++i) pad[i] = audio480k[200 - i];
    memcpy(pad + 200, audio480k, 480000 * sizeof(float));
    for (int i = 0; i < 200; ++i) pad[480200 + i] = audio480k[479998 - i];

    float *mag = (float *)aligned_alloc64(3000 * 201 * sizeof(float));
    MelCtx ctx = {pad, m->mel_filters, mag, mel_80x3000};
    tp_parallel_for(3000, 64, stft_worker, &ctx);
    aligned_free64(pad);
    tp_parallel_for(80, 4, mel_proj_worker, &ctx);
    aligned_free64(mag);

    float global_max = -1e30f;
    for (int i = 0; i < 80 * 3000; ++i) if (mel_80x3000[i] > global_max) global_max = mel_80x3000[i];
    float floor_v = global_max - 8.0f;
    for (int i = 0; i < 80 * 3000; ++i) {
        float v = mel_80x3000[i];
        if (v < floor_v) v = floor_v;
        mel_80x3000[i] = (v + 4.0f) * 0.25f;
    }
}

/* =========================================================================
 * 8. Language Detection (all 99 Whisper languages), Anti-Hallucination
 *    Decoding, CLI / Serve / Batch Benchmark, and WebAssembly C API
 * ========================================================================= */
static const char *WHISPER_LANGS[99] = {
    "en","zh","de","es","ru","ko","fr","ja","pt","tr",
    "pl","ca","nl","ar","sv","it","id","hi","fi","vi",
    "he","uk","el","ms","cs","ro","da","hu","ta","no",
    "th","ur","hr","bg","lt","la","mi","ml","cy","sk",
    "te","fa","lv","bn","sr","az","sl","kn","et","mk",
    "br","eu","is","hy","ne","mn","bs","kk","sq","sw",
    "gl","mr","pa","si","km","sn","yo","so","af","oc",
    "ka","be","tg","sd","gu","am","yi","lo","uz","fo",
    "ht","ps","tk","nn","mt","sa","lb","my","bo","tl",
    "mg","as","tt","haw","ln","ha","ba","jw","su"
};

/* Official OpenAI Whisper non-speech symbol suppression list (multilingual BPE) */
static const int WHISPER_SUPPRESS_TOKENS[] = {
    1, 2, 7, 8, 9, 10, 14, 25, 26, 27, 28, 29, 31, 58, 59, 60, 61, 62, 63,
    90, 91, 92, 93, 359, 503, 522, 542, 873, 893, 902, 918, 922, 931, 1350,
    1853, 1982, 2460, 2627, 3246, 3253, 3268, 3536, 3846, 3961, 4183, 4667,
    6585, 6647, 7273, 9061, 9383, 10428, 10929, 11938, 12033, 12331, 12562,
    13793, 14157, 14635, 15265, 15618, 16553, 16604, 18362, 18956, 20075,
    21675, 22520, 26130, 26161, 26435, 28279, 29464, 31650, 32302, 32470,
    36865, 42863, 47425, 49870, 50254
};

static int parse_lang_token(const char *s) {
    if (!s || !*s || strcmp(s, "auto") == 0) return 0;
    for (int i = 0; i < 99; ++i) {
        if (strcmp(s, WHISPER_LANGS[i]) == 0) return 50259 + i;
    }
    int v = atoi(s);
    return (v >= 50259 && v <= 50357) ? v : 0;
}

static const char *lang_token_to_code(int tok) {
    if (tok >= 50259 && tok <= 50357) return WHISPER_LANGS[tok - 50259];
    return "en";
}

typedef struct {
    double ms_mel, ms_enc, ms_dec;
    int n_tokens;
    int lang_tok;
    float lang_prob;
    float no_speech_prob;
    float avg_logprob;
} TranscribeInfo;

static void transcribe_pcm480k(const WhisperModel *m, const float *audio480k, int lang_tok, int max_new,
                               char *out_text, size_t out_cap, TranscribeInfo *info) {
    TranscribeInfo local_info;
    memset(&local_info, 0, sizeof(local_info));
    local_info.lang_tok = (lang_tok >= 50259 && lang_tok <= 50357) ? lang_tok : 50259;

    /* Fast silence gate: avoid running encoder/decoder on empty audio */
    float peak = 0.0f;
    for (int i = 0; i < 480000; ++i) {
        float a = fabsf(audio480k[i]);
        if (a > peak) peak = a;
    }
    if (peak < 5e-4f) {
        out_text[0] = '\0';
        local_info.no_speech_prob = 1.0f;
        if (info) *info = local_info;
        return;
    }

    float *mel = (float *)aligned_alloc64(80 * 3000 * sizeof(float));
    float *feat = (float *)aligned_alloc64(1500 * 384 * sizeof(float));
    float *logits = (float *)aligned_alloc64((size_t)m->hdr.n_vocab * sizeof(float));
    const int V = (int)m->hdr.n_vocab;

    if (max_new < 1) max_new = 1;
    if (max_new > MAX_DEC_CTX - 8) max_new = MAX_DEC_CTX - 8;

    double t0 = now_ms();
    compute_log_mel(m, audio480k, mel);
    double t1 = now_ms();

    whisper_encode(m, mel, feat);
    double t2 = now_ms();

    double t_kv0 = now_ms();
    DecoderCache cache;
    decoder_cache_init(&cache, m, feat);
    g_ms_dec_kv += now_ms() - t_kv0;

    /* Step 0: feed <|startoftranscript|> (50258) to get official no_speech_prob + 99-language probabilities */
    int sot = 50258;
    whisper_decode_step(m, &cache, &sot, 1, logits);

    float max_all = logits[0];
    for (int v = 1; v < V; ++v) if (logits[v] > max_all) max_all = logits[v];
    double sum_all = 0.0;
    for (int v = 0; v < V; ++v) sum_all += exp((double)(logits[v] - max_all));
    float no_speech_prob = (float)(exp((double)(logits[50362] - max_all)) / sum_all);
    local_info.no_speech_prob = no_speech_prob;

    /* Language detection over tokens [50259..50357] */
    int best_lang = 50259;
    float max_lang = logits[50259];
    for (int v = 50260; v <= 50357; ++v) {
        if (logits[v] > max_lang) { max_lang = logits[v]; best_lang = v; }
    }
    double sum_lang = 0.0;
    for (int v = 50259; v <= 50357; ++v) sum_lang += exp((double)(logits[v] - max_lang));
    if (lang_tok == 0) lang_tok = best_lang;
    local_info.lang_tok = lang_tok;
    local_info.lang_prob = (float)(exp((double)(logits[lang_tok] - max_lang)) / sum_lang);

    int gen[MAX_DEC_CTX], n_gen = 0;
    double sum_logprob = 0.0;

    if (no_speech_prob <= 0.85f) {
        /* Step 1: feed [<|lang|>, <|transcribe|>, <|notimestamps|>] continuing the same KV cache */
        int rest[3] = {lang_tok, 50359, 50363};
        whisper_decode_step(m, &cache, rest, 3, logits);

        const int n_sup = (int)(sizeof(WHISPER_SUPPRESS_TOKENS) / sizeof(WHISPER_SUPPRESS_TOKENS[0]));

        for (int step = 0; step < max_new; ++step) {
            /* 1. Suppress all special/timestamp tokens > EOT (50258..V-1) and non-speech symbols */
            for (int v = 50258; v < V; ++v) logits[v] = -1e30f;
            for (int s = 0; s < n_sup; ++s) {
                int tid = WHISPER_SUPPRESS_TOKENS[s];
                if (tid >= 0 && tid < V) logits[tid] = -1e30f;
            }
            if (step == 0) {
                logits[220] = -1e30f; /* Suppress blank space as first token */
            }

            /* 2. N-gram repetition-loop protection (prevents greedy 1,1,1... / phrase cycles) */
            int hard_stop = 0;
            for (int p = 1; p <= 12; ++p) {
                if (n_gen >= 2 * p &&
                    memcmp(gen + n_gen - p, gen + n_gen - 2 * p, (size_t)p * sizeof(int)) == 0) {
                    int reps = 2;
                    while (n_gen >= (reps + 1) * p &&
                           memcmp(gen + n_gen - p, gen + n_gen - (reps + 1) * p, (size_t)p * sizeof(int)) == 0) {
                        ++reps;
                    }
                    if (reps >= 3) {
                        /* Already repeated 3 full cycles -> trim redundant cycles & stop */
                        n_gen -= (reps - 1) * p;
                        hard_stop = 1;
                        break;
                    }
                    int next_loop_tok = gen[n_gen - p];
                    if (next_loop_tok >= 0 && next_loop_tok < 50257) {
                        logits[next_loop_tok] -= 7.0f;
                        logits[50257] += 1.5f;
                    }
                }
            }
            if (hard_stop) break;

            /* Soft sliding-window penalty if the same token repeats excessively in last 16 tokens */
            int win_start = n_gen > 16 ? (n_gen - 16) : 0;
            for (int i = win_start; i < n_gen; ++i) {
                int tok = gen[i];
                if (tok < 0 || tok >= 50257) continue;
                int cnt = 0;
                for (int j = win_start; j < n_gen; ++j) if (gen[j] == tok) ++cnt;
                if (cnt >= 5) logits[tok] -= 1.2f * (float)(cnt - 4);
            }

            /* 3. Pick best token & track exact log-probability */
            int best = 0;
            float best_v = logits[0];
            for (int v = 1; v < V; ++v) {
                if (logits[v] > best_v) { best_v = logits[v]; best = v; }
            }
            double z = 0.0;
            for (int v = 0; v < 50258; ++v) {
                if (logits[v] > -1e20f) z += exp((double)(logits[v] - best_v));
            }
            double tok_lp = -log(z > 1.0 ? z : 1.0);

            if (best == 50257) break;
            sum_logprob += tok_lp;
            gen[n_gen++] = best;

            /* Immediate post-append 3x cycle check */
            int broke_loop = 0;
            for (int p = 1; p <= 12; ++p) {
                if (n_gen >= 3 * p &&
                    memcmp(gen + n_gen - p, gen + n_gen - 2 * p, (size_t)p * sizeof(int)) == 0 &&
                    memcmp(gen + n_gen - p, gen + n_gen - 3 * p, (size_t)p * sizeof(int)) == 0) {
                    n_gen -= 2 * p;
                    broke_loop = 1;
                    break;
                }
            }
            if (broke_loop) break;

            if (step + 1 < max_new) whisper_decode_step(m, &cache, &best, 1, logits);
        }
    }
    decoder_cache_free(&cache);
    double t3 = now_ms();

    float avg_lp = (n_gen > 0) ? (float)(sum_logprob / (double)n_gen) : 0.0f;
    local_info.avg_logprob = avg_lp;

    /* Standard OpenAI Whisper hallucination rejection on silence/noise */
    if ((no_speech_prob > 0.60f && avg_lp < -1.0f) || (n_gen >= 8 && avg_lp < -1.45f)) {
        n_gen = 0;
    }

    size_t pos = 0;
    for (int i = 0; i < n_gen; ++i) {
        int tid = gen[i];
        if (tid >= 0 && tid < 50257) {
            uint32_t o0 = m->vocab_off[tid], o1 = m->vocab_off[tid + 1];
            uint32_t len = o1 - o0;
            if (pos + len + 1 < out_cap) { memcpy(out_text + pos, m->vocab_bytes + o0, len); pos += len; }
        }
    }
    out_text[pos] = '\0';
    size_t s = 0;
    while (out_text[s] == ' ' || out_text[s] == '\t' || out_text[s] == '\n' || out_text[s] == '\r') ++s;
    if (s > 0) memmove(out_text, out_text + s, pos - s + 1);
    size_t e = strlen(out_text);
    while (e > 0 && (out_text[e - 1] == ' ' || out_text[e - 1] == '\t' || out_text[e - 1] == '\n' || out_text[e - 1] == '\r'))
        out_text[--e] = '\0';

    local_info.ms_mel = t1 - t0;
    local_info.ms_enc = t2 - t1;
    local_info.ms_dec = t3 - t2;
    local_info.n_tokens = n_gen;
    if (info) *info = local_info;

    aligned_free64(logits); aligned_free64(feat); aligned_free64(mel);
}

#ifdef __EMSCRIPTEN__
/* =========================================================================
 * 9. WebAssembly Exported C API (100% in-browser execution, zero server)
 * ========================================================================= */
static WhisperModel g_wasm_model;
static int g_wasm_loaded = 0;
static int g_wasm_inited = 0;
static double g_wasm_load_ms = 0.0;
static char g_wasm_json[8192];

EMSCRIPTEN_KEEPALIVE
const char *gln_wasm_backend(void) {
    return GLN_BACKEND_NAME;
}

EMSCRIPTEN_KEEPALIVE
void gln_wasm_free_model(void) {
    if (g_wasm_loaded) {
        free_model(&g_wasm_model);
        g_wasm_loaded = 0;
    }
}

EMSCRIPTEN_KEEPALIVE
int gln_wasm_load_model(const uint8_t *data, int nbytes) {
    if (!g_wasm_inited) {
        init_luts();
        init_dft_tables();
        tp_init(1);
        g_wasm_inited = 1;
    }
    gln_wasm_free_model();
    if (!data || nbytes <= (int)sizeof(GlncHeader)) return -1;

    double t0 = now_ms();
    memset(&g_wasm_model, 0, sizeof(g_wasm_model));
    g_wasm_model.file_bytes = (size_t)nbytes;
    g_wasm_model.file_buf = (uint8_t *)aligned_alloc64((size_t)nbytes);
    if (!g_wasm_model.file_buf) return -2;
    memcpy(g_wasm_model.file_buf, data, (size_t)nbytes);
    if (init_model_from_buf(&g_wasm_model, "wasm_mem") != 0) {
        free_model(&g_wasm_model);
        return -3;
    }
    g_wasm_load_ms = now_ms() - t0;
    g_wasm_loaded = 1;
    return 0;
}

EMSCRIPTEN_KEEPALIVE
const char *gln_wasm_transcribe_pcm(const float *pcm_16k, int n_samples, const char *lang, int max_tokens) {
    if (!g_wasm_loaded) {
        snprintf(g_wasm_json, sizeof(g_wasm_json), "{\"error\":\"No model loaded\"}");
        return g_wasm_json;
    }
    float *audio = (float *)aligned_alloc64(480000 * sizeof(float));
    if (!audio) {
        snprintf(g_wasm_json, sizeof(g_wasm_json), "{\"error\":\"OOM allocating audio buffer\"}");
        return g_wasm_json;
    }
    memset(audio, 0, 480000 * sizeof(float));
    if (pcm_16k && n_samples > 0) {
        int n = n_samples > 480000 ? 480000 : n_samples;
        memcpy(audio, pcm_16k, (size_t)n * sizeof(float));
    }
    if (max_tokens <= 0) max_tokens = 128;
    int ltok = parse_lang_token(lang);
    char text[2048];
    TranscribeInfo info;
    g_ms_conv = g_ms_enc_gemm = g_ms_enc_mha = g_ms_dec_kv = g_ms_dec_blk = g_ms_dec_emb = 0;
    transcribe_pcm480k(&g_wasm_model, audio, ltok, max_tokens, text, sizeof(text), &info);
    aligned_free64(audio);

    size_t pos = 0;
    pos += (size_t)snprintf(g_wasm_json + pos, sizeof(g_wasm_json) - pos, "{\"text\":\"");
    for (const char *p = text; *p && pos + 8 < sizeof(g_wasm_json); ++p) {
        unsigned char ch = (unsigned char)*p;
        if (ch == '"') { g_wasm_json[pos++] = '\\'; g_wasm_json[pos++] = '"'; }
        else if (ch == '\\') { g_wasm_json[pos++] = '\\'; g_wasm_json[pos++] = '\\'; }
        else if (ch == '\n') { g_wasm_json[pos++] = '\\'; g_wasm_json[pos++] = 'n'; }
        else if (ch == '\r') { g_wasm_json[pos++] = '\\'; g_wasm_json[pos++] = 'r'; }
        else if (ch == '\t') { g_wasm_json[pos++] = '\\'; g_wasm_json[pos++] = 't'; }
        else if (ch >= 0x20) { g_wasm_json[pos++] = (char)ch; }
    }
    snprintf(g_wasm_json + pos, sizeof(g_wasm_json) - pos,
             "\",\"lang\":\"%s\",\"lang_prob\":%.3f,\"no_speech_prob\":%.3f,\"avg_logprob\":%.3f,"
             "\"tokens\":%d,\"mel_ms\":%.1f,\"enc_ms\":%.1f,\"dec_ms\":%.1f,\"total_ms\":%.1f,"
             "\"conv_ms\":%.1f,\"gemm_ms\":%.1f,\"mha_ms\":%.1f,\"kv_ms\":%.1f,\"blk_ms\":%.1f,\"emb_ms\":%.1f,"
             "\"size_mb\":%.2f,\"load_ms\":%.1f,\"backend\":\"%s\"}",
             lang_token_to_code(info.lang_tok), info.lang_prob, info.no_speech_prob, info.avg_logprob,
             info.n_tokens, info.ms_mel, info.ms_enc, info.ms_dec, info.ms_mel + info.ms_enc + info.ms_dec,
             g_ms_conv, g_ms_enc_gemm, g_ms_enc_mha, g_ms_dec_kv, g_ms_dec_blk, g_ms_dec_emb,
             (double)g_wasm_model.file_bytes / 1e6, g_wasm_load_ms, GLN_BACKEND_NAME);
    return g_wasm_json;
}
#else
static void transcribe_wav(const WhisperModel *m, const char *wav_path, int lang_tok, int max_new,
                           char *out_text, size_t out_cap, TranscribeInfo *info) {
    float *audio = (float *)aligned_alloc64(480000 * sizeof(float));
    double t0 = now_ms();
    if (load_wav_16k(wav_path, audio) != 0) {
        snprintf(out_text, out_cap, "<ERR>");
        if (info) memset(info, 0, sizeof(*info));
        aligned_free64(audio);
        return;
    }
    double t_wav = now_ms() - t0;
    transcribe_pcm480k(m, audio, lang_tok, max_new, out_text, out_cap, info);
    if (info) info->ms_mel += t_wav;
    aligned_free64(audio);
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    init_luts();
    init_dft_tables();

    if (argc == 2 && (strcmp(argv[1], "--version") == 0 || strcmp(argv[1], "-V") == 0)) {
        printf("gln_whisper v0.4.0 (%s)\n", GLN_BACKEND_NAME);
        return 0;
    }

    if (argc < 3) {
        printf("gln_whisper v0.4.0 (%s)\n", GLN_BACKEND_NAME);
        printf("Usage:\n");
        printf("  gln_whisper <model.glnc> <audio.wav> [--lang auto|en|ru|de|es|...] [--max-tokens N] [--threads N] [--warmup N] [--repeat N]\n");
        printf("  gln_whisper <model.glnc> --batch-test <speech_dir> [--threads N]\n");
        printf("  gln_whisper <model.glnc> --serve [--max-tokens N] [--threads N]\n");
        printf("  gln_whisper --version\n");
        return 1;
    }

    const char *model_path = argv[1];
    int threads = 0, lang_tok = 0, max_tokens = 128, warmup = 1, repeat = 1, batch_mode = 0, serve_mode = 0;
    const char *speech_dir = NULL, *wav_path = NULL;

    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--batch-test") == 0 && i + 1 < argc) { batch_mode = 1; speech_dir = argv[++i]; }
        else if (strcmp(argv[i], "--serve") == 0) { serve_mode = 1; }
        else if (strcmp(argv[i], "--lang") == 0 && i + 1 < argc) { lang_tok = parse_lang_token(argv[++i]); }
        else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) { max_tokens = atoi(argv[++i]); }
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) { threads = atoi(argv[++i]); }
        else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) { warmup = atoi(argv[++i]); }
        else if (strcmp(argv[i], "--repeat") == 0 && i + 1 < argc) { repeat = atoi(argv[++i]); }
        else if (!wav_path) { wav_path = argv[i]; }
    }
    tp_init(threads);

    double t_load0 = now_ms();
    WhisperModel m;
    if (load_model(&m, model_path) != 0) { tp_destroy(); return 1; }
    double ms_load = now_ms() - t_load0;

    if (serve_mode) {
        printf("READY %.2f %.1f %d %s\n", (double)m.file_bytes / 1e6, ms_load, g_tp.n_threads, GLN_BACKEND_NAME);
        fflush(stdout);
        char line[1024];
        while (fgets(line, sizeof(line), stdin)) {
            size_t len = strlen(line);
            while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
            if (len == 0) continue;
            if (strcmp(line, "QUIT") == 0) break;
            char *sp = strchr(line, ' ');
            if (!sp) { printf("{\"error\":\"bad request\"}\n"); fflush(stdout); continue; }
            *sp = '\0';
            int ltok = parse_lang_token(line);
            const char *wp = sp + 1;
            char text[2048];
            TranscribeInfo info;
            transcribe_wav(&m, wp, ltok, max_tokens, text, sizeof(text), &info);
            printf("{\"text\":\"");
            for (const char *p = text; *p; ++p) {
                unsigned char ch = (unsigned char)*p;
                if (ch == '"') printf("\\\"");
                else if (ch == '\\') printf("\\\\");
                else if (ch == '\n') printf("\\n");
                else if (ch == '\r') printf("\\r");
                else if (ch == '\t') printf("\\t");
                else if (ch >= 0x20) putchar(ch);
            }
            printf("\",\"lang\":\"%s\",\"lang_prob\":%.3f,\"no_speech_prob\":%.3f,\"avg_logprob\":%.3f,"
                   "\"tokens\":%d,\"mel_ms\":%.1f,\"enc_ms\":%.1f,\"dec_ms\":%.1f,\"total_ms\":%.1f,"
                   "\"size_mb\":%.2f,\"load_ms\":%.1f,\"backend\":\"%s\"}\n",
                   lang_token_to_code(info.lang_tok), info.lang_prob, info.no_speech_prob, info.avg_logprob,
                   info.n_tokens, info.ms_mel, info.ms_enc, info.ms_dec, info.ms_mel + info.ms_enc + info.ms_dec,
                   (double)m.file_bytes / 1e6, ms_load, GLN_BACKEND_NAME);
            fflush(stdout);
        }
        free_model(&m);
        tp_destroy();
        return 0;
    }

    printf("[gln_whisper C | %s] Model=%s | Size=%.2f MB | Threads=%d | Load=%.1f ms\n",
           GLN_BACKEND_NAME, model_path, (double)m.file_bytes / 1e6, g_tp.n_threads, ms_load);

    if (!batch_mode) {
        if (!wav_path) { fprintf(stderr, "Missing WAV path.\n"); free_model(&m); tp_destroy(); return 1; }
        char text[2048];
        TranscribeInfo info;
        for (int w = 0; w < warmup; ++w) transcribe_wav(&m, wav_path, lang_tok, max_tokens, text, sizeof(text), &info);
        g_ms_conv = g_ms_enc_gemm = g_ms_enc_mha = g_ms_dec_kv = g_ms_dec_blk = g_ms_dec_emb = 0;
        double tot_arr[64], sum_m = 0, sum_e = 0, sum_d = 0;
        int reps = repeat > 64 ? 64 : (repeat < 1 ? 1 : repeat);
        for (int r = 0; r < reps; ++r) {
            transcribe_wav(&m, wav_path, lang_tok, max_tokens, text, sizeof(text), &info);
            tot_arr[r] = info.ms_mel + info.ms_enc + info.ms_dec;
            sum_m += info.ms_mel; sum_e += info.ms_enc; sum_d += info.ms_dec;
        }
        qsort(tot_arr, reps, sizeof(double), cmp_double);
        printf("  Lang : %s (%.1f%%) | no_speech=%.2f | avg_lp=%.2f\n",
               lang_token_to_code(info.lang_tok), info.lang_prob * 100.0f, info.no_speech_prob, info.avg_logprob);
        printf("  Text : '%s' (%d tokens)\n", text, info.n_tokens);
        printf("  Time : p50=%.1f ms (mel=%.1f enc=%.1f [conv=%.1f gemm=%.1f mha=%.1f] dec=%.1f [kv=%.1f blk=%.1f emb=%.1f])\n",
               tot_arr[reps / 2], sum_m / reps, sum_e / reps, g_ms_conv / reps, g_ms_enc_gemm / reps, g_ms_enc_mha / reps,
               sum_d / reps, g_ms_dec_kv / reps, g_ms_dec_blk / reps, g_ms_dec_emb / reps);
    } else {
        char mpath[512];
        snprintf(mpath, sizeof(mpath), "%s/manifest.jsonl", speech_dir);
        FILE *f = fopen(mpath, "rb");
        if (!f) { fprintf(stderr, "Cannot open %s\n", mpath); free_model(&m); tp_destroy(); return 1; }
        char line[2048];
        double times[256], sum_m = 0, sum_e = 0, sum_d = 0;
        int n = 0;
        double t_all0 = now_ms();
        while (fgets(line, sizeof(line), f)) {
            if (!strstr(line, "\"split\": \"test\"") && !strstr(line, "\"split\":\"test\"")) continue;
            const char *wp = strstr(line, "\"wav\"");
            if (!wp) continue;
            const char *q1 = strchr(wp + 5, '"'); if (!q1) continue;
            const char *q2 = strchr(q1 + 1, '"'); if (!q2) continue;
            char wname[64];
            size_t wl = (size_t)(q2 - q1 - 1);
            if (wl >= sizeof(wname)) continue;
            memcpy(wname, q1 + 1, wl); wname[wl] = '\0';
            int ltok = (strstr(line, "\"lang\": \"en\"") || strstr(line, "\"lang\":\"en\"")) ? 50259 : 50263;
            char full_wav[512];
            snprintf(full_wav, sizeof(full_wav), "%s/%s", speech_dir, wname);
            char text[1024];
            TranscribeInfo info;
            transcribe_wav(&m, full_wav, ltok, 24, text, sizeof(text), &info);
            double tot = info.ms_mel + info.ms_enc + info.ms_dec;
            times[n++] = tot;
            sum_m += info.ms_mel; sum_e += info.ms_enc; sum_d += info.ms_dec;
            if (n <= 6) printf("  %s -> '%s' (%.1f ms: mel=%.1f enc=%.1f dec=%.1f)\n", wname, text, tot, info.ms_mel, info.ms_enc, info.ms_dec);
        }
        fclose(f);
        double t_all = now_ms() - t_all0;
        qsort(times, n, sizeof(double), cmp_double);
        printf("  BATCH %d clips done in %.2f s | p50=%.1f ms | avg=%.1f ms (mel=%.1f enc=%.1f dec=%.1f)\n",
               n, t_all / 1000.0, times[n / 2], (sum_m + sum_e + sum_d) / n, sum_m / n, sum_e / n, sum_d / n);
    }

    free_model(&m);
    tp_destroy();
    return 0;
}
#endif
