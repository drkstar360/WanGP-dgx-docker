// Copyright (c) 2026 DeepBeepMeep - WanGP Community License 2.0 (see LICENSE.txt)
// The reader of table rows (rows.inc) on its own, for CPUs the x86 library (linear.cpp, AVX2) does not run on: Linux aarch64 (DGX Spark).
// rows.inc is plain C++ (pread, a cache of rows, IQ4_NL decoding): only the few definitions it takes from linear.cpp and ggml_port.h are
// given here, without x86 intrinsics. Built as cpu_linear_rows_linux_<machine>.so by build.py; loaded by cpu_linear.rows_library().
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#define CPU_LINEAR_API extern "C" __attribute__((visibility("default")))

typedef uint16_t ggml_half;
typedef struct { ggml_half d; uint8_t qs[16]; } block_iq4_nl;  // ggml_port.h

// IEEE half to float, subnormals included (ggml_port.h uses the F16C instruction instead)
static inline float portable_fp16_to_fp32(ggml_half h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exponent = (h >> 10) & 0x1Fu, mantissa = h & 0x3FFu, bits;
    if (exponent == 0) {
        if (mantissa == 0) bits = sign;
        else {
            exponent = 113;
            while (!(mantissa & 0x400u)) { mantissa <<= 1; --exponent; }
            bits = sign | (exponent << 23) | ((mantissa & 0x3FFu) << 13);
        }
    } else if (exponent == 31) bits = sign | 0x7F800000u | (mantissa << 13);
    else bits = sign | ((exponent + 112) << 23) | (mantissa << 13);
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}
#define GGML_CPU_FP16_TO_FP32(x) portable_fp16_to_fp32(x)

static const int8_t kvalues_iq4nl_port[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};  // linear.cpp

// host tracing of linear.cpp (cpu_linear.trace): not available in this library, never enabled
struct HostStamp;
static std::atomic<HostStamp *> host_stamps{nullptr};
static inline int64_t host_trace_clock() { return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static inline void host_trace(int, int64_t, int64_t) {}

#include "rows.inc"
