// What every file with GPU kernels needs: error checks, math and buffers. Define GPU_SOURCE, the
// name of the file for error messages, before including this.
#pragma once
#include "fatal.h"
#include "gpu_api.h"

#ifdef SAND_AMD
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>

#define CK(call) check((call), #call, __LINE__)
static void check(cudaError_t e, const char* what, int line) {
    if (e == cudaSuccess) return;
    if (e == cudaErrorMemoryAllocation)
        fatal("Graphics memory ran out. Close other apps, use fewer grains or increase the grain radius.");
    if (e == cudaErrorNoKernelImageForDevice || e == cudaErrorUnsupportedPtxVersion)
        fatal("This GPU or driver cannot run this build. Update the " GPU_VENDOR " driver and check the supported GPUs.");
    fatal("The simulation stopped. Update your " GPU_VENDOR " driver and try fewer particles.\n" GPU_RUNTIME " error at " GPU_SOURCE ":%d: %s\n%s", line, cudaGetErrorString(e), what);
}

// ---------------------------------------------------------------- math
#define HD __host__ __device__ __forceinline__
#define DEV __device__ __forceinline__
HD float3 f3(float x, float y, float z) { return make_float3(x, y, z); }
HD float3 f3(float4 v) { return make_float3(v.x, v.y, v.z); }
HD float3 operator+(float3 a, float3 b) { return f3(a.x + b.x, a.y + b.y, a.z + b.z); }
HD float3 operator-(float3 a, float3 b) { return f3(a.x - b.x, a.y - b.y, a.z - b.z); }
HD float3 operator*(float3 a, float s) { return f3(a.x * s, a.y * s, a.z * s); }
#ifndef SAND_AMD                           // HIP's vectors have these
HD void operator+=(float3& a, float3 b) { a = a + b; }
HD void operator-=(float3& a, float3 b) { a = a - b; }
#endif
// The contact kernels must round alike, or recording effects would change a simulation. Where a sum
// has two products, or a product has two uses, the compiler may fuse a different one in each kernel.
// So those are spelled out: exact() is never fused with a sum around it, fused() always is.
// Divisions are products too, with the reciprocal.
HD float exact(float a, float b) {
#ifdef __CUDA_ARCH__
    return __fmul_rn(a, b);
#else
#ifdef __clang__
#pragma clang fp contract(off)             // HIP's __fmul_rn is a plain product, which can still be fused
#endif
    return a * b;
#endif
}
HD float fused(float a, float b, float c) {      // a * b + c
#ifdef __CUDA_ARCH__
    return __fmaf_rn(a, b, c);
#elif defined __HIP_DEVICE_COMPILE__
    return __builtin_fmaf(a, b, c);
#else
    return a * b + c;
#endif
}
HD float3 exact(float3 a, float s) { return f3(exact(a.x, s), exact(a.y, s), exact(a.z, s)); }
HD float3 less(float3 a, float3 b, float s) {    // a - b * s
    return f3(fused(-b.x, s, a.x), fused(-b.y, s, a.y), fused(-b.z, s, a.z));
}
HD float dot(float3 a, float3 b) { return fused(a.z, b.z, fused(a.y, b.y, exact(a.x, b.x))); }
HD float length(float3 a) { return sqrtf(dot(a, a)); }
// Exactly zero for a vector with itself, and exactly opposite when either one is flipped
HD float3 cross3(float3 a, float3 b) {
    return f3(exact(a.y, b.z) - exact(a.z, b.y), exact(a.z, b.x) - exact(a.x, b.z), exact(a.x, b.y) - exact(a.y, b.x));
}
HD float4 f4(float3 a, float w) { return make_float4(a.x, a.y, a.z, w); }
HD float lerpf(float a, float b, float t) { return a + (b - a) * t; }
HD float clampf(float v, float a, float b) { return fminf(fmaxf(v, a), b); }
DEV float3 clampLength(float3 v, float m) {
    float l2 = dot(v, v);
    return l2 > m * m ? exact(v, m * rsqrtf(l2)) : v;
}

// One bit for each thread of a warp. AMD's have 32 threads too, but HIP always passes 64 bits
#ifdef SAND_AMD
using Lanes = unsigned long long;
#else
using Lanes = uint32_t;
#endif
constexpr Lanes kAllLanes = 0xffffffffu;

// Info word of a grain, stored in position.w. The rest of it is only for the solver, see sim.cu.
HD uint32_t materialOf(uint32_t w) { return w >> 8 & 7; }
HD float sizeOf(uint32_t w) { return (w & 0xff) * (1.0f / 255.0f); }   // radius, as a part of the largest
HD float shadeOf(float random) { return lerpf(0.78f, 1.12f, random); }  // grains of a material differ this much in brightness

// ---------------------------------------------------------------- host side
template <class T>
struct Buf {
    T* p = nullptr;
    T* host = nullptr;
    size_t n = 0;
    void alloc(size_t count, bool mapped = false) {
        if (n == count && bool(host) == mapped) return;
        release();
        if (!count) return;
        if (mapped) {
            if (cudaHostAlloc(&host, count * sizeof(T), cudaHostAllocMapped) != cudaSuccess ||
                cudaHostGetDevicePointer(&p, host, 0) != cudaSuccess) {
                cudaGetLastError();
                release();
                throw MemoryError("Windows could not reserve enough shared memory. Try fewer grains.");
            }
        } else {
            auto result = cudaMalloc(&p, count * sizeof(T));
            if (result == cudaErrorMemoryAllocation) {
                cudaGetLastError();
                p = nullptr;
                throw MemoryError("Graphics memory ran out. Close other apps or try fewer grains.");
            }
            CK(result);
        }
        n = count;
    }
    void release() {
        if (host) CK(cudaFreeHost(host));
        else if (p) CK(cudaFree(p));
        host = p = nullptr;
        n = 0;
    }
    void upload(const void* src, size_t count, size_t at = 0) {
        if (count && host) memcpy(host + at, src, count * sizeof(T));
        else if (count) CK(cudaMemcpy(p + at, src, count * sizeof(T), cudaMemcpyHostToDevice));
    }
    void restore(const Buf& initial, cudaStream_t stream) {
        if (initial.host) CK(cudaMemcpyAsync(p, initial.host, initial.n * sizeof(T), cudaMemcpyHostToDevice, stream));
        else if (initial.n) CK(cudaMemcpyAsync(p, initial.p, initial.n * sizeof(T), cudaMemcpyDeviceToDevice, stream));
    }
    operator T*() const { return p; }
};
