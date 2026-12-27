// Runs the kernels that make something to draw from the grains, and keeps their buffers.
#pragma once
#include "gpu.cuh"

#define NOMINMAX
#ifdef SAND_AMD
#include <hipcub/device/device_scan.hpp>
namespace cub = hipcub;
#else
#include <cub/device/device_scan.cuh>
#endif

#include <functional>

struct Work {
    cudaStream_t stream = nullptr;
    std::function<void(const void*, uint32_t)>* launched = nullptr;
    Buf<uint8_t> scratch;

    template <class... KA, class... A>
    void run(void (*k)(KA...), uint32_t groups, uint32_t size, A... a) {
        if (!groups) return;
        k<<<groups, size, 0, stream>>>(a...);
        CK(cudaGetLastError());
        if (launched && *launched) (*launched)((const void*)k, groups * size);
    }
    template <class... KA, class... A>
    void each(void (*k)(KA...), uint32_t items, A... a) { run(k, (items + 255) / 256, 256, a...); }

    // More room in a buffer, with some to spare. Its first `keep` entries stay
    template <class T>
    void reserve(Buf<T>& b, size_t count, size_t keep = 0) {
        if (count <= b.n) return;
        Buf<T> more;
        more.alloc(count + count / 4);
        if (keep) CK(cudaMemcpyAsync(more.p, b.p, keep * sizeof(T), cudaMemcpyDeviceToDevice, stream));
        CK(cudaStreamSynchronize(stream));
        std::swap(b, more);
        more.release();
    }
    void workspace(size_t bytes) { reserve(scratch, bytes); }
    template <class T>
    void readBack(T* to, const T* from, size_t count) {
        CK(cudaMemcpyAsync(to, from, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
    }
    uint32_t readBack(const uint32_t* p) {
        uint32_t v;
        readBack(&v, p, 1);
        return v;
    }
    void sum(uint32_t* counts, uint32_t n) {   // each entry becomes the total before it, the last one that of all
        size_t bytes = 0;
        CK(cub::DeviceScan::ExclusiveSum(nullptr, bytes, counts, counts, (int)n, stream));
        workspace(bytes);
        bytes = scratch.n;
        CK(cub::DeviceScan::ExclusiveSum(scratch.p, bytes, counts, counts, (int)n, stream));
    }
};
