// Runs many substeps in one launch. Blocks stay on their core and take tasks from a counter. A task
// is one substep of a patch, which is a run of neighboring grains.
//
// A body does the work of a task with all threads of the block:
//   uint32_t patches()                          patches with work
//   uint32_t reach()                            largest distance, in patches, to a patch it reads
//   void operator()(uint32_t patch, uint32_t t) t counts from 0 within the launch
// patches() and reach() run on the GPU when the kernel starts, so they can use what earlier launches
// left there. Substep t reads buffer t & 1 and writes the other one.
//
// A patch may start substep t once every patch within reach has finished t substeps. Whoever reads a
// patch is also within its reach, so nobody overwrites a buffer that is still being read.
//
// Tasks are handed out tile by tile. For each substep the patches of a tile move back by reach. All
// that a task waits for comes earlier in this order: a patch q <= p + reach lies below the end of the
// tile at substep t - 1.
//
// It can't deadlock, however few blocks run at a time. All that the first unfinished task waits for is
// finished, so either the block that has it gets on with it, or the next free block takes it.
//
// Memory order: a block writes its patch, meets at a barrier, then one thread stores the finished count
// with release. A waiting block reads the counts with acquire, and a barrier passes that on to its threads.
#pragma once
#include "gpu.cuh"

#include <cuda/atomic>

struct TaskRun {
    uint32_t *next, *done;             // next task, and for each patch the substeps finished since the counts were cleared
    uint32_t before;                   // substeps of all earlier runs
    int patches, steps, tile;          // most patches; patches per tile
};

DEV uint32_t acquire(uint32_t* p) {
    return cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(*p).load(cuda::memory_order_acquire);
}
DEV void release(uint32_t* p, uint32_t v) {
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(*p).store(v, cuda::memory_order_release);
}

// Two blocks have to fit on a core, which caps the registers. With only one, waiting would cost far more.
constexpr int kTaskThreads = 256, kTaskBlocks = 2;

template <class Body>
__global__ void __launch_bounds__(kTaskThreads, kTaskBlocks) kTasks(TaskRun r, Body body) {
    __shared__ uint32_t next;
    __shared__ int widest, size;
    if (!threadIdx.x) { widest = (int)body.reach(); size = min((int)body.patches(), r.patches); }
    __syncthreads();
    const int reach = widest, patches = size, tiles = (patches + r.tile - 1) / r.tile;
    int j = 0, t = 0;                  // tile and substep of the last task, and the first task there
    uint32_t start = 0;
    for (;;) {
        if (!threadIdx.x) next = atomicAdd(r.next, 1u);
        __syncthreads();
        const uint32_t task = next;
        int lo = 0;
        while (j < tiles) {
            lo = max(0, j * r.tile - t * reach);
            const int hi = j == tiles - 1 ? patches : max(0, (j + 1) * r.tile - t * reach);
            if (task < start + (hi - lo)) break;
            start += hi - lo;
            if (++t == r.steps) { t = 0; ++j; }
        }
        if (j == tiles) return;
        const int patch = lo + (int)(task - start);
        if (t) {
            const int a = max(0, patch - reach), count = min(patches, patch + reach + 1) - a;
            const uint32_t need = r.before + t;
            for (unsigned pause = 64;; pause = min(2 * pause, 1024u)) {
                bool ready = true;
                for (int q = threadIdx.x; q < count; q += blockDim.x) ready &= acquire(r.done + a + q) >= need;
                if (__syncthreads_and(ready)) break;
                __nanosleep(pause);
            }
        }
        body((uint32_t)patch, (uint32_t)t);
        __syncthreads();
        if (!threadIdx.x) release(r.done + patch, r.before + t + 1);
    }
}

struct Tasks {
    Buf<uint32_t> counts;              // the next task, and from kFirst on a count for each patch
    uint32_t before = 0;
    int cores = 0;
    static constexpr uint32_t kFirst = 32;   // keeps the two in different cache lines

    void alloc(uint32_t patches) {
        counts.alloc(kFirst + patches);
        before = UINT32_MAX;           // clears them before the first run
        int device;
        CK(cudaGetDevice(&device));
        CK(cudaDeviceGetAttribute(&cores, cudaDevAttrMultiProcessorCount, device));
    }
    // Every run in the same stream
    template <class Body>
    void run(const Body& body, int steps, int tile, cudaStream_t stream) {
        const bool clear = before > (1u << 31);
        CK(cudaMemsetAsync(counts.p, 0, (clear ? counts.n : 1) * sizeof(uint32_t), stream));
        if (clear) before = 0;
        const TaskRun r{counts.p, counts.p + kFirst, before, int(counts.n - kFirst), steps, tile};
        kTasks<Body><<<cores * kTaskBlocks, kTaskThreads, 0, stream>>>(r, body);
        CK(cudaGetLastError());
        before += steps;
    }
};
