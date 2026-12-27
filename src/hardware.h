#pragma once
#include "gpu_api.h"
#include <stdexcept>
#include <string>
#ifdef SAND_AMD
#include <algorithm>
#include <cstdio>
#include <utility>
#include <vector>
#endif

struct Hardware {
    cudaDeviceProp gpu{};
    size_t available = 0, total = 0;
    int driver = 0;
    std::string problem;

#ifdef SAND_AMD
    // A processor with graphics counts as a GPU too, so this takes the fastest one. The build has code for these chips
    static bool supported(const cudaDeviceProp& p) {
        int chip = 0;
        if (sscanf(p.gcnArchName, "gfx%x", &chip) != 1) return false;
        const int family = chip >> 4;      // RX 5000, 6000, 7000, newer processors with graphics, RX 9000
        return family == 0x101 || family == 0x103 || family == 0x110 || family == 0x115 || family == 0x120;
    }
    Hardware() {
        int count = 0;
        const auto result = cudaGetDeviceCount(&count);
        if (result == hipErrorSharedObjectInitFailed) {      // see amd_runtime.cpp
            problem = "The AMD driver is missing or too old. Install the latest AMD Software: Adrenalin Edition and restart Windows. "
                      "If you have an NVIDIA graphics card, download the NVIDIA version of Granularity.";
            return;
        }
        if (result == cudaErrorNoDevice || (result == cudaSuccess && !count)) {
            problem = "No AMD GPU found. Enable your AMD graphics card and install its driver. "
                      "If you have an NVIDIA graphics card, download the NVIDIA version of Granularity.";
            return;
        }
        if (result != cudaSuccess || cudaDriverGetVersion(&driver) != cudaSuccess) {
            problem = "Cannot start the AMD driver. Install the latest AMD graphics driver and restart Windows.";
            return;
        }
        std::vector<std::pair<double, int>> found;
        for (int i = 0; i < count; ++i) {
            if (cudaGetDeviceProperties(&gpu, i) != cudaSuccess) continue;
            if (supported(gpu)) found.push_back({double(gpu.multiProcessorCount) * std::max(gpu.clockRate, 1) * (gpu.integrated ? 1e-3 : 1), i});
            else problem = std::string("This version of Granularity can't use ") + gpu.name + " (" + gpu.gcnArchName + "). It needs a Radeon RX 5000 or newer.";
        }
        std::sort(found.rbegin(), found.rend());
        for (auto& [speed, i] : found) {
            if (cudaGetDeviceProperties(&gpu, i) == cudaSuccess && cudaSetDevice(i) == cudaSuccess && cudaMemGetInfo(&available, &total) == cudaSuccess) {
                problem.clear();
                return;
            }
            problem = "Cannot access AMD graphics memory. Close other GPU apps and update the driver.";
        }
        if (problem.empty()) problem = "Cannot identify the AMD GPU. Update the graphics driver and restart.";
    }
#else
    Hardware() {
        int count = 0;
        auto result = cudaGetDeviceCount(&count);
        if (result == cudaErrorNoDevice || (result == cudaSuccess && !count)) {
            problem = "No NVIDIA GPU found. Enable your NVIDIA graphics card and install its driver. "
                      "If you have an AMD graphics card, download the AMD version of Granularity.";
            return;
        }
        if (result != cudaSuccess || cudaDriverGetVersion(&driver) != cudaSuccess) {
            problem = "Cannot start the NVIDIA driver. Install the latest NVIDIA graphics driver and restart Windows.";
            return;
        }
        for (int i = 0; i < count; ++i) {
            if (cudaGetDeviceProperties(&gpu, i) != cudaSuccess) continue;
            if (gpu.major * 10 + gpu.minor < 75) {
                problem = "This GPU is too old. Use an NVIDIA GPU with compute capability 7.5 or newer.";
                continue;
            }
            if (cudaSetDevice(i) == cudaSuccess && cudaMemGetInfo(&available, &total) == cudaSuccess) {
                problem.clear();
                return;
            }
            problem = "Cannot access NVIDIA graphics memory. Close other GPU apps and update the driver.";
        }
        if (problem.empty()) problem = "Cannot identify the NVIDIA GPU. Update the graphics driver and restart.";
    }
#endif

    static constexpr size_t reserve = 128ull << 20;
    void require(size_t bytes) const {
        if (!problem.empty()) throw std::runtime_error(problem);
        if (bytes + reserve >= available)
            throw std::runtime_error("Too little free GPU memory. Close other apps, use fewer particles or increase the grain radius.");
    }
};
