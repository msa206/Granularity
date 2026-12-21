#pragma once
#include <cuda_runtime_api.h>
#include <stdexcept>
#include <string>

struct Hardware {
    cudaDeviceProp gpu{};
    size_t available = 0, total = 0;
    int driver = 0;
    std::string problem;

    Hardware() {
        int count = 0;
        auto result = cudaGetDeviceCount(&count);
        if (result == cudaErrorNoDevice || (result == cudaSuccess && !count)) {
            problem = "No NVIDIA GPU found. Enable your NVIDIA graphics card and install its driver.";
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

    static constexpr size_t reserve = 128ull << 20;
    void require(size_t bytes) const {
        if (!problem.empty()) throw std::runtime_error(problem);
        if (bytes + reserve >= available)
            throw std::runtime_error("Too little free GPU memory. Close other apps, use fewer particles or increase the grain radius.");
    }
};
