// The GPU runtime this is built for. Granularity is written for CUDA. The AMD build defines SAND_AMD and
// compiles the same source with HIP, which has the same calls under another prefix. This gives them the names
// used here, so that the build for NVIDIA GPUs sees nothing but CUDA's own header.
#pragma once
#ifndef SAND_AMD

#include <cuda_runtime_api.h>
#define GPU_VENDOR "NVIDIA"
#define GPU_RUNTIME "CUDA"

#else

#ifndef __HIP_PLATFORM_AMD__               // only AMD's own compiler defines it
#define __HIP_PLATFORM_AMD__
#endif
#include <hip/hip_runtime_api.h>
#define GPU_VENDOR "AMD"
#define GPU_RUNTIME "HIP"

using cudaError_t = hipError_t;
using cudaStream_t = hipStream_t;
using cudaEvent_t = hipEvent_t;
using cudaDeviceProp = hipDeviceProp_t;
using cudaMemcpyKind = hipMemcpyKind;
using cudaExternalMemory_t = hipExternalMemory_t;
using cudaExternalMemoryHandleDesc = hipExternalMemoryHandleDesc;
using cudaExternalMemoryBufferDesc = hipExternalMemoryBufferDesc;

constexpr hipError_t cudaSuccess = hipSuccess, cudaErrorMemoryAllocation = hipErrorOutOfMemory, cudaErrorNoDevice = hipErrorNoDevice,
                     cudaErrorNoKernelImageForDevice = hipErrorNoBinaryForGpu, cudaErrorUnsupportedPtxVersion = hipErrorInvalidKernelFile;
constexpr hipMemcpyKind cudaMemcpyHostToDevice = hipMemcpyHostToDevice, cudaMemcpyDeviceToHost = hipMemcpyDeviceToHost,
                        cudaMemcpyDeviceToDevice = hipMemcpyDeviceToDevice;
constexpr unsigned cudaEventBlockingSync = hipEventBlockingSync, cudaEventDisableTiming = hipEventDisableTiming;
constexpr unsigned cudaHostAllocDefault = hipHostMallocDefault;
// Otherwise the GPU doesn't cache what it reads from there. The CPU only looks at it once the GPU is done
constexpr unsigned cudaHostAllocMapped = hipHostMallocNonCoherent;
constexpr hipDeviceAttribute_t cudaDevAttrMultiProcessorCount = hipDeviceAttributeMultiprocessorCount;
constexpr hipExternalMemoryHandleType cudaExternalMemoryHandleTypeOpaqueWin32 = hipExternalMemoryHandleTypeOpaqueWin32;
constexpr unsigned cudaExternalMemoryDedicated = hipExternalMemoryDedicated;

#define cudaGetErrorString hipGetErrorString
#define cudaGetLastError hipGetLastError
#define cudaDriverGetVersion hipDriverGetVersion
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaGetDevice hipGetDevice
#define cudaSetDevice hipSetDevice
#define cudaMemGetInfo hipMemGetInfo
#define cudaFree hipFree
#define cudaFreeHost hipHostFree
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaStreamCreate hipStreamCreate
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamQuery hipStreamQuery
#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDestroy hipEventDestroy
#define cudaEventRecord hipEventRecord
#define cudaEventQuery hipEventQuery
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaImportExternalMemory hipImportExternalMemory
#define cudaExternalMemoryGetMappedBuffer hipExternalMemoryGetMappedBuffer
#define cudaDestroyExternalMemory hipDestroyExternalMemory

// CUDA takes a pointer to any pointer here
template <class T>
hipError_t cudaMalloc(T** p, size_t bytes) { return hipMalloc(reinterpret_cast<void**>(p), bytes); }
template <class T>
hipError_t cudaMallocHost(T** p, size_t bytes) { return hipHostMalloc(reinterpret_cast<void**>(p), bytes, hipHostMallocDefault); }
template <class T>
hipError_t cudaHostAlloc(T** p, size_t bytes, unsigned flags) { return hipHostMalloc(reinterpret_cast<void**>(p), bytes, flags); }
template <class T>
hipError_t cudaHostGetDevicePointer(T** p, T* host, unsigned flags) { return hipHostGetDevicePointer(reinterpret_cast<void**>(p), host, flags); }

#endif
