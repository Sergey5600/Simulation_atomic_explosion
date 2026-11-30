#include "core/memory.h"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "core/cuda_check.h"

namespace sim {

namespace {
constexpr std::align_val_t kCpuAlignment{64};

struct Accounting {
    std::mutex mutex;
    std::unordered_map<const void*, std::size_t> sizes[2];  // per device: CPU, CUDA
    MemoryUsage usage[2];
};

Accounting& accounting() {
    static Accounting a;
    return a;
}

int slot(Device dev) { return dev == Device::CPU ? 0 : 1; }

void record_alloc(Device dev, const void* ptr, std::size_t bytes) {
    Accounting& a = accounting();
    std::lock_guard<std::mutex> lock(a.mutex);
    MemoryUsage& u = a.usage[slot(dev)];
    a.sizes[slot(dev)][ptr] = bytes;
    u.live += bytes;
    u.peak = std::max(u.peak, u.live);
}

void record_free(Device dev, const void* ptr) {
    Accounting& a = accounting();
    std::lock_guard<std::mutex> lock(a.mutex);
    auto& sizes = a.sizes[slot(dev)];
    const auto it = sizes.find(ptr);
    if (it == sizes.end()) return;
    a.usage[slot(dev)].live -= it->second;
    sizes.erase(it);
}

}  // namespace

void sample_device_memory() {
#if SIM_HAS_CUDA
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();  // no GPU: nothing to sample
        return;
    }
    Accounting& a = accounting();
    std::lock_guard<std::mutex> lock(a.mutex);
    MemoryUsage& u = a.usage[1];
    const std::size_t used = total_b - free_b;
    if (u.gpu_total == 0) u.gpu_used_first = used;
    u.gpu_total = total_b;
    u.gpu_used_peak = std::max(u.gpu_used_peak, used);
#endif
}

MemoryUsage memory_usage(Device dev) {
    Accounting& a = accounting();
    std::lock_guard<std::mutex> lock(a.mutex);
    return a.usage[slot(dev)];
}

void* device_malloc(Device dev, std::size_t bytes) {
    if (bytes == 0) return nullptr;
    if (dev == Device::CPU) {
        void* ptr = ::operator new(bytes, kCpuAlignment);
        record_alloc(dev, ptr, bytes);
        return ptr;
    }
#if SIM_HAS_CUDA
    sample_device_memory();  // the first call sets the baseline before anything is allocated
    void* ptr = nullptr;
    const cudaError_t err = cudaMalloc(&ptr, bytes);
    if (err != cudaSuccess) {
        cudaGetLastError();
        const MemoryUsage u = memory_usage(dev);
        throw std::runtime_error("cudaMalloc failed for " + std::to_string(bytes / (1024 * 1024)) +
                                 " MiB: " + cudaGetErrorString(err) + " (" + std::to_string(u.live / (1024 * 1024)) +
                                 " MiB already allocated by the simulation)");
    }
    record_alloc(dev, ptr, bytes);
    sample_device_memory();
    return ptr;
#else
    throw std::runtime_error("CUDA backend is not compiled in");
#endif
}

void device_free(Device dev, void* ptr) noexcept {
    if (!ptr) return;
    record_free(dev, ptr);
    if (dev == Device::CPU) {
        ::operator delete(ptr, kCpuAlignment);
        return;
    }
#if SIM_HAS_CUDA
    cudaFree(ptr);
#endif
}

void device_copy(void* dst, Device dst_dev, const void* src, Device src_dev, std::size_t bytes) {
    if (bytes == 0) return;
    if (dst_dev == Device::CPU && src_dev == Device::CPU) {
        std::memcpy(dst, src, bytes);
        return;
    }
#if SIM_HAS_CUDA
    cudaMemcpyKind kind = cudaMemcpyDeviceToDevice;
    if (dst_dev == Device::CPU) kind = cudaMemcpyDeviceToHost;
    else if (src_dev == Device::CPU) kind = cudaMemcpyHostToDevice;
    detail::check_cuda(cudaMemcpy(dst, src, bytes, kind), "cudaMemcpy");
#else
    throw std::runtime_error("CUDA backend is not compiled in");
#endif
}

void device_memset_zero(Device dev, void* ptr, std::size_t bytes) {
    if (bytes == 0) return;
    if (dev == Device::CPU) {
        std::memset(ptr, 0, bytes);
        return;
    }
#if SIM_HAS_CUDA
    detail::check_cuda(cudaMemset(ptr, 0, bytes), "cudaMemset");
#else
    throw std::runtime_error("CUDA backend is not compiled in");
#endif
}

}  // namespace sim
