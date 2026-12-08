#include "base/text.hpp"
#include "dmrg/backend/cuda/device.hpp"

#include "base/cuda_check.hpp"
#include "dmrg/support/errors.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace vibemaquis {
namespace {
using cuda_detail::check;
} // namespace

std::size_t cuda_device_count() {
    // Eager module loading precedes CUDA initialization; the productive prefix precedes NCCL.
    static const bool ready = [] {
#ifdef _WIN32
        const int status = _putenv_s("CUDA_MODULE_LOADING", "EAGER");
#else
        const int status = setenv("CUDA_MODULE_LOADING", "EAGER", 1);
#endif
        if (status)
            throw std::runtime_error("cannot set CUDA eager module loading");
        return true;
    }();
    (void)ready;
    int count = 0;
    check(cudaGetDeviceCount(&count), "query CUDA device count");
    return static_cast<std::size_t>(std::max(count, 0));
}

void validate_cuda_devices(std::span<const std::size_t> devices) {
    if (devices.empty())
        throw dmrg_detail::ValidationError("CUDA execution lists no device");
    const auto count = cuda_device_count();
    for (const auto device : devices)
        if (device > static_cast<std::size_t>(std::numeric_limits<int>::max()) || device >= count)
            throw dmrg_detail::ValidationError("CUDA device index is out of range: device " +
                                               vm::base::text(device) + ", " +
                                               vm::base::text(count) + " visible devices");
    for (std::size_t index = 0U; index < devices.size(); ++index) {
        if (std::find(devices.begin(), devices.begin() + static_cast<std::ptrdiff_t>(index),
                      devices[index]) != devices.begin() + static_cast<std::ptrdiff_t>(index))
            throw dmrg_detail::ValidationError("CUDA device list repeats a device: device " +
                                               vm::base::text(devices[index]) + " at position " +
                                               vm::base::text(index));
    }
}

std::vector<std::size_t> resolve_cuda_devices(std::span<const std::size_t> requested) {
    if (!requested.empty()) {
        validate_cuda_devices(requested);
        return {requested.begin(), requested.end()};
    }
    std::vector<std::size_t> devices(cuda_device_count());
    if (devices.empty())
        throw dmrg_detail::ValidationError("CUDA execution has no visible device");
    std::iota(devices.begin(), devices.end(), 0U);
    return devices;
}

} // namespace vibemaquis
