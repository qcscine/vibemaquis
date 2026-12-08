#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace vibemaquis {

[[nodiscard]] std::size_t cuda_device_count();
// A nonempty list of valid ordinals, none repeated (NCCL takes no GPU twice in a communicator).
void validate_cuda_devices(std::span<const std::size_t> devices);
// The requested devices, or every visible device when the request is empty.
[[nodiscard]] std::vector<std::size_t> resolve_cuda_devices(std::span<const std::size_t> requested);

} // namespace vibemaquis
