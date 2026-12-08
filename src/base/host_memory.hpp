#pragma once

#include <cstddef>
#include <cstdio>
#include <string>

namespace vm::base {

// Bytes this process holds resident (Linux /proc or macOS Mach task info); zero when unknown.
[[nodiscard]] std::size_t current_memory();

// `bytes` as "<decimal GB, three decimals> GB" for messages.
[[nodiscard]] inline std::string gb(std::size_t bytes) {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%.3f GB",
                  static_cast<double>(bytes) / 1e9); // numeric-literal: bytes per GB
    return buffer;
}

// "resident <GB> in this process" and, on Linux, "<GB> of <GB> available on the host": what an
// allocation failure reports about host memory.
[[nodiscard]] std::string host_memory();

} // namespace vm::base
