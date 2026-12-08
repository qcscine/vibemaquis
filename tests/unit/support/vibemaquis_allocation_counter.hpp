#pragma once

#include <cstddef>

namespace vibemaquis::test_allocations {

// Counts allocations made by the current thread while enabled. The global
// interposition lives in test_vibemaquis_environment_factor.cpp only.
void begin() noexcept;
[[nodiscard]] std::size_t end() noexcept;

} // namespace vibemaquis::test_allocations
