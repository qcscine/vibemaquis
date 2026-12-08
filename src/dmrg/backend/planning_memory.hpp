#pragma once

#include "dmrg/plan/execution.hpp"

namespace dry_memory {
// Explicit arena allocation floor; pool reservation and library scratch are separate.
inline std::size_t doubles(vibemaquis::plan::Word elements) {
    return std::max<vibemaquis::plan::Word>(elements, 1) * sizeof(double);
}
} // namespace dry_memory
