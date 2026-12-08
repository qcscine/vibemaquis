#pragma once

#include "vibemaquis/dmrg.hpp"

#include <cstddef>
#include <optional>

namespace vm::frontend {

// The context of each multi-root progress event: its sequence number and, for a sequential
// run, the root it belongs to (between that root's root_begin and root_accepted). A state
// average updates every root at once, so its events carry none.
class MultiRootProgressNormalizer {
public:
    explicit MultiRootProgressNormalizer(
        vibemaquis::MultiRootMethod method = vibemaquis::MultiRootMethod::sequential);

    [[nodiscard]] vibemaquis::ProgressContext normalize(const vibemaquis::ProgressEvent& event);

private:
    const bool state_avg_;
    std::size_t sequence_ = 0U;
    std::optional<std::size_t> root_;
};

} // namespace vm::frontend
