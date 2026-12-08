#include "frontend/multi_root_progress.hpp"
#include "vibemaquis/dmrg.hpp"
#include "vibemaquis/progress.hpp"

#include <optional>

namespace vm::frontend {

using vibemaquis::ProgressStage;

MultiRootProgressNormalizer::MultiRootProgressNormalizer(vibemaquis::MultiRootMethod method)
    : state_avg_(method == vibemaquis::MultiRootMethod::state_avg) {}

vibemaquis::ProgressContext
MultiRootProgressNormalizer::normalize(const vibemaquis::ProgressEvent& event) {
    const auto stage = vibemaquis::progress_stage(event);
    if (!state_avg_ && stage == ProgressStage::root_begin)
        root_ = vibemaquis::progress_root_index(event);
    const vibemaquis::ProgressContext context{.sequence = sequence_++, .root_index = root_};
    if (stage == ProgressStage::root_accepted)
        root_.reset();
    return context;
}

} // namespace vm::frontend
