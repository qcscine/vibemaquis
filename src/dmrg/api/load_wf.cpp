#include "base/text.hpp"
#include "dmrg/api/operation_timing.hpp"
#include "vibemaquis/dmrg.hpp"

#include "dmrg/tensor/wf_state.hpp"
#include "io/checkpoint.hpp"

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace vibemaquis {

WF load_wf(std::string_view path, std::optional<std::size_t> root) {
    dmrg_detail::OperationScope operation(OperationPhase::checkpoint_load_validate);
    if (path.empty() || path.find('\0') != std::string_view::npos)
        throw std::invalid_argument(
            std::string("checkpoint path is invalid: ") +
            (path.empty() ? "empty path"
                          : "contains a NUL byte at offset " + vm::base::text(path.find('\0'))));
    return detail::WFAccess::make(
        dmrg_detail::read_wavefunction_checkpoint(std::string(path), root));
}

} // namespace vibemaquis
