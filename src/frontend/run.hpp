#pragma once

#include "dmrg/api/application.hpp"
#include "frontend/configuration.hpp"
#include "frontend/output.hpp"

#include <functional>
#include <iosfwd>
#include <string>
#include <string_view>

namespace vm::frontend {

[[nodiscard]] vibemaquis::DMRGResult
execute_configuration(ResolvedConfiguration& configuration, std::ostream& human_progress,
                      const std::function<void(std::string_view)>& json_progress_callback = {},
                      std::string* serialized_result = nullptr);

} // namespace vm::frontend
