#pragma once

#include "frontend/configuration.hpp"

#include <string>
#include <string_view>

namespace vm::frontend {

[[nodiscard]] std::string json_quote(std::string_view value);
[[nodiscard]] std::string
resolved_configuration_to_json(const ResolvedConfiguration& configuration);

} // namespace vm::frontend
