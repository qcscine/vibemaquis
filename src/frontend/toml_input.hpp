#pragma once

#include "frontend/configuration.hpp"

#include <filesystem>

namespace vm::frontend {

[[nodiscard]] ConfigurationValues parse_toml_configuration(const std::filesystem::path& path);

} // namespace vm::frontend
