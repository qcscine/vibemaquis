#pragma once

#include <source_location>
#include <string>
#include <string_view>

namespace vm::base {

// " at src/<file>:<line>" of a failed library call, so that its error names the call site.
inline std::string call_site(const std::source_location& where) {
    std::string_view file = where.file_name();
    if (const auto src = file.rfind("/src/"); src != std::string_view::npos)
        file.remove_prefix(src + 1U);
    return " at " + std::string(file) + ":" + std::to_string(where.line());
}

} // namespace vm::base
