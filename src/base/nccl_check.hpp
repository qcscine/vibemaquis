#pragma once

#include "base/call_site.hpp"

#include <nccl.h>

#include <source_location>
#include <stdexcept>
#include <string>

namespace vibemaquis {

// Throws for a failed NCCL call: its result's text, NCCL's last detailed error and the call site.
inline void nc(ncclResult_t r, const char* what,
               const std::source_location& where = std::source_location::current()) {
    if (r != ncclSuccess)
        throw std::runtime_error(std::string("NCCL ") + what + ": " + ncclGetErrorString(r) + " (" +
                                 ncclGetLastError(nullptr) + ")" + vm::base::call_site(where));
}

} // namespace vibemaquis
