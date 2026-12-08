#pragma once

#include "vibemaquis/dmrg.hpp"

#include <nanobind/nanobind.h>

#include <string_view>

void register_dmrg_bindings(nanobind::module_& module);
void register_measurement_bindings(nanobind::module_& module);
void register_dmrg_options_bindings(nanobind::module_& module);

// None (the default Execution) or an Execution.
[[nodiscard]] vibemaquis::Execution execution_value(const nanobind::handle& execution);

// The solver controls of direct-run DMRGOpts (not a resolved TOML configuration), for
// `caller`'s own input source.
[[nodiscard]] vibemaquis::DMRGOpts direct_dmrg_opts(const nanobind::handle& opts,
                                                    std::string_view caller);
