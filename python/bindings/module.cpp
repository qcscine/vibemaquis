#include "bindings.hpp"
#include "direct_integral_bridge.hpp"
#include "frontend/configuration.hpp"
#include "pyerrors.h"
#include "vibemaquis/version.hpp"

#include <nanobind/nanobind.h>

namespace nb = nanobind;

NB_MODULE(_core, module) {
    module.doc() = "Compiled implementation module for vibemaquis";
    module.attr("__version__") = nb::str(vibemaquis::version.data(), vibemaquis::version.size());

    const auto configuration_error = nb::exception<vm::frontend::ConfigurationError>(
        module, "ConfigurationError", PyExc_ValueError);
    configuration_error.attr("__doc__") =
        "Invalid frontend configuration, source contents, or option combination.";
    const auto frontend_io_error =
        nb::exception<vm::frontend::FrontendIoError>(module, "FrontendIOError", PyExc_OSError);
    frontend_io_error.attr("__doc__") =
        "Filesystem failure while reading, writing, or resolving frontend paths.";
    register_dmrg_bindings(module);
    register_measurement_bindings(module);
    register_direct_integral_bridge(module);
    register_dmrg_options_bindings(module);
}
