#include "binding_helpers.hpp"
#include "bindings.hpp"
#include "dmrg/api/application.hpp"
#include "dmrg/api/operation_timing.hpp"
#include "frontend/configuration.hpp"
#include "frontend/frontend_schema.hpp"
#include "frontend/run.hpp"
#include "frontend/toml_input.hpp"
#include "vibemaquis/dmrg.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <ostream>
#include <streambuf>
#include <string>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace binding_detail;
using vm::frontend::ConfigurationOverride;
using vm::frontend::ResolvedConfiguration;

namespace {

struct PythonDMRGOpts {
    explicit PythonDMRGOpts(vibemaquis::DMRGOpts value) : opts(std::move(value)) {}
    explicit PythonDMRGOpts(std::shared_ptr<ResolvedConfiguration> value)
        : opts(value->opts), resolved(std::move(value)) {}

    vibemaquis::DMRGOpts opts;
    std::shared_ptr<ResolvedConfiguration> resolved;
};

std::size_t exact_size(const nb::handle& value, std::string_view name) {
    const auto integer = integer_object(value, name);
    const auto result = PyLong_AsSize_t(integer.ptr());
    if (PyErr_Occurred()) {
        PyErr_Clear();
        throw value_error(std::string(name) + " must be nonnegative and fit size_t");
    }
    return result;
}

std::vector<std::size_t> size_sequence(const nb::handle& value, std::string_view name,
                                       bool allow_empty) {
    if (PyUnicode_Check(value.ptr()) || PyBytes_Check(value.ptr()))
        throw type_error(std::string(name) + " must be a non-string iterable of integers");
    auto* raw_iterator = PyObject_GetIter(value.ptr());
    if (raw_iterator == nullptr) {
        PyErr_Clear();
        throw type_error(std::string(name) + " must be an iterable of integers");
    }
    auto iterator = nb::steal<nb::object>(raw_iterator);
    std::vector<std::size_t> result;
    while (auto* raw_item = PyIter_Next(iterator.ptr())) {
        auto item = nb::steal<nb::object>(raw_item);
        result.push_back(exact_size(item, name));
    }
    if (PyErr_Occurred())
        throw nb::python_error();
    if (!allow_empty && result.empty())
        throw value_error(std::string(name) + " must not be empty");
    return result;
}

std::vector<double> real_sequence(const nb::handle& value, std::string_view name) {
    if (value.is_none())
        return {};
    if (PyUnicode_Check(value.ptr()) || PyBytes_Check(value.ptr()))
        throw type_error(std::string(name) + " must be a non-string iterable of real numbers");
    auto* raw_iterator = PyObject_GetIter(value.ptr());
    if (raw_iterator == nullptr) {
        PyErr_Clear();
        throw type_error(std::string(name) + " must be an iterable of real numbers");
    }
    auto iterator = nb::steal<nb::object>(raw_iterator);
    std::vector<double> result;
    while (auto* raw_item = PyIter_Next(iterator.ptr())) {
        auto item = nb::steal<nb::object>(raw_item);
        result.push_back(finite_real(item, name));
    }
    if (PyErr_Occurred())
        throw nb::python_error();
    return result;
}

std::optional<std::filesystem::path> optional_path(const nb::handle& value) {
    if (value.is_none())
        return std::nullopt;
    return std::filesystem::path(filesystem_path_text(nb::borrow<nb::object>(value)));
}

vibemaquis::Su2Sector sector_value(const nb::handle& value) {
    if (value.is_none())
        return vibemaquis::Su2Sector{}; // the spin |MS2|, the irrep 1
    if (nb::isinstance<vibemaquis::Su2Sector>(value))
        return nb::cast<vibemaquis::Su2Sector>(value);
    throw type_error("sector must be SU2Sector");
}

// The enum, or its TOML spelling.
vibemaquis::Backend backend_value(const nb::handle& value) {
    if (nb::isinstance<vibemaquis::Backend>(value))
        return nb::cast<vibemaquis::Backend>(value);
    if (PyUnicode_Check(value.ptr())) {
        const auto name = nb::cast<std::string>(value);
        if (name == "cpu")
            return vibemaquis::Backend::CPU;
        if (name == "cuda")
            return vibemaquis::Backend::CUDA;
        throw value_error("backend must be \"cpu\" or \"cuda\"");
    }
    throw type_error("backend must be Backend or \"cpu\"/\"cuda\"");
}

// Integer MB or a size string such as "32GB".
std::size_t memory_value(const nb::handle& value) {
    if (nb::isinstance<nb::str>(value)) {
        const auto megabytes = vm::frontend::memory_megabytes(nb::cast<std::string>(value));
        if (!megabytes)
            throw value_error("max_memory must be MB or a size such as \"32GB\"");
        return std::size_t(*megabytes);
    }
    return exact_size(value, "max_memory");
}

// None (off), "auto", or a sequence of bond dims.
vibemaquis::Extrapolate extrapolate_value(const nb::object& value) {
    vibemaquis::Extrapolate extrapolate;
    if (value.is_none())
        return extrapolate;
    if (PyUnicode_Check(value.ptr())) {
        if (nb::cast<std::string>(value) != "auto")
            throw value_error("extrapolate must be None, \"auto\" or a sequence of bond dims");
        extrapolate.automatic = true;
        return extrapolate;
    }
    extrapolate.bond_dims = size_sequence(value, "extrapolate", false);
    return extrapolate;
}

// The enum, or its TOML spelling.
vibemaquis::MultiRootMethod method_value(const nb::handle& value) {
    if (nb::isinstance<vibemaquis::MultiRootMethod>(value))
        return nb::cast<vibemaquis::MultiRootMethod>(value);
    if (PyUnicode_Check(value.ptr())) {
        const auto name = nb::cast<std::string>(value);
        if (name == "state_avg")
            return vibemaquis::MultiRootMethod::state_avg;
        if (name == "sequential")
            return vibemaquis::MultiRootMethod::sequential;
        throw value_error("excited_method must be \"state_avg\" or \"sequential\"");
    }
    throw type_error("excited_method must be MultiRootMethod or \"state_avg\"/\"sequential\"");
}

ConfigurationOverride override_value(const nb::handle& value, std::string_view key) {
    if (PyBool_Check(value.ptr()))
        return value.ptr() == Py_True;
    if (PyLong_Check(value.ptr())) {
        try {
            return nb::cast<std::int64_t>(value);
        } catch (const nb::cast_error&) {
            throw vm::frontend::ConfigurationError("override " + std::string(key) +
                                                   " integer is out of range");
        }
    }
    if (PyFloat_Check(value.ptr()))
        return nb::cast<double>(value);
    if (PyUnicode_Check(value.ptr()))
        return nb::cast<std::string>(value);
    if (PyList_Check(value.ptr()) || PyTuple_Check(value.ptr())) {
        // The schema says what each array holds (an unknown key is rejected when applied).
        const auto* descriptor = vm::frontend::schema::find_descriptor(key);
        const auto category = descriptor != nullptr
                                  ? descriptor->category
                                  : vm::frontend::schema::ValueCategory::integer_array;
        if (category == vm::frontend::schema::ValueCategory::float_array) {
            std::vector<double> result;
            for (const auto& item : nb::borrow<nb::iterable>(value)) {
                if (PyBool_Check(item.ptr()) ||
                    (!PyLong_Check(item.ptr()) && !PyFloat_Check(item.ptr())))
                    throw vm::frontend::ConfigurationError("override " + std::string(key) +
                                                           " must contain only numbers");
                result.push_back(nb::cast<double>(item));
            }
            return result;
        }
        if (category == vm::frontend::schema::ValueCategory::integer_pairs) {
            vm::frontend::IntegerPairs result;
            const vm::frontend::ConfigurationError not_pairs(
                "override " + std::string(key) + " must contain only [integer, integer] pairs");
            for (const auto& item : nb::borrow<nb::iterable>(value)) {
                if ((!PyList_Check(item.ptr()) && !PyTuple_Check(item.ptr())) ||
                    PySequence_Size(item.ptr()) != 2)
                    throw not_pairs;
                std::array<std::int64_t, 2> pair{};
                for (std::size_t i = 0; i < 2U; ++i) {
                    const auto root = nb::borrow<nb::sequence>(item)[i];
                    if (PyBool_Check(root.ptr()) || !PyLong_Check(root.ptr()))
                        throw not_pairs;
                    try {
                        pair[i] = nb::cast<std::int64_t>(root);
                    } catch (const nb::cast_error&) {
                        throw not_pairs;
                    }
                }
                result.push_back(pair);
            }
            return result;
        }
        std::vector<std::int64_t> result;
        for (const auto& item : nb::borrow<nb::iterable>(value)) {
            if (PyBool_Check(item.ptr()) || !PyLong_Check(item.ptr()))
                throw vm::frontend::ConfigurationError("override " + std::string(key) +
                                                       " must contain only integers");
            try {
                result.push_back(nb::cast<std::int64_t>(item));
            } catch (const nb::cast_error&) {
                throw vm::frontend::ConfigurationError("override " + std::string(key) +
                                                       " integer is out of range");
            }
        }
        return result;
    }
    throw vm::frontend::ConfigurationError("override " + std::string(key) +
                                           " has an unsupported value type");
}

template <typename Function>
decltype(auto) invoke_without_gil(Function&& function) {
    nb::gil_scoped_release release;
    return std::invoke(std::forward<Function>(function));
}

std::shared_ptr<PythonDMRGOpts> opts_from_toml(const nb::object& path,
                                               const nb::object& overrides) {
    vibemaquis::dmrg_detail::OperationScope operation(vibemaquis::OperationPhase::input);
    const auto path_text = filesystem_path_text(path);
    auto values =
        invoke_without_gil([&] { return vm::frontend::parse_toml_configuration(path_text); });
    if (!overrides.is_none()) {
        const auto mapping = nb::module_::import_("collections.abc").attr("Mapping");
        if (!nb::isinstance(overrides, mapping))
            throw vm::frontend::ConfigurationError("overrides must be a mapping or None");
        const auto dictionary = nb::steal<nb::dict>(PyObject_CallFunctionObjArgs(
            reinterpret_cast<PyObject*>(&PyDict_Type), overrides.ptr(), nullptr));
        if (!dictionary.is_valid())
            throw nb::python_error();
        for (const auto& [key_object, value] : dictionary) {
            if (!PyUnicode_Check(key_object.ptr()))
                throw vm::frontend::ConfigurationError("override keys must be strings");
            const auto key = nb::cast<std::string>(key_object);
            vm::frontend::apply_configuration_value(values, key, override_value(value, key));
        }
    }
    auto resolved = invoke_without_gil([&] {
        return vm::frontend::resolve_configuration(std::filesystem::path(path_text), values);
    });
    return std::make_shared<PythonDMRGOpts>(
        std::make_shared<ResolvedConfiguration>(std::move(resolved)));
}

class NullBuffer : public std::streambuf {
protected:
    int overflow(int character) override { return traits_type::not_eof(character); }
    std::streamsize xsputn(const char*, std::streamsize count) override { return count; }
};

std::function<void(std::string_view)> python_progress(const nb::object& progress,
                                                      nb::object& callback_error) {
    if (progress.is_none())
        return {};
    if (!PyCallable_Check(progress.ptr()))
        throw nb::type_error("progress must be callable or None");
    return [&](std::string_view event) {
        nb::gil_scoped_acquire acquire;
        try {
            progress(nb::str(event.data(), event.size()));
        } catch (nb::python_error& error) {
            callback_error = nb::borrow(error.value());
            throw std::runtime_error("Python progress callback failed");
        }
    };
}

nb::tuple run_python(const nb::object& source, const nb::object& opts, const nb::object& progress) {
    vibemaquis::dmrg_detail::OperationScope operation(vibemaquis::OperationPhase::input);
    nb::object callback_error = nb::none();
    const auto callback = python_progress(progress, callback_error);
    vibemaquis::DMRGResult result;
    if (nb::isinstance<PythonDMRGOpts>(source)) {
        if (!opts.is_none())
            throw nb::type_error("opts must be omitted when source is DMRGOpts.from_toml(...)");
        auto wrapped = nb::cast<std::shared_ptr<PythonDMRGOpts>>(source);
        if (!wrapped->resolved)
            throw nb::type_error("direct DMRGOpts requires an FCIDUMP source");
        auto resolved = *wrapped->resolved;
        NullBuffer null_buffer;
        std::ostream human_progress(&null_buffer);
        {
            nb::gil_scoped_release release;
            result = vm::frontend::execute_configuration(resolved, human_progress, callback);
        }
    } else {
        if (!nb::isinstance<PythonDMRGOpts>(opts))
            throw nb::type_error("opts must be DMRGOpts for a direct source");
        auto wrapped = nb::cast<std::shared_ptr<PythonDMRGOpts>>(opts);
        if (wrapped->resolved)
            throw nb::type_error("DMRGOpts.from_toml(...) cannot be combined with a source");
        auto opts = wrapped->opts;
        opts.source = vibemaquis::FcidumpPath{filesystem_path_text(source)};
        if (callback) {
            opts.progress_callback = [&](const vibemaquis::ProgressEvent& event) {
                callback(vibemaquis::progress_event_to_json(event));
            };
        }
        {
            nb::gil_scoped_release release;
            result = vibemaquis::run(opts);
        }
    }
    result.operation = operation.snapshot();
    return nb::make_tuple(std::move(result), callback_error);
}

} // namespace

vibemaquis::DMRGOpts direct_dmrg_opts(const nb::handle& opts, std::string_view caller) {
    if (!nb::isinstance<PythonDMRGOpts>(opts))
        throw type_error("opts must be DMRGOpts for " + std::string(caller));
    const auto& wrapped = nb::cast<const PythonDMRGOpts&>(opts);
    if (wrapped.resolved)
        throw type_error("DMRGOpts.from_toml(...) cannot be used for " + std::string(caller));
    return wrapped.opts;
}

vibemaquis::Execution execution_value(const nb::handle& execution) {
    if (execution.is_none())
        return {};
    if (nb::isinstance<vibemaquis::Execution>(execution))
        return nb::cast<vibemaquis::Execution>(execution);
    throw type_error("execution must be Execution");
}

void register_dmrg_options_bindings(nb::module_& module) {
    const vibemaquis::DMRGOpts defaults;
    const vibemaquis::Execution execution_defaults;
    auto execution = nb::class_<vibemaquis::Execution>(
        module, "Execution",
        "Where a run or a measurement executes: the settings of TOML's [dmrg.execution].");
    execution.def(
        "__init__",
        [](vibemaquis::Execution* self, const nb::object& backend, const nb::object& gpu_devices,
           const nb::object& cpu_threads, const nb::object& max_memory,
           const nb::object& scratch_dir) {
            new (self) vibemaquis::Execution{
                .backend = backend_value(backend),
                .gpu_devices = gpu_devices.is_none()
                                   ? std::vector<std::size_t>{}
                                   : size_sequence(gpu_devices, "gpu_devices", true),
                .cpu_threads = exact_size(cpu_threads, "cpu_threads"),
                .max_memory = memory_value(max_memory),
                .scratch_dir =
                    scratch_dir.is_none() ? std::string{} : filesystem_path_text(scratch_dir)};
        },
        nb::kw_only(), nb::arg("backend") = execution_defaults.backend,
        nb::arg("gpu_devices") = nb::none(),
        nb::arg("cpu_threads") = execution_defaults.cpu_threads,
        nb::arg("max_memory") = execution_defaults.max_memory, nb::arg("scratch_dir") = nb::none());
    execution.def_prop_ro(
        "backend", [](const vibemaquis::Execution& value) { return value.backend; },
        "CPU execution or source-built CUDA execution.");
    execution.def_prop_ro(
        "gpu_devices",
        [](const vibemaquis::Execution& value) { return tuple_copy(value.gpu_devices); },
        "CUDA device indices, each at most once; empty selects every visible device. Ignored "
        "for CPU execution.");
    execution.def_prop_ro(
        "cpu_threads", [](const vibemaquis::Execution& value) { return value.cpu_threads; },
        "Total host lanes; zero selects platform-detected automatic concurrency.");
    execution.def_prop_ro(
        "max_memory", [](const vibemaquis::Execution& value) { return value.max_memory; },
        "Host-memory budget per process in MB (1000000 bytes); the constructor also takes a "
        "unit-suffixed string such as \"32GB\" or \"512M\" (binary K, M, G, T).");
    execution.def_prop_ro(
        "scratch_dir",
        [](const vibemaquis::Execution& value) -> nb::object {
            if (value.scratch_dir.empty())
                return nb::none();
            return nb::str(value.scratch_dir.c_str());
        },
        "Directory for stored boundaries beyond max_memory; None: nothing is written to disk and "
        "a run that needs more memory stops with an error.");
    nb::class_<vibemaquis::CheckpointStart>(
        module, "CheckpointStart",
        "Optional checkpoint initialization with a configured fresh fallback.")
        .def(
            "__init__",
            [](vibemaquis::CheckpointStart* self, const nb::object& path,
               const nb::object& max_sweeps, const nb::object& energy_tol,
               const std::string& fallback_reason) {
                vibemaquis::CheckpointStart value;
                const auto source = optional_path(path);
                if (!source)
                    throw type_error("checkpoint_start.path must be a path");
                value.path = source->string();
                if (!max_sweeps.is_none())
                    value.max_sweeps = exact_size(max_sweeps, "checkpoint_start.max_sweeps");
                if (!energy_tol.is_none())
                    value.energy_tol = finite_real(energy_tol, "checkpoint_start.energy_tol");
                value.fallback_reason = fallback_reason;
                new (self) vibemaquis::CheckpointStart(std::move(value));
            },
            nb::arg("path"), nb::kw_only(), nb::arg("max_sweeps") = nb::none(),
            nb::arg("energy_tol") = nb::none(), nb::arg("fallback_reason") = "")
        .def_ro("path", &vibemaquis::CheckpointStart::path, "Checkpoint input path.")
        .def_ro("max_sweeps", &vibemaquis::CheckpointStart::max_sweeps,
                "Accepted checkpoint short-schedule cap; None uses the full schedule.")
        .def_ro("energy_tol", &vibemaquis::CheckpointStart::energy_tol,
                "Short-schedule energy tolerance; None keeps the run value.")
        .def_ro("fallback_reason", &vibemaquis::CheckpointStart::fallback_reason,
                "Caller-known incompatibility; nonempty skips the checkpoint.");
    auto opts = nb::class_<PythonDMRGOpts>(
        module, "DMRGOpts", "Immutable options for a direct run or resolved TOML configuration.");
    opts.def(
        "__init__",
        [](PythonDMRGOpts* self, const nb::object& sector, const nb::object& orbital_order,
           const nb::object& fiedler_bond_dim, const std::string& init_method,
           const nb::object& init_occ, const nb::object& init_ci_deas_excitation_level,
           const nb::object& init_chkp, const nb::object& init_chkp_root,
           const nb::object& checkpoint_start, const nb::object& max_bond_dims,
           const nb::object& min_bond_dims, const nb::object& warmup_roots,
           const nb::object& warmup_sweeps, const nb::object& warmup_bond_dim,
           const nb::object& max_sweeps, const nb::object& energy_tol,
           const nb::object& discarded_weight_cutoff, const nb::object& davidson_max_iterations,
           const nb::object& davidson_tol, const nb::object& noise,
           const nb::object& stability_check, const nb::object& execution, const nb::object& nroots,
           const nb::object& excited_method, const nb::object& weights, const nb::object& restart,
           const nb::object& chkp, const nb::object& extrapolate) {
            vibemaquis::DMRGOpts options{vibemaquis::FcidumpPath{""}, sector_value(sector)};
            if (!checkpoint_start.is_none()) {
                if (!nb::isinstance<vibemaquis::CheckpointStart>(checkpoint_start))
                    throw type_error("checkpoint_start must be CheckpointStart or None");
                options.checkpoint_start = nb::cast<vibemaquis::CheckpointStart>(checkpoint_start);
            }
            if (!init_ci_deas_excitation_level.is_none()) {
                if (init_method != "ci_deas")
                    throw value_error("init_ci_deas_excitation_level requires init_method=ci_deas");
                const auto ci_level =
                    exact_size(init_ci_deas_excitation_level, "init_ci_deas_excitation_level");
                if (ci_level > static_cast<std::size_t>(std::numeric_limits<int>::max()))
                    throw value_error("init_ci_deas_excitation_level exceeds the int range");
                options.init_ci_deas_excitation_level = static_cast<int>(ci_level);
            }
            // "fiedler", as in TOML: a pre-run chooses the order.
            if (PyUnicode_Check(orbital_order.ptr())) {
                if (nb::cast<std::string>(orbital_order) != "fiedler")
                    throw value_error("orbital_order must be a permutation or \"fiedler\"");
                options.fiedler_order = true;
                options.fiedler_bond_dim =
                    fiedler_bond_dim.is_none()
                        ? std::size_t(vm::frontend::schema::static_default<std::int64_t>(
                              vm::frontend::schema::FieldId::system_fiedler_bond_dim))
                        : exact_size(fiedler_bond_dim, "fiedler_bond_dim");
            } else if (!fiedler_bond_dim.is_none()) {
                if (init_method != "ci_deas")
                    throw value_error("fiedler_bond_dim requires Fiedler ordering or CI-DEAS");
                options.fiedler_bond_dim = exact_size(fiedler_bond_dim, "fiedler_bond_dim");
                if (!orbital_order.is_none()) // CI-DEAS keeps the given (or input) order
                    options.orbital_order = size_sequence(orbital_order, "orbital_order", true);
            } else if (!orbital_order.is_none()) {
                options.orbital_order = size_sequence(orbital_order, "orbital_order", true);
            }
            if (init_method == "random")
                options.init_method = vibemaquis::InitMethod::random;
            else if (init_method == "occ")
                options.init_method = vibemaquis::InitMethod::occ;
            else if (init_method == "ci_deas")
                options.init_method = vibemaquis::InitMethod::ci_deas;
            else if (init_method == "chkp")
                options.init_method = vibemaquis::InitMethod::chkp;
            else
                throw value_error("init_method must be random, occ, ci_deas or chkp");
            if ((!init_chkp.is_none() || !init_chkp_root.is_none()) && init_method != "chkp")
                throw value_error("init_chkp and init_chkp_root require init_method=chkp");
            if (auto path = optional_path(init_chkp))
                options.init_chkp = path->string();
            if (!init_chkp_root.is_none())
                options.init_chkp_root = exact_size(init_chkp_root, "init_chkp_root");
            if (options.init_method == vibemaquis::InitMethod::occ) {
                if (init_occ.is_none())
                    throw value_error("init_occ is required with init_method=occ");
                options.init_occ = real_sequence(init_occ, "init_occ");
                if (options.init_occ.empty())
                    throw value_error("init_occ must not be empty");
            } else if (!init_occ.is_none()) {
                throw value_error("init_occ requires init_method=occ");
            }
            if (!restart.is_none() && options.init_method != vibemaquis::InitMethod::random)
                throw value_error("restart requires init_method=random and no init_occ");
            if (!max_bond_dims.is_none())
                options.max_bond_dims = size_sequence(max_bond_dims, "max_bond_dims", false);
            if (!min_bond_dims.is_none())
                options.min_bond_dims = size_sequence(min_bond_dims, "min_bond_dims", false);
            options.warmup_roots = exact_size(warmup_roots, "warmup_roots");
            options.warmup_sweeps = exact_size(warmup_sweeps, "warmup_sweeps");
            if (!warmup_bond_dim.is_none())
                options.warmup_bond_dim = exact_size(warmup_bond_dim, "warmup_bond_dim");
            options.max_sweeps = exact_size(max_sweeps, "max_sweeps");
            options.energy_tol = finite_real(energy_tol, "energy_tol");
            options.discarded_weight_cutoff =
                finite_real(discarded_weight_cutoff, "discarded_weight_cutoff");
            options.davidson_max_iterations =
                exact_size(davidson_max_iterations, "davidson_max_iterations");
            options.davidson_tol = finite_real(davidson_tol, "davidson_tol");
            if (!noise.is_none())
                options.noise = real_sequence(noise, "noise");
            if (!PyBool_Check(stability_check.ptr()))
                throw type_error("stability_check must be a bool");
            options.stability_check = stability_check.ptr() == Py_True;
            options.execution = execution_value(execution);
            options.nroots = exact_size(nroots, "nroots");
            options.excited_method = method_value(excited_method);
            options.weights = real_sequence(weights, "weights");
            options.chkp.restart = optional_path(restart);
            options.chkp.output = optional_path(chkp);
            options.extrapolate = extrapolate_value(extrapolate);
            if (options.init_method == vibemaquis::InitMethod::ci_deas ||
                options.init_method == vibemaquis::InitMethod::chkp) {
                try {
                    vibemaquis::detail::DMRGFrontendAccess::validate_common_controls(options);
                } catch (const std::exception& error) {
                    throw value_error(error.what());
                }
            }
            new (self) PythonDMRGOpts(std::move(options));
        },
        nb::kw_only(), nb::arg("sector") = nb::none(), nb::arg("orbital_order") = nb::none(),
        nb::arg("fiedler_bond_dim") = nb::none(), nb::arg("init_method") = "random",
        nb::arg("init_occ") = nb::none(), nb::arg("init_ci_deas_excitation_level") = nb::none(),
        nb::arg("init_chkp") = nb::none(), nb::arg("init_chkp_root") = nb::none(),
        nb::arg("checkpoint_start") = nb::none(), nb::arg("max_bond_dims") = nb::none(),
        nb::arg("min_bond_dims") = nb::none(), nb::arg("warmup_roots") = defaults.warmup_roots,
        nb::arg("warmup_sweeps") = defaults.warmup_sweeps, nb::arg("warmup_bond_dim") = nb::none(),
        nb::arg("max_sweeps") = defaults.max_sweeps, nb::arg("energy_tol") = defaults.energy_tol,
        nb::arg("discarded_weight_cutoff") = defaults.discarded_weight_cutoff,
        nb::arg("davidson_max_iterations") = defaults.davidson_max_iterations,
        nb::arg("davidson_tol") = defaults.davidson_tol, nb::arg("noise") = nb::none(),
        nb::arg("stability_check") = defaults.stability_check, nb::arg("execution") = nb::none(),
        nb::arg("nroots") = defaults.nroots, nb::arg("excited_method") = defaults.excited_method,
        nb::arg("weights") = nb::none(), nb::arg("restart") = nb::none(),
        nb::arg("chkp") = nb::none(), nb::arg("extrapolate") = nb::none(),
        "Create direct-run options. Integer and real controls are checked eagerly; "
        "cross-field validation occurs during run().");
    opts.def_prop_ro(
        "checkpoint_start", [](const PythonDMRGOpts& value) { return value.opts.checkpoint_start; },
        "Optional checkpoint attempt alongside the configured fresh method.");
    opts.def_prop_ro("init_ci_deas_excitation_level", [](const PythonDMRGOpts& value) {
        return value.opts.init_ci_deas_excitation_level;
    });
    opts.def_prop_ro(
        "warmup_roots", [](const PythonDMRGOpts& value) { return value.opts.warmup_roots; },
        "Equal-weight warm-up roots; one disables.");
    opts.def_prop_ro(
        "warmup_sweeps", [](const PythonDMRGOpts& value) { return value.opts.warmup_sweeps; },
        "Directional warm-up sweeps, separate from the main schedule.");
    opts.def_prop_ro(
        "warmup_bond_dim",
        [](const PythonDMRGOpts& value) {
            return value.opts.warmup_bond_dim         ? *value.opts.warmup_bond_dim
                   : value.opts.max_bond_dims.empty() ? 0U
                                                      : value.opts.max_bond_dims.front();
        },
        "Fixed warm-up cap and floor; defaults to the first max_bond_dims entry.");
    opts.def_static("from_toml", &opts_from_toml, nb::arg("path"),
                    nb::arg("overrides") = nb::none(),
                    "Resolve a TOML configuration and optional dotted-key overrides.");
    opts.def_prop_ro(
        "sector", [](const PythonDMRGOpts& value) { return value.opts.sector; },
        "Target quantum-number sector and symmetry backend.");
    opts.def_prop_ro(
        "init_method",
        [](const PythonDMRGOpts& value) {
            return value.opts.init_method == vibemaquis::InitMethod::chkp      ? "chkp"
                   : value.opts.init_method == vibemaquis::InitMethod::ci_deas ? "ci_deas"
                   : value.opts.init_method == vibemaquis::InitMethod::occ     ? "occ"
                                                                               : "random";
        },
        "Initial allocation: random (default), occ, ci_deas or chkp. Restarts require "
        "random.");
    opts.def_prop_ro(
        "init_chkp", [](const PythonDMRGOpts& value) { return value.opts.init_chkp; },
        "Checkpoint path for a new run; empty otherwise.");
    opts.def_prop_ro(
        "init_chkp_root", [](const PythonDMRGOpts& value) { return value.opts.init_chkp_root; },
        "Optional zero-based checkpoint root for a single-root start.");
    opts.def_prop_ro(
        "init_occ", [](const PythonDMRGOpts& value) { return tuple_copy(value.opts.init_occ); },
        "Spin-summed occupations in FCIDUMP order, one finite value in [0,2] per orbital; "
        "sum N within 1e-8 * max(1,N), with positive target weight. Follow reordering. "
        "Required with init_method=occ; empty otherwise. Rejected on restart.");
    opts.def_prop_ro(
        "orbital_order",
        [](const PythonDMRGOpts& value) { return tuple_copy(value.opts.orbital_order); },
        "Zero-based permutation of all input orbitals; empty keeps input order.");
    opts.def_prop_ro(
        "fiedler_bond_dim", [](const PythonDMRGOpts& value) { return value.opts.fiedler_bond_dim; },
        "Bond dimension of the entropy pre-run (Fiedler ordering or CI-DEAS), capped at "
        "the largest max_bond_dims entry, or None.");
    opts.def_prop_ro(
        "max_bond_dims",
        [](const PythonDMRGOpts& value) { return tuple_copy(value.opts.max_bond_dims); },
        "Positive bond-dimension cap schedule (multiplets).");
    opts.def_prop_ro(
        "min_bond_dims",
        [](const PythonDMRGOpts& value) { return tuple_copy(value.opts.min_bond_dims); },
        "Positive bond-dimension floor schedule (multiplets), never above the cap.");
    opts.def_prop_ro(
        "max_sweeps", [](const PythonDMRGOpts& value) { return value.opts.max_sweeps; },
        "Maximum number of complete sweeps.");
    opts.def_prop_ro(
        "energy_tol", [](const PythonDMRGOpts& value) { return value.opts.energy_tol; },
        "Absolute sweep-energy convergence tolerance.");
    opts.def_prop_ro(
        "discarded_weight_cutoff",
        [](const PythonDMRGOpts& value) { return value.opts.discarded_weight_cutoff; },
        "Maximum cumulative discarded Schmidt-weight fraction in [0, 1].");
    opts.def_prop_ro(
        "davidson_max_iterations",
        [](const PythonDMRGOpts& value) { return value.opts.davidson_max_iterations; },
        "Maximum Davidson iterations for each local eigensolve.");
    opts.def_prop_ro(
        "davidson_tol", [](const PythonDMRGOpts& value) { return value.opts.davidson_tol; },
        "Absolute normalized local Davidson residual tolerance.");
    opts.def_prop_ro(
        "noise", [](const PythonDMRGOpts& value) { return tuple_copy(value.opts.noise); },
        "Relative random-wavefunction noise prefactor per leading directional sweep; finite, "
        "nonnegative; empty disables.");
    opts.def_prop_ro(
        "stability_check", [](const PythonDMRGOpts& value) { return value.opts.stability_check; },
        "Whether converged sweeps are followed by a stability check of every bond.");
    opts.def_prop_ro(
        "execution", [](const PythonDMRGOpts& value) { return value.opts.execution; },
        "Where the run executes: backend, GPU devices, host lanes and host-memory budget.");
    opts.def_prop_ro(
        "nroots", [](const PythonDMRGOpts& value) { return value.opts.nroots; },
        "Positive number of requested roots.");
    opts.def_prop_ro(
        "excited_method", [](const PythonDMRGOpts& value) { return value.opts.excited_method; },
        "State-averaged (default) or sequential root algorithm.");
    opts.def_prop_ro(
        "weights", [](const PythonDMRGOpts& value) { return tuple_copy(value.opts.weights); },
        "State-average weights; empty requests equal weights.");
    opts.def_prop_ro(
        "restart",
        [](const PythonDMRGOpts& value) -> nb::object {
            return value.opts.chkp.restart ? nb::cast(value.opts.chkp.restart->string())
                                           : nb::none();
        },
        "Checkpoint restart path, or None.");
    opts.def_prop_ro(
        "chkp",
        [](const PythonDMRGOpts& value) -> nb::object {
            return value.opts.chkp.output ? nb::cast(value.opts.chkp.output->string()) : nb::none();
        },
        "Complete-sweep checkpoint output path, or None.");
    opts.def_prop_ro(
        "extrapolate",
        [](const PythonDMRGOpts& value) -> nb::object {
            if (value.opts.extrapolate.automatic)
                return nb::str("auto");
            if (value.opts.extrapolate.bond_dims.empty())
                return nb::none();
            return tuple_copy(value.opts.extrapolate.bond_dims);
        },
        "Extrapolation points: \"auto\", a tuple of bond dims, or None when off.");
    opts.def_prop_ro(
        "toml_path",
        [](const PythonDMRGOpts& value) -> nb::object {
            return value.resolved ? nb::cast(value.resolved->toml_path.string()) : nb::none();
        },
        "Resolved TOML path, or None for direct options.");
    opts.def_prop_ro(
        "fcidump_path",
        [](const PythonDMRGOpts& value) -> nb::object {
            return value.resolved ? nb::cast(value.resolved->fcidump_path.string()) : nb::none();
        },
        "Resolved FCIDUMP path, or None for direct options.");
    opts.def_prop_ro(
        "verbosity",
        [](const PythonDMRGOpts& value) -> nb::object {
            return value.resolved
                       ? nb::cast(std::string(vm::frontend::to_string(value.resolved->verbosity)))
                       : nb::none();
        },
        "Resolved frontend verbosity name, or None for direct options.");

    module.def("_run", &run_python, nb::arg("source"), nb::arg("opts") = nb::none(),
               nb::arg("progress") = nb::none(),
               "Internal synchronous run bridge returning (result, callback_error).");
}
