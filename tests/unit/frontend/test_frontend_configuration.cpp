#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "catch2/catch_message.hpp"
#include "execution/joining_thread.hpp"
#include "execution/task_executor.hpp"
#include "frontend/configuration.hpp"
#include "frontend/frontend_schema.hpp"
#include "frontend/resolved_json.hpp"
#include "frontend/toml_input.hpp"
#include "vibemaquis/dmrg.hpp"

#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <ios>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

const std::filesystem::path data =
    std::filesystem::path(VM_TEST_SOURCE_DIR) / "tests/data/frontend";

std::filesystem::path temporary_path(std::string_view suffix) {
    static unsigned serial = 0;
#ifdef _WIN32
    const auto process = _getpid();
#else
    const auto process = getpid();
#endif
    return std::filesystem::temp_directory_path() /
           ("vibemaquis-frontend-" + std::to_string(process) + "-" + std::to_string(++serial) +
            std::string(suffix));
}

std::filesystem::path write_file(std::string_view contents, std::string_view suffix = ".toml") {
    const auto path = temporary_path(suffix);
    std::ofstream(path) << contents;
    return path;
}

vm::frontend::ConfigurationValues minimal_values() {
    vm::frontend::ConfigurationValues values;
    values.fcidump = "tiny_c1.fcidump";
    return values;
}

} // namespace

TEST_CASE("frontend descriptor table is invariant-complete and dispatcher-covered",
          "[frontend][configuration][schema]") {
    using vm::frontend::ConfigurationOverride;
    using vm::frontend::schema::NoDefault;
    using vm::frontend::schema::ValueCategory;

    REQUIRE(vm::frontend::schema::nfields == vm::frontend::schema::descriptors.size());
    std::set<std::string_view> keys;
    std::set<std::string_view> tables;
    std::set<std::string_view> no_defaults;
    std::set<vm::frontend::schema::FieldId> ids;
    for (std::size_t index = 0; index < vm::frontend::schema::descriptors.size(); ++index) {
        const auto& descriptor = vm::frontend::schema::descriptors[index];
        REQUIRE(descriptor.id == static_cast<vm::frontend::schema::FieldId>(index));
        REQUIRE(keys.insert(descriptor.key).second);
        REQUIRE(ids.insert(descriptor.id).second);
        REQUIRE(static_cast<std::size_t>(descriptor.id) < vm::frontend::schema::nfields);
        REQUIRE(vm::frontend::schema::find_descriptor(descriptor.key) == &descriptor);
        REQUIRE_FALSE(descriptor.description.empty());
        const auto* no_default = std::get_if<NoDefault>(&descriptor.default_value);
        if (no_default != nullptr) {
            no_defaults.insert(descriptor.key);
        } else {
            const bool default_type_matches =
                (descriptor.category == ValueCategory::integer &&
                 std::holds_alternative<std::int64_t>(descriptor.default_value)) ||
                (descriptor.category == ValueCategory::floating &&
                 std::holds_alternative<double>(descriptor.default_value)) ||
                (descriptor.category == ValueCategory::boolean &&
                 std::holds_alternative<bool>(descriptor.default_value)) ||
                (descriptor.category == ValueCategory::string &&
                 std::holds_alternative<std::string_view>(descriptor.default_value)) ||
                (descriptor.category == ValueCategory::integer_array &&
                 std::holds_alternative<vm::frontend::schema::IntegerArrayDefault>(
                     descriptor.default_value)) ||
                (descriptor.category == ValueCategory::float_array &&
                 std::holds_alternative<vm::frontend::schema::FloatArrayDefault>(
                     descriptor.default_value));
            REQUIRE(default_type_matches);
        }
        if (descriptor.category == ValueCategory::table) {
            REQUIRE(no_default != nullptr);
            REQUIRE(*no_default == NoDefault::table);
            REQUIRE(descriptor.key ==
                    (descriptor.section.empty()
                         ? std::string(descriptor.name)
                         : std::string(descriptor.section) + "." + std::string(descriptor.name)));
            tables.insert(descriptor.key);
            vm::frontend::ConfigurationValues values;
            REQUIRE_THROWS_WITH(vm::frontend::apply_configuration_value(
                                    values, descriptor.key, std::int64_t{1}, "schema descriptor"),
                                "schema descriptor " + std::string(descriptor.key) +
                                    " is a table and cannot be assigned as a scalar");
            continue;
        }
        REQUIRE_FALSE(descriptor.section.empty());
        REQUIRE(descriptor.key ==
                std::string(descriptor.section) + "." + std::string(descriptor.name));

        ConfigurationOverride value = std::int64_t{1};
        switch (descriptor.category) {
        case ValueCategory::integer:
            value = std::int64_t{1};
            break;
        case ValueCategory::floating:
            value = 1.0;
            break;
        case ValueCategory::boolean:
            value = true;
            break;
        case ValueCategory::string:
            value = std::string{"value"};
            break;
        case ValueCategory::integer_array:
            value = std::vector<std::int64_t>{1};
            break;
        case ValueCategory::float_array:
            value = std::vector<double>{1.0};
            break;
        case ValueCategory::integer_pairs:
            value = vm::frontend::IntegerPairs{{1, 2}};
            break;
        case ValueCategory::table:
            FAIL("table descriptor reached dispatcher coverage");
        }
        vm::frontend::ConfigurationValues values;
        REQUIRE_NOTHROW(vm::frontend::apply_configuration_value(
            values, descriptor.key, std::move(value), "schema descriptor"));
    }
    REQUIRE(ids.size() == vm::frontend::schema::nfields);
    REQUIRE(no_defaults == std::set<std::string_view>{"dmrg",
                                                      "dmrg.bond_dims",
                                                      "dmrg.sweeps",
                                                      "dmrg.davidson",
                                                      "dmrg.init",
                                                      "dmrg.init.warmup",
                                                      "dmrg.roots",
                                                      "dmrg.execution",
                                                      "dmrg.execution.scratch_dir",
                                                      "dmrg.extrapolation",
                                                      "dmrg.extrapolation.bond_dims",
                                                      "dmrg.init.warmup.bond_dim",
                                                      "dmrg.init.occ",
                                                      "dmrg.init.chkp",
                                                      "dmrg.init.chkp_root",
                                                      "input",
                                                      "input.fcidump",
                                                      "input.restart",
                                                      "measure",
                                                      "measure.bond_dim",
                                                      "measure.roots",
                                                      "measure.trdm12",
                                                      "measure.trdm3",
                                                      "measure.trdm3_fock",
                                                      "output",
                                                      "output.chkp",
                                                      "output.progress_jsonl",
                                                      "output.measure",
                                                      "output.result_yaml",
                                                      "system",
                                                      "system.orbital_order",
                                                      "system.spin_twice"});
    REQUIRE(std::get<NoDefault>(
                vm::frontend::schema::descriptor(vm::frontend::schema::FieldId::input_fcidump)
                    .default_value) == NoDefault::required);
    REQUIRE(std::get<NoDefault>(
                vm::frontend::schema::descriptor(vm::frontend::schema::FieldId::system_spin_twice)
                    .default_value) == NoDefault::derived);
    REQUIRE(vm::frontend::schema::find_descriptor("unknown.field") == nullptr);
    vm::frontend::ConfigurationValues unknown_values;
    REQUIRE_THROWS_WITH(
        vm::frontend::apply_configuration_value(unknown_values, "unknown.field", std::int64_t{1},
                                                "schema descriptor"),
        Catch::Matchers::StartsWith("unknown configuration schema descriptor unknown.field"));
    REQUIRE(tables == std::set<std::string_view>{
                          "dmrg", "dmrg.bond_dims", "dmrg.sweeps", "dmrg.davidson", "dmrg.init",
                          "dmrg.init.warmup", "dmrg.roots", "dmrg.execution", "dmrg.extrapolation",
                          "input", "measure", "output", "system"});
    for (const auto& descriptor : vm::frontend::schema::descriptors)
        if (!descriptor.section.empty())
            REQUIRE(tables.contains(descriptor.section));
}

TEST_CASE("frontend rejects wrong-typed host overrides", "[frontend][configuration][schema]") {
    using vm::frontend::apply_configuration_value;
    vm::frontend::ConfigurationValues values;
    REQUIRE_THROWS_WITH(apply_configuration_value(values, "dmrg.sweeps.energy_tol",
                                                  std::string{"bad"}, "host override"),
                        Catch::Matchers::StartsWith(
                            "host override dmrg.sweeps.energy_tol has the wrong value type"));
    REQUIRE_THROWS_WITH(
        apply_configuration_value(values, "system.symmetry", 1.0, "host override"),
        Catch::Matchers::StartsWith("unknown configuration host override system.symmetry"));
    REQUIRE_THROWS_WITH(
        apply_configuration_value(values, "system.orbital_order", std::vector<double>{1.0, 2.0},
                                  "host override"),
        Catch::Matchers::StartsWith("host override system.orbital_order has the wrong value type"));
}

TEST_CASE("frontend parses real nested DMRG tables with unchanged controls",
          "[frontend][configuration][schema]") {
    const auto path =
        write_file("[input]\nfcidump=\"" + (data / "tiny_c1.fcidump").string() + "\"\n" + R"toml(
[dmrg.bond_dims]
max = [7, 9]
min = [2, 3]
discarded_weight_cutoff = 0.0
[dmrg.sweeps]
max = 8
energy_tol = 1.0e-9
noise = [0.001, 0.0]
stability_check = true
[dmrg.davidson]
max_iterations = 1000
tol = 1.0e-5
[dmrg.init.warmup]
roots = 2
sweeps = 3
bond_dim = 4
[dmrg.roots]
count = 1
method = "state_avg"
weights = []
[dmrg.execution]
backend = "cpu"
cpu_threads = 1
gpu_devices = [2, 0]
max_memory = "32GB"
[dmrg.extrapolation]
bond_dims = [6, 3]
[measure]
rdm12 = true
[output]
measure = "nested-measurements.h5"
)toml");
    const auto resolved =
        vm::frontend::resolve_configuration(path, vm::frontend::parse_toml_configuration(path));
    const auto& opts = resolved.opts;
    REQUIRE(opts.max_bond_dims == std::vector<std::size_t>{7U, 9U});
    REQUIRE(opts.min_bond_dims == std::vector<std::size_t>{2U, 3U});
    REQUIRE(opts.discarded_weight_cutoff == 0.0);
    REQUIRE(opts.max_sweeps == 8U);
    REQUIRE(opts.energy_tol == 1.0e-9);
    REQUIRE(opts.noise == std::vector<double>{0.001, 0.0});
    REQUIRE(opts.stability_check);
    REQUIRE(opts.davidson_max_iterations == 1000U);
    REQUIRE(opts.davidson_tol == 1.0e-5);
    REQUIRE(opts.warmup_roots == 2U);
    REQUIRE(opts.warmup_sweeps == 3U);
    REQUIRE(opts.warmup_bond_dim == 4U);
    REQUIRE(opts.nroots == 1U);
    REQUIRE(opts.excited_method == vibemaquis::MultiRootMethod::sequential);
    REQUIRE(opts.weights.empty());
    REQUIRE(opts.execution.backend == vibemaquis::Backend::CPU);
    REQUIRE(opts.execution.cpu_threads == 1U);
    REQUIRE(opts.execution.gpu_devices == std::vector<std::size_t>{2U, 0U});
    REQUIRE(opts.execution.max_memory == 34359U);
    REQUIRE_FALSE(opts.extrapolate.automatic);
    REQUIRE(opts.extrapolate.bond_dims == std::vector<std::size_t>{6U, 3U});
    REQUIRE(resolved.measurements_output->filename() == "nested-measurements.h5");
    std::filesystem::remove(path);
}

TEST_CASE("frontend rejects flat paths and malformed nested DMRG tables",
          "[frontend][configuration][schema][diagnostics]") {
    using Catch::Matchers::ContainsSubstring;
    const auto rejects = [&](const std::string& body, const std::string& diagnostic) {
        INFO(body);
        const auto path = write_file("[input]\nfcidump=\"x\"\n" + body);
        try {
            (void)vm::frontend::parse_toml_configuration(path);
            FAIL("malformed nested configuration accepted");
        } catch (const vm::frontend::ConfigurationError& error) {
            REQUIRE(std::string(error.what()).starts_with(path.string() + ":"));
            REQUIRE_THAT(std::string(error.what()), ContainsSubstring(diagnostic));
        }
        std::filesystem::remove(path);
    };
    // Every former leaf at [dmrg] is rejected; names here are deliberately historical.
    for (const auto* name : {"max_bond_dims",
                             "min_bond_dims",
                             "discarded_weight_cutoff",
                             "max_sweeps",
                             "energy_tol",
                             "noise",
                             "stability_check",
                             "davidson_max_iterations",
                             "davidson_tol",
                             "warmup_roots",
                             "warmup_sweeps",
                             "warmup_bond_dim",
                             "nroots",
                             "excited_method",
                             "weights",
                             "backend",
                             "cpu_threads",
                             "gpu_devices",
                             "max_memory",
                             "extrapolate"}) {
        const std::string key = name;
        rejects("[dmrg]\n" + key + "=1\n", "unknown TOML key dmrg." + key);
    }
    for (const auto& descriptor : vm::frontend::schema::descriptors) {
        if (!descriptor.key.starts_with("dmrg."))
            continue;
        const std::string key(descriptor.key);
        if (descriptor.category == vm::frontend::schema::ValueCategory::table) {
            for (const auto* value : {"1", "[]", "\"table\"", "true"})
                rejects("[" + std::string(descriptor.section) + "]\n" +
                            std::string(descriptor.name) + "=" + value + "\n",
                        "TOML key " + key + " must be a table");
            rejects("[" + key + "]\nunknown=1\n", "unknown TOML key " + key + ".unknown");
            rejects("[" + key + ".unknown]\n", "unknown TOML key " + key + ".unknown");
        } else {
            rejects("[" + key + "]\n", "TOML key " + key + " has an unsupported value type");
        }
    }
    rejects("[output]\nmeas=\"out.h5\"\n", "unknown TOML key output.meas");
    rejects("[output]\nmeasurements=\"out.h5\"\n", "unknown TOML key output.measurements");
    rejects("[dmrg.unknown]\n", "unknown TOML key dmrg.unknown");
    rejects("[dmrg.bond_dims]\nnoise=[]\n", "unknown TOML key dmrg.bond_dims.noise");
    rejects("[dmrg.sweeps]\nbond_dims.max=[4]\n", "unknown TOML key dmrg.sweeps.bond_dims");
}

TEST_CASE("frontend minimal schema resolves every frozen default and exact FCIDUMP text",
          "[frontend][configuration]") {
    const auto path = data / "minimal.toml";
    const auto values = vm::frontend::parse_toml_configuration(path);
    const auto resolved = vm::frontend::resolve_configuration(path, values);
    REQUIRE(resolved.source_norb == 2U);
    REQUIRE(resolved.source_nelec == 2);
    REQUIRE(resolved.source_ms2 == 0);
    REQUIRE(resolved.source_orbsym == std::vector<int>{1, 1});
    REQUIRE(resolved.source_nelec == 2);
    REQUIRE(resolved.opts.sector.spin_twice == 0);
    REQUIRE(resolved.opts.orbital_order.empty());
    REQUIRE(resolved.opts.max_bond_dims == std::vector<std::size_t>{64U, 128U, 256U, 512U});
    REQUIRE(resolved.opts.min_bond_dims == std::vector<std::size_t>{1U});
    REQUIRE(resolved.opts.max_sweeps == 1000U);
    REQUIRE(resolved.opts.energy_tol == 1.0e-8);
    REQUIRE(resolved.opts.discarded_weight_cutoff == 1.0e-10);
    REQUIRE(resolved.opts.davidson_max_iterations == 1000U);
    REQUIRE(resolved.opts.davidson_tol == 1.0e-5);
    const vibemaquis::DMRGOpts direct_defaults{vibemaquis::FcidumpPath{""},
                                               vibemaquis::Su2Sector{0}};
    REQUIRE(direct_defaults.davidson_max_iterations == resolved.opts.davidson_max_iterations);
    REQUIRE(direct_defaults.davidson_tol == resolved.opts.davidson_tol);
    REQUIRE(direct_defaults.execution.cpu_threads == 0U);
    REQUIRE(resolved.opts.execution.cpu_threads == vm::execution::resolve_cpu_threads(0U));
    REQUIRE(resolved.opts.execution.backend == vibemaquis::Backend::CPU);
    REQUIRE(resolved.opts.execution.gpu_devices.empty());
    REQUIRE(resolved.opts.execution.max_memory == 4000U);
    REQUIRE(direct_defaults.execution.max_memory == resolved.opts.execution.max_memory);
    REQUIRE(resolved.verbosity == vm::frontend::Verbosity::sweep);
    REQUIRE_FALSE(resolved.result_yaml);
    REQUIRE_FALSE(resolved.progress_jsonl);
    REQUIRE(vm::frontend::schema::static_default<std::int64_t>(
                vm::frontend::schema::FieldId::dmrg_davidson_max_iterations) == 1000);
    REQUIRE(vm::frontend::schema::static_default<double>(
                vm::frontend::schema::FieldId::dmrg_davidson_tol) == direct_defaults.davidson_tol);
    REQUIRE(std::holds_alternative<vibemaquis::FcidumpPath>(resolved.opts.source));
    REQUIRE(std::get<vibemaquis::FcidumpPath>(resolved.opts.source).value == resolved.fcidump_path);
}

TEST_CASE("frontend parses every supported TOML override", "[frontend][configuration]") {
    const std::string input = (data / "tiny_c1.fcidump").string();
    const auto path = write_file(
        "[input]\nfcidump=\"" + input +
        "\"\nrestart=\"job.vmchk\"\n[system]\nspin_twice=0\norbital_order=[1,0]\n"
        "[dmrg]\nbond_dims.max=[3,4]\nbond_dims.min=[2]\nsweeps.max=2\nsweeps.noise=[]\n"
        "extrapolation.bond_dims=[3,2]\nsweeps.energy_tol=1.0e-7\nbond_dims.discarded_weight_"
        "cutoff=1.0e-9\n"
        "davidson.max_iterations=12\ndavidson.tol=1.0e-8\nexecution.cpu_threads=3\n"
        "execution.backend=\"cuda\"\nexecution.gpu_devices=[2,0]\nexecution.max_memory=64000\n"
        "[output]\nverbosity=\"quiet\"\nchkp=\"job.vmchk\"\nresult_yaml=\"result.yaml\"\n"
        "progress_jsonl=\"progress.jsonl\"\n");
    const auto chkp_path = path.parent_path() / "job.vmchk";
    std::ofstream(chkp_path).put('\0');
    const auto resolved =
        vm::frontend::resolve_configuration(path, vm::frontend::parse_toml_configuration(path));
    REQUIRE(resolved.opts.sector.spin_twice == 0);
    REQUIRE(resolved.opts.sector.irrep == 1);
    REQUIRE(resolved.spin_explicit);
    REQUIRE(resolved.orbital_order_source == "explicit");
    REQUIRE(resolved.opts.orbital_order == std::vector<std::size_t>{1U, 0U});
    REQUIRE(resolved.opts.max_bond_dims == std::vector<std::size_t>{3U, 4U});
    REQUIRE_FALSE(resolved.opts.extrapolate.automatic);
    REQUIRE(resolved.opts.extrapolate.bond_dims == std::vector<std::size_t>{3U, 2U});
    REQUIRE(resolved.opts.min_bond_dims == std::vector<std::size_t>{2U});
    REQUIRE(resolved.opts.max_sweeps == 2U);
    REQUIRE(resolved.opts.energy_tol == 1.0e-7);
    REQUIRE(resolved.opts.discarded_weight_cutoff == 1.0e-9);
    REQUIRE(resolved.opts.davidson_max_iterations == 12U);
    REQUIRE(resolved.opts.davidson_tol == 1.0e-8);
    REQUIRE(resolved.opts.execution.cpu_threads == 3U);
    REQUIRE(resolved.opts.execution.backend == vibemaquis::Backend::CUDA);
    REQUIRE(resolved.opts.execution.gpu_devices == std::vector<std::size_t>{2U, 0U});
    REQUIRE(resolved.opts.execution.max_memory == 64000U);
    REQUIRE(resolved.verbosity == vm::frontend::Verbosity::quiet);
    REQUIRE(resolved.opts.chkp.restart->filename() == "job.vmchk");
    REQUIRE(resolved.opts.chkp.output->filename() == "job.vmchk");
    REQUIRE(resolved.result_yaml->filename() == "result.yaml");
    REQUIRE(resolved.progress_jsonl->filename() == "progress.jsonl");
    std::filesystem::remove(path);
    std::filesystem::remove(chkp_path);
}

TEST_CASE("frontend resolves and validates warm-up integers", "[frontend][configuration][warmup]") {
    const std::string input = (data / "tiny_c1.fcidump").string();
    const auto resolve = [&](const std::string& dmrg) {
        const auto path = write_file("[input]\nfcidump=\"" + input + "\"\n[dmrg]\n" + dmrg);
        return vm::frontend::resolve_configuration(path,
                                                   vm::frontend::parse_toml_configuration(path));
    };
    const auto defaults = resolve("bond_dims.max=[7,9]\n");
    REQUIRE(defaults.opts.warmup_roots == 1U);
    REQUIRE(defaults.opts.warmup_sweeps == 4U);
    REQUIRE(defaults.opts.warmup_bond_dim == 7U);
    const auto explicit_opts =
        resolve("init.warmup.roots=3\ninit.warmup.sweeps=5\ninit.warmup.bond_dim=2\n");
    REQUIRE(explicit_opts.opts.warmup_roots == 3U);
    REQUIRE(explicit_opts.opts.warmup_sweeps == 5U);
    REQUIRE(explicit_opts.opts.warmup_bond_dim == 2U);
    for (const auto* key : {"init.warmup.roots", "init.warmup.sweeps", "init.warmup.bond_dim"})
        for (const auto* value : {"0", "-1", "1.5", "true", "\"2\""}) {
            const auto text = std::string(key) + "=" + value + "\n";
            INFO(text);
            REQUIRE_THROWS_AS(resolve(text), vm::frontend::ConfigurationError);
        }
    REQUIRE_THROWS_AS(resolve("init.warmup.roots=2\nroots.count=2\n"),
                      vm::frontend::ConfigurationError);
}

TEST_CASE("frontend resolves dmrg.extrapolation.bond_dims as auto or bond dims for one root",
          "[frontend][configuration][extrapolation]") {
    const std::string input = (data / "tiny_c1.fcidump").string();
    const auto resolve = [&](const std::string& dmrg) {
        const auto path = write_file("[input]\nfcidump=\"" + input + "\"\n[dmrg]\n" + dmrg);
        return vm::frontend::resolve_configuration(path,
                                                   vm::frontend::parse_toml_configuration(path));
    };
    const auto automatic = resolve("extrapolation.bond_dims=\"auto\"\n");
    REQUIRE(automatic.opts.extrapolate.automatic);
    REQUIRE(automatic.opts.extrapolate.bond_dims.empty());
    REQUIRE(vm::frontend::resolved_configuration_to_json(automatic).find(
                "\"extrapolate\":\"auto\"") != std::string::npos);
    const auto off = resolve("sweeps.max=4\n");
    REQUIRE_FALSE(off.opts.extrapolate.enabled());
    REQUIRE(vm::frontend::resolved_configuration_to_json(off).find("\"extrapolate\":null") !=
            std::string::npos);
    const auto rejects = [&](const std::string& dmrg, std::string_view message) {
        INFO(dmrg);
        try {
            (void)resolve(dmrg);
            FAIL("invalid dmrg.extrapolation.bond_dims accepted");
        } catch (const vm::frontend::ConfigurationError& error) {
            REQUIRE(std::string(error.what()).find(message) != std::string::npos);
        }
    };
    rejects("extrapolation.bond_dims=\"yes\"\n", "must be \"auto\" or bond dims");
    rejects("extrapolation.bond_dims=[600,500]\n", "below the final dmrg.bond_dims.max entry");
    rejects("extrapolation.bond_dims=[100,200]\n", "strictly decreasing");
    rejects("extrapolation.bond_dims=[]\n", "must be \"auto\" or bond dims");
    rejects("extrapolation.bond_dims=\"auto\"\nroots.count=2\n", "valid only for one root");
}

TEST_CASE("frontend rejects removed validation keys", "[frontend][configuration][validation]") {
    const std::string input = (data / "tiny_c1.fcidump").string();
    const auto dmrg_timeout =
        write_file("[input]\nfcidump=\"" + input + "\"\n[dmrg]\ntimeout_seconds=1\n");
    REQUIRE_THROWS_WITH(vm::frontend::parse_toml_configuration(dmrg_timeout),
                        dmrg_timeout.string() + ":4:17: unknown TOML key dmrg.timeout_seconds");
    std::filesystem::remove(dmrg_timeout);
    const auto relative_cutoff =
        write_file("[input]\nfcidump=\"" + input + "\"\n[dmrg]\nrelative_svd_cutoff=1e-10\n");
    try {
        (void)vm::frontend::parse_toml_configuration(relative_cutoff);
        FAIL("retired relative singular-value cutoff was accepted");
    } catch (const vm::frontend::ConfigurationError& error) {
        REQUIRE(std::string(error.what()).find("unknown TOML key dmrg.relative_svd_cutoff") !=
                std::string::npos);
    }
    std::filesystem::remove(relative_cutoff);
    const std::array removed{
        std::string{"max_"
                    "product_dimension"},
        std::string{"max_"
                    "working_bytes"},
        std::string{"timeout_"
                    "seconds"},
        std::string{"residual_"
                    "tolerance"},
        std::string{"variance_"
                    "tolerance"},
        std::string{"point_group_"
                    "zero_tolerance"},
    };
    for (const auto& key : removed) {
        std::string contents{"[input]\nfcidump=\""};
        contents.append(input).append("\"\n[validation]\n").append(key).append("=1\n");
        const auto path = write_file(contents);
        try {
            (void)vm::frontend::parse_toml_configuration(path);
            FAIL("removed validation key was accepted");
        } catch (const vm::frontend::ConfigurationError& error) {
            REQUIRE(std::string(error.what()) ==
                    path.string() + ":3:1: unknown TOML key validation");
        }
        std::filesystem::remove(path);
    }
}

TEST_CASE("frontend accepts a non-default compatible total spin", "[frontend][configuration]") {
    auto values = minimal_values();
    values.spin_twice = 2;
    const auto resolved = vm::frontend::resolve_configuration(data / "minimal.toml", values);
    REQUIRE(resolved.opts.sector.spin_twice == 2);
    REQUIRE(resolved.spin_explicit);
}

TEST_CASE("frontend infers D2h and negative MS2", "[frontend][configuration]") {
    const auto d2h = write_file("&FCI NORB=2, NELEC=2, MS2=0, ORBSYM=1,2, ISYM=2 &END\n"
                                " -1.0 2 1 0 0\n 0.0 0 0 0 0\n",
                                ".fcidump");
    auto values = minimal_values();
    values.fcidump = d2h.string();
    auto resolved = vm::frontend::resolve_configuration(data / "minimal.toml", values);
    REQUIRE(resolved.opts.sector.irrep == 1); // the FCIDUMP's ISYM is ignored
    values.irrep = 2;
    resolved = vm::frontend::resolve_configuration(data / "minimal.toml", values);
    REQUIRE(resolved.opts.sector.irrep == 2);
    values.irrep = 9;
    REQUIRE_THROWS_WITH(vm::frontend::resolve_configuration(data / "minimal.toml", values),
                        Catch::Matchers::StartsWith("system.irrep must be in [1,8]"));
    values.irrep.reset();

    const auto negative = write_file("&FCI NORB=2, NELEC=3, MS2=-1, ORBSYM=1,1, ISYM=1 &END\n"
                                     " -1.0 2 1 0 0\n 0.0 0 0 0 0\n",
                                     ".fcidump");
    values.fcidump = negative.string();
    resolved = vm::frontend::resolve_configuration(data / "minimal.toml", values);
    REQUIRE(resolved.opts.sector.spin_twice == 1);
    std::filesystem::remove(d2h);
    std::filesystem::remove(negative);
}

TEST_CASE("frontend rejects a nontrivial irrep with missing or trivial ORBSYM",
          "[frontend][configuration]") {
    for (const std::string header :
         {"&FCI NORB=2, NELEC=2, MS2=0 &END\n", "&FCI NORB=2, NELEC=2, MS2=0, ORBSYM=1,1 &END\n"}) {
        const auto fcidump = write_file(header + " 0.0 0 0 0 0\n", ".fcidump");
        auto values = minimal_values();
        values.fcidump = fcidump.string();
        values.irrep = 2;
        REQUIRE_THROWS_WITH(vm::frontend::resolve_configuration(data / "minimal.toml", values),
                            Catch::Matchers::StartsWith(
                                "system.irrep must be 1 without a nontrivial FCIDUMP ORBSYM"));
        std::filesystem::remove(fcidump);
    }
}

TEST_CASE("frontend rejects invalid schema types and unsupported controls",
          "[frontend][configuration]") {
    const std::string input = (data / "tiny_c1.fcidump").string();
    const std::vector<std::string> bodies{
        "",
        "input=3\n",
        "[input]\nfcidump=2\n",
        "[input]\nfcidump=\"" + input + "\"\nwat=1\n",
        "[input]\nfcidump=\"" + input + "\"\n[dmrg]\nbond_dims.max=[2,\"bad\"]\n",
        "[input]\nfcidump=\"" + input + "\"\n[dmrg]\nsweeps.energy_tol=nan\n",
        "[input]\nfcidump=\"" + input + "\"\n[system]\nnalpha=1\n",
        "[input]\nfcidump=\"" + input + "\"\n[system]\nnbeta=1\n",
        "[input]\nfcidump=\"" + input + "\"\n[dmrg]\noptimization=\"two_site\"\n",
        "[input]\nfcidump=\"" + input + "\"\n[dmrg]\neigensolver=\"arnoldi\"\n"};
    for (const auto& body : bodies) {
        const auto path = write_file(body);
        REQUIRE_THROWS_AS(
            [&] {
                const auto values = vm::frontend::parse_toml_configuration(path);
                (void)vm::frontend::resolve_configuration(path, values);
            }(),
            vm::frontend::ConfigurationError);
        std::filesystem::remove(path);
    }
}

TEST_CASE("frontend TOML semantic validation covers node and input path failures",
          "[frontend][configuration][validation]") {
    // NOLINTNEXTLINE(performance-enum-size) -- local test vocabulary.
    enum class Input { file, empty_path, nul_path, directory };
    struct Case {
        std::string_view name;
        Input input;
        std::string_view contents;
        bool io_error;
        std::string_view diagnostic;
        std::string_view coordinate;
    };
    const std::array cases{
        Case{"non-number in float array", Input::file,
             "[input]\nfcidump=\"x\"\n[dmrg]\nroots.weights=[1,\"bad\"]\n", false,
             "TOML key dmrg.roots.weights must contain only numbers", ":4:15:"},
        Case{"unsupported scalar node type", Input::file,
             "[input]\nfcidump=\"x\"\n[dmrg]\nsweeps.max=1979-05-27\n", false,
             "TOML key dmrg.sweeps.max has an unsupported value type", ":4:12:"},
        Case{"transition pair of three roots", Input::file,
             "[input]\nfcidump=\"x\"\n[measure]\ntrdm12=[[1,2,3]]\n", false,
             "TOML key measure.trdm12 must contain only [integer, integer] pairs", ":4:8:"},
        Case{"empty path", Input::empty_path, {}, false, "TOML input path must not be empty", {}},
        Case{"embedded-NUL path",
             Input::nul_path,
             {},
             false,
             "TOML input path contains a null byte",
             {}},
        Case{"directory input",
             Input::directory,
             {},
             true,
             "TOML input is not a regular file or FIFO",
             {}},
        Case{"empty FCIDUMP value",
             Input::file,
             "[input]\nfcidump=\"\"\n",
             false,
             "input.fcidump must be a nonempty string",
             {}},
    };

    for (const auto& test : cases) {
        INFO(test.name);
        std::filesystem::path path;
        switch (test.input) {
        case Input::file:
            path = write_file(test.contents);
            break;
        case Input::empty_path:
            break;
        case Input::nul_path:
            path = std::filesystem::path(std::string{"toml\0input", 10U});
            break;
        case Input::directory:
            path = temporary_path("-toml-directory");
            REQUIRE(std::filesystem::create_directory(path));
            break;
        }

        bool threw = false;
        bool io_error = false;
        std::string message;
        try {
            (void)vm::frontend::parse_toml_configuration(path);
        } catch (const vm::frontend::ConfigurationError& error) {
            threw = true;
            message = error.what();
        } catch (const vm::frontend::FrontendIoError& error) {
            threw = true;
            io_error = true;
            message = error.what();
        }
        if (test.input == Input::file || test.input == Input::directory)
            std::filesystem::remove(path);

        REQUIRE(threw);
        REQUIRE(io_error == test.io_error);
        REQUIRE(message.find(test.diagnostic) != std::string::npos);
        if (!test.coordinate.empty())
            REQUIRE(message.starts_with(path.string() + std::string(test.coordinate)));
    }
}

TEST_CASE("frontend host validation covers resolved paths values and enum fallbacks",
          "[frontend][configuration][validation]") {
    const auto root = temporary_path("-host-validation");
    REQUIRE(std::filesystem::create_directory(root));
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() {
            std::error_code ignored;
            std::filesystem::remove_all(path, ignored);
        }
    } cleanup{root};

    const auto restart_directory = root / "restart.vmchk";
    const auto output_parent_file = root / "output-parent";
    const auto output_directory = root / "result.yaml";
    REQUIRE(std::filesystem::create_directory(restart_directory));
    std::ofstream(output_parent_file).put('\0');
    REQUIRE(std::filesystem::is_regular_file(output_parent_file));
    REQUIRE(std::filesystem::create_directory(output_directory));

    // NOLINTNEXTLINE(performance-enum-size) -- local test vocabulary.
    enum class Kind {
        empty_fcidump,
        nul_restart,
        impossible_sector,
        restart_directory,
        output_parent_file,
        output_directory,
        nonfinite_weights,
        integer_weights,
    };
    struct Case {
        std::string_view name;
        Kind kind;
        bool io_error;
        std::string_view diagnostic;
    };
    const std::array cases{
        Case{"empty resolved FCIDUMP path", Kind::empty_fcidump, false,
             "input.fcidump path must not be empty"},
        Case{"embedded-NUL resolved restart path", Kind::nul_restart, false,
             "input.restart path contains a null byte"},
        Case{"impossible particle and spin sector", Kind::impossible_sector, false,
             "resolved particle/spin sector is impossible"},
        Case{"restart directory", Kind::restart_directory, true,
             "restart input is not a regular file"},
        Case{"output parent is a regular file", Kind::output_parent_file, true,
             "parent of result YAML output is not a directory"},
        Case{"existing output is a directory", Kind::output_directory, true,
             "result YAML output is not a regular file"},
        Case{"nonfinite floating vector override", Kind::nonfinite_weights, false,
             "host validation dmrg.roots.weights must contain only finite values"},
        Case{"integer vector override", Kind::integer_weights, false, {}},
    };

    for (const auto& test : cases) {
        INFO(test.name);
        auto values = minimal_values();
        switch (test.kind) {
        case Kind::empty_fcidump:
            values.fcidump.clear();
            break;
        case Kind::nul_restart:
            values.restart = std::string{"restart\0file", 12U};
            break;
        case Kind::impossible_sector:
            values.spin_twice = 4;
            break;
        case Kind::restart_directory:
            values.restart = restart_directory.string();
            break;
        case Kind::output_parent_file:
            values.result_yaml = (output_parent_file / "result.yaml").string();
            break;
        case Kind::output_directory:
            values.result_yaml = output_directory.string();
            break;
        case Kind::nonfinite_weights:
            REQUIRE_THROWS_WITH(vm::frontend::apply_configuration_value(
                                    values, "dmrg.roots.weights",
                                    std::vector<double>{std::numeric_limits<double>::infinity()},
                                    "host validation"),
                                std::string(test.diagnostic));
            continue;
        case Kind::integer_weights:
            vm::frontend::apply_configuration_value(
                values, "dmrg.roots.weights", std::vector<std::int64_t>{1, 2}, "host validation");
            REQUIRE(values.weights == std::vector<double>{1.0, 2.0});
            continue;
        }

        bool threw = false;
        bool io_error = false;
        std::string message;
        try {
            (void)vm::frontend::resolve_configuration(data / "minimal.toml", values);
        } catch (const vm::frontend::ConfigurationError& error) {
            threw = true;
            message = error.what();
        } catch (const vm::frontend::FrontendIoError& error) {
            threw = true;
            io_error = true;
            message = error.what();
        }
        REQUIRE(threw);
        REQUIRE(io_error == test.io_error);
        REQUIRE(message.find(test.diagnostic) != std::string::npos);
    }

    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange) -- public fallback value.
    const auto invalid_verbosity =
        vm::frontend::to_string(static_cast<vm::frontend::Verbosity>(-1));
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange) -- public fallback value.
    const auto invalid_method =
        vm::frontend::toml_name(static_cast<vibemaquis::MultiRootMethod>(-1));
    for (const auto name : std::array{invalid_verbosity, invalid_method})
        REQUIRE(name == "unknown");
}

TEST_CASE("frontend rejects ranges orders spin and long paths", "[frontend][configuration]") {
    auto values = minimal_values();
    const auto reject = [&](const vm::frontend::ConfigurationValues& candidate) {
        REQUIRE_THROWS_AS(vm::frontend::resolve_configuration(data / "minimal.toml", candidate),
                          vm::frontend::ConfigurationError);
    };
    values.max_bond_dims = std::vector<std::int64_t>{0};
    reject(values);
    values = minimal_values();
    values.min_bond_dims = std::vector<std::int64_t>{0};
    reject(values);
    values = minimal_values();
    values.min_bond_dims = std::vector<std::int64_t>{1024};
    reject(values);
    values = minimal_values();
    values.energy_tol = -1.0;
    reject(values);
    values = minimal_values();
    values.discarded_weight_cutoff = -1.0;
    reject(values);
    values = minimal_values();
    values.davidson_max_iterations = 256;
    REQUIRE(vm::frontend::resolve_configuration(data / "minimal.toml", values)
                .opts.davidson_max_iterations == 256U);
    values = minimal_values();
    values.davidson_max_iterations = 257;
    REQUIRE(vm::frontend::resolve_configuration(data / "minimal.toml", values)
                .opts.davidson_max_iterations == 257U);
    values = minimal_values();
    values.davidson_max_iterations = static_cast<std::int64_t>(std::numeric_limits<int>::max()) + 1;
    REQUIRE_THROWS_WITH(
        vm::frontend::resolve_configuration(data / "minimal.toml", values),
        Catch::Matchers::StartsWith("dmrg.davidson.max_iterations exceeds the int range"));
    values = minimal_values();
    values.cpu_threads = 0;
    REQUIRE(vm::frontend::resolve_configuration(data / "minimal.toml", values)
                .opts.execution.cpu_threads == vm::execution::resolve_cpu_threads(0U));
    values = minimal_values();
    values.orbital_order = std::vector<std::int64_t>{1};
    reject(values);
    values = minimal_values();
    values.orbital_order = std::vector<std::int64_t>{1, 1};
    reject(values);
    values = minimal_values();
    values.spin_twice = 1;
    reject(values);
    values = minimal_values();
    values.spin_twice = static_cast<std::int64_t>(std::numeric_limits<int>::max()) + 1;
    REQUIRE_THROWS_WITH(vm::frontend::resolve_configuration(data / "minimal.toml", values),
                        Catch::Matchers::StartsWith("system.spin_twice is out of range"));
    const auto extreme_ms2 =
        write_file("&FCI NORB=2, NELEC=2, MS2=-2147483648, ORBSYM=1,1, ISYM=1 &END\n"
                   " 0.0 0 0 0 0\n",
                   ".fcidump");
    values = minimal_values();
    values.fcidump = extreme_ms2.string();
    REQUIRE_THROWS_WITH(vm::frontend::resolve_configuration(data / "minimal.toml", values),
                        Catch::Matchers::StartsWith("FCIDUMP MS2 is out of range"));
    std::filesystem::remove(extreme_ms2);
    values = minimal_values();
    values.verbosity = "debug";
    reject(values);
    values = minimal_values();
    values.fcidump = std::string(4097, 'x');
    REQUIRE_THROWS_AS(vm::frontend::resolve_configuration(data / "minimal.toml", values),
                      vm::frontend::FrontendIoError);
    REQUIRE_THROWS_AS(vm::frontend::parse_toml_configuration(std::string(4097, 'x')),
                      vm::frontend::FrontendIoError);
}

#ifndef _WIN32
TEST_CASE("frontend parses and resolves minimal TOML from a FIFO",
          "[frontend][configuration][io]") {
    const auto path = temporary_path(".fifo");
    REQUIRE(::mkfifo(path.c_str(), 0600) == 0);
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() {
            std::error_code ignored;
            std::filesystem::remove(path, ignored);
        }
    } cleanup{path};

    const std::string input = (data / "tiny_c1.fcidump").string();
    const std::string contents = "[input]\nfcidump=\"" + input + "\"\n";
    std::exception_ptr writer_error;
    vm::execution::JoiningThread writer([&] {
        try {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            int descriptor = -1;
            while (descriptor == -1) {
                descriptor = ::open(path.c_str(), O_WRONLY | O_NONBLOCK);
                if (descriptor != -1)
                    break;
                if (errno != ENXIO)
                    throw std::system_error(errno, std::generic_category(), "cannot open FIFO");
                if (std::chrono::steady_clock::now() >= deadline)
                    throw std::runtime_error("timed out waiting for FIFO reader");
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            struct Descriptor {
                int value;
                ~Descriptor() { ::close(value); }
            } output{descriptor};
            const auto written = ::write(output.value, contents.data(), contents.size());
            if (written < 0)
                throw std::system_error(errno, std::generic_category(), "cannot write FIFO");
            if (static_cast<std::size_t>(written) != contents.size())
                throw std::runtime_error("short FIFO write");
        } catch (...) {
            writer_error = std::current_exception();
        }
    });

    const auto values = vm::frontend::parse_toml_configuration(path);
    writer.join();
    if (writer_error)
        std::rethrow_exception(writer_error);
    REQUIRE(values.fcidump == input);
    const auto resolved = vm::frontend::resolve_configuration(path, values);
    REQUIRE(resolved.fcidump_path == std::filesystem::path(input));
    REQUIRE(resolved.source_norb == 2U);
}
#endif

TEST_CASE("frontend parses TOML larger than one MiB", "[frontend][configuration]") {
    const auto path = temporary_path(".toml");
    std::ofstream output(path, std::ios::binary);
    const std::string comment(1022U, 'x');
    for (int i = 0; i < 1025; ++i)
        output << "#" << comment << '\n';
    output << "[input]\nfcidump=\"" << (data / "tiny_c1.fcidump").string() << "\"\n";
    output.close();
    REQUIRE(vm::frontend::parse_toml_configuration(path).fcidump ==
            (data / "tiny_c1.fcidump").string());
    std::filesystem::remove(path);
}

TEST_CASE("frontend CLI output overrides take precedence", "[frontend][configuration]") {
    auto values = minimal_values();
    values.result_yaml = "toml-result.yaml";
    vm::frontend::OutputOverrides cli;
    cli.result_yaml = "cli-result.yaml";
    cli.verbosity = "site";
    const auto resolved = vm::frontend::resolve_configuration(data / "minimal.toml", values, cli);
    REQUIRE(resolved.result_yaml->filename() == "cli-result.yaml");
    REQUIRE(resolved.verbosity == vm::frontend::Verbosity::site);
    values.verbosity = "SWEEP"; // still checked under the flag
    REQUIRE_THROWS_WITH(
        vm::frontend::resolve_configuration(data / "minimal.toml", values, cli),
        Catch::Matchers::StartsWith("output.verbosity must be quiet, sweep, site, or timing"));
}

TEST_CASE("frontend resolves and validates unified measurement keys",
          "[frontend][configuration][measurements]") {
    auto values = minimal_values();
    values.nroots = 2;
    values.measurements = "measurements.h5";
    values.measure_rdm12 = true;
    auto resolved = vm::frontend::resolve_configuration(data / "minimal.toml", values);
    REQUIRE(resolved.measurements_output->filename() == "measurements.h5");
    REQUIRE(resolved.measure_rdm12);
    REQUIRE_FALSE(resolved.measure_orb_q_info);
    REQUIRE_FALSE(resolved.measure_rdm3_fock);
    REQUIRE(resolved.measure_roots == std::vector<std::size_t>{0U, 1U});
    values.measure_roots = std::vector<std::int64_t>{1};
    values.measure_orb_q_info = true;
    values.measure_rdm3_fock = true;
    values.fock_diagonal = std::vector<double>{-0.5, 0.5};
    resolved = vm::frontend::resolve_configuration(data / "minimal.toml", values);
    REQUIRE(resolved.measure_orb_q_info);
    REQUIRE(resolved.measure_rdm3_fock);
    REQUIRE(resolved.measure_roots == std::vector<std::size_t>{1U});
    REQUIRE(resolved.fock_diagonal == std::vector<double>{-0.5, 0.5});
    const auto rejects = [&](vm::frontend::ConfigurationValues bad, std::string_view message) {
        INFO(message);
        try {
            (void)vm::frontend::resolve_configuration(data / "minimal.toml", bad);
            FAIL("invalid measurement configuration accepted");
        } catch (const vm::frontend::ConfigurationError& error) {
            REQUIRE(std::string(error.what()).find(message) != std::string::npos);
        }
    };
    auto bad = values;
    bad.fock_diagonal = std::vector<double>{0.0};
    rejects(bad, "Fock selectors require measure.fock_diagonal with one finite value per orbital");
    bad = values;
    bad.fock_diagonal.reset();
    rejects(bad, "Fock selectors require measure.fock_diagonal");
    bad = values;
    bad.measure_rdm3_fock = false;
    rejects(bad, "measure.fock_diagonal requires measure.rdm3_fock or measure.trdm3_fock");
    for (const auto root : {-1, 2}) {
        bad = values;
        bad.measure_roots = std::vector<std::int64_t>{root};
        rejects(bad, "measure.roots must be 0-based roots below dmrg.roots.count");
    }
    bad = values;
    bad.measure_roots = std::vector<std::int64_t>{1, 1};
    rejects(bad, "measure.roots must not repeat a root");
    bad = values;
    bad.measure_roots = std::vector<std::int64_t>{};
    rejects(bad, "measure.roots must not be empty");
    bad = values;
    bad.measurements.reset();
    rejects(bad, "measurement options require output.measure");
    bad = minimal_values();
    bad.measurements = "none.h5";
    bad.measure_rdm12 = false;
    rejects(bad, "output.measure requires at least one enabled measurement");
    bad.measure_orb_q_info = true;
    REQUIRE_NOTHROW(vm::frontend::resolve_configuration(data / "minimal.toml", bad));
    bad.measure_trdm12 = vm::frontend::IntegerPairs{{0, 1}};
    bad.nroots = 2;
    REQUIRE_NOTHROW(vm::frontend::resolve_configuration(data / "minimal.toml", bad));

    // Transition pairs may refer to roots outside the selected diagonal roots.
    values.measure_trdm12 = vm::frontend::IntegerPairs{{1, 0}};
    resolved = vm::frontend::resolve_configuration(data / "minimal.toml", values);
    REQUIRE(resolved.measure_trdm12 == std::vector<std::pair<std::size_t, std::size_t>>{{1U, 0U}});
    const std::array<std::pair<vm::frontend::IntegerPairs, std::string_view>, 5> invalid{{
        {{}, "measure.trdm12 must not be empty"},
        {{{-1, 0}}, "measure.trdm12 must hold 0-based roots"},
        {{{0, 2}}, "measure.trdm12 root 2 is not below dmrg.roots.count = 2"},
        {{{1, 1}}, "measure.trdm12 pairs need two distinct roots"},
        {{{0, 1}, {1, 0}}, "measure.trdm12 must not repeat a pair"},
    }};
    for (const auto& [pairs, message] : invalid) {
        bad = values;
        bad.measure_trdm12 = pairs;
        rejects(bad, message);
    }
    values.measure_trdm3 = vm::frontend::IntegerPairs{{0, 1}};
    values.measure_trdm3_fock = vm::frontend::IntegerPairs{{1, 0}};
    resolved = vm::frontend::resolve_configuration(data / "minimal.toml", values);
    REQUIRE(resolved.measure_trdm12 != resolved.measure_trdm3);
    REQUIRE(resolved.measure_trdm3_fock == resolved.measure_trdm12);
    for (const auto key : {"measure.trdm3", "measure.trdm3_fock"}) {
        for (const auto& [pairs, message] : invalid) {
            bad = values;
            vm::frontend::apply_configuration_value(bad, key, pairs);
            std::string diagnostic(message);
            diagnostic.replace(0, std::string("measure.trdm12").size(), key);
            rejects(bad, diagnostic);
        }
    }
    bad = minimal_values();
    bad.measurements = "three.h5";
    bad.measure_rdm3 = true;
    REQUIRE_NOTHROW(vm::frontend::resolve_configuration(data / "minimal.toml", bad));
    bad.measure_rdm3 = false;
    bad.nroots = 2;
    bad.measure_trdm3 = vm::frontend::IntegerPairs{{0, 1}};
    REQUIRE_NOTHROW(vm::frontend::resolve_configuration(data / "minimal.toml", bad));
    bad.measure_trdm3.reset();
    bad.measure_trdm3_fock = vm::frontend::IntegerPairs{{0, 1}};
    rejects(bad, "Fock selectors require measure.fock_diagonal");
    bad.fock_diagonal = std::vector<double>{0.0, std::numeric_limits<double>::infinity()};
    rejects(bad, "measure.fock_diagonal values must be finite");
    values.max_bond_dims = std::vector<std::int64_t>{16, 8};
    values.chkp.reset(); // SVD compression requires no checkpoint.
    values.measure_bond_dim = 4;
    REQUIRE(vm::frontend::resolve_configuration(data / "minimal.toml", values).measure_bond_dim ==
            std::optional<std::size_t>{4U});
    for (const auto bond_dim : {0, 8, 9}) {
        bad = values;
        bad.measure_bond_dim = bond_dim;
        rejects(bad,
                "measure.bond_dim must be positive and below the final dmrg.bond_dims.max entry");
    }
    bad = values;
    bad.measure_rdm3_fock = false;
    bad.measure_trdm3.reset();
    bad.measure_trdm3_fock.reset();
    bad.fock_diagonal.reset();
    rejects(bad, "measure.bond_dim requires a high-rank selector");
    for (const auto old_key : {"output.meas", "output.measurements", "output.rdm", "output.pt2",
                               "measure.rdm", "measure.pt2", "measure.transitions"}) {
        REQUIRE_THROWS_AS(
            vm::frontend::apply_configuration_value(values, old_key, std::string("old.h5")),
            vm::frontend::ConfigurationError);
    }
    for (const auto flag : {"rdm", "pt2", "transitions"}) {
        const auto path =
            write_file("[input]\nfcidump=\"x\"\n[measure]\n" + std::string(flag) + "=true\n");
        REQUIRE_THROWS_WITH(
            vm::frontend::parse_toml_configuration(path),
            Catch::Matchers::ContainsSubstring("unknown TOML key measure." + std::string(flag)));
        std::filesystem::remove(path);
    }
}

TEST_CASE("frontend resolves Fiedler orbital ordering", "[frontend][configuration][fiedler]") {
    auto values = minimal_values();
    vm::frontend::apply_configuration_value(values, "system.orbital_order", std::string("fiedler"));
    auto resolved = vm::frontend::resolve_configuration(data / "minimal.toml", values);
    REQUIRE(resolved.opts.fiedler_bond_dim == std::optional<std::size_t>{512U});
    REQUIRE(resolved.orbital_order_source == "fiedler");
    // The order is chosen when the configuration executes.
    REQUIRE(resolved.opts.orbital_order.empty());
    vm::frontend::apply_configuration_value(values, "system.fiedler_bond_dim", std::int64_t{64});
    REQUIRE(
        vm::frontend::resolve_configuration(data / "minimal.toml", values).opts.fiedler_bond_dim ==
        std::optional<std::size_t>{64U});

    const auto rejects = [&](vm::frontend::ConfigurationValues bad, std::string_view message) {
        INFO(message);
        try {
            (void)vm::frontend::resolve_configuration(data / "minimal.toml", bad);
            FAIL("invalid Fiedler ordering accepted");
        } catch (const vm::frontend::ConfigurationError& error) {
            REQUIRE(std::string(error.what()).find(message) != std::string::npos);
        }
    };
    auto bad = values;
    bad.fiedler_bond_dim = 0;
    rejects(bad, "system.fiedler_bond_dim must be positive");
    // An explicit permutation replaces "fiedler", and then the pre-run bond dimension is invalid.
    vm::frontend::apply_configuration_value(bad, "system.orbital_order",
                                            std::vector<std::int64_t>{1, 0});
    REQUIRE_FALSE(bad.fiedler_order);
    bad.fiedler_bond_dim = 64;
    rejects(bad, "system.fiedler_bond_dim requires Fiedler ordering or CI-DEAS");
    REQUIRE_THROWS_WITH(vm::frontend::apply_configuration_value(bad, "system.orbital_order",
                                                                std::string("entropy")),
                        Catch::Matchers::ContainsSubstring(
                            "system.orbital_order must be a 0-based permutation or \"fiedler\""));
}

TEST_CASE("frontend TOML syntax unknown type and range diagnostics retain coordinates",
          "[frontend][configuration][diagnostics]") {
    const auto syntax = write_file("[input\nfcidump=\"x\"\n");
    try {
        (void)vm::frontend::parse_toml_configuration(syntax);
        FAIL("invalid TOML accepted");
    } catch (const vm::frontend::ConfigurationError& error) {
        REQUIRE(std::string(error.what()).starts_with(syntax.string() + ":1:7: invalid TOML:"));
    }
    std::filesystem::remove(syntax);

    const auto unknown = write_file("[input]\nfcidump=\"x\"\nwat=1\n");
    REQUIRE_THROWS_WITH(vm::frontend::parse_toml_configuration(unknown),
                        unknown.string() + ":3:5: unknown TOML key input.wat");
    std::filesystem::remove(unknown);

    const auto type = write_file("[input]\nfcidump=\"x\"\n[dmrg]\nsweeps.max=\"many\"\n");
    REQUIRE_THROWS_WITH(
        vm::frontend::parse_toml_configuration(type),
        Catch::Matchers::StartsWith(type.string() +
                                    ":4:12: TOML key dmrg.sweeps.max has the wrong value type"));
    std::filesystem::remove(type);

    const auto range = write_file("[input]\nfcidump=\"" + (data / "tiny_c1.fcidump").string() +
                                  "\"\n[dmrg]\nsweeps.max=0\n");
    const auto values = vm::frontend::parse_toml_configuration(range);
    REQUIRE_THROWS_WITH(
        vm::frontend::resolve_configuration(range, values),
        Catch::Matchers::StartsWith(range.string() + ":4:12: dmrg.sweeps.max must be positive"));
    std::filesystem::remove(range);

    for (const auto& [body, diagnostic] : std::array{
             std::pair{"execution.backend=\"hip\"\n", "dmrg.execution.backend must be cpu or cuda"},
             std::pair{"execution.gpu_devices=[-1]\n",
                       "dmrg.execution.gpu_devices must be non-negative"},
             std::pair{"execution.gpu_devices=[1,1]\n",
                       "dmrg.execution.gpu_devices must not repeat a device"},
             std::pair{"execution.max_memory=-1\n",
                       "dmrg.execution.max_memory must be non-negative"}}) {
        const auto path = write_file("[input]\nfcidump=\"" + (data / "tiny_c1.fcidump").string() +
                                     "\"\n[dmrg]\n" + body);
        const auto parsed = vm::frontend::parse_toml_configuration(path);
        try {
            (void)vm::frontend::resolve_configuration(path, parsed);
            FAIL("invalid backend control accepted");
        } catch (const vm::frontend::ConfigurationError& error) {
            REQUIRE(std::string(error.what()).starts_with(path.string() + ":4:"));
            REQUIRE(std::string(error.what()).find(diagnostic) != std::string::npos);
        }
        std::filesystem::remove(path);
    }

    const std::array<std::pair<std::string, std::string>, 4> shared_ranges{{
        {"[dmrg]\nsweeps.energy_tol=0.0\n", "dmrg.sweeps.energy_tol"},
        {"[dmrg]\nbond_dims.discarded_weight_cutoff=2.0\n",
         "dmrg.bond_dims.discarded_weight_cutoff"},
        {"[dmrg]\ndavidson.max_iterations=0\n", "dmrg.davidson.max_iterations"},
        {"[dmrg]\ndavidson.tol=0.0\n", "dmrg.davidson.tol"},
    }};
    for (const auto& [body, key] : shared_ranges) {
        const auto path =
            write_file("[input]\nfcidump=\"" + (data / "tiny_c1.fcidump").string() + "\"\n" + body);
        const auto parsed = vm::frontend::parse_toml_configuration(path);
        try {
            (void)vm::frontend::resolve_configuration(path, parsed);
            FAIL("shared range error accepted");
        } catch (const vm::frontend::ConfigurationError& error) {
            const std::string message = error.what();
            REQUIRE(message.starts_with(path.string() + ":"));
            REQUIRE(message.find(key) != std::string::npos);
        }
        std::filesystem::remove(path);
    }
}

TEST_CASE("FCIDUMP filesystem failures are I/O and malformed contents are configuration",
          "[frontend][configuration][io]") {
    auto values = minimal_values();
    values.fcidump = "missing.fcidump";
    REQUIRE_THROWS_AS(vm::frontend::resolve_configuration(data / "minimal.toml", values),
                      vm::frontend::FrontendIoError);

    const auto unreadable = temporary_path("-fcidump-directory");
    std::filesystem::create_directory(unreadable);
    values.fcidump = unreadable.string();
    REQUIRE_THROWS_AS(vm::frontend::resolve_configuration(data / "minimal.toml", values),
                      vm::frontend::FrontendIoError);
    std::filesystem::remove(unreadable);

    const auto malformed = write_file("not an FCIDUMP\n");
    values.fcidump = malformed.string();
    REQUIRE_THROWS_AS(vm::frontend::resolve_configuration(data / "minimal.toml", values),
                      vm::frontend::ConfigurationError);
    std::filesystem::remove(malformed);
}

TEST_CASE("schema solver defaults equal default C++ options",
          "[frontend][configuration][schema][defaults]") {
    namespace schema = vm::frontend::schema;
    const vibemaquis::DMRGOpts opts;
    std::set<schema::FieldId> checked;
    REQUIRE(schema::static_default<std::int64_t>(schema::FieldId::dmrg_init_warmup_roots) ==
            static_cast<std::int64_t>(opts.warmup_roots));
    checked.insert(schema::FieldId::dmrg_init_warmup_roots);
    REQUIRE(schema::static_default<std::int64_t>(schema::FieldId::dmrg_init_warmup_sweeps) ==
            static_cast<std::int64_t>(opts.warmup_sweeps));
    checked.insert(schema::FieldId::dmrg_init_warmup_sweeps);
    REQUIRE(schema::static_default<std::int64_t>(schema::FieldId::dmrg_max_sweeps) ==
            static_cast<std::int64_t>(opts.max_sweeps));
    checked.insert(schema::FieldId::dmrg_max_sweeps);
    REQUIRE(schema::static_default<std::int64_t>(schema::FieldId::dmrg_davidson_max_iterations) ==
            static_cast<std::int64_t>(opts.davidson_max_iterations));
    checked.insert(schema::FieldId::dmrg_davidson_max_iterations);
    REQUIRE(schema::static_default<std::int64_t>(schema::FieldId::dmrg_cpu_threads) ==
            static_cast<std::int64_t>(opts.execution.cpu_threads));
    checked.insert(schema::FieldId::dmrg_cpu_threads);
    REQUIRE(schema::static_default<std::int64_t>(schema::FieldId::dmrg_max_memory) ==
            static_cast<std::int64_t>(opts.execution.max_memory));
    checked.insert(schema::FieldId::dmrg_max_memory);
    REQUIRE(schema::static_default<std::int64_t>(schema::FieldId::dmrg_nroots) ==
            static_cast<std::int64_t>(opts.nroots));
    checked.insert(schema::FieldId::dmrg_nroots);
    REQUIRE(schema::static_default<double>(schema::FieldId::dmrg_energy_tol) == opts.energy_tol);
    checked.insert(schema::FieldId::dmrg_energy_tol);
    REQUIRE(schema::static_default<double>(schema::FieldId::dmrg_discarded_weight_cutoff) ==
            opts.discarded_weight_cutoff);
    checked.insert(schema::FieldId::dmrg_discarded_weight_cutoff);
    REQUIRE(schema::static_default<double>(schema::FieldId::dmrg_davidson_tol) ==
            opts.davidson_tol);
    checked.insert(schema::FieldId::dmrg_davidson_tol);
    REQUIRE(schema::static_default<bool>(schema::FieldId::dmrg_stability_check) ==
            opts.stability_check);
    checked.insert(schema::FieldId::dmrg_stability_check);
    {
        const auto values = schema::static_default<schema::IntegerArrayDefault>(
            schema::FieldId::dmrg_max_bond_dims);
        REQUIRE(std::vector<std::size_t>(values.begin(), values.end()) == opts.max_bond_dims);
        checked.insert(schema::FieldId::dmrg_max_bond_dims);
    }
    {
        const auto values = schema::static_default<schema::IntegerArrayDefault>(
            schema::FieldId::dmrg_min_bond_dims);
        REQUIRE(std::vector<std::size_t>(values.begin(), values.end()) == opts.min_bond_dims);
        checked.insert(schema::FieldId::dmrg_min_bond_dims);
    }
    {
        const auto values =
            schema::static_default<schema::IntegerArrayDefault>(schema::FieldId::dmrg_gpu_devices);
        REQUIRE(std::vector<std::size_t>(values.begin(), values.end()) ==
                opts.execution.gpu_devices);
        checked.insert(schema::FieldId::dmrg_gpu_devices);
    }
    {
        const auto values =
            schema::static_default<schema::FloatArrayDefault>(schema::FieldId::dmrg_noise);
        REQUIRE(std::vector<double>(values.begin(), values.end()) == opts.noise);
        checked.insert(schema::FieldId::dmrg_noise);
    }
    {
        const auto values =
            schema::static_default<schema::FloatArrayDefault>(schema::FieldId::dmrg_weights);
        REQUIRE(std::vector<double>(values.begin(), values.end()) == opts.weights);
        checked.insert(schema::FieldId::dmrg_weights);
    }
    REQUIRE(schema::static_default<std::string_view>(schema::FieldId::dmrg_backend) ==
            (opts.execution.backend == vibemaquis::Backend::CPU ? "cpu" : "cuda"));
    checked.insert(schema::FieldId::dmrg_backend);
    REQUIRE(schema::static_default<std::string_view>(schema::FieldId::dmrg_excited_method) ==
            vibemaquis::to_string(opts.excited_method));
    checked.insert(schema::FieldId::dmrg_excited_method);
    for (const auto& field : schema::descriptors) {
        if (field.section == "dmrg" &&
            !std::holds_alternative<schema::NoDefault>(field.default_value)) {
            INFO(field.key);
            REQUIRE(checked.contains(field.id));
        }
    }
    REQUIRE(opts.init_method == vibemaquis::InitMethod::random);
    REQUIRE(opts.init_occ.empty());
    REQUIRE(
        schema::static_default<std::int64_t>(schema::FieldId::dmrg_init_ci_deas_excitation_level) ==
        opts.init_ci_deas_excitation_level);
    REQUIRE(schema::static_default<std::string_view>(schema::FieldId::dmrg_init_method) ==
            "random");
    REQUIRE_FALSE(opts.warmup_bond_dim);
    REQUIRE_FALSE(opts.extrapolate.enabled());
    REQUIRE_FALSE(opts.chkp.restart);
    REQUIRE_FALSE(opts.chkp.output);
}

TEST_CASE("dmrg.execution.max_memory takes MB or a size as Slurm writes it",
          "[frontend][configuration][memory]") {
    using vm::frontend::memory_megabytes;
    CHECK(memory_megabytes("512") == 512);
    CHECK(memory_megabytes("512M") == 536); // 512 * 2^20 bytes
    CHECK(memory_megabytes("32G") == 34359);
    CHECK(memory_megabytes("32GB") == 34359);
    CHECK(memory_megabytes("32gb") == 34359);
    CHECK(memory_megabytes("2T") == 2199023);
    CHECK(memory_megabytes("1500K") == 1); // rounded down to whole MB
    for (const auto* bad :
         {"", "GB", "5B", "-1G", "1.5G", "32 GB", "32X", "32GiB", "9223372036854775807T"})
        CHECK_FALSE(memory_megabytes(bad));

    const std::string input = (data / "tiny_c1.fcidump").string();
    const auto sized =
        write_file("[input]\nfcidump=\"" + input + "\"\n[dmrg]\nexecution.max_memory=\"32GB\"\n");
    REQUIRE(
        vm::frontend::resolve_configuration(sized, vm::frontend::parse_toml_configuration(sized))
            .opts.execution.max_memory == 34359U);
    std::filesystem::remove(sized);
    const auto bad =
        write_file("[input]\nfcidump=\"" + input + "\"\n[dmrg]\nexecution.max_memory=\"32 GB\"\n");
    REQUIRE_THROWS_WITH(vm::frontend::parse_toml_configuration(bad),
                        Catch::Matchers::ContainsSubstring(
                            "dmrg.execution.max_memory must be MB or a size such as \"32GB\""));
    std::filesystem::remove(bad);
}

TEST_CASE("frontend resolves initial occupations in FCIDUMP order", "[frontend][occupations]") {
    auto values = minimal_values();
    vm::frontend::apply_configuration_value(values, "dmrg.init.method", std::string{"occ"});
    vm::frontend::apply_configuration_value(values, "dmrg.init.occ", std::vector<double>{1.8, 0.2});
    values.orbital_order = std::vector<std::int64_t>{1, 0};
    const auto resolved = vm::frontend::resolve_configuration(data / "minimal.toml", values);
    REQUIRE(resolved.opts.init_occ == std::vector<double>{1.8, 0.2});
    REQUIRE(vm::frontend::resolved_configuration_to_json(resolved).find(
                "\"init\":{\"method\":\"occ\",\"occ\":[1.8,0.20000000000000001]") !=
            std::string::npos);
}

TEST_CASE("frontend initialization requires an explicit compatible method",
          "[frontend][configuration][occupations]") {
    const auto resolve = [](std::string_view body) {
        const auto path = write_file("[input]\nfcidump=\"" + (data / "tiny_c1.fcidump").string() +
                                     "\"\n" + std::string(body));
        struct Cleanup {
            std::filesystem::path path;
            ~Cleanup() { std::filesystem::remove(path); }
        } cleanup{path};
        return vm::frontend::resolve_configuration(path,
                                                   vm::frontend::parse_toml_configuration(path));
    };
    REQUIRE(resolve("").opts.init_method == vibemaquis::InitMethod::random);
    REQUIRE_THROWS_WITH(resolve("[dmrg.init]\nmethod=\"chkp\"\n"),
                        Catch::Matchers::ContainsSubstring("dmrg.init.chkp is required"));
    for (const auto body : {"[dmrg.init]\nchkp=\"unused.h5\"\n", "[dmrg.init]\nchkp_root=0\n"})
        REQUIRE_THROWS_WITH(resolve(body),
                            Catch::Matchers::ContainsSubstring("require dmrg.init.method = chkp"));
    REQUIRE_THROWS_WITH(resolve("[dmrg.init]\nmethod=\"chkp\"\nchkp=\"unused.h5\"\nchkp_root=-1\n"),
                        Catch::Matchers::ContainsSubstring("non-negative"));
    REQUIRE(resolve("[dmrg.init]\nmethod=\"random\"\n").opts.init_occ.empty());
    for (const auto body :
         {"[dmrg.init]\nocc=[1.8,0.2]\n", "[dmrg.init]\nmethod=\"random\"\nocc=[]\n"})
        REQUIRE_THROWS_WITH(resolve(body), Catch::Matchers::ContainsSubstring(
                                               "dmrg.init.occ requires dmrg.init.method = occ"));
    REQUIRE_THROWS_WITH(resolve("[dmrg.init]\nmethod=\"occ\"\n"),
                        Catch::Matchers::ContainsSubstring("dmrg.init.occ is required"));
    REQUIRE_THROWS_WITH(resolve("[dmrg.init]\nmethod=\"invalid\"\n"),
                        Catch::Matchers::ContainsSubstring(
                            "dmrg.init.method must be random, occ, ci_deas or chkp"));
    REQUIRE_THROWS_WITH(
        resolve("[dmrg]\ninitial_occupations=[1.8,0.2]\n"),
        Catch::Matchers::ContainsSubstring("unknown TOML key dmrg.initial_occupations"));
    REQUIRE_THROWS_WITH(resolve("[dmrg]\ninitialization=\"ci_deas\"\n"),
                        Catch::Matchers::ContainsSubstring("unknown TOML key dmrg.initialization"));
    REQUIRE_THROWS_WITH(resolve("[dmrg.ci_deas]\nexcitation_level=2\n"),
                        Catch::Matchers::ContainsSubstring("unknown TOML key dmrg.ci_deas"));
    REQUIRE_THROWS_WITH(resolve("[dmrg.warmup]\nroots=1\n"),
                        Catch::Matchers::ContainsSubstring("unknown TOML key dmrg.warmup"));
    REQUIRE_THROWS_WITH(resolve("[dmrg.init]\nmethod=\"occ\"\nocc=[1.0]\n"),
                        Catch::Matchers::ContainsSubstring("dmrg.init.occ length"));
    REQUIRE_THROWS_WITH(
        resolve("[dmrg.init]\nmethod=\"occ\"\nocc=[2.0,0.0]\n[system]\nspin_twice=2\n"),
        Catch::Matchers::ContainsSubstring("target sector has zero weight"));
    auto values = minimal_values();
    values.restart = "unused.vmchk";
    values.init_method = "occ";
    values.init_occ = std::vector<double>{1.8, 0.2};
    REQUIRE_THROWS_WITH(
        vm::frontend::resolve_configuration(data / "minimal.toml", values),
        Catch::Matchers::ContainsSubstring("input.restart requires dmrg.init.method = random"));
    values.init_occ.reset();
    REQUIRE_THROWS_WITH(
        vm::frontend::resolve_configuration(data / "minimal.toml", values),
        Catch::Matchers::ContainsSubstring("input.restart requires dmrg.init.method = random"));
    values.init_method = "random";
    values.init_occ = std::vector<double>{};
    REQUIRE_THROWS_WITH(vm::frontend::resolve_configuration(data / "minimal.toml", values),
                        Catch::Matchers::ContainsSubstring("dmrg.init.occ requires"));
}

TEST_CASE("CI-DEAS TOML controls resolve and reject unsupported combinations",
          "[frontend][ci-deas]") {
    auto values = minimal_values();
    vm::frontend::apply_configuration_value(values, "dmrg.init.method", std::string{"ci_deas"},
                                            "test");
    vm::frontend::apply_configuration_value(values, "dmrg.init.ci_deas_excitation_level",
                                            std::int64_t{1}, "test");
    vm::frontend::apply_configuration_value(values, "system.fiedler_bond_dim", std::int64_t{4},
                                            "test");
    const auto resolved = vm::frontend::resolve_configuration(data / "input.toml", values);
    REQUIRE(resolved.opts.init_method == vibemaquis::InitMethod::ci_deas);
    REQUIRE(resolved.opts.init_ci_deas_excitation_level == 1);
    REQUIRE(resolved.opts.fiedler_bond_dim == 4U);
    REQUIRE_FALSE(resolved.opts.orbital_order.empty());
    SECTION("roots") {
        values.nroots = 2;
    }
    SECTION("warm-up") {
        values.warmup_roots = 2;
    }
    SECTION("restart") {
        values.restart = "missing.h5";
    }
    SECTION("state-average weights") {
        values.weights = std::vector<double>{1.0};
    }
    SECTION("occupations") {
        values.init_occ = std::vector<double>{1.8, 0.2};
    }
    SECTION("random method with explicit default level") {
        values.init_method = "random";
        values.init_ci_deas_excitation_level = 2;
    }
    SECTION("occ method with explicit level") {
        values.init_method = "occ";
        values.init_occ = std::vector<double>{1.8, 0.2};
    }
    SECTION("negative level") {
        values.init_ci_deas_excitation_level = -1;
    }
    SECTION("overflow level") {
        values.init_ci_deas_excitation_level = std::numeric_limits<std::int64_t>::max();
    }
    REQUIRE_THROWS_AS(vm::frontend::resolve_configuration(data / "input.toml", values),
                      vm::frontend::ConfigurationError);
}

TEST_CASE("frontend resolves checkpoint initialization root zero",
          "[frontend][configuration][chkp]") {
    const auto checkpoint = write_file("checkpoint placeholder");
    auto values = minimal_values();
    vm::frontend::apply_configuration_value(values, "dmrg.init.method", std::string{"chkp"});
    vm::frontend::apply_configuration_value(values, "dmrg.init.chkp", checkpoint.string());
    vm::frontend::apply_configuration_value(values, "dmrg.init.chkp_root", std::int64_t{0});
    const auto resolved = vm::frontend::resolve_configuration(data / "minimal.toml", values);
    REQUIRE(resolved.opts.init_chkp == checkpoint.string());
    REQUIRE(resolved.opts.init_chkp_root == 0U);
    const auto json = vm::frontend::resolved_configuration_to_json(resolved);
    REQUIRE(json.find("\"method\":\"chkp\"") != std::string::npos);
    REQUIRE(json.find("\"chkp_root\":0") != std::string::npos);
    std::filesystem::remove(checkpoint);
}
