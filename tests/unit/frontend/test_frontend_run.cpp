#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "base/atomic_file.hpp"
#include "catch2/catch_message.hpp"
#include "catch2/matchers/catch_matchers.hpp"
#include "dmrg/api/application.hpp"
#include "dmrg/measurement/rdm_measurement.hpp"
#include "dmrg/run/input_policy.hpp"
#include "frontend/configuration.hpp"
#include "frontend/human_progress.hpp"
#include "frontend/multi_root_progress.hpp"
#include "frontend/output.hpp"
#include "frontend/run.hpp"
#include "frontend/toml_input.hpp"
#include "io/result_record.hpp"
#include "vibemaquis/dmrg.hpp"
#include "vibemaquis/progress.hpp"

#include <H5Dpublic.h>
#include <H5Fpublic.h>
#include <H5Ppublic.h>
#include <H5Spublic.h>
#include <H5Tpublic.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iterator>
#include <limits>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <stdlib.h>
#include <streambuf>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <system_error>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

const std::filesystem::path data =
    std::filesystem::path(VM_TEST_SOURCE_DIR) / "tests/data/frontend";

class TemporaryDirectory {
public:
    TemporaryDirectory() {
        auto pattern =
            (std::filesystem::temp_directory_path() / "vibemaquis-frontend-run-XXXXXX").string();
        const auto* created = ::mkdtemp(pattern.data());
        if (created == nullptr)
            throw std::system_error(errno, std::generic_category(),
                                    "cannot create frontend test directory");
        path_ = created;
        // NOLINTNEXTLINE(concurrency-mt-unsafe) -- process environment is fixed by the test.
        if (const auto* trace_path = std::getenv("VM_FRONTEND_TEMP_TRACE")) {
            std::ofstream trace(trace_path, std::ios::app);
            trace << path_.string() << '\n';
            if (!trace) {
                std::error_code ignored;
                std::filesystem::remove_all(path_, ignored);
                path_.clear();
                throw std::runtime_error("cannot record frontend test directory");
            }
        }
    }
    TemporaryDirectory(const TemporaryDirectory&) = delete;
    TemporaryDirectory& operator=(const TemporaryDirectory&) = delete;
    ~TemporaryDirectory() {
        if (!path_.empty()) {
            std::error_code ignored;
            std::filesystem::remove_all(path_, ignored);
        }
    }
    const std::filesystem::path& path() const noexcept { return path_; }

private:
    std::filesystem::path path_;
};

vm::frontend::ResolvedConfiguration tiny_configuration() {
    const auto path = data / "minimal.toml";
    return vm::frontend::resolve_configuration(path, vm::frontend::parse_toml_configuration(path));
}

class RejectWritesAfterFirstFlush final : public std::streambuf {
public:
    [[nodiscard]] const std::string& accepted() const noexcept { return accepted_; }

protected:
    std::streamsize xsputn(const char* data, std::streamsize size) override {
        if (reject_writes_)
            return 0;
        accepted_.append(data, static_cast<std::size_t>(size));
        return size;
    }

    int_type overflow(int_type character) override {
        if (traits_type::eq_int_type(character, traits_type::eof()))
            return traits_type::not_eof(character);
        if (reject_writes_)
            return traits_type::eof();
        accepted_.push_back(traits_type::to_char_type(character));
        return character;
    }

    int sync() override {
        reject_writes_ = true;
        return 0;
    }

private:
    std::string accepted_;
    bool reject_writes_ = false;
};

vm::frontend::ResolvedConfiguration multi_configuration(vibemaquis::MultiRootMethod method,
                                                        std::size_t nroots) {
    vm::frontend::ConfigurationValues values;
    values.fcidump = "tiny_c1_four_roots.fcidump";
    values.nroots = static_cast<std::int64_t>(nroots);
    values.excited_method = std::string(vm::frontend::toml_name(method));
    if (method == vibemaquis::MultiRootMethod::state_avg) {
        values.weights = std::vector<double>(nroots, 1.0);
        for (std::size_t root = 0U; root < nroots; ++root)
            (*values.weights)[root] = static_cast<double>(root + 1U);
    }
    values.max_bond_dims = std::vector<std::int64_t>{4};
    values.max_sweeps = 6;
    values.noise = std::vector<double>{};
    values.energy_tol = 1.0e-11;
    values.discarded_weight_cutoff = 0.0;
    values.davidson_max_iterations = 32;
    values.davidson_tol = 1.0e-12;
    values.verbosity = "quiet";
    return vm::frontend::resolve_configuration(data / "minimal_sequential.toml", values);
}

// Compare all scientific record fields, allowing rounding from checkpoint reconstruction.
void same_records(const YAML::Node& actual, const YAML::Node& expected) {
    REQUIRE(actual.Type() == expected.Type());
    if (expected.IsMap()) {
        REQUIRE(actual.size() == expected.size());
        for (const auto& field : expected) {
            const auto key = field.first.as<std::string>();
            INFO(key);
            if (key != "wall_seconds")
                same_records(actual[key], field.second);
        }
    } else if (expected.IsSequence()) {
        REQUIRE(actual.size() == expected.size());
        for (std::size_t index = 0U; index < expected.size(); ++index)
            same_records(actual[index], expected[index]);
    } else if (expected.IsScalar()) {
        double number = 0.0;
        if (YAML::convert<double>::decode(expected, number))
            REQUIRE(actual.as<double>() == Catch::Approx(number).margin(1.0e-10));
        else
            REQUIRE(actual.as<std::string>() == expected.as<std::string>());
    }
}

void exit_after_sweep(vm::frontend::ResolvedConfiguration config, std::size_t last_sweep) {
    const auto child = ::fork();
    REQUIRE(child >= 0);
    if (child == 0) {
        std::ostringstream progress;
        (void)vm::frontend::execute_configuration(config, progress, [&](std::string_view event) {
            const auto node = YAML::Load(std::string(event));
            if ((node["stage"].as<std::string>() == "sweep_complete" ||
                 node["stage"].as<std::string>() == "state_avg_sweep_complete") &&
                node["sweep_index"].as<std::size_t>() == last_sweep)
                ::_exit(73);
        });
        ::_exit(74);
    }
    int status = 0;
    REQUIRE(::waitpid(child, &status, 0) == child);
    REQUIRE(WIFEXITED(status));
    REQUIRE(WEXITSTATUS(status) == 73);
}

} // namespace

TEST_CASE("warm-up record survives a checkpoint before single-root sweeps and skips on restart",
          "[frontend][persistence][warmup]") {
    TemporaryDirectory directory;
    auto config = tiny_configuration();
    config.opts.warmup_roots = 2U;
    config.opts.warmup_sweeps = GENERATE(1U, 4U);
    config.opts.warmup_bond_dim = 4U;
    config.opts.max_sweeps = 4U;
    config.opts.noise.clear();
    config.opts.execution.cpu_threads = 1U;
    config.result_yaml = directory.path() / "result.yaml";
    config.opts.chkp.output = directory.path() / "state.h5";
    const auto child = ::fork();
    REQUIRE(child >= 0);
    if (child == 0) {
        std::ostringstream progress;
        (void)vm::frontend::execute_configuration(config, progress, [&](std::string_view event) {
            if (YAML::Load(std::string(event))["stage"].as<std::string>() == "warmup_complete")
                ::_exit(73);
        });
        ::_exit(74);
    }
    int status = 0;
    REQUIRE(::waitpid(child, &status, 0) == child);
    REQUIRE(WIFEXITED(status));
    REQUIRE(WEXITSTATUS(status) == 73);
    const auto initial = YAML::LoadFile(config.result_yaml->string());
    REQUIRE(initial["warmup"]["sweeps"].size() == config.opts.warmup_sweeps);
    REQUIRE(initial["roots"][0]["sweeps"].size() == 0U);
    config.opts.chkp.restart = config.opts.chkp.output;
    std::vector<std::string> stages;
    std::ostringstream progress;
    const auto result =
        vm::frontend::execute_configuration(config, progress, [&](std::string_view event) {
            stages.push_back(YAML::Load(std::string(event))["stage"].as<std::string>());
        });
    INFO(result.message);
    REQUIRE(result.status == vibemaquis::Status::converged);
    REQUIRE(result.restart == vibemaquis::RestartKind::continued);
    REQUIRE(result.warmup);
    REQUIRE(result.warmup->sweeps.size() == config.opts.warmup_sweeps);
    REQUIRE(std::find(stages.begin(), stages.end(), "warmup_begin") == stages.end());
    REQUIRE(std::find(stages.begin(), stages.end(), "state_avg_begin") == stages.end());
    const auto final = YAML::LoadFile(config.result_yaml->string());
    REQUIRE(YAML::Dump(final["warmup"]) == YAML::Dump(initial["warmup"]));
    REQUIRE(final["roots"][0]["sweeps"][0]["sweep_index"].as<std::size_t>() == 0U);
    REQUIRE(progress.str().find("Warm-up:") != std::string::npos);
    // Repeating the restart after completed main sweeps also keeps exactly one warm-up.
    const auto again = vm::frontend::execute_configuration(config, progress);
    REQUIRE(again.status == vibemaquis::Status::converged);
    REQUIRE(YAML::Dump(YAML::LoadFile(config.result_yaml->string())["warmup"]) ==
            YAML::Dump(initial["warmup"]));
}

TEST_CASE("restart without warm-up history skips a newly requested warm-up",
          "[frontend][persistence][warmup]") {
    TemporaryDirectory directory;
    auto config = tiny_configuration();
    config.opts.chkp.output = directory.path() / "plain.h5";
    config.opts.execution.cpu_threads = 1U;
    std::ostringstream progress;
    REQUIRE(vm::frontend::execute_configuration(config, progress).status ==
            vibemaquis::Status::converged);
    config.opts.chkp.restart = config.opts.chkp.output;
    config.opts.warmup_roots = 2U;
    const auto restarted = vm::frontend::execute_configuration(config, progress);
    REQUIRE(restarted.status == vibemaquis::Status::converged);
    REQUIRE_FALSE(restarted.warmup);
}

TEST_CASE("result YAML survives process exit at a complete sweep", "[frontend][persistence]") {
    TemporaryDirectory directory;
    const auto yaml_path = directory.path() / "result.yaml";
    const auto checkpoint_path = directory.path() / "state.h5";
    const auto child = ::fork();
    REQUIRE(child >= 0);
    if (child == 0) {
        auto config = tiny_configuration();
        config.opts.max_sweeps = 4U;
        config.opts.noise.clear();
        config.opts.execution.cpu_threads = 1U;
        config.result_yaml = yaml_path;
        config.opts.chkp.output = checkpoint_path;
        std::ostringstream progress;
        (void)vm::frontend::execute_configuration(config, progress, [&](std::string_view event) {
            const auto node = YAML::Load(std::string(event));
            if (node["stage"] && node["stage"].as<std::string>() == "sweep_complete" &&
                node["sweep_index"].as<std::size_t>() == 1U)
                ::_exit(73);
        });
        ::_exit(74);
    }
    int status = 0;
    REQUIRE(::waitpid(child, &status, 0) == child);
    REQUIRE(WIFEXITED(status));
    REQUIRE(WEXITSTATUS(status) == 73);
    REQUIRE(std::filesystem::exists(yaml_path));
    const auto record = YAML::LoadFile(yaml_path.string());
    REQUIRE(record["status"].as<std::string>() == "running");
    REQUIRE(record["roots"][0]["sweeps"].size() == 2U);
    REQUIRE(record["roots"][0]["updates"].size() == 2U);
    REQUIRE(record["timing"]["update_phases"].size() == 2U);
    REQUIRE(record["roots"][0]["updates"][0]["retained_full_bond_dimension"]);
    const auto file = H5Fopen(checkpoint_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    REQUIRE(file >= 0);
    const auto dataset = H5Dopen2(file, "restart/next_sweep", H5P_DEFAULT);
    REQUIRE(dataset >= 0);
    std::uint64_t next_sweep = 0;
    REQUIRE(H5Dread(dataset, H5T_NATIVE_UINT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, &next_sweep) >= 0);
    REQUIRE(H5Dclose(dataset) >= 0);
    REQUIRE(H5Fclose(file) >= 0);
    REQUIRE(next_sweep == record["roots"][0]["sweeps"].size());
}

TEST_CASE("result YAML commits complete sweeps without a checkpoint", "[frontend][persistence]") {
    TemporaryDirectory directory;
    auto config = tiny_configuration();
    config.opts.max_sweeps = 4U;
    config.opts.noise.clear();
    config.opts.execution.cpu_threads = 1U;
    config.result_yaml = directory.path() / "result.yaml";
    exit_after_sweep(config, 1U);
    const auto record = YAML::LoadFile(config.result_yaml->string());
    REQUIRE(record["status"].as<std::string>() == "running");
    REQUIRE(record["roots"][0]["sweeps"].size() == 2U);
    REQUIRE(record["roots"][0]["updates"].size() == 2U);
    REQUIRE(record["timing"]["update_phases"].size() == 2U);
}

TEST_CASE("restart chains preserve every result sweep and update", "[frontend][persistence]") {
    TemporaryDirectory directory;
    auto config = tiny_configuration();
    config.opts.max_sweeps = 4U;
    config.opts.noise.clear();
    config.opts.execution.cpu_threads = 1U;
    config.result_yaml = directory.path() / "uninterrupted.yaml";
    std::ostringstream progress;
    (void)vm::frontend::execute_configuration(config, progress);
    const auto uninterrupted = YAML::LoadFile(config.result_yaml->string());
    REQUIRE(uninterrupted["roots"][0]["sweeps"].size() == 4U);

    config.result_yaml = directory.path() / "first.yaml";
    config.opts.chkp.output = directory.path() / "state.h5";
    exit_after_sweep(config, 1U);
    const auto first = YAML::LoadFile(config.result_yaml->string());
    config.opts.chkp.restart = config.opts.chkp.output;
    config.result_yaml = directory.path() / "second.yaml";
    exit_after_sweep(config, 2U);
    const auto second = YAML::LoadFile(config.result_yaml->string());
    REQUIRE(second["status"].as<std::string>() == "running");
    REQUIRE(second["roots"][0]["sweeps"].size() == 3U);
    config.result_yaml = directory.path() / "final.yaml";
    (void)vm::frontend::execute_configuration(config, progress);
    const auto final = YAML::LoadFile(config.result_yaml->string());
    REQUIRE(final["status"].as<std::string>() == "converged");
    REQUIRE(final["roots"][0]["sweeps"].size() == 4U);
    REQUIRE(final["roots"][0]["updates"].size() == 4U);
    REQUIRE(final["timing"]["update_phases"].size() == 4U);
    REQUIRE(final["timing"]["segments"].size() == 3U);
    for (std::size_t sweep = 0U; sweep < 4U; ++sweep) {
        REQUIRE(final["roots"][0]["sweeps"][sweep]["sweep_index"].as<std::size_t>() == sweep);
        REQUIRE(final["roots"][0]["updates"][sweep]["sweep_index"].as<std::size_t>() == sweep);
    }
    for (const auto* key : {"sweeps", "updates"})
        same_records(final["roots"][0][key], uninterrupted["roots"][0][key]);
    for (std::size_t sweep = 0U; sweep < 2U; ++sweep)
        REQUIRE(YAML::Dump(final["timing"]["update_phases"][sweep]) ==
                YAML::Dump(first["timing"]["update_phases"][sweep]));
    REQUIRE(YAML::Dump(final["timing"]["update_phases"][2]) ==
            YAML::Dump(second["timing"]["update_phases"][2]));
}

TEST_CASE("nonwriting restart ranks skip result serialization", "[frontend][persistence]") {
    TemporaryDirectory directory;
    auto config = tiny_configuration();
    config.opts.max_sweeps = 1U;
    config.opts.execution.cpu_threads = 1U;
    config.opts.chkp.output = directory.path() / "state.h5";
    std::ostringstream progress;
    (void)vm::frontend::execute_configuration(config, progress);
    config.opts.chkp.restart = config.opts.chkp.output;
    config.opts.max_sweeps = 2U;
    config.result_yaml = directory.path() / "nonwriter.yaml";
    config.writes = false;
    std::string serialized;
    const auto result = vm::frontend::execute_configuration(config, progress, {}, &serialized);
    REQUIRE(vibemaquis::published(result.status));
    REQUIRE(result.operation
                .seconds[static_cast<std::size_t>(vibemaquis::OperationPhase::result_output)] ==
            0.0);
    REQUIRE(serialized.empty());
    REQUIRE_FALSE(std::filesystem::exists(*config.result_yaml));
}

TEST_CASE("completed sweep limits carry result history into a restart", "[frontend][persistence]") {
    TemporaryDirectory directory;
    auto config = tiny_configuration();
    config.opts.noise.clear();
    config.opts.execution.cpu_threads = 1U;
    config.opts.max_sweeps = 4U;
    std::ostringstream progress;
    std::string full;
    (void)vm::frontend::execute_configuration(config, progress, {}, &full);
    config.opts.max_sweeps = 2U;
    config.opts.chkp.output = directory.path() / "state.h5";
    std::string first;
    const auto stopped = vm::frontend::execute_configuration(config, progress, {}, &first);
    REQUIRE(stopped.status == vibemaquis::Status::max_sweeps);
    REQUIRE(YAML::Load(first)["roots"][0]["sweeps"].size() == 2U);
    config.opts.max_sweeps = 4U;
    config.opts.chkp.restart = config.opts.chkp.output;
    std::string final;
    (void)vm::frontend::execute_configuration(config, progress, {}, &final);
    const auto record = YAML::Load(final);
    REQUIRE(record["roots"][0]["sweeps"].size() == 4U);
    REQUIRE(record["timing"]["segments"].size() == 2U);
    for (const auto* key : {"sweeps", "updates"})
        same_records(record["roots"][0][key], YAML::Load(full)["roots"][0][key]);
}

TEST_CASE("multi-root restarts preserve result history", "[frontend][persistence]") {
    auto method = vibemaquis::MultiRootMethod::state_avg;
    SECTION("sequential") {
        method = vibemaquis::MultiRootMethod::sequential;
    }
    SECTION("state average") {
        method = vibemaquis::MultiRootMethod::state_avg;
    }
    TemporaryDirectory directory;
    auto config = multi_configuration(method, 2U);
    config.opts.execution.cpu_threads = 1U;
    config.opts.davidson_tol = 1.0e-5;
    config.opts.davidson_max_iterations = 1000U;
    std::ostringstream progress;
    std::string full;
    (void)vm::frontend::execute_configuration(config, progress, {}, &full);
    const auto uninterrupted = YAML::Load(full);
    REQUIRE(uninterrupted["status"].as<std::string>() == "converged");
    config.result_yaml = directory.path() / "first.yaml";
    config.opts.chkp.output = directory.path() / "state.h5";
    exit_after_sweep(config, 1U);
    config.opts.chkp.restart = config.opts.chkp.output;
    config.result_yaml = directory.path() / "final.yaml";
    (void)vm::frontend::execute_configuration(config, progress);
    const auto final = YAML::LoadFile(config.result_yaml->string());
    REQUIRE(final["status"].as<std::string>() == "converged");
    REQUIRE(final["timing"]["segments"].size() == 2U);
    for (std::size_t root = 0U; root < 2U; ++root)
        for (const auto* key : {"sweeps", "updates"})
            same_records(final["roots"][root][key], uninterrupted["roots"][root][key]);
}

TEST_CASE("unified frontend execution restores callbacks on success failure and reuse",
          "[frontend][run]") {
    auto config = tiny_configuration();
    int original_calls = 0;
    config.opts.progress_callback = [&](const auto&) { ++original_calls; };
    std::ostringstream progress;

    const auto first = vm::frontend::execute_configuration(config, progress);
    REQUIRE(first.status == vibemaquis::Status::converged);
    REQUIRE(first.roots.size() == 1U);
    REQUIRE(first.roots.front().wf.has_value());
    REQUIRE(original_calls == 0);
    REQUIRE(config.opts.progress_callback);
    config.opts.progress_callback(vibemaquis::PreflightCompleteProgress{1U, {}});
    REQUIRE(original_calls == 1);

    const auto second = vm::frontend::execute_configuration(config, progress);
    REQUIRE(second.status == first.status);
    REQUIRE(second.roots.front().energy == first.roots.front().energy);
    config.opts.progress_callback(vibemaquis::PreflightCompleteProgress{1U, {}});
    REQUIRE(original_calls == 2);

    const TemporaryDirectory directory;
    config.result_yaml = directory.path() / "missing" / "result.yaml";
    REQUIRE_THROWS_AS(vm::frontend::execute_configuration(config, progress),
                      vm::frontend::FrontendIoError);
    REQUIRE(config.opts.progress_callback);
}

TEST_CASE("resolved FCIDUMP snapshot survives callback-aborted scalar and multi-root retries",
          "[frontend][run][input][progress]") {
    for (const std::size_t nroots : {1U, 2U}) {
        CAPTURE(nroots);
        const TemporaryDirectory directory;
        const auto source = directory.path() / "source.fcidump";
        std::filesystem::copy_file(data / "tiny_c1_four_roots.fcidump", source);
        vm::frontend::ConfigurationValues values;
        values.fcidump = source.filename().string();
        values.nroots = static_cast<std::int64_t>(nroots);
        values.max_bond_dims = std::vector<std::int64_t>{4};
        values.max_sweeps = 6;
        values.noise = std::vector<double>{};
        values.energy_tol = 1.0e-11;
        values.discarded_weight_cutoff = 0.0;
        values.davidson_max_iterations = 32;
        values.davidson_tol = 1.0e-12;
        values.verbosity = "quiet";
        auto config = vm::frontend::resolve_configuration(directory.path() / "input.toml", values);
        std::ostringstream progress;
        const auto failed =
            vm::frontend::execute_configuration(config, progress, [&](std::string_view) {
                std::filesystem::remove(source);
                throw std::runtime_error("abort after source removal");
            });
        REQUIRE(failed.status == vibemaquis::Status::runtime_failed);
        REQUIRE_FALSE(std::filesystem::exists(source));

        const auto retry = vm::frontend::execute_configuration(config, progress);
        INFO(retry.message);
        REQUIRE(vibemaquis::succeeded(retry.status));
        REQUIRE(retry.roots.size() == nroots);
    }
}

namespace {
// Reads a whole float64 dataset of an HDF5 file.
std::vector<double> read_dataset(const std::filesystem::path& path, const char* name) {
    const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    REQUIRE(file >= 0);
    const hid_t dataset = H5Dopen2(file, name, H5P_DEFAULT);
    REQUIRE(dataset >= 0);
    const hid_t space = H5Dget_space(dataset);
    std::vector<double> values(static_cast<std::size_t>(H5Sget_simple_extent_npoints(space)));
    REQUIRE(H5Dread(dataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()) >= 0);
    REQUIRE(H5Sclose(space) >= 0);
    REQUIRE(H5Dclose(dataset) >= 0);
    REQUIRE(H5Fclose(file) >= 0);
    return values;
}
std::vector<hsize_t> dataset_shape(const std::filesystem::path& path, const char* name) {
    const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    REQUIRE(file >= 0);
    const hid_t dataset = H5Dopen2(file, name, H5P_DEFAULT);
    REQUIRE(dataset >= 0);
    const hid_t space = H5Dget_space(dataset);
    const int rank = H5Sget_simple_extent_ndims(space);
    REQUIRE(rank >= 0);
    std::vector<hsize_t> shape(static_cast<std::size_t>(rank));
    REQUIRE(H5Sget_simple_extent_dims(space, shape.data(), nullptr) >= 0);
    REQUIRE(H5Sclose(space) >= 0);
    REQUIRE(H5Dclose(dataset) >= 0);
    REQUIRE(H5Fclose(file) >= 0);
    return shape;
}
std::string read_text_dataset(const std::filesystem::path& path, const char* name) {
    const auto file = H5Fopen(path.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    REQUIRE(file >= 0);
    const auto dataset = H5Dopen2(file, name, H5P_DEFAULT);
    REQUIRE(dataset >= 0);
    const auto type = H5Dget_type(dataset);
    REQUIRE(type >= 0);
    std::vector<char> bytes(H5Tget_size(type), '\0');
    REQUIRE(H5Dread(dataset, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, bytes.data()) >= 0);
    REQUIRE(H5Tclose(type) >= 0);
    REQUIRE(H5Dclose(dataset) >= 0);
    REQUIRE(H5Fclose(file) >= 0);
    return bytes.data();
}
bool has_group(const std::filesystem::path& path, const char* name) {
    const auto file = H5Fopen(path.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    REQUIRE(file >= 0);
    const auto found = H5Lexists(file, name, H5P_DEFAULT);
    REQUIRE(found >= 0);
    REQUIRE(H5Fclose(file) >= 0);
    return found > 0;
}
} // namespace

namespace {
vm::frontend::ResolvedConfiguration h4_measurement_configuration(std::int64_t nroots = 1) {
    vm::frontend::ConfigurationValues values;
    values.fcidump = "../h4_square_r2.0.fcidump";
    values.nroots = nroots;
    values.max_bond_dims = std::vector<std::int64_t>{16};
    values.max_sweeps = 24;
    values.noise = std::vector<double>{};
    values.stability_check = false;
    values.cpu_threads = 1;
    values.energy_tol = 1.0e-10;
    // Tight tolerance for numerical comparison against public measurements.
    values.davidson_tol = 1.0e-12;
    values.orbital_order = std::vector<std::int64_t>{2, 0, 3, 1};
    values.verbosity = "quiet";
    return vm::frontend::resolve_configuration(data / "minimal.toml", values);
}
} // namespace

TEST_CASE("explicit diagonal selectors publish only selected ranks with H4 public API parity",
          "[frontend][run][rdm][measurements]") {
    const auto selector = GENERATE("rdm1", "rdm2", "rdm12", "rdm3", "rdm3_fock");
    const TemporaryDirectory directory;
    auto config = h4_measurement_configuration();
    config.measurements_output = directory.path() / "selected.h5";
    const std::string selected(selector);
    config.measure_rdm1 = selected == "rdm1";
    config.measure_rdm2 = selected == "rdm2";
    config.measure_rdm12 = selected == "rdm12";
    config.measure_rdm3 = selected == "rdm3";
    config.measure_rdm3_fock = selected == "rdm3_fock";
    if (config.measure_rdm3_fock)
        config.fock_diagonal = {-0.6, -0.2, 0.1, 0.4};
    std::ostringstream progress;
    std::string serialized;
    const auto result = vm::frontend::execute_configuration(config, progress, {}, &serialized);
    REQUIRE(result.status == vibemaquis::Status::converged);
    const auto& file = *config.measurements_output;
    const auto& wf = *result.roots[0].wf;
    REQUIRE(has_group(file, "rdm1") == (selected == "rdm1" || selected == "rdm12"));
    REQUIRE(has_group(file, "rdm2") == (selected == "rdm2" || selected == "rdm12"));
    REQUIRE(has_group(file, "rdm3") == (selected == "rdm3" || selected == "rdm3_fock"));
    REQUIRE(has_group(file, "rdm3_fock") == (selected == "rdm3_fock"));
    for (const auto name : {"orb_q_info", "trdm12", "trdm3", "trdm3_fock", "rdm", "pt2"})
        REQUIRE_FALSE(has_group(file, name));
    REQUIRE(read_dataset(file, "orbital_order") == std::vector<double>{2, 0, 3, 1});
    REQUIRE(read_text_dataset(file, "orbital_axes") == "original_fcidump");
    REQUIRE(read_text_dataset(file, "spin_convention") == "spin_summed");
    const auto compare = [&](const char* path, auto values) {
        const auto actual = read_dataset(file, path);
        REQUIRE(actual.size() == values.size());
        for (std::size_t i = 0; i < values.size(); ++i)
            REQUIRE(actual[i] == Catch::Approx(values[i]).margin(1e-12));
    };
    if (selected == "rdm1" || selected == "rdm12") {
        const auto expected = vibemaquis::rdm1(wf);
        compare("rdm1/values", expected.values());
        REQUIRE(dataset_shape(file, "rdm1/values") == std::vector<hsize_t>{1, 4, 4});
        const auto values = read_dataset(file, "rdm1/values");
        double trace = 0;
        for (std::size_t p = 0; p < 4; ++p)
            trace += values[p * 4 + p];
        REQUIRE(trace == Catch::Approx(4).margin(1e-10));
    }
    if (selected == "rdm2" || selected == "rdm12") {
        const auto expected = vibemaquis::rdm2(wf);
        compare("rdm2/values", expected.values());
        REQUIRE(dataset_shape(file, "rdm2/values") == std::vector<hsize_t>{1, 4, 4, 4, 4});
    }
    if (selected == "rdm3" || selected == "rdm3_fock") {
        const auto expected = vibemaquis::rdm3(wf);
        compare("rdm3/values", expected.values());
        REQUIRE(dataset_shape(file, "rdm3/values") ==
                std::vector<hsize_t>{1, vibemaquis::PackedRDM3::packed_size(4)});
        REQUIRE(
            std::ranges::any_of(expected.values(), [](double x) { return std::abs(x) > 1e-3; }));
        REQUIRE(read_text_dataset(file, "rdm3/packing") == "symmetric_three_pairs");
        REQUIRE(read_dataset(file, "rdm3/dense_shape") == std::vector<double>(6, 4));
        double trace = 0;
        const auto packed = read_dataset(file, "rdm3/values");
        for (std::size_t p = 0; p < 4; ++p)
            for (std::size_t q = 0; q < 4; ++q)
                for (std::size_t r = 0; r < 4; ++r)
                    trace += packed[vibemaquis::PackedRDM3::packed_offset(4, p, p, q, q, r, r)];
        REQUIRE(trace == Catch::Approx(24).margin(1e-9));
    }
    if (selected == "rdm3_fock") {
        const auto expected = vibemaquis::rdm3_fock(wf, config.fock_diagonal);
        compare("rdm3_fock/values", expected.fock_contracted_rdm4.values());
        REQUIRE(std::ranges::any_of(expected.fock_contracted_rdm4.values(),
                                    [](double x) { return std::abs(x) > 1e-3; }));
        REQUIRE(read_dataset(file, "rdm3_fock/rdm3_rows") == std::vector<double>{0});
        REQUIRE(read_text_dataset(file, "rdm3_fock/rdm3_dataset") == "/rdm3/values");
    }
    const auto measure = YAML::Load(serialized)["configuration"]["measure"];
    REQUIRE(measure[selected].as<bool>());
    const auto hdf5_config = YAML::Load(read_text_dataset(file, "configuration_json"));
    REQUIRE(hdf5_config["measure"][selected].as<bool>());
    REQUIRE_FALSE(measure["rdm"]);
    REQUIRE_FALSE(measure["pt2"]);
    REQUIRE_FALSE(measure["transitions"]);
}

TEST_CASE("unified frontend writes every root's energy and dense and transition RDMs",
          "[frontend][run][rdm][measurements]") {
    const TemporaryDirectory directory;
    auto config = multi_configuration(vibemaquis::MultiRootMethod::state_avg, 3U);
    config.measurements_output = directory.path() / "roots.rdm.h5";
    config.measure_rdm12 = true;
    config.measure_trdm12 = {{0U, 1U}, {0U, 2U}, {1U, 2U}};
    std::ostringstream progress;
    const auto result = vm::frontend::execute_configuration(config, progress);
    REQUIRE(result.status == vibemaquis::Status::converged);
    const auto energies = read_dataset(*config.measurements_output, "rdm1/energies");
    const auto one = read_dataset(*config.measurements_output, "rdm1/values");
    const auto two = read_dataset(*config.measurements_output, "rdm2/values");
    const auto norb = result.input.nsites;
    REQUIRE(energies.size() == 3U);
    REQUIRE(one.size() == 3U * norb * norb);
    REQUIRE(two.size() == 3U * norb * norb * norb * norb);
    for (std::size_t root = 0U; root < 3U; ++root) {
        CAPTURE(root);
        REQUIRE(energies[root] == *result.roots[root].energy);
        const auto expected = vibemaquis::rdm12(*result.roots[root].wf);
        const auto rdm1 = expected.rdm1.values();
        const auto rdm2 = expected.rdm2.values();
        // Measured in one sweep call for all roots: equal up to summation order.
        for (std::size_t i = 0U; i < rdm1.size(); ++i)
            REQUIRE(one[root * rdm1.size() + i] == Catch::Approx(rdm1[i]).margin(1e-12));
        for (std::size_t i = 0U; i < rdm2.size(); ++i)
            REQUIRE(two[root * rdm2.size() + i] == Catch::Approx(rdm2[i]).margin(1e-12));
    }

    // The transition 1- and 2-RDMs of the requested pairs.
    REQUIRE(read_dataset(*config.measurements_output, "trdm12/pair_bra") ==
            std::vector<double>{0.0, 0.0, 1.0});
    REQUIRE(read_dataset(*config.measurements_output, "trdm12/pair_ket") ==
            std::vector<double>{1.0, 2.0, 2.0});
    const auto trdm1 = read_dataset(*config.measurements_output, "trdm12/rdm1");
    const auto trdm2 = read_dataset(*config.measurements_output, "trdm12/rdm2");
    const auto& which = config.measure_trdm12;
    for (std::size_t p = 0; p < which.size(); ++p) {
        const auto expected = vibemaquis::transition_rdm12(*result.roots[which[p].first].wf,
                                                           *result.roots[which[p].second].wf);
        const auto one = expected.rdm1.values();
        const auto two = expected.rdm2.values();
        for (std::size_t i = 0U; i < one.size(); ++i)
            REQUIRE(trdm1[p * one.size() + i] == Catch::Approx(one[i]).margin(1e-12));
        for (std::size_t i = 0U; i < two.size(); ++i)
            REQUIRE(trdm2[p * two.size() + i] == Catch::Approx(two[i]).margin(1e-12));
    }

    // A run stopped at max_sweeps publishes its last sweep's densities.
    config.measurements_output = directory.path() / "stopped.rdm.h5";
    config.opts.max_sweeps = 1U;
    REQUIRE(vm::frontend::execute_configuration(config, progress).status ==
            vibemaquis::Status::max_sweeps);
    REQUIRE(std::filesystem::exists(*config.measurements_output));
}

TEST_CASE("unified frontend writes packed CASPT2 densities", "[frontend][run][rdm][measurements]") {
    const TemporaryDirectory directory;
    auto config = multi_configuration(vibemaquis::MultiRootMethod::state_avg, 3U);
    const auto norb = config.source_norb;
    config.measurements_output = directory.path() / "pt2.h5";
    config.measure_rdm3_fock = true;
    config.measure_rdm12 = true;
    config.measure_rdm3 = true; // overlapping tuple outputs must be stored only once
    config.measure_orb_q_info = true;
    config.opts.chkp.output = directory.path() / "wavefunctions.h5";
    config.measure_roots = {2U, 0U};
    config.fock_diagonal = {-0.6, 0.1, 0.4};
    REQUIRE(config.fock_diagonal.size() == norb);
    std::ostringstream progress;
    const auto result = vm::frontend::execute_configuration(config, progress);
    REQUIRE(result.status == vibemaquis::Status::converged);
    const auto packed_size = vibemaquis::PackedRDM3::packed_size(norb);
    REQUIRE(std::filesystem::exists(*config.opts.chkp.output));
    REQUIRE(read_dataset(*config.measurements_output, "rdm1/roots") ==
            std::vector<double>{2.0, 0.0});
    REQUIRE(read_dataset(*config.measurements_output, "orb_q_info/roots") ==
            std::vector<double>{2.0, 0.0});
    REQUIRE(read_text_dataset(*config.measurements_output, "rdm1/state") == "run");
    REQUIRE(read_text_dataset(*config.measurements_output, "rdm3_fock/state") == "run");
    REQUIRE(read_text_dataset(*config.measurements_output, "orb_q_info/state") == "run");
    REQUIRE(read_text_dataset(*config.measurements_output, "orb_q_info/convention") ==
            "su2_multiplet_average");
    const auto s1 = read_dataset(*config.measurements_output, "orb_q_info/s1");
    const auto s2 = read_dataset(*config.measurements_output, "orb_q_info/s2");
    const auto mi = read_dataset(*config.measurements_output, "orb_q_info/mutual_info");
    const auto order = read_dataset(*config.measurements_output, "orb_q_info/fiedler_order");
    REQUIRE(s1.size() == 2U * norb);
    REQUIRE(s2.size() == 2U * norb * norb);
    REQUIRE(mi.size() == s2.size());
    REQUIRE(order.size() == s1.size());
    REQUIRE(progress.str().find("Measurements:") != std::string::npos);
    REQUIRE(read_dataset(*config.measurements_output, "norb") == std::vector<double>{double(norb)});
    REQUIRE(read_dataset(*config.measurements_output, "rdm3_fock/roots") ==
            std::vector<double>{2.0, 0.0});
    REQUIRE(read_dataset(*config.measurements_output, "rdm3_fock/fock_diagonal") ==
            config.fock_diagonal);
    const auto energies = read_dataset(*config.measurements_output, "rdm3_fock/energies");
    const auto g1 = read_dataset(*config.measurements_output, "rdm1/values");
    const auto g2 = read_dataset(*config.measurements_output, "rdm2/values");
    const auto g3 = read_dataset(*config.measurements_output, "rdm3/values");
    const auto f3 = read_dataset(*config.measurements_output, "rdm3_fock/values");
    REQUIRE(g1.size() == 2U * norb * norb);
    REQUIRE(g2.size() == 2U * norb * norb * norb * norb);
    REQUIRE(g3.size() == 2U * packed_size);
    REQUIRE(f3.size() == 2U * packed_size);
    for (std::size_t m = 0U; m < 2U; ++m) {
        const auto& root = result.roots[config.measure_roots[m]];
        REQUIRE(energies[m] == *root.energy);
        const auto rdms = vibemaquis::rdm12(*root.wf);
        const auto info = vibemaquis::orb_q_info(*root.wf);
        for (std::size_t i = 0U; i < norb; ++i) {
            REQUIRE(s1[m * norb + i] == Catch::Approx(info.s1().values()[i]).margin(1e-12));
            REQUIRE(order[m * norb + i] == double(info.fiedler_order()[i]));
        }
        for (std::size_t i = 0U; i < norb * norb; ++i) {
            REQUIRE(s2[m * norb * norb + i] == Catch::Approx(info.s2().values()[i]).margin(1e-12));
            REQUIRE(mi[m * norb * norb + i] ==
                    Catch::Approx(info.mutual_info().values()[i]).margin(1e-12));
        }
        const auto one = rdms.rdm1.values();
        const auto two = rdms.rdm2.values();
        // G1 and G2 come from the G3 sweep: equal up to summation order.
        for (std::size_t i = 0U; i < one.size(); ++i)
            REQUIRE(g1[m * one.size() + i] == Catch::Approx(one[i]).margin(1e-12));
        for (std::size_t i = 0U; i < two.size(); ++i)
            REQUIRE(g2[m * two.size() + i] == Catch::Approx(two[i]).margin(1e-12));
        const auto expected = vibemaquis::rdm3_fock(*root.wf, config.fock_diagonal);
        const auto three = expected.rdm3.values();
        const auto four = expected.fock_contracted_rdm4.values();
        for (std::size_t i = 0U; i < packed_size; ++i) {
            REQUIRE(g3[m * packed_size + i] == Catch::Approx(three[i]).margin(1e-12));
            REQUIRE(f3[m * packed_size + i] == Catch::Approx(four[i]).margin(1e-12));
        }
    }
}

TEST_CASE("unified measurements select orbital information alone and commit atomically",
          "[frontend][run][measurements]") {
    const TemporaryDirectory directory;
    auto config = multi_configuration(vibemaquis::MultiRootMethod::state_avg, 3U);
    config.measurements_output = directory.path() / "measurements.h5";
    config.measure_rdm12 = false;
    config.measure_orb_q_info = true;
    config.measure_roots = {1U};
    std::ostringstream progress;
    REQUIRE(vm::frontend::execute_configuration(config, progress).status ==
            vibemaquis::Status::converged);
    REQUIRE(has_group(*config.measurements_output, "orb_q_info"));
    REQUIRE_FALSE(has_group(*config.measurements_output, "rdm1"));
    REQUIRE_FALSE(has_group(*config.measurements_output, "rdm3"));
    REQUIRE_FALSE(has_group(*config.measurements_output, "pt2"));
    REQUIRE(read_dataset(*config.measurements_output, "orb_q_info/roots") ==
            std::vector<double>{1.0});
    const auto before = read_dataset(*config.measurements_output, "orb_q_info/s1");
    // A failure in any requested measurement keeps the previous complete file.
    config.measure_rdm3_fock = true;
    config.fock_diagonal = {0.1};
    REQUIRE_THROWS_WITH(vm::frontend::execute_configuration(config, progress),
                        Catch::Matchers::ContainsSubstring("measurement output failed"));
    REQUIRE(read_dataset(*config.measurements_output, "orb_q_info/s1") == before);
    REQUIRE_FALSE(has_group(*config.measurements_output, "pt2"));
}

TEST_CASE("frontend SVD compression matches public measurements on selected retained roots",
          "[frontend][run][measurements][compression]") {
    const bool checkpoint = GENERATE(false, true);
    const TemporaryDirectory directory;
    auto config = h4_measurement_configuration(4);
    config.opts.excited_method = vibemaquis::MultiRootMethod::state_avg;
    config.opts.davidson_tol = 1.0e-5;
    config.opts.davidson_max_iterations = 1000U;
    config.opts.execution.cpu_threads = 2U;
    config.opts.min_bond_dims = {8U}; // The SVD cap is independent of the solver floor.
    if (checkpoint)
        config.opts.chkp.output = directory.path() / "run.chkp.h5";
    config.result_yaml = directory.path() / "result.yaml";
    config.measurements_output = directory.path() / "measurements.h5";
    config.measure_rdm3_fock = true;
    config.measure_roots = {3U, 0U};
    config.fock_diagonal = {-0.6, -0.2, 0.1, 0.4};
    config.measure_rdm12 = true;
    config.measure_orb_q_info = true;
    config.measure_trdm12 = {{1U, 0U}}; // Root 1 is used only at low rank.
    config.measure_trdm3 = {{2U, 0U}, {3U, 2U}};
    config.measure_trdm3_fock = {{3U, 2U}, {0U, 2U}};
    config.measure_bond_dim = 4U; // H4 needs up to 9 multiplets: this really truncates.
    std::ostringstream human;
    std::string serialized;
    const auto result = vm::frontend::execute_configuration(config, human, {}, &serialized);
    REQUIRE(vibemaquis::published(result.status));
    const auto yaml = YAML::Load(serialized);
    for (const auto& measurement : yaml["measurement_timing"]) {
        const auto kind = measurement["kind"].as<std::string>();
        if (kind == "orb_q_info")
            continue;
        double sum = 0.0;
        for (const auto& phase : measurement["sweep_seconds"]) {
            REQUIRE(phase.second.as<double>() >= 0.0);
            sum += phase.second.as<double>();
        }
        REQUIRE(sum == Catch::Approx(measurement["wall_seconds"].as<double>()).margin(1e-9));
    }
    const auto compression = yaml["measurement_compression"];
    REQUIRE(compression.size() == 4U);
    REQUIRE(compression["method"].as<std::string>() == "svd");
    REQUIRE(compression["bond_dim"].as<std::size_t>() == 4U);
    REQUIRE(compression["roots"].as<std::vector<std::size_t>>() ==
            std::vector<std::size_t>{0U, 2U, 3U});
    REQUIRE(compression["wall_seconds"].as<double>() >= 0.0);
    for (const auto field : {"status", "restart", "message", "sweeps", "updates", "energies"})
        REQUIRE_FALSE(compression[field]);
    REQUIRE_FALSE(yaml["pt2_compression"]);
    REQUIRE(human.str().find("Measurement SVD compression: Bond Dim 4, 3 roots") !=
            std::string::npos);
    REQUIRE(human.str().find("Measurement compression: converged") == std::string::npos);
    REQUIRE(YAML::LoadFile(config.result_yaml->string())["measurement_compression"]["method"]
                .as<std::string>() == "svd");

    const auto& file = *config.measurements_output;
    const auto compare = [&](const char* path, std::size_t row, auto values) {
        const auto actual = read_dataset(file, path);
        for (std::size_t i = 0; i < values.size(); ++i)
            REQUIRE(actual[row * values.size() + i] == Catch::Approx(values[i]).margin(1e-12));
    };
    for (const auto group : {"rdm3", "rdm3_fock", "trdm3", "trdm3_fock"}) {
        REQUIRE(read_text_dataset(file, (std::string(group) + "/state").c_str()) == "compressed");
        REQUIRE(read_text_dataset(file, (std::string(group) + "/compression").c_str()) == "svd");
        REQUIRE(read_dataset(file, (std::string(group) + "/bond_dim").c_str()) ==
                std::vector<double>{4.0});
        for (const auto energy : {"energies", "bra_energies", "ket_energies"})
            REQUIRE_FALSE(has_group(file, (std::string(group) + "/" + energy).c_str()));
    }
    for (const auto group : {"rdm1", "rdm2", "trdm12", "orb_q_info"}) {
        REQUIRE(read_text_dataset(file, (std::string(group) + "/state").c_str()) == "run");
        REQUIRE_FALSE(has_group(file, (std::string(group) + "/compression").c_str()));
    }
    std::vector<vibemaquis::WF> compressed;
    for (const auto& root : result.roots)
        compressed.push_back(vibemaquis::compress(*root.wf, 4U, config.opts.execution));
    bool changed = false;
    for (std::size_t row = 0; row < config.measure_roots.size(); ++row) {
        const auto root = config.measure_roots[row];
        const auto& original = *result.roots[root].wf;
        const auto low = vibemaquis::rdm12(original);
        compare("rdm1/values", row, low.rdm1.values());
        compare("rdm2/values", row, low.rdm2.values());
        const auto info = vibemaquis::orb_q_info(original);
        compare("orb_q_info/s1", row, info.s1().values());
        const auto expected = vibemaquis::rdm3_fock(compressed[root], config.fock_diagonal);
        compare("rdm3/values", row, expected.rdm3.values());
        compare("rdm3_fock/values", row, expected.fock_contracted_rdm4.values());
        const auto full = vibemaquis::rdm3(original);
        for (std::size_t i = 0; i < full.values().size(); ++i)
            changed |= std::abs(full.values()[i] - expected.rdm3.values()[i]) > 1e-6;
        REQUIRE(read_dataset(file, "rdm3/roots")[row] == double(root));
        REQUIRE(read_dataset(file, "rdm3/source_energies")[row] == *result.roots[root].energy);
        REQUIRE(read_dataset(file, "rdm3_fock/source_energies")[row] == *result.roots[root].energy);
        REQUIRE(read_dataset(file, "rdm1/energies")[row] == *result.roots[root].energy);
        REQUIRE(yaml["roots"][root]["energy"].as<double>() == *result.roots[root].energy);
    }
    REQUIRE(changed);
    const auto low = vibemaquis::transition_rdm12(*result.roots[1].wf, *result.roots[0].wf);
    compare("trdm12/rdm1", 0, low.rdm1.values());
    compare("trdm12/rdm2", 0, low.rdm2.values());
    REQUIRE(read_dataset(file, "trdm3/pair_bra") == std::vector<double>{2, 3, 0});
    REQUIRE(read_dataset(file, "trdm3/pair_ket") == std::vector<double>{0, 2, 2});
    REQUIRE(read_dataset(file, "trdm3_fock/pair_bra") == std::vector<double>{3, 0});
    REQUIRE(read_dataset(file, "trdm3_fock/pair_ket") == std::vector<double>{2, 2});
    REQUIRE(read_dataset(file, "trdm3_fock/rdm3_rows") == std::vector<double>{1, 2});
    const std::array<std::pair<std::size_t, std::size_t>, 3> pairs{{{2, 0}, {3, 2}, {0, 2}}};
    for (std::size_t row = 0; row < pairs.size(); ++row) {
        const auto [bra, ket] = pairs[row];
        const auto expected = vibemaquis::transition_rdm3(compressed[bra], compressed[ket]);
        compare("trdm3/values", row, expected.values());
        REQUIRE(read_dataset(file, "trdm3/source_bra_energies")[row] == *result.roots[bra].energy);
        REQUIRE(read_dataset(file, "trdm3/source_ket_energies")[row] == *result.roots[ket].energy);
    }
    for (std::size_t row = 0; row < config.measure_trdm3_fock.size(); ++row) {
        const auto [bra, ket] = config.measure_trdm3_fock[row];
        const auto expected = vibemaquis::transition_rdm3_fock(compressed[bra], compressed[ket],
                                                               config.fock_diagonal);
        compare("trdm3_fock/values", row, expected.fock_contracted_rdm4.values());
        REQUIRE(read_dataset(file, "trdm3_fock/source_bra_energies")[row] ==
                *result.roots[bra].energy);
        REQUIRE(read_dataset(file, "trdm3_fock/source_ket_energies")[row] ==
                *result.roots[ket].energy);
    }
    if (checkpoint) {
        // Restart at the original controls: compression must not replace checkpoint roots.
        auto restart = config;
        restart.opts.chkp.restart = config.opts.chkp.output;
        restart.opts.chkp.output.reset();
        restart.measurements_output.reset();
        restart.result_yaml.reset();
        restart.measure_bond_dim.reset();
        const auto kept = vm::frontend::execute_configuration(restart, human);
        REQUIRE(vibemaquis::published(kept.status));
        for (std::size_t root = 0; root < result.roots.size(); ++root) {
            REQUIRE(*kept.roots[root].energy ==
                    Catch::Approx(*result.roots[root].energy).margin(1e-9));
            const auto before = vibemaquis::rdm1(*result.roots[root].wf);
            const auto after = vibemaquis::rdm1(*kept.roots[root].wf);
            for (std::size_t i = 0; i < before.values().size(); ++i)
                REQUIRE(after.values()[i] == Catch::Approx(before.values()[i]).margin(1e-8));
        }
    }
}

TEST_CASE("frontend compression and measurement failures preserve published run and files",
          "[frontend][run][measurements][compression][atomic][failure]") {
    const bool compression_fails = GENERATE(false, true);
    const TemporaryDirectory directory;
    auto config = h4_measurement_configuration();
    config.opts.davidson_tol = 1.0e-5;
    config.opts.davidson_max_iterations = 1000U;
    config.opts.chkp.output = directory.path() / "run.h5";
    config.result_yaml = directory.path() / "result.yaml";
    config.measurements_output = directory.path() / "measurements.h5";
    config.measure_rdm12 = true;
    std::ostringstream human;
    const auto baseline = vm::frontend::execute_configuration(config, human);
    REQUIRE(vibemaquis::published(baseline.status));
    const auto read_file = [](const std::filesystem::path& path) {
        std::ifstream input(path, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
    };
    const auto checkpoint_before = read_file(*config.opts.chkp.output);
    const auto measurement_before = read_file(*config.measurements_output);
    config.opts.chkp.restart = config.opts.chkp.output;
    config.opts.chkp.output.reset();
    config.measure_rdm3_fock = true;
    // Deliberately bypass resolution to exercise failures after publication of the run.
    config.measure_bond_dim = compression_fails ? 0U : 4U;
    config.fock_diagonal =
        compression_fails ? std::vector<double>{-0.6, -0.2, 0.1, 0.4} : std::vector<double>{0.1};
    std::string serialized;
    REQUIRE_THROWS_WITH(
        vm::frontend::execute_configuration(config, human, {}, &serialized),
        Catch::Matchers::ContainsSubstring(compression_fails ? "measurement SVD compression failed"
                                                             : "measurement output failed"));
    const auto yaml = YAML::Load(serialized);
    REQUIRE(yaml["status"].as<std::string>() == vibemaquis::to_string(baseline.status));
    REQUIRE(yaml["roots"][0]["energy"].as<double>() ==
            Catch::Approx(*baseline.roots[0].energy).margin(1e-9));
    REQUIRE(yaml["roots"][0]["wf_available"].as<bool>());
    REQUIRE(read_file(*config.result_yaml) == serialized);
    REQUIRE(read_file(*config.opts.chkp.restart) == checkpoint_before);
    REQUIRE(read_file(*config.measurements_output) == measurement_before);
    if (compression_fails)
        REQUIRE_FALSE(yaml["measurement_compression"]);
    else {
        REQUIRE(yaml["measurement_compression"]["method"].as<std::string>() == "svd");
        REQUIRE_FALSE(yaml["measurement_compression"]["status"]);
    }
}

TEST_CASE("unified frontend reports the extrapolation in the console and the result YAML",
          "[frontend][run][extrapolation]") {
    vm::frontend::ConfigurationValues values;
    values.fcidump = "../c2-ccpvdz-cas88.fcidump";
    values.max_bond_dims = std::vector<std::int64_t>{16, 40};
    values.max_sweeps = 60;
    values.energy_tol = 1.0e-6;
    values.noise = std::vector<double>{1.0e-3, 1.0e-4};
    values.cpu_threads = 2;
    values.extrapolate_bond_dims = std::vector<std::int64_t>{32, 24};
    values.verbosity = "sweep";
    auto config = vm::frontend::resolve_configuration(data / "minimal.toml", values);
    std::ostringstream human;
    std::string serialized;
    const auto result = vm::frontend::execute_configuration(config, human, {}, &serialized);
    REQUIRE(result.status == vibemaquis::Status::converged);
    const auto yaml = YAML::Load(serialized);
    REQUIRE(yaml["configuration"]["dmrg"]["extrapolate"].as<std::vector<std::size_t>>() ==
            std::vector<std::size_t>{32U, 24U});
    const auto extrapolation = yaml["roots"][0]["extrapolation"];
    REQUIRE(extrapolation["source"].as<std::string>() == "explicit");
    REQUIRE(extrapolation["complete"].as<bool>());
    REQUIRE(extrapolation["points"].size() == 3U);
    REQUIRE(extrapolation["points"][1]["bond_dim"].as<std::size_t>() == 32U);
    REQUIRE(extrapolation["energy"].as<double>() == *result.roots.front().extrapolation->energy);
    const auto text = human.str();
    for (const auto* expected :
         {"Extrapolation: Bond Dim 32, 24  (from Bond Dim 40)", "  Bond Dim    32  ",
          " extrapolation\n", "Extrapolation   E = E0 + slope × discarded",
          "  Bond Dim  Max Discarded", "  E0 = "}) {
        INFO(expected);
        REQUIRE(text.find(expected) != std::string::npos);
    }
}

TEST_CASE("unified frontend orders orbitals by the Fiedler vector of a pre-run",
          "[frontend][run][fiedler]") {
    const TemporaryDirectory directory;
    vm::frontend::ConfigurationValues values;
    values.fcidump = "../h4_square_r2.0.fcidump";
    values.nroots = 3;
    values.excited_method = "state_avg";
    values.weights = std::vector<double>{1.0, 2.0, 1.0};
    values.max_bond_dims = std::vector<std::int64_t>{16};
    // A floor above the pre-run's cap, which the pre-run lowers to its cap.
    values.min_bond_dims = std::vector<std::int64_t>{8};
    values.max_sweeps = 12;
    values.noise = std::vector<double>{1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5};
    values.stability_check = false;
    values.energy_tol = 1.0e-10;
    values.davidson_tol = 1.0e-12;
    values.verbosity = "quiet";
    values.fiedler_order = true;
    values.fiedler_bond_dim = 4;
    const auto resolve = [&](const vm::frontend::ConfigurationValues& v) {
        return vm::frontend::resolve_configuration(data / "minimal_sequential.toml", v);
    };

    // The documented pre-run: input order, the first two noise amplitudes, no stability check,
    // stopped by its first round-trip check; then the weighted mutual information's Fiedler order.
    auto pre = resolve(values).opts;
    pre.max_bond_dims = {4U};
    pre.min_bond_dims = {4U};
    pre.noise.resize(2U);
    pre.stability_check = false;
    pre.energy_tol = std::numeric_limits<double>::max();
    pre.max_sweeps = 8U;
    const auto prerun = vibemaquis::run(pre);
    REQUIRE(prerun.status == vibemaquis::Status::converged);
    REQUIRE(prerun.roots.front().sweeps.size() == 6U);
    const std::size_t l = prerun.input.nsites;
    std::vector<double> mutual(l * l, 0.0);
    const std::array<double, 3> weights{0.25, 0.5, 0.25};
    for (std::size_t root = 0; root < 3U; ++root) {
        const auto information = vibemaquis::orb_q_info(*prerun.roots[root].wf);
        const auto values_mi = information.mutual_info().values();
        for (std::size_t i = 0; i < mutual.size(); ++i)
            mutual[i] += weights[root] * values_mi[i];
    }
    const auto expected = vibemaquis::measurement_detail::fiedler_order(mutual, l);

    auto shown = values;
    shown.verbosity = "sweep";
    auto config = resolve(shown);
    const auto chkp = directory.path() / "fiedler.chkp.h5";
    config.opts.chkp.output = chkp;
    std::ostringstream human;
    std::string serialized;
    const auto result = vm::frontend::execute_configuration(config, human, {}, &serialized);
    REQUIRE(result.status == vibemaquis::Status::converged);
    // The run chooses the order and reports it.
    REQUIRE(result.input.orbital_order == expected);
    REQUIRE(config.orbital_order_source == "fiedler");
    const auto record = YAML::Load(serialized);
    const auto system = record["configuration"]["system"];
    REQUIRE(system["orbital_order_source"].as<std::string>() == "fiedler");
    REQUIRE(system["fiedler_bond_dim"].as<std::size_t>() == 4U);
    REQUIRE(system["orbital_order"].as<std::string>() == "fiedler");
    REQUIRE(record["input"]["orbital_order"].as<std::vector<std::size_t>>() == expected);
    REQUIRE(human.str().find("Orbital Order: Fiedler, from a Bond Dim 4 pre-run") !=
            std::string::npos);

    // The same run with the order given explicitly.
    auto explicit_values = values;
    explicit_values.fiedler_order = false;
    explicit_values.fiedler_bond_dim.reset();
    explicit_values.orbital_order.emplace();
    for (const auto orbital : expected)
        explicit_values.orbital_order->push_back(static_cast<std::int64_t>(orbital));
    auto explicit_config = resolve(explicit_values);
    std::ostringstream ignored;
    const auto explicit_result = vm::frontend::execute_configuration(explicit_config, ignored);
    REQUIRE(explicit_result.status == vibemaquis::Status::converged);
    for (std::size_t root = 0; root < 3U; ++root)
        REQUIRE(*result.roots[root].energy ==
                Catch::Approx(*explicit_result.roots[root].energy).margin(1e-12));

    // A restart keeps its checkpoint's order, here one Fiedler would not choose.
    std::vector<std::int64_t> rotated;
    for (std::size_t site = 0; site < l; ++site)
        rotated.push_back(static_cast<std::int64_t>(expected[(site + 1U) % l]));
    explicit_values.orbital_order = rotated;
    explicit_config = resolve(explicit_values);
    const auto stored = directory.path() / "explicit.chkp.h5";
    explicit_config.opts.chkp.output = stored;
    REQUIRE(vm::frontend::execute_configuration(explicit_config, ignored).status ==
            vibemaquis::Status::converged);
    auto restart = resolve(values);
    restart.opts.chkp.restart = stored;
    const auto restarted = vm::frontend::execute_configuration(restart, ignored);
    REQUIRE(restarted.status == vibemaquis::Status::converged);
    REQUIRE(restarted.restart == vibemaquis::RestartKind::continued);
    REQUIRE(restarted.input.orbital_order == explicit_config.opts.orbital_order);
    REQUIRE(restarted.input.orbital_order != expected);
}

TEST_CASE("explicit transition selectors retain independent pair orders and shared packed G3",
          "[frontend][run][rdm][measurements][transition]") {
    const TemporaryDirectory directory;
    auto config = h4_measurement_configuration(3);
    config.measurements_output = directory.path() / "pairs.h5";
    config.measure_roots = {1U}; // does not select any diagonal measurements
    config.fock_diagonal = {-0.6, -0.2, 0.1, 0.4};
    config.measure_trdm12 = {{1U, 0U}};
    config.measure_trdm3 = {{1U, 2U}, {1U, 0U}};
    config.measure_trdm3_fock = {{1U, 0U}, {0U, 2U}};
    std::ostringstream progress;
    const auto result = vm::frontend::execute_configuration(config, progress);
    REQUIRE(result.status == vibemaquis::Status::converged);
    const auto& file = *config.measurements_output;
    for (const auto name : {"rdm1", "rdm2", "rdm3", "rdm3_fock", "orb_q_info", "pt2", "rdm"})
        REQUIRE_FALSE(has_group(file, name));
    REQUIRE(read_dataset(file, "trdm12/pair_bra") == std::vector<double>{1.0});
    REQUIRE(read_dataset(file, "trdm12/pair_ket") == std::vector<double>{0.0});
    REQUIRE(read_dataset(file, "trdm3/pair_bra") == std::vector<double>{1.0, 1.0, 0.0});
    REQUIRE(read_dataset(file, "trdm3/pair_ket") == std::vector<double>{2.0, 0.0, 2.0});
    REQUIRE(read_dataset(file, "trdm3_fock/pair_bra") == std::vector<double>{1.0, 0.0});
    REQUIRE(read_dataset(file, "trdm3_fock/pair_ket") == std::vector<double>{0.0, 2.0});
    REQUIRE(read_dataset(file, "trdm3_fock/rdm3_rows") == std::vector<double>{1.0, 2.0});
    REQUIRE(read_text_dataset(file, "trdm3_fock/rdm3_dataset") == "/trdm3/values");
    const auto compare = [&](const char* path, std::size_t row, auto values) {
        const auto actual = read_dataset(file, path);
        for (std::size_t i = 0; i < values.size(); ++i)
            REQUIRE(actual[row * values.size() + i] == Catch::Approx(values[i]).margin(1e-12));
    };
    const auto low = vibemaquis::transition_rdm12(*result.roots[1].wf, *result.roots[0].wf);
    compare("trdm12/rdm1", 0, low.rdm1.values());
    compare("trdm12/rdm2", 0, low.rdm2.values());
    const std::array<std::pair<std::size_t, std::size_t>, 3> three_pairs{{{1, 2}, {1, 0}, {0, 2}}};
    bool nonzero_three = false, nonzero_four = false;
    for (std::size_t p = 0; p < three_pairs.size(); ++p) {
        const auto [a, b] = three_pairs[p];
        const auto expected = vibemaquis::transition_rdm3(*result.roots[a].wf, *result.roots[b].wf);
        compare("trdm3/values", p, expected.values());
        nonzero_three |=
            std::ranges::any_of(expected.values(), [](double x) { return std::abs(x) > 1e-3; });
    }
    for (std::size_t p = 0; p < config.measure_trdm3_fock.size(); ++p) {
        const auto [a, b] = config.measure_trdm3_fock[p];
        const auto expected = vibemaquis::transition_rdm3_fock(
            *result.roots[a].wf, *result.roots[b].wf, config.fock_diagonal);
        compare("trdm3_fock/values", p, expected.fock_contracted_rdm4.values());
        nonzero_four |= std::ranges::any_of(expected.fock_contracted_rdm4.values(),
                                            [](double x) { return std::abs(x) > 1e-3; });
    }
    REQUIRE(nonzero_three);
    REQUIRE(nonzero_four);
}

TEST_CASE("unified frontend runs scalar SU2 through DMRGResult roots", "[frontend][run][scalar]") {
    std::ostringstream progress;
    auto su2 = tiny_configuration();
    std::string su2_yaml;
    const auto su2_result = vm::frontend::execute_configuration(su2, progress, {}, &su2_yaml);
    REQUIRE(vibemaquis::succeeded(su2_result.status));
    REQUIRE(su2_result.symmetry == vibemaquis::Sym::su2);
    REQUIRE(su2_result.excited_method == vibemaquis::MultiRootMethod::sequential);
    REQUIRE(su2_result.roots.size() == 1U);
    REQUIRE(su2_result.roots.front().energy.has_value());
    REQUIRE(su2_result.roots.front().wf.has_value());
    REQUIRE_FALSE(su2_result.roots.front().updates.empty());
    const auto serialized_su2 = YAML::Load(su2_yaml);
    REQUIRE(serialized_su2["timing"]["kind"].as<std::string>() ==
            "host_observed_no_device_synchronization");
    REQUIRE(serialized_su2["timing"]["phase_totals"]["update_wall_seconds"]);
    REQUIRE(serialized_su2["timing"]["update_phases"].IsSequence());
    REQUIRE(serialized_su2["configuration"]["paths"].IsMap());
}

TEST_CASE("timed result serialization handles a one-orbital run without update phases",
          "[frontend][run][timing][one-orbital]") {
    const TemporaryDirectory directory;
    const auto fcidump = directory.path() / "one.fcidump";
    std::ofstream(fcidump) << "&FCI NORB=1, NELEC=2, MS2=0, ORBSYM=1, ISYM=1 &END\n"
                              " -1.0 1 1 0 0\n 0.0 0 0 0 0\n";
    vm::frontend::ConfigurationValues values;
    values.fcidump = fcidump.filename().string();
    auto config = vm::frontend::resolve_configuration(directory.path() / "one.toml", values);
    config.result_yaml = directory.path() / "one.result.yaml";
    std::ostringstream human;
    const auto result = vm::frontend::execute_configuration(config, human);
    INFO(result.message);
    REQUIRE(vibemaquis::succeeded(result.status));
    std::ifstream input(*config.result_yaml);
    const std::string yaml((std::istreambuf_iterator<char>(input)),
                           std::istreambuf_iterator<char>());
    REQUIRE(YAML::Load(yaml)["timing"]["update_phases"].size() == 0U);
}

TEST_CASE("unified frontend executes sequential roots with normalized progress",
          "[frontend][run][sequential]") {
    for (const auto nroots : {2U, 3U, 4U}) {
        CAPTURE(nroots);
        auto config = multi_configuration(vibemaquis::MultiRootMethod::sequential, nroots);
        std::ostringstream human;
        std::vector<std::string> events;
        std::string serialized;
        const auto result = vm::frontend::execute_configuration(
            config, human, [&](std::string_view event) { events.emplace_back(event); },
            &serialized);
        INFO(result.message);
        REQUIRE(vibemaquis::succeeded(result.status));
        REQUIRE(result.roots.size() == nroots);
        REQUIRE(result.excited_method == vibemaquis::MultiRootMethod::sequential);
        // Every root's updates are timed and attributed to their root.
        const auto timing = YAML::Load(serialized)["timing"];
        std::size_t updates = 0U;
        for (const auto& root : result.roots)
            updates += root.updates.size();
        REQUIRE(timing["update_phases"].size() == updates);
        REQUIRE(timing["update_phases"][0]["root_index"].as<std::size_t>() == 0U);
        REQUIRE(timing["update_phases"][updates - 1U]["root_index"].as<std::size_t>() ==
                nroots - 1U);
        REQUIRE(timing["phase_totals"]["local_solve_wall_seconds"].as<double>() > 0.0);
        REQUIRE(result.weights.empty());
        for (std::size_t root = 0U; root < nroots; ++root) {
            REQUIRE(result.roots[root].energy.has_value());
            REQUIRE(result.roots[root].wf.has_value());
            REQUIRE(result.roots[root].root_index == root);
        }
        REQUIRE_FALSE(events.empty());
        for (std::size_t sequence = 0; sequence < events.size(); ++sequence)
            REQUIRE(events[sequence].starts_with("{\"sequence\":" + std::to_string(sequence) +
                                                 ",\"context_root_index\":"));
        const auto yaml = YAML::Load(vm::io::dmrg_result_to_yaml(result));
        REQUIRE(yaml["roots"].size() == nroots);
        REQUIRE(yaml["roots"][0]["wf_available"].as<bool>());
    }
}

TEST_CASE("unified frontend preserves StateAvg weights traces and shared progress",
          "[frontend][run][state_avg]") {
    constexpr std::size_t nroots = 4U;
    auto config = multi_configuration(vibemaquis::MultiRootMethod::state_avg, nroots);
    std::ostringstream human;
    std::vector<std::string> events;
    std::string serialized;
    const auto result = vm::frontend::execute_configuration(
        config, human, [&](std::string_view event) { events.emplace_back(event); }, &serialized);
    INFO(result.message);
    REQUIRE(vibemaquis::succeeded(result.status));
    REQUIRE(result.roots.size() == nroots);
    REQUIRE(result.weights.size() == nroots);
    // One shared record per simultaneous update.
    const auto timing = YAML::Load(serialized)["timing"];
    REQUIRE(timing["update_phases"].size() == result.roots.front().updates.size());
    REQUIRE(timing["update_phases"][0]["root_index"].IsNull());
    REQUIRE(std::abs(result.weights.front() - 0.1) <= 1.0e-15);
    REQUIRE_FALSE(result.roots.front().updates.empty());
    REQUIRE(result.roots.front().updates.front().objective_kind ==
            vibemaquis::RootObjective::state_avg);
    REQUIRE(events.front().find("\"stage\":\"state_avg_begin\"") != std::string::npos);
    REQUIRE(events[1U].find("\"stage\":\"preflight_complete\"") != std::string::npos);
    REQUIRE(events[1U].find("\"mpo_bond_dimensions\":[") != std::string::npos);
    REQUIRE(events.back().find("\"stage\":\"state_avg_sweep_complete\"") != std::string::npos);
    for (const auto& event : events)
        REQUIRE(event.find("\"context_root_index\":null") != std::string::npos);

    auto equal = multi_configuration(vibemaquis::MultiRootMethod::state_avg, 2U);
    equal.opts.weights.clear();
    const auto equal_result = vm::frontend::execute_configuration(equal, human);
    REQUIRE(vibemaquis::succeeded(equal_result.status));
    REQUIRE(equal_result.weights == std::vector<double>{0.5, 0.5});
}

TEST_CASE("unified frontend callback failure remains atomic and reusable",
          "[frontend][run][progress]") {
    auto config = multi_configuration(vibemaquis::MultiRootMethod::sequential, 2U);
    std::ostringstream human;
    std::vector<std::string> delivered;
    const auto failed =
        vm::frontend::execute_configuration(config, human, [&](std::string_view event) {
            delivered.emplace_back(event);
            throw std::runtime_error("frontend callback veto");
        });
    REQUIRE(failed.status == vibemaquis::Status::runtime_failed);
    REQUIRE(delivered.size() == 1U);
    for (const auto& root : failed.roots)
        REQUIRE_FALSE(root.wf.has_value());

    std::vector<std::string> retry_events;
    const auto retry = vm::frontend::execute_configuration(
        config, human, [&](std::string_view event) { retry_events.emplace_back(event); });
    REQUIRE(vibemaquis::succeeded(retry.status));
    REQUIRE(retry.roots.size() == 2U);
    REQUIRE_FALSE(retry_events.empty());
}

TEST_CASE("human progress prints the constructed MPO profile at every verbosity",
          "[frontend][run][human-progress]") {
    for (const auto verbosity : {vm::frontend::Verbosity::quiet, vm::frontend::Verbosity::sweep,
                                 vm::frontend::Verbosity::site, vm::frontend::Verbosity::timing}) {
        auto config = tiny_configuration();
        config.verbosity = verbosity;
        std::ostringstream output;
        vm::frontend::HumanProgress human(config, output);
        human.start();
        human.consume(vibemaquis::PreflightCompleteProgress{.nsites = 2U,
                                                            .mpo_bond_dimensions = {1U, 6U, 1U}});
        REQUIRE(output.str().find("MPO Bond Dim: [1, 6, 1]\n") != std::string::npos);
    }
}

TEST_CASE("human progress aggregates rates and selects final-sweep telemetry",
          "[frontend][run][human-progress]") {
    auto config = tiny_configuration();
    config.opts.execution.cpu_threads = 1U;
    config.verbosity = vm::frontend::Verbosity::site;
    config.result_yaml = "/tmp/human-progress-result.yaml";
    std::ostringstream output;
    vm::frontend::HumanProgress human(config, output);
    human.start();

    const auto update = [&](std::size_t sweep, std::size_t retained, double value, double residual,
                            std::size_t flops, double apply_wall) {
        vibemaquis::EffectiveHamiltonianFlopsProgress effective;
        effective.sweep_index = sweep;
        effective.total_flops = flops;
        effective.apply_wall_seconds = apply_wall;
        effective.gflops_per_second = static_cast<double>(flops) / apply_wall / 1.0e9;
        human.consume(effective);
        vibemaquis::UpdateCompleteProgress completed;
        completed.sweep_index = sweep;
        completed.direction = sweep == 0U ? vibemaquis::SweepDirection::left_to_right
                                          : vibemaquis::SweepDirection::right_to_left;
        completed.requested_bond_dimension = sweep == 0U ? 10U : 20U;
        completed.retained_bond_dimension = retained;
        completed.physical_h_napplies = 2U;
        completed.energy = value;
        completed.independent_residual_norm = residual;
        completed.wall_seconds = 1.0;
        human.consume(completed);
    };
    update(0U, 4U, -1.0, 0.1, 1'000'000'000U, 1.0);
    update(0U, 8U, -1.5, 0.2, 9'000'000'000U, 3.0);
    human.consume(vibemaquis::SweepCompleteProgress{.sweep_index = 0U,
                                                    .requested_bond_dimension = 10U,
                                                    .maximum_retained_bond_dimension = 8U,
                                                    .energy = -1.5,
                                                    .maximum_independent_residual_norm = 0.2,
                                                    .wall_seconds = 5.0,
                                                    .converged = false,
                                                    .stability = std::nullopt});
    update(1U, 3U, -1.75, 0.05, 1'000'000'000U, 1.0);
    human.consume(vibemaquis::SweepCompleteProgress{.sweep_index = 1U,
                                                    .requested_bond_dimension = 20U,
                                                    .maximum_retained_bond_dimension = 3U,
                                                    .energy = -1.75,
                                                    .maximum_independent_residual_norm = 0.05,
                                                    .wall_seconds = 2.0,
                                                    .converged = true,
                                                    .stability = std::nullopt});

    vibemaquis::DMRGResult result;
    result.status = vibemaquis::Status::converged;
    result.wall_seconds = 9.0;
    vibemaquis::RootResult root;
    root.status = vibemaquis::Status::converged;
    root.energy = -1.75;
    root.physical_h_napplies = 6U;
    root.sweeps.resize(2U);
    root.sweeps[0].sweep_index = 0U;
    root.sweeps[0].requested_bond_dimension = 10U;
    root.sweeps[0].maximum_independent_residual_norm = 0.2;
    root.sweeps[1].sweep_index = 1U;
    root.sweeps[1].requested_bond_dimension = 20U;
    root.sweeps[1].maximum_independent_residual_norm = 0.05;
    root.updates.resize(2U);
    root.updates[0].sweep_index = 0U;
    root.updates[0].retained_bond_dimension = 8U;
    root.updates[1].sweep_index = 1U;
    root.updates[1].retained_bond_dimension = 3U;
    result.roots.push_back(root);
    human.finish(result, {.peak_host_rss_bytes = 512U * 1024U * 1024U});

    const auto text = output.str();
    REQUIRE(text.find("System: 2 orb, 2 elec, SU2") != std::string::npos);
    REQUIRE(text.find("Method:") == std::string::npos);
    REQUIRE(text.find("Bond Schedule: [") != std::string::npos);
    REQUIRE(text.find("Sweep 0 · 0 → 1 · Max Bond Dim 10") != std::string::npos);
    REQUIRE(text.find("Sweep 1 · 0 ← 1 · Max Bond Dim 20") != std::string::npos);
    REQUIRE(text.find("\nSweeps\n") == std::string::npos);
    REQUIRE(text.find("  Sw  ") == std::string::npos);
    REQUIRE(text.find("8/10") != std::string::npos);
    REQUIRE(text.find("2.500") != std::string::npos);
    REQUIRE(text.find("Physical H·v applications") == std::string::npos);
    REQUIRE(text.find("peak GPU") == std::string::npos);
    REQUIRE(text.find("Bond Dim:") != std::string::npos);
    REQUIRE(text.find("8/20") == std::string::npos);
    REQUIRE(text.find("Result: converged (✓)") != std::string::npos);
    INFO(text);
    const auto summary_line = [&](std::string_view label) {
        std::istringstream lines(text);
        std::string line;
        const std::string prefix = "  " + std::string(label);
        while (std::getline(lines, line))
            if (line.starts_with(prefix))
                return line;
        return std::string{};
    };
    for (const auto& [label, value] :
         {std::pair{"Energy:", "-1.750000000000"}, std::pair{"Sweeps:", "2"},
          std::pair{"Bond Dim:", "3/20"}, std::pair{"Residual:", "5.000e-02"}}) {
        const auto line = summary_line(label);
        REQUIRE(line.ends_with(value));
        REQUIRE(line.size() == 39U);
    }
    // Without phase timing the summary holds the total and the modeled H·v rate.
    REQUIRE(text.find("Run summary · CAS(2,2) · D ") != std::string::npos);
    REQUIRE(text.find(" · 2 sweeps · CPU, 1 thread\n") != std::string::npos);
    REQUIRE(summary_line("total").ends_with("9.0    100.0"));
    REQUIRE(summary_line("H·v ").ends_with("2.2 GF/s"));
    REQUIRE(summary_line("H·v:") == "  H·v: 6 applies, 0.833 s/apply");
    REQUIRE(text.ends_with("\n  peak host 512.00 MiB\n"));

    std::istringstream lines(text);
    std::string line, missing_line, delta_line;
    while (std::getline(lines, line)) {
        if (line.find("-1.000000000000") != std::string::npos)
            missing_line = line;
        if (delta_line.empty() && line.find("-1.500000000000") != std::string::npos &&
            line.find("8/10") != std::string::npos)
            delta_line = line;
    }
    REQUIRE_FALSE(missing_line.empty());
    REQUIRE_FALSE(delta_line.empty());
    REQUIRE(missing_line.find("—") + 1U ==
            delta_line.find("5.000e-01") + std::string_view("5.000e-01").size());
}

TEST_CASE("human progress formatting covers configured CUDA and multi-root telemetry",
          "[frontend][run][human-progress]") {
    auto config = multi_configuration(vibemaquis::MultiRootMethod::state_avg, 2U);
    config.verbosity = vm::frontend::Verbosity::site;
    config.opts.execution.backend = vibemaquis::Backend::CUDA;
    config.opts.execution.gpu_devices = {7U, 3U};
    std::ostringstream output;
    vm::frontend::HumanProgress sites(config, output);
    sites.start();
    sites.consume(vibemaquis::StateAvgUpdateCompleteProgress{
        .sweep_index = 0U,
        .direction = vibemaquis::SweepDirection::left_to_right,
        .bond_index = 1U,
        .requested_bond_dimension = 10U,
        .retained_bond_dimension = 8U,
        .energies = {-1.1, -1.2},
        .independent_residual_norms = {1.0e-2, 2.0e-2},
        .physical_h_napplies = {3U, 4U},
        .wall_seconds = 0.5,
        .phase_wall_seconds = std::nullopt,
        .stability_gap = std::nullopt,
    });

    config.verbosity = vm::frontend::Verbosity::sweep;
    vm::frontend::HumanProgress sweeps(config, output);
    sweeps.consume(vibemaquis::StateAvgSweepCompleteProgress{
        .sweep_index = 1U,
        .requested_bond_dimension = 10U,
        .maximum_retained_bond_dimension = 8U,
        .energies = {-1.25, -1.5},
        .maximum_independent_residual_norms = {3.0e-3, 4.0e-3},
        .wall_seconds = 2.5,
        .converged = false,
        .stability = std::nullopt,
    });

    auto timing_config = tiny_configuration();
    timing_config.verbosity = vm::frontend::Verbosity::timing;
    vm::frontend::HumanProgress timing(timing_config, output);
    vibemaquis::UpdateCompleteProgress update;
    update.requested_bond_dimension = 4U;
    update.retained_bond_dimension = 3U;
    update.energy = -1.75;
    update.independent_residual_norm = 0.1;
    update.wall_seconds = 1.0;
    update.phase_wall_seconds = vibemaquis::UpdatePhaseWallSecondsProgress{.update = 1.0};
    timing.consume(update);

    const auto text = output.str();
    const auto line_with = [&](std::string_view needle) {
        std::istringstream lines(text);
        std::string line;
        while (std::getline(lines, line))
            if (line.find(needle) != std::string::npos)
                return line;
        return std::string{};
    };
    REQUIRE(text.find("Method: state_avg, Roots=2") != std::string::npos);
    REQUIRE(text.find("Compute: CUDA Devices [7, 3]") != std::string::npos);
    REQUIRE(text.find("Memory: max_memory 4000 MB (current use ") != std::string::npos);
    REQUIRE(text.find("  Rt     Bond") != std::string::npos);

    const auto site_root_1 = line_with("-1.100000000000");
    const auto site_root_2 = line_with("-1.200000000000");
    REQUIRE(site_root_1.starts_with("   0  "));
    REQUIRE(site_root_2.starts_with("   1  "));

    const auto sweep_root_1 = line_with("-1.250000000000");
    const auto sweep_root_2 = line_with("-1.500000000000");
    REQUIRE(sweep_root_1.starts_with("     0  "));
    REQUIRE(sweep_root_1.find("3.000e-03") != std::string::npos);
    REQUIRE(sweep_root_2.starts_with("     1  "));
    REQUIRE(sweep_root_2.find("4.000e-03") != std::string::npos);

    const auto apply = line_with("H·v Apply");
    const auto first_dash = apply.find("—");
    REQUIRE(first_dash != std::string::npos);
    REQUIRE(apply.find("—", first_dash + std::string_view("—").size()) != std::string::npos);
}

TEST_CASE("human progress formats injected host and tracked GPU memory",
          "[frontend][run][human-progress]") {
    auto config = tiny_configuration();
    config.verbosity = vm::frontend::Verbosity::quiet;
    config.opts.execution.backend = vibemaquis::Backend::CUDA;
    vibemaquis::DMRGResult result;
    result.status = vibemaquis::Status::converged;

    std::ostringstream measured_output;
    vm::frontend::HumanProgress measured(config, measured_output);
    measured.finish(result, {.peak_host_rss_bytes = 1536U * 1024U * 1024U});
    REQUIRE(measured_output.str().find("peak host 1.50 GiB\n") != std::string::npos);

    result.status = vibemaquis::Status::runtime_failed;
    std::ostringstream unavailable_output;
    vm::frontend::HumanProgress unavailable(config, unavailable_output);
    unavailable.finish(result, {});
    REQUIRE(unavailable_output.str().find("peak host unavailable\n") != std::string::npos);
    REQUIRE(unavailable_output.str().find("Result: runtime_failed (✗)") != std::string::npos);
}

TEST_CASE("human progress reports the warm-up and each stability check",
          "[frontend][run][human-progress]") {
    auto config = tiny_configuration();
    config.verbosity = vm::frontend::Verbosity::site;
    std::ostringstream output;
    vm::frontend::HumanProgress human(config, output);
    human.start();
    human.consume(vibemaquis::WarmupBeginProgress{.nroots = 3U, .sweeps = 2U, .bond_dim = 16U});
    human.consume(vibemaquis::WarmupCompleteProgress{
        .selected_root = 1U, .energy = -1.25, .wall_seconds = 0.5});
    vibemaquis::UpdateCompleteProgress lower;
    lower.requested_bond_dimension = 8U;
    lower.retained_bond_dimension = 8U;
    lower.energy = -1.5;
    lower.independent_residual_norm = 1.0e-6;
    lower.wall_seconds = 0.25;
    lower.stability_gap = -2.0e-3;
    human.consume(lower);
    auto stable = lower;
    stable.bond_index = 1U;
    stable.stability_gap = 1.0e-6;
    human.consume(stable);
    human.consume(vibemaquis::SweepCompleteProgress{
        .sweep_index = 0U,
        .requested_bond_dimension = 8U,
        .maximum_retained_bond_dimension = 8U,
        .energy = -1.5,
        .maximum_independent_residual_norm = 1.0e-6,
        .wall_seconds = 1.0,
        .converged = false,
        .stability = vibemaquis::StabilityCheckProgress{
            .bonds = 5U, .instabilities = 2U, .largest_drop = -2.0e-3, .largest_drop_bond = 3U}});
    human.consume(vibemaquis::SweepCompleteProgress{
        .sweep_index = 1U,
        .requested_bond_dimension = 8U,
        .maximum_retained_bond_dimension = 8U,
        .energy = -1.5,
        .maximum_independent_residual_norm = 1.0e-7,
        .wall_seconds = 1.0,
        .converged = true,
        .stability = vibemaquis::StabilityCheckProgress{.bonds = 5U, .instabilities = 0U}});
    const auto text = output.str();
    INFO(text);
    REQUIRE(text.find("\nState-averaged warm-up: 3 roots, 2 sweeps, Bond Dim 16\n") !=
            std::string::npos);
    REQUIRE(text.find("Warm-up selected root 1, E = ") != std::string::npos);
    // The site rows name a lower state (gap below -energy_tol) and a stable probe.
    REQUIRE(text.find("  ↓ lower state, -2.000e-03 Eh") != std::string::npos);
    REQUIRE(text.find("  stable") != std::string::npos);
    // Bond 3 joins sites 3 and 4.
    REQUIRE(text.find("  ↳ Stability check: lower state at 2 of 5 bonds (bond 3–4, -2.000e-03 Eh); "
                      "continuing\n") != std::string::npos);
    REQUIRE(text.find("  ↳ Stability check: stable at all 5 bonds\n") != std::string::npos);
}

TEST_CASE("human progress summarizes stability counts and unfitted extrapolations",
          "[frontend][run][human-progress]") {
    auto config = tiny_configuration();
    config.verbosity = vm::frontend::Verbosity::sweep;
    vibemaquis::DMRGResult result;
    result.status = vibemaquis::Status::converged;
    vibemaquis::RootResult root;
    root.status = vibemaquis::Status::converged;
    root.energy = -1.5;
    root.sweeps.resize(1U);
    root.instabilities = 2U;
    vibemaquis::Extrapolation skipped;
    skipped.skipped = true;
    skipped.points.push_back({.bond_dim = 64U, .energy = -1.5, .residual = std::nullopt});
    skipped.energy = -1.5;
    skipped.error = 0.0;
    root.extrapolation = skipped;
    result.roots.push_back(root);
    std::ostringstream output;
    vm::frontend::HumanProgress human(config, output);
    human.finish(result, {});
    auto text = output.str();
    INFO(text);
    REQUIRE(text.find("Stability:") != std::string::npos);
    REQUIRE(text.find("2 found, then stable") != std::string::npos);
    REQUIRE(text.find("\nExtrapolation: skipped, Bond Dim 64 discarded nothing above the cutoff; "
                      "E0 = ") != std::string::npos);
    REQUIRE(text.find(" ± 0\n") != std::string::npos);

    // Two points of one discarded fraction leave no line to fit.
    vibemaquis::Extrapolation unfitted;
    unfitted.points = {
        {.bond_dim = 64U, .energy = -1.5, .discarded_fraction = 1.0e-6, .residual = std::nullopt},
        {.bond_dim = 48U, .energy = -1.49, .discarded_fraction = 1.0e-6, .residual = std::nullopt}};
    result.roots.front().extrapolation = unfitted;
    result.roots.front().instabilities = 0U;
    std::ostringstream unfitted_output;
    vm::frontend::HumanProgress again(config, unfitted_output);
    again.finish(result, {});
    text = unfitted_output.str();
    INFO(text);
    REQUIRE(text.find("\nExtrapolation   E = E0 + slope × discarded\n") != std::string::npos);
    REQUIRE(text.find("  E0: no reliable fit; see extrapolation warning\n") != std::string::npos);
    REQUIRE(text.find("stable") != std::string::npos);
}

TEST_CASE("human progress summarizes phases, device work and GPUs from phase timing",
          "[frontend][run][human-progress]") {
    auto config = tiny_configuration();
    config.verbosity = vm::frontend::Verbosity::quiet;
    config.opts.execution.backend = vibemaquis::Backend::CUDA;
    vibemaquis::DMRGResult result;
    result.status = vibemaquis::Status::max_sweeps;
    result.wall_seconds = 633.7;
    vibemaquis::RootResult root;
    root.physical_h_napplies = 2151U;
    root.sweeps.resize(1U);
    result.roots.push_back(root);
    vibemaquis::dmrg_detail::ScalarPhaseTiming timing;
    timing.preparation = {.lowering_wall_seconds = 11.7,
                          .coefficient_plan_wall_seconds = 26.3,
                          .total_wall_seconds = 38.0};
    timing.setup = {.mps_wall_seconds = 4.7,
                    .device_wall_seconds = 54.5,
                    .preflight_wait_seconds = 49.5,
                    .total_wall_seconds = 108.7};
    timing.sweep_finalize_wall_seconds = 2.5;
    auto& update = timing.updates.emplace_back();
    update.phase_wall_seconds = {.update = 469.4,
                                 .descriptor = 138.3,
                                 .local_solve = 268.4,
                                 .split = 3.5,
                                 .boundary = 59.0,
                                 .unattributed = 0.2};
    update.segment_seconds[static_cast<std::size_t>(vibemaquis::dmrg_detail::Segment::solve)] =
        260.0;
    auto& cuda = timing.batched_gpu.emplace();
    cuda.devices = 4U;
    cuda.steps = 151U;
    cuda.step_flops = 5.22e14;
    cuda.applies = 2151U;
    cuda.action_flops = 1.3334e16;
    cuda.spilled_bytes = 216'151'372'952U;

    std::ostringstream output;
    vm::frontend::HumanProgress human(config, output);
    human.finish(result, {.peak_host_rss_bytes = std::size_t{286U} << 30U}, &timing);
    const auto text = output.str();
    INFO(text);
    const auto line_of = [&](std::string_view start) {
        std::istringstream lines(text);
        std::string line;
        while (std::getline(lines, line))
            if (line.starts_with(start))
                return line;
        return std::string{};
    };
    REQUIRE(text.find(" · 1 sweep · CUDA, 4 GPUs\n") != std::string::npos);
    // Indented phases with their share of the run; rows with batched work add FLOPs and rate.
    REQUIRE(line_of("  total ").ends_with("633.7    100.0"));
    REQUIRE(line_of("    preparation ").ends_with("38.0      6.0"));
    REQUIRE(line_of("      lowering ").ends_with("11.7      1.8"));
    REQUIRE(line_of("    setup ").ends_with("108.7     17.2"));
    REQUIRE(line_of("      preflight wait ").ends_with("49.5      7.8"));
    REQUIRE(line_of("    local solve ").ends_with("268.4     42.4     13.33 PFLOP   49.7 TF/s"));
    REQUIRE(line_of("    boundary ").ends_with("59.0      9.3    522.00 TFLOP    8.8 TF/s"));
    REQUIRE(line_of("      other ").ends_with("0.2      0.0"));
    REQUIRE(line_of("    finalize ").ends_with("2.5      0.4"));
    // Phases that never ran are omitted.
    REQUIRE(line_of("  unaccounted ").empty());
    REQUIRE(line_of("  input ").empty());
    REQUIRE(line_of("  H·v:") == "  H·v: 2151 applies · boundary steps: 151");
    REQUIRE(text.ends_with("\n  stored to host 216 GB · peak host 286.00 GiB\n"));
    // Booktabs rules only: no vertical bars, and no row ends in spaces.
    std::istringstream lines(text);
    std::string line;
    while (std::getline(lines, line)) {
        CAPTURE(line);
        REQUIRE(line.find('|') == std::string::npos);
        REQUIRE((line.empty() || line.back() != ' '));
    }
    // Host program statistics share the record without supplying device times.
    config.opts.execution.backend = vibemaquis::Backend::CPU;
    std::ostringstream cpu_output;
    vm::frontend::HumanProgress cpu(config, cpu_output);
    cpu.finish(result, {}, &timing);
    REQUIRE(cpu_output.str().find(" · 1 sweep · CPU") != std::string::npos);
    REQUIRE(cpu_output.str().find("s/apply") == std::string::npos);
}

TEST_CASE("host RSS normalization covers Linux macOS and invalid telemetry",
          "[frontend][run][human-progress]") {
    REQUIRE(vm::frontend::detail::normalize_peak_host_rss_bytes(2, false) == 2048U);
    REQUIRE(vm::frontend::detail::normalize_peak_host_rss_bytes(2048, true) == 2048U);
    REQUIRE_FALSE(vm::frontend::detail::normalize_peak_host_rss_bytes(0, false));
    REQUIRE_FALSE(vm::frontend::detail::normalize_peak_host_rss_bytes(-1, true));
    REQUIRE_FALSE(vm::frontend::detail::normalize_peak_host_rss_bytes(
        std::numeric_limits<long long>::max(), false));
}

TEST_CASE("timing verbosity reports phases or one honest unavailable note",
          "[frontend][run][human-progress]") {
    auto config = tiny_configuration();
    config.verbosity = vm::frontend::Verbosity::timing;
    std::ostringstream output;
    vm::frontend::HumanProgress human(config, output);
    vibemaquis::UpdateCompleteProgress update;
    update.requested_bond_dimension = 4U;
    update.retained_bond_dimension = 3U;
    update.energy = -1.0;
    update.independent_residual_norm = 0.1;
    update.wall_seconds = 1.0;
    human.consume(update);
    human.consume(update);
    REQUIRE(output.str().find("Timing Breakdown Unavailable") != std::string::npos);
    REQUIRE(output.str().find("Timing Breakdown Unavailable") ==
            output.str().rfind("Timing Breakdown Unavailable"));
}

TEST_CASE("execute_configuration reports human progress stream failures", "[frontend][run]") {
    auto config = tiny_configuration();
    config.verbosity = vm::frontend::Verbosity::site;
    std::ostringstream failed;
    failed.setstate(std::ios::badbit);
    REQUIRE_THROWS_AS(vm::frontend::execute_configuration(config, failed),
                      vm::frontend::FrontendIoError);
    REQUIRE_FALSE(config.opts.progress_callback);
}

TEST_CASE("execute_configuration translates callback-time human progress failures and reuses state",
          "[frontend][run][human-progress]") {
    auto config = tiny_configuration();
    config.verbosity = vm::frontend::Verbosity::site;
    std::size_t original_callbacks = 0U;
    config.opts.progress_callback = [&](const auto&) { ++original_callbacks; };
    RejectWritesAfterFirstFlush buffer;
    std::ostream failed(&buffer);
    try {
        static_cast<void>(vm::frontend::execute_configuration(config, failed));
        FAIL("callback-time human progress failure was accepted");
    } catch (const vm::frontend::FrontendIoError& error) {
        REQUIRE(std::string(error.what()) == "failed while writing human progress output");
    }
    REQUIRE(buffer.accepted().find("VibeMaquis DMRG") != std::string::npos);
    REQUIRE(original_callbacks == 0U);
    REQUIRE(config.opts.progress_callback);
    config.opts.progress_callback(vibemaquis::PreflightCompleteProgress{1U, {}});
    REQUIRE(original_callbacks == 1U);

    std::ostringstream healthy;
    const auto reused = vm::frontend::execute_configuration(config, healthy);
    INFO(reused.message);
    REQUIRE(vibemaquis::succeeded(reused.status));
    REQUIRE(config.opts.progress_callback);
    config.opts.progress_callback(vibemaquis::PreflightCompleteProgress{1U, {}});
    REQUIRE(original_callbacks == 2U);
}

TEST_CASE("atomic file ownership transfers commit and clean up through frontend output",
          "[frontend][run][atomic][semantics]") {
    const TemporaryDirectory directory;

    const auto moved_target = directory.path() / "moved.json";
    vm::base::AtomicFile original(moved_target);
    REQUIRE(std::filesystem::is_regular_file(original.temporary_path()));
    REQUIRE(original.temporary_path().parent_path() == directory.path());
    constexpr std::string_view moved_content = "moved\n";
    std::ofstream(original.temporary_path()) << moved_content;

    vm::base::AtomicFile moved(std::move(original));
    vm::base::AtomicFile assigned(directory.path() / "abandoned-base.json");
    const auto abandoned_base_temporary = assigned.temporary_path();
    assigned = std::move(moved);
    REQUIRE_FALSE(std::filesystem::exists(abandoned_base_temporary));
    assigned.commit();
    std::ifstream moved_input(moved_target);
    REQUIRE(std::string(std::istreambuf_iterator<char>(moved_input),
                        std::istreambuf_iterator<char>()) == moved_content);

    const auto frontend_target = directory.path() / "frontend.json";
    vm::frontend::detail::AtomicOutput frontend(frontend_target);
    vm::frontend::detail::AtomicOutput moved_frontend(std::move(frontend));
    vm::frontend::detail::AtomicOutput assigned_frontend(directory.path() /
                                                         "abandoned-frontend.json");
    const auto abandoned_frontend_temporary = assigned_frontend.temporary_path();
    assigned_frontend = std::move(moved_frontend);
    REQUIRE_FALSE(std::filesystem::exists(abandoned_frontend_temporary));
    assigned_frontend.commit("frontend\n");
    std::ifstream frontend_input(frontend_target);
    REQUIRE(std::string(std::istreambuf_iterator<char>(frontend_input),
                        std::istreambuf_iterator<char>()) == "frontend\n");

    REQUIRE_THROWS_WITH(
        vm::frontend::detail::AtomicOutput(directory.path() / "missing" / "result.yaml"),
        Catch::Matchers::ContainsSubstring("cannot open atomic output parent"));
    REQUIRE(std::distance(std::filesystem::directory_iterator(directory.path()),
                          std::filesystem::directory_iterator{}) == 2);
}

TEST_CASE("atomic file supports a dot parent and preserves ownership on self-move",
          "[frontend][run][atomic][semantics]") {
    const auto relative_target =
        std::filesystem::path("vibemaquis-atomic-relative-" + std::to_string(::getpid()) + ".json");
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() {
            std::error_code ignored;
            std::filesystem::remove(path, ignored);
        }
    } cleanup{relative_target};

    vm::base::AtomicFile output(relative_target);
    std::ofstream(output.temporary_path()) << "relative\n";
    auto& self = output;
    output = std::move(self);
    REQUIRE(std::filesystem::is_regular_file(output.temporary_path()));
    output.commit();
    REQUIRE(std::ifstream(relative_target).good());

    for (const auto& invalid : {std::filesystem::path{}, std::filesystem::path{"."},
                                std::filesystem::path{".."}, std::filesystem::path{"invalid/"}})
        REQUIRE_THROWS_WITH(vm::base::AtomicFile(invalid),
                            Catch::Matchers::ContainsSubstring("has no valid filename"));
}

TEST_CASE("atomic file commits once and leaves the target untouched when abandoned",
          "[frontend][run][atomic]") {
    const TemporaryDirectory directory;
    const auto target = directory.path() / "result.yaml";
    std::ofstream(target) << "old\n";
    std::filesystem::path temporary;
    {
        vm::base::AtomicFile output(target);
        temporary = output.temporary_path();
        REQUIRE(temporary.filename().string().starts_with(".vm-"));
        std::ofstream(temporary) << "abandoned\n";
    }
    REQUIRE_FALSE(std::filesystem::exists(temporary));
    std::ifstream input(target);
    REQUIRE(std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()) ==
            "old\n");

    vm::base::AtomicFile output(target);
    output.commit();
    REQUIRE_THROWS_WITH(output.commit(),
                        Catch::Matchers::StartsWith("atomic temporary is not owned"));
}

TEST_CASE("atomic final output uses short owned names at NAME_MAX", "[frontend][run][atomic]") {
    const TemporaryDirectory directory;
    const long name_max = ::pathconf(directory.path().c_str(), _PC_NAME_MAX);
    REQUIRE(name_max > 32L);
    const auto target = directory.path() / std::string(static_cast<std::size_t>(name_max), 'r');
    std::ofstream(target) << "old";
    vm::frontend::detail::AtomicOutput(target).commit("new\n");
    std::ifstream input(target);
    std::stringstream content;
    content << input.rdbuf();
    REQUIRE(content.str() == "new\n");
    REQUIRE(std::distance(std::filesystem::directory_iterator(directory.path()),
                          std::filesystem::directory_iterator{}) == 1);
}

TEST_CASE("atomic output replaces target names and reports rename failures",
          "[frontend][run][atomic]") {
    const TemporaryDirectory directory;
    const auto victim = directory.path() / "victim";
    std::ofstream(victim) << "victim";
    const auto symbolic = directory.path() / "symbolic";
    std::filesystem::create_symlink(victim.filename(), symbolic);
    vm::frontend::detail::AtomicOutput(symbolic).commit("new\n");
    REQUIRE(std::filesystem::is_regular_file(std::filesystem::symlink_status(symbolic)));
    std::ifstream preserved(victim);
    REQUIRE(std::string(std::istreambuf_iterator<char>(preserved),
                        std::istreambuf_iterator<char>()) == "victim");

    const auto folder = directory.path() / "folder";
    std::filesystem::create_directory(folder);
    std::filesystem::path temporary;
    {
        vm::frontend::detail::AtomicOutput output(folder);
        temporary = output.temporary_path();
        REQUIRE_THROWS_AS(output.commit("new\n"), vm::frontend::FrontendIoError);
    }
    REQUIRE(std::filesystem::is_directory(folder));
    REQUIRE_FALSE(std::filesystem::exists(temporary));

    const auto target = directory.path() / "result.yaml";
    std::ofstream(target) << "old";
    vm::frontend::detail::AtomicOutput output(target);
    REQUIRE(std::filesystem::remove(target));
    output.commit("new\n");
    REQUIRE(std::ifstream(target).good());
}

TEST_CASE("bond-dimension floor keeps loosely truncated bonds from collapsing",
          "[frontend][run][truncation]") {
    // A cutoff of one half alone discards most multiplets; a floor of 4 keeps every bond at
    // least that large where the bond has it (3 multiplets at the chain ends of H4).
    const auto run = [](std::int64_t floor) {
        vm::frontend::ConfigurationValues values;
        values.fcidump = "../h4_square_r2.0.fcidump";
        values.max_bond_dims = std::vector<std::int64_t>{16};
        values.min_bond_dims = std::vector<std::int64_t>{floor};
        values.discarded_weight_cutoff = 0.5;
        values.max_sweeps = 12;
        values.noise = std::vector<double>{};
        values.stability_check = false;
        values.energy_tol = 1.0e-8;
        values.verbosity = "quiet";
        auto config = vm::frontend::resolve_configuration(data / "minimal_sequential.toml", values);
        std::ostringstream ignored;
        return vm::frontend::execute_configuration(config, ignored);
    };
    const auto loose = run(1);
    const auto floored = run(4);
    REQUIRE(vibemaquis::succeeded(loose.status));
    REQUIRE(vibemaquis::succeeded(floored.status));
    std::size_t smallest_loose = std::numeric_limits<std::size_t>::max();
    for (const auto& update : loose.roots.front().updates)
        smallest_loose = std::min(smallest_loose, update.retained_bond_dimension);
    REQUIRE(smallest_loose < 3U);
    for (const auto& update : floored.roots.front().updates) {
        CAPTURE(update.sweep_index, update.bond_index);
        REQUIRE(update.retained_bond_dimension >= 3U);
        REQUIRE_FALSE(update.maximum_limited);
    }
    REQUIRE(*floored.roots.front().energy < *loose.roots.front().energy);
}

TEST_CASE("real execution holds result and checkpoint reservations before callbacks",
          "[frontend][run][atomic][chkp]") {
    const TemporaryDirectory directory;
    auto config = tiny_configuration();
    config.result_yaml = directory.path() / "result.yaml";
    config.opts.chkp.output = directory.path() / "chkp.h5";
    std::size_t ncallbacks = 0U;
    std::ostringstream progress;
    const auto result =
        vm::frontend::execute_configuration(config, progress, [&](std::string_view) {
            ++ncallbacks;
            if (ncallbacks != 1U)
                return;
            std::size_t nreservations = 0U;
            for (const auto& entry : std::filesystem::directory_iterator(directory.path()))
                nreservations += entry.path().filename().string().starts_with(".vm-");
            REQUIRE(nreservations == 2U);
            REQUIRE_FALSE(std::filesystem::exists(*config.result_yaml));
            REQUIRE_FALSE(std::filesystem::exists(*config.opts.chkp.output));
        });
    REQUIRE(vibemaquis::succeeded(result.status));
    REQUIRE(ncallbacks > 0U);
    REQUIRE(std::filesystem::is_regular_file(*config.result_yaml));
    REQUIRE(std::filesystem::is_regular_file(*config.opts.chkp.output));
    for (const auto& entry : std::filesystem::directory_iterator(directory.path()))
        REQUIRE_FALSE(entry.path().filename().string().starts_with(".vm-"));
}

TEST_CASE("reservation and callback failures preserve destinations and clean owned temporaries",
          "[frontend][run][atomic][failure]") {
    const TemporaryDirectory directory;
    auto config = tiny_configuration();
    config.result_yaml = directory.path() / "result.yaml";
    config.opts.chkp.output = directory.path() / "chkp.h5";
    std::ofstream(*config.result_yaml) << "old result";
    config.opts.chkp.output = directory.path() / "missing" / "chkp.h5";
    std::size_t ncallbacks = 0U;
    std::ostringstream progress;
    const auto reservation_failure = vm::frontend::execute_configuration(
        config, progress, [&](std::string_view) { ++ncallbacks; });
    REQUIRE(reservation_failure.status == vibemaquis::Status::runtime_failed);
    REQUIRE(ncallbacks == 0U);
    REQUIRE_FALSE(std::filesystem::exists(*config.opts.chkp.output));
    std::ifstream result_input(*config.result_yaml);
    const std::string result_content((std::istreambuf_iterator<char>(result_input)),
                                     std::istreambuf_iterator<char>());
    REQUIRE(YAML::Load(result_content)["status"].as<std::string>() == "runtime_failed");

    config.opts.chkp.output = directory.path() / "chkp.h5";
    std::ofstream(*config.opts.chkp.output) << "old checkpoint";
    config.verbosity = vm::frontend::Verbosity::site;
    std::ostringstream failed_progress;
    failed_progress.setstate(std::ios::badbit);
    REQUIRE_THROWS_AS(vm::frontend::execute_configuration(config, failed_progress),
                      vm::frontend::FrontendIoError);
    std::ifstream chkp_input(*config.opts.chkp.output);
    std::string chkp_content;
    std::getline(chkp_input, chkp_content);
    REQUIRE(chkp_content == "old checkpoint");
    for (const auto& entry : std::filesystem::directory_iterator(directory.path()))
        REQUIRE_FALSE(entry.path().filename().string().starts_with(".vm-"));
}

TEST_CASE("filesystem-aware output aliases reject symlinks and hard links", "[frontend][run]") {
    const TemporaryDirectory directory;
    const auto input = directory.path() / "tiny.fcidump";
    std::filesystem::copy_file(data / "tiny_c1.fcidump", input);
    const auto toml = directory.path() / "input.toml";
    std::ofstream(toml) << "[input]\nfcidump=\"tiny.fcidump\"\n";

    const auto reject = [&](const std::filesystem::path& alias) {
        auto values = vm::frontend::parse_toml_configuration(toml);
        values.progress_jsonl = alias.filename().string();
        REQUIRE_THROWS_AS(vm::frontend::resolve_configuration(toml, values),
                          vm::frontend::ConfigurationError);
    };

    const auto symbolic = directory.path() / "symbolic.jsonl";
    std::filesystem::create_symlink(input.filename(), symbolic);
    reject(symbolic);
    const auto hard = directory.path() / "hard.jsonl";
    std::filesystem::create_hard_link(input, hard);
    reject(hard);

    auto config = tiny_configuration();
    const auto existing = directory.path() / "existing.jsonl";
    std::ofstream(existing) << "do not replace";
    config.progress_jsonl = existing;
    std::ostringstream progress;
    REQUIRE_THROWS_AS(vm::frontend::execute_configuration(config, progress),
                      vm::frontend::FrontendIoError);
    std::ifstream preserved(existing);
    std::string line;
    std::getline(preserved, line);
    REQUIRE(line == "do not replace");
}

TEST_CASE("coarse operation timing closes solve restart measurement and compression",
          "[frontend][timing][operation]") {
    using vibemaquis::OperationPhase;
    const auto check = [](const vibemaquis::OperationTiming& timing) {
        REQUIRE(timing.wall_seconds() > 0.0);
        for (const auto seconds : timing.seconds)
            REQUIRE(seconds >= 0.0);
        REQUIRE(timing.seconds[static_cast<std::size_t>(OperationPhase::unaccounted)] == 0.0);
    };
    // A record's operation phases add up to its wall time.
    const auto check_yaml = [](const YAML::Node& record) {
        double sum = 0.0;
        for (const auto& item : record["operation"]["seconds"]) {
            REQUIRE(item.second.as<double>() >= 0.0);
            sum += item.second.as<double>();
        }
        REQUIRE(sum == Catch::Approx(record["wall_seconds"].as<double>()).margin(1e-9));
        REQUIRE(record["operation"]["seconds"]["unaccounted"].as<double>() >= 0.0);
        double cleanup = 0.0, checkpoint = 0.0;
        for (const auto& item : record["operation"]["detail_seconds"]) {
            REQUIRE(item.second.as<double>() >= 0.0);
            const auto key = item.first.as<std::string>();
            if (!key.starts_with("checkpoint_norm_"))
                (key.starts_with("cleanup_") ? cleanup : checkpoint) += item.second.as<double>();
        }
        REQUIRE(cleanup ==
                Catch::Approx(record["operation"]["seconds"]["cleanup"].as<double>()).margin(1e-9));
        REQUIRE(
            checkpoint ==
            Catch::Approx(record["operation"]["seconds"]["checkpoint_load_validate"].as<double>())
                .margin(1e-9));
    };
    TemporaryDirectory directory;
    auto config = tiny_configuration();
    config.opts.noise.clear();
    config.opts.execution.cpu_threads = 1U;
    config.opts.max_sweeps = 2U;
    config.opts.chkp.output = directory.path() / "state.h5";
    // No result serialization: coarse collection still runs.
    const auto started = std::chrono::steady_clock::now();
    const auto solved = vibemaquis::run(config.opts);
    const auto elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    REQUIRE(solved.status == vibemaquis::Status::max_sweeps);
    check(solved.operation);
    REQUIRE(solved.wall_seconds == solved.operation.wall_seconds());
    REQUIRE(solved.wall_seconds <= elapsed);
    REQUIRE(elapsed - solved.wall_seconds < 0.02);
    REQUIRE(solved.operation.seconds[static_cast<std::size_t>(OperationPhase::preparation)] > 0.0);
    REQUIRE(solved.operation.seconds[static_cast<std::size_t>(OperationPhase::solve_sweeps)] > 0.0);
    REQUIRE(solved.operation.seconds[static_cast<std::size_t>(OperationPhase::checkpoint_write)] >
            0.0);

    const auto loaded = vibemaquis::load_wf(config.opts.chkp.output->string());
    check(vibemaquis::last_operation_timing());
    const auto compressed = vibemaquis::compress(loaded, 1U, config.opts.execution);
    REQUIRE(compressed.valid());
    const auto compression = vibemaquis::last_operation_timing();
    check(compression);
    REQUIRE(compression.seconds[static_cast<std::size_t>(OperationPhase::compression)] > 0.0);

    config.opts.chkp.restart = config.opts.chkp.output;
    config.opts.chkp.output = directory.path() / "copied.h5";
    config.measurements_output = directory.path() / "measurement.h5";
    config.measure_rdm12 = true;
    config.result_yaml = directory.path() / "result.yaml";
    std::ostringstream human;
    std::string serialized;
    const auto restarted = vm::frontend::execute_configuration(config, human, {}, &serialized);
    REQUIRE(restarted.status == vibemaquis::Status::max_sweeps);
    REQUIRE(restarted.roots.front().sweeps.empty());
    check(restarted.operation);
    REQUIRE(restarted.operation.detail_seconds[static_cast<std::size_t>(
                vibemaquis::OperationDetail::checkpoint_read)] > 0.0);
    REQUIRE(restarted.operation.detail_seconds[static_cast<std::size_t>(
                vibemaquis::OperationDetail::checkpoint_validation)] > 0.0);
    for (const auto detail : {vibemaquis::OperationDetail::checkpoint_norm_algebra,
                              vibemaquis::OperationDetail::checkpoint_norm_engine,
                              vibemaquis::OperationDetail::checkpoint_norm_overlap,
                              vibemaquis::OperationDetail::checkpoint_norm_planning,
                              vibemaquis::OperationDetail::checkpoint_norm_execution})
        REQUIRE(restarted.operation.detail_seconds[static_cast<std::size_t>(detail)] > 0.0);
    const auto& seconds = restarted.operation.seconds;
    REQUIRE(seconds[static_cast<std::size_t>(OperationPhase::preparation)] > 0.0);
    REQUIRE(seconds[static_cast<std::size_t>(OperationPhase::solve_setup)] > 0.0);
    REQUIRE(seconds[static_cast<std::size_t>(OperationPhase::solve_sweeps)] == 0.0);
    REQUIRE(seconds[static_cast<std::size_t>(OperationPhase::checkpoint_load_validate)] > 0.0);
    REQUIRE(seconds[static_cast<std::size_t>(OperationPhase::checkpoint_copy)] > 0.0);
    REQUIRE(seconds[static_cast<std::size_t>(OperationPhase::measurements)] > 0.0);
    REQUIRE(seconds[static_cast<std::size_t>(OperationPhase::measurement_write)] > 0.0);
    REQUIRE(seconds[static_cast<std::size_t>(OperationPhase::result_output)] > 0.0);
    REQUIRE(seconds[static_cast<std::size_t>(OperationPhase::progress_output)] > 0.0);
    const auto record = YAML::Load(serialized);
    check_yaml(record);
    const auto segments = record["timing"]["segments"];
    REQUIRE(segments.size() == 2U);
    for (const auto& segment : segments)
        check_yaml(segment);
    REQUIRE(record["wall_seconds"].as<double>() ==
            Catch::Approx(segments[0]["wall_seconds"].as<double>() +
                          segments[1]["wall_seconds"].as<double>())
                .margin(1e-9));
    REQUIRE(segments[1]["preparation"]["total_wall_seconds"].as<double>() > 0.0);
    REQUIRE(segments[1]["setup"]["total_wall_seconds"].as<double>() > 0.0);
    for (const auto& measurement : record["measurement_timing"]) {
        double sum = 0.0;
        for (const auto& phase : measurement["sweep_seconds"])
            sum += phase.second.as<double>();
        REQUIRE(sum == Catch::Approx(measurement["wall_seconds"].as<double>()).margin(1e-9));
        for (const auto* phase :
             {"elements", "symbolic_plan", "pass_plan", "boundary_storage", "engine_create",
              "engine_destroy", "normalization", "driver", "assembly_validate"})
            REQUIRE(measurement["sweep_seconds"][phase].as<double>() >= 0.0);
    }
    const auto round_trip = YAML::Load(YAML::Dump(record));
    REQUIRE(YAML::Dump(round_trip["operation"]) == YAML::Dump(record["operation"]));
    REQUIRE(YAML::Dump(YAML::LoadFile(config.result_yaml->string())["operation"]) ==
            YAML::Dump(record["operation"]));
    for (std::size_t i = 0; i < seconds.size(); ++i)
        if (seconds[i] > 0.0)
            REQUIRE(human.str().find(std::string(vibemaquis::operation_phase_names[i])) !=
                    std::string::npos);
    REQUIRE_FALSE(record["timing"]["accounted_wall_seconds"]);
}
