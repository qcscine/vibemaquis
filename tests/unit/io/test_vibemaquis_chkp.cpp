#include "catch2/catch_message.hpp"
#include "catch2/matchers/catch_matchers.hpp"
#include "catch2/matchers/catch_matchers_string.hpp"
#include "dmrg/api/application.hpp"
#include "dmrg/api/operation_timing.hpp"
#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/run/checkpoint_session.hpp"
#include "dmrg/run/input_policy.hpp"
#include "dmrg/run/scalar_solver.hpp"
#include "dmrg/run/su2_dmrg.hpp"
#include "dmrg/run/transition.hpp"
#include "dmrg/support/errors.hpp"
#include "dmrg/symmetry/point_group.hpp"
#include "dmrg/tensor/mps.hpp"
#include "dmrg/tensor/reduced_tensor.hpp"
#include "dmrg/tensor/wf_state.hpp"
#include "execution/communicator.hpp"
#include "host_engine.hpp"
#include "io/checkpoint.hpp"
#include "io/fcidump.hpp"
#include "io/result_record.hpp"
#include "vibemaquis/dmrg.hpp"
#include "vibemaquis/progress.hpp"

#include <H5Dpublic.h>
#include <H5Fpublic.h>
#include <H5Ipublic.h>
#include <H5Lpublic.h>
#include <H5Ppublic.h>
#include <H5Spublic.h>
#include <H5Tpublic.h>
#include <H5public.h>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>
#include <cstddef>
#include <exception>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <ios>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>
#include <utility>
#include <variant>
#include <vector>

namespace {
using namespace vibemaquis;

std::pair<DMRGOpts, FcidumpSource> tiny([[maybe_unused]] std::size_t minimum = 2U,
                                        std::size_t maximum = 6U) {
    DMRGOpts request{vibemaquis::FcidumpText{""}, vibemaquis::Su2Sector{0}};
    FcidumpSource source =
        vibemaquis::FcidumpText{"&FCI NORB=2, NELEC=2, MS2=0, ORBSYM=1,1, ISYM=1 &END\n"
                                " -1.0 2 1 0 0\n 0.0 0 0 0 0\n"};
    request.max_bond_dims = {4U, 5U, 6U, 7U};

    request.max_sweeps = maximum;
    request.energy_tol = 1.0e-10;
    request.davidson_max_iterations = 32U;
    request.davidson_tol = 1.0e-10;
    return {std::move(request), std::move(source)};
}

std::pair<DMRGOpts, FcidumpSource> restart_fixture() {
    FcidumpSource source = FcidumpText{"&FCI NORB=4, NELEC=2, MS2=0, ORBSYM=1,1,1,1, ISYM=1 &END\n"
                                       " -1.30 1 1 0 0\n -1.13 2 2 0 0\n"
                                       " -0.96 3 3 0 0\n -0.79 4 4 0 0\n"
                                       " 0.08 2 1 0 0\n 0.07 3 2 0 0\n 0.06 4 3 0 0\n"
                                       " 0.41 1 1 1 1\n 0.44 2 2 2 2\n"
                                       " 0.47 3 3 3 3\n 0.50 4 4 4 4\n"
                                       " 0.09 1 1 2 2\n 0.08 2 2 3 3\n 0.07 3 3 4 4\n"
                                       " 0.0 0 0 0 0\n"};
    DMRGOpts request{vibemaquis::FcidumpText{""}, Su2Sector{0}};
    request.max_bond_dims = {8U};

    request.max_sweeps = 4U;
    request.energy_tol = 2.0e-10;
    request.davidson_max_iterations = 64U;
    request.davidson_tol = 1.0e-10;
    return {std::move(request), std::move(source)};
}

// The restart fixture's orbitals with other integrals, as after an orbital rotation.
FcidumpSource shifted_source() {
    return FcidumpText{"&FCI NORB=4, NELEC=2, MS2=0, ORBSYM=1,1,1,1, ISYM=1 &END\n"
                       " -1.25 1 1 0 0\n -1.16 2 2 0 0\n"
                       " -0.93 3 3 0 0\n -0.81 4 4 0 0\n"
                       " 0.10 2 1 0 0\n 0.05 3 2 0 0\n 0.07 4 3 0 0\n 0.02 3 1 0 0\n"
                       " 0.42 1 1 1 1\n 0.43 2 2 2 2\n"
                       " 0.48 3 3 3 3\n 0.49 4 4 4 4\n"
                       " 0.10 1 1 2 2\n 0.07 2 2 3 3\n 0.08 3 3 4 4\n"
                       " 0.3 0 0 0 0\n"};
}

std::pair<DMRGOpts, FcidumpSource> one_site() {
    FcidumpSource source = FcidumpText{"&FCI NORB=1, NELEC=2, MS2=0, ORBSYM=1, ISYM=1 &END\n"
                                       " 0.7 1 1 1 1\n -1.25 1 1 0 0\n 0.4 0 0 0 0\n"};
    DMRGOpts request{vibemaquis::FcidumpText{""}, Su2Sector{0}};
    request.max_bond_dims = {3U};

    request.max_sweeps = 4U;
    request.davidson_max_iterations = 32U;
    request.davidson_tol = 1.0e-12;

    return {std::move(request), std::move(source)};
}

std::filesystem::path temporary(const auto& name) {
    return std::filesystem::temp_directory_path() /
           ("vibemaquis-hdf5-chkp-" + std::to_string(::getpid()) + "-" + std::string(name));
}

void cleanup(const std::filesystem::path& path) {
    std::error_code ignored;
    std::filesystem::remove_all(path, ignored);
    std::filesystem::remove_all(path.string() + ".tmp", ignored);
}

class HistoryRanks final : public vm::execution::Communicator {
public:
    HistoryRanks(std::size_t rank, std::vector<std::vector<std::byte>>& messages)
        : rank_(rank), messages_(messages) {}
    std::size_t rank() const noexcept override { return rank_; }
    std::size_t size() const noexcept override { return 2U; }
    std::size_t node_rank() const noexcept override { return rank_; }
    std::size_t node_size() const noexcept override { return 2U; }
    std::size_t node_root() const noexcept override { return 0U; }
    void sum(std::span<double>) override { throw std::logic_error("unused history sum"); }
    void max(std::span<std::uint64_t>) override { throw std::logic_error("unused history max"); }
    void gather(std::span<const std::byte>, std::span<std::byte>) override {
        throw std::logic_error("unused history gather");
    }
    void barrier() override { throw std::logic_error("unused history barrier"); }
    void broadcast(std::span<std::byte> bytes, std::size_t root) override {
        REQUIRE(root == 0U);
        if (rank_ == root)
            messages_.emplace_back(bytes.begin(), bytes.end());
        else {
            const auto& message = messages_.at(next_++);
            REQUIRE(message.size() == bytes.size());
            std::copy(message.begin(), message.end(), bytes.begin());
        }
    }

private:
    std::size_t rank_, next_ = 0U;
    std::vector<std::vector<std::byte>>& messages_;
};

std::string bytes(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

dmrg_detail::RestartState read_state(const DMRGOpts& request, const FcidumpSource& source,
                                     const std::filesystem::path& path) {
    auto parsed = dmrg_detail::parse_fcidump(std::get<vibemaquis::FcidumpText>(source).value);
    (void)dmrg_detail::normalize_and_validate(request, parsed.integrals);
    const auto identity = dmrg_detail::chkp_identity(
        request, dmrg_detail::chkp_integral_identity(request, parsed.integrals),
        parsed.integrals.norb);
    return dmrg_detail::read_checkpoint(path.string(), &identity);
}

void check_restart(std::string_view name, std::size_t stop_after) {
    const auto chkp = temporary(std::string(name) + ".h5");
    cleanup(chkp);
    auto [request, request_source] = restart_fixture();
    std::size_t completed = 0U;
    request.progress_callback = [&](const auto& event) {
        if (progress_stage(event) == ProgressStage::sweep_complete && ++completed == stop_after)
            throw std::runtime_error("stop after a complete sweep");
    };
    const auto interrupted = [&] {
        auto opts = request;
        opts.source = request_source;
        opts.chkp = {.restart = {}, .output = chkp.string()};
        return vibemaquis::run(opts);
    }();
    REQUIRE(interrupted.status == Status::runtime_failed);
    REQUIRE(std::filesystem::is_regular_file(chkp));
    request.progress_callback = {};
    REQUIRE(read_state(request, request_source, chkp).next_sweep == stop_after);

    const auto resumed = [&] {
        auto opts = request;
        opts.source = request_source;
        opts.chkp = {.restart = chkp, .output = {}};
        return vibemaquis::run(opts);
    }();
    const auto alias_resumed = [&] {
        auto opts = request;
        opts.source = request_source;
        opts.chkp = {.restart = chkp, .output = chkp};
        return vibemaquis::run(opts);
    }();
    const auto uninterrupted = [&] {
        auto opts = request;
        opts.source = request_source;
        return vibemaquis::run(opts);
    }();
    INFO("resumed: " << resumed.message);
    INFO("uninterrupted: " << uninterrupted.message);
    REQUIRE(resumed.status == uninterrupted.status);
    const auto& resumed_root = resumed.roots.front();
    const auto& uninterrupted_root = uninterrupted.roots.front();
    REQUIRE(resumed_root.energy);
    REQUIRE(uninterrupted_root.energy);
    REQUIRE(std::abs(*resumed_root.energy - *uninterrupted_root.energy) <= 1.0e-10);
    REQUIRE(resumed_root.norm);
    REQUIRE(uninterrupted_root.norm);
    REQUIRE(std::abs(*resumed_root.norm - *uninterrupted_root.norm) <= 1.0e-10);
    REQUIRE_FALSE(resumed_root.updates.empty());
    REQUIRE(resumed_root.updates.front().sweep_index == stop_after);
    REQUIRE(
        resumed_root.updates.front().direction ==
        (stop_after % 2U == 0U ? SweepDirection::left_to_right : SweepDirection::right_to_left));
    REQUIRE(resumed_root.updates.front().bond_index == (stop_after % 2U == 0U ? 0U : 2U));
    const auto first_update = std::find_if(
        uninterrupted_root.updates.begin(), uninterrupted_root.updates.end(),
        [stop_after](const RootUpdateTrace& update) { return update.sweep_index >= stop_after; });
    REQUIRE(static_cast<std::size_t>(std::distance(
                first_update, uninterrupted_root.updates.end())) == resumed_root.updates.size());
    auto expected = first_update;
    for (const auto& actual : resumed_root.updates) {
        REQUIRE(actual.sweep_index == expected->sweep_index);
        REQUIRE(actual.direction == expected->direction);
        REQUIRE(actual.bond_index == expected->bond_index);
        REQUIRE(actual.requested_bond_dimension == expected->requested_bond_dimension);
        REQUIRE(actual.retained_bond_dimension == expected->retained_bond_dimension);
        REQUIRE(actual.retained_full_bond_dimension == expected->retained_full_bond_dimension);
        REQUIRE(std::abs(actual.energy - expected->energy) <= 2.0e-8);
        REQUIRE(std::abs(actual.independent_residual_norm - expected->independent_residual_norm) <=
                1.0e-8);
        REQUIRE(std::abs(actual.discarded_weight - expected->discarded_weight) <= 1.0e-10);
        REQUIRE(std::abs(actual.discarded_fraction - expected->discarded_fraction) <= 1.0e-10);
        REQUIRE(actual.physical_h_napplies == expected->physical_h_napplies);
        REQUIRE(actual.nsolves == expected->nsolves);
        ++expected;
    }
    REQUIRE(alias_resumed.status == resumed.status);
    REQUIRE(alias_resumed.roots.front().energy);
    REQUIRE(std::abs(*alias_resumed.roots.front().energy - *resumed_root.energy) <= 1.0e-10);
    REQUIRE(std::filesystem::is_regular_file(chkp));
    cleanup(chkp);
}

DMRGOpts multi_root_opts(MultiRootMethod method, Backend backend = Backend::CPU) {
    DMRGOpts request{restart_fixture().second, Su2Sector{0}};
    request.max_bond_dims = {8U};
    request.max_sweeps = 8U;
    request.noise = {};
    request.stability_check = false;
    request.energy_tol = 1.0e-10;
    request.davidson_tol = 1.0e-10;
    request.davidson_max_iterations = 64U;
    request.execution.cpu_threads = 1U;
    request.nroots = 3U;
    request.excited_method = method;
    request.execution.backend = backend;
    if (method == MultiRootMethod::state_avg)
        request.weights = {0.5, 0.3, 0.2};
    return request;
}

void require_same_updates(const RootResult& resumed, const RootResult& uninterrupted,
                          std::size_t first_sweep) {
    const auto first = std::find_if(
        uninterrupted.updates.begin(), uninterrupted.updates.end(),
        [&](const RootUpdateTrace& update) { return update.sweep_index >= first_sweep; });
    REQUIRE(static_cast<std::size_t>(std::distance(first, uninterrupted.updates.end())) ==
            resumed.updates.size());
    auto expected = first;
    for (const auto& actual : resumed.updates) {
        REQUIRE(actual.sweep_index == expected->sweep_index);
        REQUIRE(actual.direction == expected->direction);
        REQUIRE(actual.bond_index == expected->bond_index);
        REQUIRE(actual.retained_bond_dimension == expected->retained_bond_dimension);
        REQUIRE(std::abs(actual.energy - expected->energy) <= 2.0e-8);
        ++expected;
    }
}

// Interrupts a multi-root run from its progress callback after `stop_after` complete sweeps
// (counted over all roots), resumes it from the checkpoint and compares it with an
// uninterrupted run.
void check_multi_root_restart(MultiRootMethod method, std::string_view name, std::size_t stop_after,
                              Backend backend = Backend::CPU) {
    CAPTURE(name, stop_after);
    const auto chkp = temporary(std::string(name) + ".h5");
    cleanup(chkp);
    auto request = multi_root_opts(method, backend);
    const auto uninterrupted = run(request);
    INFO("uninterrupted: " << uninterrupted.message);
    REQUIRE(uninterrupted.status == Status::converged);

    const auto stage = method == MultiRootMethod::sequential
                           ? ProgressStage::sweep_complete
                           : ProgressStage::state_avg_sweep_complete;
    std::size_t completed = 0U;
    request.progress_callback = [&](const auto& event) {
        if (progress_stage(event) == stage && ++completed == stop_after)
            throw std::runtime_error("stop after a complete sweep");
    };
    request.chkp.output = chkp;
    const auto interrupted = run(request);
    REQUIRE(interrupted.status == Status::runtime_failed);
    REQUIRE(std::filesystem::is_regular_file(chkp));

    request.progress_callback = {};
    request.chkp = {.restart = chkp, .output = chkp};
    const auto resumed = run(request);
    INFO("resumed: " << resumed.message);
    REQUIRE(resumed.status == uninterrupted.status);
    REQUIRE(resumed.roots.size() == uninterrupted.roots.size());
    // The root the interrupt fell in, and the sweeps it had completed.
    std::size_t active = 0U;
    std::size_t done = stop_after;
    if (method == MultiRootMethod::sequential)
        while (done > uninterrupted.roots[active].sweeps.size()) {
            done -= uninterrupted.roots[active].sweeps.size();
            ++active;
        }
    for (std::size_t root = 0U; root < resumed.roots.size(); ++root) {
        CAPTURE(root);
        const auto& actual = resumed.roots[root];
        const auto& expected = uninterrupted.roots[root];
        REQUIRE(actual.status == expected.status);
        REQUIRE(actual.energy);
        REQUIRE(std::abs(*actual.energy - *expected.energy) <= 1.0e-10);
        if (method == MultiRootMethod::state_avg)
            require_same_updates(actual, expected, stop_after);
        else if (root < active)
            REQUIRE(actual.updates.empty());
        else
            require_same_updates(actual, expected, root == active ? done : 0U);
    }
    REQUIRE_THROWS_WITH(load_wf(chkp.string()),
                        Catch::Matchers::ContainsSubstring("multi-root run"));
    cleanup(chkp);
}

void check(herr_t result) {
    REQUIRE(result >= 0);
}

void delete_object(const std::filesystem::path& path, const char* object) {
    const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
    REQUIRE(file >= 0);
    check(H5Ldelete(file, object, H5P_DEFAULT));
    check(H5Fclose(file));
}

void replace_with_vector_extent(const std::filesystem::path& path, const char* name,
                                hsize_t dimension = std::numeric_limits<hsize_t>::max() / 4U) {
    const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
    REQUIRE(file >= 0);
    const hid_t old_dataset = H5Dopen2(file, name, H5P_DEFAULT);
    REQUIRE(old_dataset >= 0);
    const hid_t type = H5Dget_type(old_dataset);
    REQUIRE(type >= 0);
    check(H5Dclose(old_dataset));
    check(H5Ldelete(file, name, H5P_DEFAULT));
    const hid_t space = H5Screate_simple(1, &dimension, nullptr);
    REQUIRE(space >= 0);
    hid_t properties = H5P_DEFAULT;
    if (dimension != 0U) {
        const hsize_t chunk = 1U;
        properties = H5Pcreate(H5P_DATASET_CREATE);
        REQUIRE(properties >= 0);
        check(H5Pset_chunk(properties, 1, &chunk));
    }
    const hid_t dataset = H5Dcreate2(file, name, type, space, H5P_DEFAULT, properties, H5P_DEFAULT);
    REQUIRE(dataset >= 0);
    check(H5Dclose(dataset));
    if (properties != H5P_DEFAULT)
        check(H5Pclose(properties));
    check(H5Sclose(space));
    check(H5Tclose(type));
    check(H5Fclose(file));
}

void replace_with_shape(const std::filesystem::path& path, const char* name,
                        std::initializer_list<hsize_t> dimensions) {
    const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
    REQUIRE(file >= 0);
    const hid_t old_dataset = H5Dopen2(file, name, H5P_DEFAULT);
    REQUIRE(old_dataset >= 0);
    const hid_t type = H5Dget_type(old_dataset);
    REQUIRE(type >= 0);
    check(H5Dclose(old_dataset));
    check(H5Ldelete(file, name, H5P_DEFAULT));
    const hid_t space =
        H5Screate_simple(static_cast<int>(dimensions.size()), dimensions.begin(), nullptr);
    REQUIRE(space >= 0);
    const hid_t dataset =
        H5Dcreate2(file, name, type, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    REQUIRE(dataset >= 0);
    check(H5Dclose(dataset));
    check(H5Sclose(space));
    check(H5Tclose(type));
    check(H5Fclose(file));
}

// The stored result record with its `operation` key renamed, as records before the operation
// timing were written.
void retire_operation_timing(const std::filesystem::path& path) {
    const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
    REQUIRE(file >= 0);
    const hid_t old_dataset = H5Dopen2(file, "/result_record", H5P_DEFAULT);
    REQUIRE(old_dataset >= 0);
    const hid_t old_space = H5Dget_space(old_dataset);
    hsize_t size = 0U;
    REQUIRE(H5Sget_simple_extent_dims(old_space, &size, nullptr) == 1);
    std::string record(size, '\0');
    check(H5Dread(old_dataset, H5T_NATIVE_UINT8, H5S_ALL, H5S_ALL, H5P_DEFAULT, record.data()));
    check(H5Sclose(old_space));
    check(H5Dclose(old_dataset));
    const auto at = record.find("\noperation:");
    REQUIRE(at != std::string::npos);
    record.replace(at, 11U, "\nretired_operation:");
    check(H5Ldelete(file, "/result_record", H5P_DEFAULT));
    size = record.size();
    const hid_t space = H5Screate_simple(1, &size, nullptr);
    REQUIRE(space >= 0);
    const hid_t dataset = H5Dcreate2(file, "/result_record", H5T_NATIVE_UINT8, space, H5P_DEFAULT,
                                     H5P_DEFAULT, H5P_DEFAULT);
    REQUIRE(dataset >= 0);
    check(H5Dwrite(dataset, H5T_NATIVE_UINT8, H5S_ALL, H5S_ALL, H5P_DEFAULT, record.data()));
    check(H5Dclose(dataset));
    check(H5Sclose(space));
    check(H5Fclose(file));
}

void replace_with_opaque_scalar(const std::filesystem::path& path, const char* name) {
    const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
    REQUIRE(file >= 0);
    check(H5Ldelete(file, name, H5P_DEFAULT));
    const hid_t type = H5Tcreate(H5T_OPAQUE, 1U);
    REQUIRE(type >= 0);
    check(H5Tset_tag(type, "incompatible checkpoint scalar"));
    const hid_t space = H5Screate(H5S_SCALAR);
    REQUIRE(space >= 0);
    const hid_t dataset =
        H5Dcreate2(file, name, type, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    REQUIRE(dataset >= 0);
    check(H5Dclose(dataset));
    check(H5Sclose(space));
    check(H5Tclose(type));
    check(H5Fclose(file));
}

void duplicate_first_charge(const std::filesystem::path& path, const char* name) {
    const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
    REQUIRE(file >= 0);
    const hid_t dataset = H5Dopen2(file, name, H5P_DEFAULT);
    REQUIRE(dataset >= 0);
    const hid_t space = H5Dget_space(dataset);
    REQUIRE(space >= 0);
    const auto count = H5Sget_simple_extent_npoints(space);
    REQUIRE(count >= 6);
    std::vector<std::int32_t> values(static_cast<std::size_t>(count));
    check(H5Dread(dataset, H5T_NATIVE_INT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()));
    std::copy_n(values.begin(), 3U, values.begin() + 3U);
    check(H5Dwrite(dataset, H5T_NATIVE_INT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()));
    check(H5Sclose(space));
    check(H5Dclose(dataset));
    check(H5Fclose(file));
}

void write_u64(const std::filesystem::path& path, const char* name, std::uint64_t value) {
    const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
    REQUIRE(file >= 0);
    const hid_t dataset = H5Dopen2(file, name, H5P_DEFAULT);
    REQUIRE(dataset >= 0);
    check(H5Dwrite(dataset, H5T_NATIVE_UINT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, &value));
    check(H5Dclose(dataset));
    check(H5Fclose(file));
}

template <class T>
hid_t native_type();
template <>
hid_t native_type<double>() {
    return H5T_NATIVE_DOUBLE;
}
template <>
hid_t native_type<std::uint8_t>() {
    return H5T_NATIVE_UINT8;
}
template <>
hid_t native_type<std::uint32_t>() {
    return H5T_NATIVE_UINT32;
}
template <>
hid_t native_type<std::uint64_t>() {
    return H5T_NATIVE_UINT64;
}
template <>
hid_t native_type<std::int32_t>() {
    return H5T_NATIVE_INT32;
}

template <class T>
void mutate_value(const std::filesystem::path& path, const char* name, std::size_t index, T value) {
    const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
    REQUIRE(file >= 0);
    const hid_t dataset = H5Dopen2(file, name, H5P_DEFAULT);
    REQUIRE(dataset >= 0);
    const hid_t space = H5Dget_space(dataset);
    REQUIRE(space >= 0);
    const auto count = H5Sget_simple_extent_npoints(space);
    REQUIRE(count > 0);
    REQUIRE(index < static_cast<std::size_t>(count));
    std::vector<T> values(static_cast<std::size_t>(count));
    check(H5Dread(dataset, native_type<T>(), H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()));
    values[index] = value;
    check(H5Dwrite(dataset, native_type<T>(), H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()));
    check(H5Sclose(space));
    check(H5Dclose(dataset));
    check(H5Fclose(file));
}

void scale_double_dataset(const std::filesystem::path& path, const char* name, double factor) {
    const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
    REQUIRE(file >= 0);
    const hid_t dataset = H5Dopen2(file, name, H5P_DEFAULT);
    REQUIRE(dataset >= 0);
    const hid_t space = H5Dget_space(dataset);
    REQUIRE(space >= 0);
    const auto count = H5Sget_simple_extent_npoints(space);
    REQUIRE(count > 0);
    std::vector<double> values(static_cast<std::size_t>(count));
    check(H5Dread(dataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()));
    for (auto& value : values)
        value *= factor;
    check(H5Dwrite(dataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()));
    check(H5Sclose(space));
    check(H5Dclose(dataset));
    check(H5Fclose(file));
}

void zero_u64_dataset(const std::filesystem::path& path, const char* name) {
    const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
    REQUIRE(file >= 0);
    const hid_t dataset = H5Dopen2(file, name, H5P_DEFAULT);
    REQUIRE(dataset >= 0);
    const hid_t space = H5Dget_space(dataset);
    REQUIRE(space >= 0);
    const auto count = H5Sget_simple_extent_npoints(space);
    REQUIRE(count > 0);
    const std::vector<std::uint64_t> zeros(static_cast<std::size_t>(count));
    check(H5Dwrite(dataset, H5T_NATIVE_UINT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, zeros.data()));
    check(H5Sclose(space));
    check(H5Dclose(dataset));
    check(H5Fclose(file));
}

dmrg_detail::RestartIdentity synthetic_identity() {
    dmrg_detail::RestartIdentity identity;
    identity.integral_identity.assign(64U, '0');
    identity.orbital_order = {0U};
    identity.max_bond_schedule = {1U};
    identity.min_bond_schedule = {1U};
    identity.min_sweeps = 1U;

    identity.max_sweeps = 1U;
    identity.energy_tolerance = 1.0e-10;
    identity.truncation_cutoff = 0.0;
    identity.davidson_max_iterations = 1U;
    identity.davidson_tolerance = 1.0e-10;
    identity.seed = 1U;

    return identity;
}

void write_synthetic_chkp(dmrg_detail::ChkpReservation& reservation) {
    const std::array<std::size_t, 1U> order{0U};
    const std::array<PG, 1U> irreps{PG{0}};
    const auto metadata = dmrg_detail::make_wavefunction_metadata(Sym::su2, order, irreps, 1.0);
    const auto identity = synthetic_identity();

    const ReducedCharge vacuum{0, 0, PG{0}};
    const ReducedCharge target{0, 2, PG{0}};
    ReducedIndex physical;
    physical.insert(vacuum, 1U);
    physical.insert({1, 1, PG{0}}, 1U);
    physical.insert(target, 1U);
    ReducedIndex left;
    left.insert(vacuum, 1U);
    ReducedIndex right;
    right.insert(target, 1U);
    MpsTensor site(std::move(physical), left, right);
    site.element(target, vacuum, target, 0U, 0U, 0U) = 1.0;
    std::array<MpsTensor, 1U> sites{std::move(site)};
    dmrg_detail::write_checkpoint(reservation, identity, metadata, sites, irreps, target,
                                  {.next_sweep = 0U, .energy = -1.0, .converged = true});
}

void create_synthetic_chkp(const std::filesystem::path& path) {
    cleanup(path);
    dmrg_detail::ChkpReservation reservation(path);
    write_synthetic_chkp(reservation);
    REQUIRE(std::filesystem::is_regular_file(path));
}

void require_checkpoint_validation_error(const std::filesystem::path& path,
                                         std::string_view stable_substring) {
    std::optional<std::string> diagnostic;
    try {
        (void)load_wf(path.string());
    } catch (const dmrg_detail::ValidationError& error) {
        diagnostic = error.what();
    } catch (const std::exception& error) {
        FAIL("unexpected exception category: " << error.what());
    }
    REQUIRE(diagnostic);
    REQUIRE(diagnostic->find(stable_substring) != std::string::npos);
}

void create_chkp(const DMRGOpts& request, const FcidumpSource& source,
                 const std::filesystem::path& path) {
    cleanup(path);
    const auto result = [&] {
        auto opts = request;
        opts.source = source;
        opts.chkp = {.restart = {}, .output = path.string()};
        return vibemaquis::run(opts);
    }();
    INFO(result.message);
    REQUIRE(result.status == Status::converged);
    REQUIRE(std::filesystem::is_regular_file(path));
}

void create_chkp(const std::pair<DMRGOpts, FcidumpSource>& input,
                 const std::filesystem::path& path) {
    create_chkp(input.first, input.second, path);
}
} // namespace

TEST_CASE("restarts and loaded states say what the options do not show",
          "[vibemaquis][chkp][restart][load-wf]") {
    const auto contains = [](const DMRGResult& result, std::string_view text) {
        return std::ranges::any_of(result.warnings, [&](const RunWarning& warning) {
            return warning.message.find(text) != std::string::npos;
        });
    };
    auto [request, source] = restart_fixture();
    request.source = source;
    request.max_bond_dims = {8U};
    request.noise = {};
    request.stability_check = false;
    request.execution.cpu_threads = 1U;
    const auto converged_path = temporary("converged-surprise.h5");
    const auto stopped_path = temporary("stopped-surprise.h5");
    cleanup(converged_path);
    cleanup(stopped_path);

    auto run_with = [&](std::optional<std::filesystem::path> restart,
                        std::optional<std::filesystem::path> output) {
        auto opts = request;
        opts.chkp = {.restart = restart, .output = output};
        return run(opts);
    };
    const auto converged = run_with({}, converged_path);
    REQUIRE(converged.status == Status::converged);
    // A loaded state carries the checkpoint's energy, convergence, root and order.
    const auto loaded = load_wf(converged_path.string());
    REQUIRE(loaded.converged() == std::optional<bool>{true});
    REQUIRE(loaded.energy() == converged.roots.front().energy);
    REQUIRE(loaded.root() == 0U);
    REQUIRE(loaded.orbital_order() == std::vector<std::size_t>{0U, 1U, 2U, 3U});
    REQUIRE(converged.roots.front().wf->energy() == converged.roots.front().energy);

    // Raising max_sweeps alone continues a converged checkpoint without sweeping again.
    request.max_sweeps *= 2U;
    const auto raised = run_with(converged_path, {});
    REQUIRE(raised.status == Status::converged);
    REQUIRE(raised.roots.front().sweeps.empty());
    REQUIRE_FALSE(contains(raised, "checkpoint"));
    // A changed control sweeps it again, and says so.
    request.max_bond_dims = {12U};
    const auto changed = run_with(converged_path, {});
    REQUIRE_FALSE(changed.roots.front().sweeps.empty());
    REQUIRE(contains(changed, "the checkpoint had converged; changes to dmrg.bond_dims.max"));

    // A run stopped at max_sweeps: its loaded state says it did not converge.
    request.max_bond_dims = {8U};
    request.max_sweeps = 2U;
    REQUIRE(run_with({}, stopped_path).status == Status::max_sweeps);
    REQUIRE(load_wf(stopped_path.string()).converged() == std::optional<bool>{false});
    REQUIRE(contains(run_with(stopped_path, {}), "already completed 2 sweeps = dmrg.sweeps.max"));
    // Noise entries behind the checkpoint's sweep are not applied, and that is said.
    request.max_sweeps = 20U;
    request.noise = {1.0e-3};
    REQUIRE(contains(run_with(stopped_path, {}),
                     "dmrg.sweeps.noise entries before it are not applied"));
    cleanup(converged_path);
    cleanup(stopped_path);
}

TEST_CASE("a checkpoint whose bonds keep sectors one site cannot reach reads back",
          "[vibemaquis][chkp][load-wf]") {
    // Coronene's localized orbitals: after one sweep at D 16 some bond keeps a sector that its
    // left site reaches and its right site does not.
    DMRGOpts opts{vibemaquis::FcidumpPath{std::string(VM_TEST_SOURCE_DIR) +
                                          "/tests/data/coronene-cas24-24-pm-fiedler-8fold.fcidump"},
                  Su2Sector{0}};
    opts.max_bond_dims = {16U};
    opts.max_sweeps = 1U;
    opts.noise = {};
    opts.stability_check = false;
    opts.execution.cpu_threads = 2U;
    const auto path = temporary("coronene-one-sweep.h5");
    cleanup(path);
    opts.chkp.output = path;
    REQUIRE(published(run(opts).status));
    REQUIRE(load_wf(path.string()).valid());
    cleanup(path);
}

TEST_CASE("load_wf reads each root of a multi-root checkpoint",
          "[vibemaquis][chkp][multi-root][load-wf]") {
    for (const auto method : {MultiRootMethod::state_avg, MultiRootMethod::sequential}) {
        CAPTURE(method == MultiRootMethod::state_avg);
        const auto path = temporary("roots.h5");
        cleanup(path);
        auto request = multi_root_opts(method);
        request.chkp.output = path.string();
        const auto result = run(request);
        INFO(result.message);
        REQUIRE(result.status == Status::converged);
        for (std::size_t root = 0U; root < request.nroots; ++root) {
            CAPTURE(root);
            const auto loaded_rdm = rdm1(load_wf(path.string(), root));
            const auto expected_rdm = rdm1(*result.roots[root].wf);
            const auto loaded = loaded_rdm.values();
            const auto expected = expected_rdm.values();
            REQUIRE(loaded.size() == expected.size());
            for (std::size_t i = 0U; i < loaded.size(); ++i)
                REQUIRE(std::abs(loaded[i] - expected[i]) <= 1.0e-10);
        }
        REQUIRE_THROWS_WITH(load_wf(path.string()),
                            Catch::Matchers::ContainsSubstring("choose a root"));
        REQUIRE_THROWS_AS(load_wf(path.string(), request.nroots), std::invalid_argument);
        cleanup(path);
    }
    const auto single = temporary("single-root.h5");
    create_chkp(tiny(), single);
    REQUIRE_NOTHROW(load_wf(single.string(), 0U));
    REQUIRE_THROWS_WITH(load_wf(single.string(), 1U),
                        Catch::Matchers::ContainsSubstring("holds one root, not root 1"));
    cleanup(single);
}

TEST_CASE("SU2 complete-sweep checkpoints resume with parity", "[vibemaquis][chkp][su2]") {
    check_restart("su2-odd", 1U);
    check_restart("su2-even", 2U);
}

TEST_CASE("multi-root checkpoints resume with parity", "[vibemaquis][chkp][multi-root]") {
    check_multi_root_restart(MultiRootMethod::state_avg, "state-avg-odd", 1U);
    check_multi_root_restart(MultiRootMethod::state_avg, "state-avg-even", 2U);
    const auto sweeps =
        run(multi_root_opts(MultiRootMethod::sequential)).roots.front().sweeps.size();
    REQUIRE(sweeps >= 2U);
    // Within root 0, at its accepted last sweep, and within each projected sweep direction of
    // root 1.
    for (const auto stop_after : {std::size_t{1U}, sweeps, sweeps + 1U, sweeps + 2U})
        check_multi_root_restart(MultiRootMethod::sequential, "sequential", stop_after);
}

#ifndef VM_TEST_CUDA_UNAVAILABLE
TEST_CASE("CUDA multi-root checkpoints resume leftward and rightward device sweeps",
          "[vibemaquis][chkp][multi-root][cuda]") {
    for (const auto stop_after : {std::size_t{1U}, std::size_t{2U}})
        check_multi_root_restart(MultiRootMethod::state_avg, "cuda-state-avg", stop_after,
                                 Backend::CUDA);
    const auto sweeps = run(multi_root_opts(MultiRootMethod::sequential, Backend::CUDA))
                            .roots.front()
                            .sweeps.size();
    REQUIRE(sweeps >= 2U);
    for (const auto stop_after : {std::size_t{1U}, sweeps + 1U, sweeps + 2U})
        check_multi_root_restart(MultiRootMethod::sequential, "cuda-sequential", stop_after,
                                 Backend::CUDA);
}
#endif

TEST_CASE("multi-root checkpoints restart only the same root set",
          "[vibemaquis][chkp][multi-root][identity]") {
    const auto path = temporary("multi-root-identity.h5");
    cleanup(path);
    auto request = multi_root_opts(MultiRootMethod::state_avg);
    request.max_sweeps = 1U;
    request.noise = {};
    request.chkp.output = path;
    REQUIRE(run(request).status == Status::max_sweeps);
    REQUIRE(std::filesystem::is_regular_file(path));
    request.chkp = {.restart = path, .output = {}};
    const auto rejected = [&](DMRGOpts changed) {
        const auto result = run(changed);
        INFO(result.message);
        return result.status == Status::validation_failed &&
               result.message.starts_with("checkpoint identity is incompatible (") &&
               result.message.ends_with("): " + path.string());
    };
    auto changed = request;
    changed.weights = {0.4, 0.4, 0.2};
    const auto refused = run(changed);
    REQUIRE(refused.status == Status::validation_failed);
    REQUIRE(refused.message.find("dmrg.init.method = \"chkp\"") != std::string::npos);
    changed.chkp.restart.reset();
    changed.init_method = InitMethod::chkp;
    changed.init_chkp = path.string();
    const auto reweighted = run(changed);
    INFO(reweighted.message);
    REQUIRE(reweighted.restart == RestartKind::started);
    REQUIRE(reweighted.status == Status::max_sweeps);
    changed = request;
    changed.nroots = 2U;
    changed.weights = {0.5, 0.5};
    REQUIRE(rejected(changed));
    changed = request;
    changed.excited_method = MultiRootMethod::sequential;
    changed.weights.clear();
    REQUIRE(rejected(changed));
    changed = request;
    changed.nroots = 1U;
    changed.weights.clear();
    REQUIRE(rejected(changed));
    REQUIRE(std::filesystem::is_regular_file(path));
    cleanup(path);
}

TEST_CASE("SU2 checkpoints load exact legal dimensions beyond 64-bit cut totals",
          "[vibemaquis][chkp][su2][capacity]") {
    // The 70-site singlet central cut totals more than 2^64 reduced states;
    // sector (1, 1) is exactly 35-dimensional there, so 8 retained states are legal.
    constexpr std::size_t nsites = 70U;
    constexpr std::size_t center = nsites / 2U;
    const std::vector<PG> irreps(nsites, PG{0});
    std::vector<std::size_t> order(nsites);
    std::iota(order.begin(), order.end(), std::size_t{0U});
    std::vector<ReducedIndex> physical;
    for (std::size_t site = 0U; site < nsites; ++site) {
        ReducedIndex local;
        local.insert({0, 0, PG{0}}, 1U);
        local.insert({1, 1, PG{0}}, 1U);
        local.insert({0, 2, PG{0}}, 1U);
        physical.push_back(std::move(local));
    }
    const ReducedCharge target{0, static_cast<int>(nsites), PG{0}};
    std::vector<ReducedIndex> bonds;
    for (const auto& legal : make_su2_legal_bond_capacities(physical, target, 1U).prefix) {
        ReducedIndex bond;
        for (const auto& sector : legal.sectors())
            bond.insert(sector.charge, bonds.size() == center
                                           ? std::min<std::size_t>(sector.reduced_dimension, 8U)
                                           : 1U);
        bonds.push_back(std::move(bond));
    }
    std::vector<MpsTensor> sites;
    std::vector<LocalAlgebra> algebra;
    for (std::size_t site = 0U; site < nsites; ++site) {
        sites.emplace_back(physical[site], bonds[site], bonds[site + 1U]);
        for (auto& block : sites.back().data().blocks())
            block.values.fill(1.0);
        algebra.emplace_back(irreps[site]);
    }

    auto identity = synthetic_identity();
    identity.orbital_order.assign(order.begin(), order.end());
    const auto metadata = dmrg_detail::make_wavefunction_metadata(
        Sym::su2, order, irreps, dmrg_detail::overlap(host_engine(), sites, sites, algebra));
    const auto path = temporary("su2-wide-capacity.h5");
    cleanup(path);
    {
        dmrg_detail::ChkpReservation reservation(path);
        dmrg_detail::write_checkpoint(reservation, identity, metadata, sites, irreps, target,
                                      {.next_sweep = 1U, .energy = -1.0, .converged = true});
    }
    const auto capture = dmrg_detail::read_wavefunction_checkpoint(path.string());
    const auto* state = std::get_if<dmrg_detail::Su2RetainedState>(&capture.state);
    REQUIRE(state != nullptr);
    REQUIRE(state->sites.size() == nsites);
    const auto* single = state->sites[center].left_index().find({1, 1, PG{0}});
    REQUIRE(single != nullptr);
    REQUIRE(single->reduced_dimension == 8U);
    cleanup(path);
}

TEST_CASE("Noisy fixed-D splits retain only reachable bond multiplets",
          "[vibemaquis][chkp][su2][capacity][noise]") {
    auto [opts, source] = restart_fixture();
    opts.source = source;
    opts.max_bond_dims = {16U};
    opts.min_bond_dims = {16U};
    opts.noise = {1.0e-4, 1.0e-4};
    opts.stability_check = false;
    opts.davidson_tol = 1.0e-5;
    opts.davidson_max_iterations = 1000U;
    opts.execution.cpu_threads = 1U;
    const auto path = temporary("noise-reachable-bonds.h5");
    for (const auto nroots : {1U, 2U}) {
        opts.nroots = nroots;
        opts.excited_method = MultiRootMethod::state_avg;
        for (const auto sweeps : {1U, 2U}) {
            CAPTURE(nroots, sweeps);
            cleanup(path);
            opts.max_sweeps = sweeps;
            opts.chkp.output = path;
            const auto result = run(opts);
            INFO(result.message);
            REQUIRE(published(result.status));
            REQUIRE(result.roots.front().wf);
            auto parsed = dmrg_detail::parse_fcidump(std::get<FcidumpText>(source).value);
            const auto identity = dmrg_detail::chkp_identity(
                opts, dmrg_detail::chkp_integral_identity(opts, parsed.integrals),
                parsed.integrals.norb,
                {.method = nroots == 1U ? dmrg_detail::CheckpointMethod::sequential
                                        : dmrg_detail::CheckpointMethod::state_avg,
                 .nroots = nroots,
                 .weights = result.weights});
            const auto loaded = dmrg_detail::read_checkpoint(path.string(), &identity);
            const auto& state = std::get<dmrg_detail::Su2RetainedState>(loaded.capture.state);
            std::vector<ReducedIndex> physical;
            for (const auto& site : state.sites)
                physical.push_back(site.physical_index());
            const auto tables = make_su2_legal_bond_capacities(physical, state.target, nroots);
            const auto& capacities =
                sweeps == 1U || tables.suffix.empty() ? tables.prefix : tables.suffix;
            const auto check = [&](const MpsTensor& site, std::size_t i) {
                const auto bond = [&](const ReducedIndex& index, std::size_t cut) {
                    for (const auto& sector : index.sectors()) {
                        const auto* capacity = capacities[cut].find(sector.charge);
                        REQUIRE(capacity != nullptr);
                        REQUIRE(sector.reduced_dimension <= capacity->reduced_dimension);
                    }
                };
                bond(site.left_index(), i);
                bond(site.right_index(), i + 1U);
            };
            for (std::size_t i = 0U; i < state.sites.size(); ++i)
                check(state.sites[i], i);
            if (nroots == 2U) {
                REQUIRE(loaded.roots);
                REQUIRE(loaded.roots->centers.size() == nroots);
                for (const auto& center : loaded.roots->centers)
                    check(center, loaded.roots->center_site);
            }
            if (nroots == 1U)
                REQUIRE_NOTHROW(dmrg_detail::read_wavefunction_checkpoint(path.string()));
            if (nroots == 2U) {
                write_u64(path, "/roots/center_site", 1U);
                REQUIRE_THROWS_WITH(
                    dmrg_detail::read_checkpoint(path.string(), &identity),
                    Catch::Matchers::ContainsSubstring("centre must be at a sweep end"));
                write_u64(path, "/roots/center_site", loaded.roots->center_site);
                const auto cut = sweeps == 1U ? 1U : state.sites.size() - 1U;
                const auto charge = sweeps == 1U ? ReducedCharge{} : state.target;
                const auto sectors = state.sites[cut - 1U].right_index().sectors();
                const auto found =
                    std::find_if(sectors.begin(), sectors.end(),
                                 [&](const auto& sector) { return sector.charge == charge; });
                REQUIRE(found != sectors.end());
                REQUIRE(found->reduced_dimension == 1U);
                const auto ordinal = static_cast<std::size_t>(found - sectors.begin());
                const auto dims = "/mps/sites/" + std::to_string(cut - 1U) + "/right_dims";
                mutate_value<std::uint64_t>(path, dims.c_str(), ordinal, 2U);
                REQUIRE_THROWS_WITH(dmrg_detail::read_checkpoint(path.string(), &identity),
                                    Catch::Matchers::ContainsSubstring("allowed 1 to 1"));
            }
        }
    }
    cleanup(path);
}

TEST_CASE("terminal checkpoint cursors restart without scalar work",
          "[vibemaquis][chkp][restart][terminal]") {
    const auto path = temporary("terminal-cursor.h5");
    const auto [request, request_source] = tiny();
    create_chkp(request, request_source, path);

    const auto converged_state = read_state(request, request_source, path);
    REQUIRE(converged_state.converged);
    const auto converged = [&] {
        auto opts = request;
        opts.source = request_source;
        opts.chkp = {.restart = path, .output = {}};
        return vibemaquis::run(opts);
    }();
    REQUIRE(converged.status == Status::converged);
    REQUIRE(converged.roots.size() == 1U);
    const auto& converged_root = converged.roots.front();
    REQUIRE(converged_root.status == Status::converged);
    REQUIRE(converged_root.updates.empty());
    REQUIRE(converged_root.sweeps.empty());
    REQUIRE(converged_root.energy == converged_state.previous_energy);
    REQUIRE(converged_root.norm == std::sqrt(converged_state.capture.metadata.norm_squared));
    REQUIRE(converged_root.wf.has_value());
    REQUIRE(converged_root.wf->valid());

    write_u64(path, "/restart/next_sweep", request.max_sweeps);
    mutate_value<std::uint8_t>(path, "/restart/converged", 0U, 0U);
    const auto maximum_state = read_state(request, request_source, path);
    REQUIRE_FALSE(maximum_state.converged);
    REQUIRE(maximum_state.next_sweep == request.max_sweeps);
    const auto maximum = [&] {
        auto opts = request;
        opts.source = request_source;
        opts.chkp = {.restart = path, .output = {}};
        return vibemaquis::run(opts);
    }();
    REQUIRE(maximum.status == Status::max_sweeps);
    REQUIRE(maximum.roots.size() == 1U);
    const auto& maximum_root = maximum.roots.front();
    REQUIRE(maximum_root.status == Status::max_sweeps);
    REQUIRE(maximum_root.updates.empty());
    REQUIRE(maximum_root.sweeps.empty());
    REQUIRE(maximum_root.energy == maximum_state.previous_energy);
    REQUIRE(maximum_root.wf.has_value()); // published unconverged
    REQUIRE(maximum_root.wf->valid());
    cleanup(path);
}

TEST_CASE("checkpoint output rejects lexical FCIDUMP aliases", "[vibemaquis][chkp][path]") {
    auto [request, request_source] = tiny();
    const auto path = temporary("alias.FCIDUMP");
    cleanup(path);
    std::ofstream(path) << std::get<vibemaquis::FcidumpText>(request_source).value;
    const auto original = bytes(path);
    request_source = vibemaquis::FcidumpPath{path.string()};
    const auto alias = path.parent_path() / "." / path.filename();
    REQUIRE([&] {
        auto opts = request;
        opts.source = request_source;
        opts.chkp = {.restart = {}, .output = alias.string()};
        return vibemaquis::run(opts);
    }()
                .status == Status::validation_failed);
    REQUIRE(bytes(path) == original);
    cleanup(path);
}

TEST_CASE("checkpoint setup rejects embedded-NUL paths", "[vibemaquis][chkp][path][validation]") {
    const std::filesystem::path malformed(std::string{"bad\0path", 8U});
    for (const bool restart : {false, true}) {
        CAPTURE(restart);
        ChkpOpts options;
        (restart ? options.restart : options.output) = malformed;
        REQUIRE_THROWS_MATCHES(dmrg_detail::make_chkp_runtime(&options, nullptr),
                               dmrg_detail::ValidationError,
                               Catch::Matchers::MessageMatches(
                                   Catch::Matchers::StartsWith("checkpoint path is malformed")));
    }
}

TEST_CASE("checkpoint reservations are short exclusive and available before callbacks",
          "[vibemaquis][chkp][atomic][reservation]") {
    const auto directory = temporary("reservation-dir");
    cleanup(directory);
    std::filesystem::create_directory(directory);
    const auto target = directory / "chkp.h5";
    {
        dmrg_detail::ChkpReservation first(target);
        dmrg_detail::ChkpReservation second(target);
        REQUIRE(first.temporary_path() != second.temporary_path());
        REQUIRE(first.temporary_path().filename().string().starts_with(".vm-"));
        REQUIRE(second.temporary_path().filename().string().starts_with(".vm-"));
        REQUIRE(std::filesystem::is_regular_file(first.temporary_path()));
        REQUIRE(std::filesystem::is_regular_file(second.temporary_path()));
    }
    REQUIRE(std::filesystem::is_empty(directory));

    auto [request, request_source] = one_site();
    std::size_t ncallbacks = 0U;
    request.progress_callback = [&](const auto&) {
        ++ncallbacks;
        if (ncallbacks != 1U)
            return;
        std::size_t nreservations = 0U;
        for (const auto& entry : std::filesystem::directory_iterator(directory))
            nreservations += entry.path().filename().string().starts_with(".vm-");
        REQUIRE(nreservations == 1U);
        REQUIRE_FALSE(std::filesystem::exists(target));
    };
    REQUIRE(succeeded([&] {
        auto opts = request;
        opts.source = request_source;
        opts.chkp = {.restart = {}, .output = target};
        return vibemaquis::run(opts);
    }()
                          .status));
    REQUIRE(ncallbacks > 0U);
    REQUIRE(std::filesystem::is_regular_file(target));
    for (const auto& entry : std::filesystem::directory_iterator(directory))
        REQUIRE_FALSE(entry.path().filename().string().starts_with(".vm-"));
    cleanup(directory);
}

TEST_CASE("checkpoint reservation move assignment transfers ownership safely",
          "[vibemaquis][chkp][atomic][reservation][host]") {
    const auto directory = temporary("reservation-move-dir");
    cleanup(directory);
    std::filesystem::create_directory(directory);
    const auto source_target = directory / "source.h5";
    const auto destination_target = directory / "destination.h5";
    {
        dmrg_detail::ChkpReservation source(source_target);
        dmrg_detail::ChkpReservation destination(destination_target);
        const auto source_temporary = source.temporary_path();
        const auto destination_temporary = destination.temporary_path();

        destination = std::move(source);

        REQUIRE_FALSE(std::filesystem::exists(destination_temporary));
        REQUIRE(destination.temporary_path() == source_temporary);
        REQUIRE_THROWS_AS(write_synthetic_chkp(source), std::logic_error);
        REQUIRE(std::filesystem::is_regular_file(source_temporary));
        REQUIRE_FALSE(std::filesystem::exists(source_target));
        REQUIRE_FALSE(std::filesystem::exists(destination_target));
    }
    REQUIRE(std::filesystem::is_empty(directory));
    cleanup(directory);
}

TEST_CASE("checkpoint output supports NAME_MAX and replaces target names",
          "[vibemaquis][chkp][atomic][path]") {
    const auto directory = temporary("name-max-dir");
    cleanup(directory);
    std::filesystem::create_directory(directory);
    const long name_max = ::pathconf(directory.c_str(), _PC_NAME_MAX);
    REQUIRE(name_max > 32L);
    const auto maximum = directory / std::string(static_cast<std::size_t>(name_max), 'c');
    auto [request, request_source] = one_site();
    REQUIRE(succeeded([&] {
        auto opts = request;
        opts.source = request_source;
        opts.chkp = {.restart = {}, .output = maximum};
        return vibemaquis::run(opts);
    }()
                          .status));
    REQUIRE(std::filesystem::is_regular_file(maximum));
    REQUIRE_NOTHROW((void)read_state(request, request_source, maximum));

    const auto victim = directory / "victim";
    std::ofstream(victim) << "victim";
    const auto symbolic = directory / "symbolic";
    std::filesystem::create_symlink(victim.filename(), symbolic);
    REQUIRE([&] {
        auto opts = request;
        opts.source = request_source;
        opts.chkp = {.restart = {}, .output = symbolic};
        return vibemaquis::run(opts);
    }()
                .status == Status::converged);
    REQUIRE(std::filesystem::is_regular_file(std::filesystem::symlink_status(symbolic)));
    REQUIRE_NOTHROW((void)read_state(request, request_source, symbolic));
    const auto folder = directory / "folder";
    std::filesystem::create_directory(folder);
    REQUIRE([&] {
        auto opts = request;
        opts.source = request_source;
        opts.chkp = {.restart = {}, .output = folder};
        return vibemaquis::run(opts);
    }()
                .status == Status::runtime_failed);
    const auto fifo = directory / "fifo";
    REQUIRE(::mkfifo(fifo.c_str(), 0600) == 0);
    REQUIRE([&] {
        auto opts = request;
        opts.source = request_source;
        opts.chkp = {.restart = {}, .output = fifo};
        return vibemaquis::run(opts);
    }()
                .status == Status::converged);
    cleanup(directory);
}

TEST_CASE("restart equal to checkpoint is preserved until a validated complete sweep",
          "[vibemaquis][chkp][atomic][restart]") {
    const auto directory = temporary("restart-equals-dir");
    cleanup(directory);
    std::filesystem::create_directory(directory);
    const auto target = directory / "chkp.h5";
    auto [request, request_source] = tiny(3U, 4U);
    std::size_t completed_sweeps = 0U;
    request.progress_callback = [&](const auto& event) {
        if (progress_stage(event) == ProgressStage::sweep_complete && ++completed_sweeps == 1U)
            throw std::runtime_error("stop after complete sweep");
    };
    REQUIRE([&] {
        auto opts = request;
        opts.source = request_source;
        opts.chkp = {.restart = {}, .output = target};
        return vibemaquis::run(opts);
    }()
                .status == Status::runtime_failed);
    request.progress_callback = {};
    REQUIRE(read_state(request, request_source, target).next_sweep == 1U);
    const auto original = bytes(target);

    auto incompatible = request;
    incompatible.orbital_order = {1U, 0U};
    REQUIRE([&] {
        auto opts = incompatible;
        opts.source = request_source;
        opts.chkp = {.restart = target, .output = target};
        return vibemaquis::run(opts);
    }()
                .status == Status::validation_failed);
    REQUIRE(bytes(target) == original);
    REQUIRE(read_state(request, request_source, target).next_sweep == 1U);

    const auto resumed = [&] {
        auto opts = request;
        opts.source = request_source;
        opts.chkp = {.restart = target, .output = target};
        return vibemaquis::run(opts);
    }();
    REQUIRE(succeeded(resumed.status));
    REQUIRE(bytes(target) != original);
    REQUIRE(read_state(request, request_source, target).next_sweep >= 3U);
    for (const auto& entry : std::filesystem::directory_iterator(directory))
        REQUIRE_FALSE(entry.path().filename().string().starts_with(".vm-"));
    cleanup(directory);
}

TEST_CASE("a continued restart rejects a record without operation timing before sweeping",
          "[vibemaquis][chkp][schema]") {
    auto [request, request_source] = tiny();
    const auto path = temporary("retired-record.h5");
    create_chkp(request, request_source, path);
    const auto restart = [&] {
        auto opts = request;
        opts.source = request_source;
        opts.max_sweeps += 1U;
        opts.chkp = {.restart = path.string(), .output = {}};
        return vibemaquis::run(opts);
    };
    REQUIRE(succeeded(restart().status));
    retire_operation_timing(path);
    const auto rejected = restart();
    REQUIRE(rejected.status == Status::validation_failed);
    REQUIRE_THAT(rejected.message, Catch::Matchers::ContainsSubstring("operation-timing"));
    REQUIRE((rejected.roots.empty() || rejected.roots.front().sweeps.empty()));
    std::filesystem::remove(path);
}

TEST_CASE("checkpoint rejects missing objects", "[vibemaquis][chkp][schema]") {
    auto [request, request_source] = tiny();
    const auto path = temporary("schema.h5");

    create_chkp(request, request_source, path);
    delete_object(path, "/result_record");
    REQUIRE([&] {
        auto opts = request;
        opts.source = request_source;
        opts.chkp = {.restart = path.string(), .output = {}};
        return vibemaquis::run(opts);
    }()
                .status == Status::validation_failed);

    create_chkp(request, request_source, path);
    delete_object(path, "/mps/irreps");
    REQUIRE([&] {
        auto opts = request;
        opts.source = request_source;
        opts.chkp = {.restart = path.string(), .output = {}};
        return vibemaquis::run(opts);
    }()
                .status == Status::validation_failed);

    create_chkp(request, request_source, path);
    write_u64(path, "/identity/max_sweeps", 0U);
    REQUIRE_THROWS_AS(load_wf(path.string()), std::invalid_argument);

    create_chkp(request, request_source, path);
    zero_u64_dataset(path, "/mps/sites/0/right_dims");
    REQUIRE_THROWS_AS(load_wf(path.string()), std::invalid_argument);
    cleanup(path);
}

TEST_CASE("host checkpoint schema mutations report stable project validation failures",
          "[vibemaquis][chkp][schema][host]") {
    const auto path = temporary("host-schema-mutations.h5");
    create_synthetic_chkp(path);
    REQUIRE_NOTHROW(load_wf(path.string()));

    SECTION("incompatible scalar datatype") {
        replace_with_opaque_scalar(path, "/restart/next_sweep");
        require_checkpoint_validation_error(path, "checkpoint schema is invalid");
    }
    SECTION("long identity digest") {
        replace_with_vector_extent(path, "/identity/integral_identity", 65U);
        require_checkpoint_validation_error(path, "checkpoint schema is invalid");
    }
    SECTION("short identity digest") {
        replace_with_vector_extent(path, "/identity/integral_identity", 63U);
        require_checkpoint_validation_error(path, "checkpoint schema is invalid");
    }
    SECTION("left charges have count by two shape") {
        replace_with_shape(path, "/mps/sites/0/left_charges", {1U, 2U});
        require_checkpoint_validation_error(path, "checkpoint schema is invalid");
    }
    SECTION("empty bond schedule") {
        replace_with_vector_extent(path, "/identity/max_bond_schedule", 0U);
        require_checkpoint_validation_error(path, "checkpoint schema is invalid");
    }
    SECTION("negative SU2 target") {
        mutate_value<std::int32_t>(path, "/mps/target", 0U, -1);
        require_checkpoint_validation_error(path, "checkpoint schema is invalid");
    }
    SECTION("nonfinite tensor value") {
        mutate_value<double>(path, "/mps/sites/0/values", 0U,
                             std::numeric_limits<double>::quiet_NaN());
        require_checkpoint_validation_error(path, "checkpoint schema is invalid");
    }
    cleanup(path);
}

TEST_CASE("serialized checkpoints reject malformed retained states at the trust boundary",
          "[vibemaquis][chkp][state-validation]") {
    const auto path = temporary("state-validation.h5");
    const auto [request, request_source] = tiny();

    create_chkp(request, request_source, path);
    mutate_value<double>(path, "/restart/norm_squared", 0U,
                         std::numeric_limits<double>::quiet_NaN());
    REQUIRE_THROWS_AS(load_wf(path.string()), std::invalid_argument);

    create_chkp(request, request_source, path);
    scale_double_dataset(path, "/restart/norm_squared", 2.0);
    REQUIRE_THROWS_AS(load_wf(path.string()), std::invalid_argument);

    create_chkp(request, request_source, path);
    scale_double_dataset(path, "/mps/sites/0/values", 2.0);
    REQUIRE_THROWS_AS(load_wf(path.string()), std::invalid_argument);

    create_chkp(request, request_source, path);
    mutate_value<std::uint64_t>(path, "/identity/orbital_order", 1U, 0U);
    REQUIRE_THROWS_AS(load_wf(path.string()), std::invalid_argument);

    create_chkp(request, request_source, path);
    mutate_value<std::int32_t>(path, "/mps/target", 1U, 0);
    REQUIRE_THROWS_AS(load_wf(path.string()), std::invalid_argument);

    create_chkp(request, request_source, path);
    mutate_value<std::uint32_t>(path, "/mps/irreps", 0U, 8U);
    REQUIRE_THROWS_AS(load_wf(path.string()), std::invalid_argument);

    create_chkp(request, request_source, path);
    mutate_value<std::uint64_t>(path, "/mps/sites/1/left_dims", 0U, 2U);
    REQUIRE_THROWS_AS(load_wf(path.string()), std::invalid_argument);

    create_chkp(request, request_source, path);
    zero_u64_dataset(path, "/mps/sites/0/right_dims");
    REQUIRE_THROWS_AS(load_wf(path.string()), std::invalid_argument);

    create_chkp(request, request_source, path);
    duplicate_first_charge(path, "/mps/sites/1/left_charges");
    REQUIRE_THROWS_AS(load_wf(path.string()), std::invalid_argument);
    cleanup(path);
}

TEST_CASE("one-site checkpoint corruption cannot rescale RDM occupations",
          "[vibemaquis][chkp][state-validation][one-orbital]") {
    const auto path = temporary("one-site-state-validation.h5");
    const auto [request, request_source] = one_site();

    create_chkp(request, request_source, path);
    const auto baseline = rdm1(load_wf(path.string()));
    REQUIRE(std::abs(baseline.values().front() - 2.0) < 2.0e-12);
    scale_double_dataset(path, "/restart/norm_squared", 2.0);
    REQUIRE_THROWS_AS(load_wf(path.string()), std::invalid_argument);

    create_chkp(request, request_source, path);
    scale_double_dataset(path, "/mps/sites/0/values", 2.0);
    REQUIRE_THROWS_AS(load_wf(path.string()), std::invalid_argument);
    cleanup(path);
}

TEST_CASE("a restart with no sweeps left still writes its checkpoint output",
          "[vibemaquis][chkp][restart]") {
    const auto path = temporary("converged.h5");
    const auto output = temporary("converged-copy.h5");
    cleanup(output);
    const auto [request, request_source] = tiny();
    create_chkp(request, request_source, path);
    auto opts = request;
    opts.source = request_source;
    opts.chkp = {.restart = path.string(), .output = output.string()};
    const auto converged = vibemaquis::run(opts);
    INFO(converged.message);
    REQUIRE(converged.status == Status::converged);
    REQUIRE(converged.roots.front().sweeps.empty());
    opts.chkp = {.restart = output.string(), .output = {}};
    const auto again = vibemaquis::run(opts);
    REQUIRE(again.status == Status::converged);
    REQUIRE(*again.roots.front().energy == *converged.roots.front().energy);
    cleanup(path);
    cleanup(output);
}

TEST_CASE("checkpoint restarts require the same sites and classify their integrals",
          "[vibemaquis][chkp][identity]") {
    const auto path = temporary("identity.h5");
    const auto [request, request_source] = tiny();
    create_chkp(request, request_source, path);
    const auto restart = [&](const DMRGOpts& changed, const FcidumpSource& source) {
        return [&] {
            auto opts = changed;
            opts.source = source;
            opts.chkp = {.restart = path.string(), .output = {}};
            return vibemaquis::run(opts);
        }();
    };

    auto changed = request;
    changed.orbital_order = {1U, 0U};
    const auto reordered = restart(changed, request_source);
    REQUIRE(reordered.status == Status::validation_failed);
    REQUIRE(reordered.message.starts_with("checkpoint identity is incompatible (orbital order): " +
                                          path.string()));
    REQUIRE(std::filesystem::is_regular_file(path));

    changed = request;
    changed.sector.spin_twice = 2;
    const auto respun = restart(changed, request_source);
    REQUIRE(respun.status == Status::validation_failed);
    REQUIRE(respun.message.find("dmrg.init.method = \"chkp\"") != std::string::npos);

    // A changed control continues the same Hamiltonian; the converged flag no longer holds.
    changed = request;
    changed.davidson_tol *= 0.5;
    const auto retuned = restart(changed, request_source);
    INFO(retuned.message);
    REQUIRE(succeeded(retuned.status));
    REQUIRE(retuned.restart == RestartKind::continued);
    REQUIRE_FALSE(retuned.roots.front().sweeps.empty());
    const auto unchanged = restart(request, request_source);
    REQUIRE(unchanged.restart == RestartKind::continued);
    REQUIRE(unchanged.roots.front().sweeps.empty());

    auto changed_source = request_source;
    auto& changed_text = std::get<FcidumpText>(changed_source).value;
    changed_text.replace(changed_text.find("-1.0"), 4U, "-0.5");
    const auto refused = restart(request, changed_source);
    REQUIRE(refused.status == Status::validation_failed);
    REQUIRE(refused.message.find("dmrg.init.method = \"chkp\"") != std::string::npos);
    auto seeded_opts = request;
    seeded_opts.source = changed_source;
    seeded_opts.init_method = InitMethod::chkp;
    seeded_opts.init_chkp = path.string();
    seeded_opts.max_bond_dims = {1U, 8U};
    const auto rescaled = run(seeded_opts);
    INFO(rescaled.message);
    REQUIRE(succeeded(rescaled.status));
    REQUIRE(rescaled.restart == RestartKind::started);
    REQUIRE(rescaled.roots.front().initial_requested_bond_dimension == 1U);
    REQUIRE(rescaled.roots.front().sweeps.front().sweep_index == 0U);
    const auto cold = [&] {
        auto opts = request;
        opts.source = changed_source;
        return vibemaquis::run(opts);
    }();
    REQUIRE(std::abs(*rescaled.roots.front().energy - *cold.roots.front().energy) <= 1.0e-10);
    REQUIRE_FALSE([&] {
        auto opts = request;
        opts.source = request_source;
        return vibemaquis::run(opts);
    }()
                      .restart);
    cleanup(path);
}

TEST_CASE("checkpoint continuations take the run's sweep limit and controls",
          "[vibemaquis][chkp][restart]") {
    const auto path = temporary("continued-controls.h5");
    cleanup(path);
    auto [request, source] = restart_fixture();
    std::size_t completed = 0U;
    request.progress_callback = [&](const auto& event) {
        if (progress_stage(event) == ProgressStage::sweep_complete && ++completed == 2U)
            throw std::runtime_error("stop after a complete sweep");
    };
    REQUIRE([&] {
        auto opts = request;
        opts.source = source;
        opts.chkp = {.restart = {}, .output = path.string()};
        return vibemaquis::run(opts);
    }()
                .status == Status::runtime_failed);
    request.progress_callback = {};
    request.max_sweeps = 6U;
    request.energy_tol = 1.0e-11;
    const auto continued = [&] {
        auto opts = request;
        opts.source = source;
        opts.chkp = {.restart = path.string(), .output = {}};
        return vibemaquis::run(opts);
    }();
    INFO(continued.message);
    REQUIRE(succeeded(continued.status));
    REQUIRE(continued.restart == RestartKind::continued);
    REQUIRE(continued.roots.front().updates.front().sweep_index == 2U);

    request.max_sweeps = 1U;
    const auto exhausted = [&] {
        auto opts = request;
        opts.source = source;
        opts.chkp = {.restart = path.string(), .output = {}};
        return vibemaquis::run(opts);
    }();
    REQUIRE(exhausted.status == Status::validation_failed);
    REQUIRE(exhausted.message ==
            "checkpoint has completed more sweeps than dmrg.sweeps.max allows: " + path.string());
    cleanup(path);
}

TEST_CASE("a continuation keeps its checkpoint's energy until a resumed sweep completes",
          "[vibemaquis][chkp][restart]") {
    const auto path = temporary("continued-energy.h5");
    cleanup(path);
    auto [request, source] = restart_fixture();
    std::size_t completed = 0U;
    request.progress_callback = [&](const auto& event) {
        if (progress_stage(event) == ProgressStage::sweep_complete && ++completed == 2U)
            throw std::runtime_error("stop after a complete sweep");
    };
    const auto interrupted = [&] {
        auto opts = request;
        opts.source = source;
        opts.chkp = {.restart = {}, .output = path.string()};
        return vibemaquis::run(opts);
    }();
    REQUIRE(interrupted.status == Status::runtime_failed);
    const double checkpointed = interrupted.roots.front().sweeps.back().energy;
    request.progress_callback = [](const auto& event) { // fail inside the first resumed sweep
        if (progress_stage(event) == ProgressStage::update_complete)
            throw std::runtime_error("stop inside the resumed sweep");
    };
    const auto failed = [&] {
        auto opts = request;
        opts.source = source;
        opts.chkp = {.restart = path.string(), .output = {}};
        return vibemaquis::run(opts);
    }();
    REQUIRE(failed.status == Status::runtime_failed);
    REQUIRE(failed.roots.front().energy == checkpointed);
    REQUIRE_FALSE(failed.roots.front().wf.has_value());
    cleanup(path);
}

TEST_CASE("a sequential restart keeps an earlier root stopped at max_sweeps",
          "[vibemaquis][chkp][multi-root][restart]") {
    const auto path = temporary("sequential-max-sweeps.h5");
    cleanup(path);
    auto request = multi_root_opts(MultiRootMethod::sequential);
    request.nroots = 2U;
    request.max_sweeps = 1U; // root 0 stops at max_sweeps and becomes root 1's reference
    std::size_t root = 0U;
    request.progress_callback = [&](const auto& event) {
        if (const auto* begin = std::get_if<RootBeginProgress>(&event))
            root = begin->root_index;
        if (root == 1U && progress_stage(event) == ProgressStage::sweep_complete)
            throw std::runtime_error("stop after root 1's first sweep");
    };
    request.chkp.output = path;
    const auto interrupted = run(request);
    REQUIRE(interrupted.status == Status::runtime_failed);
    REQUIRE(interrupted.roots.front().status == Status::max_sweeps);
    request.progress_callback = {};
    request.chkp = {.restart = path, .output = {}};
    request.max_sweeps = 8U; // root 1 converges on the restart
    const auto restarted = run(request);
    INFO(restarted.message);
    REQUIRE(restarted.roots.size() == 2U);
    REQUIRE(restarted.roots[0].status == Status::max_sweeps);
    REQUIRE(restarted.roots[1].status == Status::converged);
    REQUIRE(restarted.status == Status::max_sweeps);
    for (const auto& published : restarted.roots)
        REQUIRE(published.wf.has_value());
    cleanup(path);
}

TEST_CASE("a converged checkpoint is checked again when the stability check is turned on",
          "[vibemaquis][chkp][restart][stability]") {
    const auto path = temporary("stability-enabled.h5");
    cleanup(path);
    auto [request, source] = restart_fixture();
    request.max_sweeps = 10U;
    const auto unchecked = [&] {
        auto opts = request;
        opts.source = source;
        opts.chkp = {.restart = {}, .output = path.string()};
        return vibemaquis::run(opts);
    }();
    INFO(unchecked.message);
    REQUIRE(succeeded(unchecked.status));
    REQUIRE_FALSE(unchecked.roots.front().instabilities.has_value());
    // The stability check is part of the checkpoint's controls: the restart keeps the state but
    // not its convergence, and runs the check.
    request.stability_check = true;
    const auto checked = [&] {
        auto opts = request;
        opts.source = source;
        opts.chkp = {.restart = path.string(), .output = {}};
        return vibemaquis::run(opts);
    }();
    INFO(checked.message);
    REQUIRE(succeeded(checked.status));
    REQUIRE(checked.restart == RestartKind::continued);
    REQUIRE_FALSE(checked.roots.front().updates.empty());
    REQUIRE(checked.roots.front().instabilities.has_value());
    REQUIRE(std::ranges::any_of(checked.roots.front().sweeps, [](const auto& sweep) {
        return sweep.stability_instabilities.has_value();
    }));
    cleanup(path);
}

TEST_CASE("an interrupted stability check resumes where its checkpoint left it",
          "[vibemaquis][chkp][restart][stability]") {
    const auto path = temporary("stability-resumed.h5");
    auto [request, source] = restart_fixture();
    request.max_sweeps = 10U;
    request.stability_check = true;
    const auto fresh = [&] {
        auto opts = request;
        opts.source = source;
        return vibemaquis::run(opts);
    }();
    INFO(fresh.message);
    REQUIRE(succeeded(fresh.status));
    const auto total = fresh.roots.front().sweeps.size();
    REQUIRE(total >= 2U);
    for (std::size_t stop = 1U; stop < total; ++stop) {
        cleanup(path);
        std::size_t completed = 0U;
        auto interrupted = request;
        interrupted.progress_callback = [&](const auto& event) {
            if (progress_stage(event) == ProgressStage::sweep_complete && ++completed == stop)
                throw std::runtime_error("stop after a complete sweep");
        };
        REQUIRE([&] {
            auto opts = interrupted;
            opts.source = source;
            opts.chkp = {.restart = {}, .output = path.string()};
            return vibemaquis::run(opts);
        }()
                    .status == Status::runtime_failed);
        const auto resumed = [&] {
            auto opts = request;
            opts.source = source;
            opts.chkp = {.restart = path.string(), .output = {}};
            return vibemaquis::run(opts);
        }();
        INFO("stopped after sweep " << stop << ": " << resumed.message);
        REQUIRE(resumed.status == fresh.status);
        REQUIRE(resumed.roots.front().sweeps.back().sweep_index ==
                fresh.roots.front().sweeps.back().sweep_index);
        REQUIRE(resumed.roots.front().instabilities == fresh.roots.front().instabilities);
    }
    cleanup(path);
}

TEST_CASE("a checkpoint of other integrals starts a new run in its stored direction",
          "[vibemaquis][chkp][restart]") {
    for (const std::size_t stop_after : {std::size_t{1U}, std::size_t{2U}}) {
        CAPTURE(stop_after);
        const auto path = temporary("new-hamiltonian-" + std::to_string(stop_after) + ".h5");
        const auto seeded_path =
            temporary("new-hamiltonian-seeded-" + std::to_string(stop_after) + ".h5");
        cleanup(path);
        cleanup(seeded_path);
        auto [request, source] = restart_fixture();
        request.max_sweeps = 8U;
        std::size_t completed = 0U;
        const auto stop_at = [&](std::size_t sweeps) {
            completed = 0U;
            return [&, sweeps](const auto& event) {
                if (progress_stage(event) == ProgressStage::sweep_complete && ++completed == sweeps)
                    throw std::runtime_error("stop after a complete sweep");
            };
        };
        request.progress_callback = stop_at(stop_after);
        REQUIRE([&] {
            auto opts = request;
            opts.source = source;
            opts.chkp = {.restart = {}, .output = path.string()};
            return vibemaquis::run(opts);
        }()
                    .status == Status::runtime_failed);
        request.progress_callback = {};

        const auto shifted = shifted_source();
        const auto cold = [&] {
            auto opts = request;
            opts.source = shifted;
            return vibemaquis::run(opts);
        }();
        REQUIRE(cold.status == Status::converged);
        const auto seeded = [&] {
            auto opts = request;
            opts.source = shifted;
            opts.init_method = InitMethod::chkp;
            opts.init_chkp = path.string();
            return vibemaquis::run(opts);
        }();
        INFO(seeded.message);
        REQUIRE(seeded.status == Status::converged);
        REQUIRE(seeded.restart == RestartKind::started);
        REQUIRE(std::abs(*seeded.roots.front().energy - *cold.roots.front().energy) <= 1.0e-9);
        const auto& first = seeded.roots.front().updates.front();
        REQUIRE(first.sweep_index == 0U);
        REQUIRE(first.direction == (stop_after % 2U == 0U ? SweepDirection::left_to_right
                                                          : SweepDirection::right_to_left));

        // The new run's checkpoints keep its direction, so it continues like any other.
        request.progress_callback = stop_at(1U);
        REQUIRE([&] {
            auto opts = request;
            opts.source = shifted;
            opts.init_method = InitMethod::chkp;
            opts.init_chkp = path.string();
            opts.chkp = {.restart = {}, .output = seeded_path.string()};
            return vibemaquis::run(opts);
        }()
                    .status == Status::runtime_failed);
        request.progress_callback = {};
        const auto state = read_state(request, shifted, seeded_path);
        REQUIRE(state.kind == RestartKind::continued);
        REQUIRE(state.next_sweep == 1U);
        REQUIRE(state.sweep_origin == stop_after % 2U);
        const auto resumed = [&] {
            auto opts = request;
            opts.source = shifted;
            opts.chkp = {.restart = seeded_path.string(), .output = {}};
            return vibemaquis::run(opts);
        }();
        INFO(resumed.message);
        REQUIRE(resumed.status == Status::converged);
        REQUIRE(resumed.restart == RestartKind::continued);
        REQUIRE(resumed.roots.front().updates.front().direction != first.direction);
        REQUIRE(std::abs(*resumed.roots.front().energy - *seeded.roots.front().energy) <= 1.0e-10);
        cleanup(path);
        cleanup(seeded_path);
    }
}

TEST_CASE("state-averaged checkpoints of other integrals start a new run",
          "[vibemaquis][chkp][multi-root][restart]") {
    for (const std::size_t stop_after : {std::size_t{1U}, std::size_t{2U}}) {
        CAPTURE(stop_after);
        const auto path = temporary("state-avg-new-" + std::to_string(stop_after) + ".h5");
        cleanup(path);
        auto request = multi_root_opts(MultiRootMethod::state_avg);
        std::size_t completed = 0U;
        request.progress_callback = [&](const auto& event) {
            if (progress_stage(event) == ProgressStage::state_avg_sweep_complete &&
                ++completed == stop_after)
                throw std::runtime_error("stop after a complete sweep");
        };
        request.chkp.output = path;
        REQUIRE(run(request).status == Status::runtime_failed);
        request.progress_callback = {};
        request.chkp = {};

        DMRGOpts shifted{shifted_source(), Su2Sector{0}};
        shifted.max_bond_dims = request.max_bond_dims;
        shifted.max_sweeps = request.max_sweeps;
        shifted.noise = request.noise;
        shifted.stability_check = request.stability_check;
        shifted.energy_tol = request.energy_tol;
        shifted.davidson_tol = request.davidson_tol;
        shifted.davidson_max_iterations = request.davidson_max_iterations;
        shifted.execution.cpu_threads = 1U;
        shifted.nroots = request.nroots;
        shifted.excited_method = request.excited_method;
        shifted.weights = request.weights;
        const auto cold = run(shifted);
        REQUIRE(cold.status == Status::converged);
        shifted.init_method = InitMethod::chkp;
        shifted.init_chkp = path.string();
        const auto seeded = run(shifted);
        INFO(seeded.message);
        REQUIRE(seeded.status == Status::converged);
        REQUIRE(seeded.restart == RestartKind::started);
        for (std::size_t root = 0U; root < seeded.roots.size(); ++root)
            REQUIRE(std::abs(*seeded.roots[root].energy - *cold.roots[root].energy) <= 1.0e-8);
        REQUIRE(seeded.roots.front().updates.front().direction ==
                (stop_after % 2U == 0U ? SweepDirection::left_to_right
                                       : SweepDirection::right_to_left));
        cleanup(path);
    }
}

TEST_CASE("sequential multi-root checkpoints restart only the same integrals",
          "[vibemaquis][chkp][multi-root][restart]") {
    const auto path = temporary("sequential-new.h5");
    cleanup(path);
    auto request = multi_root_opts(MultiRootMethod::sequential);
    request.max_sweeps = 2U;
    request.chkp.output = path;
    (void)run(request);
    REQUIRE(std::filesystem::is_regular_file(path));
    DMRGOpts shifted{shifted_source(), Su2Sector{0}};
    shifted.max_bond_dims = request.max_bond_dims;
    shifted.nroots = request.nroots;
    shifted.excited_method = request.excited_method;
    shifted.execution.cpu_threads = 1U;
    shifted.chkp.restart = path;
    const auto result = run(shifted);
    REQUIRE(result.status == Status::validation_failed);
    REQUIRE(result.message.find("dmrg.init.method = \"chkp\"") != std::string::npos);
    shifted.chkp.restart.reset();
    shifted.init_method = InitMethod::chkp;
    shifted.init_chkp = path.string();
    REQUIRE(run(shifted).message.find("sequential multi-root") != std::string::npos);
    cleanup(path);
}

TEST_CASE("standalone checkpoint loads ignore the unused bond schedule payload",
          "[vibemaquis][chkp][size]") {
    const auto path = temporary("standalone-schedule.h5");
    create_chkp(tiny(), path);
    replace_with_vector_extent(path, "/identity/max_bond_schedule");
    REQUIRE_NOTHROW(load_wf(path.string()));
    cleanup(path);
}

TEST_CASE("checkpoint metadata validates orbital order as a permutation",
          "[vibemaquis][chkp][orbital-order]") {
    const auto path = temporary("orbital-order.h5");
    create_chkp(tiny(), path);
    REQUIRE(dmrg_detail::CheckpointReader(path.string()).metadata().identity.orbital_order ==
            std::vector<std::uint64_t>{0U, 1U});

    // A repeated orbital and one past the last site are not permutations.
    mutate_value<std::uint64_t>(path, "/identity/orbital_order", 1U, 0U);
    REQUIRE_THROWS_AS(
        dmrg_detail::CheckpointReader(path.string()).metadata().identity.orbital_order,
        std::invalid_argument);
    create_chkp(tiny(), path);
    mutate_value<std::uint64_t>(path, "/identity/orbital_order", 1U, 2U);
    REQUIRE_THROWS_AS(
        dmrg_detail::CheckpointReader(path.string()).metadata().identity.orbital_order,
        std::invalid_argument);
    // No orbitals, and more than the charge representation holds, fail before allocation.
    create_chkp(tiny(), path);
    replace_with_vector_extent(path, "/identity/orbital_order", 0U);
    REQUIRE_THROWS_AS(
        dmrg_detail::CheckpointReader(path.string()).metadata().identity.orbital_order,
        std::invalid_argument);
    create_chkp(tiny(), path);
    replace_with_vector_extent(path, "/identity/orbital_order", 1U << 30U);
    REQUIRE_THROWS_AS(
        dmrg_detail::CheckpointReader(path.string()).metadata().identity.orbital_order,
        std::invalid_argument);
    cleanup(path);
}

TEST_CASE("checkpoint rejects oversized dataset dimensions before allocation",
          "[vibemaquis][chkp][size]") {
    const auto path = temporary("oversized-dimension.h5");
    create_chkp(tiny(), path);
    replace_with_vector_extent(path, "/mps/irreps");
    REQUIRE_THROWS_AS(load_wf(path.string()), std::invalid_argument);

    create_chkp(tiny(), path);
    replace_with_vector_extent(path, "/mps/irreps", 1U << 30U);
    REQUIRE_THROWS_AS(load_wf(path.string()), std::invalid_argument);

    create_chkp(tiny(), path);
    replace_with_vector_extent(path, "/mps/irreps", 1U << 30U);
    replace_with_vector_extent(path, "/identity/orbital_order", 1U << 30U);
    REQUIRE_THROWS_AS(load_wf(path.string()), std::invalid_argument);

    create_chkp(tiny(), path);
    mutate_value<std::uint64_t>(path, "/mps/sites/1/left_dims", 0U,
                                std::numeric_limits<std::uint64_t>::max());
    REQUIRE_THROWS_AS(load_wf(path.string()), std::invalid_argument);

    create_chkp(tiny(), path);
    mutate_value<std::uint64_t>(path, "/mps/sites/0/right_dims", 0U,
                                std::numeric_limits<std::uint64_t>::max());
    REQUIRE_THROWS_AS(load_wf(path.string()), std::invalid_argument);
    cleanup(path);
}

TEST_CASE("checkpoint initialization selects roots and keeps the stored orbital order",
          "[vibemaquis][chkp][init]") {
    for (const auto method : {MultiRootMethod::state_avg, MultiRootMethod::sequential}) {
        const auto path =
            temporary(method == MultiRootMethod::state_avg ? "init-avg.h5" : "init-seq.h5");
        cleanup(path);
        auto request = multi_root_opts(method);
        request.chkp.output = path;
        request.orbital_order = {3U, 2U, 1U, 0U};
        const auto original = run(request);
        INFO(original.message);
        REQUIRE(succeeded(original.status));
        request.chkp = {};
        request.init_method = InitMethod::chkp;
        request.init_chkp = path.string();
        request.init_chkp_root = 1U;
        request.nroots = 1U;
        request.weights.clear();
        request.orbital_order.clear();
        request.fiedler_order = true;
        request.fiedler_bond_dim = 2U;
        const auto selected = run(request);
        INFO(selected.message);
        REQUIRE(succeeded(selected.status));
        REQUIRE(selected.restart == RestartKind::started);
        REQUIRE(selected.input.orbital_order == original.input.orbital_order);
        REQUIRE(selected.roots.front().updates.front().sweep_index == 0U);
        // The selected excited state is a valid initial guess; the new ground-state solve
        // can lower its energy. The reader itself must select exactly the requested root.
        const auto expected = load_wf(path.string(), 1U);
        auto identity = dmrg_detail::RestartIdentity{};
        identity.orbital_order.assign(original.input.orbital_order.begin(),
                                      original.input.orbital_order.end());
        const auto restored = dmrg_detail::read_checkpoint(path.string(), &identity, true, 1U);
        REQUIRE(restored.capture.metadata.energy == expected.energy());
        REQUIRE(restored.capture.metadata.root == 1U);
        REQUIRE_FALSE(restored.roots);
        REQUIRE(restored.next_sweep == 0U);
        request.init_chkp_root = 99U;
        REQUIRE(run(request).status == Status::validation_failed);
        request.init_chkp_root = 0U;
        request.orbital_order = {0U, 1U, 2U, 3U};
        REQUIRE(run(request).message.find("orbital order") != std::string::npos);
        request.orbital_order = original.input.orbital_order;
        REQUIRE(succeeded(run(request).status));
        cleanup(path);
    }
}

TEST_CASE("checkpoint initialization validates its controls before loading",
          "[vibemaquis][chkp][init]") {
    auto [request, source] = tiny();
    request.source = source;
    request.init_method = InitMethod::chkp;
    REQUIRE(run(request).message.find("dmrg.init.chkp is required") != std::string::npos);
    request.init_chkp = "unused.h5";
    request.chkp.restart = "unused.h5";
    REQUIRE(run(request).message.find("input.restart") != std::string::npos);
    request.chkp.restart.reset();
    request.warmup_roots = 2U;
    REQUIRE(run(request).message.find("warmup.roots > 1") != std::string::npos);
    request.warmup_roots = 1U;
    request.init_chkp_root = 0U;
    request.nroots = 2U;
    REQUIRE(run(request).message.find("single-root") != std::string::npos);
    request.init_method = InitMethod::random;
    REQUIRE(run(request).message.find("require dmrg.init.method = chkp") != std::string::npos);
}

TEST_CASE("checkpoint HDF5 failures report HDF5's error and the call site", "[chkp]") {
    const auto path = temporary("not-hdf5.chkp.h5");
    std::ofstream(path) << "not an HDF5 file\n";
    REQUIRE_THROWS_WITH(load_wf(path.string()),
                        Catch::Matchers::ContainsSubstring("HDF5 operation failed: ") &&
                            Catch::Matchers::ContainsSubstring(" at src/io/checkpoint.cpp:"));
    cleanup(path);
}

TEST_CASE("optional checkpoint initialization records the run's decision", "[chkp][init]") {
    auto [request, source] = tiny();
    const auto path = temporary("optional-init.h5");
    request.excited_method = MultiRootMethod::sequential;
    request.source = source;
    create_chkp({request, source}, path);
    request.checkpoint_start = CheckpointStart{.path = path.string()};
    std::string mismatch;
    SECTION("compatible") {}
    SECTION("order") {
        request.orbital_order = {1U, 0U};
        mismatch = "orbital order";
    }
    SECTION("roots") {
        auto stored = request;
        stored.checkpoint_start.reset();
        stored.nroots = 2U;
        stored.excited_method = MultiRootMethod::state_avg;
        create_chkp({stored, source}, path);
        request.nroots = 3U;
        request.excited_method = MultiRootMethod::state_avg;
        mismatch = "root count";
    }
    SECTION("sector") {
        request.sector.spin_twice = 2;
        mismatch = "target electrons, spin or irrep";
    }
    SECTION("method") {
        auto stored = request;
        stored.checkpoint_start.reset();
        stored.nroots = 2U;
        stored.excited_method = MultiRootMethod::sequential;
        create_chkp({stored, source}, path);
        request.nroots = 2U;
        request.excited_method = MultiRootMethod::state_avg;
        mismatch = "multi-root method";
    }
    SECTION("sequential multi-root restriction") {
        auto stored = request;
        stored.checkpoint_start.reset();
        stored.nroots = 2U;
        create_chkp({stored, source}, path);
        request.nroots = 2U;
        mismatch = "sequential multi-root";
    }
    if (!mismatch.empty()) {
        const auto file = H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
        REQUIRE(file >= 0);
        REQUIRE(H5Ldelete(file, "mps/sites/0/values", H5P_DEFAULT) >= 0);
        REQUIRE(H5Fclose(file) >= 0);
    }
    const auto result = run(request);
    INFO(result.message);
    REQUIRE(succeeded(result.status));
    if (mismatch.empty()) {
        REQUIRE(result.restart == RestartKind::started);
        REQUIRE(result.checkpoint_fallback_reason.empty());
    } else {
        REQUIRE_FALSE(result.restart);
        REQUIRE(result.checkpoint_fallback_reason.find(mismatch) != std::string::npos);
        REQUIRE(result.operation
                    .detail_seconds[static_cast<std::size_t>(OperationDetail::checkpoint_read)] ==
                0.0);
        REQUIRE(result.operation.detail_seconds[static_cast<std::size_t>(
                    OperationDetail::checkpoint_norm_engine)] == 0.0);
        const auto record = vm::io::dmrg_result_to_yaml(result);
        REQUIRE(record.find("checkpoint_fallback_reason") != std::string::npos);
        REQUIRE(record.find(mismatch) != std::string::npos);
    }
    cleanup(path);
}

TEST_CASE("optional checkpoint file failures fall back while explicit initialization fails",
          "[chkp][init]") {
    auto [request, source] = tiny();
    const auto path = temporary("corrupt-optional.h5");
    request.source = source;
    request.checkpoint_start = CheckpointStart{.path = path.string()};
    SECTION("missing") {
        cleanup(path);
    }
    SECTION("corrupt") {
        std::ofstream(path) << "not HDF5";
    }
    SECTION("truncated") {
        auto stored = request;
        stored.checkpoint_start.reset();
        create_chkp({stored, source}, path);
        std::filesystem::resize_file(path, 64U);
    }
    const auto result = run(request);
    INFO(result.message);
    REQUIRE(succeeded(result.status));
    REQUIRE_FALSE(result.restart);
    REQUIRE(result.checkpoint_fallback_reason.find("checkpoint schema is invalid") !=
            std::string::npos);
    request.checkpoint_start.reset();
    request.init_method = InitMethod::chkp;
    request.init_chkp = path.string();
    const auto strict = run(request);
    REQUIRE(strict.status == Status::validation_failed);
    REQUIRE(strict.message.find("checkpoint schema is invalid") != std::string::npos);
    cleanup(path);
}

TEST_CASE("checkpoint preparation reads once and excludes I/O from scalar preparation", "[chkp]") {
    auto [request, source] = tiny();
    const auto path = temporary("prepared-init.h5");
    request.source = source;
    create_chkp({request, source}, path);
    {
        request.init_method = InitMethod::chkp;
        request.init_chkp = path.string();
        dmrg_detail::OperationScope operation(OperationPhase::preparation);
        InputSummary summary;
        auto prepared = dmrg_detail::prepare_su2_dmrg(
            request,
            dmrg_detail::prepare_dmrg_input(request, nullptr, dmrg_detail::root_method(request)),
            summary);
        const auto timing = operation.snapshot();
        const auto io =
            timing.seconds[static_cast<std::size_t>(OperationPhase::checkpoint_load_validate)];
        REQUIRE(io > 0.0);
        REQUIRE(prepared.timing().total_wall_seconds + io <= timing.wall_seconds() + 1e-12);
        auto runtime = dmrg_detail::make_chkp_runtime(&request.chkp, &request.source);
        auto prepared_start = prepared.take_checkpoint();
        REQUIRE(prepared_start.has_value());
        cleanup(path);
        REQUIRE_NOTHROW(dmrg_detail::begin_chkp_session(
            runtime, request, prepared.integral_identity(), prepared.irreps(), prepared.target(),
            &*prepared_start));
        REQUIRE(runtime.restart->kind == RestartKind::started);
    }
    cleanup(path);
}

TEST_CASE("checkpoint init rejects identity and sector mismatches before tensor reads", "[chkp]") {
    auto [request, source] = tiny();
    const auto path = temporary("metadata-first.h5");
    request.nroots = 2U;
    request.excited_method = MultiRootMethod::state_avg;
    create_chkp({request, source}, path);
    const auto file = H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
    REQUIRE(file >= 0);
    REQUIRE(H5Ldelete(file, "mps/sites/0/values", H5P_DEFAULT) >= 0);
    REQUIRE(H5Fclose(file) >= 0);
    request.source = source;
    request.init_method = InitMethod::chkp;
    request.init_chkp = path.string();
    std::string mismatch;
    SECTION("root count") {
        request.nroots = 3U;
        mismatch = "root count";
    }
    SECTION("method") {
        request.nroots = 1U;
        mismatch = "multi-root method";
    }
    SECTION("order") {
        request.orbital_order = {1U, 0U};
        mismatch = "orbital order";
    }
    SECTION("sector") {
        request.sector.spin_twice = 2;
        mismatch = "target electrons, spin or irrep";
    }
    dmrg_detail::OperationScope operation(OperationPhase::input);
    const auto rejected = run(request);
    REQUIRE(rejected.status == Status::validation_failed);
    REQUIRE(rejected.message.find(mismatch) != std::string::npos);
    const auto timing = operation.snapshot();
    REQUIRE(
        timing.detail_seconds[static_cast<std::size_t>(OperationDetail::checkpoint_validation)] >
        0.0);
    REQUIRE(timing.detail_seconds[static_cast<std::size_t>(OperationDetail::checkpoint_read)] ==
            0.0);
    REQUIRE(
        timing.detail_seconds[static_cast<std::size_t>(OperationDetail::checkpoint_norm_engine)] ==
        0.0);
    cleanup(path);
}

TEST_CASE("callback busy rejection preserves the outer update even with invalid roots",
          "[chkp][progress]") {
    auto [request, source] = tiny();
    request.source = source;
    bool checked = false;
    request.progress_callback = [&](const ProgressEvent&) {
        if (checked)
            return;
        checked = true;
        const auto saved = dmrg_detail::CurrentUpdate::get();
        dmrg_detail::CurrentUpdate::set("outer update sentinel");
        auto nested = request;
        nested.nroots = 0U;
        nested.excited_method = MultiRootMethod::state_avg;
        nested.progress_callback = {};
        const auto busy = run(nested);
        CHECK(busy.status == Status::busy);
        CHECK(busy.excited_method == MultiRootMethod::state_avg);
        CHECK(dmrg_detail::CurrentUpdate::get() == "outer update sentinel");
        dmrg_detail::CurrentUpdate::set(saved);
    };
    REQUIRE(run(request).status == Status::converged);
    REQUIRE(checked);
}

TEST_CASE("Fiedler checkpoint restart records orbital order time", "[chkp][timing]") {
    auto [request, source] = tiny();
    const auto path = temporary("restart-order-timing.h5");
    request.source = source;
    request.fiedler_order = true;
    request.fiedler_bond_dim = 2U;
    create_chkp({request, source}, path);
    request.chkp.restart = path;
    dmrg_detail::ScalarPhaseTiming timing;
    double metadata_seconds = 0.0;
    ssize_t open_files = -1;
    request.progress_callback = [&](const ProgressEvent&) {
        open_files = H5Fget_obj_count(H5F_OBJ_ALL, H5F_OBJ_FILE);
        metadata_seconds =
            dmrg_detail::active_operation()
                ->snapshot()
                .detail_seconds[static_cast<std::size_t>(OperationDetail::checkpoint_metadata)];
    };
    const auto result = detail::DMRGFrontendAccess::run(request, &timing);
    INFO(result.message);
    REQUIRE(succeeded(result.status));
    REQUIRE(result.restart == RestartKind::continued);
    REQUIRE(metadata_seconds > 0.0);
    REQUIRE(timing.preparation.orbital_order_wall_seconds > 0.0);
    REQUIRE(open_files == 0);
    cleanup(path);
}

TEST_CASE("Fiedler checkpoint order is validated against the current orbital count",
          "[chkp][init]") {
    auto [request, source] = tiny();
    const auto path = temporary("restart-site-count.h5");
    create_chkp({request, source}, path);
    request.source = restart_fixture().second;
    request.chkp.restart = path;
    request.fiedler_order = true;
    request.fiedler_bond_dim = 2U;
    const auto result = run(request);
    REQUIRE(result.status == Status::validation_failed);
    REQUIRE(result.message.find("metadata shape is invalid") != std::string::npos);
    REQUIRE(result.operation
                .detail_seconds[static_cast<std::size_t>(OperationDetail::checkpoint_read)] == 0.0);
    cleanup(path);
}

TEST_CASE("distributed checkpoint history stays on the writer and shares restart controls",
          "[chkp][history]") {
    auto [request, source] = tiny();
    const auto path = temporary("writer-history.h5");
    cleanup(path);
    request.warmup_roots = 2U;
    create_chkp({request, source}, path);
    std::vector<std::vector<std::byte>> messages;
    HistoryRanks writer(0U, messages), reader(1U, messages);
    SECTION("nonwriter needs only the compact summary") {
        const auto saved = dmrg_detail::read_checkpoint(path.string(), nullptr, false, {}, &writer);
        REQUIRE(saved.result_record);
        REQUIRE_FALSE(saved.summary.previous_discarded_weights.empty());
        delete_object(path, "/result_record");
        const auto other = dmrg_detail::read_checkpoint(path.string(), nullptr, false, {}, &reader);
        REQUIRE_FALSE(other.result_record);
        CHECK(other.summary.operation_timing == saved.summary.operation_timing);
        CHECK(other.summary.earlier_root_energies == saved.summary.earlier_root_energies);
        CHECK(other.summary.previous_discarded_weights == saved.summary.previous_discarded_weights);
        CHECK(other.summary.warmup.has_value() == saved.summary.warmup.has_value());
        REQUIRE(messages.size() == 2U);
        REQUIRE(saved.summary.warmup);
        REQUIRE(other.summary.warmup);
        CHECK(other.summary.warmup->selected_root == saved.summary.warmup->selected_root);
        CHECK(other.summary.warmup->sweeps.back().energies ==
              saved.summary.warmup->sweeps.back().energies);
        CHECK(messages.back().size() < 4096U);
    }
    SECTION("writer failure reaches the other rank") {
        delete_object(path, "/result_record");
        CHECK_THROWS_AS(dmrg_detail::read_checkpoint(path.string(), nullptr, false, {}, &writer),
                        dmrg_detail::ValidationError);
        CHECK_THROWS_AS(dmrg_detail::read_checkpoint(path.string(), nullptr, false, {}, &reader),
                        dmrg_detail::ValidationError);
    }
    cleanup(path);
}

TEST_CASE("checkpoint continuation uses cached metadata and the same open file", "[chkp][init]") {
    auto [request, source] = tiny();
    const auto path = temporary("cached-continuation.h5");
    create_chkp({request, source}, path);
    request.source = source;
    request.chkp.restart = path;
    auto input =
        dmrg_detail::prepare_dmrg_input(request, nullptr, dmrg_detail::root_method(request));
    const auto expected = dmrg_detail::chkp_identity(
        request, dmrg_detail::chkp_integral_identity(request, input.input.integrals),
        input.input.integrals.norb);
    // Change the header after caching it, then unlink: neither metadata parsing nor open may
    // repeat.
    const auto file = H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
    REQUIRE(file >= 0);
    auto reader = std::make_unique<dmrg_detail::CheckpointReader>(
        path.string(), dmrg_detail::CheckpointReadLimits{expected.orbital_order.size(),
                                                         expected.max_bond_schedule.size(),
                                                         expected.min_bond_schedule.size()});
    const auto dataset = H5Dopen2(file, "identity/stability_check", H5P_DEFAULT);
    REQUIRE(dataset >= 0);
    const std::uint8_t invalid = 2U;
    REQUIRE(H5Dwrite(dataset, H5T_NATIVE_UINT8, H5S_ALL, H5S_ALL, H5P_DEFAULT, &invalid) >= 0);
    REQUIRE(H5Dclose(dataset) >= 0);
    REQUIRE(H5Fclose(file) >= 0);
    InputSummary summary;
    const auto prepared = dmrg_detail::prepare_su2_dmrg(request, std::move(input), summary);
    auto runtime = dmrg_detail::make_chkp_runtime(&request.chkp, &request.source);
    cleanup(path);
    runtime.reader = std::move(reader);
    REQUIRE_NOTHROW(dmrg_detail::begin_chkp_session(runtime, request, prepared.integral_identity(),
                                                    prepared.irreps(), prepared.target(), nullptr));
    REQUIRE(runtime.restart->kind == RestartKind::continued);
    REQUIRE_FALSE(runtime.reader);
}

TEST_CASE("failed ordering pilots retain the checkpoint fallback reason", "[chkp][init]") {
    auto [request, source] = restart_fixture();
    request.source = source;
    request.davidson_max_iterations = 1U;
    const auto path = temporary("missing-before-pilot.h5");
    cleanup(path);
    request.checkpoint_start = CheckpointStart{.path = path.string()};
    SECTION("Fiedler") {
        request.fiedler_order = true;
        request.fiedler_bond_dim = 4U;
    }
    SECTION("CI-DEAS") {
        request.init_method = InitMethod::ci_deas;
    }
    const auto result = run(request);
    INFO(result.message);
    REQUIRE(result.status == Status::local_nonconvergence);
    REQUIRE(result.checkpoint_fallback_reason.find(path.string()) != std::string::npos);
}

TEST_CASE("sequential multi-root optional initialization avoids checkpoint I/O", "[chkp][init]") {
    auto [request, source] = tiny();
    request.source = source;
    request.nroots = 2U;
    request.excited_method = MultiRootMethod::sequential;
    request.checkpoint_start = CheckpointStart{.path = "missing-sequential.h5"};
    const auto result = run(request);
    REQUIRE(succeeded(result.status));
    REQUIRE(result.checkpoint_fallback_reason.find("sequential multi-root") != std::string::npos);
    REQUIRE(result.operation
                .detail_seconds[static_cast<std::size_t>(OperationDetail::checkpoint_metadata)] ==
            0.0);
}

TEST_CASE("resolved checkpoint orbital order is checked before permutation", "[chkp][init]") {
    auto [request, source] = tiny();
    request.source = source;
    auto input =
        dmrg_detail::prepare_dmrg_input(request, nullptr, dmrg_detail::root_method(request));
    SECTION("length") {
        request.orbital_order = {0U};
    }
    SECTION("repeated") {
        request.orbital_order = {0U, 0U};
    }
    SECTION("out of range") {
        request.orbital_order = {2U, 0U};
    }
    InputSummary summary;
    REQUIRE_THROWS_AS(dmrg_detail::prepare_su2_dmrg(request, std::move(input), summary),
                      dmrg_detail::ValidationError);
}

TEST_CASE("prepared Hamiltonian retains only integral identity and small sweep fields",
          "[chkp][init]") {
    auto [request, source] = tiny();
    request.source = source;
    auto input =
        dmrg_detail::prepare_dmrg_input(request, nullptr, dmrg_detail::root_method(request));
    const auto identity = dmrg_detail::chkp_integral_identity(request, input.input.integrals);
    std::vector<double> diagonal;
    for (std::size_t i = 0U; i < input.input.integrals.norb; ++i)
        diagonal.push_back(input.input.integrals.one_body(i, i));
    InputSummary summary;
    const auto prepared = dmrg_detail::prepare_su2_dmrg(request, std::move(input), summary);
    REQUIRE(prepared.integral_identity() == identity);
    REQUIRE(std::ranges::equal(prepared.one_body_diagonal(), diagonal));
}

TEST_CASE("optional checkpoint corrupted size selects fresh initialization", "[chkp][init]") {
    auto [request, source] = tiny();
    const auto path = temporary("corrupt-size-optional.h5");
    create_chkp({request, source}, path);
    // A corrupt site count is rejected against metadata bounds before allocation.
    replace_with_vector_extent(path, "/mps/irreps", 1U << 30U);
    request.source = source;
    request.checkpoint_start = CheckpointStart{.path = path.string()};
    const auto result = run(request);
    INFO(result.message);
    REQUIRE(succeeded(result.status));
    REQUIRE_FALSE(result.restart);
    REQUIRE(result.checkpoint_fallback_reason.find("metadata shape is invalid") !=
            std::string::npos);
    request.checkpoint_start.reset();
    request.init_method = InitMethod::chkp;
    request.init_chkp = path.string();
    const auto strict = run(request);
    REQUIRE(strict.status == Status::validation_failed);
    REQUIRE(strict.message.find("metadata shape is invalid") != std::string::npos);
    cleanup(path);
}

TEST_CASE("optional checkpoint keeps a supplied reason when sequential roots also reject it",
          "[chkp][init]") {
    auto [request, source] = tiny();
    request.source = source;
    request.nroots = 2U;
    request.excited_method = MultiRootMethod::sequential;
    request.checkpoint_start =
        CheckpointStart{.path = "unused.h5", .fallback_reason = "caller reason"};
    const auto result = run(request);
    REQUIRE(succeeded(result.status));
    REQUIRE(result.checkpoint_fallback_reason.starts_with("caller reason; "));
    REQUIRE(result.checkpoint_fallback_reason.find("sequential multi-root") != std::string::npos);
}

TEST_CASE("adaptive random noise continues the same per-root trajectory after checkpointing",
          "[vibemaquis][chkp][noise][state_avg]") {
    for (const auto nroots : {1U, 2U}) {
        const auto path = temporary("noise-continuation.h5");
        cleanup(path);
        auto [request, source] = restart_fixture();
        request.source = source;
        request.nroots = nroots;
        request.excited_method = MultiRootMethod::state_avg;
        request.max_bond_dims = {4U};
        request.min_bond_dims = {1U};
        request.max_sweeps = 7U;
        request.noise = {0.05, 0.05, 0.01, 0.01};
        request.davidson_tol = 1e-5;
        request.davidson_max_iterations = 1000U;
        request.execution.cpu_threads = 2U;
        const auto complete = run(request);
        INFO(complete.message);
        REQUIRE(published(complete.status));
        request.chkp.output = path.string();
        std::size_t completed = 0U;
        request.progress_callback = [&](const auto& event) {
            if ((progress_stage(event) == ProgressStage::sweep_complete ||
                 progress_stage(event) == ProgressStage::state_avg_sweep_complete) &&
                ++completed == 2U)
                throw std::runtime_error("stop after a complete noisy sweep");
        };
        REQUIRE(run(request).status == Status::runtime_failed);
        request.progress_callback = {};
        request.chkp = {.restart = path.string(), .output = {}};
        const auto resumed = run(request);
        INFO(resumed.message);
        REQUIRE(published(resumed.status));
        REQUIRE(resumed.roots.size() == nroots);
        for (std::size_t root = 0U; root < nroots; ++root)
            for (const auto& update : resumed.roots[root].updates) {
                const auto& all = complete.roots[root].updates;
                const auto found = std::find_if(all.begin(), all.end(), [&](const auto& reference) {
                    return reference.sweep_index == update.sweep_index &&
                           reference.bond_index == update.bond_index;
                });
                REQUIRE(found != all.end());
                CHECK(std::abs(update.energy - found->energy) < 1e-10);
                CHECK(std::abs(update.discarded_weight - found->discarded_weight) < 1e-12);
            }
        cleanup(path);
    }
}
