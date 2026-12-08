#include "checkpoint.hpp"
#include "base/atomic_file.hpp"
#include "base/call_site.hpp"
#include "base/text.hpp"
#include "dmrg/api/operation_timing.hpp"
#include "dmrg/backend/engine.hpp"
#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/run/transition.hpp"
#include "dmrg/support/checked_size.hpp"
#include "dmrg/support/errors.hpp"
#include "dmrg/tensor/index_identity.hpp"
#include "dmrg/tensor/mps.hpp"
#include "dmrg/tensor/reduced_tensor.hpp"
#include "dmrg/tensor/wf_state.hpp"
#include "execution/communicator.hpp"
#include "io/result_record.hpp"
#include "linalg/blas_threads.hpp"
#include "vibemaquis/dmrg.hpp"
#include <H5Dpublic.h>
#include <H5Epublic.h>
#include <H5FDsec2.h>
#include <H5Fpublic.h>
#include <H5Gpublic.h>
#include <H5Ipublic.h>
#include <H5Ppublic.h>
#include <H5Spublic.h>
#include <H5Tpublic.h>
#include <H5public.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <source_location>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>
namespace vibemaquis::dmrg_detail {
namespace {
#if defined(H5_HAVE_THREADSAFE) && H5_HAVE_THREADSAFE
struct Hdf5ApiLock {};
#else
std::mutex hdf5_api_mutex;
struct Hdf5ApiLock {
    Hdf5ApiLock() : lock(hdf5_api_mutex) {}
    std::lock_guard<std::mutex> lock;
};
#endif

// ": <function>: <description>" of the innermost entry of HDF5's error stack, whose automatic
// printing ErrorScope turns off.
std::string hdf5_error() {
    std::string out;
    (void)H5Ewalk2(
        H5E_DEFAULT, H5E_WALK_UPWARD,
        [](unsigned depth, const H5E_error2_t* error, void* data) -> herr_t {
            if (depth == 0U && error->func_name != nullptr && error->desc != nullptr)
                *static_cast<std::string*>(data) =
                    std::string(": ") + error->func_name + ": " + error->desc;
            return 0;
        },
        &out);
    return out;
}

class Id {
public:
    using Closer = herr_t (*)(hid_t);
    Id(hid_t value, Closer closer,
       const std::source_location& where = std::source_location::current())
        : value_(value), closer_(closer) {
        if (value < 0)
            throw std::runtime_error("HDF5 operation failed" + hdf5_error() +
                                     vm::base::call_site(where));
    }
    Id(const Id&) = delete;
    Id& operator=(const Id&) = delete;
    ~Id() { close_noexcept(); }
    [[nodiscard]] operator hid_t() const noexcept { return value_; }

private:
    void close_noexcept() noexcept {
        if (value_ >= 0)
            (void)closer_(std::exchange(value_, -1));
    }
    hid_t value_ = -1;
    Closer closer_ = nullptr;
};
void check(herr_t status, const std::source_location& where = std::source_location::current()) {
    if (status < 0)
        throw std::runtime_error("HDF5 operation failed" + hdf5_error() +
                                 vm::base::call_site(where));
}
template <class T>
struct Hdf;
template <>
struct Hdf<std::uint8_t> {
    static hid_t disk() { return H5T_STD_U8LE; }
    static hid_t memory() { return H5T_NATIVE_UINT8; }
};
template <>
struct Hdf<std::uint32_t> {
    static hid_t disk() { return H5T_STD_U32LE; }
    static hid_t memory() { return H5T_NATIVE_UINT32; }
};
template <>
struct Hdf<std::uint64_t> {
    static hid_t disk() { return H5T_STD_U64LE; }
    static hid_t memory() { return H5T_NATIVE_UINT64; }
};
template <>
struct Hdf<std::int32_t> {
    static hid_t disk() { return H5T_STD_I32LE; }
    static hid_t memory() { return H5T_NATIVE_INT32; }
};
template <>
struct Hdf<std::int64_t> {
    static hid_t disk() { return H5T_STD_I64LE; }
    static hid_t memory() { return H5T_NATIVE_INT64; }
};
template <>
struct Hdf<double> {
    static hid_t disk() { return H5T_IEEE_F64LE; }
    static hid_t memory() { return H5T_NATIVE_DOUBLE; }
};
class ErrorScope {
public:
    ErrorScope() {
        check(H5Eget_auto2(H5E_DEFAULT, &handler_, &client_data_));
        check(H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr));
    }
    ~ErrorScope() { (void)H5Eset_auto2(H5E_DEFAULT, handler_, client_data_); }

private:
    H5E_auto2_t handler_ = nullptr;
    void* client_data_ = nullptr;
};
Id scalar_space() {
    return {H5Screate(H5S_SCALAR), H5Sclose};
}
Id vector_space(hsize_t size) {
    return {H5Screate_simple(1, &size, nullptr), H5Sclose};
}
Id matrix_space(hsize_t rows, hsize_t cols) {
    const hsize_t dimensions[]{rows, cols};
    return {H5Screate_simple(2, dimensions, nullptr), H5Sclose};
}
Id create_group(hid_t parent, const char* name) {
    return {H5Gcreate2(parent, name, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose};
}
Id open_group(hid_t parent, const char* name) {
    return {H5Gopen2(parent, name, H5P_DEFAULT), H5Gclose};
}
std::size_t group_nlinks(hid_t group) {
    H5G_info_t info{};
    check(H5Gget_info(group, &info));
    if (info.nlinks > std::numeric_limits<std::size_t>::max())
        throw std::runtime_error("HDF5 group contains too many objects: " +
                                 vm::base::text(info.nlinks));
    return static_cast<std::size_t>(info.nlinks);
}
template <class T>
void write_scalar(hid_t parent, const char* name, const T& value) {
    auto space = scalar_space();
    Id dataset(
        H5Dcreate2(parent, name, Hdf<T>::disk(), space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT),
        H5Dclose);
    check(H5Dwrite(dataset, Hdf<T>::memory(), H5S_ALL, H5S_ALL, H5P_DEFAULT, &value));
}
template <class T, std::size_t Extent>
void write_vector(hid_t parent, const char* name, std::span<T, Extent> values) {
    using V = std::remove_const_t<T>;
    auto space = vector_space(values.size());
    Id dataset(
        H5Dcreate2(parent, name, Hdf<V>::disk(), space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT),
        H5Dclose);
    if (!values.empty())
        check(H5Dwrite(dataset, Hdf<V>::memory(), H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()));
}
template <class T, std::size_t Extent>
void write_matrix(hid_t parent, const char* name, hsize_t rows, hsize_t cols,
                  std::span<T, Extent> values) {
    using V = std::remove_const_t<T>;
    if ((rows != 0U && cols > std::numeric_limits<hsize_t>::max() / rows) ||
        rows * cols != values.size())
        throw std::logic_error("checkpoint matrix shape mismatch: " + std::string(name) + " is " +
                               vm::base::text(rows) + "x" + vm::base::text(cols) + " but has " +
                               vm::base::text(values.size()) + " values");
    auto space = matrix_space(rows, cols);
    Id dataset(
        H5Dcreate2(parent, name, Hdf<V>::disk(), space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT),
        H5Dclose);
    if (!values.empty())
        check(H5Dwrite(dataset, Hdf<V>::memory(), H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()));
}
Id open_dataset(hid_t parent, const char* name) {
    return {H5Dopen2(parent, name, H5P_DEFAULT), H5Dclose};
}
std::vector<hsize_t> dimensions(hid_t dataset, int expected_rank, const char* name) {
    Id space(H5Dget_space(dataset), H5Sclose);
    const int rank = H5Sget_simple_extent_ndims(space);
    if (rank != expected_rank)
        throw std::runtime_error("HDF5 dataset rank is invalid: " + std::string(name) +
                                 " has rank " + vm::base::text(rank) + ", expected " +
                                 vm::base::text(expected_rank));
    std::vector<hsize_t> out(static_cast<std::size_t>(rank));
    if (rank != 0 && H5Sget_simple_extent_dims(space, out.data(), nullptr) < 0)
        throw std::runtime_error("HDF5 dataset shape is invalid: " + std::string(name) +
                                 " extent cannot be read");
    return out;
}
bool has_link(hid_t parent, const char* name) {
    const auto exists = H5Lexists(parent, name, H5P_DEFAULT);
    check(exists);
    return exists > 0;
}

template <class T>
T read_scalar(hid_t parent, const char* name) {
    auto dataset = open_dataset(parent, name);
    (void)dimensions(dataset, 0, name);
    T value{};
    check(H5Dread(dataset, Hdf<T>::memory(), H5S_ALL, H5S_ALL, H5P_DEFAULT, &value));
    return value;
}
std::size_t vector_extent(hid_t parent, const char* name) {
    auto dataset = open_dataset(parent, name);
    const auto shape = dimensions(dataset, 1, name);
    if (shape[0] > std::numeric_limits<std::size_t>::max())
        throw std::runtime_error("HDF5 vector is too large: " + std::string(name) + " has " +
                                 vm::base::text(shape[0]) + " entries");
    return static_cast<std::size_t>(shape[0]);
}
template <class T>
std::vector<T> read_vector_bounded(hid_t parent, const char* name, std::size_t maximum) {
    auto dataset = open_dataset(parent, name);
    const auto shape = dimensions(dataset, 1, name);
    if (shape[0] > maximum)
        throw std::runtime_error(std::string("HDF5 vector extent is invalid: ") + name + " has " +
                                 vm::base::text(shape[0]) + " entries, at most " +
                                 vm::base::text(maximum) + " allowed");
    const auto count =
        checked_vector_size<T>(static_cast<std::size_t>(shape[0]), "checkpoint vector");
    std::vector<T> values(count);
    if (!values.empty())
        check(H5Dread(dataset, Hdf<T>::memory(), H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()));
    return values;
}
template <class T>
std::vector<T> read_vector_exact(hid_t parent, const char* name, std::size_t expected) {
    auto values = read_vector_bounded<T>(parent, name, expected);
    if (values.size() != expected)
        throw std::runtime_error(std::string("HDF5 vector extent is invalid: ") + name + " has " +
                                 vm::base::text(values.size()) + " entries, expected " +
                                 vm::base::text(expected));
    return values;
}
template <class T>
struct Matrix {
    std::size_t rows, cols;
    std::vector<T> values;
};
template <class T>
Matrix<T> read_matrix_exact(hid_t parent, const char* name, std::size_t rows, std::size_t cols) {
    auto dataset = open_dataset(parent, name);
    const auto shape = dimensions(dataset, 2, name);
    if (shape[0] != rows || shape[1] != cols)
        throw std::runtime_error(std::string("HDF5 matrix extent is invalid: ") + name + " is " +
                                 vm::base::text(shape[0]) + "x" + vm::base::text(shape[1]) +
                                 ", expected " + vm::base::text(rows) + "x" + vm::base::text(cols));
    Matrix<T> out{rows, cols, {}};
    const auto count = checked_size_multiply(rows, cols, "checkpoint matrix");
    out.values.resize(checked_vector_size<T>(count, "checkpoint matrix"));
    if (!out.values.empty())
        check(H5Dread(dataset, Hdf<T>::memory(), H5S_ALL, H5S_ALL, H5P_DEFAULT, out.values.data()));
    return out;
}
std::array<std::int32_t, 3> charge(ReducedCharge value) {
    return {value.spin_twice, value.particle_number, value.point_group.irrep};
}
template <class Index>
void index_arrays(const Index& index, std::vector<std::int32_t>& charges,
                  std::vector<std::uint64_t>& dims) {
    for (const auto& sector : index.sectors()) {
        const auto key = charge(sector.charge);
        charges.insert(charges.end(), key.begin(), key.end());
        if constexpr (std::is_same_v<Index, ReducedIndex>)
            dims.push_back(sector.reduced_dimension);
        else
            dims.push_back(sector.dimension);
    }
}
void write_identity(hid_t file, const RestartIdentity& value) {
    auto group = create_group(file, "identity");
    const std::vector<std::uint8_t> digest(value.integral_identity.begin(),
                                           value.integral_identity.end());
    write_vector(group, "integral_identity", std::span(digest));
    write_scalar(group, "method", static_cast<std::uint8_t>(value.method));
    write_scalar(group, "nroots", value.nroots);
    write_vector(group, "weights", std::span(value.weights));
    write_vector(group, "orbital_order", std::span(value.orbital_order));
    write_vector(group, "max_bond_schedule", std::span(value.max_bond_schedule));
    write_vector(group, "min_bond_schedule", std::span(value.min_bond_schedule));
    write_scalar(group, "min_sweeps", value.min_sweeps);
    write_scalar(group, "max_sweeps", value.max_sweeps);
    write_scalar(group, "energy_tolerance", value.energy_tolerance);
    write_scalar(group, "truncation_cutoff", value.truncation_cutoff);
    write_scalar(group, "davidson_max_iter", value.davidson_max_iterations);
    write_scalar(group, "davidson_tolerance", value.davidson_tolerance);
    write_scalar(group, "initial_seed", value.seed);
    write_vector(group, "noise", std::span(value.noise));
    write_scalar(group, "stability_check", static_cast<std::uint8_t>(value.stability_check));
}
RestartIdentity read_identity(hid_t file, std::size_t nsites, const CheckpointReadLimits& limits) {
    auto group = open_group(file, "identity");
    RestartIdentity out;
    const auto digest = read_vector_exact<std::uint8_t>(group, "integral_identity", 64U);
    out.integral_identity.assign(digest.begin(), digest.end());
    const auto method = read_scalar<std::uint8_t>(group, "method");
    out.nroots = read_scalar<std::uint64_t>(group, "nroots");
    constexpr std::uint64_t maximum_roots = std::uint64_t{1} << 16U;
    if (method > static_cast<std::uint8_t>(CheckpointMethod::state_avg) || out.nroots == 0U ||
        out.nroots > maximum_roots)
        throw std::runtime_error("checkpoint root controls are invalid: method code " +
                                 vm::base::text(method) + ", nroots " + vm::base::text(out.nroots) +
                                 ", maximum " + vm::base::text(maximum_roots));
    out.method = static_cast<CheckpointMethod>(method);
    const auto nweights = out.method == CheckpointMethod::state_avg ? out.nroots : 0U;
    out.weights = read_vector_exact<double>(group, "weights", nweights);
    if (out.method == CheckpointMethod::state_avg &&
        (out.nroots < 2U ||
         !std::ranges::all_of(
             out.weights, [](double weight) { return std::isfinite(weight) && weight > 0.0; })))
        throw std::runtime_error("checkpoint root controls are invalid: state-averaged weights (" +
                                 vm::base::text(out.weights.size()) +
                                 " stored) must be finite and positive, nroots " +
                                 vm::base::text(out.nroots) + " must be at least 2");
    out.orbital_order = read_vector_exact<std::uint64_t>(group, "orbital_order", nsites);
    // Only a schedule as long as the expected one can be equal to it; any other is left empty
    // and compares unequal, without reading an untrusted length.
    const auto read_schedule = [&](const char* name, std::size_t expected_size) {
        const auto extent = vector_extent(group, name);
        if (extent == 0U)
            throw std::runtime_error("checkpoint bond schedule is empty: " + std::string(name));
        return extent == expected_size ? read_vector_exact<std::uint64_t>(group, name, extent)
                                       : std::vector<std::uint64_t>{};
    };
    out.max_bond_schedule = read_schedule("max_bond_schedule", limits.max_schedule);
    out.min_bond_schedule = read_schedule("min_bond_schedule", limits.min_schedule);
    out.min_sweeps = read_scalar<std::uint64_t>(group, "min_sweeps");
    out.max_sweeps = read_scalar<std::uint64_t>(group, "max_sweeps");
    out.energy_tolerance = read_scalar<double>(group, "energy_tolerance");
    out.truncation_cutoff = read_scalar<double>(group, "truncation_cutoff");
    out.davidson_max_iterations = read_scalar<std::uint64_t>(group, "davidson_max_iter");
    out.davidson_tolerance = read_scalar<double>(group, "davidson_tolerance");
    out.seed = read_scalar<std::uint64_t>(group, "initial_seed");
    // One wavefunction-noise prefactor per directional sweep, bounded like the sweep count.
    out.noise = read_vector_bounded<double>(group, "noise", std::size_t{1} << 20U);
    const auto stability_check = read_scalar<std::uint8_t>(group, "stability_check");
    if (stability_check > 1U ||
        !std::ranges::all_of(out.noise, [](double value) { return std::isfinite(value); }))
        throw std::runtime_error("checkpoint convergence controls are invalid: stability_check " +
                                 vm::base::text(stability_check) +
                                 " (expected 0 or 1), noise must be finite");
    out.stability_check = stability_check != 0U;
    return out;
}
void write_common_mps(hid_t mps, std::span<const PG> irreps, auto target) {
    std::vector<std::uint32_t> labels;
    labels.reserve(irreps.size());
    for (auto value : irreps)
        labels.push_back(value.irrep);
    const auto target_values = charge(target);
    write_vector(mps, "irreps", std::span(labels));
    write_vector(mps, "target", std::span(target_values));
}
void write_site(hid_t parent, const MpsTensor& site) {
    std::vector<std::int32_t> left_charges, right_charges;
    std::vector<std::uint64_t> left_dims, right_dims;
    std::vector<double> values;
    index_arrays(site.left_index(), left_charges, left_dims);
    index_arrays(site.right_index(), right_charges, right_dims);
    for (const auto& block : site.data().blocks())
        values.insert(values.end(), block.values.data(), block.values.data() + block.values.size());
    write_matrix(parent, "left_charges", left_dims.size(), 3U, std::span(left_charges));
    write_vector(parent, "left_dims", std::span(left_dims));
    write_matrix(parent, "right_charges", right_dims.size(), 3U, std::span(right_charges));
    write_vector(parent, "right_dims", std::span(right_dims));
    write_vector(parent, "values", std::span(values));
}
ReducedCharge reduced_charge(const std::int32_t* value, std::size_t nsites) {
    if (nsites > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) / 2U)
        throw std::runtime_error("checkpoint site count exceeds the SU2 charge representation: " +
                                 vm::base::text(nsites) + " sites");
    const auto limit = static_cast<std::int32_t>(2U * nsites);
    if (value[0] < 0 || value[0] > limit || value[1] < 0 || value[1] > limit ||
        ((value[0] - value[1]) & 1) != 0 || value[2] < 0 || value[2] > 7)
        throw std::runtime_error("SU2 charge is invalid: (" + vm::base::text(value[0]) + ", " +
                                 vm::base::text(value[1]) + ", " + vm::base::text(value[2]) +
                                 ") for " + vm::base::text(nsites) + " sites");
    return {value[0], value[1], PG{static_cast<unsigned>(value[2])}};
}
template <class Index, class MakeCharge>
Index read_index(hid_t group, const char* charge_name, const char* dimension_name,
                 std::size_t nsites, MakeCharge make_charge, const Index& capacity) {
    const auto count = vector_extent(group, dimension_name);
    if (count == 0U || count > capacity.size())
        throw std::runtime_error(
            "checkpoint index shape is invalid: " + std::string(dimension_name) + " has " +
            vm::base::text(count) + " entries, capacity " + vm::base::text(capacity.size()));
    const auto charges = read_matrix_exact<std::int32_t>(group, charge_name, count, 3U);
    const auto dims = read_vector_exact<std::uint64_t>(group, dimension_name, count);
    Index out;
    for (std::size_t i = 0; i < dims.size(); ++i) {
        const auto value = make_charge(charges.values.data() + 3U * i, nsites);
        if (out.find(value) != nullptr)
            throw std::runtime_error("checkpoint index charges are duplicated: " +
                                     std::string(charge_name) + " row " + vm::base::text(i));
        const auto* allowed = capacity.find(value);
        const std::size_t maximum = [&] {
            if constexpr (std::is_same_v<Index, ReducedIndex>)
                return allowed == nullptr ? 0U : allowed->reduced_dimension;
            else
                return allowed == nullptr ? 0U : allowed->dimension;
        }();
        if (dims[i] == 0U || dims[i] > maximum)
            throw std::runtime_error(
                "checkpoint index dimension is invalid: " + std::string(dimension_name) + "[" +
                vm::base::text(i) + "] = " + vm::base::text(dims[i]) + ", allowed 1 to " +
                vm::base::text(maximum));
        out.insert(value, static_cast<std::size_t>(dims[i]));
    }
    if (out.size() != dims.size())
        throw std::runtime_error("checkpoint index charges are duplicated: " +
                                 std::string(charge_name) + " holds " + vm::base::text(out.size()) +
                                 " distinct sectors for " + vm::base::text(dims.size()) + " rows");
    return out;
}
std::size_t su2_nvalues(const ReducedIndex& physical, const ReducedIndex& left,
                        const ReducedIndex& right) {
    std::size_t total = 0U;
    const ProductBasis product(physical, left);
    for (const auto& sector : right.sectors()) {
        const auto block = checked_size_multiply(
            product.size(sector.charge), sector.reduced_dimension, "checkpoint SU2 block storage");
        if (block > std::numeric_limits<std::size_t>::max() - total)
            throw std::runtime_error(
                "checkpoint tensor storage is too large: " + vm::base::text(total) +
                " values already plus a block of " + vm::base::text(block));
        total += block;
    }
    (void)checked_vector_size<double>(total, "checkpoint SU2 tensor storage");
    return total;
}
void restore_values(const std::vector<double>& values, auto blocks) {
    std::size_t cursor = 0U;
    for (auto& block : blocks) {
        if (block.values.size() > values.size() - cursor)
            throw std::runtime_error("checkpoint block values are invalid: block needs " +
                                     vm::base::text(block.values.size()) + " values, " +
                                     vm::base::text(values.size() - cursor) + " remain");
        std::copy_n(values.data() + cursor, block.values.size(), block.values.data());
        cursor += block.values.size();
    }
    if (cursor != values.size() ||
        !std::ranges::all_of(values, [](double v) { return std::isfinite(v); }))
        throw std::runtime_error("checkpoint tensor values are invalid: consumed " +
                                 vm::base::text(cursor) + " of " + vm::base::text(values.size()) +
                                 " values, or a value is not finite");
}
MpsTensor read_su2_site(hid_t parent, const char* name, std::size_t site_index,
                        std::span<const PG> irreps, const ReducedIndex& left_capacity,
                        const ReducedIndex& right_capacity) {
    auto group = open_group(parent, name);
    const auto nsites = irreps.size();
    ReducedIndex physical;
    physical.insert({0, 0, PG{0}}, 1U);
    physical.insert({1, 1, irreps[site_index]}, 1U);
    physical.insert({0, 2, irreps[site_index] + irreps[site_index]}, 1U);
    auto left = read_index<ReducedIndex>(group, "left_charges", "left_dims", nsites, reduced_charge,
                                         left_capacity);
    auto right = read_index<ReducedIndex>(group, "right_charges", "right_dims", nsites,
                                          reduced_charge, right_capacity);
    const auto count = su2_nvalues(physical, left, right);
    const auto values = read_vector_exact<double>(group, "values", count);
    // The bonds as the run kept them: a split keeps a bond sector its neighbour reaches even where
    // this site does not, so pruning here would make the two sides of a bond disagree.
    auto tensor =
        MpsTensor::from_exact_bonds(std::move(physical), std::move(left), std::move(right));
    restore_values(values, tensor.data().blocks());
    return tensor;
}
} // namespace

struct ChkpReservation::Impl {
    explicit Impl(const std::filesystem::path& target) : atomic(target) {
        [[maybe_unused]] Hdf5ApiLock hdf5_api_lock;
        ErrorScope errors;
        file = H5Fcreate(atomic.temporary_path().c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
        if (file < 0)
            throw std::runtime_error("cannot create HDF5 temporary for " + target.string() +
                                     hdf5_error());
    }

    ~Impl() {
        if (file >= 0) {
            [[maybe_unused]] Hdf5ApiLock hdf5_api_lock;
            (void)H5Fclose(std::exchange(file, -1));
        }
    }

    vm::base::AtomicFile atomic;
    hid_t file = -1;
};

ChkpReservation::ChkpReservation(const std::filesystem::path& target)
    : impl_(std::make_unique<Impl>(target)) {}
ChkpReservation::ChkpReservation(ChkpReservation&&) noexcept = default;
ChkpReservation& ChkpReservation::operator=(ChkpReservation&&) noexcept = default;
ChkpReservation::~ChkpReservation() = default;
std::filesystem::path ChkpReservation::temporary_path() const {
    return impl_->atomic.temporary_path();
}

namespace {
// Flushes and closes a reserved file; the caller holds the HDF5 API lock.
void close_reserved(ChkpReservation::Impl& impl) {
    check(H5Fflush(impl.file, H5F_SCOPE_GLOBAL));
    const auto file = std::exchange(impl.file, -1);
    if (H5Fclose(file) < 0)
        throw std::runtime_error("HDF5 close failed" + hdf5_error());
}

// Writes one tensor per root as `name[root, ...]`, root by root through hyperslabs;
// `values(root)` returns that root's row-major values.
template <class Values>
void write_root_tensors(hid_t parent, const char* name, std::span<const hsize_t> root_shape,
                        std::size_t nroots, Values&& values_of) {
    std::vector<hsize_t> shape{nroots};
    shape.insert(shape.end(), root_shape.begin(), root_shape.end());
    hsize_t root_size = 1U;
    for (const auto extent : root_shape)
        root_size *= extent;
    Id file_space(H5Screate_simple(static_cast<int>(shape.size()), shape.data(), nullptr),
                  H5Sclose);
    Id dataset(
        H5Dcreate2(parent, name, H5T_IEEE_F64LE, file_space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT),
        H5Dclose);
    Id memory_space(H5Screate_simple(1, &root_size, nullptr), H5Sclose);
    std::vector<hsize_t> start(shape.size(), 0U), count(shape);
    count.front() = 1U;
    for (std::size_t root = 0; root < nroots; ++root) {
        const std::span<const double> values = values_of(root);
        if (values.size() != root_size)
            throw std::logic_error("RDM output shape mismatch: " + std::string(name) + " root " +
                                   vm::base::text(root) + " has " + vm::base::text(values.size()) +
                                   " values, expected " + vm::base::text(root_size));
        start.front() = root;
        check(H5Sselect_hyperslab(file_space, H5S_SELECT_SET, start.data(), nullptr, count.data(),
                                  nullptr));
        check(H5Dwrite(dataset, H5T_NATIVE_DOUBLE, memory_space, file_space, H5P_DEFAULT,
                       values.data()));
    }
}
} // namespace

namespace {
void write_text(hid_t parent, const char* name, std::string_view value) {
    auto space = scalar_space();
    Id type(H5Tcopy(H5T_C_S1), H5Tclose);
    check(H5Tset_size(type, value.size() + 1U));
    check(H5Tset_cset(type, H5T_CSET_UTF8));
    Id dataset(H5Dcreate2(parent, name, type, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT),
               H5Dclose);
    const std::string text(value);
    check(H5Dwrite(dataset, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, text.c_str()));
}

template <class Root>
void write_measurement_roots(hid_t group, std::span<const Root> roots, bool compressed = false) {
    std::vector<std::int64_t> numbers;
    std::vector<double> energies;
    numbers.reserve(roots.size());
    energies.reserve(roots.size());
    for (const auto& root : roots) {
        numbers.push_back(static_cast<std::int64_t>(root.root));
        energies.push_back(root.energy);
    }
    write_vector(group, "roots", std::span<const std::int64_t>(numbers));
    write_vector(group, "energies", std::span<const double>(energies));
    write_text(group, "state", compressed ? "compressed" : "run");
}

template <class Pair>
void write_measurement_pairs(hid_t group, std::span<const Pair> pairs) {
    std::vector<std::int64_t> bras, kets;
    bras.reserve(pairs.size());
    kets.reserve(pairs.size());
    for (const auto& pair : pairs) {
        bras.push_back(static_cast<std::int64_t>(pair.bra));
        kets.push_back(static_cast<std::int64_t>(pair.ket));
    }
    write_vector(group, "pair_bra", std::span<const std::int64_t>(bras));
    write_vector(group, "pair_ket", std::span<const std::int64_t>(kets));
}
} // namespace

void write_measurements_file(ChkpReservation& reservation, const MeasurementOutput& output) {
    if (reservation.impl_ == nullptr || reservation.impl_->file < 0)
        throw std::logic_error("measurement output has no owned reservation: " +
                               std::string(reservation.impl_ == nullptr ? "no implementation"
                                                                        : "file already closed"));
    if (output.norbitals == 0U || (output.groups.empty() && output.orb_q_info.empty()))
        throw std::logic_error(
            "measurement output has no roots: norbitals " + vm::base::text(output.norbitals) +
            ", " + vm::base::text(output.groups.size()) + " groups, " +
            vm::base::text(output.orb_q_info.size()) + " orbital-information sets");
    const hsize_t norb = output.norbitals;
    const std::array<hsize_t, 1U> orbital{norb};
    const std::array<hsize_t, 2U> one{norb, norb};
    auto& impl = *reservation.impl_;
    {
        [[maybe_unused]] Hdf5ApiLock hdf5_api_lock;
        ErrorScope errors;
        write_scalar(impl.file, "norb", static_cast<std::uint64_t>(norb));
        std::vector<std::int64_t> order(output.orbital_order.begin(), output.orbital_order.end());
        write_vector(impl.file, "orbital_order", std::span<const std::int64_t>(order));
        write_scalar(impl.file, "index_base", std::uint64_t{0});
        write_text(impl.file, "configuration_json", output.configuration_json);
        write_text(impl.file, "orbital_axes", "original_fcidump");
        write_text(impl.file, "normalization", "sqrt(bra_norm_squared*ket_norm_squared)");
        write_text(impl.file, "spin_convention", "spin_summed");
        for (const auto& data : output.groups) {
            if (data.rows.empty())
                throw std::logic_error("empty measurement group: " + data.name);
            auto group = create_group(impl.file, data.name.c_str());
            write_text(group, "state", data.compressed ? "compressed" : "run");
            if (data.compressed) {
                if (!output.bond_dim)
                    throw std::logic_error("compressed group lacks bond dimension: " + data.name);
                write_scalar(group, "bond_dim", static_cast<std::uint64_t>(*output.bond_dim));
                write_text(group, "compression", "svd");
            }
            if (data.transition) {
                write_measurement_pairs(group, std::span(data.rows));
                std::vector<double> bra_energies, ket_energies;
                for (const auto& row : data.rows) {
                    bra_energies.push_back(row.bra_energy);
                    ket_energies.push_back(row.ket_energy);
                }
                write_vector(group, data.compressed ? "source_bra_energies" : "bra_energies",
                             std::span<const double>(bra_energies));
                write_vector(group, data.compressed ? "source_ket_energies" : "ket_energies",
                             std::span<const double>(ket_energies));
            } else {
                std::vector<std::int64_t> roots;
                std::vector<double> energies;
                for (const auto& row : data.rows) {
                    roots.push_back(static_cast<std::int64_t>(row.bra));
                    energies.push_back(row.bra_energy);
                }
                write_vector(group, "roots", std::span<const std::int64_t>(roots));
                write_vector(group, data.compressed ? "source_energies" : "energies",
                             std::span<const double>(energies));
            }
            if (data.packed) {
                write_text(group, "packing", "symmetric_three_pairs");
                write_text(group, "packed_offset",
                           "C(i1+2,3)+C(i2+1,2)+i3; i1>=i2>=i3; i=p*norb+q");
                write_text(group, "tensor_axes", "t,u,v,x,y,z");
                const std::vector<std::int64_t> shape(6U, static_cast<std::int64_t>(norb));
                write_vector(group, "dense_shape", std::span<const std::int64_t>(shape));
            }
            if (!data.rdm3_rows.empty()) {
                write_vector(group, "rdm3_rows", std::span<const std::int64_t>(data.rdm3_rows));
                write_text(group, "rdm3_dataset",
                           data.transition ? "/trdm3/values" : "/rdm3/values");
                write_vector(group, "fock_diagonal", std::span(output.fock_diagonal));
            }
            for (std::size_t t = 0U; t < data.tensor_names.size(); ++t) {
                const std::vector<hsize_t> shape(data.tensor_shapes[t].begin(),
                                                 data.tensor_shapes[t].end());
                write_root_tensors(group, data.tensor_names[t].c_str(), shape, data.rows.size(),
                                   [&](std::size_t r) {
                                       return std::span<const double>(data.rows[r].tensors[t]);
                                   });
            }
        }
        if (!output.orb_q_info.empty()) {
            auto group = create_group(impl.file, "orb_q_info");
            const auto& roots = output.orb_q_info;
            write_measurement_roots(group, std::span(roots));
            write_text(group, "convention", to_string(OrbQInfoConvention::su2_multiplet_average));
            std::vector<std::int64_t> spins, orders;
            spins.reserve(roots.size());
            orders.reserve(roots.size() * norb);
            for (const auto& root : roots) {
                if (!root.info.valid() || root.info.norbitals() != norb ||
                    root.info.convention() != OrbQInfoConvention::su2_multiplet_average ||
                    !root.info.total_spin_twice() || root.info.fiedler_order().size() != norb)
                    throw std::logic_error(
                        "orbital information output roots are inconsistent: expected " +
                        vm::base::text(norb) + " orbitals, root has " +
                        vm::base::text(root.info.norbitals()) + " and a Fiedler order of " +
                        vm::base::text(root.info.fiedler_order().size()));
                spins.push_back(*root.info.total_spin_twice());
                for (const auto orbital_index : root.info.fiedler_order())
                    orders.push_back(static_cast<std::int64_t>(orbital_index));
            }
            write_vector(group, "total_spin_twice", std::span<const std::int64_t>(spins));
            write_matrix(group, "fiedler_order", roots.size(), norb,
                         std::span<const std::int64_t>(orders));
            write_root_tensors(group, "s1", orbital, roots.size(),
                               [&](std::size_t r) { return roots[r].info.s1().values(); });
            write_root_tensors(group, "s2", one, roots.size(),
                               [&](std::size_t r) { return roots[r].info.s2().values(); });
            write_root_tensors(group, "mutual_info", one, roots.size(),
                               [&](std::size_t r) { return roots[r].info.mutual_info().values(); });
        }
        close_reserved(impl);
    }
    impl.atomic.commit();
}

namespace {
void write_sites(hid_t parent, std::span<const MpsTensor> sites) {
    for (std::size_t i = 0; i < sites.size(); ++i) {
        const auto name = std::to_string(i);
        auto group = create_group(parent, name.c_str());
        write_site(group, sites[i]);
    }
}

void write_roots(hid_t file, const MultiRootSection& roots, const RestartIdentity& identity) {
    auto group = create_group(file, "roots");
    if (identity.method == CheckpointMethod::sequential) {
        if (roots.accepted.size() != roots.active_root ||
            roots.accepted_norms.size() != roots.active_root ||
            roots.accepted_energies.size() != roots.active_root ||
            roots.accepted_converged.size() != roots.active_root ||
            roots.active_root >= identity.nroots || !roots.centers.empty())
            throw std::logic_error("sequential checkpoint roots are inconsistent: active root " +
                                   vm::base::text(roots.active_root) + " of " +
                                   vm::base::text(identity.nroots) + ", accepted " +
                                   vm::base::text(roots.accepted.size()) + ", centres " +
                                   vm::base::text(roots.centers.size()));
        write_scalar(group, "active_root", static_cast<std::uint64_t>(roots.active_root));
        write_scalar(group, "objective_ever_converged",
                     static_cast<std::uint8_t>(roots.objective_ever_converged));
        write_vector(group, "accepted_norms", std::span(roots.accepted_norms));
        write_vector(group, "accepted_energies", std::span(roots.accepted_energies));
        write_vector(group, "accepted_converged", std::span(roots.accepted_converged));
        auto accepted = create_group(group, "accepted");
        for (std::size_t root = 0U; root < roots.accepted.size(); ++root) {
            const auto name = std::to_string(root);
            auto root_group = create_group(accepted, name.c_str());
            write_sites(root_group, roots.accepted[root]);
        }
        return;
    }
    if (roots.centers.size() != identity.nroots || roots.energies.size() != identity.nroots ||
        !roots.accepted.empty())
        throw std::logic_error("state-averaged checkpoint roots are inconsistent: nroots " +
                               vm::base::text(identity.nroots) + ", centres " +
                               vm::base::text(roots.centers.size()) + ", energies " +
                               vm::base::text(roots.energies.size()) + ", accepted " +
                               vm::base::text(roots.accepted.size()));
    write_scalar(group, "center_site", static_cast<std::uint64_t>(roots.center_site));
    write_vector(group, "energies", std::span(roots.energies));
    auto centers = create_group(group, "centers");
    write_sites(centers, roots.centers);
}

template <class Site, class Target>
void write_reserved_file(ChkpReservation& reservation, const RestartIdentity& identity,
                         const WFMetadata& metadata, std::span<const Site> sites,
                         std::span<const PG> irreps, Target target, const CheckpointCursor& cursor,
                         const MultiRootSection* roots) {
    if (reservation.impl_ == nullptr || reservation.impl_->file < 0)
        throw std::logic_error("checkpoint output has no owned reservation: " +
                               std::string(reservation.impl_ == nullptr ? "no implementation"
                                                                        : "file already closed"));
    if (cursor.sweep_origin > 1U ||
        (cursor.sweep_origin != 0U && identity.method == CheckpointMethod::sequential &&
         identity.nroots > 1U))
        throw std::logic_error(
            "checkpoint sweep origin is invalid: " + vm::base::text(cursor.sweep_origin) +
            " for method " + vm::base::text(static_cast<int>(identity.method)) + ", nroots " +
            vm::base::text(identity.nroots));
    if ((identity.nroots > 1U) != (roots != nullptr))
        throw std::logic_error("checkpoint roots do not match its identity: nroots " +
                               vm::base::text(identity.nroots) + ", multi-root section " +
                               std::string(roots != nullptr ? "present" : "absent"));
    auto& impl = *reservation.impl_;
    {
        [[maybe_unused]] Hdf5ApiLock hdf5_api_lock;
        ErrorScope errors;
        write_identity(impl.file, identity);
        write_vector(impl.file, "result_record",
                     std::span(reinterpret_cast<const std::uint8_t*>(cursor.result_record.data()),
                               cursor.result_record.size()));
        {
            auto restart = create_group(impl.file, "restart");
            write_scalar(restart, "next_sweep", static_cast<std::uint64_t>(cursor.next_sweep));
            write_scalar(restart, "sweep_origin", static_cast<std::uint8_t>(cursor.sweep_origin));
            write_scalar(restart, "previous_energy", cursor.energy);
            if (cursor.earlier_energy)
                write_scalar(restart, "earlier_energy", *cursor.earlier_energy);
            write_scalar(restart, "converged", static_cast<std::uint8_t>(cursor.converged));
            write_scalar(restart, "stability_pending",
                         static_cast<std::uint8_t>(cursor.stability.pending));
            write_scalar(restart, "stability_verified",
                         static_cast<std::uint8_t>(cursor.stability.verified));
            write_scalar(restart, "instabilities", cursor.stability.instabilities);
            write_scalar(restart, "norm_squared", metadata.norm_squared);
        }
        {
            auto mps = create_group(impl.file, "mps");
            write_common_mps(mps, irreps, target);
            auto sites_group = create_group(mps, "sites");
            write_sites(sites_group, sites);
        }
        if (roots != nullptr)
            write_roots(impl.file, *roots, identity);
        close_reserved(impl);
    }
    impl.atomic.commit();
}
} // namespace

void write_checkpoint(ChkpReservation& reservation, const RestartIdentity& identity,
                      const WFMetadata& metadata, std::span<const MpsTensor> sites,
                      std::span<const PG> irreps, ReducedCharge target,
                      const CheckpointCursor& cursor, const MultiRootSection* roots) {
    write_reserved_file(reservation, identity, metadata, sites, irreps, target, cursor, roots);
}
namespace {
std::vector<MpsTensor> read_su2_sites(hid_t parent, std::span<const PG> irreps,
                                      std::span<const ReducedIndex> capacities) {
    if (group_nlinks(parent) != irreps.size())
        throw std::runtime_error(
            "checkpoint root MPS shape is invalid: " + vm::base::text(group_nlinks(parent)) +
            " sites stored, expected " + vm::base::text(irreps.size()));
    std::vector<MpsTensor> sites;
    sites.reserve(irreps.size());
    for (std::size_t i = 0; i < irreps.size(); ++i) {
        const auto name = std::to_string(i);
        sites.push_back(
            read_su2_site(parent, name.c_str(), i, irreps, capacities[i], capacities[i + 1U]));
    }
    return sites;
}

// Checkpoints are read and written by one rank: a rank-local host engine.
double norm_squared(const Su2RetainedState& state) {
    OperationRegion validation_detail(OperationDetail::checkpoint_validation);
    std::vector<LocalAlgebra> algebra;
    {
        OperationRegion detail(OperationDetail::checkpoint_norm_algebra);
        algebra.reserve(state.irreps.size());
        for (const auto irrep : state.irreps)
            algebra.emplace_back(irrep);
    }
    const vm::linalg::SingleThreadedBlas single_threaded_blas;
    std::unique_ptr<PlannedBackend> engine;
    {
        OperationRegion detail(OperationDetail::checkpoint_norm_engine);
        // One identity channel has small call groups; avoid waking all host workers per group.
        engine = make_engine({.cpu_threads = 1U});
    }
    double norm = 0.0;
    {
        OperationRegion detail(OperationDetail::checkpoint_norm_overlap);
        norm = overlap(*engine, state.sites, state.sites, algebra);
    }
    {
        OperationRegion detail(OperationDetail::checkpoint_norm_engine);
        engine.reset();
    }
    return norm;
}

double checked_norm_squared(const Su2RetainedState& state, double recorded) {
    const double retained = norm_squared(state);
    constexpr double norm_tolerance = 1.0e-10;
    if (!std::isfinite(recorded) || !(recorded > 0.0) || !(retained > 0.0) ||
        !finite_relative_consistent(retained, recorded, norm_tolerance))
        throw std::runtime_error("checkpoint retained-state norm is inconsistent: recorded " +
                                 vm::base::text(recorded) + ", retained " +
                                 vm::base::text(retained));
    return retained;
}

MultiRootRestart read_roots(hid_t file, const RestartIdentity& identity,
                            const StateCapture& capture, std::span<const ReducedIndex> capacities,
                            std::size_t center_site) {
    const auto& state = std::get<Su2RetainedState>(capture.state);
    auto group = open_group(file, "roots");
    MultiRootRestart out;
    if (identity.method == CheckpointMethod::sequential) {
        const auto active = read_scalar<std::uint64_t>(group, "active_root");
        const auto ever = read_scalar<std::uint8_t>(group, "objective_ever_converged");
        if (active >= identity.nroots || ever > 1U)
            throw std::runtime_error("checkpoint sequential root cursor is invalid: active root " +
                                     vm::base::text(active) + " of " +
                                     vm::base::text(identity.nroots) +
                                     ", objective_ever_converged " + vm::base::text(ever));
        out.active_root = static_cast<std::size_t>(active);
        out.objective_ever_converged = ever != 0U;
        const auto norms = read_vector_exact<double>(group, "accepted_norms", out.active_root);
        out.accepted_energies =
            read_vector_exact<double>(group, "accepted_energies", out.active_root);
        out.accepted_converged =
            read_vector_exact<std::uint8_t>(group, "accepted_converged", out.active_root);
        auto accepted = open_group(group, "accepted");
        if (group_nlinks(accepted) != out.active_root)
            throw std::runtime_error(
                "checkpoint accepted roots are invalid: " + vm::base::text(group_nlinks(accepted)) +
                " stored, expected " + vm::base::text(out.active_root));
        for (std::size_t root = 0U; root < out.active_root; ++root) {
            if (!std::isfinite(out.accepted_energies[root]))
                throw std::runtime_error("checkpoint accepted root energy is invalid: root " +
                                         vm::base::text(root) + " energy " +
                                         vm::base::text(out.accepted_energies[root]));
            const auto name = std::to_string(root);
            auto root_group = open_group(accepted, name.c_str());
            StateCapture root_capture;
            root_capture.metadata = capture.metadata;
            root_capture.metadata.norm_squared = norms[root];
            root_capture.state = Su2RetainedState{
                read_su2_sites(root_group, state.irreps, capacities), state.irreps, state.target};
            if (!valid_state_capture(root_capture))
                throw std::runtime_error("checkpoint accepted root MPS is invalid: root " +
                                         vm::base::text(root));
            (void)checked_norm_squared(std::get<Su2RetainedState>(root_capture.state), norms[root]);
            out.accepted.push_back(std::move(root_capture));
        }
        return out;
    }
    out.center_site = center_site;
    out.energies = read_vector_exact<double>(group, "energies", identity.nroots);
    if (!std::ranges::all_of(out.energies, [](double value) { return std::isfinite(value); }))
        throw std::runtime_error(
            "checkpoint state-averaged energies are invalid: a stored energy is not finite");
    auto centers = open_group(group, "centers");
    if (group_nlinks(centers) != identity.nroots)
        throw std::runtime_error("checkpoint state-averaged centres are invalid: " +
                                 vm::base::text(group_nlinks(centers)) + " stored, expected " +
                                 vm::base::text(identity.nroots));
    const auto& common = state.sites[out.center_site];
    for (std::size_t root = 0U; root < identity.nroots; ++root) {
        const auto name = std::to_string(root);
        auto center = read_su2_site(centers, name.c_str(), out.center_site, state.irreps,
                                    capacities[out.center_site], capacities[out.center_site + 1U]);
        if (!detail::same_index(center.left_index(), common.left_index()) ||
            !detail::same_index(center.right_index(), common.right_index()))
            throw std::runtime_error("checkpoint state-averaged centre layouts differ: root " +
                                     vm::base::text(root) + " at site " +
                                     vm::base::text(out.center_site));
        out.centers.push_back(std::move(center));
    }
    return out;
}

// The solver controls (TOML keys) a continued run changes; any of them resets the checkpoint's
// convergence. max_sweeps is only a guard: raising it continues a run without resetting it.
std::vector<std::string> changed_controls(const RestartIdentity& stored,
                                          const RestartIdentity& run) {
    std::vector<std::string> out;
    const auto add = [&](bool differs, const char* key) {
        if (differs)
            out.emplace_back(key);
    };
    add(stored.max_bond_schedule != run.max_bond_schedule, "dmrg.bond_dims.max");
    add(stored.min_bond_schedule != run.min_bond_schedule, "dmrg.bond_dims.min");
    add(stored.energy_tolerance != run.energy_tolerance, "dmrg.sweeps.energy_tol");
    add(stored.truncation_cutoff != run.truncation_cutoff,
        "dmrg.bond_dims.discarded_weight_cutoff");
    add(stored.davidson_max_iterations != run.davidson_max_iterations,
        "dmrg.davidson.max_iterations");
    add(stored.davidson_tolerance != run.davidson_tolerance, "dmrg.davidson.tol");
    add(stored.noise != run.noise, "dmrg.sweeps.noise");
    add(stored.stability_check != run.stability_check, "dmrg.sweeps.stability_check");
    add(stored.min_sweeps != run.min_sweeps || stored.seed != run.seed, "internal controls");
    return out;
}

CheckpointMetadata read_metadata(hid_t file, const CheckpointReadLimits& limits) {
    auto identity_group = open_group(file, "identity");
    auto mps = open_group(file, "mps");
    auto sites_group = open_group(mps, "sites");
    const auto nsites = vector_extent(mps, "irreps");
    if (nsites == 0U || group_nlinks(sites_group) != nsites ||
        vector_extent(identity_group, "orbital_order") != nsites ||
        vector_extent(mps, "target") != 3U || (limits.nsites && *limits.nsites != nsites) ||
        nsites > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) / 2U)
        throw std::runtime_error(
            "checkpoint MPS metadata shape is invalid: " + vm::base::text(nsites) + " sites, " +
            vm::base::text(group_nlinks(sites_group)) + " site groups");
    CheckpointMetadata out;
    out.identity = read_identity(file, nsites, limits);
    const auto labels = read_vector_exact<std::uint32_t>(mps, "irreps", nsites);
    const auto target_values = read_vector_exact<std::int32_t>(mps, "target", 3U);

    std::vector<bool> seen(labels.size());
    out.irreps.reserve(labels.size());

    for (std::size_t i = 0; i < labels.size(); ++i) {
        if (labels[i] > 7U || out.identity.orbital_order[i] >= labels.size() ||
            seen[out.identity.orbital_order[i]])
            throw std::runtime_error(
                "checkpoint orbital metadata is invalid: orbital " + vm::base::text(i) +
                " has irrep label " + vm::base::text(labels[i]) +
                " (allowed 0 to 7) and order entry " +
                vm::base::text(out.identity.orbital_order[i]) + " (out of range or repeated for " +
                vm::base::text(labels.size()) + " orbitals)");
        out.irreps.emplace_back(labels[i]);
        seen[out.identity.orbital_order[i]] = true;
    }
    out.target = reduced_charge(target_values.data(), out.irreps.size());
    return out;
}

void read_result_history(hid_t file, RestartState& out, vm::execution::Communicator* ranks) {
    std::string summary, failure;
    bool allocation_failure = false;
    const bool writer = ranks == nullptr || ranks->rank() == 0U;
    if (writer) {
        try {
            const auto record = read_vector_bounded<std::uint8_t>(
                file, "result_record", std::numeric_limits<std::size_t>::max());
            out.result_record = vm::io::parse_result_history(
                {reinterpret_cast<const char*>(record.data()), record.size()});
            if (ranks != nullptr)
                summary = vm::io::compact_result_history(out.result_record);
            out.summary = {vm::io::has_operation_timing(out.result_record),
                           vm::io::warmup_from_record(out.result_record),
                           vm::io::earlier_root_energies(out.result_record),
                           vm::io::previous_root_discarded_weights(out.result_record)};
        } catch (const std::bad_alloc&) {
            allocation_failure = true;
        } catch (const std::exception& error) {
            failure = error.what();
        }
    }
    if (ranks != nullptr) {
        if (!failure.empty())
            summary = failure;
        std::array<std::uint64_t, 2> header{summary.size(), allocation_failure ? 2U
                                                            : failure.empty()  ? 0U
                                                                               : 1U};
        ranks->broadcast(std::as_writable_bytes(std::span(header)), 0U);
        summary.resize(static_cast<std::size_t>(header[0]));
        ranks->broadcast(std::as_writable_bytes(std::span(summary)), 0U);
        if (header[1] == 2U)
            throw std::bad_alloc();
        if (header[1] == 1U)
            failure = summary;
        else if (!writer) {
            const auto record = vm::io::parse_result_history(summary);
            out.summary = {vm::io::has_operation_timing(record), vm::io::warmup_from_record(record),
                           vm::io::earlier_root_energies(record),
                           vm::io::previous_root_discarded_weights(record)};
        }
    }
    if (allocation_failure)
        throw std::bad_alloc();
    if (!failure.empty())
        throw std::runtime_error(failure);
}

RestartState read_chkp_impl(hid_t file, const CheckpointMetadata& metadata, const std::string& path,
                            const RestartIdentity* expected, bool start,
                            std::optional<std::size_t> root, vm::execution::Communicator* ranks) {
    OperationRegion read_detail(OperationDetail::checkpoint_read);
    [[maybe_unused]] Hdf5ApiLock hdf5_api_lock;
    try {
        ErrorScope errors;
        const auto& identity = metadata.identity;
        const auto nsites = metadata.irreps.size();
        auto mps = open_group(file, "mps");
        auto sites_group = open_group(mps, "sites");
        if (expected != nullptr)
            validate_checkpoint_identity(metadata, *expected, path, root);
        RestartState out;
        read_result_history(file, out, ranks);
        {
            auto restart = open_group(file, "restart");
            const auto next = read_scalar<std::uint64_t>(restart, "next_sweep");
            const auto origin = read_scalar<std::uint8_t>(restart, "sweep_origin");
            if (origin > 1U || (origin != 0U && identity.method == CheckpointMethod::sequential &&
                                identity.nroots > 1U))
                throw std::runtime_error("checkpoint sweep origin is invalid: " +
                                         vm::base::text(origin));
            out.sweep_origin = origin;
            out.previous_energy = read_scalar<double>(restart, "previous_energy");
            if (has_link(restart, "earlier_energy")) {
                out.earlier_energy = read_scalar<double>(restart, "earlier_energy");
                if (!std::isfinite(*out.earlier_energy))
                    throw std::runtime_error(
                        "checkpoint restart state is invalid: earlier_energy is not finite");
            }
            const auto converged = read_scalar<std::uint8_t>(restart, "converged");
            out.capture.metadata.norm_squared = read_scalar<double>(restart, "norm_squared");
            const bool exact_one_site_cursor = nsites == 1U && next == 0U && converged == 1U;
            const bool warmup_cursor = nsites > 1U && next == 0U && converged == 0U &&
                                       identity.nroots == 1U && out.summary.warmup.has_value();
            const bool sweep_cursor = nsites > 1U && next > 0U && next <= identity.max_sweeps &&
                                      (converged == 0U || next >= identity.min_sweeps);
            if (identity.min_sweeps == 0U || identity.max_sweeps < identity.min_sweeps ||
                next > std::numeric_limits<std::size_t>::max() || converged > 1U ||
                (!exact_one_site_cursor && !sweep_cursor && !warmup_cursor) ||
                !std::isfinite(out.previous_energy) ||
                !std::isfinite(out.capture.metadata.norm_squared) ||
                !(out.capture.metadata.norm_squared > 0.0))
                throw std::runtime_error(
                    "checkpoint restart state is invalid: next_sweep " + vm::base::text(next) +
                    ", converged " + vm::base::text(converged) + ", min_sweeps " +
                    vm::base::text(identity.min_sweeps) + ", max_sweeps " +
                    vm::base::text(identity.max_sweeps) + ", previous_energy " +
                    vm::base::text(out.previous_energy) + ", norm_squared " +
                    vm::base::text(out.capture.metadata.norm_squared));
            out.next_sweep = static_cast<std::size_t>(next);
            out.converged = converged != 0U;
            const auto pending = read_scalar<std::uint8_t>(restart, "stability_pending");
            const auto verified = read_scalar<std::uint8_t>(restart, "stability_verified");
            if (pending > 1U || verified > 1U || (pending != 0U && verified != 0U))
                throw std::runtime_error("checkpoint restart state is invalid: stability_pending " +
                                         vm::base::text(pending) + ", stability_verified " +
                                         vm::base::text(verified));
            out.stability = {.pending = pending != 0U,
                             .verified = verified != 0U,
                             .instabilities = read_scalar<std::uint64_t>(restart, "instabilities")};
        }
        if (expected != nullptr || start) {
            if (!start && identity.integral_identity == expected->integral_identity &&
                identity.weights == expected->weights) {
                out.recorded_converged = out.converged;
                out.changed = changed_controls(identity, *expected);
                if (!out.changed.empty()) {
                    out.converged = false;
                    out.stability = {};
                }
                if (out.next_sweep > expected->max_sweeps)
                    throw ValidationError(
                        "checkpoint has completed more sweeps than dmrg.sweeps.max allows: " +
                        path);
            } else {
                if (!start)
                    throw ValidationError(
                        "input.restart requires identical integrals, core energy and weights; "
                        "use dmrg.init.method = \"chkp\" to start a new run: " +
                        path);
                if (!root && identity.method == CheckpointMethod::sequential &&
                    identity.nroots > 1U)
                    throw ValidationError("dmrg.init.method = chkp does not support sequential "
                                          "multi-root checkpoints without dmrg.init.chkp_root: " +
                                          path);
                out.kind = RestartKind::started;
                out.result_record.reset();
                out.summary = {};
                out.sweep_origin = (out.next_sweep + out.sweep_origin) % 2U;
                out.next_sweep = 0U;
                out.converged = false;
                out.stability = {};
            }
        }
        {
            const auto& irreps = metadata.irreps;
            const auto target = metadata.target;
            const std::vector<std::size_t> order(identity.orbital_order.begin(),
                                                 identity.orbital_order.end());
            out.capture.metadata = make_wavefunction_metadata(Sym::su2, order, irreps,
                                                              out.capture.metadata.norm_squared);
            std::vector<ReducedIndex> physical;
            physical.reserve(irreps.size());
            for (const auto irrep : irreps) {
                ReducedIndex index;
                index.insert({0, 0, PG{0}}, 1U);
                index.insert({1, 1, irrep}, 1U);
                index.insert({0, 2, irrep + irrep}, 1U);
                physical.push_back(std::move(index));
            }
            std::size_t center_site = 0U;
            const bool averaged = identity.method == CheckpointMethod::state_avg;
            const auto nroots = averaged ? static_cast<std::size_t>(identity.nroots) : 1U;
            auto tables = make_su2_legal_bond_capacities(physical, target, nroots);
            if (averaged) {
                auto group = open_group(file, "roots");
                const auto site = read_scalar<std::uint64_t>(group, "center_site");
                if (site >= nsites)
                    throw std::runtime_error("checkpoint state-averaged centre site is invalid: " +
                                             vm::base::text(site) + " of " +
                                             vm::base::text(nsites) + " sites");
                if (!at_sweep_endpoint(static_cast<std::size_t>(site), nsites))
                    throw std::runtime_error(
                        "checkpoint state-averaged centre must be at a sweep end (0 or " +
                        vm::base::text(nsites - 1U) + "), got " + vm::base::text(site));
                center_site = static_cast<std::size_t>(site);
            }
            const auto& capacities = tables.directional(!averaged || center_site == nsites - 1U);
            std::vector<MpsTensor> sites;
            sites.reserve(irreps.size());
            for (std::size_t i = 0; i < irreps.size(); ++i) {
                const auto name = std::to_string(i);
                sites.push_back(read_su2_site(sites_group, name.c_str(), i, irreps, capacities[i],
                                              capacities[i + 1U]));
            }
            out.capture.state = Su2RetainedState{std::move(sites), irreps, target};
            if (const auto defect = state_capture_defect(out.capture))
                throw std::runtime_error("checkpoint MPS structure is invalid: " +
                                         std::string(*defect));
            if (identity.nroots > 1U)
                out.roots = read_roots(file, identity, out.capture, capacities, center_site);
        }
        (void)checked_norm_squared(std::get<Su2RetainedState>(out.capture.state),
                                   out.capture.metadata.norm_squared);
        return out;
    } catch (const ValidationError&) {
        throw;
    } catch (const std::bad_alloc&) {
        throw;
    } catch (const std::exception& error) {
        throw ValidationError("checkpoint schema is invalid: " + path + ": " + error.what());
    }
}
StateCapture checkpoint_root(RestartState stored, const std::string& path,
                             std::optional<std::size_t> root) {
    // The checkpoint's last sweep energy and convergence are the single or active root's.
    const auto recorded = [&](StateCapture capture, std::size_t index, double energy,
                              bool converged) {
        capture.metadata.energy = energy;
        capture.metadata.converged = converged;
        capture.metadata.root = index;
        return capture;
    };
    if (!stored.roots) {
        if (root.value_or(0U) != 0U)
            throw ValidationError("checkpoint holds one root, not root " + std::to_string(*root) +
                                  ": " + path);
        return recorded(std::move(stored.capture), 0U, stored.previous_energy, stored.converged);
    }
    auto& roots = *stored.roots;
    if (!root)
        throw ValidationError("checkpoint holds a multi-root run: choose a root: " + path);
    if (roots.centers.empty()) { // sequential: the accepted roots, then the active one
        if (*root < roots.active_root)
            return recorded(std::move(roots.accepted[*root]), *root, roots.accepted_energies[*root],
                            roots.accepted_converged[*root] != 0U);
        if (*root == roots.active_root)
            return recorded(std::move(stored.capture), *root, stored.previous_energy,
                            stored.converged);
        throw ValidationError("checkpoint's sequential run has not reached root " +
                              std::to_string(*root) + ": " + path);
    }
    if (*root >= roots.centers.size())
        throw ValidationError("checkpoint holds " + std::to_string(roots.centers.size()) +
                              " roots, not root " + std::to_string(*root) + ": " + path);
    // State averaging: the shared sites with this root's centre.
    auto& state = std::get<Su2RetainedState>(stored.capture.state);
    state.sites[roots.center_site] = std::move(roots.centers[*root]);
    stored.capture.metadata.norm_squared = norm_squared(state);
    if (!valid_state_capture(stored.capture) || !(stored.capture.metadata.norm_squared > 0.0))
        throw ValidationError("checkpoint state-averaged root is invalid: " + path);
    return recorded(std::move(stored.capture), *root, roots.energies[*root], stored.converged);
}
} // namespace

struct CheckpointReader::Impl {
    std::string path;
    std::optional<Id> file;
    CheckpointMetadata metadata;
    Impl(const std::string& source, const CheckpointReadLimits& limits) : path(source) {
        // Keep error locations at the HDF5 call, not optional's construction internals.
        file.emplace(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose,
                     std::source_location::current());
        metadata = read_metadata(*file, limits);
    }
    ~Impl() {
        [[maybe_unused]] Hdf5ApiLock lock;
        file.reset();
    }
};

CheckpointReader::CheckpointReader(const std::string& path, const CheckpointReadLimits& limits) {
    OperationRegion phase(OperationPhase::checkpoint_load_validate);
    OperationRegion detail(OperationDetail::checkpoint_metadata);
    [[maybe_unused]] Hdf5ApiLock lock;
    try {
        ErrorScope errors;
        impl_ = std::make_unique<Impl>(path, limits);
    } catch (const std::bad_alloc&) {
        throw;
    } catch (const std::exception& error) {
        throw ValidationError("checkpoint schema is invalid: " + path + ": " + error.what());
    }
}
CheckpointReader::~CheckpointReader() {
    OperationRegion phase(OperationPhase::checkpoint_load_validate);
    OperationRegion detail(OperationDetail::checkpoint_metadata);
    impl_.reset();
}
const CheckpointMetadata& CheckpointReader::metadata() const noexcept {
    return impl_->metadata;
}

void validate_checkpoint_identity(const CheckpointMetadata& stored, const RestartIdentity& expected,
                                  const std::string& path, std::optional<std::size_t> root) {
    const auto& identity = stored.identity;
    if (root && *root >= identity.nroots)
        throw ValidationError("checkpoint root index is out of range: " + path);
    const char* differs = !root && identity.method != expected.method        ? "multi-root method"
                          : !root && identity.nroots != expected.nroots      ? "root count"
                          : identity.orbital_order != expected.orbital_order ? "orbital order"
                                                                             : nullptr;
    if (differs != nullptr && std::string_view(differs) == "orbital order")
        throw ValidationError("checkpoint identity is incompatible (orbital order): " + path +
                              ": the checkpoint orders " +
                              vm::base::text(identity.orbital_order.size()) + " orbitals as " +
                              vm::base::list(identity.orbital_order) + "; requested " +
                              vm::base::text(expected.orbital_order.size()) + " orbitals as " +
                              vm::base::list(expected.orbital_order));
    if (differs != nullptr)
        throw ValidationError(std::string("checkpoint identity is incompatible (") + differs +
                              "): " + path);
}

void validate_checkpoint_sector(std::span<const PG> stored_irreps, ReducedCharge stored_target,
                                std::span<const PG> irreps, ReducedCharge target,
                                const std::string& path) {
    if (!std::ranges::equal(stored_irreps, irreps) || stored_target != target)
        throw ValidationError(
            std::string("checkpoint identity is incompatible (") +
            (stored_target != target ? "target electrons, spin or irrep" : "orbital irreps") +
            "): " + path);
}

RestartState CheckpointReader::read(const RestartIdentity* expected, bool start,
                                    std::optional<std::size_t> root,
                                    vm::execution::Communicator* ranks) {
    OperationRegion phase(OperationPhase::checkpoint_load_validate);
    auto out =
        read_chkp_impl(*impl_->file, impl_->metadata, impl_->path, expected, start, root, ranks);
    if (root) {
        auto capture = checkpoint_root(std::move(out), impl_->path, root);
        // Accepted sequential roots can have a different end-centre from the active root.
        auto& sites = std::get<Su2RetainedState>(capture.state).sites;
        for (std::size_t site = sites.size(); site-- > 1U;) {
            auto gauge = sites[site].right_normalize();
            sites[site - 1U].absorb_right_gauge(gauge);
        }
        out = {};
        out.kind = RestartKind::started;
        out.capture = std::move(capture);
    }
    return out;
}

RestartState read_checkpoint(const std::string& path, const RestartIdentity* expected, bool start,
                             std::optional<std::size_t> root, vm::execution::Communicator* ranks) {
    const auto limits = expected != nullptr
                            ? CheckpointReadLimits{expected->orbital_order.size(),
                                                   expected->max_bond_schedule.size(),
                                                   expected->min_bond_schedule.size()}
                            : CheckpointReadLimits{};
    return CheckpointReader(path, limits).read(expected, start, root, ranks);
}

StateCapture read_wavefunction_checkpoint(const std::string& path,
                                          std::optional<std::size_t> root) {
    return checkpoint_root(CheckpointReader(path).read(), path, root);
}

} // namespace vibemaquis::dmrg_detail
