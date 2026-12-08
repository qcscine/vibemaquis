#include "base/text.hpp"
#include "dmrg/api/operation_timing.hpp"
#include "dmrg/measurement/orb_q_info_table.inc"
#include "dmrg/measurement/rdm_measurement.hpp"
#include "dmrg/measurement/rdm_sweep.hpp"
#include "dmrg/tensor/wf_state.hpp"
#include "linalg/host.hpp"
#include "linalg/orientation.hpp"
#include "linalg/view.hpp"
#include "vibemaquis/dmrg.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace vibemaquis {

struct OrbQInfoTensor::Impl {
    std::vector<double> values;
    std::vector<std::size_t> shape, strides;
};
struct OrbQInfo::Impl {
    std::size_t norbitals = 0;
    Sym symmetry = Sym::su2;
    int total_spin_twice = 0;
    OrbQInfoTensor one, two, mutual;
    std::vector<std::size_t> fiedler_order;
};

namespace detail {
class OrbQInfoTensorAccess {
public:
    static OrbQInfoTensor make(std::vector<double> values, std::vector<std::size_t> shape) {
        std::size_t count = 1;
        for (auto x : shape) {
            if (x && count > std::numeric_limits<std::size_t>::max() / x)
                throw std::length_error("orbital-information tensor shape overflow: extent " +
                                        vm::base::text(x) + " after element count " +
                                        vm::base::text(count) + " exceeds size_t");
            count *= x;
        }
        if (count != values.size())
            throw std::invalid_argument("orbital-information tensor size mismatch: shape holds " +
                                        vm::base::text(count) + " values, got " +
                                        vm::base::text(values.size()));
        auto impl = std::make_shared<OrbQInfoTensor::Impl>();
        impl->values = std::move(values);
        impl->shape = std::move(shape);
        impl->strides.resize(impl->shape.size());
        std::size_t stride = sizeof(double);
        for (std::size_t i = impl->shape.size(); i-- > 0;) {
            impl->strides[i] = stride;
            if (impl->shape[i] && stride > std::numeric_limits<std::size_t>::max() / impl->shape[i])
                throw std::length_error("orbital-information stride overflow: axis " +
                                        vm::base::text(i) + ", stride " + vm::base::text(stride) +
                                        " bytes times extent " + vm::base::text(impl->shape[i]) +
                                        " exceeds size_t");
            stride *= impl->shape[i];
        }
        OrbQInfoTensor out;
        out.impl_ = std::move(impl);
        return out;
    }
};
class OrbQInfoAccess {
public:
    static OrbQInfo make(std::size_t l, Sym symmetry, int total_spin_twice, OrbQInfoTensor one,
                         OrbQInfoTensor two, OrbQInfoTensor mutual,
                         std::vector<std::size_t> fiedler_order) {
        auto impl = std::make_shared<OrbQInfo::Impl>();
        impl->norbitals = l;
        impl->symmetry = symmetry;
        impl->total_spin_twice = total_spin_twice;
        impl->one = std::move(one);
        impl->two = std::move(two);
        impl->mutual = std::move(mutual);
        impl->fiedler_order = std::move(fiedler_order);
        OrbQInfo out;
        out.impl_ = std::move(impl);
        return out;
    }
};
} // namespace detail

OrbQInfoTensor::OrbQInfoTensor() noexcept = default;
OrbQInfoTensor::OrbQInfoTensor(const OrbQInfoTensor&) noexcept = default;
OrbQInfoTensor::OrbQInfoTensor(OrbQInfoTensor&&) noexcept = default;
OrbQInfoTensor& OrbQInfoTensor::operator=(const OrbQInfoTensor&) noexcept = default;
OrbQInfoTensor& OrbQInfoTensor::operator=(OrbQInfoTensor&&) noexcept = default;
OrbQInfoTensor::~OrbQInfoTensor() = default;
bool OrbQInfoTensor::valid() const noexcept {
    return static_cast<bool>(impl_);
}
std::span<const std::size_t> OrbQInfoTensor::shape() const noexcept {
    return impl_ ? std::span<const std::size_t>(impl_->shape) : std::span<const std::size_t>{};
}
std::span<const std::size_t> OrbQInfoTensor::byte_strides() const noexcept {
    return impl_ ? std::span<const std::size_t>(impl_->strides) : std::span<const std::size_t>{};
}
std::span<const double> OrbQInfoTensor::values() const noexcept {
    return impl_ ? std::span<const double>(impl_->values) : std::span<const double>{};
}
OrbQInfo::OrbQInfo() noexcept = default;
OrbQInfo::OrbQInfo(const OrbQInfo&) noexcept = default;
OrbQInfo::OrbQInfo(OrbQInfo&&) noexcept = default;
OrbQInfo& OrbQInfo::operator=(const OrbQInfo&) noexcept = default;
OrbQInfo& OrbQInfo::operator=(OrbQInfo&&) noexcept = default;
OrbQInfo::~OrbQInfo() = default;
bool OrbQInfo::valid() const noexcept {
    return static_cast<bool>(impl_);
}
std::size_t OrbQInfo::norbitals() const noexcept {
    return impl_ ? impl_->norbitals : 0;
}
std::optional<Sym> OrbQInfo::symmetry() const noexcept {
    return impl_ ? std::optional{impl_->symmetry} : std::nullopt;
}
std::optional<OrbQInfoConvention> OrbQInfo::convention() const noexcept {
    return impl_ ? std::optional{OrbQInfoConvention::su2_multiplet_average} : std::nullopt;
}
std::optional<int> OrbQInfo::total_spin_twice() const noexcept {
    return impl_ && impl_->symmetry == Sym::su2 ? std::optional{impl_->total_spin_twice}
                                                : std::nullopt;
}
OrbQInfoTensor OrbQInfo::s1() const noexcept {
    return impl_ ? impl_->one : OrbQInfoTensor{};
}
OrbQInfoTensor OrbQInfo::s2() const noexcept {
    return impl_ ? impl_->two : OrbQInfoTensor{};
}
OrbQInfoTensor OrbQInfo::mutual_info() const noexcept {
    return impl_ ? impl_->mutual : OrbQInfoTensor{};
}
std::span<const std::size_t> OrbQInfo::fiedler_order() const noexcept {
    return impl_ ? std::span<const std::size_t>(impl_->fiedler_order)
                 : std::span<const std::size_t>{};
}

std::string_view to_string(OrbQInfoConvention value) noexcept {
    switch (value) {
    case OrbQInfoConvention::su2_multiplet_average:
        return "su2_multiplet_average";
    }
    return "unknown";
}
std::vector<std::size_t> measurement_detail::fiedler_order(std::span<const double> mutual_info,
                                                           std::size_t l) {
    std::vector<std::size_t> order(l);
    std::iota(order.begin(), order.end(), std::size_t{0});
    if (l <= 1)
        return order;
    std::vector<double> laplacian(l * l, 0.0), eigenvalues(l);
    for (std::size_t i = 0; i < l; ++i) {
        for (std::size_t j = 0; j < l; ++j) {
            if (i == j)
                continue;
            const double weight = mutual_info[i * l + j];
            laplacian[i * l + j] = -weight;
            laplacian[i * l + i] += weight;
        }
    }
    vm::linalg::symmetric_eigenvectors_upper(vm::linalg::column_major_view(laplacian.data(), l, l),
                                             vm::linalg::view(eigenvalues));
    // The Fiedler vector: the second column when its eigenvalue is simple. When it is degenerate
    // LAPACK may return any vector of its eigenspace, so take the eigenspace's projection of
    // the orbital axis it holds most of (the first, on a tie). Its sign, also the provider's,
    // makes the largest component (the first, on a tie) positive, and equal components are
    // ordered by orbital index, so every BLAS orders the chain alike.
    constexpr double degeneracy =
        64.0 * std::numeric_limits<double>::epsilon(); // numeric-literal: degeneracy tolerance
    const double spectrum_scale = std::max(1.0, std::abs(eigenvalues.back()));
    std::size_t cluster_end = 2U;
    while (cluster_end < l &&
           eigenvalues[cluster_end] - eigenvalues[1] <= degeneracy * spectrum_scale)
        ++cluster_end;
    std::vector<double> canonical;
    if (cluster_end > 2U) {
        const auto column = [&](std::size_t k) {
            return std::span<const double>(laplacian).subspan(k * l, l);
        };
        // Projector diagonal: how much of each orbital axis the eigenspace holds.
        std::size_t axis = 0U;
        double held = 0.0;
        for (std::size_t i = 0U; i < l; ++i) {
            double weight = 0.0;
            for (std::size_t k = 1U; k < cluster_end; ++k)
                weight += column(k)[i] * column(k)[i];
            if (weight > held) {
                held = weight;
                axis = i;
            }
        }
        canonical.assign(l, 0.0);
        for (std::size_t k = 1U; k < cluster_end; ++k)
            for (std::size_t i = 0U; i < l; ++i)
                canonical[i] += column(k)[axis] * column(k)[i];
    }
    const auto fiedler = canonical.empty() ? std::span<const double>(laplacian).subspan(l, l)
                                           : std::span<const double>(canonical);
    const auto largest = vm::linalg::largest_magnitude_index(fiedler);
    const double sign = fiedler[largest] < 0.0 ? -1.0 : 1.0; // numeric-literal: sign flip
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return std::pair{sign * fiedler[a], a} < std::pair{sign * fiedler[b], b};
    });
    return order;
}

namespace {
measurement_detail::SweepElement probe(std::uint8_t rank, std::initializer_list<std::size_t> axes) {
    measurement_detail::SweepElement e;
    e.rank = rank;
    std::copy(axes.begin(), axes.end(), e.axes.begin());
    return e;
}
// Validation bounds on measured probabilities, traces and partial traces: a few hundred
// times the evaluator's accumulated rounding, far below any physical violation.
constexpr double probability_tolerance = 5.0e-8; // numeric-literal: validation tolerance
constexpr double trace_tolerance = 2.0e-7;       // numeric-literal: validation tolerance
constexpr double spectrum_tolerance = 3.0e-7;    // numeric-literal: validation tolerance
constexpr double mutual_tolerance = 5.0e-7;      // numeric-literal: validation tolerance
double xlogx(double x) {
    return x > 0.0 ? -x * std::log(x) : 0.0;
}
void checked_probability(double& x, std::size_t orbital) {
    constexpr double tol = probability_tolerance;
    if (!std::isfinite(x) || x < -tol || x > 1.0 + tol)
        throw std::runtime_error("orbital RDM probability is outside [0,1]: orbital " +
                                 vm::base::text(orbital) + " value " + vm::base::text(x) +
                                 ", tolerance " + vm::base::text(tol));
    x = std::clamp(x, 0.0, 1.0);
}
struct Eigensystem {
    std::vector<double> values, vectors;
    std::size_t n = 0;
};
Eigensystem eigensystem(std::span<const double> upper, std::size_t n) {
    std::vector<double> vectors(n * n, 0.0), values(n);
    auto it = upper.begin();
    for (std::size_t row = 0; row < n; ++row)
        for (std::size_t column = row; column < n; ++column) {
            const double value = *it++;
            vectors[row + column * n] = vectors[column + row * n] = value;
        }
    vm::linalg::symmetric_eigenvectors_upper(vm::linalg::column_major_view(vectors.data(), n, n),
                                             vm::linalg::view(values));
    return {std::move(values), std::move(vectors), n};
}
std::vector<double> reconstruct(const Eigensystem& e) {
    auto scaled = e.vectors;
    for (std::size_t column = 0; column < e.n; ++column)
        vm::linalg::scale(e.values[column],
                          vm::linalg::VectorView<double>{scaled.data() + column * e.n, e.n});
    std::vector<double> matrix(e.n * e.n, 0.0);
    vm::linalg::gemm(
        1.0, vm::linalg::column_major_view(scaled.data(), e.n, e.n),
        vm::linalg::transpose(vm::linalg::column_major_view(e.vectors.data(), e.n, e.n)), 0.0,
        vm::linalg::column_major_view(matrix.data(), e.n, e.n));
    // The reconstructed matrix is symmetric, so its column-major storage preserves the
    // row-major indexing used by the marginal formulas below.
    return matrix;
}
struct PairData {
    double entropy = 0, number_i = 0, number_j = 0, double_i = 0, double_j = 0;
};
PairData pair_entropy(const std::array<double, 15>& y, bool same_irrep) {
    namespace table = generated_orb_q_info;
    std::array<double, 15> a{};
    for (const auto& entry : table::coordinate_map)
        a[entry.row] += entry.value * y[entry.column];
    if (!same_irrep) {
        for (auto index : {2U, 5U, 8U, 12U}) {
            if (std::abs(a[index]) > probability_tolerance)
                throw std::runtime_error("two-orbital point-group zero failed: coordinate " +
                                         vm::base::text(index) + " is " + vm::base::text(a[index]) +
                                         ", tolerance " + vm::base::text(probability_tolerance));
            a[index] = 0.0;
        }
    }
    double trace = 0.0;
    for (std::size_t k = 0; k < a.size(); ++k)
        trace += table::trace_weights[k] * a[k];
    if (!std::isfinite(trace) || std::abs(trace - 1.0) > trace_tolerance || trace <= 0)
        throw std::runtime_error("two-orbital RDM trace failed: trace " + vm::base::text(trace) +
                                 ", expected 1 within " + vm::base::text(trace_tolerance));
    for (double& v : a)
        v /= trace;
    std::array<Eigensystem, table::sectors.size()> blocks;
    for (std::size_t h = 0; h < blocks.size(); ++h) {
        const auto& sector = table::sectors[h];
        const std::size_t packed = sector.dimension * (sector.dimension + 1U) / 2U;
        blocks[h] =
            eigensystem(std::span<const double>(a).subspan(sector.first, packed), sector.dimension);
    }
    double total = 0;
    constexpr double tol = probability_tolerance;
    for (std::size_t h = 0; h < blocks.size(); ++h)
        for (double& v : blocks[h].values) {
            if (!std::isfinite(v) || v < -tol)
                throw std::runtime_error("two-orbital RDM is not positive: eigenvalue " +
                                         vm::base::text(v) + " in sector " + vm::base::text(h) +
                                         ", tolerance " + vm::base::text(tol));
            v = std::max(0.0, v);
            total += table::sectors[h].degeneracy * v;
        }
    if (std::abs(total - 1.0) > spectrum_tolerance || total <= 0)
        throw std::runtime_error("two-orbital spectrum is not normalized: total " +
                                 vm::base::text(total) + ", expected 1 within " +
                                 vm::base::text(spectrum_tolerance));
    PairData result;
    std::array<double, 15> r{};
    for (std::size_t h = 0; h < blocks.size(); ++h) {
        for (double& v : blocks[h].values) {
            v /= total;
            result.entropy += table::sectors[h].degeneracy * xlogx(v);
        }
        // Repack the renormalized sector in the same upper-triangle coordinate order.
        const auto matrix = reconstruct(blocks[h]);
        const std::size_t n = blocks[h].n;
        auto out = r.begin() + table::sectors[h].first;
        for (std::size_t row = 0; row < n; ++row)
            for (std::size_t column = row; column < n; ++column)
                *out++ = matrix[row * n + column];
    }
    for (std::size_t k = 0; k < r.size(); ++k) {
        result.number_i += table::number_i_weights[k] * r[k];
        result.number_j += table::number_j_weights[k] * r[k];
        result.double_i += table::pair_i_weights[k] * r[k];
        result.double_j += table::pair_j_weights[k] * r[k];
    }
    return result;
}
} // namespace

OrbQInfo orb_q_info(const WF& wavefunction, const Execution& execution) {
    dmrg_detail::OperationScope operation(OperationPhase::measurements);
    const auto snapshot = detail::WFAccess::snapshot(wavefunction);
    if (!snapshot)
        throw std::runtime_error(
            "orbital information requires a valid retained wavefunction: the wavefunction is "
            "empty or its retained state was released");
    const auto& metadata = snapshot.metadata();
    const auto* retained = std::get_if<dmrg_detail::Su2RetainedState>(&snapshot.state());
    if (metadata.symmetry != Sym::su2 || retained == nullptr)
        throw std::runtime_error(std::string("retained SU2 state is unavailable: ") +
                                 (metadata.symmetry != Sym::su2
                                      ? "the wavefunction is not SU2 symmetric"
                                      : "the retained state holds another symmetry"));
    const auto& su2 = *retained;
    const std::size_t l = metadata.norbitals;
    if (!l || l > std::numeric_limits<std::size_t>::max() / l)
        throw std::length_error("orbital-information layout overflow: " + vm::base::text(l) +
                                " orbitals");
    std::vector<measurement_detail::SweepElement> probes;
    // Per orbital its occupation and double occupation; per pair the remaining elements of
    // its two-orbital RDM.
    probes.reserve(2 * l + 10 * (l * (l - 1) / 2));
    for (std::size_t i = 0; i < l; ++i) {
        probes.push_back(probe(1, {i, i}));
        probes.push_back(probe(2, {i, i, i, i}));
    }
    for (std::size_t i = 0; i < l; ++i)
        for (std::size_t j = i + 1; j < l; ++j) {
            probes.push_back(probe(1, {i, j}));
            probes.push_back(probe(2, {i, i, i, j}));
            probes.push_back(probe(2, {i, j, i, j}));
            probes.push_back(probe(2, {i, i, j, j}));
            probes.push_back(probe(2, {i, j, j, i}));
            probes.push_back(probe(2, {i, j, j, j}));
            probes.push_back(probe(3, {i, i, i, i, j, j}));
            probes.push_back(probe(3, {i, i, i, j, j, j}));
            probes.push_back(probe(3, {i, i, j, j, j, j}));
            probes.push_back(probe(4, {i, i, i, i, j, j, j, j}));
        }
    const auto values =
        measurement_detail::measure_selected(wavefunction, std::move(probes), execution);
    std::vector<double> s1(l), s2(l * l), mi(l * l), occupations(l), double_occupancies(l);
    std::size_t at = 0;
    namespace table = generated_orb_q_info;
    for (std::size_t i = 0; i < l; ++i) {
        const double n = values[at++], dr = values[at++];
        occupations[i] = n;
        double_occupancies[i] = dr;
        // Generated multiplet probabilities of one magnetic component each.
        const std::array<double, 3> y{1.0, n, dr};
        std::array<double, 3> p{};
        for (const auto& entry : table::one_orbital_map)
            p[entry.row] += entry.value * y[entry.column];
        for (double& x : p)
            checked_probability(x, i);
        double sum = 0.0;
        for (std::size_t h = 0; h < p.size(); ++h)
            sum += table::one_orbital_degeneracy[h] * p[h];
        if (std::abs(sum - 1) > trace_tolerance || sum <= 0)
            throw std::runtime_error("one-orbital RDM trace failed: orbital " + vm::base::text(i) +
                                     " trace " + vm::base::text(sum) + ", expected 1 within " +
                                     vm::base::text(trace_tolerance));
        s1[i] = 0.0;
        for (std::size_t h = 0; h < p.size(); ++h)
            s1[i] += table::one_orbital_degeneracy[h] * xlogx(p[h] / sum);
        s2[i * l + i] = s1[i];
        mi[i * l + i] = 0.0;
    }
    for (std::size_t i = 0; i < l; ++i)
        for (std::size_t j = i + 1; j < l; ++j) {
            // y: 1, then the probes (1,ii) (1,ij) (1,jj) (2,iiii) (2,iiij) (2,ijij) (2,iijj)
            // (2,ijji) (2,ijjj) (2,jjjj) and the rank-3 and -4 elements; the one-orbital ones
            // come from the orbitals' own probes.
            std::array<double, 15> y{};
            y[0] = 1;
            for (std::size_t q = 1; q < 15; ++q)
                y[q] = q == 1U    ? occupations[i]
                       : q == 3U  ? occupations[j]
                       : q == 4U  ? double_occupancies[i]
                       : q == 10U ? double_occupancies[j]
                                  : values[at++];
            const bool same_irrep = su2.irreps[metadata.original_to_internal[i]] ==
                                    su2.irreps[metadata.original_to_internal[j]];
            const auto pair = [&] {
                try {
                    return pair_entropy(y, same_irrep);
                } catch (const std::runtime_error& error) {
                    throw std::runtime_error(std::string(error.what()) + " (orbitals " +
                                             vm::base::text(i) + "," + vm::base::text(j) + ")");
                }
            }();
            for (auto [actual, expected] : {std::pair{pair.number_i, occupations[i]},
                                            std::pair{pair.number_j, occupations[j]},
                                            std::pair{pair.double_i, double_occupancies[i]},
                                            std::pair{pair.double_j, double_occupancies[j]}})
                if (std::abs(actual - expected) > trace_tolerance)
                    throw std::runtime_error(
                        "repaired two-to-one orbital partial trace failed: orbitals " +
                        vm::base::text(i) + "," + vm::base::text(j) + " give " +
                        vm::base::text(actual) + ", expected " + vm::base::text(expected) +
                        ", tolerance " + vm::base::text(trace_tolerance));
            const double e = pair.entropy;
            s2[i * l + j] = s2[j * l + i] = e;
            // Half mutual information, the public definition (include/vibemaquis/dmrg.hpp).
            double v = (s1[i] + s1[j] - e) / 2;
            if (v < -mutual_tolerance)
                throw std::runtime_error("mutual information is significantly negative: orbitals " +
                                         vm::base::text(i) + "," + vm::base::text(j) + " give " +
                                         vm::base::text(v) + ", tolerance " +
                                         vm::base::text(mutual_tolerance));
            v = std::max(0.0, v);
            mi[i * l + j] = mi[j * l + i] = v;
        }
    if (at != values.size())
        throw std::logic_error("selected orbital-information scatter mismatch: consumed " +
                               vm::base::text(at) + " of " + vm::base::text(values.size()) +
                               " measured values");
    auto order = measurement_detail::fiedler_order(mi, l);
    auto one = detail::OrbQInfoTensorAccess::make(std::move(s1), {l});
    auto two = detail::OrbQInfoTensorAccess::make(std::move(s2), {l, l});
    auto mutual = detail::OrbQInfoTensorAccess::make(std::move(mi), {l, l});
    return detail::OrbQInfoAccess::make(l, Sym::su2, su2.target.spin_twice, std::move(one),
                                        std::move(two), std::move(mutual), std::move(order));
}

} // namespace vibemaquis
