#include "base/text.hpp"
#include "dmrg/api/operation_timing.hpp"
#include "dmrg/measurement/dense_rdm_tensor_access.hpp"
#include "dmrg/measurement/rdm_measurement.hpp"
#include "dmrg/measurement/rdm_sweep.hpp"
#include "vibemaquis/dmrg.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>
namespace vibemaquis {
struct DenseRDMTensor::Impl {
    std::vector<double> values;
    std::array<std::size_t, 6> shape{}, strides{};
    std::size_t norbitals = 0;
    std::uint8_t particle_rank = 0;
};
DenseRDMTensor detail::DenseRDMTensorAccess::make(std::vector<double>&& values, std::size_t k,
                                                  std::uint8_t particle_rank) {
    if (particle_rank < 1U || particle_rank > 3U)
        throw std::invalid_argument("dense RDM tensor rank is invalid: particle rank " +
                                    vm::base::text(particle_rank) + ", expected 1 to 3");
    const auto dimension = 2U * particle_rank;
    std::size_t count = 1;
    for (std::size_t i = 0; i < dimension; ++i) {
        if (k && count > std::numeric_limits<std::size_t>::max() / k)
            throw std::length_error("dense RDM tensor shape overflow: " + vm::base::text(k) +
                                    " orbitals over " + vm::base::text(dimension) +
                                    " axes exceed size_t elements");
        count *= k;
    }
    if (values.size() != count)
        throw std::invalid_argument("dense RDM tensor storage has wrong size: got " +
                                    vm::base::text(values.size()) + " values, expected " +
                                    vm::base::text(count) + " for " + vm::base::text(k) +
                                    " orbitals, particle rank " + vm::base::text(particle_rank));
    auto p = std::make_shared<DenseRDMTensor::Impl>();
    p->values = std::move(values);
    p->particle_rank = particle_rank;
    p->norbitals = k;
    std::size_t stride = sizeof(double);
    for (std::size_t i = dimension; i-- > 0U;) {
        p->shape[i] = k;
        p->strides[i] = stride;
        if (i && k && stride > std::numeric_limits<std::size_t>::max() / k)
            throw std::length_error("dense RDM tensor stride overflow: axis " + vm::base::text(i) +
                                    ", stride " + vm::base::text(stride) + " bytes times " +
                                    vm::base::text(k) + " orbitals exceeds size_t");
        stride *= k;
    }
    DenseRDMTensor out;
    out.impl_ = std::move(p);
    return out;
}
DenseRDMTensor::DenseRDMTensor() noexcept = default;
DenseRDMTensor::DenseRDMTensor(const DenseRDMTensor&) noexcept = default;
DenseRDMTensor::DenseRDMTensor(DenseRDMTensor&&) noexcept = default;
DenseRDMTensor& DenseRDMTensor::operator=(const DenseRDMTensor&) noexcept = default;
DenseRDMTensor& DenseRDMTensor::operator=(DenseRDMTensor&&) noexcept = default;
DenseRDMTensor::~DenseRDMTensor() = default;
bool DenseRDMTensor::valid() const noexcept {
    return bool(impl_);
}
std::uint8_t DenseRDMTensor::particle_rank() const noexcept {
    return impl_ ? impl_->particle_rank : 0U;
}
std::size_t DenseRDMTensor::norbitals() const noexcept {
    return impl_ ? impl_->norbitals : 0U;
}
std::span<const std::size_t> DenseRDMTensor::shape() const noexcept {
    return impl_ ? std::span<const std::size_t>(impl_->shape.data(),
                                                std::size_t{2} * impl_->particle_rank)
                 : std::span<const std::size_t>{};
}
std::span<const std::size_t> DenseRDMTensor::byte_strides() const noexcept {
    return impl_ ? std::span<const std::size_t>(impl_->strides.data(),
                                                std::size_t{2} * impl_->particle_rank)
                 : std::span<const std::size_t>{};
}
std::span<const double> DenseRDMTensor::values() const noexcept {
    return impl_ ? std::span<const double>(impl_->values) : std::span<const double>{};
}
namespace {
measurement_detail::RDMValues measure(const WF& wavefunction, unsigned ranks,
                                      const Execution& execution) {
    if (!wavefunction.valid())
        throw std::runtime_error(
            "particle RDM measurement requires a valid wavefunction: rank mask " +
            vm::base::text(ranks));
    const std::array<measurement_detail::SweepPair, 1> one{{{&wavefunction, &wavefunction}}};
    return std::move(measurement_detail::rdm_densities(one, ranks, false, {}, execution).front());
}
} // namespace

DenseRDMTensor rdm1(const WF& wavefunction, const Execution& execution) {
    dmrg_detail::OperationScope operation(OperationPhase::measurements);
    return detail::DenseRDMTensorAccess::make(std::move(measure(wavefunction, 1U, execution).rdm1),
                                              wavefunction.norbitals(), 1U);
}

DenseRDMTensor rdm2(const WF& wavefunction, const Execution& execution) {
    dmrg_detail::OperationScope operation(OperationPhase::measurements);
    return detail::DenseRDMTensorAccess::make(std::move(measure(wavefunction, 2U, execution).rdm2),
                                              wavefunction.norbitals(), 2U);
}

RDM12 rdm12(const WF& wavefunction, const Execution& execution) {
    dmrg_detail::OperationScope operation(OperationPhase::measurements);
    auto measured = measure(wavefunction, 3U, execution);
    const auto k = wavefunction.norbitals();
    return {detail::DenseRDMTensorAccess::make(std::move(measured.rdm1), k, 1U),
            detail::DenseRDMTensorAccess::make(std::move(measured.rdm2), k, 2U)};
}

std::vector<double> selected_rdms(const WF& wavefunction, std::span<const RDMIndex> indices,
                                  const Execution& execution) {
    dmrg_detail::OperationScope operation(OperationPhase::measurements);
    if (indices.empty())
        return {};
    if (!wavefunction.valid())
        throw std::runtime_error(
            "selected particle RDM measurement requires a valid wavefunction: " +
            vm::base::text(indices.size()) + " indices requested");
    const auto norbitals = wavefunction.norbitals();
    std::vector<measurement_detail::SweepElement> elements;
    elements.reserve(indices.size());
    for (const auto& index : indices)
        std::visit(
            [&](const auto& axes) {
                if (!std::all_of(axes.begin(), axes.end(),
                                 [norbitals](std::size_t axis) { return axis < norbitals; })) {
                    std::string listed;
                    for (const auto axis : axes)
                        listed += (listed.empty() ? "" : ",") + vm::base::text(axis);
                    throw std::invalid_argument(
                        "selected particle RDM orbital index is out of range: axes (" + listed +
                        ") with " + vm::base::text(norbitals) + " orbitals");
                }
                measurement_detail::SweepElement e;
                e.rank = static_cast<std::uint8_t>(axes.size() / 2U);
                std::copy(axes.begin(), axes.end(), e.axes.begin());
                elements.push_back(e);
            },
            index);
    return measurement_detail::measure_selected(wavefunction, std::move(elements), execution);
}
} // namespace vibemaquis
