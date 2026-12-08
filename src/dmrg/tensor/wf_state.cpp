#include "dmrg/tensor/wf_state.hpp"

#include "dmrg/symmetry/point_group.hpp"
#include "dmrg/tensor/index_identity.hpp"
#include "dmrg/tensor/reduced_tensor.hpp"
#include "vibemaquis/dmrg.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <utility>
#include <variant>

namespace vibemaquis {

dmrg_detail::WFMetadata
dmrg_detail::make_wavefunction_metadata(Sym symmetry,
                                        std::span<const std::size_t> internal_to_original,
                                        std::span<const PG> irreps, double norm_squared) {
    WFMetadata metadata;
    metadata.symmetry = symmetry;
    metadata.norbitals = irreps.size();
    metadata.internal_to_original.resize(irreps.size());
    if (internal_to_original.empty())
        std::iota(metadata.internal_to_original.begin(), metadata.internal_to_original.end(), 0U);
    else
        std::copy(internal_to_original.begin(), internal_to_original.end(),
                  metadata.internal_to_original.begin());
    metadata.original_to_internal.resize(irreps.size());
    for (std::size_t internal = 0; internal < irreps.size(); ++internal)
        metadata.original_to_internal[metadata.internal_to_original[internal]] = internal;
    metadata.internal_irreps.assign(irreps.begin(), irreps.end());
    metadata.norm_squared = norm_squared;
    return metadata;
}

struct WF::Impl {
    dmrg_detail::WFMetadata metadata;
    dmrg_detail::RetainedBackendState state;
    mutable std::mutex measurement_mutex;
};

WF::WF() noexcept = default;
WF::WF(const WF&) noexcept = default;
WF::WF(WF&&) noexcept = default;
WF& WF::operator=(const WF&) noexcept = default;
WF& WF::operator=(WF&&) noexcept = default;
WF::~WF() = default;
bool WF::valid() const noexcept {
    return static_cast<bool>(impl_);
}
std::size_t WF::norbitals() const noexcept {
    return impl_ ? impl_->metadata.norbitals : 0U;
}
std::optional<Sym> WF::symmetry() const noexcept {
    return impl_ ? std::optional{impl_->metadata.symmetry} : std::nullopt;
}
std::optional<double> WF::energy() const noexcept {
    return impl_ ? impl_->metadata.energy : std::nullopt;
}
std::optional<bool> WF::converged() const noexcept {
    return impl_ ? impl_->metadata.converged : std::nullopt;
}
std::size_t WF::root() const noexcept {
    return impl_ ? impl_->metadata.root : 0U;
}
std::vector<std::size_t> WF::orbital_order() const {
    return impl_ ? impl_->metadata.internal_to_original : std::vector<std::size_t>{};
}

std::vector<std::size_t> WF::bond_dims() const {
    std::vector<std::size_t> result;
    if (!impl_)
        return result;
    const auto& sites = std::get<dmrg_detail::Su2RetainedState>(impl_->state).sites;
    for (std::size_t i = 0U; i + 1U < sites.size(); ++i)
        result.push_back(reduced_bond_dimension(sites[i].right_index()));
    return result;
}

namespace detail {
WF WFAccess::make(dmrg_detail::StateCapture capture) {
    WF result;
    if (std::holds_alternative<std::monostate>(capture.state))
        return result;
    auto impl = std::make_shared<WF::Impl>();
    impl->metadata = std::move(capture.metadata);
    impl->state = std::move(capture.state);
    result.impl_ = std::move(impl);
    return result;
}
WFAccess::Snapshot WFAccess::snapshot(const WF& value) noexcept {
    Snapshot result;
    result.gpu_home_ = value;
    if (!result.gpu_home_.impl_)
        return result;
    result.metadata_ = &result.gpu_home_.impl_->metadata;
    result.state_ = &result.gpu_home_.impl_->state;
    result.mutex_ = &result.gpu_home_.impl_->measurement_mutex;
    return result;
}

} // namespace detail

namespace {

std::optional<std::string_view> metadata_defect(const dmrg_detail::WFMetadata& metadata) noexcept {
    const auto nsites = metadata.norbitals;
    if (metadata.symmetry != Sym::su2 || !std::isfinite(metadata.norm_squared) ||
        !(metadata.norm_squared > 0.0))
        return "wavefunction metadata is invalid";
    if (nsites == 0U || metadata.internal_to_original.size() != nsites ||
        metadata.original_to_internal.size() != nsites || metadata.internal_irreps.size() != nsites)
        return "wavefunction metadata cardinality is invalid";
    for (std::size_t internal = 0U; internal < nsites; ++internal) {
        const auto original = metadata.internal_to_original[internal];
        if (original >= nsites || metadata.original_to_internal[original] != internal)
            return "orbital permutations are invalid";
    }
    for (std::size_t original = 0U; original < nsites; ++original) {
        const auto internal = metadata.original_to_internal[original];
        if (internal >= nsites || metadata.internal_to_original[internal] != original)
            return "orbital permutations are invalid";
    }
    return std::nullopt;
}

bool unit_sector(const ReducedIndex& index, ReducedCharge charge) noexcept {
    const auto* sector = index.find(charge);
    return index.size() == 1U && sector != nullptr && sector->reduced_dimension == 1U;
}

std::optional<std::string_view> su2_defect(const dmrg_detail::WFMetadata& metadata,
                                           const dmrg_detail::Su2RetainedState& state) noexcept {
    const auto nsites = metadata.norbitals;
    if (state.sites.size() != nsites || state.irreps != metadata.internal_irreps)
        return "retained site metadata is inconsistent";
    const int particle_number = state.target.particle_number;
    const int spin_twice = state.target.spin_twice;
    if (particle_number < 0 || particle_number > static_cast<int>(2U * nsites) || spin_twice < 0 ||
        static_cast<std::size_t>(spin_twice) >
            std::min(static_cast<std::size_t>(particle_number),
                     2U * nsites - static_cast<std::size_t>(particle_number)) ||
        ((spin_twice - particle_number) & 1) != 0)
        return "retained target sector is impossible";
    if (!unit_sector(state.sites.front().left_index(), {0, 0, PG{0U}}) ||
        !unit_sector(state.sites.back().right_index(), state.target))
        return "retained boundary charges are invalid";
    for (std::size_t site = 0U; site < nsites; ++site) {
        const auto& tensor = state.sites[site];
        const auto& physical = tensor.physical_index();
        const auto irrep = state.irreps[site];
        for (const ReducedCharge charge : {ReducedCharge{0, 0, PG{0U}}, ReducedCharge{1, 1, irrep},
                                           ReducedCharge{0, 2, irrep + irrep}})
            if (const auto* sector = physical.find(charge);
                sector == nullptr || sector->reduced_dimension != 1U)
                return "retained local basis is invalid";
        if (physical.size() != 3U)
            return "retained local basis is invalid";
        if (tensor.left_index().size() == 0U || tensor.right_index().size() == 0U ||
            tensor.data().blocks().empty())
            return "retained tensor layout is empty";
        if (site + 1U < nsites &&
            !detail::same_index(tensor.right_index(), state.sites[site + 1U].left_index()))
            return "retained bond layouts are inconsistent";
        for (const auto& block : tensor.data().blocks()) {
            const auto* row = tensor.left_product_basis().index().find(block.source);
            const auto* column = tensor.right_index().find(block.target);
            if (!(block.source == block.target) || row == nullptr || column == nullptr ||
                block.values.rows() != row->reduced_dimension ||
                block.values.cols() != column->reduced_dimension || block.values.size() == 0U)
                return "retained tensor block is malformed";
        }
        // Gauge absorption preserves the opposite bond, including sectors with no
        // remaining local fusion route. Only charge-legal sectors have data blocks
        // (Keller--Reiher, arXiv:1602.01145, Eq. (22)).
        for (const auto& sector : tensor.right_index().sectors()) {
            const auto expected =
                tensor.left_product_basis().index().find(sector.charge) == nullptr ? 0 : 1;
            if (std::ranges::count_if(tensor.data().blocks(), [&](const auto& block) {
                    return block.target == sector.charge;
                }) != expected)
                return "retained tensor blocks do not match local fusion routes";
        }
    }
    return std::nullopt;
}

} // namespace

std::optional<std::string_view>
dmrg_detail::state_capture_defect(const StateCapture& capture) noexcept {
    if (const auto defect = metadata_defect(capture.metadata))
        return defect;
    if (const auto* state = std::get_if<Su2RetainedState>(&capture.state))
        return su2_defect(capture.metadata, *state);
    return "retained state is not SU(2)";
}

} // namespace vibemaquis
