#include <vibemaquis/dmrg.hpp>
#include <vibemaquis/progress.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <type_traits>

static_assert(std::is_default_constructible_v<vibemaquis::DMRGOpts>);
static_assert(!std::is_default_constructible_v<vibemaquis::WF>);
static_assert(!std::is_default_constructible_v<vibemaquis::DenseRDMTensor>);
static_assert(!std::is_default_constructible_v<vibemaquis::OrbQInfo>);

namespace {
vibemaquis::DMRGOpts tiny(vibemaquis::Su2Sector sector) {
    vibemaquis::DMRGOpts opts{
        vibemaquis::FcidumpText{"&FCI NORB=2, NELEC=2, MS2=0, ORBSYM=1,1, ISYM=1 &END\n"
                                " -1.0 2 1 0 0\n 0.0 0 0 0 0\n"},
        std::move(sector)};
    opts.max_bond_dims = {4U};
    opts.max_sweeps = 6U;
    opts.noise = {};
    opts.davidson_max_iterations = 32U;
    opts.davidson_tol = 1.0e-10;
    if (opts.execution.backend != vibemaquis::Backend::CPU || !opts.execution.gpu_devices.empty())
        throw std::runtime_error("public backend defaults changed");
    return opts;
}

bool permutation(std::span<const std::size_t> order) {
    return order.size() == 2U && order[0] < 2U && order[1] < 2U && order[0] != order[1];
}
} // namespace

int main() {
    const bool convention_name =
        vibemaquis::to_string(vibemaquis::OrbQInfoConvention::su2_multiplet_average) ==
        "su2_multiplet_average";
    auto su2_opts = tiny(vibemaquis::Su2Sector{0});
    bool serialized_progress = false;
    su2_opts.progress_callback = [&](const vibemaquis::ProgressEvent& event) {
        if (vibemaquis::progress_event_to_json(event).empty())
            throw std::runtime_error("empty typed progress serialization");
        serialized_progress = true;
    };
    const std::string su2_chkp = "package-consumer-su2.vmchk";
    su2_opts.chkp.output = su2_chkp;
    const auto su2 = vibemaquis::run(su2_opts);

    if (!vibemaquis::succeeded(su2.status) || su2.roots.size() != 1U || !su2.roots[0].energy ||
        !su2.roots[0].wf) {
        (void)std::remove(su2_chkp.c_str());
        return 1;
    }

    const auto loaded_su2 = vibemaquis::load_wf(su2_chkp);
    (void)std::remove(su2_chkp.c_str());

    const auto su2_rdms = vibemaquis::rdm12(*su2.roots[0].wf);
    const std::array<vibemaquis::RDMIndex, 2U> indices{
        std::array<std::size_t, 6U>{0U, 0U, 1U, 1U, 0U, 0U},
        std::array<std::size_t, 8U>{0U, 0U, 1U, 1U, 0U, 0U, 1U, 1U}};
    const auto selected = vibemaquis::selected_rdms(*su2.roots[0].wf, indices);
    const auto su2_information = vibemaquis::orb_q_info(*su2.roots[0].wf);
    const auto loaded_su2_rdm = vibemaquis::rdm1(loaded_su2);
    if (selected.size() != indices.size())
        return 1;

    return convention_name && serialized_progress && loaded_su2.valid() &&
                   loaded_su2.norbitals() == 2U && loaded_su2.symmetry() == vibemaquis::Sym::su2 &&
                   su2_information.total_spin_twice() == 0 &&
                   permutation(su2_information.fiedler_order()) && su2_rdms.rdm1.valid() &&
                   su2_rdms.rdm2.valid() &&
                   std::ranges::equal(loaded_su2_rdm.values(), su2_rdms.rdm1.values())
               ? 0
               : 1;
}
