#include "dmrg/run/transition.hpp"

#include "dense_overlap.hpp"
#include "dmrg/run/root_projections.hpp"
#include "dmrg/tensor/su2_two_site_tiles.hpp"
#include "dmrg/tensor/two_site.hpp"
#include "mixed_overlap_oracle.hpp"

#include "dmrg/backend/host_planned_backend.hpp"
#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/tensor/mps.hpp"

#ifndef VM_TEST_CUDA_UNAVAILABLE
#include "dmrg/backend/cuda/device.hpp"
#include "dmrg/backend/cuda/gpu_planned_backend.hpp"
#endif

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {

using namespace vibemaquis;
using Catch::Approx;

struct Chain {
    std::vector<LocalAlgebra> algebra;
    std::vector<ReducedIndex> physical;
};
Chain chain() {
    Chain c;
    for (const auto irrep : {PG{0}, PG{1}, PG{1}, PG{0}, PG{1}, PG{0}})
        c.algebra.emplace_back(irrep);
    for (const auto& a : c.algebra)
        c.physical.push_back(a.physical_index());
    return c;
}

} // namespace

TEST_CASE("planned overlaps match the dense host fold for norms and transitions",
          "[run][transition][overlap]") {
    const auto c = chain();
    const ReducedCharge target{1, 3, PG{0}};
    auto ket = initialize_canonical_mps(c.physical, target, 8U, 1U, 1201U);
    const auto bra = initialize_canonical_mps(c.physical, target, 16U, 2U, 1203U);
    ket[2].scale(1.7); // not normalized, centre elsewhere

    HostPlannedBackend host;
    REQUIRE(dmrg_detail::overlap(host, ket, ket, c.algebra) ==
            Approx(dense_overlap(ket, ket, c.algebra)).epsilon(1.0e-12));
    REQUIRE(dmrg_detail::overlap(host, bra, ket, c.algebra) ==
            Approx(dense_overlap(bra, ket, c.algebra)).margin(1.0e-12));
    REQUIRE(dmrg_detail::overlap(host, ket, bra, c.algebra) ==
            Approx(dense_overlap(ket, bra, c.algebra)).margin(1.0e-12));
    const auto other = initialize_canonical_mps(c.physical, ReducedCharge{3, 3, PG{0}}, 8U, 1U, 7U);
    REQUIRE_THROWS_AS(dmrg_detail::overlap(host, other, ket, c.algebra), std::invalid_argument);
}

#ifndef VM_TEST_CUDA_UNAVAILABLE
TEST_CASE("planned overlaps on a GPU match the host backend", "[run][transition][overlap][cuda]") {
    const auto c = chain();
    const ReducedCharge target{1, 3, PG{0}};
    const auto ket = initialize_canonical_mps(c.physical, target, 8U, 1U, 1301U);
    const auto bra = initialize_canonical_mps(c.physical, target, 16U, 4U, 1303U);
    GpuPlannedBackend gpu({resolve_cuda_devices({}).front()}, nullptr);
    HostPlannedBackend host;
    REQUIRE(dmrg_detail::overlap(gpu, ket, ket, c.algebra) ==
            Approx(dmrg_detail::overlap(host, ket, ket, c.algebra)).epsilon(1.0e-12));
    REQUIRE(dmrg_detail::overlap(gpu, bra, ket, c.algebra) ==
            Approx(dmrg_detail::overlap(host, bra, ket, c.algebra)).margin(1.0e-12));
}

TEST_CASE("planned overlaps over several GPUs match the host backend",
          "[run][transition][overlap][cuda]") {
    const auto devices = resolve_cuda_devices({});
    if (devices.size() < 2U)
        SKIP("two GPUs are needed (a rank per GPU)");
    const auto c = chain();
    const ReducedCharge target{1, 3, PG{0}};
    const auto ket = initialize_canonical_mps(c.physical, target, 12U, 2U, 1401U);
    const auto bra = initialize_canonical_mps(c.physical, target, 20U, 3U, 1403U);
    GpuPlannedBackend gpus(devices, nullptr);
    HostPlannedBackend host;
    REQUIRE(dmrg_detail::overlap(gpus, ket, ket, c.algebra) ==
            Approx(dmrg_detail::overlap(host, ket, ket, c.algebra)).epsilon(1.0e-12));
    REQUIRE(dmrg_detail::overlap(gpus, bra, ket, c.algebra) ==
            Approx(dmrg_detail::overlap(host, bra, ket, c.algebra)).margin(1.0e-12));
}
#endif

TEST_CASE("planned root projections match the dense mixed-overlap environments",
          "[run][transition][projection]") {
    const auto c = chain();
    const std::vector<PG> irreps{PG{0}, PG{1}, PG{1}, PG{0}, PG{1}, PG{0}};
    const ReducedCharge target{1, 3, PG{0}};
    const auto current = initialize_canonical_mps(c.physical, target, 8U, 1U, 1501U);
    const auto first_reference = initialize_canonical_mps(c.physical, target, 16U, 2U, 1503U);
    const auto second_reference = initialize_canonical_mps(c.physical, target, 4U, 3U, 1505U);
    const std::array<std::span<const MpsTensor>, 2U> references{
        std::span<const MpsTensor>(first_reference), std::span<const MpsTensor>(second_reference)};
    Su2MixedOverlapEnvironments dense(references, current, c.algebra);
    HostPlannedBackend host;
    dmrg_detail::Su2RootProjections planned(host, references, current, c.algebra, irreps, true);
    for (std::size_t first = 0U; first + 1U < current.size(); ++first) {
        const TwoSiteTensor pair(current[first], current[first + 1U]);
        const Su2PairCoupledBasis basis(pair);
        const auto expected = dense.two_site_vectors(first, pair);
        const auto vectors = planned.vectors(first, current, basis);
        REQUIRE(vectors.size() == expected.size());
        for (std::size_t r = 0U; r < vectors.size(); ++r) {
            std::vector<double> want(basis.scalar_size());
            basis.from_sequential(expected[r], want);
            double scale = 0.0, difference = 0.0;
            for (std::size_t i = 0U; i < want.size(); ++i) {
                scale = std::max(scale, std::abs(want[i]));
                difference = std::max(difference, std::abs(vectors[r][i] - want[i]));
            }
            INFO("bond " << first << " reference " << r);
            REQUIRE(scale > 0.0);
            REQUIRE(difference <= 1.0e-12 * scale);
        }
        if (first + 2U < current.size()) {
            dense.commit_left(first, dense.stage_left(first, current[first]));
            planned.advanced(first, true, current);
        }
    }
}

#ifndef VM_TEST_CUDA_UNAVAILABLE
TEST_CASE("planned root projections on a GPU match the host backend",
          "[run][transition][projection][cuda]") {
    const auto c = chain();
    const std::vector<PG> irreps{PG{0}, PG{1}, PG{1}, PG{0}, PG{1}, PG{0}};
    const ReducedCharge target{1, 3, PG{0}};
    const auto current = initialize_canonical_mps(c.physical, target, 8U, 1U, 1601U);
    const auto reference = initialize_canonical_mps(c.physical, target, 16U, 2U, 1603U);
    const std::array<std::span<const MpsTensor>, 1U> references{
        std::span<const MpsTensor>(reference)};
    HostPlannedBackend host;
    GpuPlannedBackend gpu({resolve_cuda_devices({}).front()}, nullptr);
    dmrg_detail::Su2RootProjections on_host(host, references, current, c.algebra, irreps, false);
    dmrg_detail::Su2RootProjections on_gpu(gpu, references, current, c.algebra, irreps, false);
    for (std::size_t first = current.size() - 1U; first-- > 0U;) {
        const Su2PairCoupledBasis basis(TwoSiteTensor(current[first], current[first + 1U]));
        const auto want = on_host.vectors(first, current, basis).front();
        const auto got = on_gpu.vectors(first, current, basis).front();
        double scale = 0.0, difference = 0.0;
        for (std::size_t i = 0U; i < want.size(); ++i) {
            scale = std::max(scale, std::abs(want[i]));
            difference = std::max(difference, std::abs(got[i] - want[i]));
        }
        INFO("bond " << first);
        REQUIRE(difference <= 1.0e-12 * scale);
        if (first > 0U) {
            on_host.advanced(first, false, current);
            on_gpu.advanced(first, false, current);
        }
    }
}
#endif
