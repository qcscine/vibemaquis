#include "../../../reference/su2_pinned_reference.hpp"
#include "catch2/matchers/catch_matchers.hpp"
#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/symmetry/point_group.hpp"
#include "dmrg/tensor/mps.hpp"
#include "dmrg/tensor/reduced_tensor.hpp"
#include "dmrg/tensor/split_factorization.hpp"
#include "dmrg/tensor/su2_two_site_tiles.hpp"
#include "environment_factor_oracle.hpp"
#include "generic_contraction_oracle.hpp"
#include "linalg/dense_factorization.hpp"
#include "linalg/dense_matrix.hpp"
#include "linalg/host.hpp"
#include "linalg/shared_factorization.hpp"
#include "linalg/view.hpp"
#include "mpo.hpp"
#include "vibemaquis_dense_test_utils.hpp"
#ifndef VM_TEST_CUDA_UNAVAILABLE
#include "dmrg/backend/cuda/gpu_planned_backend.hpp"
#endif

#include "dense_contraction.hpp"
#include "dmrg/tensor/two_site.hpp"
#include "execution/communicator.hpp"
#include "two_site_tensor_ops.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <array>
#include <barrier>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

using Catch::Matchers::WithinAbs;

namespace {

using namespace vibemaquis;

bool same_index(const ReducedIndex& lhs, const ReducedIndex& rhs) {
    return lhs.size() == rhs.size() &&
           std::equal(lhs.sectors().begin(), lhs.sectors().end(), rhs.sectors().begin(),
                      [](const auto& a, const auto& b) {
                          return a.charge == b.charge && a.reduced_dimension == b.reduced_dimension;
                      });
}

bool mixed_close(double expected, double actual, double tolerance = 1.0e-12) {
    const double difference = std::abs(actual - expected);
    return difference <= tolerance ||
           difference <= tolerance * std::max(std::abs(expected), std::abs(actual));
}

double block_difference(const ReducedBlockMatrix& lhs, const ReducedBlockMatrix& rhs) {
    double result = 0.0;
    REQUIRE(lhs.size() == rhs.size());
    for (const auto& block : lhs.blocks()) {
        const auto* other = rhs.find_block(block.source, block.target);
        REQUIRE(other != nullptr);
        REQUIRE(block.values.rows() == other->rows());
        REQUIRE(block.values.cols() == other->cols());
        for (std::size_t p = 0; p < block.values.size(); ++p)
            result = std::max(result, std::abs(block.values.data()[p] - other->data()[p]));
    }
    return result;
}

void fill_probe(TwoSiteTensor& value, std::uint64_t seed) {
    double next = static_cast<double>(seed % 1009U) / 1009.0 - 0.5;
    for (auto& block : value.data().blocks())
        for (std::size_t element = 0U; element < block.values.size(); ++element) {
            block.values.data()[element] = next;
            next = next * -0.731 + 0.137;
        }
}

void require_same_tensor(const MpsTensor& lhs, const MpsTensor& rhs) {
    REQUIRE(same_index(lhs.physical_index(), rhs.physical_index()));
    REQUIRE(same_index(lhs.left_index(), rhs.left_index()));
    REQUIRE(same_index(lhs.right_index(), rhs.right_index()));
    REQUIRE(lhs.canonical_form() == rhs.canonical_form());
    REQUIRE(block_difference(lhs.data(), rhs.data()) == 0.0);
}

void require_scalar_merge(const MpsTensor& left, const MpsTensor& right,
                          const TwoSiteTensor& merged) {
    std::size_t compared = 0U;
    std::size_t total = 0U;
    for (const auto& block : merged.data().blocks())
        total += block.values.size();
    for (const auto& left_path : merged.left_product_basis().entries()) {
        const auto* physical_left = left.physical_index().find(left_path.left);
        const auto* left_sector = left.left_index().find(left_path.right);
        const auto* middle = left.right_index().find(left_path.result);
        const auto* output = merged.data().find_block(left_path.result, left_path.result);
        REQUIRE(physical_left != nullptr);
        REQUIRE(left_sector != nullptr);
        REQUIRE(middle != nullptr);
        REQUIRE(output != nullptr);
        for (const auto& right_path : merged.right_product_basis().entries()) {
            if (right_path.result != left_path.result)
                continue;
            const auto* physical_right = right.physical_index().find(right_path.left);
            const auto* right_sector = right.right_index().find(right_path.right);
            REQUIRE(physical_right != nullptr);
            REQUIRE(right_sector != nullptr);
            for (std::size_t p1 = 0U; p1 < physical_left->reduced_dimension; ++p1)
                for (std::size_t l = 0U; l < left_sector->reduced_dimension; ++l)
                    for (std::size_t p2 = 0U; p2 < physical_right->reduced_dimension; ++p2)
                        for (std::size_t r = 0U; r < right_sector->reduced_dimension; ++r) {
                            double expected = 0.0;
                            for (std::size_t m = 0U; m < middle->reduced_dimension; ++m)
                                expected += left.element(left_path.left, left_path.right,
                                                         left_path.result, p1, l, m) *
                                            right.element(right_path.left, right_path.result,
                                                          right_path.right, p2, m, r);
                            REQUIRE_THAT(
                                (*output)(
                                    left_path.offset + p1 * left_sector->reduced_dimension + l,
                                    right_path.offset + p2 * right_sector->reduced_dimension + r),
                                WithinAbs(expected, 2.0e-12));
                            ++compared;
                        }
        }
    }
    REQUIRE(compared == total);
}

std::vector<ReducedIndex> physical_indices(std::span<const vibemaquis::PG> irreps) {
    std::vector<ReducedIndex> result;
    for (const auto irrep : irreps)
        result.push_back(LocalAlgebra(irrep).physical_index());
    return result;
}

int local_digit(ReducedCharge charge, int two_m) {
    if (charge.particle_number == 0)
        return 0;
    if (charge.particle_number == 2)
        return 3;
    return two_m == 1 ? 1 : 2;
}

std::vector<double> expand_mps_target(std::span<const MpsTensor> sites, ReducedCharge target) {
    std::vector<double> result(vibemaquis_test::fock_dimension(sites.size()), 0.0);
    const ReducedCharge vacuum{0, 0, vibemaquis::PG{0}};
    std::vector<int> local(sites.size(), 0);
    std::function<void(std::size_t, ReducedCharge, std::size_t, int, double)> visit;
    visit = [&](std::size_t site, ReducedCharge left, std::size_t left_offset, int left_m,
                double amplitude) {
        if (site == sites.size()) {
            if (left == target && left_offset == 0U && left_m == target.spin_twice)
                result[vibemaquis_test::state_index(local)] += amplitude;
            return;
        }
        const auto& tensor = sites[site];
        for (const auto& physical : tensor.physical_index().sectors())
            for (int physical_m = -physical.charge.spin_twice;
                 physical_m <= physical.charge.spin_twice; physical_m += 2) {
                local[site] = local_digit(physical.charge, physical_m);
                for (const auto& right : tensor.right_index().sectors()) {
                    if (tensor.left_product_basis().find(physical.charge, left, right.charge) ==
                        nullptr)
                        continue;
                    const int right_m = left_m + physical_m;
                    const double cg = vibemaquis_test::clebsch_gordan(
                        left.spin_twice, left_m, physical.charge.spin_twice, physical_m,
                        right.charge.spin_twice, right_m);
                    if (cg == 0.0)
                        continue;
                    for (std::size_t p = 0; p < physical.reduced_dimension; ++p)
                        for (std::size_t r = 0; r < right.reduced_dimension; ++r) {
                            const double value = tensor.element(physical.charge, left, right.charge,
                                                                p, left_offset, r);
                            if (value != 0.0)
                                visit(site + 1U, right.charge, r, right_m, amplitude * value * cg);
                        }
                }
            }
    };
    visit(0U, vacuum, 0U, 0, 1.0);
    return result;
}

std::vector<double> expand_mps(std::span<const MpsTensor> sites) {
    return expand_mps_target(sites, sites.back().right_index().sectors().front().charge);
}

std::vector<MpsTensor> tiny_two_site_sites(std::uint64_t seed = 411U) {
    const std::vector<PG> irreps(3U, PG{0});
    return initialize_canonical_mps(physical_indices(irreps), ReducedCharge{0, 2, PG{0}}, 3U, 1U,
                                    seed);
}

} // namespace

TEST_CASE("vibemaquis two-site construction rejects absent paths and unequal middle bonds",
          "[vibemaquis][two-site][validation]") {
    const LocalAlgebra algebra(PG{0});
    ReducedIndex vacuum_index;
    vacuum_index.insert(ReducedCharge{}, 1U);
    ReducedIndex remote_index;
    remote_index.insert(ReducedCharge{0, 10, PG{0}}, 1U);
    const MpsTensor vacuum_site(algebra.physical_index(), vacuum_index, vacuum_index);
    const MpsTensor remote_site(algebra.physical_index(), remote_index, remote_index);
    REQUIRE_THROWS_WITH(
        TwoSiteTensor(vacuum_site, remote_site),
        Catch::Matchers::StartsWith("vibemaquis two-site tensor has no legal paths"));

    const auto sites = tiny_two_site_sites();
    const auto& left = sites[1U];
    const auto& right = sites[2U];
    ReducedIndex unequal_middle;
    for (const auto& sector : right.left_index().sectors())
        unequal_middle.insert(sector.charge, sector.reduced_dimension + 1U);
    const MpsTensor mismatched_right(right.physical_index(), unequal_middle, right.right_index());
    REQUIRE_THROWS_WITH(
        TwoSiteTensor(left, mismatched_right),
        Catch::Matchers::StartsWith("vibemaquis TwoSiteTensor middle bonds differ"));
}

TEST_CASE("vibemaquis SU2 two-site tiles exactly partition fused storage",
          "[vibemaquis][two-site][su2-tiles]") {
    static_assert(std::is_trivially_copyable_v<Su2TwoSiteTile>);
    const auto sites = tiny_two_site_sites(913U);
    const TwoSiteTensor pair(sites[1U], sites[2U]);
    const Su2TwoSiteTileCatalog catalog(pair);
    const Su2TwoSiteTileCatalog repeated(pair);
    const Su2TwoSiteTileCatalog cloned(pair.clone());
    const Su2TwoSiteTileCatalog zero(pair.zero_like());

    REQUIRE(std::equal(catalog.tiles().begin(), catalog.tiles().end(), repeated.tiles().begin(),
                       repeated.tiles().end()));
    REQUIRE(std::equal(catalog.tiles().begin(), catalog.tiles().end(), cloned.tiles().begin(),
                       cloned.tiles().end()));
    REQUIRE(std::equal(catalog.tiles().begin(), catalog.tiles().end(), zero.tiles().begin(),
                       zero.tiles().end()));

    const auto blocks = pair.data().blocks();
    std::vector<std::vector<std::size_t>> coverage;
    std::size_t scalar_count = 0U;
    for (const auto& block : blocks) {
        scalar_count += block.values.size();
        coverage.emplace_back(block.values.size(), 0U);
    }
    for (const auto& tile : catalog.tiles()) {
        REQUIRE(tile.block_ordinal < blocks.size());
        const auto& block = blocks[tile.block_ordinal].values;
        REQUIRE(tile.row_offset + tile.rows <= block.rows());
        REQUIRE(tile.column_offset + tile.columns <= block.cols());
        REQUIRE(pair.left_product_basis().find(tile.key.physical_left, tile.key.left_bond,
                                               tile.key.sequential_middle) != nullptr);
        REQUIRE(pair.right_product_basis().find(tile.key.physical_right, tile.key.right_bond,
                                                tile.key.sequential_middle) != nullptr);
        for (std::size_t column = 0U; column < tile.columns; ++column)
            for (std::size_t row = 0U; row < tile.rows; ++row)
                ++coverage[tile.block_ordinal]
                          [tile.row_offset + row + (tile.column_offset + column) * block.ld()];
    }
    for (const auto& block : coverage)
        REQUIRE(
            std::all_of(block.begin(), block.end(), [](const auto count) { return count == 1U; }));
    REQUIRE(catalog.scalar_size() == scalar_count);
}

TEST_CASE("vibemaquis two-site split absorbs S directionally and remerges",
          "[vibemaquis][two-site][svd]") {
    const std::vector<vibemaquis::PG> irreps(4U, vibemaquis::PG{0});
    auto sites = initialize_canonical_mps(physical_indices(irreps),
                                          ReducedCharge{2, 4, vibemaquis::PG{0}}, 4U, 1U, 7721U);
    TwoSiteTensor original(sites[1], sites[2]);
    REQUIRE(original.data().size() > 1U);
    vm::execution::TaskExecutor executor(4U);
    for (const auto direction : {SplitDirection::left_to_right, SplitDirection::right_to_left}) {
        auto split = direction == SplitDirection::left_to_right
                         ? original.split_l2r({.maximum = 1000U, .discarded_weight_cutoff = 0.0})
                         : original.split_r2l({.maximum = 1000U, .discarded_weight_cutoff = 0.0});
        const auto parallel =
            direction == SplitDirection::left_to_right
                ? original.split_l2r({.maximum = 1000U, .discarded_weight_cutoff = 0.0},
                                     {.executor = &executor})
                : original.split_r2l({.maximum = 1000U, .discarded_weight_cutoff = 0.0},
                                     {.executor = &executor});
        require_same_tensor(split.left, parallel.left);
        require_same_tensor(split.right, parallel.right);
        REQUIRE(split.truncation.bond_dimension == parallel.truncation.bond_dimension);
        REQUIRE(split.truncation.discarded_weight == parallel.truncation.discarded_weight);
        REQUIRE(split.truncation.discarded_fraction == parallel.truncation.discarded_fraction);
        REQUIRE(split.truncation.smallest_retained == parallel.truncation.smallest_retained);
        REQUIRE(split.truncation.retained_multiplets == parallel.truncation.retained_multiplets);
        REQUIRE(split.direction == parallel.direction);
        REQUIRE(split.direction == direction);
        REQUIRE_THAT(split.truncation.discarded_weight, WithinAbs(0.0, 1.0e-20));
        REQUIRE_THAT(split.truncation.discarded_fraction, WithinAbs(0.0, 1.0e-20));
        if (direction == SplitDirection::left_to_right) {
            REQUIRE(split.left.canonical_form() == CanonicalForm::left);
            REQUIRE(split.left.left_isometry_error() <= 2.0e-12);
        } else {
            REQUIRE(split.right.canonical_form() == CanonicalForm::right);
            REQUIRE(split.right.right_isometry_error() <= 2.0e-12);
        }
        TwoSiteTensor merged(split.left, split.right);
        REQUIRE(block_difference(original.data(), merged.data()) <= 4.0e-12);

        const auto reference = expand_mps(sites);
        if (direction == SplitDirection::left_to_right) {
            auto next = sites[3].clone();
            propagate_outward_l2r(split, next);
            REQUIRE(split.right.canonical_form() == CanonicalForm::left);
            REQUIRE(split.right.left_isometry_error() <= 3.0e-12);
            std::vector<MpsTensor> propagated;
            propagated.push_back(sites[0].clone());
            propagated.push_back(std::move(split.left));
            propagated.push_back(std::move(split.right));
            propagated.push_back(std::move(next));
            const auto actual = expand_mps(propagated);
            for (std::size_t i = 0; i < actual.size(); ++i)
                REQUIRE_THAT(actual[i], WithinAbs(reference[i], 8.0e-12));
        } else {
            auto previous = sites[0].clone();
            propagate_outward_r2l(split, previous);
            REQUIRE(split.left.canonical_form() == CanonicalForm::right);
            REQUIRE(split.left.right_isometry_error() <= 3.0e-12);
            std::vector<MpsTensor> propagated;
            propagated.push_back(std::move(previous));
            propagated.push_back(std::move(split.left));
            propagated.push_back(std::move(split.right));
            propagated.push_back(sites[3].clone());
            const auto actual = expand_mps(propagated);
            for (std::size_t i = 0; i < actual.size(); ++i)
                REQUIRE_THAT(actual[i], WithinAbs(reference[i], 8.0e-12));
        }
    }
}

TEST_CASE("vibemaquis two-site split routes accepted blocks to an SVD provider",
          "[vibemaquis][two-site][svd]") {
    // Host providers taking every other block reproduce the plain split exactly, alone or
    // as two devices sharing the accepted blocks.
    class AlternateBlocks final : public DenseFactorizationProvider {
    public:
        [[nodiscard]] bool accepts(std::size_t, std::size_t) const override {
            return (offered_++ % 2U) == 0U;
        }
        [[nodiscard]] DenseSvd svd(const DenseMatrix<double>& input) const override {
            ++decomposed_;
            return dense_svd(input);
        }
        [[nodiscard]] DenseQr qr(DenseMatrix<double> input) const override {
            return dense_qr(std::move(input));
        }
        mutable std::size_t offered_ = 0U, decomposed_ = 0U;
    };
    const std::vector<vibemaquis::PG> irreps(4U, vibemaquis::PG{0});
    auto sites = initialize_canonical_mps(physical_indices(irreps),
                                          ReducedCharge{2, 4, vibemaquis::PG{0}}, 4U, 1U, 7721U);
    TwoSiteTensor original(sites[1], sites[2]);
    REQUIRE(original.data().size() > 1U);
    vm::execution::TaskExecutor executor(4U);
    for (const auto& [direction, devices] :
         {std::pair{SplitDirection::left_to_right, std::size_t{1}},
          std::pair{SplitDirection::right_to_left, std::size_t{1}},
          std::pair{SplitDirection::left_to_right, std::size_t{2}},
          std::pair{SplitDirection::right_to_left, std::size_t{2}}}) {
        CAPTURE(devices);
        std::array<AlternateBlocks, 2U> provider_storage;
        const std::array<const DenseFactorizationProvider*, 2U> all_providers{&provider_storage[0],
                                                                              &provider_storage[1]};
        const std::span<const DenseFactorizationProvider* const> providers(all_providers.data(),
                                                                           devices);
        const auto plain =
            direction == SplitDirection::left_to_right
                ? original.split_l2r({.maximum = 1000U, .discarded_weight_cutoff = 0.0})
                : original.split_r2l({.maximum = 1000U, .discarded_weight_cutoff = 0.0});
        const auto routed =
            direction == SplitDirection::left_to_right
                ? original.split_l2r({.maximum = 1000U, .discarded_weight_cutoff = 0.0},
                                     {.executor = &executor, .factorizations = providers})
                : original.split_r2l({.maximum = 1000U, .discarded_weight_cutoff = 0.0},
                                     {.executor = &executor, .factorizations = providers});
        // The first provider decides acceptance for all of them.
        REQUIRE(provider_storage[0].offered_ == original.data().size());
        REQUIRE(provider_storage[0].decomposed_ + provider_storage[1].decomposed_ ==
                (original.data().size() + 1U) / 2U);
        if (devices == 2U && original.data().size() > 2U)
            REQUIRE(provider_storage[1].decomposed_ > 0U);
        require_same_tensor(plain.left, routed.left);
        require_same_tensor(plain.right, routed.right);
        REQUIRE(plain.truncation.retained_multiplets == routed.truncation.retained_multiplets);
        // Propagation across lanes and through the provider equals the plain path.
        auto serial_split =
            direction == SplitDirection::left_to_right
                ? original.split_l2r({.maximum = 1000U, .discarded_weight_cutoff = 0.0})
                : original.split_r2l({.maximum = 1000U, .discarded_weight_cutoff = 0.0});
        auto lane_split =
            direction == SplitDirection::left_to_right
                ? original.split_l2r({.maximum = 1000U, .discarded_weight_cutoff = 0.0})
                : original.split_r2l({.maximum = 1000U, .discarded_weight_cutoff = 0.0});
        auto serial_neighbour =
            (direction == SplitDirection::left_to_right ? sites[3] : sites[0]).clone();
        auto lane_neighbour = serial_neighbour.clone();
        if (direction == SplitDirection::left_to_right) {
            propagate_outward_l2r(serial_split, serial_neighbour);
            propagate_outward_l2r(lane_split, lane_neighbour, &executor, providers);
        } else {
            propagate_outward_r2l(serial_split, serial_neighbour);
            propagate_outward_r2l(lane_split, lane_neighbour, &executor, providers);
        }
        require_same_tensor(serial_split.left, lane_split.left);
        require_same_tensor(serial_split.right, lane_split.right);
        require_same_tensor(serial_neighbour, lane_neighbour);
    }
}

TEST_CASE("split assignment interleaves ranks and GPUs before streams", "[two-site][svd]") {
    struct Provider final : DenseFactorizationProvider {
        bool accepts(std::size_t rows, std::size_t cols) const override {
            return device_factorization_accepts(rows, cols);
        }
        DenseSvd svd(const DenseMatrix<double>&) const override { return {}; }
        DenseQr qr(DenseMatrix<double>) const override { return {}; }
    } provider;
    for (const auto& [ranks, gpus] : {std::pair{1U, 1U}, {1U, 4U}, {4U, 1U}, {2U, 2U}, {3U, 2U}}) {
        CAPTURE(ranks, gpus);
        const std::vector<const DenseFactorizationProvider*> providers(
            gpus * device_factorizations_per_gpu, &provider);
        std::vector<std::size_t> blocks(3U * ranks * providers.size() + 12U), host_lanes(ranks);
        std::iota(blocks.begin(), blocks.end(), std::size_t{0U});
        for (std::size_t rank = 0U; rank < ranks; ++rank)
            host_lanes[rank] = 1U + rank % 2U;
        // Tied costs exercise stable block order as well as stable provider ties.
        const auto shape = [](std::size_t b) {
            const auto n = b < 12U ? 1U + b / 2U : 256U + b / 2U;
            return std::pair{n, n + 1U};
        };
        const auto schedule =
            detail::schedule_split_factorizations(blocks, providers, host_lanes, shape);
        std::vector<std::pair<std::size_t, std::size_t>> actual(blocks.size());
        std::vector<unsigned> calls(blocks.size());
        for (std::size_t rank = 0U; rank < ranks; ++rank) {
            const auto replay =
                detail::schedule_split_factorizations(blocks, providers, host_lanes, shape);
            CHECK(schedule[rank].device == replay[rank].device);
            CHECK(schedule[rank].host == replay[rank].host);
            vm::execution::TaskExecutor executor(host_lanes[rank]);
            (void)factorize_shared(schedule[rank], providers, &executor, shape,
                                   [&](std::size_t b, const DenseFactorizationProvider* on) {
                                       ++calls[b];
                                       if (on == nullptr)
                                           actual[b] = {rank, providers.size()};
                                   });
            for (std::size_t p = 0U; p < providers.size(); ++p)
                for (const auto b : schedule[rank].device[p])
                    actual[b] = {rank, p};
        }
        CHECK(std::ranges::all_of(calls, [](unsigned n) { return n == 1U; }));
        std::vector<std::size_t> order(blocks.begin() + 12, blocks.end());
        std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return shape(a).first > shape(b).first;
        });
        for (std::size_t i = 0U; i < ranks * gpus; ++i)
            CHECK(actual[order[i]] == std::pair<std::size_t, std::size_t>{i % ranks, i / ranks});
        const std::array<std::size_t, 12U> host_costs{2U,  2U,  12U,  12U,  36U,  36U,
                                                      80U, 80U, 150U, 150U, 252U, 252U};
        const auto lanes = vm::execution::lane_schedule(
            host_costs, std::accumulate(host_lanes.begin(), host_lanes.end(), std::size_t{0U}));
        std::size_t lane = 0U;
        for (std::size_t l = 0U; l < 2U; ++l)
            for (std::size_t rank = 0U; rank < ranks; ++rank)
                if (l < host_lanes[rank]) {
                    for (const auto b : lanes[lane++])
                        CHECK(actual[b].first == rank);
                }
        if (ranks == 1U) {
            const auto local = schedule_factorizations(blocks, providers, shape);
            CHECK(schedule[0].device == local.device);
            CHECK(schedule[0].host == local.host);
        }
    }
}

TEST_CASE("vibemaquis distributed two-site split shares owned factors",
          "[vibemaquis][two-site][svd][mpi]") {
    // Providers deliberately round one bit differently from the host; every rank uses each
    // owner's factors. Mismatched inputs and failures on either owner fail together.
    class Ranks final : public vm::execution::Communicator {
    public:
        Ranks(std::size_t rank, std::barrier<>& sync, std::array<std::vector<std::byte>, 2U>& slots)
            : rank_(rank), sync_(sync), slots_(slots) {}
        [[nodiscard]] std::size_t rank() const noexcept override { return rank_; }
        [[nodiscard]] std::size_t size() const noexcept override { return 2U; }
        [[nodiscard]] std::size_t node_size() const noexcept override { return 2U; }
        [[nodiscard]] std::size_t node_rank() const noexcept override { return rank_; }
        [[nodiscard]] std::size_t node_root() const noexcept override { return 0U; }
        void sum(std::span<double>) override { throw std::logic_error("unused"); }
        void max(std::span<std::uint64_t> values) override {
            const auto mine = std::as_bytes(values);
            slots_[rank_].assign(mine.begin(), mine.end());
            barrier();
            std::vector<std::uint64_t> other(values.size());
            std::memcpy(other.data(), slots_[1U - rank_].data(), mine.size());
            for (std::size_t i = 0; i < values.size(); ++i)
                values[i] = std::max(values[i], other[i]);
            barrier();
        }
        void gather(std::span<const std::byte> mine, std::span<std::byte> all) override {
            slots_[rank_].assign(mine.begin(), mine.end());
            barrier();
            std::copy(slots_[0].begin(), slots_[0].end(), all.begin());
            std::copy(slots_[1].begin(), slots_[1].end(), all.begin() + std::ssize(mine));
            barrier();
        }
        void broadcast(std::span<std::byte> bytes, std::size_t root) override {
            if (rank_ == root)
                slots_[0].assign(bytes.begin(), bytes.end());
            barrier();
            if (rank_ != root)
                std::copy(slots_[0].begin(), slots_[0].end(), bytes.begin());
            barrier();
        }
        void barrier() override { sync_.arrive_and_wait(); }

    private:
        std::size_t rank_;
        std::barrier<>& sync_;
        std::array<std::vector<std::byte>, 2U>& slots_;
    };
    class OneBitOff final : public DenseFactorizationProvider {
    public:
        [[nodiscard]] bool accepts(std::size_t, std::size_t) const override { return true; }
        [[nodiscard]] DenseSvd svd(const DenseMatrix<double>& input) const override {
            auto result = dense_svd(input);
            result.singular.front() = std::nextafter(result.singular.front(), 0.0);
            return result;
        }
        [[nodiscard]] DenseQr qr(DenseMatrix<double> input) const override {
            return dense_qr(std::move(input));
        }
    };
    const std::vector<vibemaquis::PG> irreps(4U, vibemaquis::PG{0});
    auto sites = initialize_canonical_mps(physical_indices(irreps),
                                          ReducedCharge{2, 4, vibemaquis::PG{0}}, 4U, 1U, 7721U);
    const TwoSiteTensor original(sites[1], sites[2]);
    const TruncationLimits limits{.maximum = 1000U, .discarded_weight_cutoff = 0.0};
    class Fails final : public DenseFactorizationProvider {
    public:
        [[nodiscard]] bool accepts(std::size_t, std::size_t) const override { return true; }
        [[nodiscard]] DenseSvd svd(const DenseMatrix<double>&) const override {
            throw std::runtime_error("device SVD failed");
        }
        [[nodiscard]] DenseQr qr(DenseMatrix<double> input) const override {
            return dense_qr(std::move(input));
        }
    };
    const OneBitOff off;
    const std::array<const DenseFactorizationProvider*, 1U> providers{&off};
    const auto split_on_two = [&](const TwoSiteTensor& second,
                                  std::span<const DenseFactorizationProvider* const> first = {},
                                  std::span<const DenseFactorizationProvider* const> last = {}) {
        std::barrier<> sync(2);
        std::array<std::vector<std::byte>, 2U> slots;
        Ranks first_rank(0U, sync, slots), second_rank(1U, sync, slots);
        std::optional<TwoSiteSplitResult> other;
        std::exception_ptr other_failure;
        std::thread thread([&] {
            try {
                other.emplace(
                    second.split_l2r(limits, {.factorizations = last.empty() ? providers : last,
                                              .ranks = &second_rank}));
            } catch (...) {
                other_failure = std::current_exception();
            }
        });
        std::optional<TwoSiteSplitResult> mine;
        std::exception_ptr failure;
        try {
            mine.emplace(
                original.split_l2r(limits, {.factorizations = first.empty() ? providers : first,
                                            .ranks = &first_rank}));
        } catch (...) {
            failure = std::current_exception();
        }
        thread.join();
        return std::tuple{std::move(mine), failure, std::move(other), other_failure};
    };
    SECTION("both owners share their factors") {
        const auto plain = original.split_l2r(limits);
        const auto alone = original.split_l2r(limits, {.factorizations = providers});
        REQUIRE(block_difference(plain.right.data(), alone.right.data()) != 0.0);
        auto [mine, failure, other, other_failure] = split_on_two(original);
        REQUIRE(!failure);
        REQUIRE(!other_failure);
        for (const auto* split : {&*mine, &*other}) {
            require_same_tensor(alone.left, split->left);
            require_same_tensor(alone.right, split->right);
            REQUIRE(alone.truncation.retained_multiplets == split->truncation.retained_multiplets);
        }
    }
    SECTION("a factorization failure on rank 0 stops rank 1 too") {
        const Fails fails;
        const std::array<const DenseFactorizationProvider*, 1U> failing{&fails};
        auto [mine, failure, other, other_failure] = split_on_two(original, failing);
        REQUIRE(failure);
        REQUIRE_THROWS_WITH(std::rethrow_exception(failure),
                            Catch::Matchers::ContainsSubstring("device SVD failed"));
        REQUIRE(other_failure);
        REQUIRE_THROWS_WITH(std::rethrow_exception(other_failure),
                            Catch::Matchers::ContainsSubstring("failed on another rank"));
    }
    SECTION("a factorization failure on rank 1 stops rank 0 too") {
        const Fails fails;
        const std::array<const DenseFactorizationProvider*, 1U> failing{&fails};
        auto [mine, failure, other, other_failure] = split_on_two(original, {}, failing);
        REQUIRE(failure);
        REQUIRE_THROWS_WITH(std::rethrow_exception(failure),
                            Catch::Matchers::ContainsSubstring("failed on another rank"));
        REQUIRE(other_failure);
        REQUIRE_THROWS_WITH(std::rethrow_exception(other_failure),
                            Catch::Matchers::ContainsSubstring("device SVD failed"));
    }
    SECTION("different blocks fail on both ranks") {
        auto changed = original.clone();
        changed.data().blocks().back().values.data()[0] += 1.0e-3;
        auto [mine, failure, other, other_failure] = split_on_two(changed);
        for (const auto& error : {failure, other_failure}) {
            REQUIRE(error);
            REQUIRE_THROWS_WITH(std::rethrow_exception(error),
                                Catch::Matchers::ContainsSubstring(
                                    "distributed ranks hold different split inputs: block"));
        }
    }
}

#ifndef VM_TEST_CUDA_UNAVAILABLE
TEST_CASE("vibemaquis device split SVD matches the host SVD", "[vibemaquis][svd][cuda]") {
    GpuPlannedBackend engine({0U}, nullptr);
    const auto providers = engine.factorization_providers();
    if (providers.empty())
        SKIP("this CUDA platform has no device SVD provider");
    // Several providers on the device; each factorizes on its own.
    REQUIRE(providers.size() >= 2U);
    const auto* provider = providers.back();
    REQUIRE_FALSE(provider->accepts(255U, 4000U));
    std::mt19937_64 generator(20260930U);
    std::normal_distribution<double> normal;
    struct Shape {
        std::size_t rows, cols, rank;
    };
    // Tall, wide, square, and rank-deficient blocks (rank 0 means full rank).
    for (const auto shape : {Shape{300U, 300U, 0U}, Shape{640U, 280U, 0U}, Shape{280U, 640U, 0U},
                             Shape{420U, 300U, 12U}}) {
        CAPTURE(shape.rows, shape.cols, shape.rank);
        REQUIRE(provider->accepts(shape.rows, shape.cols));
        DenseMatrix<double> input(shape.rows, shape.cols);
        if (shape.rank == 0U) {
            for (std::size_t i = 0U; i < input.size(); ++i)
                input.data()[i] = normal(generator);
        } else {
            for (std::size_t term = 0U; term < shape.rank; ++term) {
                std::vector<double> left(shape.rows), right(shape.cols);
                for (auto& value : left)
                    value = normal(generator);
                for (auto& value : right)
                    value = normal(generator);
                for (std::size_t c = 0U; c < shape.cols; ++c)
                    for (std::size_t r = 0U; r < shape.rows; ++r)
                        input(r, c) += left[r] * right[c];
            }
        }
        const auto host = dense_svd(input);
        const auto device = provider->svd(input);
        const auto rank = std::min(shape.rows, shape.cols);
        REQUIRE(device.singular.size() == rank);
        REQUIRE(device.u.rows() == shape.rows);
        REQUIRE(device.u.cols() == rank);
        REQUIRE(device.vt.rows() == rank);
        REQUIRE(device.vt.cols() == shape.cols);
        const double scale = host.singular.front();
        for (std::size_t k = 0U; k < rank; ++k) {
            REQUIRE_THAT(device.singular[k], WithinAbs(host.singular[k], 1.0e-12 * scale));
            if (k > 0U)
                REQUIRE(device.singular[k] <= device.singular[k - 1U]);
        }
        // Factors reproduce the block and, where singular values are separated,
        // match the host vectors under the shared sign convention.
        double reconstruction = 0.0;
        for (std::size_t c = 0U; c < shape.cols; ++c)
            for (std::size_t r = 0U; r < shape.rows; ++r) {
                double value = 0.0;
                for (std::size_t k = 0U; k < rank; ++k)
                    value += device.u(r, k) * device.singular[k] * device.vt(k, c);
                reconstruction = std::max(reconstruction, std::abs(value - input(r, c)));
            }
        REQUIRE(reconstruction <= 1.0e-12 * scale);
        const std::size_t separated = shape.rank == 0U ? rank : shape.rank;
        for (std::size_t k = 0U; k < separated; ++k) {
            const double gap =
                std::min(k == 0U ? scale : host.singular[k - 1U] - host.singular[k],
                         k + 1U < rank ? host.singular[k] - host.singular[k + 1U] : scale);
            if (gap < 1.0e-6 * scale)
                continue;
            for (std::size_t r = 0U; r < shape.rows; ++r)
                REQUIRE_THAT(device.u(r, k), WithinAbs(host.u(r, k), 1.0e-8));
            for (std::size_t c = 0U; c < shape.cols; ++c)
                REQUIRE_THAT(device.vt(k, c), WithinAbs(host.vt(k, c), 1.0e-8));
        }
        // Householder QR on the device equals the host factorization.
        const auto host_qr = dense_qr(dense_transpose_copy(dense_transpose_copy(input)));
        const auto device_qr = provider->qr(dense_transpose_copy(dense_transpose_copy(input)));
        REQUIRE(device_qr.q.rows() == shape.rows);
        REQUIRE(device_qr.q.cols() == rank);
        REQUIRE(device_qr.r.rows() == rank);
        REQUIRE(device_qr.r.cols() == shape.cols);
        const double norm = std::abs(host_qr.r(0U, 0U));
        for (std::size_t c = 0U; c < shape.cols; ++c)
            for (std::size_t k = 0U; k < rank; ++k)
                REQUIRE_THAT(device_qr.r(k, c), WithinAbs(host_qr.r(k, c), 1.0e-11 * norm));
        // Past a deficient rank Q spans a null space, where any orthonormal basis is valid.
        for (std::size_t k = 0U; k < separated; ++k)
            for (std::size_t r = 0U; r < shape.rows; ++r)
                REQUIRE_THAT(device_qr.q(r, k), WithinAbs(host_qr.q(r, k), 1.0e-10));
        double orthogonality = 0.0, residual = 0.0;
        for (std::size_t a = 0U; a < rank; ++a)
            for (std::size_t b = 0U; b < rank; ++b) {
                double value = 0.0;
                for (std::size_t r = 0U; r < shape.rows; ++r)
                    value += device_qr.q(r, a) * device_qr.q(r, b);
                orthogonality = std::max(orthogonality, std::abs(value - (a == b ? 1.0 : 0.0)));
            }
        for (std::size_t c = 0U; c < shape.cols; ++c)
            for (std::size_t r = 0U; r < shape.rows; ++r) {
                double value = 0.0;
                for (std::size_t k = 0U; k < rank; ++k)
                    value += device_qr.q(r, k) * device_qr.r(k, c);
                residual = std::max(residual, std::abs(value - input(r, c)));
            }
        REQUIRE(orthogonality <= 1.0e-12);
        REQUIRE(residual <= 1.0e-12 * norm);
    }
}

TEST_CASE("vibemaquis concurrent device factorizations match the host", "[vibemaquis][svd][cuda]") {
    GpuPlannedBackend engine({0U}, nullptr);
    const auto providers = engine.factorization_providers();
    if (providers.empty())
        SKIP("this CUDA platform has no device SVD provider");
    // More blocks than providers, of several shapes, shared among every provider at once.
    std::mt19937_64 generator(20261002U);
    std::normal_distribution<double> normal;
    std::vector<DenseMatrix<double>> blocks;
    for (std::size_t index = 0U; index < 3U * providers.size(); ++index) {
        DenseMatrix<double> block(300U + 40U * (index % 4U), 280U + 30U * (index % 3U));
        for (std::size_t i = 0U; i < block.size(); ++i)
            block.data()[i] = normal(generator);
        blocks.push_back(std::move(block));
    }
    std::vector<std::size_t> items(blocks.size());
    std::iota(items.begin(), items.end(), std::size_t{0});
    std::vector<DenseSvd> svds(blocks.size());
    std::vector<DenseQr> qrs(blocks.size());
    vm::execution::TaskExecutor executor(2U);
    std::vector<std::pair<std::size_t, std::size_t>> shapes;
    shapes.reserve(blocks.size());
    for (const auto& block : blocks)
        shapes.emplace_back(block.rows(), block.cols());
    const auto shape = [&](std::size_t item) { return shapes[item]; };
    (void)factorize_shared(items, providers, &executor, shape,
                           [&](std::size_t item, const DenseFactorizationProvider* provider) {
                               REQUIRE(provider != nullptr);
                               svds[item] = provider->svd(blocks[item]);
                           });
    (void)factorize_shared(items, providers, &executor, shape,
                           [&](std::size_t item, const DenseFactorizationProvider* provider) {
                               REQUIRE(provider != nullptr);
                               qrs[item] = provider->qr(
                                   dense_transpose_copy(dense_transpose_copy(blocks[item])));
                           });
    for (std::size_t item = 0U; item < blocks.size(); ++item) {
        CAPTURE(item);
        const auto host = dense_svd(blocks[item]);
        const double scale = host.singular.front();
        REQUIRE(svds[item].singular.size() == host.singular.size());
        for (std::size_t k = 0U; k < host.singular.size(); ++k)
            REQUIRE_THAT(svds[item].singular[k], WithinAbs(host.singular[k], 1.0e-12 * scale));
        const auto host_qr = dense_qr(dense_transpose_copy(dense_transpose_copy(blocks[item])));
        const double norm = std::abs(host_qr.r(0U, 0U));
        for (std::size_t c = 0U; c < host_qr.r.cols(); ++c)
            for (std::size_t k = 0U; k < host_qr.r.rows(); ++k)
                REQUIRE_THAT(qrs[item].r(k, c), WithinAbs(host_qr.r(k, c), 1.0e-11 * norm));
    }
}

TEST_CASE("vibemaquis device state-averaged split matches the host split",
          "[vibemaquis][svd][cuda][state_avg]") {
    GpuPlannedBackend engine({0U}, nullptr);
    const auto providers = engine.factorization_providers();
    if (providers.empty())
        SKIP("this CUDA platform has no device SVD provider");
    // One vacuum block of 300 x 300: the two weighted roots side by side (or stacked) make a
    // block the device accepts, truncated well inside its rank.
    const auto physical = LocalAlgebra(PG{}).physical_index();
    ReducedIndex bond, middle;
    bond.insert(ReducedCharge{}, 300U);
    middle.insert(ReducedCharge{}, 1U);
    const TwoSiteTensor layout(MpsTensor(physical, bond, middle),
                               MpsTensor(physical, middle, bond));
    std::mt19937_64 generator(20261005U);
    std::normal_distribution<double> normal;
    std::vector<TwoSiteTensor> roots;
    const TwoSiteTensorOps ops;
    for (std::size_t root = 0U; root < 2U; ++root) {
        auto tensor = layout.zero_like();
        for (auto& block : tensor.data().blocks())
            for (std::size_t index = 0U; index < block.values.size(); ++index)
                block.values.data()[index] = normal(generator);
        for (const auto& previous : roots)
            ops.axpy(-ops.dot(previous, tensor), previous, tensor);
        ops.scale(1.0 / std::sqrt(ops.dot(tensor, tensor)), tensor);
        roots.push_back(std::move(tensor));
    }
    const std::array<double, 2U> weights{0.7, 0.3};
    for (const auto direction : {SplitDirection::left_to_right, SplitDirection::right_to_left}) {
        const auto host = TwoSiteTensor::split_state_avg(
            roots, weights, direction, {.maximum = 120U, .discarded_weight_cutoff = 0.0}, 1.0e-12);
        const auto device = TwoSiteTensor::split_state_avg(
            roots, weights, direction, {.maximum = 120U, .discarded_weight_cutoff = 0.0}, 1.0e-12,
            {.factorizations = providers});
        REQUIRE(device.timing.device_svd_seconds > 0.0);
        REQUIRE(host.timing.device_svd_seconds == 0.0);
        const auto& expected = host.shared_truncation.retained_multiplets;
        const auto& actual = device.shared_truncation.retained_multiplets;
        REQUIRE(actual.size() == 120U);
        REQUIRE(actual.size() == expected.size());
        for (std::size_t kept = 0U; kept < expected.size(); ++kept) {
            REQUIRE(actual[kept].charge == expected[kept].charge);
            REQUIRE(actual[kept].source_ordinal == expected[kept].source_ordinal);
            REQUIRE_THAT(actual[kept].singular_value,
                         WithinAbs(expected[kept].singular_value, 1.0e-12));
        }
        for (std::size_t root = 0U; root < roots.size(); ++root) {
            CAPTURE(root);
            REQUIRE_THAT(device.discarded_weights[root],
                         WithinAbs(host.discarded_weights[root], 1.0e-11));
            // The shared isometry and each centre agree under the canonical signs.
            REQUIRE(block_difference(device.left[root].data(), host.left[root].data()) <= 1.0e-9);
            REQUIRE(block_difference(device.right[root].data(), host.right[root].data()) <= 1.0e-9);
        }
    }
}
#endif

TEST_CASE("vibemaquis two-site truncation bounds cumulative discarded weight",
          "[vibemaquis][two-site][svd][truncation]") {
    const std::vector<PG> irreps(4U, PG{0});
    auto sites = initialize_canonical_mps(physical_indices(irreps), ReducedCharge{2, 4, PG{0}}, 8U,
                                          1U, 9147U);
    TwoSiteTensor tensor(sites[1], sites[2]);
    fill_probe(tensor, 773U);
    auto tiny = tensor.clone();
    for (auto& block : tiny.data().blocks())
        for (std::size_t index = 0U; index < block.values.size(); ++index)
            block.values.data()[index] *= 1.0e-200;

    for (const auto direction : {SplitDirection::left_to_right, SplitDirection::right_to_left}) {
        const auto full =
            direction == SplitDirection::left_to_right
                ? tensor.split_l2r({.maximum = 1000U, .discarded_weight_cutoff = 0.0})
                : tensor.split_r2l({.maximum = 1000U, .discarded_weight_cutoff = 0.0});
        REQUIRE(full.truncation.bond_dimension >= 3U);
        const std::size_t retained = 2U;
        double total_weight = 0.0;
        double discarded_weight = 0.0;
        for (std::size_t index = 0U; index < full.truncation.retained_multiplets.size(); ++index) {
            const double value = full.truncation.retained_multiplets[index].singular_value;
            total_weight = std::fma(value, value, total_weight);
            if (index >= retained)
                discarded_weight = std::fma(value, value, discarded_weight);
        }
        const double boundary_value =
            full.truncation.retained_multiplets[retained - 1U].singular_value;
        const double cutoff =
            (discarded_weight + 0.5 * boundary_value * boundary_value) / total_weight;

        const auto adaptive =
            direction == SplitDirection::left_to_right
                ? tensor.split_l2r({.maximum = 1000U, .discarded_weight_cutoff = cutoff})
                : tensor.split_r2l({.maximum = 1000U, .discarded_weight_cutoff = cutoff});
        REQUIRE(adaptive.truncation.bond_dimension == retained);
        REQUIRE(adaptive.truncation.discarded_fraction <= cutoff);

        const auto tiny_adaptive =
            direction == SplitDirection::left_to_right
                ? tiny.split_l2r({.maximum = 1000U, .discarded_weight_cutoff = cutoff})
                : tiny.split_r2l({.maximum = 1000U, .discarded_weight_cutoff = cutoff});
        REQUIRE(tiny_adaptive.truncation.bond_dimension == retained);
        REQUIRE_THAT(tiny_adaptive.truncation.discarded_fraction,
                     WithinAbs(adaptive.truncation.discarded_fraction, 1.0e-13));

        const auto capped =
            direction == SplitDirection::left_to_right
                ? tensor.split_l2r({.maximum = retained - 1U, .discarded_weight_cutoff = cutoff})
                : tensor.split_r2l({.maximum = retained - 1U, .discarded_weight_cutoff = cutoff});
        REQUIRE(capped.truncation.bond_dimension == retained - 1U);
        REQUIRE(capped.truncation.discarded_fraction > cutoff);
        REQUIRE(capped.truncation.maximum_limited);
        REQUIRE_FALSE(adaptive.truncation.maximum_limited);
    }
}

TEST_CASE("vibemaquis SU2 discarded fraction is the physical weight the truncation removes",
          "[vibemaquis][two-site][svd][truncation][su2]") {
    // Four orbitals, the two-site centre between orthonormal outer sites: the split's singular
    // values are the Schmidt values of the cut after orbital 2, whose multiplets include
    // triplets. Each truncated state is the projection of the full one, so the physically
    // discarded weight is 1 - |psi_truncated|^2 / |psi|^2 in the determinant space (its M = S
    // component); the reported fraction must equal it, so that a multiplet's reduced weight
    // sigma^2 is its whole physical weight, (2S+1) components included, for any target spin.
    const auto target = GENERATE(ReducedCharge{.spin_twice = 0, .particle_number = 4},
                                 ReducedCharge{.spin_twice = 1, .particle_number = 3},
                                 ReducedCharge{.spin_twice = 2, .particle_number = 4});
    CAPTURE(target.spin_twice, target.particle_number);
    const std::vector<PG> irreps(4U, PG{0});
    auto sites = initialize_canonical_mps(physical_indices(irreps), target, 16U, 1U, 4711U);
    TwoSiteTensor centre(sites[1], sites[2]);
    fill_probe(centre, 9001U);
    const auto norm_squared = [](std::span<const double> values) {
        double sum = 0.0;
        for (const double value : values)
            sum = std::fma(value, value, sum);
        return sum;
    };
    const auto state = [&](const TwoSiteSplitResult& split) {
        std::vector<MpsTensor> chain;
        chain.push_back(sites[0].clone());
        chain.push_back(split.left.clone());
        chain.push_back(split.right.clone());
        chain.push_back(sites[3].clone());
        return expand_mps(chain);
    };
    const auto full = centre.split_l2r({.maximum = 1000U, .discarded_weight_cutoff = 0.0});
    const double total = norm_squared(state(full));
    REQUIRE(total > 0.0);
    const auto& multiplets = full.truncation.retained_multiplets;
    REQUIRE(multiplets.size() >= 3U);
    bool discarded_triplet = false;
    for (std::size_t kept = multiplets.size() - 1U; kept >= 1U; --kept) {
        CAPTURE(kept);
        const auto truncated = centre.split_l2r({.maximum = kept, .discarded_weight_cutoff = 0.0});
        const double physical = 1.0 - norm_squared(state(truncated)) / total;
        REQUIRE_THAT(truncated.truncation.discarded_fraction, WithinAbs(physical, 1.0e-12));
        for (std::size_t index = kept; index < multiplets.size(); ++index)
            discarded_triplet = discarded_triplet || multiplets[index].charge.spin_twice > 0;
    }
    // The comparison covered discarded multiplets with more than one spin component.
    REQUIRE(discarded_triplet);
}

TEST_CASE("vibemaquis SU2 pair-coupled tiles are spin-J states of the two centre orbitals",
          "[vibemaquis][two-site][su2]") {
    // A vector with amplitudes in one pair tile only, expanded to determinants between the
    // outer sites, must be an eigenvector of S^2 of the two centre orbitals with S = J: the
    // tile's label is the physical pair spin, not only an orthogonal channel index. The whole
    // state is checked against the target spin first, which validates the expansion.
    const auto target = GENERATE(ReducedCharge{.spin_twice = 0, .particle_number = 4},
                                 ReducedCharge{.spin_twice = 1, .particle_number = 3},
                                 ReducedCharge{.spin_twice = 2, .particle_number = 4});
    CAPTURE(target.spin_twice, target.particle_number);
    const std::vector<PG> irreps(4U, PG{0});
    auto sites = initialize_canonical_mps(physical_indices(irreps), target, 16U, 1U, 4711U);
    const TwoSiteTensor shape(sites[1], sites[2]);
    const Su2PairCoupledBasis basis(shape);

    // S^2 = Sz^2 + (S+S- + S-S+)/2 on the given orbitals; local digits 0, up = 1, down = 2,
    // double = 3. Each S+-_i is a same-orbital bilinear, so no Jordan-Wigner sign arises.
    const auto spin_squared = [](std::span<const double> state, std::span<const std::size_t> on) {
        const std::size_t nsites = 4U;
        const auto raise = [&](std::span<const double> in, int from, int to) {
            std::vector<double> out(in.size(), 0.0);
            for (std::size_t index = 0U; index < in.size(); ++index) {
                if (in[index] == 0.0)
                    continue;
                auto local = vibemaquis_test::digits(index, nsites);
                for (const auto orbital : on)
                    if (local[orbital] == from) {
                        local[orbital] = to;
                        out[vibemaquis_test::state_index(local)] += in[index];
                        local[orbital] = from;
                    }
            }
            return out;
        };
        const auto sz = [&](std::span<const double> in) {
            std::vector<double> out(in.size(), 0.0);
            for (std::size_t index = 0U; index < in.size(); ++index) {
                const auto local = vibemaquis_test::digits(index, nsites);
                double m = 0.0;
                for (const auto orbital : on)
                    m += local[orbital] == 1 ? 0.5 : local[orbital] == 2 ? -0.5 : 0.0;
                out[index] = m * in[index];
            }
            return out;
        };
        const auto zz = sz(sz(state));
        const auto plus_minus = raise(raise(state, 1, 2), 2, 1);
        const auto minus_plus = raise(raise(state, 2, 1), 1, 2);
        std::vector<double> out(state.size());
        for (std::size_t index = 0U; index < state.size(); ++index)
            out[index] = zz[index] + 0.5 * (plus_minus[index] + minus_plus[index]);
        return out;
    };
    const auto eigen_residual = [&](std::span<const double> state, std::span<const std::size_t> on,
                                    int spin_twice) {
        const double s = 0.5 * spin_twice;
        const auto applied = spin_squared(state, on);
        double residual = 0.0, norm = 0.0;
        for (std::size_t index = 0U; index < state.size(); ++index) {
            residual = std::hypot(residual, applied[index] - s * (s + 1.0) * state[index]);
            norm = std::hypot(norm, state[index]);
        }
        REQUIRE(norm > 0.0);
        return residual / norm;
    };
    const auto expand = [&](const TwoSiteTensor& centre) {
        const auto split = centre.split_l2r({.maximum = 1000U, .discarded_weight_cutoff = 0.0});
        std::vector<MpsTensor> chain;
        chain.push_back(sites[0].clone());
        chain.push_back(split.left.clone());
        chain.push_back(split.right.clone());
        chain.push_back(sites[3].clone());
        return expand_mps(chain);
    };

    const std::array<std::size_t, 4U> all{0U, 1U, 2U, 3U};
    const std::array<std::size_t, 2U> centre_orbitals{1U, 2U};
    std::mt19937_64 random(2718U);
    std::normal_distribution<double> normal;
    std::vector<double> arena(basis.scalar_size());
    std::size_t mixed_middle_tiles = 0U;
    for (const auto& tile : basis.tiles()) {
        CAPTURE(tile.key.left_bond.spin_twice, tile.key.physical_left.spin_twice,
                tile.key.physical_right.spin_twice, tile.key.right_bond.spin_twice,
                tile.key.pair_spin_twice);
        std::fill(arena.begin(), arena.end(), 0.0);
        for (std::size_t index = 0U; index < std::size_t{tile.rows} * tile.columns; ++index)
            arena[tile.arena_offset + index] = normal(random);
        TwoSiteTensor centre(sites[1], sites[2]);
        basis.to_sequential(arena, centre);
        const auto state = expand(centre);
        REQUIRE(eigen_residual(state, all, target.spin_twice) <= 1.0e-10);
        REQUIRE(eigen_residual(state, centre_orbitals, tile.key.pair_spin_twice) <= 1.0e-10);
        // Two spin-1/2 sites reach this J through more than one middle spin, where a coupling
        // order mismatch would show as a sign between the middle-spin components.
        if (tile.key.physical_left.spin_twice == 1 && tile.key.physical_right.spin_twice == 1 &&
            tile.key.left_bond.spin_twice > 0 && tile.key.right_bond.spin_twice > 0)
            ++mixed_middle_tiles;
    }
    REQUIRE(mixed_middle_tiles > 0U);
}

TEST_CASE("vibemaquis two-site truncation keeps a floor of multiplets, zero-weight ones included",
          "[vibemaquis][two-site][svd][truncation]") {
    const std::vector<PG> irreps(4U, PG{0});
    auto sites = initialize_canonical_mps(physical_indices(irreps), ReducedCharge{2, 4, PG{0}}, 8U,
                                          1U, 9147U);
    TwoSiteTensor tensor(sites[1], sites[2]);
    fill_probe(tensor, 773U);
    // Only the first block keeps weight: every other block's singular values are exactly zero.
    auto blocks = tensor.data().blocks();
    REQUIRE(blocks.size() >= 2U);
    for (std::size_t block = 1U; block < blocks.size(); ++block)
        for (std::size_t index = 0U; index < blocks[block].values.size(); ++index)
            blocks[block].values.data()[index] = 0.0;
    std::size_t available = 0U;
    for (const auto& block : tensor.data().blocks())
        available += std::min(block.values.rows(), block.values.cols());

    for (const auto direction : {SplitDirection::left_to_right, SplitDirection::right_to_left}) {
        CAPTURE(direction == SplitDirection::left_to_right);
        const auto split = [&](const TruncationLimits& limits) {
            return direction == SplitDirection::left_to_right ? tensor.split_l2r(limits)
                                                              : tensor.split_r2l(limits);
        };
        const auto nonzero = split({.maximum = 1000U, .discarded_weight_cutoff = 0.0});
        const auto positive = nonzero.truncation.bond_dimension;
        REQUIRE(positive < available);

        // The floor fills with zero-weight multiplets and leaves the state as it was.
        const auto floored =
            split({.minimum = positive + 2U, .maximum = 1000U, .discarded_weight_cutoff = 0.0});
        REQUIRE(floored.truncation.bond_dimension == std::min(positive + 2U, available));
        REQUIRE(floored.truncation.discarded_weight == 0.0);
        REQUIRE_FALSE(floored.truncation.maximum_limited);
        const TwoSiteTensor merged(floored.left, floored.right);
        REQUIRE(block_difference(tensor.data(), merged.data()) <= 4.0e-12);
        REQUIRE((direction == SplitDirection::left_to_right
                     ? floored.left.left_isometry_error()
                     : floored.right.right_isometry_error()) <= 2.0e-12);

        // It cannot exceed what the bond has.
        REQUIRE(split({.minimum = 1000U, .maximum = 1000U, .discarded_weight_cutoff = 0.0})
                    .truncation.bond_dimension == available);
        // A floor below what the cutoff keeps changes nothing.
        REQUIRE(split({.minimum = 1U, .maximum = 1000U, .discarded_weight_cutoff = 0.0})
                    .truncation.bond_dimension == positive);

        for (const auto& invalid : {TruncationLimits{.minimum = 0U, .maximum = 4U},
                                    TruncationLimits{.minimum = 5U, .maximum = 4U}})
            REQUIRE_THROWS_WITH(
                split(invalid),
                Catch::Matchers::StartsWith("vibemaquis two-site truncation options are invalid"));
    }
}

TEST_CASE("vibemaquis two-site merge matches independent scalar oracle on routed blocks",
          "[vibemaquis][two-site][merge][gemm]") {
    const std::vector<PG> irreps(8U, PG{0});
    auto sites = initialize_canonical_mps(physical_indices(irreps), ReducedCharge{0, 8, PG{0}}, 64U,
                                          3U, 0xB10C6E4U);
    auto& left = sites[3];
    auto& right = sites[4];
    left.fill_random(0x1E37U);
    right.fill_random(0xA11CEU);
    const TwoSiteTensor merged(left, right);

    bool source_nonzero_destination_zero = false;
    bool padded_leading_dimension = false;
    bool non_square = false;
    std::map<ReducedCharge, std::size_t> left_routes;
    std::map<ReducedCharge, std::size_t> right_routes;
    for (const auto& path : merged.left_product_basis().entries())
        ++left_routes[path.result];
    for (const auto& path : merged.right_product_basis().entries())
        ++right_routes[path.result];

    for (const auto& left_path : merged.left_product_basis().entries()) {
        const auto* physical_left = left.physical_index().find(left_path.left);
        const auto* left_sector = left.left_index().find(left_path.right);
        const auto* middle = left.right_index().find(left_path.result);
        const auto* left_block = left.data().find_block(left_path.result, left_path.result);
        const auto* output = merged.data().find_block(left_path.result, left_path.result);
        REQUIRE(physical_left != nullptr);
        REQUIRE(left_sector != nullptr);
        REQUIRE(middle != nullptr);
        REQUIRE(left_block != nullptr);
        REQUIRE(output != nullptr);
        padded_leading_dimension = padded_leading_dimension ||
                                   left_block->ld() > left_path.extent ||
                                   output->ld() > left_path.extent;

        for (const auto& right_path : merged.right_product_basis().entries()) {
            if (right_path.result != left_path.result)
                continue;
            const auto* physical_right = right.physical_index().find(right_path.left);
            const auto* right_sector = right.right_index().find(right_path.right);
            const auto* source_slice = right.left_product_basis().find(
                right_path.left, right_path.result, right_path.right);
            const auto* right_block = right.data().find_block(right_path.right, right_path.right);
            REQUIRE(physical_right != nullptr);
            REQUIRE(right_sector != nullptr);
            REQUIRE(source_slice != nullptr);
            REQUIRE(right_block != nullptr);
            source_nonzero_destination_zero =
                source_nonzero_destination_zero ||
                (source_slice->offset != 0U && right_path.offset == 0U);
            padded_leading_dimension =
                padded_leading_dimension || right_block->ld() > middle->reduced_dimension;
            non_square = non_square || left_path.extent != middle->reduced_dimension ||
                         middle->reduced_dimension != right_sector->reduced_dimension;

            for (std::size_t p1 = 0U; p1 < physical_left->reduced_dimension; ++p1)
                for (std::size_t l = 0U; l < left_sector->reduced_dimension; ++l)
                    for (std::size_t p2 = 0U; p2 < physical_right->reduced_dimension; ++p2)
                        for (std::size_t r = 0U; r < right_sector->reduced_dimension; ++r) {
                            double expected = 0.0;
                            for (std::size_t m = 0U; m < middle->reduced_dimension; ++m)
                                expected += left.element(left_path.left, left_path.right,
                                                         left_path.result, p1, l, m) *
                                            right.element(right_path.left, right_path.result,
                                                          right_path.right, p2, m, r);
                            REQUIRE_THAT(
                                (*output)(
                                    left_path.offset + p1 * left_sector->reduced_dimension + l,
                                    right_path.offset + p2 * right_sector->reduced_dimension + r),
                                WithinAbs(expected, 2.0e-12));
                        }
        }
    }

    REQUIRE(merged.data().size() > 1U);
    REQUIRE(std::any_of(left_routes.begin(), left_routes.end(),
                        [](const auto& routes) { return routes.second > 1U; }));
    REQUIRE(std::any_of(right_routes.begin(), right_routes.end(),
                        [](const auto& routes) { return routes.second > 1U; }));
    REQUIRE(source_nonzero_destination_zero);
    bool source_zero_destination_nonzero = false;
    for (std::size_t first = 0U; first + 1U < sites.size(); ++first) {
        if (first == 3U)
            continue;
        auto offset_left = sites[first].clone();
        auto offset_right = sites[first + 1U].clone();
        offset_left.fill_random(0x510000U + first);
        offset_right.fill_random(0xD35000U + first);
        const TwoSiteTensor offset_fixture(offset_left, offset_right);
        for (const auto& path : offset_fixture.right_product_basis().entries()) {
            const auto* source =
                offset_right.left_product_basis().find(path.left, path.result, path.right);
            source_zero_destination_nonzero =
                source_zero_destination_nonzero ||
                (source != nullptr && source->offset == 0U && path.offset != 0U);
        }
        if (source_zero_destination_nonzero) {
            require_scalar_merge(offset_left, offset_right, offset_fixture);
            break;
        }
    }
    REQUIRE(source_zero_destination_nonzero);
    REQUIRE(padded_leading_dimension);
    REQUIRE(non_square);

    for (const auto direction : {SplitDirection::left_to_right, SplitDirection::right_to_left}) {
        const auto split =
            direction == SplitDirection::left_to_right
                ? merged.split_l2r({.maximum = 10000U, .discarded_weight_cutoff = 0.0})
                : merged.split_r2l({.maximum = 10000U, .discarded_weight_cutoff = 0.0});
        const TwoSiteTensor remerged(split.left, split.right);
        REQUIRE(block_difference(merged.data(), remerged.data()) <= 2.0e-11);
    }
}

TEST_CASE("vibemaquis state-averaged projection loss allows dimension-scaled roundoff",
          "[vibemaquis][two-site][state_avg][roundoff]") {
    constexpr double observed_retained_squared = 1.0000000000001603;
    REQUIRE(detail::checked_projection_loss(1.0, observed_retained_squared, 512U) == 0.0);
    REQUIRE_THROWS_WITH(
        detail::checked_projection_loss(1.0, observed_retained_squared, 1U),
        Catch::Matchers::StartsWith("state-averaged split projection loss is invalid"));
    REQUIRE(detail::checked_projection_loss(1.0, 0.75, 512U) == 0.25);
    REQUIRE_THROWS_WITH(
        detail::checked_projection_loss(1.0, 1.000001, 512U),
        Catch::Matchers::StartsWith("state-averaged split projection loss is invalid"));
}

TEST_CASE("vibemaquis state-averaged singular values clip at the roundoff boundary",
          "[vibemaquis][two-site][state_avg][roundoff]") {
    constexpr double tolerance = 64.0 * std::numeric_limits<double>::epsilon();
    const double boundary = tolerance;
    const double below = std::nextafter(boundary, 0.0);
    const double above = std::nextafter(boundary, 1.0);
    REQUIRE(below <= tolerance);
    REQUIRE(above > tolerance);
    REQUIRE(detail::state_avg_singular_value(0.0, tolerance) == 0.0);
    REQUIRE(detail::state_avg_singular_value(boundary, tolerance) == 0.0);
    REQUIRE(detail::state_avg_singular_value(below, tolerance) == 0.0);
    REQUIRE(detail::state_avg_singular_value(above, tolerance) == above);
    // A tiny root weight keeps every positive singular value, even one whose square
    // underflows.
    REQUIRE(detail::state_avg_singular_value(0.0, tolerance, true) == 0.0);
    REQUIRE(detail::state_avg_singular_value(below, tolerance, true) == below);
    REQUIRE(detail::state_avg_singular_value(1.0e-170, tolerance, true) == 1.0e-170);
}

TEST_CASE("vibemaquis state-averaged SVD preserves a small root spread over 100 Schmidt modes",
          "[vibemaquis][two-site][state_avg][roundoff]") {
    const auto physical = physical_indices(std::vector<PG>(1U, PG{})).front();
    ReducedIndex outside;
    const ReducedCharge vacuum{0, 0, PG{}}, pair{0, 2, PG{}};
    outside.insert(vacuum, 1U);
    outside.insert(pair, 100U);
    const auto site = MpsTensor::from_exact_bonds(physical, outside, outside);
    const TwoSiteTensor layout(site, site);
    std::vector<TwoSiteTensor> roots;
    roots.push_back(layout.zero_like());
    roots.push_back(layout.zero_like());
    (*roots[0].data().find_block(vacuum, vacuum))(0U, 0U) = 1.0;
    auto& small = *roots[1].data().find_block(pair, pair);
    for (std::size_t i = 0U; i < 100U; ++i)
        small(i, i) = 0.1;
    const std::array weights{1.0, 1.0e-12};
    const TwoSiteTensorOps ops;
    for (const auto direction : {SplitDirection::left_to_right, SplitDirection::right_to_left}) {
        const auto split = TwoSiteTensor::split_state_avg(
            roots, weights, direction, {.maximum = 101U, .discarded_weight_cutoff = 0.0}, 1.0e-12);
        REQUIRE(split.shared_truncation.bond_dimension == 101U);
        std::vector<TwoSiteTensor> restored;
        for (std::size_t root = 0U; root < roots.size(); ++root) {
            restored.emplace_back(split.left[root], split.right[root]);
            REQUIRE(block_difference(restored.back().data(), roots[root].data()) < 1.0e-12);
            REQUIRE_THAT(split.discarded_weights[root], WithinAbs(0.0, 1.0e-12));
            REQUIRE_THAT(ops.dot(restored.back(), restored.back()), WithinAbs(1.0, 1.0e-12));
        }
        REQUIRE_THAT(ops.dot(restored[0], restored[1]), WithinAbs(0.0, 1.0e-12));
        DYNAMIC_SECTION("only density splits preserve a root below SVD rank "
                        << static_cast<int>(direction)) {
            const std::array tiny_weights{1.0, 1e-40};
            ReducedIndex capacity;
            capacity.insert(vacuum, 1U);
            capacity.insert(pair, 100U);
            const TruncationLimits limits{.maximum = 101U, .sector_capacities = &capacity};
            REQUIRE_THROWS_WITH(
                TwoSiteTensor::split_state_avg(roots, tiny_weights, direction, limits, 1e-12),
                Catch::Matchers::StartsWith("state-averaged retained-root Gram matrix lost"));
            ReducedBlockMatrix density;
            for (const auto& block : layout.data().blocks()) {
                if (block.source != vacuum && block.source != pair)
                    continue;
                const auto n = direction == SplitDirection::left_to_right ? block.values.rows()
                                                                          : block.values.cols();
                auto& matrix = density.insert_block(block.source, block.source, n, n);
                const auto count = block.source == vacuum ? 1U : 100U;
                for (std::size_t i = 0U; i < count; ++i)
                    matrix(i, i) = block.source == vacuum ? 1.0 : 1e-42;
            }
            const auto preserved = TwoSiteTensor::split_state_avg(roots, tiny_weights, direction,
                                                                  limits, 1e-12, {}, &density);
            for (std::size_t root = 0U; root < roots.size(); ++root) {
                const TwoSiteTensor center(preserved.left[root], preserved.right[root]);
                REQUIRE(block_difference(center.data(), roots[root].data()) < 1e-12);
            }
        }
    }
}

TEST_CASE("vibemaquis isometry diagnostics reject nonfinite Gram entries",
          "[vibemaquis][two-site][isometry]") {
    auto sites = tiny_two_site_sites();
    auto& site = sites.front();
    REQUIRE(std::isfinite(site.left_isometry_error()));
    REQUIRE(std::isfinite(site.right_isometry_error()));
    const auto invalid =
        GENERATE(std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity());
    site.data().blocks().front().values(0U, 0U) = invalid;
    REQUIRE(site.left_isometry_error() == std::numeric_limits<double>::infinity());
    REQUIRE(site.right_isometry_error() == std::numeric_limits<double>::infinity());
}

TEST_CASE("vibemaquis state-averaged SVD clips roundoff sectors against the global scale",
          "[vibemaquis][two-site][state_avg][roundoff]") {
    const auto physical = physical_indices(std::vector<PG>(1U, PG{})).front();
    const ReducedCharge vacuum{0, 0, PG{}}, pair{0, 2, PG{}};
    ReducedIndex outside;
    outside.insert(vacuum, 1U);
    outside.insert(pair, 2U);
    const auto site = MpsTensor::from_exact_bonds(physical, outside, outside);
    auto root = TwoSiteTensor(site, site).zero_like();
    (*root.data().find_block(vacuum, vacuum))(0U, 0U) = 1.0;
    (*root.data().find_block(pair, pair))(0U, 0U) = 1e-17;
    for (const auto direction : {SplitDirection::left_to_right, SplitDirection::right_to_left}) {
        const auto split =
            TwoSiteTensor::split_state_avg(std::span(&root, 1U), std::array{1.0}, direction,
                                           {.maximum = 10U, .discarded_weight_cutoff = 0.0}, 1e-12);
        REQUIRE(split.shared_truncation.bond_dimension == 1U);
        REQUIRE(split.left.front().right_index().find(pair) == nullptr);
    }
}

TEST_CASE("vibemaquis state-averaged SVD keeps distinct small singular vectors separate",
          "[vibemaquis][two-site][state_avg][roundoff]") {
    const auto physical = physical_indices(std::vector<PG>(1U, PG{})).front();
    const ReducedCharge vacuum{0, 0, PG{}}, pair{0, 2, PG{}};
    ReducedIndex outside;
    outside.insert(vacuum, 1U);
    outside.insert(pair, 2U);
    const auto site = MpsTensor::from_exact_bonds(physical, outside, outside);
    auto root = TwoSiteTensor(site, site).zero_like();
    (*root.data().find_block(vacuum, vacuum))(0U, 0U) = 1.0;
    constexpr double larger = 1e-10 + 1e-14, smaller = 1e-10;
    auto& small = *root.data().find_block(pair, pair);
    small(0U, 0U) = small(1U, 1U) = (larger + smaller) / 2.0;
    small(0U, 1U) = small(1U, 0U) = (larger - smaller) / 2.0;
    for (const auto direction : {SplitDirection::left_to_right, SplitDirection::right_to_left}) {
        const auto split =
            TwoSiteTensor::split_state_avg(std::span(&root, 1U), std::array{1.0}, direction,
                                           {.maximum = 2U, .discarded_weight_cutoff = 0.0}, 1e-12);
        REQUIRE(split.shared_truncation.bond_dimension == 2U);
        const TwoSiteTensor restored(split.left.front(), split.right.front());
        const auto& kept = *restored.data().find_block(pair, pair);
        for (std::size_t row = 0U; row < 2U; ++row)
            for (std::size_t col = 0U; col < 2U; ++col)
                REQUIRE_THAT(kept(row, col) / larger, WithinAbs(0.5, 1e-8));
    }
}

TEST_CASE("vibemaquis two-site host helpers validate supported inputs",
          "[vibemaquis][two-site][validation]") {
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();

    SECTION("state-averaged split controls") {
        const auto sites = tiny_two_site_sites();
        const TwoSiteTensor layout(sites[0], sites[1]);
        std::vector<TwoSiteTensor> roots;
        roots.push_back(layout.clone());
        const std::array<double, 1U> weights{1.0};
        const std::vector<TwoSiteTensor> no_roots;
        const std::vector<double> no_weights;

        REQUIRE_THROWS_WITH(
            TwoSiteTensor::split_state_avg(no_roots, no_weights, SplitDirection::left_to_right,
                                           {.maximum = 3U, .discarded_weight_cutoff = 0.0},
                                           1.0e-12),
            Catch::Matchers::StartsWith("state-averaged split controls are invalid"));
        REQUIRE_THROWS_WITH(
            TwoSiteTensor::split_state_avg(roots, no_weights, SplitDirection::left_to_right,
                                           {.maximum = 3U, .discarded_weight_cutoff = 0.0},
                                           1.0e-12),
            Catch::Matchers::StartsWith("state-averaged split controls are invalid"));
        for (const double cutoff : {-1.0, std::nextafter(1.0, 2.0), nan})
            REQUIRE_THROWS_WITH(
                TwoSiteTensor::split_state_avg(roots, weights, SplitDirection::left_to_right,
                                               {.maximum = 3U, .discarded_weight_cutoff = cutoff},
                                               1.0e-12),
                Catch::Matchers::StartsWith("state-averaged split controls are invalid"));
        for (const double tolerance : {-1.0, 0.0, nan})
            REQUIRE_THROWS_WITH(
                TwoSiteTensor::split_state_avg(roots, weights, SplitDirection::left_to_right,
                                               {.maximum = 3U, .discarded_weight_cutoff = 0.0},
                                               tolerance),
                Catch::Matchers::StartsWith("state-averaged split controls are invalid"));
    }

    SECTION("state-averaged split root layouts and finite centers") {
        const auto sites = tiny_two_site_sites();
        std::vector<TwoSiteTensor> roots;
        roots.emplace_back(sites[0], sites[1]);
        roots.emplace_back(sites[1], sites[2]);
        const std::array<double, 2U> weights{0.5, 0.5};
        REQUIRE_THROWS_WITH(
            TwoSiteTensor::split_state_avg(roots, weights, SplitDirection::left_to_right,
                                           {.maximum = 3U, .discarded_weight_cutoff = 0.0},
                                           1.0e-12),
            Catch::Matchers::StartsWith("state-averaged split root layouts differ"));

        roots.clear();
        roots.emplace_back(sites[0], sites[1]);
        roots.push_back(roots.front().clone());
        auto& values = roots.back().data().blocks().front().values;
        values = DenseMatrix<double>(values.rows() + 1U, values.cols());
        REQUIRE_THROWS_WITH(
            TwoSiteTensor::split_state_avg(roots, weights, SplitDirection::left_to_right,
                                           {.maximum = 3U, .discarded_weight_cutoff = 0.0},
                                           1.0e-12),
            Catch::Matchers::StartsWith("state-averaged split root block layouts differ"));

        roots.clear();
        roots.emplace_back(sites[0], sites[1]);
        roots.front().data().blocks().front().values.data()[0] = nan;
        const std::array<double, 1U> one_weight{1.0};
        REQUIRE_THROWS_WITH(
            TwoSiteTensor::split_state_avg(roots, one_weight, SplitDirection::left_to_right,
                                           {.maximum = 3U, .discarded_weight_cutoff = 0.0},
                                           1.0e-12),
            Catch::Matchers::StartsWith("state-averaged split center is nonfinite"));
    }

    SECTION("state-averaged SVD all-zero center removes every multiplet") {
        const auto sites = tiny_two_site_sites();
        const TwoSiteTensor layout(sites[0], sites[1]);
        std::vector<TwoSiteTensor> roots;
        roots.push_back(layout.zero_like());
        const std::array<double, 1U> weights{1.0};
        REQUIRE_THROWS_WITH(
            TwoSiteTensor::split_state_avg(roots, weights, SplitDirection::left_to_right,
                                           {.maximum = 3U, .discarded_weight_cutoff = 0.0},
                                           1.0e-12),
            Catch::Matchers::StartsWith("state-averaged split removed every multiplet"));
    }

    SECTION("ordinary split cutoffs and outward direction") {
        const auto sites = tiny_two_site_sites();
        const TwoSiteTensor layout(sites[0], sites[1]);
        for (const double cutoff : {-1.0, std::nextafter(1.0, 2.0), nan}) {
            REQUIRE_THROWS_WITH(
                layout.split_l2r({.maximum = 3U, .discarded_weight_cutoff = cutoff}),
                Catch::Matchers::StartsWith("vibemaquis two-site truncation options are invalid"));
            REQUIRE_THROWS_WITH(
                layout.split_r2l({.maximum = 3U, .discarded_weight_cutoff = cutoff}),
                Catch::Matchers::StartsWith("vibemaquis two-site truncation options are invalid"));
        }

        auto left_to_right = layout.split_l2r({.maximum = 3U, .discarded_weight_cutoff = 0.0});
        REQUIRE_THROWS_WITH(
            normalize_outward_r2l(left_to_right),
            Catch::Matchers::StartsWith("vibemaquis r2l gauge requested from l2r split"));
        auto right_to_left = layout.split_r2l({.maximum = 3U, .discarded_weight_cutoff = 0.0});
        REQUIRE_THROWS_WITH(
            normalize_outward_l2r(right_to_left),
            Catch::Matchers::StartsWith("vibemaquis l2r gauge requested from r2l split"));
    }
}

TEST_CASE("vibemaquis state-averaged split shares isometries and repairs retained Gram",
          "[vibemaquis][two-site][state_avg]") {
    const std::vector<PG> irreps(4U, PG{0});
    const auto physical = physical_indices(irreps);
    auto first_sites =
        initialize_canonical_mps(physical, ReducedCharge{2, 4, PG{0}}, 8U, 1U, 0x1234U);
    auto second_sites =
        initialize_canonical_mps(physical, ReducedCharge{2, 4, PG{0}}, 8U, 1U, 0x5678U);
    TwoSiteTensor first(first_sites[1], first_sites[2]);
    TwoSiteTensor second(second_sites[1], second_sites[2]);
    TwoSiteTensorOps ops;
    ops.scale(1.0 / std::sqrt(ops.dot(first, first)), first);
    ops.axpy(-ops.dot(first, second), first, second);
    ops.scale(1.0 / std::sqrt(ops.dot(second, second)), second);
    std::vector<TwoSiteTensor> roots;
    roots.push_back(first.clone());
    roots.push_back(second.clone());
    const std::array<double, 2U> weights{0.75, 0.25};

    for (const auto direction : {SplitDirection::left_to_right, SplitDirection::right_to_left}) {
        std::size_t structural_extent = 0U;
        std::size_t density_rank_bound = 0U;
        for (const auto& block : roots.front().data().blocks()) {
            const auto extent = direction == SplitDirection::left_to_right ? block.values.rows()
                                                                           : block.values.cols();
            const auto opposite = direction == SplitDirection::left_to_right ? block.values.cols()
                                                                             : block.values.rows();
            structural_extent += extent;
            density_rank_bound += std::min(extent, roots.size() * opposite);
        }
        REQUIRE(density_rank_bound < structural_extent);
        const auto split = TwoSiteTensor::split_state_avg(
            roots, weights, direction, {.maximum = 1000U, .discarded_weight_cutoff = 0.0}, 1.0e-12);
        REQUIRE(split.shared_truncation.bond_dimension <= density_rank_bound);
        REQUIRE(split.left.size() == roots.size());
        REQUIRE(split.right.size() == roots.size());
        const auto& common = direction == SplitDirection::left_to_right ? split.left : split.right;
        REQUIRE(block_difference(common[0].data(), common[1].data()) == 0.0);
        const auto& centers = direction == SplitDirection::left_to_right ? split.right : split.left;
        const MpsTensorOps center_ops;
        REQUIRE_THAT(center_ops.dot(centers[0], centers[0]), WithinAbs(1.0, 1.0e-11));
        REQUIRE_THAT(center_ops.dot(centers[1], centers[1]), WithinAbs(1.0, 1.0e-11));
        REQUIRE_THAT(center_ops.dot(centers[0], centers[1]), WithinAbs(0.0, 1.0e-11));
        for (std::size_t root = 0U; root < roots.size(); ++root) {
            TwoSiteTensor reconstructed(split.left[root], split.right[root]);
            REQUIRE(block_difference(reconstructed.data(), roots[root].data()) <= 2.0e-11);
            REQUIRE_THAT(split.discarded_weights[root], WithinAbs(0.0, 1.0e-11));
        }

        REQUIRE(split.shared_truncation.bond_dimension > roots.size());
        const std::size_t adaptive_rank = split.shared_truncation.bond_dimension - 1U;
        double total_weight = 0.0;
        for (const auto& item : split.shared_truncation.retained_multiplets)
            total_weight = std::fma(item.singular_value, item.singular_value, total_weight);
        const double discarded_value =
            split.shared_truncation.retained_multiplets.back().singular_value;
        const double boundary_value =
            split.shared_truncation.retained_multiplets[adaptive_rank - 1U].singular_value;
        const double adaptive_cutoff =
            (discarded_value * discarded_value + 0.5 * boundary_value * boundary_value) /
            total_weight;
        const auto adaptive = TwoSiteTensor::split_state_avg(
            roots, weights, direction,
            {.maximum = 1000U, .discarded_weight_cutoff = adaptive_cutoff}, 1.0e-12);
        REQUIRE(adaptive.shared_truncation.bond_dimension == adaptive_rank);
        REQUIRE(adaptive.shared_truncation.discarded_fraction <= adaptive_cutoff);

        const auto lossy = TwoSiteTensor::split_state_avg(
            roots, weights, direction, {.maximum = 2U, .discarded_weight_cutoff = 0.0}, 1.0e-12);
        REQUIRE(lossy.discarded_weights[0] + lossy.discarded_weights[1] > 0.0);
        REQUIRE_THAT(lossy.shared_truncation.discarded_weight,
                     WithinAbs(weights[0] * lossy.discarded_weights[0] +
                                   weights[1] * lossy.discarded_weights[1],
                               2.0e-12));
        const auto& lossy_common =
            direction == SplitDirection::left_to_right ? lossy.left : lossy.right;
        REQUIRE(block_difference(lossy_common[0].data(), lossy_common[1].data()) == 0.0);
        std::vector<TwoSiteTensor> reconstructed;
        for (std::size_t root = 0U; root < roots.size(); ++root)
            reconstructed.emplace_back(lossy.left[root], lossy.right[root]);
        for (std::size_t root = 0U; root < roots.size(); ++root)
            for (std::size_t other = 0U; other < roots.size(); ++other)
                REQUIRE_THAT(ops.dot(reconstructed[root], reconstructed[other]),
                             WithinAbs(root == other ? 1.0 : 0.0, 2.0e-11));
        for (std::size_t root = 0U; root < roots.size(); ++root) {
            auto projected = ops.zero_like(roots[root]);
            for (const auto& retained_vector : reconstructed)
                ops.axpy(ops.dot(retained_vector, roots[root]), retained_vector, projected);
            auto loss = ops.clone(roots[root]);
            ops.axpy(-1.0, projected, loss);
            REQUIRE_THAT(ops.dot(loss, loss), WithinAbs(lossy.discarded_weights[root], 3.0e-11));
        }
    }

    std::vector<TwoSiteTensor> dependent;
    dependent.push_back(first.clone());
    dependent.push_back(first.clone());
    REQUIRE_THROWS_WITH(
        TwoSiteTensor::split_state_avg(dependent, weights, SplitDirection::left_to_right,
                                       {.maximum = 1000U, .discarded_weight_cutoff = 0.0}, 1.0e-12),
        Catch::Matchers::StartsWith(
            "state-averaged retained-root Gram matrix lost numerical rank"));
}

TEST_CASE("vibemaquis state-averaged split singular values square to the averaged density",
          "[vibemaquis][two-site][state_avg]") {
    // The shared basis comes from the SVD of the weighted roots side by side; its squared
    // singular values are the eigenvalues of the averaged density, built here directly.
    const std::vector<PG> irreps(4U, PG{0});
    const auto physical = physical_indices(irreps);
    std::vector<TwoSiteTensor> roots;
    for (const auto seed : {0x1234U, 0x5678U, 0x9abcU}) {
        auto sites = initialize_canonical_mps(physical, ReducedCharge{2, 4, PG{0}}, 8U, 1U, seed);
        roots.emplace_back(sites[1], sites[2]);
    }
    const std::array<double, 3U> weights{0.5, 0.3, 0.2};
    for (const auto direction : {SplitDirection::left_to_right, SplitDirection::right_to_left}) {
        const bool rightward = direction == SplitDirection::left_to_right;
        const auto split = TwoSiteTensor::split_state_avg(
            roots, weights, direction, {.maximum = 1000U, .discarded_weight_cutoff = 0.0}, 1.0e-12);
        std::map<ReducedCharge, std::vector<double>> eigenvalues;
        for (std::size_t block = 0U; block < roots.front().data().size(); ++block) {
            const auto& first = roots.front().data().blocks()[block];
            const auto extent = rightward ? first.values.rows() : first.values.cols();
            const auto inner = rightward ? first.values.cols() : first.values.rows();
            DenseMatrix<double> density(extent, extent);
            density.fill(0.0);
            for (std::size_t root = 0U; root < roots.size(); ++root) {
                const auto& values = roots[root].data().blocks()[block].values;
                for (std::size_t i = 0U; i < extent; ++i)
                    for (std::size_t j = 0U; j < extent; ++j)
                        for (std::size_t k = 0U; k < inner; ++k)
                            density(i, j) +=
                                weights[root] * (rightward ? values(i, k) * values(j, k)
                                                           : values(k, i) * values(k, j));
            }
            std::vector<double> values(extent);
            REQUIRE_NOTHROW(vm::linalg::symmetric_eigenvectors_upper(vm::linalg::view(density),
                                                                     vm::linalg::view(values)));
            std::reverse(values.begin(), values.end());
            eigenvalues[first.source] = std::move(values);
        }
        REQUIRE_FALSE(split.shared_truncation.retained_multiplets.empty());
        for (const auto& retained : split.shared_truncation.retained_multiplets) {
            const auto& expected = eigenvalues.at(retained.charge).at(retained.source_ordinal);
            REQUIRE_THAT(retained.singular_value * retained.singular_value,
                         WithinAbs(expected, 1.0e-13));
        }
    }
}

TEST_CASE("vibemaquis split caps fixed-D fill by reachable sector capacity",
          "[vibemaquis][two-site][state_avg][capacity]") {
    const std::vector<PG> irreps(4U, PG{});
    const auto sites = initialize_canonical_mps(physical_indices(irreps), ReducedCharge{0, 4, PG{}},
                                                16U, 1U, 0x1234U);
    const TwoSiteTensor shape(sites[1], sites[2]);
    const ReducedCharge charge{0, 2, PG{}};
    ReducedIndex capacities;
    capacities.insert(charge, 1U);
    const TruncationLimits limits{.minimum = 1000U,
                                  .maximum = 1000U,
                                  .discarded_weight_cutoff = 0.0,
                                  .sector_capacities = &capacities};
    std::vector<TwoSiteTensor> roots;
    for (std::size_t root = 0U; root < 2U; ++root) {
        auto& psi = roots.emplace_back(shape.zero_like());
        (*psi.data().find_block(charge, charge))(root, root) = 1.0;
    }
    for (const auto direction : {SplitDirection::left_to_right, SplitDirection::right_to_left}) {
        const bool rightward = direction == SplitDirection::left_to_right;
        const auto plain =
            rightward ? roots.front().split_l2r(limits) : roots.front().split_r2l(limits);
        REQUIRE(plain.truncation.bond_dimension == 1U);
        ReducedIndex padding_capacity;
        padding_capacity.insert(charge, 2U);
        auto padding_limits = limits;
        padding_limits.sector_capacities = &padding_capacity;
        const auto padded = rightward ? roots.front().split_l2r(padding_limits)
                                      : roots.front().split_r2l(padding_limits);
        REQUIRE(padded.truncation.bond_dimension == 2U);
        REQUIRE(padded.truncation.retained_multiplets.back().singular_value == 0.0);
        for (const auto count : {1U, 2U}) {
            ReducedBlockMatrix density;
            const auto& grown =
                rightward ? shape.left_product_basis() : shape.right_product_basis();
            for (const auto& sector : grown.index().sectors()) {
                const auto n = sector.reduced_dimension;
                auto& block = density.insert_block(sector.charge, sector.charge, n, n);
                for (std::size_t j = 0U; j < n; ++j)
                    block(j, j) = sector.charge == charge && j < count ? 1.0 : 0.0;
            }
            for (const auto* corrected :
                 std::array<const ReducedBlockMatrix*, 2U>{nullptr, &density}) {
                auto shared_limits = limits;
                if (count == 2U)
                    shared_limits.sector_capacities = &padding_capacity;
                const auto split = TwoSiteTensor::split_state_avg(
                    std::span(roots).first(count), std::vector<double>(count, 1.0), direction,
                    shared_limits, 1.0e-12, {}, corrected);
                REQUIRE(split.shared_truncation.bond_dimension == count);
                for (const auto& kept : split.shared_truncation.retained_multiplets)
                    REQUIRE(kept.charge == charge);
                for (std::size_t root = 0U; root < count; ++root) {
                    const TwoSiteTensor restored(split.left[root], split.right[root]);
                    REQUIRE(block_difference(restored.data(), roots[root].data()) < 1.0e-12);
                }
            }
        }
    }
}

TEST_CASE("vibemaquis density enrichment uses exact capacity beyond the current Schmidt basis",
          "[vibemaquis][two-site][state_avg][capacity][white]") {
    const std::vector<PG> irreps(4U, PG{});
    const auto physical = physical_indices(irreps);
    const ReducedCharge target{0, 4, PG{}};
    const auto sites = initialize_canonical_mps(physical, target, 16U, 1U, 0x1234U);
    const auto capacities = make_su2_legal_bond_capacities(physical, target, 1U).prefix;
    const ReducedCharge charge{0, 2, PG{}};
    ReducedIndex center, vacuum, full;
    center.insert(charge, 1U);
    vacuum.insert({0, 0, PG{}}, 1U);
    full.insert(target, 1U);
    for (const auto direction : {SplitDirection::left_to_right, SplitDirection::right_to_left}) {
        const bool rightward = direction == SplitDirection::left_to_right;
        const auto left = MpsTensor::from_exact_bonds(
            physical[1], rightward ? sites[1].left_index() : vacuum, center);
        const auto right = MpsTensor::from_exact_bonds(physical[2], center,
                                                       rightward ? full : sites[2].right_index());
        auto root = TwoSiteTensor(left, right).zero_like();
        auto* values = root.data().find_block(charge, charge);
        REQUIRE(values != nullptr);
        REQUIRE(std::min(values->rows(), values->cols()) == 1U);
        (*values)(0U, 0U) = 1.0;
        ReducedBlockMatrix density;
        auto& matrix = density.insert_block(charge, charge, 3U, 3U);
        matrix(0U, 0U) = 1.0;
        matrix(1U, 1U) = 0.1;
        matrix(2U, 2U) = 0.01;
        const TruncationLimits limits{
            .minimum = 3U, .maximum = 3U, .sector_capacities = &capacities[2]};
        const auto split = TwoSiteTensor::split_state_avg(std::span(&root, 1U), std::array{1.0},
                                                          direction, limits, 1.0e-12, {}, &density);
        REQUIRE(split.shared_truncation.bond_dimension == 3U);
        const TwoSiteTensor restored(split.left.front(), split.right.front());
        REQUIRE(block_difference(restored.data(), root.data()) < 1.0e-12);
    }
}

TEST_CASE("non-sweep density splits require capacities and account for capped weight",
          "[vibemaquis][two-site][capacity][white]") {
    class CountEigen final : public DenseFactorizationProvider {
    public:
        bool accepts(std::size_t, std::size_t) const override { return true; }
        DenseSvd svd(const DenseMatrix<double>& input) const override { return dense_svd(input); }
        DenseQr qr(DenseMatrix<double> input) const override { return dense_qr(std::move(input)); }
        DenseEigen eigen(DenseMatrix<double> input) const override {
            ++calls;
            return dense_eigen(std::move(input));
        }
        mutable std::size_t calls = 0U;
    };
    const std::vector<PG> irreps(4U, PG{});
    const auto sites = initialize_canonical_mps(physical_indices(irreps), ReducedCharge{0, 4, PG{}},
                                                16U, 1U, 0x1234U);
    auto root = TwoSiteTensor(sites[1], sites[2]).zero_like();
    const ReducedCharge charge{0, 2, PG{}};
    (*root.data().find_block(charge, charge))(0U, 0U) = 1.0;
    ReducedIndex capacity;
    capacity.insert(charge, 1U);
    for (const auto direction : {SplitDirection::left_to_right, SplitDirection::right_to_left}) {
        ReducedBlockMatrix density;
        auto& block = density.insert_block(charge, charge, 3U, 3U);
        block(0U, 0U) = 4.0;
        block(1U, 1U) = 2.0;
        block(2U, 2U) = 1.0;
        const auto& grown = direction == SplitDirection::left_to_right ? root.left_product_basis()
                                                                       : root.right_product_basis();
        const auto other =
            std::find_if(grown.index().sectors().begin(), grown.index().sectors().end(),
                         [&](const auto& sector) { return sector.charge != charge; });
        REQUIRE(other != grown.index().sectors().end());
        auto& excluded = density.insert_block(other->charge, other->charge,
                                              other->reduced_dimension, other->reduced_dimension);
        excluded(0U, 0U) = 9.0;
        TruncationLimits limits{.minimum = 1000U, .maximum = 1000U};
        bool missing_capacity = false;
        try {
            (void)TwoSiteTensor::split_state_avg(std::span(&root, 1U), std::array{1.0}, direction,
                                                 limits, 1.0e-12, {}, &density);
        } catch (const std::invalid_argument&) {
            FAIL("missing capacity must not be classified as invalid user input");
        } catch (const std::logic_error& error) {
            missing_capacity = true;
            REQUIRE_THAT(std::string(error.what()),
                         Catch::Matchers::ContainsSubstring("requires exact full-chain"));
        }
        REQUIRE(missing_capacity);
        limits.sector_capacities = &capacity;
        CountEigen provider;
        const std::array<const DenseFactorizationProvider*, 1U> providers{&provider};
        const auto split =
            TwoSiteTensor::split_state_avg(std::span(&root, 1U), std::array{1.0}, direction, limits,
                                           1.0e-12, {.factorizations = providers}, &density);
        REQUIRE(provider.calls == 1U);
        REQUIRE(split.shared_truncation.bond_dimension == 1U);
        REQUIRE_THAT(split.shared_truncation.discarded_weight, WithinAbs(12.0, 1.0e-12));
        REQUIRE_THAT(split.shared_truncation.capacity_discarded_weight, WithinAbs(12.0, 1.0e-12));
        REQUIRE_THAT(split.shared_truncation.discarded_fraction, WithinAbs(0.75, 1.0e-12));
        REQUIRE_THAT(split.discarded_weights.front(), WithinAbs(0.0, 1.0e-12));
    }
}

TEST_CASE("density capacity loss preserves adaptive selection and zero-weight floors",
          "[vibemaquis][two-site][capacity][white]") {
    const std::vector<PG> irreps(4U, PG{});
    const auto sites = initialize_canonical_mps(physical_indices(irreps), ReducedCharge{0, 4, PG{}},
                                                16U, 1U, 0x1234U);
    auto root = TwoSiteTensor(sites[1], sites[2]).zero_like();
    const ReducedCharge charge{0, 2, PG{}};
    (*root.data().find_block(charge, charge))(0U, 0U) = 1.0;
    ReducedIndex capacity;
    capacity.insert(charge, 3U);
    for (const auto direction : {SplitDirection::left_to_right, SplitDirection::right_to_left}) {
        ReducedBlockMatrix density;
        const auto& grown = direction == SplitDirection::left_to_right ? root.left_product_basis()
                                                                       : root.right_product_basis();
        const auto other =
            std::find_if(grown.index().sectors().begin(), grown.index().sectors().end(),
                         [&](const auto& sector) { return sector.charge != charge; });
        REQUIRE(other != grown.index().sectors().end());
        auto& excluded = density.insert_block(other->charge, other->charge,
                                              other->reduced_dimension, other->reduced_dimension);
        excluded(0U, 0U) = 9.0;
        auto& block = density.insert_block(charge, charge, 3U, 3U);
        TruncationLimits limits{.minimum = 1U,
                                .maximum = 3U,
                                .discarded_weight_cutoff = 1.0e-10,
                                .sector_capacities = &capacity};
        DYNAMIC_SECTION("adaptive cutoff " << static_cast<int>(direction)) {
            block(0U, 0U) = 1.0;
            block(1U, 1U) = 1.0e-12;
            block(2U, 2U) = 1.0e-13;
            const auto split = TwoSiteTensor::split_state_avg(
                std::span(&root, 1U), std::array{1.0}, direction, limits, 1.0e-12, {}, &density);
            REQUIRE(split.shared_truncation.bond_dimension == 1U);
            REQUIRE_THAT(split.shared_truncation.capacity_discarded_weight,
                         WithinAbs(9.0, 1.0e-12));
            REQUIRE_THAT(split.shared_truncation.discarded_weight,
                         WithinAbs(9.0 + 1.1e-12, 1.0e-14));
            REQUIRE_THAT(split.shared_truncation.discarded_fraction,
                         WithinAbs((9.0 + 1.1e-12) / (10.0 + 1.1e-12), 1.0e-14));
            REQUIRE(split.discarded_fractions.front() <= limits.discarded_weight_cutoff);
        }
        DYNAMIC_SECTION("zero-weight floor " << static_cast<int>(direction)) {
            limits.minimum = 3U;
            limits.maximum = 1000U;
            const auto split = TwoSiteTensor::split_state_avg(
                std::span(&root, 1U), std::array{1.0}, direction, limits, 1.0e-12, {}, &density);
            REQUIRE(split.shared_truncation.bond_dimension == 3U);
            REQUIRE_THAT(split.shared_truncation.discarded_weight, WithinAbs(9.0, 1.0e-12));
            REQUIRE(split.shared_truncation.discarded_fraction == 1.0);
            REQUIRE_THAT(split.shared_truncation.capacity_discarded_weight,
                         WithinAbs(9.0, 1.0e-12));
            const TwoSiteTensor restored(split.left.front(), split.right.front());
            REQUIRE(block_difference(restored.data(), root.data()) < 1.0e-12);
            REQUIRE_THROWS_WITH(root.zero_like().split_l2r(limits),
                                Catch::Matchers::StartsWith(
                                    "vibemaquis two-site truncation removed every multiplet"));
            REQUIRE_THROWS_WITH(root.zero_like().split_r2l(limits),
                                Catch::Matchers::StartsWith(
                                    "vibemaquis two-site truncation removed every multiplet"));
            const ReducedIndex empty;
            limits.sector_capacities = &empty;
            REQUIRE_THROWS_WITH(
                TwoSiteTensor::split_state_avg(std::span(&root, 1U), std::array{1.0}, direction,
                                               limits, 1.0e-12, {}, &density),
                Catch::Matchers::StartsWith("state-averaged split removed every multiplet"));
        }
    }
}

TEST_CASE("SVD and pair splits report positive weight excluded by capacity",
          "[vibemaquis][two-site][capacity][svd]") {
    const std::vector<PG> irreps(4U, PG{});
    const auto sites = initialize_canonical_mps(physical_indices(irreps), ReducedCharge{0, 4, PG{}},
                                                16U, 1U, 0x1234U);
    auto root = TwoSiteTensor(sites[1], sites[2]).zero_like();
    const ReducedCharge charge{0, 2, PG{}};
    auto* block = root.data().find_block(charge, charge);
    (*block)(0U, 0U) = 3.0;
    (*block)(1U, 1U) = 2.0;
    (*block)(2U, 2U) = 1.0;
    ReducedIndex capacity;
    capacity.insert(charge, 1U);
    const TruncationLimits limits{.maximum = 1000U, .sector_capacities = &capacity};
    const Su2PairCoupledBasis basis(root);
    std::vector<double> pair_values(basis.scalar_size());
    basis.from_sequential(root, pair_values);
    for (const auto direction : {SplitDirection::left_to_right, SplitDirection::right_to_left}) {
        const auto plain = direction == SplitDirection::left_to_right ? root.split_l2r(limits)
                                                                      : root.split_r2l(limits);
        const auto pair = root.split_pair(basis, pair_values, direction, limits);
        for (const auto* result : {&plain, &pair}) {
            REQUIRE(result->truncation.bond_dimension == 1U);
            REQUIRE_THAT(result->truncation.capacity_discarded_weight, WithinAbs(5.0, 1.0e-12));
            REQUIRE_THAT(result->truncation.discarded_weight, WithinAbs(5.0, 1.0e-12));
            REQUIRE_THAT(result->truncation.discarded_fraction, WithinAbs(5.0 / 14.0, 1.0e-12));
        }
    }
}

TEST_CASE("vibemaquis density split preserves isometry with nearly dependent projected axes",
          "[vibemaquis][two-site][state_avg]") {
    const std::vector<PG> irreps(4U, PG{});
    const auto sites = initialize_canonical_mps(physical_indices(irreps), ReducedCharge{0, 4, PG{}},
                                                16U, 1U, 0x1234U);
    const TwoSiteTensor shape(sites[1], sites[2]);
    auto root = shape.zero_like();
    const ReducedCharge charge{0, 2, PG{}};
    auto* values = root.data().find_block(charge, charge);
    REQUIRE(values != nullptr);
    REQUIRE(values->rows() == 3U);
    REQUIRE(values->cols() == 3U);
    for (std::size_t i = 0U; i < 3U; ++i)
        (*values)(i, i) = 1.0 / std::sqrt(3.0);
    ReducedBlockMatrix density;
    auto& matrix = density.insert_block(charge, charge, 3U, 3U);
    // The first two axes project almost parallel in the repeated-eigenvalue subspace.
    const std::array normal{0.6, 0.8, 1.0e-10};
    for (std::size_t i = 0U; i < 3U; ++i)
        for (std::size_t j = 0U; j < 3U; ++j)
            matrix(i, j) = (i == j ? 1.0 : 0.0) - 0.5 * normal[i] * normal[j];
    ReducedIndex capacity;
    capacity.insert(charge, 3U);
    for (const auto direction : {SplitDirection::left_to_right, SplitDirection::right_to_left}) {
        const auto split =
            TwoSiteTensor::split_state_avg(std::span(&root, 1U), std::array{1.0}, direction,
                                           {.minimum = 3U,
                                            .maximum = 3U,
                                            .discarded_weight_cutoff = 0.0,
                                            .sector_capacities = &capacity},
                                           1.0e-12, {}, &density);
        const double error = direction == SplitDirection::left_to_right
                                 ? split.left.front().left_isometry_error()
                                 : split.right.front().right_isometry_error();
        INFO(static_cast<int>(direction));
        REQUIRE(error <= 2.0e-12);
        const TwoSiteTensor reconstructed(split.left.front(), split.right.front());
        REQUIRE(block_difference(reconstructed.data(), root.data()) <= 2.0e-12);
    }
}

TEST_CASE("vibemaquis state-averaged split routes blocks to SVD providers and host lanes",
          "[vibemaquis][two-site][state_avg][svd]") {
    // Host providers taking every other block, and the remaining blocks on four host lanes,
    // reproduce the plain state-averaged split exactly.
    class AlternateBlocks final : public DenseFactorizationProvider {
    public:
        [[nodiscard]] bool accepts(std::size_t, std::size_t) const override {
            return (offered_++ % 2U) == 0U;
        }
        [[nodiscard]] DenseSvd svd(const DenseMatrix<double>& input) const override {
            ++decomposed_;
            return dense_svd(input);
        }
        [[nodiscard]] DenseQr qr(DenseMatrix<double> input) const override {
            return dense_qr(std::move(input));
        }
        mutable std::size_t offered_ = 0U, decomposed_ = 0U;
    };
    const std::vector<PG> irreps(4U, PG{0});
    const auto physical = physical_indices(irreps);
    std::vector<TwoSiteTensor> roots;
    for (const auto seed : {0x2468U, 0x1357U}) {
        auto sites = initialize_canonical_mps(physical, ReducedCharge{2, 4, PG{0}}, 8U, 1U, seed);
        roots.emplace_back(sites[1], sites[2]);
    }
    REQUIRE(roots.front().data().size() > 2U);
    const std::array<double, 2U> weights{0.6, 0.4};
    vm::execution::TaskExecutor executor(4U);
    for (const auto direction : {SplitDirection::left_to_right, SplitDirection::right_to_left}) {
        std::array<AlternateBlocks, 2U> storage;
        const std::array<const DenseFactorizationProvider*, 2U> providers{&storage[0], &storage[1]};
        const auto plain = TwoSiteTensor::split_state_avg(
            roots, weights, direction, {.maximum = 1000U, .discarded_weight_cutoff = 0.0}, 1.0e-12);
        const auto routed = TwoSiteTensor::split_state_avg(
            roots, weights, direction, {.maximum = 1000U, .discarded_weight_cutoff = 0.0}, 1.0e-12,
            {.executor = &executor, .factorizations = providers});
        REQUIRE(storage[0].offered_ == roots.front().data().size());
        REQUIRE(storage[0].decomposed_ + storage[1].decomposed_ ==
                (roots.front().data().size() + 1U) / 2U);
        REQUIRE(plain.shared_truncation.retained_multiplets ==
                routed.shared_truncation.retained_multiplets);
        REQUIRE(plain.discarded_weights == routed.discarded_weights);
        for (std::size_t root = 0U; root < roots.size(); ++root) {
            require_same_tensor(plain.left[root], routed.left[root]);
            require_same_tensor(plain.right[root], routed.right[root]);
        }
    }
}

TEST_CASE("vibemaquis state-averaged split rejects zero and preserves tiny positive weights",
          "[vibemaquis][two-site][state_avg][weights]") {
    const std::vector<PG> irreps(4U, PG{0});
    const auto physical = physical_indices(irreps);
    auto sites = initialize_canonical_mps(physical, ReducedCharge{2, 4, PG{0}}, 8U, 1U, 0x2345U);
    const TwoSiteTensor layout(sites[1], sites[2]);
    constexpr std::size_t density_rank_bound = 2U;

    for (const auto direction : {SplitDirection::left_to_right, SplitDirection::right_to_left}) {
        const char* name =
            direction == SplitDirection::left_to_right ? "left-to-right" : "right-to-left";
        auto first = layout.zero_like();
        auto second = layout.zero_like();
        bool initialized = false;
        for (std::size_t block = 0U; block < first.data().size(); ++block) {
            auto& first_values = first.data().blocks()[block].values;
            auto& second_values = second.data().blocks()[block].values;
            const auto extent = direction == SplitDirection::left_to_right ? first_values.rows()
                                                                           : first_values.cols();
            if (extent < 3U)
                continue;
            first_values(0U, 0U) = 1.0;
            if (direction == SplitDirection::left_to_right)
                second_values(1U, 0U) = 1.0;
            else
                second_values(0U, 1U) = 1.0;
            initialized = true;
            break;
        }
        REQUIRE(initialized);
        std::vector<TwoSiteTensor> roots;
        roots.push_back(first.clone());
        roots.push_back(second.clone());
        const TwoSiteTensorOps ops;
        DYNAMIC_SECTION("zero weight is rejected " << name) {
            const std::array<double, 2U> weights{1.0, 0.0};
            REQUIRE_THROWS_WITH(TwoSiteTensor::split_state_avg(
                                    roots, weights, direction,
                                    {.maximum = density_rank_bound, .discarded_weight_cutoff = 0.0},
                                    1.0e-12),
                                Catch::Matchers::StartsWith(
                                    "state-averaged split weights must be finite and positive"));
        }
        DYNAMIC_SECTION("unrepresentable normalized weight is rejected " << name) {
            const std::array<double, 2U> weights{std::numeric_limits<double>::max(),
                                                 std::numeric_limits<double>::denorm_min()};
            REQUIRE_THROWS_WITH(TwoSiteTensor::split_state_avg(
                                    roots, weights, direction,
                                    {.maximum = density_rank_bound, .discarded_weight_cutoff = 0.0},
                                    1.0e-12),
                                Catch::Matchers::StartsWith(
                                    "state-averaged split normalized weight underflowed to zero"));
        }
        DYNAMIC_SECTION("equal maximum weights normalize safely " << name) {
            const std::array<double, 2U> weights{std::numeric_limits<double>::max(),
                                                 std::numeric_limits<double>::max()};
            const auto split = TwoSiteTensor::split_state_avg(
                roots, weights, direction,
                {.maximum = density_rank_bound, .discarded_weight_cutoff = 0.0}, 1.0e-12);
            REQUIRE(split.shared_truncation.bond_dimension <= density_rank_bound);
        }
        DYNAMIC_SECTION("tiny positive weight preserves both roots " << name) {
            constexpr double tiny_weight = 1.0e-28;
            REQUIRE(std::sqrt(tiny_weight) <= 64.0 * std::numeric_limits<double>::epsilon());
            const std::array<double, 2U> weights{1.0, tiny_weight};
            const auto split = TwoSiteTensor::split_state_avg(
                roots, weights, direction,
                {.maximum = density_rank_bound, .discarded_weight_cutoff = 0.0}, 1.0e-12);
            REQUIRE(split.shared_truncation.bond_dimension <= density_rank_bound);
            std::vector<TwoSiteTensor> reconstructed;
            for (std::size_t root = 0U; root < roots.size(); ++root) {
                reconstructed.emplace_back(split.left[root], split.right[root]);
                REQUIRE(block_difference(reconstructed.back().data(), roots[root].data()) <=
                        3.0e-11);
                REQUIRE_THAT(split.discarded_weights[root], WithinAbs(0.0, 1.0e-11));
            }
            for (std::size_t root = 0U; root < roots.size(); ++root)
                for (std::size_t other = 0U; other < roots.size(); ++other)
                    REQUIRE_THAT(ops.dot(reconstructed[root], reconstructed[other]),
                                 WithinAbs(root == other ? 1.0 : 0.0, 2.0e-11));
        }
    }
}

TEST_CASE("vibemaquis left gauge GEMMs match an independent routed scalar oracle",
          "[vibemaquis][two-site][gauge][gemm]") {
    const std::vector<PG> irreps(8U, PG{0});
    auto sites = initialize_canonical_mps(physical_indices(irreps), ReducedCharge{0, 8, PG{0}}, 64U,
                                          3U, 0x1EF76A6EU);
    auto tensor = sites[3].clone();
    tensor.fill_random(0x1EF7U);
    const auto source = tensor.clone();
    const auto original_right = tensor.right_index();

    ReducedBlockMatrix gauge;
    bool non_square = false;
    std::size_t sector_ordinal = 0U;
    for (const auto& sector : source.left_index().sectors()) {
        const std::size_t new_dimension = sector.reduced_dimension + 1U + sector_ordinal % 2U;
        auto& block = gauge.insert_block(sector.charge, sector.charge, new_dimension,
                                         sector.reduced_dimension);
        for (std::size_t column = 0U; column < block.cols(); ++column)
            for (std::size_t row = 0U; row < block.rows(); ++row)
                block(row, column) =
                    (1.0 + static_cast<double>(3U * row + 5U * column + sector_ordinal)) / 17.0;
        non_square = non_square || block.rows() != block.cols();
        ++sector_ordinal;
    }
    REQUIRE(gauge.size() > 1U);
    REQUIRE(non_square);

    tensor.absorb_left_gauge(gauge);
    REQUIRE(same_index(tensor.right_index(), original_right));

    bool nonzero_offset = false;
    bool padded_leading_dimension = false;
    std::map<ReducedCharge, std::size_t> routes;
    for (const auto& route : source.left_product_basis().entries()) {
        const auto* old_left = source.left_index().find(route.right);
        const auto* new_left = tensor.left_index().find(route.right);
        const auto* right = source.right_index().find(route.result);
        const auto* gauge_block = gauge.find_block(route.right, route.right);
        const auto* source_block = source.data().find_block(route.result, route.result);
        const auto* output_block = tensor.data().find_block(route.result, route.result);
        const auto* output_route =
            tensor.left_product_basis().find(route.left, route.right, route.result);
        if (old_left == nullptr || new_left == nullptr || right == nullptr ||
            gauge_block == nullptr || source_block == nullptr || output_block == nullptr ||
            output_route == nullptr)
            continue;
        ++routes[route.result];
        nonzero_offset = nonzero_offset || route.offset != 0U || output_route->offset != 0U;
        padded_leading_dimension = padded_leading_dimension || source_block->ld() > route.extent ||
                                   output_block->ld() > output_route->extent;
        for (std::size_t nl = 0U; nl < new_left->reduced_dimension; ++nl)
            for (std::size_t r = 0U; r < right->reduced_dimension; ++r) {
                double expected = 0.0;
                for (std::size_t ol = 0U; ol < old_left->reduced_dimension; ++ol)
                    expected += (*gauge_block)(nl, ol) *
                                source.element(route.left, route.right, route.result, 0U, ol, r);
                REQUIRE_THAT(tensor.element(route.left, route.right, route.result, 0U, nl, r),
                             WithinAbs(expected, 2.0e-12));
            }
    }
    REQUIRE(std::any_of(routes.begin(), routes.end(),
                        [](const auto& count) { return count.second > 1U; }));
    REQUIRE(nonzero_offset);
    REQUIRE(padded_leading_dimension);
}

TEST_CASE("vibemaquis right gauge GEMMs match an independent block scalar oracle",
          "[vibemaquis][two-site][gauge][gemm]") {
    const std::vector<PG> irreps(8U, PG{0});
    auto sites = initialize_canonical_mps(physical_indices(irreps), ReducedCharge{0, 8, PG{0}}, 64U,
                                          3U, 0x2168767U);
    auto tensor = sites[3].clone();
    tensor.fill_random(0x2168U);
    const auto source = tensor.clone();
    const auto original_left = tensor.left_index();

    ReducedBlockMatrix gauge;
    bool non_square = false;
    std::size_t sector_ordinal = 0U;
    for (const auto& sector : source.right_index().sectors()) {
        const std::size_t new_dimension = sector.reduced_dimension + 1U + sector_ordinal % 2U;
        auto& block = gauge.insert_block(sector.charge, sector.charge, sector.reduced_dimension,
                                         new_dimension);
        for (std::size_t column = 0U; column < block.cols(); ++column)
            for (std::size_t row = 0U; row < block.rows(); ++row)
                block(row, column) =
                    (2.0 + static_cast<double>(7U * row + 3U * column + sector_ordinal)) / 19.0;
        non_square = non_square || block.rows() != block.cols();
        ++sector_ordinal;
    }
    REQUIRE(gauge.size() > 1U);
    REQUIRE(non_square);

    tensor.absorb_right_gauge(gauge);
    REQUIRE(same_index(tensor.left_index(), original_left));

    bool nonzero_offset = false;
    bool padded_leading_dimension = false;
    bool non_square_block_product = false;
    std::map<ReducedCharge, std::size_t> routes;
    for (const auto& route : source.left_product_basis().entries()) {
        const auto* physical = source.physical_index().find(route.left);
        const auto* left = source.left_index().find(route.right);
        const auto* old_right = source.right_index().find(route.result);
        const auto* new_right = tensor.right_index().find(route.result);
        const auto* gauge_block = gauge.find_block(route.result, route.result);
        const auto* source_block = source.data().find_block(route.result, route.result);
        if (physical == nullptr || left == nullptr || old_right == nullptr ||
            new_right == nullptr || gauge_block == nullptr || source_block == nullptr)
            continue;
        ++routes[route.result];
        nonzero_offset = nonzero_offset || route.offset != 0U;
        padded_leading_dimension = padded_leading_dimension || source_block->ld() > route.extent;
        non_square_block_product = non_square_block_product ||
                                   source_block->rows() != source_block->cols() ||
                                   source_block->rows() != gauge_block->cols();
        for (std::size_t p = 0U; p < physical->reduced_dimension; ++p)
            for (std::size_t l = 0U; l < left->reduced_dimension; ++l)
                for (std::size_t nr = 0U; nr < new_right->reduced_dimension; ++nr) {
                    double expected = 0.0;
                    for (std::size_t old = 0U; old < old_right->reduced_dimension; ++old)
                        expected +=
                            source.element(route.left, route.right, route.result, p, l, old) *
                            (*gauge_block)(old, nr);
                    REQUIRE_THAT(tensor.element(route.left, route.right, route.result, p, l, nr),
                                 WithinAbs(expected, 2.0e-12));
                }
    }
    REQUIRE(std::any_of(routes.begin(), routes.end(),
                        [](const auto& count) { return count.second > 1U; }));
    REQUIRE(nonzero_offset);
    REQUIRE(padded_leading_dimension);
    REQUIRE(non_square_block_product);
}

TEST_CASE("vibemaquis gauge validation failures leave tensors unchanged",
          "[vibemaquis][two-site][gauge][validation]") {
    const std::vector<PG> irreps(6U, PG{0});
    auto sites = initialize_canonical_mps(physical_indices(irreps), ReducedCharge{0, 6, PG{0}}, 32U,
                                          2U, 0xA70A1CU);
    auto tensor = sites[2].clone();
    tensor.fill_random(0xA70A1CU);
    const auto original = tensor.clone();

    const ReducedBlockMatrix missing;
    REQUIRE_THROWS_WITH(
        tensor.absorb_left_gauge(missing),
        Catch::Matchers::StartsWith("vibemaquis left gauge has no retained sector"));
    require_same_tensor(tensor, original);
    REQUIRE_THROWS_WITH(
        tensor.absorb_right_gauge(missing),
        Catch::Matchers::StartsWith("vibemaquis right gauge has no retained sector"));
    require_same_tensor(tensor, original);

    const auto& left = tensor.left_index().sectors().front();
    ReducedBlockMatrix invalid_left;
    invalid_left.insert_block(left.charge, left.charge, 1U, left.reduced_dimension + 1U);
    REQUIRE_THROWS_WITH(
        tensor.absorb_left_gauge(invalid_left),
        Catch::Matchers::StartsWith("vibemaquis left gauge does not match MPS left bond"));
    require_same_tensor(tensor, original);

    const auto& right = tensor.right_index().sectors().front();
    ReducedBlockMatrix invalid_right;
    invalid_right.insert_block(right.charge, right.charge, right.reduced_dimension + 1U, 1U);
    REQUIRE_THROWS_WITH(
        tensor.absorb_right_gauge(invalid_right),
        Catch::Matchers::StartsWith("vibemaquis right gauge does not match MPS right bond"));
    require_same_tensor(tensor, original);

    REQUIRE(tensor.left_index().size() > 1U);
    ReducedBlockMatrix off_diagonal;
    off_diagonal.insert_block(tensor.left_index().sectors()[0].charge,
                              tensor.left_index().sectors()[1].charge, 1U, 1U);
    REQUIRE_THROWS_WITH(
        tensor.absorb_left_gauge(off_diagonal),
        Catch::Matchers::StartsWith("vibemaquis left gauge is not charge diagonal"));
    require_same_tensor(tensor, original);

    REQUIRE(tensor.right_index().size() > 1U);
    ReducedBlockMatrix off_diagonal_right;
    off_diagonal_right.insert_block(tensor.right_index().sectors()[0].charge,
                                    tensor.right_index().sectors()[1].charge, 1U, 1U);
    REQUIRE_THROWS_WITH(
        tensor.absorb_right_gauge(off_diagonal_right),
        Catch::Matchers::StartsWith("vibemaquis right gauge is not charge diagonal"));
    require_same_tensor(tensor, original);
}

TEST_CASE("vibemaquis left gauge preserves the opposite bond interface",
          "[vibemaquis][two-site][gauge][sectors]") {
    const LocalAlgebra algebra(PG{0});
    const auto& physical = algebra.physical_index();
    const ReducedCharge vacuum{0, 0, PG{0}};
    const ReducedCharge remote_left{1, 3, PG{0}};
    const ReducedCharge remote_right{1, 3, PG{0}};

    ReducedIndex left;
    left.insert(vacuum, 1U);
    left.insert(remote_left, 1U);
    ReducedIndex right;
    right.insert(vacuum, 1U);
    right.insert(remote_right, 1U);
    MpsTensor tensor(physical, left, right);
    tensor.element(vacuum, vacuum, vacuum, 0U, 0U, 0U) = 2.0;
    tensor.element(vacuum, remote_left, remote_right, 0U, 0U, 0U) = 3.0;

    const auto original_right = tensor.right_index();
    ReducedBlockMatrix gauge;
    auto& block = gauge.insert_block(vacuum, vacuum, 1U, 1U);
    block(0U, 0U) = 4.0;
    tensor.absorb_left_gauge(gauge);

    REQUIRE(tensor.left_index().find(remote_left) == nullptr);
    REQUIRE(same_index(tensor.right_index(), original_right));
    REQUIRE(tensor.right_index().find(remote_right) != nullptr);
    REQUIRE_THAT(tensor.element(vacuum, vacuum, vacuum, 0U, 0U, 0U), WithinAbs(8.0, 1.0e-14));
    REQUIRE_THAT(std::as_const(tensor).element(vacuum, vacuum, remote_right, 0U, 0U, 0U),
                 WithinAbs(0.0, 1.0e-14));
    REQUIRE(same_index(tensor.clone().right_index(), original_right));
    REQUIRE(same_index(tensor.zero_like().right_index(), original_right));

    ReducedIndex previous_left;
    previous_left.insert(vacuum, 1U);
    MpsTensor previous(physical, previous_left, tensor.left_index());
    previous.element(vacuum, vacuum, vacuum, 0U, 0U, 0U) = 1.0;
    const auto merged = TwoSiteTensor(previous, tensor);
    REQUIRE(same_index(merged.right_index(), original_right));
    REQUIRE(merged.right_index().find(remote_right) != nullptr);
    REQUIRE(same_index(merged.clone().right_index(), original_right));
    REQUIRE(same_index(merged.zero_like().right_index(), original_right));

    MpsTensor next(physical, original_right, original_right);
    next.element(vacuum, vacuum, vacuum, 0U, 0U, 0U) = 1.0;
    next.element(vacuum, remote_right, remote_right, 0U, 0U, 0U) = 1.0;
    auto split = TwoSiteTensor(previous, tensor)
                     .split_l2r({.maximum = 1000U, .discarded_weight_cutoff = 0.0});
    REQUIRE(same_index(split.right.right_index(), original_right));
    propagate_outward_l2r(split, next);
    REQUIRE(same_index(split.right.right_index(), next.left_index()));
    REQUIRE(same_index(next.right_index(), original_right));
    const auto next_merged = TwoSiteTensor(split.right, next);
    REQUIRE(same_index(next_merged.right_index(), original_right));
    REQUIRE(same_index(next_merged.clone().right_index(), original_right));
    REQUIRE(same_index(next_merged.zero_like().right_index(), original_right));
}

TEST_CASE("vibemaquis right gauge preserves the opposite bond interface",
          "[vibemaquis][two-site][gauge][sectors]") {
    const LocalAlgebra algebra(PG{0});
    const auto& physical = algebra.physical_index();
    const ReducedCharge vacuum{0, 0, PG{0}};
    const ReducedCharge remote_left{1, 3, PG{0}};
    const ReducedCharge remote_right{1, 3, PG{0}};

    ReducedIndex left;
    left.insert(vacuum, 1U);
    left.insert(remote_left, 1U);
    ReducedIndex right;
    right.insert(vacuum, 1U);
    right.insert(remote_right, 1U);
    MpsTensor tensor(physical, left, right);
    tensor.element(vacuum, vacuum, vacuum, 0U, 0U, 0U) = 2.0;
    tensor.element(vacuum, remote_left, remote_right, 0U, 0U, 0U) = 3.0;

    const auto original_left = tensor.left_index();
    ReducedBlockMatrix gauge;
    auto& block = gauge.insert_block(vacuum, vacuum, 1U, 1U);
    block(0U, 0U) = 5.0;
    tensor.absorb_right_gauge(gauge);

    REQUIRE(tensor.right_index().find(remote_right) == nullptr);
    REQUIRE(same_index(tensor.left_index(), original_left));
    REQUIRE(tensor.left_index().find(remote_left) != nullptr);
    REQUIRE_THAT(tensor.element(vacuum, vacuum, vacuum, 0U, 0U, 0U), WithinAbs(10.0, 1.0e-14));
    REQUIRE_THAT(std::as_const(tensor).element(vacuum, remote_left, vacuum, 0U, 0U, 0U),
                 WithinAbs(0.0, 1.0e-14));
    REQUIRE(same_index(tensor.clone().left_index(), original_left));
    REQUIRE(same_index(tensor.zero_like().left_index(), original_left));

    ReducedIndex next_right;
    next_right.insert(vacuum, 1U);
    MpsTensor next(physical, tensor.right_index(), next_right);
    next.element(vacuum, vacuum, vacuum, 0U, 0U, 0U) = 1.0;
    auto split =
        TwoSiteTensor(tensor, next).split_r2l({.maximum = 1000U, .discarded_weight_cutoff = 0.0});
    REQUIRE(same_index(split.left.left_index(), original_left));

    MpsTensor previous(physical, original_left, original_left);
    previous.element(vacuum, vacuum, vacuum, 0U, 0U, 0U) = 1.0;
    previous.element(vacuum, remote_left, remote_left, 0U, 0U, 0U) = 1.0;
    propagate_outward_r2l(split, previous);
    REQUIRE(same_index(previous.right_index(), split.left.left_index()));
    REQUIRE(same_index(previous.left_index(), original_left));
    const auto previous_merged = TwoSiteTensor(previous, split.left);
    REQUIRE(same_index(previous_merged.left_index(), original_left));
    REQUIRE(same_index(previous_merged.clone().left_index(), original_left));
    REQUIRE(same_index(previous_merged.zero_like().left_index(), original_left));
}

TEST_CASE("vibemaquis global multiplet truncation has deterministic ties and weight",
          "[vibemaquis][two-site][svd][truncation]") {
    const std::vector<vibemaquis::PG> irreps(4U, vibemaquis::PG{0});
    auto sites = initialize_canonical_mps(physical_indices(irreps),
                                          ReducedCharge{0, 4, vibemaquis::PG{0}}, 5U, 1U, 9917U);
    TwoSiteTensor tensor(sites[1], sites[2]);
    std::vector<std::pair<ReducedBlock*, std::size_t>> diagonal;
    for (auto& block : tensor.data().blocks()) {
        block.values.fill(0.0);
        for (std::size_t i = 0; i < std::min(block.values.rows(), block.values.cols()); ++i)
            diagonal.emplace_back(&block, i);
    }
    REQUIRE(diagonal.size() >= 4U);
    std::set<ReducedCharge> populated_sectors;
    for (std::size_t i = 0; i < diagonal.size(); ++i) {
        diagonal[i].first->values(diagonal[i].second, diagonal[i].second) =
            5.0 / static_cast<double>(i + 1U);
        populated_sectors.insert(diagonal[i].first->source);
    }
    REQUIRE(populated_sectors.size() >= 2U);

    const auto l2r = tensor.split_l2r({.maximum = 1U, .discarded_weight_cutoff = 0.0});
    const auto l2r_repeat = tensor.split_l2r({.maximum = 1U, .discarded_weight_cutoff = 0.0});
    const auto r2l = tensor.split_r2l({.maximum = 1U, .discarded_weight_cutoff = 0.0});
    REQUIRE(l2r.truncation.bond_dimension == 1U);
    REQUIRE(r2l.truncation.bond_dimension == 1U);
    REQUIRE(l2r.truncation.retained_multiplets == l2r_repeat.truncation.retained_multiplets);
    REQUIRE(l2r.truncation.discarded_weight > 0.0);
    REQUIRE(r2l.truncation.discarded_weight > 0.0);
    REQUIRE(l2r.truncation.discarded_fraction > 0.0);
    REQUIRE(r2l.truncation.discarded_fraction > 0.0);
    REQUIRE(l2r.truncation.retained_multiplets.size() == 1U);
    REQUIRE(r2l.truncation.retained_multiplets.size() == 1U);
    // More than one populated charge sector entered the global selection, but
    // D=1 retains only one reduced multiplet: this is genuine sector removal,
    // not merely trimming a zero singular-value tail.
    REQUIRE(populated_sectors.contains(l2r.truncation.retained_multiplets.front().charge));
    REQUIRE(populated_sectors.contains(r2l.truncation.retained_multiplets.front().charge));
    REQUIRE(l2r.left.left_isometry_error() <= 2.0e-13);
    REQUIRE(r2l.right.right_isometry_error() <= 2.0e-13);
}

TEST_CASE("vibemaquis dense factor materialization handles one key and zero filtering",
          "[vibemaquis][two-site][factor-materialization][threads]") {
    const LocalAlgebra algebra(PG{0});
    const std::array<ReducedIndex, 2U> physical{algebra.physical_index(), algebra.physical_index()};
    auto sites = initialize_canonical_mps(physical, ReducedCharge{0, 0, PG{0}}, 1U, 0U, 0xFA7U);
    const TwoSiteTensor shape(sites[0], sites[1]);
    MpoTensor identity;
    identity.left_spins = {{0, 0}};
    identity.right_spins = {{0, 0}};
    identity.entries = {{0U, 0U, LocalOperatorKind::identity, 1.0}};
    const auto left = Boundary::identity(shape.left_index());
    const auto right = Boundary::identity(shape.right_index());

    const Su2TwoSiteProblem serial(shape, left, right, identity, identity, algebra, algebra);
    REQUIRE(serial.contraction_factors().size() == 1U);
    REQUIRE(serial.contraction_factors()[0].left_assembly() == nullptr);
    REQUIRE(serial.contraction_factors()[0].right_assembly() == nullptr);
    REQUIRE(serial.contraction_factors()[0].input_block == 0U);
    REQUIRE(serial.contraction_factors()[0].output_block == 0U);
    REQUIRE(serial.contraction_factors()[0].left.rows() == 1U);
    REQUIRE(serial.contraction_factors()[0].left.cols() == 1U);
    REQUIRE(serial.contraction_factors()[0].right.rows() == 1U);
    REQUIRE(serial.contraction_factors()[0].right.cols() == 1U);
    auto executor = std::make_shared<vm::execution::TaskExecutor>(4U);
    const Su2TwoSiteProblem parallel(shape, left, right, identity, identity, algebra, algebra,
                                     EnvironmentCompilationControl{executor});
    REQUIRE(parallel.contraction_factors().size() == 1U);
    REQUIRE(parallel.contraction_factors()[0].input_block ==
            serial.contraction_factors()[0].input_block);
    REQUIRE(parallel.contraction_factors()[0].output_block ==
            serial.contraction_factors()[0].output_block);
    REQUIRE(mixed_close(serial.contraction_factors()[0].left(0U, 0U),
                        parallel.contraction_factors()[0].left(0U, 0U)));
    REQUIRE(mixed_close(serial.contraction_factors()[0].right(0U, 0U),
                        parallel.contraction_factors()[0].right(0U, 0U)));

    auto cancelling = identity;
    cancelling.entries.push_back({0U, 0U, LocalOperatorKind::identity, -1.0});
    const Su2TwoSiteProblem filtered(shape, left, right, cancelling, identity, algebra, algebra,
                                     EnvironmentCompilationControl{executor});
    REQUIRE(filtered.contraction_factors().empty());
    REQUIRE(filtered.statistics().nfactors == 0U);
}

TEST_CASE("vibemaquis two-site compilation filters supported zero factors",
          "[vibemaquis][two-site][factor-materialization][zero]") {
    const LocalAlgebra algebra(PG{0});
    const auto& physical = algebra.physical_index();
    const ReducedCharge vacuum{0, 0, PG{0}};
    const ReducedCharge single{1, 1, PG{0}};
    const ReducedCharge triplet_pair{2, 2, PG{0}};

    ReducedIndex outer_left;
    outer_left.insert(single, 1U);
    ReducedIndex middle;
    middle.insert(triplet_pair, 1U);
    ReducedIndex outer_right;
    outer_right.insert(triplet_pair, 1U);
    MpsTensor left_site(physical, outer_left, middle);
    MpsTensor right_site(physical, middle, outer_right);
    left_site.element(single, single, triplet_pair, 0U, 0U, 0U) = 1.0;
    right_site.element(vacuum, triplet_pair, triplet_pair, 0U, 0U, 0U) = 1.0;
    const TwoSiteTensor shape(left_site, right_site);
    REQUIRE(frobenius_norm(shape.data()) > 0.0);
    REQUIRE(shape.left_product_basis().find(single, single, triplet_pair) != nullptr);

    MpoTensor filtered_left;
    filtered_left.left_spins = {{2, 0}};
    filtered_left.right_spins = {{2, 0}};
    filtered_left.entries = {{0U, 0U, LocalOperatorKind::identity, 0.0},
                             {0U, 0U, LocalOperatorKind::flip_flat, 1.0}};
    MpoTensor identity_right;
    identity_right.left_spins = {{2, 0}};
    identity_right.right_spins = {{2, 0}};
    identity_right.entries = {{0U, 0U, LocalOperatorKind::identity, 1.0}};

    REQUIRE(mod_coupling(1, 1, 2, 2, 2, 2, 1, 1, 2) == 0.0);
    REQUIRE(detail::task_recoupling(filtered_left, filtered_left.entries[1],
                                    algebra[LocalOperatorKind::flip_flat], single, triplet_pair,
                                    single, triplet_pair) == 0.0);

    const Su2TwoSiteProblem filtered(shape, Boundary::identity(shape.left_index()),
                                     Boundary::identity(shape.right_index()), filtered_left,
                                     identity_right, algebra, algebra);
    REQUIRE(filtered.contraction_factors().empty());
    const auto zero_authority = shape.zero_like();
    REQUIRE(block_difference(filtered.apply(shape).data(), zero_authority.data()) == 0.0);
}

TEST_CASE("pair-coupled two-site recoupling equals the explicit Clebsch-Gordan basis overlap",
          "[vibemaquis][two-site][su2]") {
    // <((L,pL)M,(pR,R)M)0 | ((pL,pR)J,(L,R)J)0> summed over magnetic components with the
    // test-only Racah Clebsch--Gordan coefficients; independent of any 9j routine. The left
    // site couples its bond before its physical spin, as the MPS site tensors do.
    namespace ref = vm::test_reference::su2;
    const auto tri = [](int a, int b, int c) { return ref::tri(a, b, c); };
    std::size_t checked = 0U;
    for (int pl = 0; pl <= 1; ++pl)
        for (int pr = 0; pr <= 1; ++pr)
            for (int l = 0; l <= 6; ++l)
                for (int r = 0; r <= 6; ++r)
                    for (int m = 0; m <= 8; ++m) {
                        if (!tri(pl, l, m) || !tri(pr, r, m))
                            continue;
                        for (int j = 0; j <= 2; ++j) {
                            if (!tri(pl, pr, j) || !tri(l, r, j))
                                continue;
                            long double overlap = 0.0L;
                            for (int a = -pl; a <= pl; a += 2)
                                for (int b = -l; b <= l; b += 2)
                                    for (int c = -pr; c <= pr; c += 2)
                                        for (int d = -r; d <= r; d += 2) {
                                            const int mu = a + b;
                                            const int nu = a + c;
                                            if (mu + c + d != 0)
                                                continue;
                                            overlap += ref::cg(l, b, pl, a, m, mu) *
                                                       ref::cg(pr, c, r, d, m, -mu) *
                                                       ref::cg(m, mu, m, -mu, 0, 0) *
                                                       ref::cg(pl, a, pr, c, j, nu) *
                                                       ref::cg(l, b, r, d, j, -nu) *
                                                       ref::cg(j, nu, j, -nu, 0, 0);
                                        }
                            CAPTURE(pl, l, pr, r, m, j);
                            REQUIRE(std::abs(static_cast<double>(overlap) -
                                             vibemaquis::su2_pair_recoupling_coefficient(
                                                 pl, l, pr, r, m, j)) <=
                                    1e-12); // numeric-literal: tolerance
                            ++checked;
                        }
                    }
    REQUIRE(checked == 66U);
}
