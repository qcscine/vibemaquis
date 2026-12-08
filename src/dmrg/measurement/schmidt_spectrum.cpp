#include "dmrg/api/operation_timing.hpp"
#include "dmrg/backend/engine.hpp"
#include "dmrg/runtime/execution_guard.hpp"
#include "dmrg/tensor/wf_state.hpp"
#include "execution/task_executor.hpp"
#include "linalg/blas_threads.hpp"
#include "linalg/dense_factorization.hpp"
#include "linalg/shared_factorization.hpp"
#include "vibemaquis/dmrg.hpp"

#include <cmath>
#include <cstddef>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace vibemaquis {

std::vector<SchmidtSpectrum> schmidt_spectrum(const WF& wavefunction, const Execution& execution) {
    dmrg_detail::OperationScope operation(OperationPhase::measurements);
    const auto snapshot = detail::WFAccess::snapshot(wavefunction);
    if (!snapshot)
        throw std::invalid_argument("Schmidt spectrum requires a valid retained wavefunction");
    const dmrg_detail::MeasurementLease lease(snapshot.measurement_mutex());
    if (!lease.acquired())
        throw std::runtime_error("wavefunction is already being measured");
    const auto* retained = std::get_if<dmrg_detail::Su2RetainedState>(&snapshot.state());
    if (retained == nullptr)
        throw std::invalid_argument("Schmidt spectrum requires a retained SU2 state");
    std::vector<MpsTensor> sites;
    for (const auto& site : retained->sites) {
        for (const auto& block : site.data().blocks())
            for (std::size_t i = 0U; i < block.values.size(); ++i)
                if (!std::isfinite(block.values.data()[i]))
                    throw std::runtime_error("Schmidt spectrum requires finite tensor values");
        sites.push_back(site.clone());
    }
    std::unique_ptr<vm::execution::TaskExecutor> executor;
    if (const auto threads = vm::execution::resolve_cpu_threads(execution.cpu_threads);
        threads > 1U)
        executor = std::make_unique<vm::execution::TaskExecutor>(threads);
    const vm::linalg::SingleThreadedBlas single_threaded_blas;
    auto engine = make_engine(execution);
    const auto providers = engine->factorization_providers();
    for (std::size_t site = sites.size(); site-- > 1U;) {
        auto gauge = sites[site].right_normalize(executor.get(), providers);
        sites[site - 1U].absorb_right_gauge(gauge, executor.get());
    }
    const auto norm = sites.front().norm();
    if (!std::isfinite(norm) || !(norm > 0.0))
        throw std::runtime_error("Schmidt spectrum requires a finite nonzero norm");
    sites.front().scale(1.0 / norm);
    std::vector<SchmidtSpectrum> result;
    for (std::size_t cut = 0U; cut + 1U < sites.size(); ++cut) {
        const auto gauge = sites[cut].left_normalize(executor.get(), providers);
        const auto blocks = gauge.blocks();
        std::vector<DenseSvd> factors(blocks.size());
        std::vector<std::size_t> order(blocks.size());
        std::iota(order.begin(), order.end(), 0U);
        (void)factorize_shared(
            order, providers, executor.get(),
            [&](std::size_t i) {
                return std::pair{blocks[i].values.rows(), blocks[i].values.cols()};
            },
            [&](std::size_t i, const DenseFactorizationProvider* provider) {
                factors[i] = provider != nullptr ? provider->svd(blocks[i].values)
                                                 : dense_svd(blocks[i].values);
            });
        double total = 0.0;
        for (const auto& factor : factors)
            for (const double sigma : factor.singular) {
                if (!std::isfinite(sigma) || sigma < 0.0)
                    throw std::runtime_error("Schmidt factorization returned an invalid value");
                total = std::fma(sigma, sigma, total);
            }
        if (!std::isfinite(total) || !(total > 0.0))
            throw std::runtime_error("Schmidt factorization requires a finite nonzero norm");
        SchmidtSpectrum spectrum;
        for (const auto& sector : retained->sites[cut].right_index().sectors()) {
            const auto& charge = sector.charge;
            SchmidtSector output{
                charge.spin_twice, charge.particle_number, charge.point_group.irrep + 1, {}};
            const auto degeneracy = static_cast<std::size_t>(charge.spin_twice + 1);
            for (std::size_t b = 0U; b < blocks.size(); ++b)
                if (blocks[b].source == charge)
                    for (const double sigma : factors[b].singular) {
                        // Truncation uses sigma^2 per multiplet; p = sigma^2 / ((2S+1)*total).
                        const double p = (sigma * sigma / total) / static_cast<double>(degeneracy);
                        output.weights.push_back(p);
                        if (p > 0.0)
                            spectrum.entropy -= static_cast<double>(degeneracy) * p * std::log(p);
                    }
            // QR can remove redundant directions; retain their stored dimensions as zero weights.
            output.weights.resize(sector.reduced_dimension, 0.0);
            spectrum.reduced_dim += sector.reduced_dimension;
            spectrum.full_dim += degeneracy * sector.reduced_dimension;
            spectrum.sectors.push_back(std::move(output));
        }
        result.push_back(std::move(spectrum));
        sites[cut + 1U].absorb_left_gauge(gauge, executor.get());
    }
    return result;
}

} // namespace vibemaquis
