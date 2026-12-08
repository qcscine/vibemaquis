#include "dmrg/tensor/split_factorization.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace vibemaquis;
int failures = 0;
void expect(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "failed: %s\n", what);
        ++failures;
    }
}

// Exercise device scheduling without CUDA/NCCL sharing the workstation's single GPU.
struct Provider final : DenseFactorizationProvider {
    bool fail = false;
    bool accepts(std::size_t rows, std::size_t cols) const override {
        return std::min(rows, cols) >= 3U;
    }
    DenseSvd svd(const DenseMatrix<double>& matrix) const override {
        if (fail)
            throw std::runtime_error("non-root SVD failure");
        return dense_svd(matrix);
    }
    DenseQr qr(DenseMatrix<double> matrix) const override { return dense_qr(std::move(matrix)); }
};

bool identical(std::span<const double> left, std::span<const double> right) {
    return left.size() == right.size() &&
           (left.empty() || std::memcmp(left.data(), right.data(), left.size_bytes()) == 0);
}

void run(vm::execution::Communicator& ranks) {
    std::vector<DenseMatrix<double>> matrices;
    for (std::size_t b = 0U; b < 16U; ++b) {
        const auto rows = b < 6U ? 1U + b / 2U : 4U + b / 2U;
        DenseMatrix<double> m(rows, rows + 1U);
        for (std::size_t c = 0U; c < m.cols(); ++c)
            for (std::size_t r = 0U; r < m.rows(); ++r)
                m(r, c) = r == c ? double(r + b + 1U) : 0.125 * double(r + c + 1U);
        matrices.push_back(std::move(m));
    }
    const auto shape = [&](std::size_t b) {
        return std::pair{matrices[b].rows(), matrices[b].cols()};
    };
    const auto input = [&](std::size_t b, const auto& use) { use(matrices[b]); };
    const auto digest = [&](std::size_t b) {
        return detail::split_input_digest({matrices[b].data(), matrices[b].size()});
    };
    const auto select_all = [](std::span<DenseSvd> factors) {
        std::vector<std::vector<std::size_t>> selected(factors.size());
        for (std::size_t b = 0U; b < factors.size(); ++b) {
            selected[b].resize(factors[b].singular.size());
            std::iota(selected[b].begin(), selected[b].end(), 0U);
        }
        return selected;
    };
    std::array<Provider, 2U> providers;
    const std::array<const DenseFactorizationProvider*, 2U> on{&providers[0], &providers[1]};
    // Unequal lane counts must still yield the same global assignment on every rank.
    vm::execution::TaskExecutor executor(1U + ranks.rank());
    for (const bool host_only : {false, true}) {
        const auto devices = host_only ? std::span<const DenseFactorizationProvider* const>{}
                                       : std::span<const DenseFactorizationProvider* const>(on);
        std::vector<DenseSvd> reference(matrices.size()), factors(matrices.size());
        std::vector<std::uint64_t> calls(matrices.size());
        const auto svd = [](std::size_t, const DenseMatrix<double>& m,
                            const DenseFactorizationProvider* p) {
            return p == nullptr ? dense_svd(m) : p->svd(m);
        };
        (void)detail::factorize_split(reference, {.executor = &executor, .factorizations = devices},
                                      shape, digest, input, svd, select_all);
        // Also exercise one-sided and scalar-only factors as used by state-average/density splits.
        for (const unsigned mode : {0U, 1U, 2U}) {
            std::fill(calls.begin(), calls.end(), 0U);
            const auto counted = [&](std::size_t b, const DenseMatrix<double>& m,
                                     const DenseFactorizationProvider* p) {
                ++calls[b];
                auto result = svd(b, m, p);
                if (mode > 0U)
                    result.vt = {};
                if (mode > 1U)
                    result.u = {};
                return result;
            };
            (void)detail::factorize_split(
                factors, {.executor = &executor, .factorizations = devices, .ranks = &ranks}, shape,
                digest, input, counted, select_all);
            std::vector<std::uint64_t> all_calls(calls.size() * ranks.size());
            ranks.gather(std::as_bytes(std::span(calls)),
                         std::as_writable_bytes(std::span(all_calls)));
            for (std::size_t b = 0U; b < factors.size(); ++b) {
                std::uint64_t total = 0U;
                for (std::size_t r = 0U; r < ranks.size(); ++r)
                    total += all_calls[r * calls.size() + b];
                expect(total == 1U, "each block factorizes exactly once across ranks");
                const auto& a = factors[b];
                const auto& e = reference[b];
                expect(identical(a.singular, e.singular),
                       "singular values equal the serial run bitwise");
                expect(a.u.rows() == (mode > 1U ? 0U : e.u.rows()) &&
                           a.u.cols() == (mode > 1U ? 0U : e.u.cols()) &&
                           a.vt.rows() == (mode > 0U ? 0U : e.vt.rows()) &&
                           a.vt.cols() == (mode > 0U ? 0U : e.vt.cols()),
                       "factor extents reach every rank");
                if (mode < 2U)
                    expect(identical({a.u.data(), a.u.size()}, {e.u.data(), e.u.size()}),
                           "U equals the serial run bitwise");
                if (mode == 0U)
                    expect(identical({a.vt.data(), a.vt.size()}, {e.vt.data(), e.vt.size()}),
                           "Vt equals the serial run bitwise");
            }
            expect(mode != 0U || std::ranges::any_of(calls, [](auto n) { return n != 0U; }),
                   "every rank factorizes some blocks");
        }
    }
    std::vector<DenseSvd> factors(matrices.size());
    for (const unsigned mode : {0U, 1U, 2U, 3U}) {
        for (auto& provider : providers)
            provider.fail = mode == 0U && ranks.rank() == 1U;
        bool threw = false;
        try {
            (void)detail::factorize_split(
                factors, {.executor = &executor, .factorizations = on, .ranks = &ranks}, shape,
                [&](std::size_t b) {
                    if (b == 0U && ranks.rank() == 1U) {
                        if (mode == 2U)
                            return digest(b) + 1U;
                    }
                    return digest(b);
                },
                [&](std::size_t b, const auto& use) {
                    if (mode == 1U && ranks.rank() == 1U)
                        throw std::runtime_error("non-root input failure");
                    input(b, use);
                },
                [&](std::size_t b, const DenseMatrix<double>& m,
                    const DenseFactorizationProvider* p) {
                    if (mode == 3U && b < 4U && ranks.rank() == 1U)
                        throw std::runtime_error("non-root host failure");
                    return p == nullptr ? dense_svd(m) : p->svd(m);
                },
                select_all);
        } catch (const std::runtime_error& e) {
            threw = true;
            const std::string message(e.what());
            const auto expected = mode == 2U           ? "different split inputs"
                                  : ranks.rank() == 0U ? "failed on another rank"
                                  : mode == 0U         ? "non-root SVD failure"
                                  : mode == 1U         ? "non-root input failure"
                                                       : "non-root host failure";
            expect(message.find(expected) != std::string::npos,
                   "failure context survives on each rank");
        }
        expect(threw, "all ranks terminate after a non-root failure or input mismatch");
        ranks.barrier(); // proves both ranks left the failed split without a pending collective
    }
    // Empty splits still agree and exchange without special payloads.
    factors.clear();
    (void)detail::factorize_split(
        factors, {.ranks = &ranks}, shape, digest, input,
        [](std::size_t, const DenseMatrix<double>& m, const DenseFactorizationProvider*) {
            return dense_svd(m);
        },
        select_all);
}
} // namespace

int main(int argc, char** argv) {
    auto* ranks = vm::execution::initialize_world(argc, argv);
    if (ranks == nullptr)
        return 1;
    try {
        run(*ranks);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "unexpected split failure: %s\n", e.what());
        vm::execution::abort_world(1);
        return 1;
    }
    const bool passed = ranks->all(failures == 0);
    vm::execution::finalize_world();
    return passed ? 0 : 1;
}
