#include "../../reference/su2_pinned_reference.hpp"
#include "dmrg/symmetry/wigner.hpp"

#include <cstddef>

namespace tested_wigner = vibemaquis;

#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <thread>
#include <vector>

namespace {

namespace reference = vm::test_reference::su2;

void check_close(long double actual, long double expected) {
    CHECK(std::abs(actual - expected) <= 1.0e-13L);
}

} // namespace

TEST_CASE("libwignernj adapter exhaustively preserves the retained small-j domain", "[wigner]") {
    for (int a = 0; a <= 4; ++a) {
        for (int b = 0; b <= 4; ++b) {
            for (int c = 0; c <= 4; ++c) {
                for (int d = 0; d <= 4; ++d) {
                    for (int e = 0; e <= 4; ++e) {
                        for (int f = 0; f <= 4; ++f) {
                            check_close(tested_wigner::wigner_6j(a, b, c, d, e, f),
                                        reference::wigner_6j(a, b, c, d, e, f));
                        }
                    }
                }
            }
        }
    }

    for (int a = 0; a <= 3; ++a) {
        for (int b = 0; b <= 3; ++b) {
            for (int c = 0; c <= 3; ++c) {
                for (int d = 0; d <= 3; ++d) {
                    for (int e = 0; e <= 3; ++e) {
                        for (int f = 0; f <= 3; ++f) {
                            for (int g = 0; g <= 3; ++g) {
                                for (int h = 0; h <= 3; ++h) {
                                    for (int i = 0; i <= 3; ++i) {
                                        check_close(
                                            tested_wigner::wigner_9j(a, b, c, d, e, f, g, h, i),
                                            reference::wigner_9j(a, b, c, d, e, f, g, h, i));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

TEST_CASE("libwignernj adapter cleans up state when worker threads exit", "[wigner][cleanup]") {
    constexpr std::size_t nthreads = 32;
    std::array<long double, nthreads> values{};
    std::vector<std::thread> threads;
    threads.reserve(nthreads);

    for (std::size_t index = 0; index < nthreads; ++index) {
        threads.emplace_back([index, &values] {
            long double value = 0.0L;
            for (int repeat = 0; repeat < 100; ++repeat) {
                value += tested_wigner::wigner_6j(2, 2, 2, 2, 2, 2);
                value += tested_wigner::wigner_9j(2, 2, 2, 2, 2, 2, 2, 2, 2);
            }
            values[index] = value;
        });
    }
    for (std::thread& thread : threads) {
        thread.join();
    }

    for (const long double value : values) {
        CHECK(std::isfinite(value));
    }
}

TEST_CASE("libwignernj adapter preserves selection-rule and invalid-input zeros", "[wigner]") {
    CHECK(tested_wigner::wigner_6j(-1, 1, 0, 1, 1, 0) == 0.0L);
    CHECK(tested_wigner::wigner_6j(1, 1, 1, 1, 1, 1) == 0.0L);
    CHECK(tested_wigner::wigner_9j(-1, 1, 0, 1, 1, 0, 0, 0, 0) == 0.0L);
    CHECK(tested_wigner::wigner_9j(1, 1, 1, 1, 1, 1, 1, 1, 1) == 0.0L);
}

TEST_CASE("libwignernj adapter preserves larger-j values", "[wigner]") {
    check_close(tested_wigner::wigner_6j(20, 20, 20, 20, 20, 20), -0.0029191867806092103L);
}
