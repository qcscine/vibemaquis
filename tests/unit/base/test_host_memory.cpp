#include "base/host_memory.hpp"
#include "base/text.hpp"

#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <string>
#include <vector>

TEST_CASE("current memory counts what this process touches", "[base][memory]") {
    const auto before = vm::base::current_memory();
    REQUIRE(before > 0U);
    std::vector<char> touched(std::size_t{256U} << 20U, 1);
    // Publish the buffer so the optimizer cannot elide the allocation (Clang 17 did).
    asm volatile("" : : "r"(touched.data()) : "memory");
    CHECK(vm::base::current_memory() >= before + (std::size_t{128U} << 20U));
    CHECK(touched.back() == 1);
}

TEST_CASE("host memory reports this process and the host", "[base][memory]") {
    CHECK(vm::base::gb(1'500'000'000U) == "1.500 GB");
    const auto text = vm::base::host_memory();
    CHECK(text.starts_with("resident "));
#if defined(__linux__)
    CHECK(text.find(" available on the host") != std::string::npos);
#endif
}

TEST_CASE("message numbers keep integers whole and floats exact and short", "[base][text]") {
    CHECK(vm::base::text(std::size_t{18446744073709551615U}) == "18446744073709551615");
    CHECK(vm::base::text(-3) == "-3");
    CHECK(vm::base::text(1.0e-14) == "1e-14");
    CHECK(vm::base::text(0.1) == "0.1");
    CHECK(vm::base::text(2.0) == "2");
    CHECK(vm::base::text(-2756.5650862155) == "-2756.5650862155");
}
