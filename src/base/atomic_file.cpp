#include "base/atomic_file.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

namespace vm::base {
namespace {

// Short hidden names: ".vm-" and 16 hex digits from a per-process random start.
std::string candidate_name() {
    static std::atomic<std::uint64_t> next{(std::uint64_t{std::random_device{}()} << 32U) ^
                                           std::random_device{}()};
    constexpr char digits[] = "0123456789abcdef";
    auto value = next.fetch_add(1U, std::memory_order_relaxed);
    std::string name = ".vm-0000000000000000";
    for (std::size_t i = 0U; i < 16U; ++i) {
        name[name.size() - 1U - i] = digits[value & 0xfU];
        value >>= 4U;
    }
    return name;
}

} // namespace

AtomicFile::AtomicFile(std::filesystem::path target) : target_(std::move(target)) {
    const auto name = target_.filename();
    if (name.empty() || name == "." || name == "..")
        throw std::runtime_error("atomic output target has no valid filename: " + target_.string());
    auto parent = target_.parent_path();
    if (parent.empty())
        parent = ".";
    std::error_code error;
    if (!std::filesystem::is_directory(parent, error))
        throw std::runtime_error("cannot open atomic output parent " + parent.string() + " for " +
                                 target_.string() + ": " + error.message());
    for (unsigned attempt = 0U; attempt < 128U && !pending_; ++attempt) {
        temporary_ = parent / candidate_name();
        if (std::filesystem::exists(temporary_, error))
            continue;
        if (!std::ofstream(temporary_, std::ios::binary).is_open())
            throw std::runtime_error("cannot create atomic temporary for " + target_.string() +
                                     ": " + temporary_.string());
        pending_ = true;
    }
    if (!pending_)
        throw std::runtime_error("cannot find an unused atomic temporary name for " +
                                 target_.string());
}

AtomicFile::AtomicFile(AtomicFile&& other) noexcept
    : target_(std::move(other.target_)), temporary_(std::move(other.temporary_)),
      pending_(std::exchange(other.pending_, false)) {}

AtomicFile& AtomicFile::operator=(AtomicFile&& other) noexcept {
    if (this == &other)
        return *this;
    discard();
    target_ = std::move(other.target_);
    temporary_ = std::move(other.temporary_);
    pending_ = std::exchange(other.pending_, false);
    return *this;
}

AtomicFile::~AtomicFile() {
    discard();
}

void AtomicFile::commit() {
    if (!pending_)
        throw std::logic_error("atomic temporary is not owned: output " + target_.string());
    std::error_code error;
    std::filesystem::rename(temporary_, target_, error);
    if (error)
        throw std::runtime_error("cannot atomically replace output " + target_.string() + ": " +
                                 error.message());
    pending_ = false;
}

void AtomicFile::discard() noexcept {
    if (std::exchange(pending_, false)) {
        std::error_code ignored;
        std::filesystem::remove(temporary_, ignored);
    }
}

} // namespace vm::base
