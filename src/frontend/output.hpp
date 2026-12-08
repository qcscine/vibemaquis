#pragma once

#include "frontend/configuration.hpp"

#include <cstddef>
#include <cstdio>
#include <memory>
#include <optional>
#include <string_view>

namespace vm::frontend {
namespace detail {

[[nodiscard]] std::optional<std::size_t>
normalize_peak_host_rss_bytes(long long maximum_rss, bool reported_in_bytes) noexcept;

class AtomicOutput {
public:
    explicit AtomicOutput(const std::filesystem::path& path);
    AtomicOutput(const AtomicOutput&) = delete;
    AtomicOutput& operator=(const AtomicOutput&) = delete;
    AtomicOutput(AtomicOutput&&) noexcept;
    AtomicOutput& operator=(AtomicOutput&&) noexcept;
    ~AtomicOutput();

    void commit(std::string_view content);
    [[nodiscard]] std::filesystem::path temporary_path() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class ExclusiveOutput {
public:
    explicit ExclusiveOutput(const std::filesystem::path& path);
    ExclusiveOutput(const ExclusiveOutput&) = delete;
    ExclusiveOutput& operator=(const ExclusiveOutput&) = delete;
    ~ExclusiveOutput();

    void append_line(std::string_view content);
    void close();

private:
    std::filesystem::path path_;
    std::FILE* file_ = nullptr;
};

} // namespace detail

} // namespace vm::frontend
