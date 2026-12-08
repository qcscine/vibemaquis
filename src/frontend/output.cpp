#include "frontend/output.hpp"

#include "base/atomic_file.hpp"
#include "frontend/configuration.hpp"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace vm::frontend {
namespace {

std::string system_message(int error) {
    return std::error_code(error, std::generic_category()).message();
}

} // namespace

namespace detail {

std::optional<std::size_t> normalize_peak_host_rss_bytes(long long maximum_rss,
                                                         bool reported_in_bytes) noexcept {
    if (maximum_rss <= 0)
        return std::nullopt;
    const auto value = static_cast<std::uintmax_t>(maximum_rss);
    const auto scale = reported_in_bytes ? std::uintmax_t{1U} : std::uintmax_t{1024U};
    if (value > static_cast<std::uintmax_t>(std::numeric_limits<std::size_t>::max()) / scale)
        return std::nullopt;
    return static_cast<std::size_t>(value * scale);
}

struct AtomicOutput::Impl {
    explicit Impl(const std::filesystem::path& path) : file(path) {}
    base::AtomicFile file;
};

AtomicOutput::AtomicOutput(const std::filesystem::path& path) {
    try {
        impl_ = std::make_unique<Impl>(path);
    } catch (const std::exception& error) {
        throw FrontendIoError(error.what());
    }
}

AtomicOutput::AtomicOutput(AtomicOutput&&) noexcept = default;
AtomicOutput& AtomicOutput::operator=(AtomicOutput&&) noexcept = default;
AtomicOutput::~AtomicOutput() = default;

void AtomicOutput::commit(std::string_view content) {
    {
        std::ofstream output(impl_->file.temporary_path(), std::ios::binary | std::ios::trunc);
        output.write(content.data(), static_cast<std::streamsize>(content.size()));
        output.close();
        if (!output)
            throw FrontendIoError("failed while writing output " + impl_->file.target().string() +
                                  " (temporary file " + impl_->file.temporary_path().string() +
                                  ")");
    }
    try {
        impl_->file.commit();
    } catch (const std::exception& error) {
        throw FrontendIoError(error.what());
    }
}

std::filesystem::path AtomicOutput::temporary_path() const {
    return impl_->file.temporary_path();
}

ExclusiveOutput::ExclusiveOutput(const std::filesystem::path& path) : path_(path) {
    // "x" is C's exclusive mode: it fails on an existing file, a symbolic link included.
    file_ = std::fopen(path.c_str(), "wx");
    if (file_ == nullptr)
        throw FrontendIoError("cannot exclusively create progress JSONL output " + path.string() +
                              ": " + system_message(errno));
}

ExclusiveOutput::~ExclusiveOutput() {
    if (file_ != nullptr)
        (void)std::fclose(file_);
}

void ExclusiveOutput::append_line(std::string_view content) {
    // Flushed per line, so a running job's progress can be followed.
    if (std::fwrite(content.data(), 1U, content.size(), file_) != content.size() ||
        std::fputc('\n', file_) == EOF || std::fflush(file_) != 0)
        throw FrontendIoError("failed while writing output " + path_.string() + ": " +
                              system_message(errno));
}

void ExclusiveOutput::close() {
    if (file_ == nullptr)
        return;
    if (std::fclose(std::exchange(file_, nullptr)) != 0)
        throw FrontendIoError("failed while closing progress JSONL output " + path_.string() +
                              ": " + system_message(errno));
}

} // namespace detail

} // namespace vm::frontend
