#pragma once

#include <filesystem>

namespace vm::base {

// Replaces a file all at once: writers fill temporary_path(), a new file beside the target, and
// commit() renames it over the target, so a reader sees either the old file or the complete new
// one. The rename is atomic; nothing forces the data to disk, so after a power loss the previous
// file may remain. An uncommitted temporary is removed.
class AtomicFile {
public:
    // Reserves an unused name beside `target` and creates that file empty.
    explicit AtomicFile(std::filesystem::path target);
    AtomicFile(const AtomicFile&) = delete;
    AtomicFile& operator=(const AtomicFile&) = delete;
    AtomicFile(AtomicFile&& other) noexcept;
    AtomicFile& operator=(AtomicFile&& other) noexcept;
    ~AtomicFile();

    [[nodiscard]] const std::filesystem::path& target() const noexcept { return target_; }
    [[nodiscard]] const std::filesystem::path& temporary_path() const noexcept {
        return temporary_;
    }
    void commit();

private:
    void discard() noexcept;
    std::filesystem::path target_;
    std::filesystem::path temporary_;
    bool pending_ = false;
};

} // namespace vm::base
