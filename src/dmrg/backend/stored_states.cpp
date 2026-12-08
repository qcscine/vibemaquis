#include "dmrg/backend/stored_states.hpp"
#include "base/text.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>

namespace vibemaquis {
namespace {

constexpr std::size_t page = 4096U; // direct I/O: buffers, offsets and lengths in whole pages
constexpr std::size_t io_threads = 16U;

bool page_aligned(const void* p) {
    return reinterpret_cast<std::uintptr_t>(p) % page == 0U;
}

// f(from, to) over [0, bytes) in whole-MiB pieces on up to io_threads threads; errors rethrown.
template <class F>
void parallel(std::size_t bytes, F&& f) {
    const std::size_t mib = std::size_t{1U} << 20U;
    const std::size_t piece = std::max(mib, (bytes / io_threads + mib - 1U) / mib * mib);
    std::vector<std::future<void>> parts;
    for (std::size_t from = 0U; from < bytes; from += piece)
        parts.push_back(std::async(
            std::launch::async, [&f, from, to = std::min(bytes, from + piece)] { f(from, to); }));
    for (auto& p : parts)
        p.get();
}

} // namespace

// An anonymous file in the scratch directory: created under a unique name and unlinked at once,
// so it lives exactly as long as it is open, even when the process is killed.
class SpillFile {
public:
    explicit SpillFile(const std::filesystem::path& directory) {
        std::string name = (directory / "vibemaquis-state-XXXXXX").string();
        fd_ = ::mkstemp(name.data());
        path_ = name;
        if (fd_ < 0)
            fail("create");
        if (::unlink(name.c_str()) != 0)
            fail("unlink");
    }
    SpillFile(const SpillFile&) = delete;
    SpillFile& operator=(const SpillFile&) = delete;
    ~SpillFile() { (void)::close(fd_); }

    // Direct I/O for the next transfer when asked and the platform and file system allow it.
    void direct(bool on) const {
#if defined(O_DIRECT)
        const int flags = ::fcntl(fd_, F_GETFL);
        if (flags < 0)
            fail("fcntl");
        const int wanted = on ? flags | O_DIRECT : flags & ~O_DIRECT;
        if (wanted != flags && ::fcntl(fd_, F_SETFL, wanted) < 0 && errno != EINVAL)
            fail("fcntl"); // EINVAL: no direct I/O here (tmpfs)
#else
        (void)on;
#endif
    }
    // [from, to) of the file from or into `data` (the same offsets).
    void write(const char* data, std::size_t from, std::size_t to) const {
        parallel(to - from, [&](std::size_t a, std::size_t b) {
            for (std::size_t at = from + a; at < from + b;) {
                const auto n = ::pwrite(fd_, data + at - from, from + b - at, off_t(at));
                if (n <= 0)
                    fail("write");
                at += std::size_t(n);
            }
        });
    }
    void read(char* data, std::size_t from, std::size_t to) const {
        parallel(to - from, [&](std::size_t a, std::size_t b) {
            for (std::size_t at = from + a; at < from + b;) {
                const auto n = ::pread(fd_, data + at - from, from + b - at, off_t(at));
                if (n < 0)
                    fail("read");
                if (n == 0)
                    throw std::runtime_error(
                        "stored states: " + path_ + " is truncated: read ended at byte " +
                        vm::base::text(at) + " of the requested [" + vm::base::text(from) + ", " +
                        vm::base::text(to) + ")");
                at += std::size_t(n);
            }
        });
    }

private:
    [[noreturn]] void fail(const char* what) const {
        throw std::runtime_error(std::string("stored states: ") + what + " " + path_ + ": " +
                                 std::generic_category().message(errno));
    }
    std::string path_;
    int fd_ = -1;
};

namespace {

// One page-aligned page.
std::unique_ptr<char, decltype(&std::free)> one_page() {
    auto* p = static_cast<char*>(std::aligned_alloc(page, page));
    if (p == nullptr)
        throw std::bad_alloc();
    return {p, &std::free};
}

// `bytes` of `data` into a new file of whole pages: the whole pages straight from `data` (by direct
// I/O when it is page-aligned), the rest through one zero-padded page; nothing past `bytes` is
// read.
void write_file(const SpillFile& file, const char* data, std::size_t bytes) {
    const std::size_t whole = bytes / page * page;
    file.direct(page_aligned(data));
    file.write(data, 0U, whole);
    if (whole < bytes) {
        const auto last = one_page();
        std::memset(last.get(), 0, page);
        std::memcpy(last.get(), data + whole, bytes - whole);
        file.write(last.get(), whole, whole + page);
    }
}

// `bytes` from such a file into `data`, the same way.
void read_file(const SpillFile& file, char* data, std::size_t bytes) {
    const std::size_t whole = bytes / page * page;
    file.direct(page_aligned(data));
    file.read(data, 0U, whole);
    if (whole < bytes) {
        const auto last = one_page();
        file.read(last.get(), whole, whole + page);
        std::memcpy(data + whole, last.get(), bytes - whole);
    }
}

void copy(char* to, const char* from, std::size_t bytes) {
    parallel(bytes, [&](std::size_t a, std::size_t b) { std::memcpy(to + a, from + a, b - a); });
}

} // namespace

struct StoredStates::Shared {
    std::mutex lock;
    std::size_t budget = 0U, used = 0U, written = 0U, read = 0U;
    std::filesystem::path scratch_dir;
    StorageTelemetry telemetry;
};

namespace {

std::string size_text(std::size_t bytes) {
    if (bytes < 1000000U)
        return vm::base::text(bytes) + " bytes";
    return vm::base::text((bytes + 999999U) / 1000000U) + " MB";
}

// A new spill file in the scratch directory for `bytes`, or the reason there is none: no scratch
// directory, or too little free space in it.
std::shared_ptr<const SpillFile> spill_file(const std::filesystem::path& directory,
                                            std::size_t budget, std::size_t bytes) {
    if (directory.empty())
        throw std::runtime_error(
            "stored boundaries need more host memory than the budget allows: " + size_text(budget) +
            " are available for them (dmrg.execution.max_memory less what " +
            "the process held at the start) and " + size_text(bytes) +
            " more are needed. Raise dmrg.execution.max_memory, or set "
            "dmrg.execution.scratch_dir " +
            "to a directory with free disk space so that boundaries beyond the budget are " +
            "written there (Python: vibemaquis.Execution(max_memory=..., scratch_dir=...)).");
    std::error_code error;
    const auto space = std::filesystem::space(directory, error);
    if (!error && space.available < bytes)
        throw std::runtime_error("scratch directory " + directory.string() + " has " +
                                 size_text(space.available) +
                                 " free, but a stored boundary needs " + size_text(bytes) +
                                 ". Free space there, set dmrg.execution.scratch_dir to a larger "
                                 "disk, or raise dmrg.execution.max_memory.");
    return std::make_shared<const SpillFile>(directory);
}

} // namespace

StoredStates::StoredStates(std::size_t budget, std::filesystem::path scratch_dir)
    : shared_(std::make_shared<Shared>()) {
    shared_->budget = budget;
    shared_->scratch_dir = std::move(scratch_dir);
}
StoredStates::~StoredStates() = default;

bool StoredStates::fits(std::size_t bytes) {
    const std::lock_guard hold(shared_->lock);
    if (shared_->used + bytes > shared_->budget) {
        shared_->telemetry.add(StorageTelemetry::file_store, bytes);
        return false;
    }
    shared_->telemetry.add(StorageTelemetry::host_store, bytes);
    shared_->used += bytes;
    return true;
}

StoredStates::Ticket StoredStates::keep(std::vector<double>&& values) {
    Ticket out;
    out.count_ = values.size();
    if (fits(values.size() * sizeof(double))) {
        out.memory_ = std::move(values);
    } else {
        const auto started = std::chrono::steady_clock::now();
        out.file_ =
            spill_file(shared_->scratch_dir, shared_->budget, values.size() * sizeof(double));
        write_file(*out.file_, reinterpret_cast<const char*>(values.data()),
                   values.size() * sizeof(double));
        const double seconds = vm::base::seconds_since(started);
        const std::lock_guard hold(shared_->lock);
        shared_->written += values.size() * sizeof(double);
        shared_->telemetry.add(StorageTelemetry::file_write, values.size() * sizeof(double),
                               seconds);
    }
    out.shared_ = shared_;
    return out;
}

StoredStates::Ticket StoredStates::keep(std::span<const double> values) {
    Ticket out;
    out.count_ = values.size();
    if (fits(values.size_bytes())) {
        out.memory_.resize(values.size());
        copy(reinterpret_cast<char*>(out.memory_.data()),
             reinterpret_cast<const char*>(values.data()), values.size_bytes());
    } else {
        const auto started = std::chrono::steady_clock::now();
        out.file_ = spill_file(shared_->scratch_dir, shared_->budget, values.size_bytes());
        write_file(*out.file_, reinterpret_cast<const char*>(values.data()), values.size_bytes());
        const double seconds = vm::base::seconds_since(started);
        const std::lock_guard hold(shared_->lock);
        shared_->written += values.size_bytes();
        shared_->telemetry.add(StorageTelemetry::file_write, values.size_bytes(), seconds);
    }
    out.shared_ = shared_;
    return out;
}

std::pair<std::size_t, std::size_t> StoredStates::disk_totals() const {
    const std::lock_guard hold(shared_->lock);
    return {shared_->written, shared_->read};
}

StorageTelemetry StoredStates::take_telemetry() {
    const std::lock_guard hold(shared_->lock);
    return std::exchange(shared_->telemetry, {});
}

StoredStates::Ticket& StoredStates::Ticket::operator=(Ticket&& other) noexcept {
    if (this != &other) {
        release();
        shared_ = std::move(other.shared_);
        memory_ = std::move(other.memory_);
        file_ = std::move(other.file_);
        count_ = std::exchange(other.count_, 0U);
    }
    return *this;
}

StoredStates::Ticket::~Ticket() {
    release();
}

void StoredStates::Ticket::release() noexcept {
    if (!shared_)
        return;
    if (!file_) {
        const std::lock_guard hold(shared_->lock);
        shared_->used -= count_ * sizeof(double);
    }
    shared_.reset();
    memory_ = std::vector<double>(); // its memory too, not just its size
    file_.reset();                   // closing it frees its disk space
    count_ = 0U;
}

std::vector<double> StoredStates::Ticket::take() {
    if (!shared_)
        throw std::logic_error("stored states: a ticket read twice or never kept (take)");
    std::vector<double> out;
    if (!file_) {
        out = std::move(memory_);
    } else {
        const auto started = std::chrono::steady_clock::now();
        out.resize(count_);
        read_file(*file_, reinterpret_cast<char*>(out.data()), count_ * sizeof(double));
        const auto shared = shared_;
        const auto bytes = count_ * sizeof(double);
        release(); // include closing the anonymous file in its service time
        const double seconds = vm::base::seconds_since(started);
        const std::lock_guard hold(shared->lock);
        shared->read += bytes;
        shared->telemetry.add(StorageTelemetry::file_read, bytes, seconds);
    }
    release();
    return out;
}

void StoredStates::Ticket::take_into(std::span<double> destination) {
    if (!shared_)
        throw std::logic_error("stored states: a ticket read twice or never kept (take_into)");
    if (destination.size() != count_)
        throw std::logic_error(
            "stored states: a ticket read into a buffer of another size: ticket holds " +
            vm::base::text(count_) + " values, buffer " + vm::base::text(destination.size()));
    if (!file_) {
        copy(reinterpret_cast<char*>(destination.data()),
             reinterpret_cast<const char*>(memory_.data()), destination.size_bytes());
    } else {
        const auto started = std::chrono::steady_clock::now();
        read_file(*file_, reinterpret_cast<char*>(destination.data()), destination.size_bytes());
        const auto shared = shared_;
        release();
        const double seconds = vm::base::seconds_since(started);
        const std::lock_guard hold(shared->lock);
        shared->read += destination.size_bytes();
        shared->telemetry.add(StorageTelemetry::file_read, destination.size_bytes(), seconds);
    }
    release();
}

} // namespace vibemaquis
