#pragma once

#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>

namespace vibemaquis::dmrg_detail {

struct ValidationError : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

struct LocalConvergenceError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// The update the run is making ("sweep S, bond B, <direction>"; empty outside updates), so that a
// failure message, including one printed by a GPU thread just before it aborts the process, says
// where in the run it happened.
class CurrentUpdate {
public:
    static void set(std::string where) {
        const std::lock_guard<std::mutex> hold(lock());
        text() = std::move(where);
    }
    [[nodiscard]] static std::string get() {
        const std::lock_guard<std::mutex> hold(lock());
        return text();
    }
    // " (during <update>)" while an update runs, otherwise empty.
    [[nodiscard]] static std::string suffix() {
        auto where = get();
        return where.empty() ? std::string() : " (during " + where + ")";
    }

private:
    static std::mutex& lock() {
        static std::mutex m;
        return m;
    }
    static std::string& text() {
        static std::string t;
        return t;
    }
};

} // namespace vibemaquis::dmrg_detail
