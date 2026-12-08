#pragma once

#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace vibemaquis::profile_test {

class ScopedEnvironment {
public:
    ScopedEnvironment(std::string name, const char* value) : name_(std::move(name)) {
        if (const char* previous = std::getenv(name_.c_str()))
            previous_ = previous;
        if ((value == nullptr ? unsetenv(name_.c_str()) : setenv(name_.c_str(), value, 1)) != 0)
            throw std::runtime_error("cannot set test environment");
    }

    ~ScopedEnvironment() {
        if (previous_)
            (void)setenv(name_.c_str(), previous_->c_str(), 1);
        else
            (void)unsetenv(name_.c_str());
    }

    ScopedEnvironment(const ScopedEnvironment&) = delete;
    ScopedEnvironment& operator=(const ScopedEnvironment&) = delete;

private:
    std::string name_;
    std::optional<std::string> previous_;
};

} // namespace vibemaquis::profile_test
