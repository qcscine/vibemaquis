#include "base/invariant.hpp"

#include <catch2/catch_test_macros.hpp>

#include <fcntl.h>
#include <signal.h>
#include <stdlib.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cmath>

TEST_CASE("invariants pass and terminate on failure", "[invariant]") {
    VM_INVARIANT(true, "true invariant");

    const pid_t child = fork();
    REQUIRE(child >= 0);
    if (child == 0) {
        const int devnull = ::open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDERR_FILENO);
            ::close(devnull);
        }
        ::signal(SIGABRT, SIG_DFL);
        VM_INVARIANT(false, "intentional invariant failure");
        _exit(0);
    }
    int status = 0;
    REQUIRE(waitpid(child, &status, 0) == child);
    const bool exited_normally = WIFEXITED(status) && WEXITSTATUS(status) == 0;
    REQUIRE_FALSE(exited_normally);
}
