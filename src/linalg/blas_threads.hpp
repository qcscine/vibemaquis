#pragma once

namespace vm::linalg {

// While this object lives, the host BLAS uses one thread for calls from the constructing
// thread; afterwards it uses the previous count again. VibeMaquis spreads host work over
// its own task lanes, so a threaded BLAS inside them only oversubscribes: an OpenMP build
// of OpenBLAS otherwise runs every small call on all cores of the process. An OpenMP
// OpenBLAS (through the thread's OpenMP count) and MKL count per thread; other OpenBLAS
// builds and Accelerate keep one process-wide setting. Reference BLAS runs on one thread.
class SingleThreadedBlas {
public:
    SingleThreadedBlas() noexcept;
    ~SingleThreadedBlas();
    SingleThreadedBlas(const SingleThreadedBlas&) = delete;
    SingleThreadedBlas& operator=(const SingleThreadedBlas&) = delete;
    SingleThreadedBlas(SingleThreadedBlas&&) = delete;
    SingleThreadedBlas& operator=(SingleThreadedBlas&&) = delete;

private:
    int previous_ = -1; // negative: nothing to restore; zero: holds the shared OpenBLAS pin
};

// Threads the host BLAS uses for a call from this thread; zero when the provider is unknown.
[[nodiscard]] int blas_threads() noexcept;

} // namespace vm::linalg
