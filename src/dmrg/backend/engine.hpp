#pragma once

#include "dmrg/backend/planned_backend.hpp"
#include "vibemaquis/dmrg.hpp"

#include <cstddef>
#include <memory>
#include <vector>

namespace vibemaquis {

// Where planned work runs, as `Execution` says. Both engines take the same planned call lists
// and issue a phase's independent GEMMs at once: the GPU engine over its streams (one engine
// over `gpu_devices`, empty: the visible ones, and every rank), the host engine over
// `cpu_threads` lanes (zero: the physical cores), each lane calling BLAS on one thread. Stored
// boundaries stay in host memory up to `max_memory` less what the process holds when the
// engine is made (PySCF's rule), then go to files in `scratch_dir` (empty: the run ends instead).
// The engine `spec` describes: the one place engines are made.
[[nodiscard]] std::unique_ptr<PlannedBackend> make_engine(const Execution& spec);

// A run's engine, made at its first use (inside the first route's timed setup) and shared by
// the run's sweeps, norms, overlaps and projections.
class RunEngine {
public:
    explicit RunEngine(Execution spec) : spec_(std::move(spec)) {}
    ~RunEngine();
    [[nodiscard]] PlannedBackend& get() {
        if (!engine_)
            engine_ = make_engine(spec_);
        return *engine_;
    }

private:
    Execution spec_;
    std::unique_ptr<PlannedBackend> engine_;
};

} // namespace vibemaquis
