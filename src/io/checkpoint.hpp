#pragma once

#include "dmrg/tensor/wf_state.hpp"
#include "vibemaquis/dmrg.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vm::execution {
class Communicator;
}

namespace YAML {
class Node;
}

namespace vibemaquis::dmrg_detail {

// Multi-root method in a checkpoint identity.
enum class CheckpointMethod : std::uint8_t { sequential = 0, state_avg = 1 };

struct RestartIdentity {
    std::string integral_identity;
    CheckpointMethod method = CheckpointMethod::sequential;
    std::uint64_t nroots = 1;
    std::vector<double> weights; // state averaging: the normalized weights
    std::vector<std::uint64_t> orbital_order, max_bond_schedule, min_bond_schedule;
    std::uint64_t min_sweeps = 0, max_sweeps = 0;
    double energy_tolerance = 0.0, truncation_cutoff = 0.0;
    std::uint64_t davidson_max_iterations = 0;
    double davidson_tolerance = 0.0;
    std::uint64_t seed = 0;
    std::vector<double> noise;
    bool stability_check = false;
    friend bool operator==(const RestartIdentity&, const RestartIdentity&) = default;
};

[[nodiscard]] inline bool at_sweep_endpoint(std::size_t site, std::size_t nsites) noexcept {
    return nsites > 0U && (site == 0U || site == nsites - 1U);
}
struct CheckpointMetadata {
    RestartIdentity identity;
    std::vector<PG> irreps;
    ReducedCharge target;
};

void validate_checkpoint_identity(const CheckpointMetadata&, const RestartIdentity&,
                                  const std::string&, std::optional<std::size_t> root = {});
void validate_checkpoint_sector(std::span<const PG>, ReducedCharge, std::span<const PG>,
                                ReducedCharge, const std::string&);

// A multi-root run's roots besides the wavefunction of the checkpoint's MPS, as written.
// Sequential: the accepted roots below the active one (the MPS holds the active root, at
// its own sweep cursor). State averaging: every root's centre at `center_site` (the MPS
// holds root 0's state, the common sites with its centre) and their energies.
struct MultiRootSection {
    std::vector<std::span<const MpsTensor>> accepted;
    std::vector<double> accepted_norms; // squared
    std::vector<double> accepted_energies;
    std::vector<std::uint8_t> accepted_converged; // 0: stopped at max_sweeps
    std::size_t active_root = 0;
    bool objective_ever_converged = false;
    std::span<const MpsTensor> centers;
    std::size_t center_site = 0;
    std::vector<double> energies;
};

// The same, as read back.
struct MultiRootRestart {
    std::vector<StateCapture> accepted;
    std::vector<double> accepted_energies;
    std::vector<std::uint8_t> accepted_converged; // 0: stopped at max_sweeps
    std::size_t active_root = 0;
    bool objective_ever_converged = false;
    std::vector<MpsTensor> centers;
    std::size_t center_site = 0;
    std::vector<double> energies;
};

// Where a run's stability check stands: a stability sweep is next (`pending`), or the last one
// found nothing (`verified`); and the instabilities found so far.
struct StabilityCursor {
    bool pending = false;
    bool verified = false;
    std::uint64_t instabilities = 0U;
};

// Scientific restart controls shared with every rank; full history stays on the writer.
struct RestartSummary {
    bool operation_timing = true;
    std::optional<WarmupResult> warmup;
    std::vector<std::optional<double>> earlier_root_energies;
    std::vector<double> previous_discarded_weights;
};

// A checkpoint read for a run. `continued` keeps the checkpoint's cursor, energies, and roots
// (its converged flag unless `changed` is nonempty); `started` keeps only the
// wavefunction(s) and starts at sweep 0. Sweep `s` runs left to right when
// `(s + sweep_origin) % 2 == 0`; a new run starts in the direction the stored centre allows.
struct RestartState {
    StateCapture capture;
    RestartKind kind = RestartKind::continued;
    std::size_t next_sweep = 0;
    std::size_t sweep_origin = 0;
    double previous_energy = 0.0;
    // The sweep before the previous one (same direction as the next), when there was one.
    std::optional<double> earlier_energy{};
    bool converged = false;
    StabilityCursor stability;             // reset with `converged` when a control changed
    bool recorded_converged = false;       // `converged` as written, before any reset
    std::vector<std::string> changed;      // the solver controls (TOML keys) this run changed
    std::optional<MultiRootRestart> roots; // multi-root checkpoints
    RestartSummary summary;
    std::shared_ptr<const YAML::Node> result_record; // parsed result through this sweep
};

class ChkpReservation {
public:
    explicit ChkpReservation(const std::filesystem::path& target);
    ChkpReservation(const ChkpReservation&) = delete;
    ChkpReservation& operator=(const ChkpReservation&) = delete;
    ChkpReservation(ChkpReservation&&) noexcept;
    ChkpReservation& operator=(ChkpReservation&&) noexcept;
    ~ChkpReservation();

    [[nodiscard]] std::filesystem::path temporary_path() const;

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Where a checkpointed run continues: its next sweep and sweep origin, the last sweep's energy
// and, when there was one, the energy of the sweep before it, and whether it converged.
struct CheckpointCursor {
    std::size_t next_sweep = 0U;
    std::size_t sweep_origin = 0U;
    double energy = 0.0;
    std::optional<double> earlier_energy{};
    bool converged = false;
    StabilityCursor stability{};
    std::string_view result_record{};
};

// `roots` is required exactly when the identity has more than one root.
void write_checkpoint(ChkpReservation&, const RestartIdentity&, const WFMetadata&,
                      std::span<const MpsTensor>, std::span<const PG>, ReducedCharge,
                      const CheckpointCursor&, const MultiRootSection* roots = nullptr);
// Measurement groups use zero-based root and orbital indices.
struct OrbQInfoRoot {
    std::size_t root = 0U;
    double energy = 0.0;
    OrbQInfo info;
};
// A canonical tensor group: each rank is stored once, even when tuple selectors overlap.
struct MeasurementRow {
    std::size_t bra = 0U, ket = 0U;
    double bra_energy = 0.0, ket_energy = 0.0;
    std::vector<std::vector<double>> tensors;
};
struct MeasurementGroup {
    std::string name;
    bool transition = false, packed = false, compressed = false;
    std::vector<std::string> tensor_names;
    std::vector<std::vector<std::size_t>> tensor_shapes;
    std::vector<MeasurementRow> rows;
    // Fock tuples refer to rows of rdm3/values or trdm3/values instead of duplicating G3.
    std::vector<std::int64_t> rdm3_rows;
};
struct MeasurementOutput {
    std::size_t norbitals = 0U;
    std::vector<std::size_t> orbital_order;
    std::string configuration_json;
    std::vector<MeasurementGroup> groups;
    std::vector<OrbQInfoRoot> orb_q_info;
    std::vector<double> fock_diagonal;
    std::optional<std::size_t> bond_dim;
};
// Writes only selected canonical tensor groups to one atomic HDF5 file, then commits.
void write_measurements_file(ChkpReservation&, const MeasurementOutput&);
// Resume requires the same Hamiltonian and weights. Explicit starts reset the sweep cursor;
// root selection permits a single-root run from a multi-root checkpoint. Orbital order must
// match in either case; without root selection, method and root count must also match.
[[nodiscard]] RestartState read_checkpoint(const std::string&, const RestartIdentity*,
                                           bool start = false, std::optional<std::size_t> root = {},
                                           vm::execution::Communicator* ranks = nullptr);
// Request bounds for metadata payloads; zero schedule lengths skip unused payloads.
struct CheckpointReadLimits {
    std::optional<std::size_t> nsites = {};
    std::size_t max_schedule = 0U, min_schedule = 0U;
};

// One open file: metadata can be validated before reading any tensor values.
class CheckpointReader {
public:
    explicit CheckpointReader(const std::string& path, const CheckpointReadLimits& = {});
    ~CheckpointReader();
    CheckpointReader(const CheckpointReader&) = delete;
    CheckpointReader& operator=(const CheckpointReader&) = delete;
    [[nodiscard]] const CheckpointMetadata& metadata() const noexcept;
    [[nodiscard]] RestartState read(const RestartIdentity* expected = nullptr, bool start = false,
                                    std::optional<std::size_t> root = {},
                                    vm::execution::Communicator* ranks = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// One root's wavefunction: a single-root checkpoint's (root absent or 0), or root `root` (0-based)
// of a multi-root one.
[[nodiscard]] StateCapture read_wavefunction_checkpoint(const std::string&,
                                                        std::optional<std::size_t> root = {});

} // namespace vibemaquis::dmrg_detail
