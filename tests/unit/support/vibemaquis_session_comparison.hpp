#pragma once

#include "dmrg/tensor/wf_state.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace vibemaquis::session_test {

class Fingerprint {
public:
    template <class Value>
    void add(const Value& value) noexcept {
        add_bytes(&value, sizeof(value));
    }
    void add(std::string_view value) noexcept {
        add(value.size());
        add_bytes(value.data(), value.size());
    }
    [[nodiscard]] std::uint64_t value() const noexcept { return value_; }

private:
    void add_bytes(const void* data, std::size_t size) noexcept {
        const auto* bytes = static_cast<const unsigned char*>(data);
        for (std::size_t index = 0U; index < size; ++index) {
            value_ ^= bytes[index];
            value_ *= 1099511628211ULL;
        }
    }
    std::uint64_t value_ = 1469598103934665603ULL;
};

[[nodiscard]] inline std::string normalized_callback(std::string event) {
    for (const std::string_view key :
         {"elapsed_seconds", "step_elapsed_seconds", "apply_wall_seconds", "gflops_per_second",
          "wall_seconds", "energy", "independent_residual_norm",
          "maximum_independent_residual_norm", "update", "merge", "descriptor", "diagonal",
          "local_solve", "split", "gauge", "boundary", "unattributed"}) {
        std::string prefix = "\"";
        prefix += key;
        prefix += "\":";
        const std::string_view replacement =
            key == "energy" || key.find("residual_norm") != std::string_view::npos ? "<science>"
                                                                                   : "<time>";
        std::size_t position = 0U;
        while ((position = event.find(prefix, position)) != std::string::npos) {
            const auto value_begin = position + prefix.size();
            auto value_end = value_begin;
            while (value_end < event.size() && event[value_end] != ',' && event[value_end] != '}')
                ++value_end;
            event.replace(value_begin, value_end - value_begin, replacement);
            position = value_begin + replacement.size();
        }
    }
    return event;
}

inline void add_reduced_index(Fingerprint& hash, const ReducedIndex& index) noexcept {
    hash.add(index.size());
    for (const auto& sector : index.sectors()) {
        hash.add(sector.charge.spin_twice);
        hash.add(sector.charge.particle_number);
        hash.add(sector.charge.point_group.irrep);
        hash.add(sector.reduced_dimension);
    }
}

[[nodiscard]] inline std::uint64_t
state_fingerprint(const dmrg_detail::Su2RetainedState& state) noexcept {
    Fingerprint hash;
    hash.add(state.sites.size());
    for (const auto& tensor : state.sites) {
        hash.add(static_cast<int>(tensor.canonical_form()));
        add_reduced_index(hash, tensor.physical_index());
        add_reduced_index(hash, tensor.left_index());
        add_reduced_index(hash, tensor.right_index());
        const auto blocks = tensor.data().blocks();
        hash.add(blocks.size());
        for (const auto& block : blocks) {
            hash.add(block.source.spin_twice);
            hash.add(block.source.particle_number);
            hash.add(block.source.point_group.irrep);
            hash.add(block.target.spin_twice);
            hash.add(block.target.particle_number);
            hash.add(block.target.point_group.irrep);
            hash.add(block.values.rows());
            hash.add(block.values.cols());
            for (std::size_t scalar = 0U; scalar < block.values.size(); ++scalar)
                hash.add(std::bit_cast<std::uint64_t>(block.values.data()[scalar]));
        }
    }
    return hash.value();
}

} // namespace vibemaquis::session_test
