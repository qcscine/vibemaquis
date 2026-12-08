#include "catch2/matchers/catch_matchers.hpp"
#include "dmrg/runtime/progress_event.hpp"
#include "vibemaquis/progress.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>

namespace api = vibemaquis;
namespace sd = vibemaquis::dmrg_detail;

TEST_CASE("vibemaquis typed progress preserves canonical bytes", "[vibemaquis][progress]") {
    REQUIRE(api::progress_event_to_json(sd::progress_preflight_complete(
                4U, {1U, 3U, 3U, 3U, 1U})) == "{\"stage\":\"preflight_complete\",\"nsites\":4,"
                                              "\"mpo_bond_dimensions\":[1,3,3,3,1]}");
    REQUIRE(api::progress_event_to_json(sd::progress_matvec(api::ProgressStage::matvec_progress,
                                                            std::nullopt, 2U, 1U, 7U)) ==
            "{\"stage\":\"matvec_progress\",\"sweep_index\":2,\"bond_index\":1,\"nmatvecs\":7}");
    REQUIRE(api::progress_event_to_json(sd::progress_matvec(
                api::ProgressStage::projected_matvec_progress, 3U, 2U, 1U, 7U)) ==
            "{\"stage\":\"projected_matvec_progress\",\"root_index\":3,\"sweep_index\":2,\"bond_"
            "index\":1,"
            "\"nmatvecs\":7}");
    REQUIRE(api::progress_event_to_json(sd::progress_local_nonconvergence(3U, 4U)) ==
            "{\"stage\":\"local_nonconvergence\",\"sweep_index\":3,\"bond_index\":4}");
    REQUIRE(api::progress_event_to_json(
                sd::progress_update_complete({.sweep_index = 2U,
                                              .direction = api::SweepDirection::right_to_left,
                                              .bond_index = 5U,
                                              .requested_bond_dimension = 9U,
                                              .retained_bond_dimension = 7U,
                                              .physical_h_napplies = 4U,
                                              .energy = -1.25,
                                              .independent_residual_norm = 0.5,
                                              .wall_seconds = 0.75,
                                              .phase_wall_seconds = std::nullopt,
                                              .stability_gap = std::nullopt})) ==
            "{\"stage\":\"update_complete\",\"sweep_index\":2,\"direction\":\"right_to_left\","
            "\"bond_index\":5,\"requested_bond_dimension\":9,\"retained_bond_dimension\":7,"
            "\"physical_h_napplies\":4,\"energy\":-1.250000,"
            "\"independent_residual_norm\":0.500000,\"wall_seconds\":0.750000}");
    REQUIRE(api::progress_event_to_json(
                sd::progress_sweep_complete({.sweep_index = 1U,
                                             .requested_bond_dimension = 9U,
                                             .maximum_retained_bond_dimension = 7U,
                                             .energy = -2.5,
                                             .maximum_independent_residual_norm = 0.25,
                                             .wall_seconds = 1.5,
                                             .converged = true,
                                             .stability = std::nullopt})) ==
            "{\"stage\":\"sweep_complete\",\"sweep_index\":1,"
            "\"requested_bond_dimension\":9,\"maximum_retained_bond_dimension\":7,"
            "\"energy\":-2.500000,\"maximum_independent_residual_norm\":0.250000,"
            "\"wall_seconds\":1.500000,\"converged\":true}");
    REQUIRE(api::progress_event_to_json(sd::progress_update_complete(
                {.phase_wall_seconds = std::nullopt, .stability_gap = -0.5})) ==
            "{\"stage\":\"update_complete\",\"sweep_index\":0,\"direction\":\"left_to_right\","
            "\"bond_index\":0,\"requested_bond_dimension\":0,\"retained_bond_dimension\":0,"
            "\"physical_h_napplies\":0,\"energy\":0.000000,"
            "\"independent_residual_norm\":0.000000,\"wall_seconds\":0.000000,"
            "\"stability_gap\":-0.500000}");
    REQUIRE(api::progress_event_to_json(
                sd::progress_sweep_complete(
                    {.stability = api::StabilityCheckProgress{.bonds = 3U,
                                                              .instabilities = 1U,
                                                              .largest_drop = -0.25,
                                                              .largest_drop_bond = 1U}}))
                .ends_with(",\"converged\":false,\"stability\":{\"bonds\":3,"
                           "\"instabilities\":1,\"largest_drop\":-0.250000,"
                           "\"largest_drop_bond\":1}}"));
    REQUIRE(api::progress_event_to_json(
                sd::progress_root_transition(api::ProgressStage::root_begin, 2U)) ==
            "{\"stage\":\"root_begin\",\"root_index\":2}");
    REQUIRE(api::progress_event_to_json(sd::progress_final_gram_begin()) ==
            "{\"stage\":\"final_gram_begin\"}");
    REQUIRE(api::progress_event_to_json(api::StateAvgBeginProgress{}) ==
            "{\"stage\":\"state_avg_begin\",\"root_index\":null}");
    REQUIRE(api::progress_event_to_json(
                api::StateAvgUpdateCompleteProgress{.sweep_index = 1U,
                                                    .direction = api::SweepDirection::right_to_left,
                                                    .bond_index = 2U,
                                                    .requested_bond_dimension = 8U,
                                                    .retained_bond_dimension = 6U,
                                                    .energies = {-2.0, -1.0},
                                                    .independent_residual_norms = {0.1, 0.2},
                                                    .physical_h_napplies = {3U, 1U},
                                                    .wall_seconds = 0.5,
                                                    .phase_wall_seconds = std::nullopt,
                                                    .stability_gap = std::nullopt}) ==
            "{\"stage\":\"state_avg_update_complete\",\"sweep_index\":1,"
            "\"direction\":\"right_to_left\",\"bond_index\":2,"
            "\"requested_bond_dimension\":8,\"retained_bond_dimension\":6,"
            "\"energies\":[-2.000000,-1.000000],"
            "\"independent_residual_norms\":[0.100000,0.200000],"
            "\"physical_h_napplies\":[3,1],\"wall_seconds\":0.500000,"
            "\"root_index\":null}");
    REQUIRE(api::progress_event_to_json(api::RootBeginProgress{2U}, api::ProgressContext{7U, 2U}) ==
            "{\"sequence\":7,\"context_root_index\":2,\"stage\":\"root_begin\",\"root_index\":2}");

    // A timed state-averaged update carries its shared phases.
    const auto phased = api::progress_event_to_json(api::StateAvgUpdateCompleteProgress{
        .sweep_index = 0U,
        .direction = api::SweepDirection::left_to_right,
        .bond_index = 0U,
        .requested_bond_dimension = 4U,
        .retained_bond_dimension = 4U,
        .energies = {-1.0},
        .independent_residual_norms = {0.0},
        .physical_h_napplies = {1U},
        .wall_seconds = 0.25,
        .phase_wall_seconds =
            api::UpdatePhaseWallSecondsProgress{.update = 0.25, .local_solve = 0.125},
        .stability_gap = -0.25});
    REQUIRE(phased.find("\"wall_seconds\":0.250000,\"phase_wall_seconds\":{\"update\":0.250000,") !=
            std::string::npos);
    REQUIRE(phased.find("\"local_solve\":0.125000,") != std::string::npos);
    REQUIRE(phased.find("\"stability_gap\":-0.250000") != std::string::npos);

    const auto precise = api::progress_event_to_json(
        sd::progress_update_complete({.energy = std::nextafter(1.0, 2.0),
                                      .phase_wall_seconds = std::nullopt,
                                      .stability_gap = std::nullopt}));
    REQUIRE(precise.find("\"energy\":1.0000000000000002,") != std::string::npos);
}

TEST_CASE("vibemaquis progress preserves boundary and effective-H field order",
          "[vibemaquis][progress]") {
    const sd::BoundaryProgressFields boundary{.site_index = 3U,
                                              .elapsed_seconds = 1.25,
                                              .step_elapsed_seconds = 0.5,
                                              .input_boundary_nblocks = 7U,
                                              .input_boundary_nscalars = 8U,
                                              .output_boundary_nblocks = 11U,
                                              .output_boundary_nscalars = 12U};
    REQUIRE(
        api::progress_event_to_json(
            sd::progress_boundary_step(api::ProgressStage::right_boundary_step_begin, boundary)) ==
        "{\"stage\":\"right_boundary_step_begin\",\"site_index\":3,\"elapsed_seconds\":1.250000,"
        "\"step_elapsed_seconds\":0.500000,\"input_boundary_nblocks\":7,"
        "\"input_boundary_nscalars\":8,\"output_boundary_nblocks\":11,"
        "\"output_boundary_nscalars\":12}");

    const sd::EffectiveHamiltonianProgressFields effective{
        .sweep_index = 1U,
        .bond_index = 2U,
        .first_stage_mac_per_apply = 3U,
        .second_stage_mac_per_apply = 5U,
        .output_nbuckets = 6U,
        .active_output_nbuckets = 7U,
        .maximum_bucket_cost = 8U,
        .total_bucket_cost = 9U,
        .selected_nlanes = 10U,
        .predicted_maximum_lane_load = 11U,
        .total_mac_per_apply = 12U,
        .total_flops_per_apply = 24U,
        .napplies = 13U,
        .total_mac = 156U,
        .total_flops = 312U,
        .apply_wall_seconds = 0.25,
        .gflops_per_second = 1.5,
    };
    REQUIRE(api::progress_event_to_json(sd::progress_effective_hamiltonian_flops(effective)) ==
            "{\"stage\":\"effective_hamiltonian_flops\",\"sweep_index\":1,\"bond_index\":2,"
            "\"convention\":\"multiply_add_is_two_flops\",\"first_stage_mac_per_apply\":3,"
            "\"second_stage_mac_per_apply\":5,"
            "\"output_nbuckets\":6,\"active_output_nbuckets\":7,\"maximum_bucket_cost\":8,"
            "\"total_bucket_cost\":9,\"selected_nlanes\":10,"
            "\"predicted_maximum_lane_load\":11,\"total_mac_per_apply\":12,"
            "\"total_flops_per_apply\":24,\"napplies\":13,\"total_mac\":156,"
            "\"total_flops\":312,\"apply_wall_seconds\":0.250000,"
            "\"gflops_per_second\":1.500000}");
}

TEST_CASE("vibemaquis progress status and constructor truth table is stable",
          "[vibemaquis][progress]") {
    REQUIRE(api::to_string(api::Status::local_nonconvergence) == "local_nonconvergence");
    REQUIRE(api::to_string(api::Status::busy) == "busy");
    REQUIRE(api::to_string(static_cast<api::Status>(-1)) == "unknown");

    const api::ProgressEvent final_gram = api::FinalGramCompleteProgress{};
    REQUIRE(api::progress_stage(final_gram) == api::ProgressStage::final_gram_complete);
    REQUIRE(api::progress_event_to_json(final_gram) == "{\"stage\":\"final_gram_complete\"}");

    REQUIRE_THROWS_MATCHES(sd::progress_boundary_step(api::ProgressStage::matvec_progress, {}),
                           std::invalid_argument,
                           Catch::Matchers::MessageMatches(
                               Catch::Matchers::StartsWith("invalid boundary progress stage")));
    REQUIRE_THROWS_MATCHES(sd::progress_matvec(api::ProgressStage::matvec_progress, 1U, 2U, 3U, 4U),
                           std::invalid_argument,
                           Catch::Matchers::MessageMatches(Catch::Matchers::StartsWith(
                               "invalid matvec progress stage or root")));
    REQUIRE_THROWS_MATCHES(sd::progress_matvec(api::ProgressStage::projected_matvec_progress,
                                               std::nullopt, 2U, 3U, 4U),
                           std::invalid_argument,
                           Catch::Matchers::MessageMatches(Catch::Matchers::StartsWith(
                               "invalid matvec progress stage or root")));
    REQUIRE_THROWS_MATCHES(
        sd::progress_root_transition(api::ProgressStage::final_gram_complete, 1U),
        std::invalid_argument,
        Catch::Matchers::MessageMatches(
            Catch::Matchers::StartsWith("invalid root progress stage")));
}

TEST_CASE("vibemaquis progress variant is closed and typed", "[vibemaquis][progress]") {
    const api::ProgressEvent root_event = api::RootBeginProgress{3U};
    REQUIRE(api::progress_stage(root_event) == api::ProgressStage::root_begin);
    REQUIRE(api::progress_root_index(root_event) == 3U);
    REQUIRE(std::holds_alternative<api::RootBeginProgress>(root_event));

    const api::ProgressEvent shared = api::StateAvgBeginProgress{};
    REQUIRE(api::progress_stage(shared) == api::ProgressStage::state_avg_begin);
    REQUIRE_FALSE(api::progress_root_index(shared));

    const api::ProgressEvent begin = api::ExtrapolationBeginProgress{
        .reference_bond_dimension = 10U, .bond_dimensions = {8U, 6U}, .automatic = true};
    REQUIRE(api::progress_stage(begin) == api::ProgressStage::extrapolation_begin);
    REQUIRE(api::progress_event_to_json(begin) ==
            "{\"stage\":\"extrapolation_begin\",\"reference_bond_dimension\":10,"
            "\"bond_dimensions\":[8,6],\"automatic\":true}");
    const api::ProgressEvent point = api::ExtrapolationPointProgress{
        .bond_dimension = 8U, .sweeps = 4U, .energy = -1.5, .discarded_fraction = 0.25};
    REQUIRE(api::progress_stage(point) == api::ProgressStage::extrapolation_point);
    REQUIRE(api::progress_event_to_json(point) ==
            "{\"stage\":\"extrapolation_point\",\"bond_dimension\":8,\"sweeps\":4,"
            "\"energy\":-1.500000,\"discarded_fraction\":0.250000}");
    STATIC_REQUIRE(std::variant_size_v<api::ProgressEvent> == 22U);
}

TEST_CASE("warm-up progress identifies both phases and the selected endpoint root",
          "[vibemaquis][progress][warmup]") {
    REQUIRE(api::progress_event_to_json(api::WarmupBeginProgress{3U, 4U, 16U}) ==
            "{\"stage\":\"warmup_begin\",\"nroots\":3,\"sweeps\":4,\"bond_dim\":16}");
    REQUIRE(api::progress_event_to_json(api::WarmupCompleteProgress{2U, -2.0, 1.0}) ==
            "{\"stage\":\"warmup_complete\",\"selected_root\":2,\"energy\":-2.000000,\"wall_"
            "seconds\":1.000000}");
}
