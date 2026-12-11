#include <catch2/catch_test_macros.hpp>

#include "dmrg/runtime/telemetry.hpp"
#include "frontend/configuration.hpp"
#include "frontend/resolved_json.hpp"
#include "frontend/toml_input.hpp"
#include "io/result_record.hpp"
#include "vibemaquis/dmrg.hpp"

#include <yaml-cpp/yaml.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {
const std::filesystem::path data =
    std::filesystem::path(VM_TEST_SOURCE_DIR) / "tests/data/frontend";

std::string read(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    std::ostringstream out;
    out << input.rdbuf();
    return out.str();
}

void replace_all(std::string& value, const std::string& from, const std::string& to) {
    std::size_t position = 0U;
    while ((position = value.find(from, position)) != std::string::npos) {
        value.replace(position, from.size(), to);
        position += to.size();
    }
}
} // namespace

TEST_CASE("result history preserves CUDA action records and segment setup",
          "[frontend][persistence]") {
    vibemaquis::DMRGResult result;
    result.roots.resize(1U);
    result.roots[0].sweeps.emplace_back();
    result.roots[0].updates.emplace_back();
    result.roots[0].updates[0].retained_full_bond_dimension = 17U;
    vibemaquis::dmrg_detail::ScalarPhaseTiming timing;
    timing.setup.total_wall_seconds = 3.25;
    timing.updates.emplace_back();
    timing.updates.back().gpu_action.emplace();
    auto& action = *timing.updates.back().gpu_action;
    action.applies = 29U;
    action.action_flops = 987654.0;
    action.step_flops = 654321.0;
    action.spill_seconds = {{"file_write.sum", {0.75}}, {"file_write.max", {0.5}}};
    action.spill_bytes = {{"file_write", {1024}}};
    const auto first = vm::io::dmrg_result_to_yaml(result, &timing, {}, nullptr, true);
    const auto first_record = YAML::Load(first);
    result.roots[0].sweeps[0].sweep_index = 1U;
    result.roots[0].updates[0].sweep_index = 1U;
    timing = {};
    timing.restart_record = vm::io::parse_result_history(first);
    timing.setup.total_wall_seconds = 4.75;
    timing.updates.emplace_back();
    timing.updates.back().sweep = 1U;
    const auto second = YAML::Load(vm::io::dmrg_result_to_yaml(result, &timing));
    REQUIRE(second["roots"][0]["updates"].size() == 2U);
    REQUIRE(second["roots"][0]["updates"][0]["retained_full_bond_dimension"].as<unsigned>() == 17U);
    REQUIRE(YAML::Dump(second["timing"]["update_phases"][0]) ==
            YAML::Dump(first_record["timing"]["update_phases"][0]));
    REQUIRE(second["timing"]["setup"]["total_wall_seconds"].as<double>() == 8.0);
    REQUIRE(second["timing"]["segments"].size() == 2U);
    REQUIRE(second["timing"]["segments"][0]["setup"]["total_wall_seconds"].as<double>() == 3.25);
    REQUIRE(second["timing"]["segments"][1]["setup"]["total_wall_seconds"].as<double>() == 4.75);
}

TEST_CASE("cached result history drops shape censuses and preserves per-GPU counters",
          "[frontend][persistence]") {
    vibemaquis::DMRGResult result;
    result.roots.resize(1U);
    result.roots[0].sweeps.emplace_back();
    vibemaquis::dmrg_detail::ScalarPhaseTiming timing;
    timing.setup.cuda.emplace();
    timing.updates.emplace_back().gpu_action.emplace();
    auto earlier = YAML::Load(vm::io::dmrg_result_to_yaml(result, &timing));
    for (auto action : {earlier["timing"]["setup"]["gpu_action"],
                        earlier["timing"]["update_phases"][0]["gpu_action"],
                        earlier["timing"]["segments"][0]["setup"]["gpu_action"]}) {
        action["matrix_work"]["mix/2/3/4/0/0"] = std::vector{7, 8};
        action["matrix_work"]["mix.cublas_calls"] = std::vector{9, 10};
        action["stream_seconds"]["stage1"] = std::vector{1.5, 2.5};
    }
    timing.restart_record = vm::io::parse_result_history(YAML::Dump(earlier));
    const auto before = YAML::Dump(*timing.restart_record);
    const auto first = vm::io::dmrg_result_to_yaml(result, &timing);
    REQUIRE(vm::io::dmrg_result_to_yaml(result, &timing) == first);
    REQUIRE(YAML::Dump(*timing.restart_record) == before);
    const auto record = YAML::Load(first);
    for (const auto& action : {record["timing"]["update_phases"][0]["gpu_action"],
                               record["timing"]["segments"][0]["setup"]["gpu_action"]}) {
        REQUIRE(action["matrix_work"].size() == 1U);
        REQUIRE(action["matrix_work"]["mix.cublas_calls"][1].as<int>() == 10);
        REQUIRE(action["stream_seconds"]["stage1"][1].as<double>() == 2.5);
    }
    REQUIRE(first.find("mix/2/3/4/0/0") == std::string::npos);
}

TEST_CASE("frontend JSON escaping covers controls and UTF-8 validity", "[frontend][json]") {
    std::string input{"a\"\\\b\f\n\r\t"};
    input.push_back('\x01');
    input.push_back(static_cast<char>(0xff));
    REQUIRE(vm::frontend::json_quote(input) == "\"a\\\"\\\\\\b\\f\\n\\r\\t\\u0001\\u00ff\"");
    REQUIRE(vm::frontend::json_quote("caf\xc3\xa9 \xe2\x82\xac \xf0\x9f\x98\x80") ==
            "\"caf\xc3\xa9 \xe2\x82\xac \xf0\x9f\x98\x80\"");

    const std::array malformed{
        std::pair{std::string{"\xe2\x82"}, "\"\\u00e2\\u0082\""},
        std::pair{std::string{"\x80"}, "\"\\u0080\""},
        std::pair{std::string{"\xe2\x28\xa1"}, "\"\\u00e2(\\u00a1\""},
        std::pair{std::string{"\xc0\xaf"}, "\"\\u00c0\\u00af\""},
        std::pair{std::string{"\xe0\x80\x80"}, "\"\\u00e0\\u0080\\u0080\""},
        std::pair{std::string{"\xed\xa0\x80"}, "\"\\u00ed\\u00a0\\u0080\""},
        std::pair{std::string{"\xf4\x90\x80\x80"}, "\"\\u00f4\\u0090\\u0080\\u0080\""},
    };
    for (const auto& [value, expected] : malformed)
        REQUIRE(vm::frontend::json_quote(value) == expected);
}

TEST_CASE("frontend resolved JSON is deterministic and omits retained text", "[frontend][json]") {
    const auto path = data / "minimal.toml";
    const auto values = vm::frontend::parse_toml_configuration(path);
    const auto resolved = vm::frontend::resolve_configuration(path, values);
    const auto first = vm::frontend::resolved_configuration_to_json(resolved);
    const auto second = vm::frontend::resolved_configuration_to_json(resolved);
    REQUIRE(first == second);
    REQUIRE(first.starts_with("{\"paths\":"));
    REQUIRE(first.find("\"backend\":\"cpu\",\"gpu_devices\":[]") != std::string::npos);
    REQUIRE(first.find("\"orbital_order\":[0,1]") != std::string::npos);
    REQUIRE(first.find("&FCI") == std::string::npos);
    REQUIRE(first.back() == '\n');
}

TEST_CASE("frontend resolved JSON emits the explicit orbital order", "[frontend][json]") {
    vm::frontend::ConfigurationValues values;
    values.fcidump = "tiny_c1.fcidump";
    values.orbital_order = std::vector<std::int64_t>{1, 0};
    const auto resolved = vm::frontend::resolve_configuration(data / "minimal.toml", values);
    REQUIRE(vm::frontend::resolved_configuration_to_json(resolved).find(
                "\"orbital_order\":[1,0],\"orbital_order_source\":\"explicit\"") !=
            std::string::npos);
}

TEST_CASE("frontend resolved JSON emits the selected backend and device", "[frontend][json]") {
    vm::frontend::ConfigurationValues values;
    values.fcidump = "tiny_c1.fcidump";
    values.backend = "cuda";
    values.gpu_devices = std::vector<std::int64_t>{3, 1};
    values.max_memory = 64000;
    const auto resolved = vm::frontend::resolve_configuration(data / "minimal.toml", values);
    const auto json = vm::frontend::resolved_configuration_to_json(resolved);
    REQUIRE(json.find("\"backend\":\"cuda\",\"gpu_devices\":[3,1]") != std::string::npos);
    REQUIRE(json.find("\"max_memory\":64000") != std::string::npos);
}

TEST_CASE("frontend resolved multi-root configuration golden is byte exact",
          "[frontend][json][golden][multi-root]") {
    const auto path = data / "minimal_sequential.toml";
    const auto config =
        vm::frontend::resolve_configuration(path, vm::frontend::parse_toml_configuration(path));
    auto actual = vm::frontend::resolved_configuration_to_json(config);
    replace_all(actual, config.toml_path.string(), "<TOML>");
    replace_all(actual, config.fcidump_path.string(), "<FCIDUMP>");
    REQUIRE(actual == read(data / "resolved_sequential.golden.json"));
}

TEST_CASE("frontend unified failure result YAML has frozen complete field order",
          "[frontend][yaml][golden][result]") {
    vibemaquis::DMRGResult result;
    const auto actual = vm::io::dmrg_result_to_yaml(result);
    REQUIRE(actual == read(data / "dmrg_result.golden.yaml"));
}

TEST_CASE("frontend batched timing YAML reports its sessions and stored-state tiers",
          "[frontend][yaml][result][batched]") {
    vibemaquis::dmrg_detail::ScalarPhaseTiming timing;
    timing.batched_gpu.emplace();
    timing.batched_gpu->spilled_bytes = 3U;
    timing.batched_gpu->disk_spilled_bytes = 17U;
    const auto yaml = YAML::Load(vm::io::dmrg_result_to_yaml(vibemaquis::DMRGResult{}, &timing));
    REQUIRE(yaml["timing"]["batched_gpu"]["sessions"].as<std::size_t>() == 1U);
    REQUIRE(yaml["timing"]["batched_gpu"]["spilled_bytes"].as<std::size_t>() == 3U);
    REQUIRE(yaml["timing"]["batched_gpu"]["disk_spilled_bytes"].as<std::size_t>() == 17U);
}

TEST_CASE("frontend update YAML maps the batched action record", "[frontend][yaml][result]") {
    vibemaquis::dmrg_detail::ScalarPhaseTiming timing;
    timing.updates.emplace_back();
    timing.updates.emplace_back().root = 2U;
    auto& action = timing.updates.back().gpu_action.emplace();
    action.applies = 7U;
    action.action_flops = 3.0e12;
    action.step_flops = 1.0e11;
    action.stream_seconds = {{"stage1", {1.5, 2.5}}, {"reduce", {0.25, 0.5}}};
    action.bytes = {{"peak", {4096.0, 8192.0}}};
    action.devices = {{"mpi_rank", {0, 1}}, {"node_root", {0, 1}}, {"cuda_ordinal", {0, 0}}};
    action.transfer_bytes = {{"action_mix.inter_send", {64, 128}}};
    action.transfer_counts = {{"action_mix.inter_send_messages", {1, 2}}};
    action.exchange_stream_seconds = {{"mix_groups", {0.125, 0.25}}};
    action.spill_seconds = {{"store_wait.sum", {0.25, 0.5}}, {"store_wait.max", {0.125, 0.5}}};
    action.spill_bytes = {{"file_write", {4096, 8192}}};
    action.spill_counts = {{"file_store", {1, 2}}};
    action.graph_counts = {{"captured", {12, 15}}, {"updated", {9, 11}}};
    action.matrix_work = {{"mix.cublas_calls", {7, 8}}};
    timing.updates.back().rank_telemetry = {{"split.device_svd_seconds", {0.5, 0.75}}};
    timing.updates.back()
        .segment_seconds[static_cast<std::size_t>(vibemaquis::dmrg_detail::Segment::solve)] =
        0.0625;

    const auto result = YAML::Load(vm::io::dmrg_result_to_yaml(vibemaquis::DMRGResult{}, &timing));
    const auto updates = result["timing"]["update_phases"];
    REQUIRE(updates[0]["root_index"].IsNull());
    REQUIRE(updates[1]["root_index"].as<std::size_t>() == 2U);
    REQUIRE(updates[0]["gpu_action"].IsNull());
    const auto yaml = updates[1]["gpu_action"];
    REQUIRE(yaml["applies"].as<std::size_t>() == 7U);
    REQUIRE(yaml["action_flops"].as<double>() == 3.0e12);
    REQUIRE(yaml["step_flops"].as<double>() == 1.0e11);
    REQUIRE(yaml["stream_seconds"]["stage1"][1].as<double>() == 2.5);
    REQUIRE(yaml["stream_seconds"]["reduce"][0].as<double>() == 0.25);
    REQUIRE(yaml["host_seconds"].size() == 0U);
    REQUIRE(yaml["bytes"]["peak"][1].as<double>() == 8192.0);
    REQUIRE(yaml["devices"]["mpi_rank"][1].as<int>() == 1);
    REQUIRE(yaml["transfer_bytes"]["action_mix.inter_send"][1].as<int>() == 128);
    REQUIRE(yaml["transfer_counts"]["action_mix.inter_send_messages"][1].as<int>() == 2);
    REQUIRE(yaml["exchange_stream_seconds"]["mix_groups"][1].as<double>() == 0.25);
    REQUIRE(yaml["spill_seconds"]["store_wait.sum"][0].as<double>() == 0.25);
    REQUIRE(yaml["spill_seconds"]["store_wait.max"][0].as<double>() == 0.125);
    REQUIRE(yaml["spill_bytes"]["file_write"][1].as<int>() == 8192);
    REQUIRE(yaml["spill_counts"]["file_store"][1].as<int>() == 2);
    REQUIRE(yaml["graph_counts"]["captured"][1].as<int>() == 15);
    REQUIRE(yaml["graph_counts"]["updated"][0].as<int>() == 9);
    REQUIRE(yaml["matrix_work"]["mix.cublas_calls"][1].as<int>() == 8);
    REQUIRE(updates[1]["rank_telemetry"]["split.device_svd_seconds"][1].as<double>() == 0.75);
    REQUIRE(updates[1]["segment_seconds"]["solve"].as<double>() == 0.0625);
}

TEST_CASE("frontend result YAML maps measurement sweep timing", "[frontend][yaml][result]") {
    vm::io::MeasurementTiming timing{"rdm3_fock", 0U, 1U, 4.0, 2.0e12};
    timing.stream_seconds = {{"step_rounds", {1.5}}};
    timing.sweep_seconds = {{"symbolic_plan", 0.5}, {"pass_plan", 0.125}, {"gauge", 0.25}};
    timing.counts = {{"passes", 3.0}, {"steps", 12.0}};
    timing.bytes = {{"peak", {4096.0}}, {"pool_reserved", {8192.0}}};
    const std::array timings{timing};
    const auto yaml = YAML::Load(vm::io::dmrg_result_to_yaml(vibemaquis::DMRGResult{}, nullptr, {},
                                                             nullptr, false, timings));
    const auto entry = yaml["measurement_timing"][0];
    REQUIRE(entry["kind"].as<std::string>() == "rdm3_fock");
    REQUIRE(entry["ket"].as<std::size_t>() == 1U);
    REQUIRE(entry["stream_seconds"]["step_rounds"][0].as<double>() == 1.5);
    REQUIRE(entry["sweep_seconds"]["symbolic_plan"].as<double>() == 0.5);
    REQUIRE(entry["sweep_seconds"]["gauge"].as<double>() == 0.25);
    REQUIRE(entry["counts"]["steps"].as<double>() == 12.0);
    REQUIRE(entry["counts"]["passes"].as<double>() == 3.0);
    REQUIRE(entry["sweep_seconds"]["pass_plan"].as<double>() == 0.125);
    REQUIRE(entry["bytes"]["pool_reserved"][0].as<double>() == 8192.0);
}

TEST_CASE("frontend result YAML quotes ambiguous strings", "[frontend][yaml][result]") {
    vibemaquis::DMRGResult result;
    result.message = "yes";
    const auto yaml = vm::io::dmrg_result_to_yaml(result);
    REQUIRE(yaml.find("message: \"yes\"") != std::string::npos);
}

TEST_CASE("frontend unified result YAML retains failed-root trace without a WF",
          "[frontend][yaml][result]") {
    vibemaquis::DMRGResult result;
    vibemaquis::RootResult root;
    root.energy = -1.25;
    root.message = "not reported";
    result.roots.push_back(std::move(root));
    const auto yaml = YAML::Load(vm::io::dmrg_result_to_yaml(result));
    const auto serialized_root = yaml["roots"][0];
    REQUIRE(serialized_root["energy"].as<double>() == -1.25);
    REQUIRE_FALSE(serialized_root["wf_available"].as<bool>());
    REQUIRE(serialized_root["message"].as<std::string>() == "not reported");
}

TEST_CASE("frontend rejects every machine-output collision", "[frontend][json]") {
    const auto reject = [](const vm::frontend::ConfigurationValues& values) {
        REQUIRE_THROWS_AS(vm::frontend::resolve_configuration(data / "minimal.toml", values),
                          vm::frontend::ConfigurationError);
    };
    vm::frontend::ConfigurationValues values;
    values.fcidump = "tiny_c1.fcidump";
    values.result_yaml = "minimal.toml";
    reject(values);
    values = {};
    values.fcidump = "tiny_c1.fcidump";
    values.progress_jsonl = "tiny_c1.fcidump";
    reject(values);
    values = {};
    values.fcidump = "tiny_c1.fcidump";
    values.result_yaml = "same.yaml";
    values.progress_jsonl = "same.yaml";
    reject(values);
}

TEST_CASE("coarse timing maps accumulate across continuation snapshots",
          "[frontend][yaml][timing]") {
    using namespace vibemaquis::dmrg_detail;
    ScalarPhaseTiming timing;
    timing.preparation.lowering_segment_seconds[static_cast<std::size_t>(Segment::lower_rows)] =
        2.0;
    timing.preparation
        .coefficient_plan_segment_seconds[static_cast<std::size_t>(Segment::coefficient_compile)] =
        3.0;
    timing.setup.segment_seconds[static_cast<std::size_t>(Segment::device_workers)] = 4.0;
    vibemaquis::DMRGResult result;
    result.operation
        .detail_seconds[static_cast<std::size_t>(vibemaquis::OperationDetail::cleanup_host)] = 5.0;
    timing.restart_record =
        vm::io::parse_result_history(vm::io::dmrg_result_to_yaml(result, &timing));
    const auto record = YAML::Load(vm::io::dmrg_result_to_yaml(result, &timing));
    REQUIRE(
        record["timing"]["preparation"]["lowering_segment_seconds"]["lower_rows"].as<double>() ==
        4.0);
    REQUIRE(
        record["timing"]["preparation"]["coefficient_plan_segment_seconds"]["coefficient_compile"]
            .as<double>() == 6.0);
    REQUIRE(record["timing"]["setup"]["segment_seconds"]["device_workers"].as<double>() == 8.0);
    REQUIRE(record["operation"]["detail_seconds"]["cleanup_host"].as<double>() == 10.0);
    REQUIRE(record["timing"]["segments"][1]["setup"]["segment_seconds"]["device_workers"]
                .as<double>() == 4.0);
}

TEST_CASE("frontend warnings serialize their kind with their message", "[frontend][yaml][result]") {
    vibemaquis::DMRGResult result;
    result.warnings.emplace_back(vibemaquis::WarningKind::max_sweeps, "sweep cap reached");
    const auto record = YAML::Load(vm::io::dmrg_result_to_yaml(result));
    REQUIRE(record["warnings"].size() == 1U);
    REQUIRE(record["warnings"][0]["kind"].as<std::string>() == "max_sweeps");
    REQUIRE(record["warnings"][0]["message"].as<std::string>() == "sweep cap reached");
}
