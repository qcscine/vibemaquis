#include "frontend/cli.hpp"
#include "base/text.hpp"
#include "dmrg/api/operation_timing.hpp"

#include "dmrg/api/application.hpp"
#include "execution/communicator.hpp"
#include "execution/task_executor.hpp"
#include "frontend/configuration.hpp"
#include "frontend/frontend_schema.hpp"
#include "frontend/run.hpp"
#include "frontend/toml_input.hpp"
#include "vibemaquis/progress.hpp"
#include "vibemaquis/version.hpp"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <optional>
#include <ostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <stdlib.h>
#include <streambuf>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <variant>

namespace vm::frontend {
namespace {

constexpr std::string_view help =
    "Usage:\n"
    "  vibemaquis INPUT.toml [OPTIONS]\n"
    "  vibemaquis -h|--help\n"
    "  vibemaquis --version\n"
    "  vibemaquis --params [SECTION|PARAMETER]   TOML parameters with types and defaults; "
    "details of a table or parameter (including nested tables)\n"
    "\n"
    "Options:\n"
    "  -h, --help\n"
    "  -f, --force                replace an existing checkpoint file (output.chkp)\n"
    "  -q                         quiet final summary\n"
    "  -j THREADS                 override dmrg.execution.cpu_threads (0 = automatic)\n"
    "  --backend cpu|cuda         override dmrg.execution.backend\n"
    "  -v                         site progress\n"
    "  -vv                        site progress with phase timing\n"
    "  --verbosity quiet|sweep|site|timing\n"
    "  --results-file PATH\n"
    "  --log-file PATH\n"
    "\n"
    "Long options accept --name=value; -- ends option parsing.\n"
    "Exit status: 0 converged or sweep limit reached (check the result status); 1 run failure;\n"
    "  2 configuration or rejected input; 3 I/O/internal.\n"
    "TOML reference: https://github.com/qcscine/vibemaquis/blob/main/docs/user/input.md\n";

struct Arguments {
    std::filesystem::path input;
    OutputOverrides overrides;
    std::optional<std::int64_t> cpu_threads;
    std::optional<std::string> backend;
    bool force = false;
};

void require_output(std::ostream& stream, std::string_view name) {
    stream << std::flush;
    if (!stream)
        throw FrontendIoError("failed while writing " + std::string(name));
}

int diagnostic_exit(std::string_view category, std::string_view message,
                    int intended_exit) noexcept {
    const std::string diagnostic = std::string(category) + ": " + std::string(message) + "\n";
    if (std::fputs(diagnostic.c_str(), stderr) == EOF || std::fflush(stderr) != 0)
        return 3;
    return intended_exit;
}

std::int64_t parse_integer(std::string_view text, std::string_view option) {
    std::int64_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size())
        throw ConfigurationError("invalid integer for " + std::string(option) + ": " +
                                 std::string(text));
    return value;
}

Arguments parse_arguments(int argc, char** argv) {
    Arguments result;
    std::set<std::string> seen;
    bool positional_only = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view token = argv[i];
        if (!positional_only && token == "--") {
            positional_only = true;
            continue;
        }
        if (!positional_only && (token == "-h" || token == "--help"))
            throw ConfigurationError("help must be used alone: got " + std::string(token) +
                                     " among " + vm::base::text(argc - 1) + " arguments");
        if (!positional_only && token == "-j") {
            if (!seen.insert("-j").second)
                throw ConfigurationError("repeated option -j");
            if (++i >= argc)
                throw ConfigurationError("missing value for -j");
            result.cpu_threads = parse_integer(argv[i], "-j");
            continue;
        }
        if (!positional_only && (token == "-f" || token == "--force")) {
            if (!seen.insert("--force").second)
                throw ConfigurationError("repeated option --force");
            result.force = true;
            continue;
        }
        if (!positional_only && (token == "-q" || token == "-v" || token == "-vv")) {
            if (!seen.insert("--verbosity").second)
                throw ConfigurationError("conflicting or repeated verbosity option: " +
                                         std::string(token));
            result.overrides.verbosity = token == "-q"   ? "quiet"
                                         : token == "-v" ? "site"
                                                         : "timing";
            continue;
        }
        if (!positional_only && token.starts_with('-')) {
            if (!token.starts_with("--"))
                throw ConfigurationError("unknown option " + std::string(token));
            const auto equal = token.find('=');
            const std::string name(token.substr(0, equal));
            if (!seen.insert(name).second)
                throw ConfigurationError("repeated option " + name);
            std::string value;
            if (equal != std::string_view::npos) {
                value = token.substr(equal + 1U);
            } else {
                if (++i >= argc)
                    throw ConfigurationError("missing value for " + name);
                value = argv[i];
            }
            if (value.empty())
                throw ConfigurationError("empty value for " + name);
            if (name == "--verbosity")
                result.overrides.verbosity = std::move(value);
            else if (name == "--backend")
                result.backend = std::move(value);
            else if (name == "--results-file")
                result.overrides.result_yaml = std::move(value);
            else if (name == "--log-file")
                result.overrides.progress_jsonl = std::move(value);
            else
                throw ConfigurationError("unknown option " + name);
            continue;
        }
        if (token.empty())
            throw ConfigurationError(
                "requires a nonempty INPUT.toml: got an empty argument at position " +
                vm::base::text(i));
        if (!result.input.empty())
            throw ConfigurationError("accepts exactly one INPUT.toml: got " +
                                     result.input.string() + " and " + std::string(token));
        result.input = token;
    }
    if (result.input.empty())
        throw ConfigurationError("requires INPUT.toml: " + vm::base::text(argc - 1) +
                                 " arguments given, none is an input file");
    return result;
}

void write_stdout(std::string_view text) {
    std::cout << text;
    require_output(std::cout, "standard output");
}

// The TOML parameters from the schema the parser reads: one line each, or for parameters
// under `prefix` (a section or a parameter) their description and constraints too.
std::string parameters_text(std::string_view prefix) {
    using schema::ValueCategory;
    const auto type_name = [](ValueCategory category) -> std::string_view {
        switch (category) {
        case ValueCategory::integer:
            return "integer";
        case ValueCategory::floating:
            return "float";
        case ValueCategory::boolean:
            return "boolean";
        case ValueCategory::string:
            return "string";
        case ValueCategory::integer_array:
            return "integer array";
        case ValueCategory::float_array:
            return "float array";
        case ValueCategory::integer_pairs:
            return "integer pairs";
        case ValueCategory::table:
            break;
        }
        return "table";
    };
    const auto default_text = [](const schema::DefaultValue& value) {
        std::ostringstream out;
        const auto array = [&](const auto& items) {
            out << '[';
            for (std::size_t i = 0; i < items.size(); ++i)
                out << (i == 0U ? "" : ", ") << items[i];
            out << ']';
        };
        std::visit(
            [&](const auto& item) {
                using T = std::decay_t<decltype(item)>;
                if constexpr (std::is_same_v<T, schema::NoDefault>)
                    out << (item == schema::NoDefault::required  ? "required"
                            : item == schema::NoDefault::derived ? "derived"
                                                                 : "absent");
                else if constexpr (std::is_same_v<T, bool>)
                    out << (item ? "true" : "false");
                else if constexpr (std::is_same_v<T, std::string_view>)
                    out << '"' << item << '"';
                else if constexpr (std::is_same_v<T, schema::IntegerArrayDefault> ||
                                   std::is_same_v<T, schema::FloatArrayDefault>)
                    array(item);
                else
                    out << item;
            },
            value);
        return out.str();
    };
    // Markdown code spans read as plain text in a terminal.
    const auto plain = [](std::string_view text) {
        std::string out(text);
        std::erase(out, '`');
        return out;
    };
    const auto wrapped = [](const std::string& text, std::ostringstream& out) {
        constexpr std::size_t width = 96U;
        std::size_t column = 0U;
        std::istringstream words(text);
        std::string word;
        while (words >> word) {
            if (column > 0U && column + 1U + word.size() > width) {
                out << '\n';
                column = 0U;
            }
            out << (column == 0U ? "    " : " ") << word;
            column += (column == 0U ? 4U : 1U) + word.size();
        }
        out << '\n';
    };
    std::size_t key_width = 0U;
    for (const auto& descriptor : schema::descriptors)
        key_width = std::max(key_width, descriptor.key.size() + 2U);
    std::ostringstream out;
    bool matched = false;
    for (const auto& descriptor : schema::descriptors) {
        if (descriptor.category == ValueCategory::table)
            continue;
        if (!prefix.empty() && descriptor.key != prefix &&
            !descriptor.key.starts_with(std::string(prefix) + "."))
            continue;
        matched = true;
        if (prefix.empty()) {
            out << "  " << std::left << std::setw(static_cast<int>(key_width)) << descriptor.key
                << std::setw(15) << type_name(descriptor.category) << std::setw(22)
                << default_text(descriptor.default_value) << plain(descriptor.description) << '\n';
            continue;
        }
        out << descriptor.key << " (" << type_name(descriptor.category) << "; default "
            << default_text(descriptor.default_value) << ")\n";
        wrapped(plain(descriptor.description) + " " + plain(descriptor.constraint), out);
    }
    if (!matched)
        throw ConfigurationError("no TOML section or key " + std::string(prefix));
    if (prefix.empty())
        out << "\nvibemaquis --params SECTION|PARAMETER shows the constraints.\n";
    return out.str();
}

} // namespace

int cli_main(int argc, char** argv) noexcept {
    vibemaquis::dmrg_detail::OperationScope operation(vibemaquis::OperationPhase::cleanup);
    try {
        if (argc == 2 &&
            (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h")) {
            write_stdout(help);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--version") {
            write_stdout("vibemaquis " + std::string(vibemaquis::version) + "\n");
            return 0;
        }
        if (argc >= 2 && argc <= 3 && std::string_view(argv[1]) == "--params") {
            write_stdout(
                parameters_text(argc == 3 ? std::string_view(argv[2]) : std::string_view{}));
            return 0;
        }
        auto arguments = parse_arguments(argc, argv);
        const auto prepare = [&] {
            vibemaquis::dmrg_detail::OperationRegion input_region(
                vibemaquis::OperationPhase::input);
            const auto toml_path = std::filesystem::absolute(arguments.input).lexically_normal();
            auto values = parse_toml_configuration(toml_path);
            if (arguments.cpu_threads)
                apply_configuration_value(values, "dmrg.execution.cpu_threads",
                                          *arguments.cpu_threads, "CLI -j");
            if (arguments.backend)
                apply_configuration_value(values, "dmrg.execution.backend", *arguments.backend,
                                          "CLI --backend");

            if (!values.result_yaml && !arguments.overrides.result_yaml)
                arguments.overrides.result_yaml = (toml_path.stem().string() + ".result.yaml");
            // A run that stops (time limit, out of memory) resumes from its last sweep.
            if (!values.chkp)
                values.chkp = toml_path.stem().string() + ".chkp.h5";
            auto resolved = resolve_configuration(toml_path, values, arguments.overrides);
            // A checkpoint can hold hours of sweeps: a run replaces an existing one only when it
            // resumes from that file or with -f.
            if (const auto& out = resolved.opts.chkp.output;
                out && !arguments.force && std::filesystem::exists(*out)) {
                const auto& in = resolved.opts.chkp.restart;
                std::error_code same;
                if (!in || !std::filesystem::equivalent(*in, *out, same))
                    throw ConfigurationError(
                        "checkpoint " + out->string() +
                        " exists; resume from it with input.restart, choose another output.chkp, "
                        "or pass -f/--force to replace it");
            }
            return resolved;
        };
        std::optional<ResolvedConfiguration> prepared;
        prepared.emplace(prepare());
        // Finish every rank's output checks before rank 0 creates files; main aborts peers if
        // preparation fails on any rank.
        if (auto* world = execution::world())
            world->barrier();
        auto config = std::move(*prepared);
        // Every rank runs the same sweep; only rank 0 reports it and writes files.
        struct Discard final : std::streambuf {
            int overflow(int c) override { return traits_type::not_eof(c); }
        } sink;
        std::ostream discard(&sink);
        const auto* world = execution::world();
        const bool root = world == nullptr || world->rank() == 0U;
        config.writes = root;
        auto& out = root ? std::cout : discard;
        const auto result = execute_configuration(config, out, {}, nullptr);
        // Reaching max_sweeps finishes the run as asked (its warning says so); rejected input is
        // 2, as a configuration error; any other failure is 1.
        if (vibemaquis::published(result.status))
            return 0;
        if (world != nullptr)
            std::cerr << "rank " << world->rank() << ": ";
        std::cerr << vibemaquis::to_string(result.status) << ": " << result.message << '\n';
        return result.status == vibemaquis::Status::validation_failed ? 2 : 1;
    } catch (const ConfigurationError& error) {
        return diagnostic_exit("configuration error", error.what(), 2);
    } catch (const FrontendIoError& error) {
        return diagnostic_exit("frontend I/O error", error.what(), 3);
    } catch (const std::exception& error) {
        return diagnostic_exit("frontend internal error", error.what(), 3);
    } catch (...) {
        return diagnostic_exit("frontend internal error", "unknown failure", 3);
    }
}

} // namespace vm::frontend
