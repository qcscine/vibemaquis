#include "frontend/toml_input.hpp"

#include "frontend/configuration.hpp"
#include "frontend/frontend_schema.hpp"

#include <cstdint>
#include <filesystem>
#include <ios>
#include <new>
#include <string>
#include <system_error>
#include <toml++/impl/node.hpp>
#include <toml++/impl/parse_error.hpp>
#include <toml++/impl/parser.hpp>
#include <toml++/impl/source_region.hpp>
#include <toml++/impl/table.hpp>
#include <toml++/toml.hpp> // IWYU pragma: keep; emits toml++ header-only definitions

#include <fstream>
#include <set>
#include <sstream>
#include <string_view>
#include <utility>
#include <vector>

namespace vm::frontend {
namespace {

using Keys = std::set<std::string_view>;

Keys schema_keys(std::string_view section) {
    Keys result;
    for (const auto& descriptor : schema::descriptors)
        if (descriptor.section == section)
            result.insert(descriptor.name);
    return result;
}

std::string location(const toml::source_region& source) {
    const auto path = source.path ? *source.path : std::string{"<toml>"};
    return path + ":" + std::to_string(source.begin.line) + ":" +
           std::to_string(source.begin.column);
}

[[noreturn]] void located_error(const toml::node& node, std::string message) {
    throw ConfigurationError(location(node.source()) + ": " + std::move(message));
}

void reject_unknown(const toml::table& table, const Keys& allowed, std::string_view where) {
    for (const auto& [key, node] : table)
        if (!allowed.contains(key.str()))
            located_error(node, "unknown TOML key " + std::string(where) + std::string(key.str()));
}

const toml::table* optional_table(const toml::table& root, std::string_view key,
                                  std::string_view dotted) {
    const auto* node = root.get(key);
    if (!node)
        return nullptr;
    const auto* table = node->as_table();
    if (!table)
        located_error(*node, "TOML key " + std::string(dotted) + " must be a table");
    return table;
}

const toml::table& required_table(const toml::table& root, std::string_view key) {
    const auto* table = optional_table(root, key, key);
    if (!table)
        throw ConfigurationError(
            "missing required TOML table [" + std::string(key) + "] in " +
            (root.source().path ? *root.source().path : std::string{"<toml>"}));
    return *table;
}

template <class T>
T required_scalar(const toml::node& node, std::string_view dotted) {
    auto value = node.value<T>();
    if (!value)
        throw ConfigurationError("TOML key " + std::string(dotted) + " has an invalid value");
    return std::move(*value);
}

ConfigurationOverride configuration_value(const toml::node& node, std::string_view dotted,
                                          schema::ValueCategory category) {
    if (node.is_integer())
        return required_scalar<std::int64_t>(node, dotted);
    if (node.is_floating_point())
        return required_scalar<double>(node, dotted);
    if (node.is_boolean())
        return required_scalar<bool>(node, dotted);
    if (node.is_string())
        return required_scalar<std::string>(node, dotted);
    if (const auto* array = node.as_array()) {
        if (category == schema::ValueCategory::integer_pairs) {
            IntegerPairs result;
            result.reserve(array->size());
            for (const auto& item : *array) {
                const auto* pair = item.as_array();
                if (pair == nullptr || pair->size() != 2U || !(*pair)[0].is_integer() ||
                    !(*pair)[1].is_integer())
                    throw ConfigurationError("TOML key " + std::string(dotted) +
                                             " must contain only [integer, integer] pairs (at " +
                                             location(item.source()) + ")");
                result.push_back({required_scalar<std::int64_t>((*pair)[0], dotted),
                                  required_scalar<std::int64_t>((*pair)[1], dotted)});
            }
            return result;
        }
        if (category == schema::ValueCategory::float_array) {
            std::vector<double> result;
            result.reserve(array->size());
            for (const auto& item : *array) {
                if (item.is_integer())
                    result.push_back(
                        static_cast<double>(required_scalar<std::int64_t>(item, dotted)));
                else if (item.is_floating_point())
                    result.push_back(required_scalar<double>(item, dotted));
                else
                    throw ConfigurationError("TOML key " + std::string(dotted) +
                                             " must contain only numbers (at " +
                                             location(item.source()) + ")");
            }
            return result;
        }
        std::vector<std::int64_t> result;
        result.reserve(array->size());
        for (const auto& item : *array) {
            if (!item.is_integer())
                throw ConfigurationError("TOML key " + std::string(dotted) +
                                         " must contain only integers (at " +
                                         location(item.source()) + ")");
            result.push_back(required_scalar<std::int64_t>(item, dotted));
        }
        return result;
    }
    throw ConfigurationError("TOML key " + std::string(dotted) + " has an unsupported value type");
}

bool apply_if_present(ConfigurationValues& values, const toml::table& table,
                      const schema::Descriptor& descriptor) {
    const auto* node = table.get(descriptor.name);
    if (!node)
        return false;
    try {
        apply_configuration_value(values, descriptor.key,
                                  configuration_value(*node, descriptor.key, descriptor.category),
                                  "TOML key");
    } catch (const ConfigurationError& error) {
        located_error(*node, error.what());
    }
    const auto source = node->source();
    values.source_locations.emplace(
        descriptor.key, SourceLocation{source.path ? *source.path : std::string{"<toml>"},
                                       source.begin.line, source.begin.column});
    return true;
}

void apply_schema_section(ConfigurationValues& values, const toml::table& table,
                          std::string_view section) {
    reject_unknown(table, schema_keys(section), section.empty() ? "" : std::string(section) + ".");
    for (const auto& descriptor : schema::descriptors) {
        if (descriptor.section != section)
            continue;
        if (descriptor.category == schema::ValueCategory::table) {
            if (const auto* nested = optional_table(table, descriptor.name, descriptor.key))
                apply_schema_section(values, *nested, descriptor.key);
        } else {
            apply_if_present(values, table, descriptor);
        }
    }
}

} // namespace

ConfigurationValues parse_toml_configuration(const std::filesystem::path& path) {
    const auto path_text = path.string();
    if (path_text.empty())
        throw ConfigurationError("TOML input path must not be empty");
    if (path_text.find('\0') != std::string::npos)
        throw ConfigurationError("TOML input path contains a null byte: " + path_text);
    std::error_code status_error;
    const auto status = std::filesystem::status(path, status_error);
    if (status_error)
        throw FrontendIoError("cannot inspect TOML input " + path.string() + ": " +
                              status_error.message());
    if (status.type() != std::filesystem::file_type::regular &&
        status.type() != std::filesystem::file_type::fifo)
        throw FrontendIoError("TOML input is not a regular file or FIFO: " + path.string());

    toml::table root;
    try {
        if (status.type() == std::filesystem::file_type::regular) {
            root = toml::parse_file(path.string());
        } else {
            std::ifstream stream(path, std::ios::binary);
            if (!stream)
                throw FrontendIoError("cannot open TOML input: " + path.string());
            std::ostringstream content;
            content << stream.rdbuf();
            if (stream.bad())
                throw FrontendIoError("failed while reading TOML input: " + path.string());
            root = toml::parse(std::move(content).str(), path.string());
        }
    } catch (const toml::parse_error& error) {
        if (error.source().begin.line == 0U)
            throw FrontendIoError("cannot open TOML input: " + path.string());
        throw ConfigurationError(location(error.source()) +
                                 ": invalid TOML: " + std::string(error.description()));
    } catch (const std::bad_alloc&) {
        throw ConfigurationError(path.string() + ": TOML allocation failed");
    }

    reject_unknown(root, schema_keys(""), "");
    (void)required_table(root, "input");
    ConfigurationValues values;
    apply_schema_section(values, root, "");
    if (values.fcidump.empty())
        throw ConfigurationError("input.fcidump must be a nonempty string (in " + path.string() +
                                 ")");
    return values;
}

} // namespace vm::frontend
