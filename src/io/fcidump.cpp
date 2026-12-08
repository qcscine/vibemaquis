#include "io/fcidump.hpp"
#include "base/text.hpp"

#include "base/call_site.hpp"
#include "dmrg/hamiltonian/integrals.hpp"
#include "dmrg/support/checked_size.hpp"
#include "dmrg/support/errors.hpp"
#include "linalg/dense_matrix.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <ios>
#include <istream>
#include <limits>
#include <map>
#include <new>
#include <optional>
#include <source_location>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace vibemaquis::dmrg_detail {
namespace {

[[noreturn]] void fcidump_error(std::size_t line, std::string message) {
    throw ValidationError("FCIDUMP line " + std::to_string(line) + ": " + std::move(message));
}

std::string uppercase(std::string value);

struct HeaderBuffer {
    std::string text;
    std::vector<std::size_t> lines;
    std::size_t opener_line = 1U;

    void append(std::string_view value, std::size_t line) {
        const auto upper = uppercase(std::string(value));
        text.append(upper);
        lines.insert(lines.end(), upper.size(), line);
        text.push_back('\n');
        lines.push_back(line);
    }

    [[nodiscard]] std::size_t line(std::size_t offset) const noexcept {
        return offset < lines.size() ? lines[offset] : opener_line;
    }
};

std::string trim(std::string value) {
    const auto nonspace = [](unsigned char c) { return !std::isspace(c); };
    value.erase(value.begin(), std::find_if(value.begin(), value.end(), nonspace));
    value.erase(std::find_if(value.rbegin(), value.rend(), nonspace).base(), value.end());
    return value;
}

std::string uppercase(std::string value) {
    for (char& c : value)
        c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return value;
}

bool token_boundary(char value) {
    return std::isspace(static_cast<unsigned char>(value)) || value == ',';
}

std::optional<std::size_t> header_terminator(std::string_view line) {
    const auto upper = uppercase(std::string(line));
    for (std::size_t i = 0; i < upper.size(); ++i) {
        const bool left = i == 0U || token_boundary(upper[i - 1U]);
        if (!left)
            continue;
        if (upper.compare(i, 4U, "&END") == 0) {
            const auto end = i + 4U;
            if (end == upper.size() || token_boundary(upper[end]) || upper[end] == '!' ||
                upper[end] == '#')
                return i;
        }
        if (upper[i] == '/') {
            const auto end = i + 1U;
            if (end == upper.size() || token_boundary(upper[end]) || upper[end] == '!' ||
                upper[end] == '#')
                return i;
        }
    }
    return std::nullopt;
}

std::string_view without_comment(std::string_view line) {
    const auto bang = line.find('!');
    const auto hash = line.find('#');
    return line.substr(0, std::min(bang, hash));
}

// Where the value of namelist key `key` begins, or npos; a key given twice is an error.
std::size_t key_position(const HeaderBuffer& header, std::string_view key) {
    const auto& text = header.text;
    std::size_t found = std::string::npos;
    std::size_t position = 0;
    while ((position = text.find(key, position)) != std::string::npos) {
        const bool left_ok =
            position == 0U || (!std::isalnum(static_cast<unsigned char>(text[position - 1U])) &&
                               text[position - 1U] != '_');
        std::size_t equals = position + key.size();
        while (equals < text.size() && std::isspace(static_cast<unsigned char>(text[equals])))
            ++equals;
        if (left_ok && equals < text.size() && text[equals] == '=') {
            if (found != std::string::npos)
                fcidump_error(header.line(position), "header repeats " + std::string(key));
            found = equals + 1U;
        }
        position += key.size();
    }
    return found;
}

// Whether a header number ending at `end` is followed by a namelist delimiter.
bool header_value_ends(const std::string& text, std::size_t end) {
    return end == text.size() || std::isspace(static_cast<unsigned char>(text[end])) ||
           text[end] == ',' || text[end] == '&' || text[end] == '/' || text[end] == '$';
}

int parse_header_integer(const HeaderBuffer& header, std::string_view key, bool required,
                         int fallback = 0) {
    const auto begin_key = key_position(header, key);
    if (begin_key == std::string::npos) {
        if (required)
            fcidump_error(header.opener_line, "header is missing " + std::string(key));
        return fallback;
    }
    std::size_t begin = begin_key;
    while (begin < header.text.size() &&
           std::isspace(static_cast<unsigned char>(header.text[begin])))
        ++begin;
    std::size_t end = begin;
    if (end < header.text.size() && (header.text[end] == '+' || header.text[end] == '-'))
        ++end;
    while (end < header.text.size() && std::isdigit(static_cast<unsigned char>(header.text[end])))
        ++end;
    if (end == begin ||
        (end == begin + 1U && (header.text[begin] == '+' || header.text[begin] == '-')) ||
        !header_value_ends(header.text, end))
        fcidump_error(
            header.line(begin_key),
            "header has malformed " + std::string(key) + ": value '" +
                header.text.substr(begin, header.text.find_first_of(" \t\r\n,&/$", begin) - begin) +
                "'");
    std::size_t used = 0;
    long long value = 0;
    try {
        value = std::stoll(header.text.substr(begin, end - begin), &used);
    } catch (...) {
        fcidump_error(header.line(begin_key),
                      "header integer is out of range: " + std::string(key) + " = '" +
                          header.text.substr(begin, end - begin) + "'");
    }
    if (used != end - begin || value < std::numeric_limits<int>::min() ||
        value > std::numeric_limits<int>::max())
        fcidump_error(header.line(begin_key),
                      "header integer is out of range: " + std::string(key) + " = '" +
                          header.text.substr(begin, end - begin) + "', allowed " +
                          vm::base::text(std::numeric_limits<int>::min()) + " to " +
                          vm::base::text(std::numeric_limits<int>::max()));
    return static_cast<int>(value);
}

std::vector<int> parse_header_list(const HeaderBuffer& header, std::string_view key) {
    const auto begin_key = key_position(header, key);
    if (begin_key == std::string::npos)
        return {};
    std::vector<int> result;
    std::size_t position = begin_key;
    for (;;) {
        while (position < header.text.size() &&
               (std::isspace(static_cast<unsigned char>(header.text[position])) ||
                header.text[position] == ','))
            ++position;
        if (position >= header.text.size() || header.text[position] == '&' ||
            header.text[position] == '/' || header.text[position] == '$' ||
            std::isalpha(static_cast<unsigned char>(header.text[position])))
            break;
        std::size_t end = position;
        if (header.text[end] == '+' || header.text[end] == '-')
            ++end;
        while (end < header.text.size() &&
               std::isdigit(static_cast<unsigned char>(header.text[end])))
            ++end;
        if (end == position ||
            (end == position + 1U &&
             (header.text[position] == '+' || header.text[position] == '-')) ||
            !header_value_ends(header.text, end))
            fcidump_error(
                header.line(position),
                "header has malformed " + std::string(key) + ": value '" +
                    header.text.substr(
                        position, header.text.find_first_of(" \t\r\n,&/$", position) - position) +
                    "'");
        try {
            result.push_back(std::stoi(header.text.substr(position, end - position)));
        } catch (...) {
            fcidump_error(header.line(position),
                          "header list integer is out of range: " + std::string(key) + " entry '" +
                              header.text.substr(position, end - position) + "'");
        }
        position = end;
    }
    return result;
}

using OneBodyKey = std::array<std::size_t, 2>;
using TwoBodyKey = std::array<std::size_t, 4>;

struct OwnedValue {
    double coefficient = 0.0;
    std::size_t row = 0;
};

OneBodyKey canonical_one_body(std::size_t i, std::size_t j) {
    if (j < i)
        std::swap(i, j);
    return {i, j};
}

TwoBodyKey canonical_two_body(std::size_t i, std::size_t j, std::size_t k, std::size_t l) {
    auto first = canonical_one_body(i, j);
    auto second = canonical_one_body(k, l);
    if (second < first)
        std::swap(first, second);
    return {first[0], first[1], second[0], second[1]};
}

template <class Key>
void own_value(std::map<Key, OwnedValue>& values, const Key& key, double coefficient,
               std::size_t row, std::string_view kind) {
    const auto [owner, inserted] = values.emplace(key, OwnedValue{coefficient, row});
    if (!inserted && !integral_mates_agree(owner->second.coefficient, coefficient))
        fcidump_error(row, std::string(kind) + " symmetry conflict with line " +
                               vm::base::text(owner->second.row) + ": value " +
                               vm::base::text(coefficient) + " vs " +
                               vm::base::text(owner->second.coefficient));
}

void own_core(std::optional<OwnedValue>& core, double coefficient, std::size_t row) {
    if (!core) {
        core = OwnedValue{coefficient, row};
    } else if (!integral_mates_agree(core->coefficient, coefficient)) {
        fcidump_error(row, "core symmetry conflict with line " + vm::base::text(core->row) +
                               ": value " + vm::base::text(coefficient) + " vs " +
                               vm::base::text(core->coefficient));
    }
}

} // namespace

ParsedInput parse_fcidump(std::istream& input) {
    std::size_t reported_norb = 0U;
    try {
        std::string line;
        HeaderBuffer header;
        bool opened = false;
        bool ended = false;
        std::size_t physical_line = 0U;
        while (std::getline(input, line)) {
            ++physical_line;
            const auto content = without_comment(line);
            std::string_view header_content;
            if (!opened) {
                const auto first = content.find_first_not_of(" \t\r");
                if (first == std::string_view::npos)
                    continue;
                const auto upper = uppercase(std::string(content.substr(first)));
                if (upper.compare(0U, 4U, "&FCI") != 0 ||
                    (upper.size() > 4U && !token_boundary(upper[4U])))
                    fcidump_error(physical_line, "header must begin with &FCI: found '" +
                                                     upper.substr(0U, 16U) + "'");
                opened = true;
                header.opener_line = physical_line;
                header_content = content.substr(first + 4U);
            } else {
                header_content = content;
            }
            if (const auto terminator = header_terminator(header_content)) {
                header.append(header_content.substr(0U, *terminator), physical_line);
                ended = true;
                break;
            }
            header.append(header_content, physical_line);
        }
        if (!input.good() && !input.eof())
            fcidump_error(std::max<std::size_t>(1U, physical_line),
                          "input read failed" +
                              vm::base::call_site(std::source_location::current()));
        if (!opened)
            fcidump_error(1U, "header has no FCI namelist");
        if (!ended)
            fcidump_error(std::max(header.opener_line, physical_line),
                          "header has no terminator: header opened at line " +
                              vm::base::text(header.opener_line));

        const auto field_line = [&](std::string_view key) {
            const auto position = key_position(header, key);
            return position == std::string::npos ? header.opener_line : header.line(position);
        };
        const int norb_value = parse_header_integer(header, "NORB", true);
        if (norb_value <= 0)
            fcidump_error(field_line("NORB"),
                          "NORB must be positive: NORB = " + vm::base::text(norb_value));
        ParsedInput parsed;
        auto& out = parsed.integrals;
        out.norb = static_cast<std::size_t>(norb_value);
        reported_norb = out.norb;
        out.nelec = parse_header_integer(header, "NELEC", true);
        out.ms2 = parse_header_integer(header, "MS2", false, 0);
        out.orbsym = parse_header_list(header, "ORBSYM");
        if (parse_header_integer(header, "IUHF", false, 0) != 0)
            fcidump_error(field_line("IUHF"),
                          "unrestricted (IUHF) integrals are not supported: IUHF = " +
                              vm::base::text(parse_header_integer(header, "IUHF", false, 0)));
        const auto capacity = static_cast<long long>(2) * static_cast<long long>(norb_value);
        if (out.nelec < 0 || static_cast<long long>(out.nelec) > capacity)
            fcidump_error(field_line("NELEC"), "NELEC is outside the active-space range: NELEC = " +
                                                   vm::base::text(out.nelec) + ", allowed 0 to " +
                                                   vm::base::text(capacity) +
                                                   " for NORB = " + vm::base::text(out.norb));
        if (!out.orbsym.empty() && out.orbsym.size() != out.norb)
            fcidump_error(field_line("ORBSYM"), "ORBSYM length must equal NORB: ORBSYM has " +
                                                    vm::base::text(out.orbsym.size()) +
                                                    " entries, NORB = " + vm::base::text(out.norb));
        for (const int irrep : out.orbsym)
            if (irrep < 1 || irrep > 8)
                fcidump_error(field_line("ORBSYM"),
                              "ORBSYM entries must be in [1,8]: found " + vm::base::text(irrep));

        std::size_t n4 = 0U;
        try {
            const auto counts = checked_dense_integral_counts(out.norb);
            n4 = counts.second;
            (void)checked_vector_bytes<double>(n4, "two-body integral owner");
        } catch (const ValidationError& error) {
            fcidump_error(field_line("NORB"), error.what());
        }

        std::map<OneBodyKey, OwnedValue> one_body;
        std::map<TwoBodyKey, OwnedValue> two_body;
        std::optional<OwnedValue> core;
        while (std::getline(input, line)) {
            ++physical_line;
            auto value = trim(std::string(without_comment(line)));
            if (value.empty())
                continue;
            for (char& c : value)
                if (c == 'd' || c == 'D')
                    c = 'E';
            std::istringstream row(value);
            double coefficient = 0.0;
            int i = 0, j = 0, k = 0, l = 0;
            std::string trailing;
            if (!(row >> coefficient >> i >> j >> k >> l) || (row >> trailing))
                fcidump_error(physical_line, "malformed integral record: '" + value + "'");
            if (!std::isfinite(coefficient))
                fcidump_error(physical_line, "integral coefficient is nonfinite: '" + value + "'");
            const auto in_range = [&](int index) {
                return index >= 1 && static_cast<std::size_t>(index) <= out.norb;
            };
            if (i == 0 && j == 0 && k == 0 && l == 0) {
                own_core(core, coefficient, physical_line);
            } else if (in_range(i) && in_range(j) && k == 0 && l == 0) {
                own_value(one_body,
                          canonical_one_body(static_cast<std::size_t>(i - 1),
                                             static_cast<std::size_t>(j - 1)),
                          coefficient, physical_line, "one-body");
                ++parsed.one_body_nrecords;
            } else if (in_range(i) && j == 0 && k == 0 && l == 0) {
                // An orbital energy (Molpro, OpenMolcas): not part of the Hamiltonian.
            } else if (in_range(i) && in_range(j) && in_range(k) && in_range(l)) {
                own_value(two_body,
                          canonical_two_body(
                              static_cast<std::size_t>(i - 1), static_cast<std::size_t>(j - 1),
                              static_cast<std::size_t>(k - 1), static_cast<std::size_t>(l - 1)),
                          coefficient, physical_line, "two-body");
                ++parsed.two_body_nrecords;
            } else {
                fcidump_error(physical_line,
                              "integral record has invalid index/sentinel layout: indices " +
                                  vm::base::text(i) + " " + vm::base::text(j) + " " +
                                  vm::base::text(k) + " " + vm::base::text(l) +
                                  " with NORB = " + vm::base::text(out.norb));
            }
        }
        if (!input.good() && !input.eof())
            fcidump_error(std::max<std::size_t>(1U, physical_line),
                          "input read failed" +
                              vm::base::call_site(std::source_location::current()));

        out.core_energy = core ? core->coefficient : 0.0;
        out.one_body = DenseMatrix<double>(out.norb, out.norb);
        out.one_body.fill(0.0);
        for (const auto& [key, owned] : one_body) {
            out.one_body(key[0], key[1]) = owned.coefficient;
            out.one_body(key[1], key[0]) = owned.coefficient;
        }
        out.two_body.norb = out.norb;
        out.two_body.data.assign(n4, 0.0);
        for (const auto& [key, owned] : two_body)
            assign_two_body_orbit(out.two_body, two_body_orbit(key[0], key[1], key[2], key[3]),
                                  owned.coefficient);
        return parsed;
    } catch (const std::bad_alloc&) {
        throw ValidationError("FCIDUMP integral allocation failed: NORB = " +
                              vm::base::text(reported_norb));
    } catch (const std::length_error&) {
        throw ValidationError("FCIDUMP integral allocation exceeds container capacity: NORB = " +
                              vm::base::text(reported_norb));
    }
}

namespace {
class StringViewStreamBuffer final : public std::streambuf {
public:
    explicit StringViewStreamBuffer(std::string_view text) {
        auto* begin = const_cast<char*>(text.data());
        setg(begin, begin, begin + text.size());
    }
};
} // namespace

ParsedInput parse_fcidump(std::string_view text) {
    if (text.empty())
        throw ValidationError("FCIDUMP line 1: input is empty");
    StringViewStreamBuffer buffer(text);
    std::istream input(&buffer);
    return parse_fcidump(input);
}

ParsedInput parse_fcidump_file(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        const auto error = std::error_code(errno, std::generic_category()).message();
        throw FcidumpIoError("cannot open FCIDUMP path " + path.string() + ": " + error);
    }
    std::error_code status_error;
    const auto type = std::filesystem::status(path, status_error).type();
    if (!status_error && type != std::filesystem::file_type::regular &&
        type != std::filesystem::file_type::fifo)
        throw FcidumpIoError("FCIDUMP path is not a regular file or FIFO: " + path.string());
    try {
        input.exceptions(std::ios::badbit);
        return parse_fcidump(input);
    } catch (const std::ios_base::failure& error) {
        throw FcidumpIoError("cannot read FCIDUMP path " + path.string() + ": " +
                             error.code().message());
    } catch (const ValidationError& error) {
        constexpr std::string_view prefix = "FCIDUMP line ";
        const std::string message = error.what();
        if (message.starts_with(prefix)) {
            const auto separator = message.find(':', prefix.size());
            if (separator != std::string::npos)
                throw ValidationError(path.string() + ":" +
                                      message.substr(prefix.size(), separator - prefix.size()) +
                                      message.substr(separator));
        }
        throw;
    }
}

} // namespace vibemaquis::dmrg_detail
