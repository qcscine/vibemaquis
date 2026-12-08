#pragma once

#include <ostream>
#include <string>
#include <string_view>

namespace vm::detail {

inline void append_hex_escape(std::string& out, unsigned char byte) {
    constexpr char hex[] = "0123456789abcdef";
    out += "\\u00";
    out.push_back(hex[byte >> 4U]);
    out.push_back(hex[byte & 0x0fU]);
}

inline std::size_t utf8_sequence_length(std::string_view value, std::size_t offset) {
    const auto first = static_cast<unsigned char>(value[offset]);
    std::size_t length = 0;
    if (first >= 0xc2U && first <= 0xdfU)
        length = 2U;
    else if (first >= 0xe0U && first <= 0xefU)
        length = 3U;
    else if (first >= 0xf0U && first <= 0xf4U)
        length = 4U;
    else
        return 0U;
    if (offset + length > value.size())
        return 0U;
    for (std::size_t i = 1U; i < length; ++i) {
        const auto continuation = static_cast<unsigned char>(value[offset + i]);
        if ((continuation & 0xc0U) != 0x80U)
            return 0U;
    }
    const auto second = static_cast<unsigned char>(value[offset + 1U]);
    if ((first == 0xe0U && second < 0xa0U) || (first == 0xedU && second >= 0xa0U) ||
        (first == 0xf0U && second < 0x90U) || (first == 0xf4U && second >= 0x90U))
        return 0U;
    return length;
}

inline std::string json_quote(std::string_view value) {
    std::string out;
    out.reserve(value.size() + 2U);
    out.push_back('"');
    for (std::size_t i = 0; i < value.size();) {
        const auto byte = static_cast<unsigned char>(value[i]);
        switch (byte) {
        case '"':
            out += "\\\"";
            ++i;
            continue;
        case '\\':
            out += "\\\\";
            ++i;
            continue;
        case '\b':
            out += "\\b";
            ++i;
            continue;
        case '\f':
            out += "\\f";
            ++i;
            continue;
        case '\n':
            out += "\\n";
            ++i;
            continue;
        case '\r':
            out += "\\r";
            ++i;
            continue;
        case '\t':
            out += "\\t";
            ++i;
            continue;
        default:
            break;
        }
        if (byte < 0x20U) {
            append_hex_escape(out, byte);
            ++i;
        } else if (byte < 0x80U) {
            out.push_back(static_cast<char>(byte));
            ++i;
        } else {
            const auto length = utf8_sequence_length(value, i);
            if (length == 0U) {
                append_hex_escape(out, byte);
                ++i;
            } else {
                out.append(value.substr(i, length));
                i += length;
            }
        }
    }
    out.push_back('"');
    return out;
}

// A JSON array of the range's values, each written with operator<<.
template <class Range>
void json_array(std::ostream& out, const Range& values) {
    out << '[';
    bool first = true;
    for (const auto& value : values) {
        if (!first)
            out << ',';
        first = false;
        out << value;
    }
    out << ']';
}

} // namespace vm::detail
