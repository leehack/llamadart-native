#pragma once

#include <cstdint>
#include <map>
#include <string_view>

namespace llamadart_openvino {

// The other fields describe the build row and may differ across the C boundary.
constexpr std::string_view paired_fields[] = {"owner", "llama.cpp", "ggml", "patches", "target"};

inline bool parse_identity(const char * identity, std::map<std::string_view, std::string_view> & fields) {
    constexpr std::string_view tag = "llamadart-native-build/1";
    constexpr std::string_view value_chars =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._+,-";
    if (!identity) {
        return false;
    }
    std::string_view text(identity);
    if (text.size() <= tag.size() || text.substr(0, tag.size()) != tag || text[tag.size()] != ';') {
        return false;
    }
    text.remove_prefix(tag.size() + 1);
    for (;;) {
        const auto end = text.find(';');
        const auto field = text.substr(0, end);
        const auto equals = field.find('=');
        if (equals == std::string_view::npos || equals == 0 || equals == field.size() - 1) {
            return false;
        }
        const auto key = field.substr(0, equals);
        const auto value = field.substr(equals + 1);
        if (key.find_first_not_of(value_chars) != std::string_view::npos ||
            value.find_first_not_of(value_chars) != std::string_view::npos ||
            !fields.emplace(key, value).second) {
            return false;
        }
        if (end == std::string_view::npos) {
            return true;
        }
        text.remove_prefix(end + 1);
    }
}

inline std::string_view identity_mismatch(const char * core, const char * module) {
    std::map<std::string_view, std::string_view> core_fields, module_fields;
    if (!parse_identity(core, core_fields)) {
        return "core identity";
    }
    if (!parse_identity(module, module_fields)) {
        return "module identity";
    }
    for (const auto key : paired_fields) {
        const auto a = core_fields.find(key);
        const auto b = module_fields.find(key);
        if (a == core_fields.end() || b == module_fields.end() || a->second != b->second) {
            return key;
        }
    }
    return {};
}

struct layout {
    uint32_t tensor;
    uint32_t backend;
    uint32_t device;
    uint32_t buffer;
    uint32_t buffer_type;
    uint32_t max_name;
};

inline bool layout_matches(const layout & a, const layout & b) {
    return a.tensor == b.tensor && a.backend == b.backend && a.device == b.device &&
           a.buffer == b.buffer && a.buffer_type == b.buffer_type && a.max_name == b.max_name;
}

} // namespace llamadart_openvino
