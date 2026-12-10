#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ae::mind {

// Lexical evidence only: no scope, syntax, entailment, or factual verification.
// Input is UTF-8; offsets are half-open byte ranges in the original input.
// Case folding covers ASCII and Russian Cyrillic (including Ё), not all Unicode.
// The dictionaries are deliberately finite; forms absent from them are ignored.
enum class SemanticEvidenceKind { negation, modality, term };

struct SemanticEvidence {
    SemanticEvidenceKind kind;
    std::string normalized;
    std::size_t begin;
    std::size_t end;
};

struct SemanticFrame {
    std::vector<SemanticEvidence> evidence;
};

namespace semantic_frame_detail {
struct Codepoint {
    std::uint32_t value;
    std::size_t size;
};

inline Codepoint decode(std::string_view s, std::size_t pos) {
    const auto first = static_cast<unsigned char>(s[pos]);
    if (first < 0x80) return {first, 1};
    unsigned count = first >= 0xC2 && first <= 0xDF ? 2 :
                     first >= 0xE0 && first <= 0xEF ? 3 :
                     first >= 0xF0 && first <= 0xF4 ? 4 : 0;
    if (!count || pos + count > s.size()) return {0x110000, 1};
    std::uint32_t cp = first & (0x7F >> count);
    for (unsigned i = 1; i < count; ++i) {
        auto byte = static_cast<unsigned char>(s[pos + i]);
        if ((byte & 0xC0) != 0x80) return {0x110000, 1};
        cp = (cp << 6) | (byte & 0x3F);
    }
    if ((count == 2 && cp < 0x80) || (count == 3 && cp < 0x800) ||
        (count == 4 && cp < 0x10000) || cp > 0x10FFFF ||
        (cp >= 0xD800 && cp <= 0xDFFF)) return {0x110000, 1};
    return {cp, count};
}

inline bool word(std::uint32_t cp) {
    if (cp < 128) return (cp >= 'a' && cp <= 'z') ||
                         (cp >= 'A' && cp <= 'Z') ||
                         (cp >= '0' && cp <= '9') || cp == '_' || cp == '\'';
    // Keep unknown characters attached to words rather than matching a
    // dictionary entry inside another script. Recognize common punctuation.
    return !(cp == 0xA0 || (cp >= 0x2000 && cp <= 0x206F) ||
             (cp >= 0x3000 && cp <= 0x303F) || cp == 0xAB || cp == 0xBB);
}

inline void append_utf8(std::string& out, std::uint32_t cp) {
    if (cp < 0x80) out.push_back(static_cast<char>(cp));
    else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else out.push_back('\xFF');
}

inline std::string fold(std::string_view text) {
    std::string result;
    for (std::size_t i = 0; i < text.size();) {
        auto [cp, size] = decode(text, i);
        if (cp >= 'A' && cp <= 'Z') cp += 'a' - 'A';
        else if (cp >= 0x410 && cp <= 0x42F) cp += 0x20;
        else if (cp == 0x401) cp = 0x451;
        append_utf8(result, cp);
        i += size;
    }
    return result;
}

struct Entry { std::string_view token; SemanticEvidenceKind kind; std::string_view normalized; };
inline constexpr Entry entries[] = {
    {"not", SemanticEvidenceKind::negation, "not"},
    {"no", SemanticEvidenceKind::negation, "not"},
    {"never", SemanticEvidenceKind::negation, "not"},
    {"without", SemanticEvidenceKind::negation, "not"},
    {"не", SemanticEvidenceKind::negation, "not"},
    {"нет", SemanticEvidenceKind::negation, "not"},
    {"никогда", SemanticEvidenceKind::negation, "not"},
    {"без", SemanticEvidenceKind::negation, "not"},
    {"нельзя", SemanticEvidenceKind::negation, "not"},
    {"may", SemanticEvidenceKind::modality, "possibility"},
    {"might", SemanticEvidenceKind::modality, "possibility"},
    {"can", SemanticEvidenceKind::modality, "possibility"},
    {"может", SemanticEvidenceKind::modality, "possibility"},
    {"возможно", SemanticEvidenceKind::modality, "possibility"},
    {"must", SemanticEvidenceKind::modality, "necessity"},
    {"should", SemanticEvidenceKind::modality, "necessity"},
    {"должен", SemanticEvidenceKind::modality, "necessity"},
    {"должна", SemanticEvidenceKind::modality, "necessity"},
    {"нужно", SemanticEvidenceKind::modality, "necessity"},
    {"ai", SemanticEvidenceKind::term, "artificial_intelligence"},
    {"ии", SemanticEvidenceKind::term, "artificial_intelligence"},
    {"model", SemanticEvidenceKind::term, "model"},
    {"models", SemanticEvidenceKind::term, "model"},
    {"модель", SemanticEvidenceKind::term, "model"},
    {"модели", SemanticEvidenceKind::term, "model"},
};
} // namespace semantic_frame_detail

inline SemanticFrame parse_semantic_frame(std::string_view text) {
    using namespace semantic_frame_detail;
    SemanticFrame frame;
    std::size_t pos = 0;
    while (pos < text.size()) {
        auto cp = decode(text, pos);
        if (!word(cp.value)) { pos += cp.size; continue; }
        const auto begin = pos;
        do {
            pos += cp.size;
            if (pos == text.size()) break;
            cp = decode(text, pos);
        } while (word(cp.value));
        const auto token = fold(text.substr(begin, pos - begin));
        for (const auto& entry : entries) {
            if (token == entry.token) {
                frame.evidence.push_back({entry.kind, std::string(entry.normalized), begin, pos});
                break;
            }
        }
    }
    return frame;
}
} // namespace ae::mind
