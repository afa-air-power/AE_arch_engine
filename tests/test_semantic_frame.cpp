#include "semantic_frame.hpp"

#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>

using namespace ae::mind;

static void check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

int main() {
    const std::string input = "НЕ, Model может; ИИ not MUST модели";
    const auto frame = parse_semantic_frame(input);
    check(frame.evidence.size() == 7, "evidence count");
    const std::string_view tokens[] = {"НЕ", "Model", "может", "ИИ", "not", "MUST", "модели"};
    const std::string_view normalized[] = {"not", "model", "possibility", "artificial_intelligence", "not", "necessity", "model"};
    const SemanticEvidenceKind kinds[] = {SemanticEvidenceKind::negation, SemanticEvidenceKind::term,
        SemanticEvidenceKind::modality, SemanticEvidenceKind::term, SemanticEvidenceKind::negation,
        SemanticEvidenceKind::modality, SemanticEvidenceKind::term};
    std::size_t previous = 0;
    for (std::size_t i = 0; i < frame.evidence.size(); ++i) {
        const auto& e = frame.evidence[i];
        check(e.begin >= previous && e.end <= input.size() && e.begin < e.end, "byte range");
        check(input.substr(e.begin, e.end - e.begin) == tokens[i], "original byte slice");
        check(e.normalized == normalized[i] && e.kind == kinds[i], "kind and normalization");
        previous = e.end;
    }
    check(parse_semantic_frame("notable nobody cannot небо модельный models2 ai_1 can't").evidence.empty(), "no substring matches");
    check(parse_semantic_frame("«НЕ»—НЕТ:НИКОГДА").evidence.size() == 3, "cyrillic case and punctuation");
    check(parse_semantic_frame("МОЖЕТ MODEL models модель МОДЕЛИ").evidence.size() == 5, "dictionary forms");
    check(parse_semantic_frame("").evidence.empty(), "empty input");
    check(parse_semantic_frame(std::string("not\xFF", 4)).evidence.empty(), "invalid UTF-8 does not split token");
    check(parse_semantic_frame("ёжЁ НЕ").evidence.size() == 1, "yo and uppercase handling");
}
