#include "wave_semantic_tokenizer.hpp"
#include "wave_control.hpp"
#include <cassert>
#include <iostream>

using namespace ae::mind;

int main() {
    WaveTrace trace;
    trace.enabled = true;
    trace.node_count = 2;
    trace.ticks = {
        WaveTraceTick{{0.2F, 0.0F}, {0.0F}, {}, 0.1F, 1, 0.1F},
        WaveTraceTick{{0.5F, -0.3F}, {0.2F},
                      {{0, 1, 1.0F, 0.4F, false}, {1, 0, 1.0F, -0.3F, true}},
                      0.8F, 2, 0.4F}};
    WaveSemanticTokenizer tokenizer;
    const auto first = tokenizer.tokenize(trace);
    const auto second = tokenizer.tokenize(trace);
    assert(first == second);
    assert(!first.empty());
    assert(first[0].symbol == WaveSemanticSymbol::TEMPERATURE_LOW);
    bool rising = false, context = false, feedback = false;
    for (const auto& token : first) {
        rising |= token.symbol == WaveSemanticSymbol::RISING;
        context |= token.symbol == WaveSemanticSymbol::CONTEXT_ACTIVE;
        feedback |= token.symbol == WaveSemanticSymbol::FEEDBACK_ACTIVITY;
    }
    assert(rising && context && feedback);
    assert(tokenizer.fingerprint(trace) == tokenizer.fingerprint(trace));
    const auto disabled = WaveControlPolicy{}.decide(trace);
    assert(!disabled.enabled && !disabled.accepted && disabled.time_ray_window == 8);
    const auto enabled = WaveControlPolicy{}.decide(trace, true);
    assert(enabled.enabled && enabled.accepted);
    assert(enabled.action == WaveControlAction::TIME_RAY_LONG);
    assert(enabled.time_ray_window == 16);
    trace.enabled = false;
    assert(tokenizer.tokenize(trace).empty());
    std::cout << "wave semantic tokenizer tests passed\n";
}
