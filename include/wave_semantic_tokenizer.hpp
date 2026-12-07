#pragma once
// Deterministic, mask-free translation of observable wave state into symbols.
// The tokenizer intentionally depends on WaveTrace only; it never consumes the
// request's morpheme/source mask or any hidden runtime state.

#include "engine_pipeline.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace ae::mind {

enum class WaveSemanticSymbol : std::uint8_t {
    QUIET,
    RISING,
    FALLING,
    POSITIVE_STABLE,
    NEGATIVE_STABLE,
    TEMPERATURE_LOW,
    TEMPERATURE_HIGH,
    CONTEXT_ACTIVE,
    EDGE_ACTIVITY,
    FEEDBACK_ACTIVITY
};

struct WaveSemanticToken {
    std::size_t tick = 0;
    std::size_t node = 0; // node_count means a tick-level token
    WaveSemanticSymbol symbol = WaveSemanticSymbol::QUIET;
    std::uint8_t magnitude = 0; // deterministic quantization in [0, levels]
    bool operator==(const WaveSemanticToken&) const = default;
};

struct WaveSemanticTokenizerConfig {
    float quiet_threshold = 1.0e-4F;
    float transition_threshold = 1.0e-4F;
    float high_temperature = 0.5F;
    float edge_threshold = 1.0e-4F;
    std::uint8_t magnitude_levels = 7;
};

class WaveSemanticTokenizer {
public:
    explicit WaveSemanticTokenizer(WaveSemanticTokenizerConfig config = {})
        : config_(config) {
        if (!(config_.quiet_threshold >= 0.0F) ||
            !(config_.transition_threshold >= 0.0F) ||
            !(config_.high_temperature >= 0.0F) ||
            !(config_.edge_threshold >= 0.0F) || config_.magnitude_levels == 0)
            throw std::invalid_argument("invalid wave tokenizer configuration");
    }

    [[nodiscard]] const WaveSemanticTokenizerConfig& config() const noexcept { return config_; }

    // Translation order is stable: tick-level tokens, then nodes in ascending
    // index, then edges in their WaveTrace order. No source mask is consulted.
    [[nodiscard]] std::vector<WaveSemanticToken> tokenize(const WaveTrace& trace) const {
        std::vector<WaveSemanticToken> result;
        if (!trace.enabled) return result;
        const auto nodes = checked_node_count(trace);
        std::vector<float> previous(nodes, 0.0F);
        for (std::size_t tick = 0; tick < trace.ticks.size(); ++tick) {
            const auto& frame = trace.ticks[tick];
            if (frame.node_values.size() != nodes)
                throw std::invalid_argument("wave trace node count mismatch");
            result.push_back({tick, nodes, temperature_symbol(frame.temperature),
                              magnitude(std::abs(frame.temperature), config_.high_temperature)});
            if (!frame.context.empty()) {
                float context = 0.0F;
                for (float value : frame.context) {
                    finite(value);
                    context = std::max(context, std::abs(value));
                }
                if (context > config_.quiet_threshold)
                    result.push_back({tick, nodes, WaveSemanticSymbol::CONTEXT_ACTIVE,
                                      magnitude(context, 1.0F)});
            }
            for (std::size_t node = 0; node < nodes; ++node) {
                const float value = frame.node_values[node];
                finite(value);
                result.push_back({tick, node, node_symbol(value, value - previous[node]),
                                  magnitude(std::abs(value), 1.0F)});
                previous[node] = value;
            }
            for (const auto& edge : frame.edges) {
                finite(edge.activity);
                if (std::abs(edge.activity) > config_.edge_threshold)
                    result.push_back({tick, static_cast<std::size_t>(edge.source),
                                      edge.feedback ? WaveSemanticSymbol::FEEDBACK_ACTIVITY
                                                    : WaveSemanticSymbol::EDGE_ACTIVITY,
                                      magnitude(std::abs(edge.activity), 1.0F)});
            }
        }
        return result;
    }

    // Stable FNV-1a digest useful for cache keys and cross-language contract tests.
    [[nodiscard]] std::uint64_t fingerprint(const WaveTrace& trace) const {
        std::uint64_t hash = 1469598103934665603ULL;
        for (const auto& token : tokenize(trace)) {
            const std::uint64_t fields[] = {token.tick, token.node,
                static_cast<std::uint8_t>(token.symbol), token.magnitude};
            for (auto field : fields) {
                for (unsigned shift = 0; shift < 64; shift += 8) {
                    hash ^= (field >> shift) & 0xffU;
                    hash *= 1099511628211ULL;
                }
            }
        }
        return hash;
    }

private:
    static void finite(float value) {
        if (!std::isfinite(value)) throw std::invalid_argument("non-finite wave trace value");
    }
    static std::size_t checked_node_count(const WaveTrace& trace) {
        if (trace.node_count < 0) throw std::invalid_argument("negative wave node count");
        return static_cast<std::size_t>(trace.node_count);
    }
    WaveSemanticSymbol node_symbol(float value, float delta) const noexcept {
        if (std::abs(value) <= config_.quiet_threshold) return WaveSemanticSymbol::QUIET;
        if (delta > config_.transition_threshold) return WaveSemanticSymbol::RISING;
        if (delta < -config_.transition_threshold) return WaveSemanticSymbol::FALLING;
        return value > 0.0F ? WaveSemanticSymbol::POSITIVE_STABLE
                            : WaveSemanticSymbol::NEGATIVE_STABLE;
    }
    WaveSemanticSymbol temperature_symbol(float value) const noexcept {
        return std::abs(value) >= config_.high_temperature
            ? WaveSemanticSymbol::TEMPERATURE_HIGH : WaveSemanticSymbol::TEMPERATURE_LOW;
    }
    std::uint8_t magnitude(float value, float scale) const noexcept {
        if (scale <= 0.0F) return 0;
        const auto quantized = static_cast<unsigned>(std::lround(
            std::min(value / scale, 1.0F) * config_.magnitude_levels));
        return static_cast<std::uint8_t>(std::min<unsigned>(quantized, config_.magnitude_levels));
    }
    WaveSemanticTokenizerConfig config_;
};

} // namespace ae::mind
