#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace ae::mind {
struct WaveTrace;
struct WaveSemanticToken;

enum class WaveControlAction : std::uint8_t {
    NONE, TIME_RAY_SHORT, TIME_RAY_LONG, RAG_TARGET_HINT,
    RAG_CENTROID_SELECT, DINITZ_FLOW_BUDGET, DINITZ_FLOW_THRESHOLD,
    THOUGHT_ROOT_REQUEST
};

enum class WaveControlReason : std::uint8_t { ACCEPTED, DISABLED, INVALID, UNSUPPORTED, BOUNDS };

struct WaveControlDecision {
    bool enabled = false;
    bool accepted = false;
    WaveControlAction action = WaveControlAction::NONE;
    int time_ray_window = 8;
    int rag_target_hint = -1;
    int flow_budget = -1;
    int flow_threshold = -1;
    int requested_root = -1;
    WaveControlReason reason_code = WaveControlReason::DISABLED;
    std::string reason = "disabled";
};

// A bounded, typed proposal. Values are data only: the bus never executes code.
struct WaveControlProposal {
    WaveControlAction action = WaveControlAction::NONE;
    int value = 0;
    std::uint32_t token_count = 0;
};

struct WaveFeedbackToken {
    WaveControlAction action = WaveControlAction::NONE;
    bool applied = false;
    int requested = 0;
    int observed = 0;
    float metric = 0.0F;
    std::string reason;
};

struct WaveControlFeedback {
    std::vector<WaveFeedbackToken> tokens;
    std::size_t accepted = 0;
    std::size_t rejected = 0;
    float activity = 0.0F;
    std::string stage;
};

// Versioned, request-local controls. A zero value means "use the pipeline default".
// This object is immutable input to an inference and never aliases engine state.
struct ControlContext {
    static constexpr std::uint32_t CURRENT_VERSION = 1;
    std::uint32_t version = CURRENT_VERSION;
    int rag_target_hint = -1;
    int dinitz_budget = -1;
    int dinitz_threshold = -1;
    int thought_root = -1;
    int time_ray_window = -1;
};

struct ControlValidation {
    bool valid = true;
    std::string reason;
};

// Deterministic, request-local controller. Default construction is disabled.
class WaveControlBus {
public:
    explicit WaveControlBus(bool enabled = false) noexcept : enabled_(enabled) {}
    [[nodiscard]] bool enabled() const noexcept { return enabled_; }
    void set_enabled(bool enabled) noexcept { enabled_ = enabled; }
    [[nodiscard]] std::vector<WaveControlProposal> propose(const std::vector<WaveSemanticToken>& tokens) const;
    [[nodiscard]] WaveControlDecision validate(const WaveControlProposal& proposal) const;
    [[nodiscard]] WaveControlFeedback measure(const WaveTrace& trace,
                                               const WaveControlDecision& decision) const;
    [[nodiscard]] ControlValidation validate(const ControlContext& context, int rag_nodes, int graph_nodes) const noexcept;
    [[nodiscard]] std::vector<WaveControlDecision> actuate(const ControlContext& context, int rag_nodes, int graph_nodes) const;
private:
    bool enabled_ = false;
};

// Legacy policy API retained; it now uses the same typed proposal validation.
class WaveControlPolicy {
public:
    [[nodiscard]] WaveControlDecision decide(const WaveTrace& trace, bool enabled = false) const;
};
} // namespace ae::mind
