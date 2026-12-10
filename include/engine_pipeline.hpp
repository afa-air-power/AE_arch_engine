#pragma once
// ============================================================================
// AE Arch Engine (AE::mind_v1.1_Stable)
// Unified End-to-End Inference Pipeline
// Author: Andrey Firstov (IU5 BMSTU)
// ADR: docs/adr/0010-unified-pipeline.md
// ============================================================================

#include "config.h"
#include "semantic_frame.hpp"
#include "algorithm_features.hpp"
#include "dinitz_decoder.hpp"
#include "lang/parser.hpp"
#include "mega_rag_centroid.hpp"
#include "morphemic_trie.hpp"
#include "natural_language_output.hpp"
#include "taylor_intent_kernel.hpp"
#include "thought_graph.hpp"
#include "time_ray_ast.hpp"
#include "wave_neural_core.hpp"
#include "wave_trainer.hpp"
#include "wave_control.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>
#include <optional>
#include <string>

namespace ae::mind {

// Per-edge activity captured after a tick. `activity` is derived from the
// source node state, edge weight and the tick temperature; it is a diagnostic
// observable, not a replay of the exact propagation product.
struct WaveEdgeTrace {
    int source = 0;
    int destination = 0;
    float weight = 0.0F;
    float activity = 0.0F;
    bool feedback = false;
};

// One synchronous wave tick. `node_values` has one scalar per graph node,
// `context` is the reader context (dimension 1 in the current runtime), and
// `edges` preserves the outgoing edge order used by WaveNeuralCore.
struct WaveTraceTick {
    std::vector<float> node_values;
    std::vector<float> context;
    std::vector<WaveEdgeTrace> edges;
    float temperature = 0.0F;
    int active_nodes = 0;
    float mean_abs_state = 0.0F;
};

// Observable runtime trace for the three request-local ticks. The pipeline
// still does not persist per-request wave state between inferences.
struct WaveTrace {
    int node_count = 0;
    int vector_dimension = 0;
    std::vector<WaveTraceTick> ticks;
    std::vector<float> final_node_values;
    std::vector<float> final_context;
    WaveNeuralCore::ContextCommand context_command{};
    bool enabled = false;
};

struct InferenceResult {
    SemanticFrame semantic_frame;
    std::array<float, TaylorIntentKernel::INTENT_DIM> intent_vector{};
    lang::ParseResult morphology;
    MorphemicPatriciaTrie::SentenceAnalysis sentence;
    std::uint64_t morpheme_mask = 0;
    int matched_morphemes = 0;
    int centroid_id = 0;
    int centroid_hops = 0;
    int max_flow = 0;
    int path_bottleneck = 0;
    float wave_temperature = 0.0F;
    WaveTrace wave_trace;
    WaveControlDecision wave_control_decision;
    WaveControlFeedback wave_control_feedback;
    std::vector<int> optimal_path;
    TimeRayReport time_ray;
    ASTPromptResult ast;
    NaturalLanguageReport natural_language;
    double latency_us = 0.0;
};

// ADR-0010: docs/adr/0010-unified-pipeline.md
// Сигналы, которые считают алгоритмы ядра до AST/NL-стадии. Используются и
// конвейером вывода, и извлечением признаков для обучаемой модели, поэтому
// обучение и runtime видят одно и то же представление.
struct CoreSignals {
    lang::ParseResult morphology;
    std::array<float, TaylorIntentKernel::INTENT_DIM> intent{};
    std::uint64_t morpheme_mask = 0;
    int matched_morphemes = 0;
    std::array<std::uint16_t, 20> cluster_counts{};
    MorphemicPatriciaTrie::SentenceAnalysis sentence;
    int centroid_id = 0;
    int centroid_hops = 0;
    int max_flow = 0;
    int path_bottleneck = 0;
    float wave_temperature = 0.0F;
    WaveTrace wave_trace;
    WaveControlDecision wave_control_decision;
    WaveControlFeedback wave_control_feedback;
    std::vector<int> optimal_path;
    double latency_us = 0.0;
};

class AEEnginePipeline {
public:
    static constexpr int DEFAULT_SUBGRAPH_NODES = AE_CONFIG_DEFAULT_SUBGRAPH_NODES;

    // ADR-0010: docs/adr/0010-unified-pipeline.md
    // Единственный источник топологии: из topology строятся и MST, и поток.
    explicit AEEnginePipeline(int rag_nodes = AE_CONFIG_DEFAULT_RAG_NODES,
                              int rag_avg_degree = AE_CONFIG_DEFAULT_RAG_AVG_DEGREE);

    // ADR-0002: docs/adr/0002-morphemic-patricia-trie.md
    // ADR-0011: docs/adr/0011-c-abi-and-python-bindings.md
    void add_morpheme(std::string_view word, int id,
                      MorphemicPatriciaTrie::MorphemeType type,
                      std::uint64_t compatibility_mask);

    // ADR-0005: docs/adr/0005-thought-graph-mst-lca.md
    void reroot_thought_graph(int new_root) noexcept;

    void enable_wave_context_control(bool enabled) noexcept {
        wave_context_control_ = enabled;
    }

    // Optional, default-off control-token policy. It only selects a bounded
    // Time-Ray window; it never receives the source mask or performs I/O.
    void enable_wave_control(bool enabled) noexcept { wave_control_enabled_ = enabled; }
    [[nodiscard]] bool wave_control_enabled() const noexcept { return wave_control_enabled_; }

    // Applies a validated trained parameter set to each request-local wave copy.
    // Request state is never persisted between inferences.
    [[nodiscard]] WaveTrainer make_wave_trainer() const;
    void apply_wave_trainer(const WaveTrainer& trainer);
    void clear_wave_trainer() noexcept;
    [[nodiscard]] bool has_wave_trainer() const noexcept;

    // ADR-0012: docs/adr/0012-trainable-graph-contour.md
    // Признаки, снятые с алгоритмов ядра (см. algorithm_features.hpp).
    [[nodiscard]] AlgorithmFeatureVector extract_features(std::string_view query,
                                                          int target_hint = -1);

    [[nodiscard]] const ThoughtGraphTopology& thought_graph() const noexcept {
        return thought_graph_;
    }

    [[nodiscard]] const MorphemicPatriciaTrie& trie() const noexcept {
        return trie_;
    }

    [[nodiscard]] const MegaRAGCentroidGraph& rag() const noexcept {
        return rag_;
    }

    [[nodiscard]] DinitzGraphDecoder& decoder() noexcept {
        return decoder_;
    }

    [[nodiscard]] const DinitzGraphDecoder& decoder() const noexcept {
        return decoder_;
    }

    // ADR-0015: docs/adr/0015-wave-context-control.md
    InferenceResult infer_with_control(std::string_view query,
                                       const ControlContext& context,
                                       bool run_time_ray_async = true);

private:
    // ADR-0010: docs/adr/0010-unified-pipeline.md
    // Ядро: морфология -> интент -> маска -> центроид -> поток -> путь.
    // latency_us фиксируется здесь, до Time-Ray/AST/NL.
    [[nodiscard]] CoreSignals compute_core_signals(std::string_view query,
                                                   int target_hint,
                                                   const ControlContext* control = nullptr,
                                                   ThoughtGraphTopology* graph = nullptr);
    [[nodiscard]] InferenceResult infer_impl(std::string_view query,
                                             const ControlContext* control,
                                             bool run_time_ray_async);

    TaylorIntentKernel intent_kernel_;
    MorphemicPatriciaTrie trie_;
    MegaRAGCentroidGraph rag_;
    ThoughtGraphTopology thought_graph_;
    DinitzGraphDecoder decoder_;
    std::optional<WaveTrainer> wave_trainer_;
    mutable std::mutex wave_trainer_mutex_;
    bool wave_context_control_ = true;
    bool wave_control_enabled_ = false;
    int sink_node_ = DEFAULT_SUBGRAPH_NODES - 1;
};

} // namespace ae::mind
