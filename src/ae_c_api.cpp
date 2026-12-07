// ADR: docs/adr/0011-c-abi-and-python-bindings.md
#include "ae_c_api.h"
#include "engine_pipeline.hpp"

#include <algorithm>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>

namespace {

void append_values(std::ostringstream& out, const std::vector<float>& values) {
    out << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) out << ',';
        out << values[i];
    }
    out << ']';
}

// Serialises the request-local trace without breaking the fixed C ABI. The
// caller parses JSON; no pointer into C++ state escapes the handle.
std::string wave_trace_json(const ae::mind::WaveTrace& trace) {
    std::ostringstream out;
    out << std::setprecision(9);
    out << "{\"enabled\":" << (trace.enabled ? "true" : "false")
        << ",\"node_count\":" << trace.node_count
        << ",\"vector_dimension\":" << trace.vector_dimension
        << ",\"ticks\":[";
    for (std::size_t tick = 0; tick < trace.ticks.size(); ++tick) {
        const auto& item = trace.ticks[tick];
        if (tick != 0) out << ',';
        out << "{\"temperature\":" << item.temperature
            << ",\"active_nodes\":" << item.active_nodes
            << ",\"mean_abs_state\":" << item.mean_abs_state
            << ",\"node_values\":";
        append_values(out, item.node_values);
        out << ",\"context\":";
        append_values(out, item.context);
        out << ",\"edges\":[";
        for (std::size_t edge = 0; edge < item.edges.size(); ++edge) {
            const auto& entry = item.edges[edge];
            if (edge != 0) out << ',';
            out << "{\"source\":" << entry.source
                << ",\"destination\":" << entry.destination
                << ",\"weight\":" << entry.weight
                << ",\"activity\":" << entry.activity
                << ",\"feedback\":" << (entry.feedback ? "true" : "false")
                << '}';
        }
        out << "]}";
    }
    out << "],\"final_node_values\":";
    append_values(out, trace.final_node_values);
    out << ",\"final_context\":";
    append_values(out, trace.final_context);
    const auto& command = trace.context_command;
    out << ",\"context_command\":{\"requested_root\":" << command.requested_root
        << ",\"spawn_parent\":" << command.spawn_parent
        << ",\"spawn_strength\":" << command.spawn_strength
        << ",\"graph_shift\":" << command.graph_shift
        << ",\"confidence\":" << command.confidence
        << "}}";
    return out.str();
}

} // namespace

struct AEEngineHandle {
    std::unique_ptr<ae::mind::AEEnginePipeline> pipeline;
    std::string last_ast;
    std::string last_trace;
    std::string last_nl;
    std::string last_nl_feedback;
    std::string last_wave_trace;
};

// ADR-0011: docs/adr/0011-c-abi-and-python-bindings.md
extern "C" {

// ADR-0011: docs/adr/0011-c-abi-and-python-bindings.md
AEEngineHandle* ae_engine_create(int32_t rag_nodes, int32_t rag_avg_degree) {
    auto* h = new AEEngineHandle();
    h->pipeline = std::make_unique<ae::mind::AEEnginePipeline>(rag_nodes, rag_avg_degree);
    return h;
}

// ADR-0011: docs/adr/0011-c-abi-and-python-bindings.md
void ae_engine_destroy(AEEngineHandle* handle) {
    delete handle;
}

// ADR-0002: docs/adr/0002-morphemic-patricia-trie.md
// ADR-0011: docs/adr/0011-c-abi-and-python-bindings.md
void ae_engine_add_morpheme(AEEngineHandle* handle,
                            const char* word,
                            int32_t morpheme_id,
                            uint8_t morpheme_type,
                            uint64_t compatibility_mask) {
    if (!handle || !word) return;
    auto type = static_cast<ae::mind::MorphemicPatriciaTrie::MorphemeType>(morpheme_type & 0x3);
    handle->pipeline->add_morpheme(word, morpheme_id, type, compatibility_mask);
}

// ADR-0005: docs/adr/0005-thought-graph-mst-lca.md
void ae_engine_reroot(AEEngineHandle* handle, int32_t new_root) {
    if (!handle) return;
    handle->pipeline->reroot_thought_graph(new_root);
}

// ADR-0010: docs/adr/0010-unified-pipeline.md
// ADR-0011: docs/adr/0011-c-abi-and-python-bindings.md
// Единственное место, где C++-результат раскладывается в POD-метрики.
int32_t ae_engine_infer(AEEngineHandle* handle,
                        const char* query_utf8,
                        int32_t target_hint,
                        AEInferenceMetrics* out_metrics) {
    if (!handle || !query_utf8) return -1;
    ae::mind::ControlContext context;
    context.rag_target_hint = target_hint;
    auto res = handle->pipeline->infer_with_control(query_utf8, context, true);
    handle->last_ast = res.ast.ast_text;
    handle->last_trace = res.ast.explainable_trace;
    handle->last_nl = res.natural_language.text;
    handle->last_nl_feedback = res.natural_language.feedback;
    handle->last_wave_trace = wave_trace_json(res.wave_trace);

    if (out_metrics) {
        out_metrics->morpheme_mask = res.morpheme_mask;
        out_metrics->matched_morphemes = res.matched_morphemes;
        out_metrics->centroid_id = res.centroid_id;
        out_metrics->centroid_hops = res.centroid_hops;
        out_metrics->max_flow = res.max_flow;
        out_metrics->path_bottleneck = res.path_bottleneck;
        int len = static_cast<int>(std::min<std::size_t>(res.optimal_path.size(), 32));
        out_metrics->path_length = len;
        for (int i = 0; i < len; ++i) {
            out_metrics->path_nodes[i] = res.optimal_path[i];
        }
        out_metrics->latency_us = res.latency_us;
        out_metrics->forward_cascade_score = res.time_ray.forward_cascade_score;
        out_metrics->backward_consistency_score = res.time_ray.backward_consistency_score;
        out_metrics->anomalies_pruned = res.time_ray.anomalies_pruned;
        out_metrics->time_ray_elapsed_us = res.time_ray.elapsed_us;
        out_metrics->estimated_tokens = res.ast.estimated_tokens;
        out_metrics->nl_cluster_recall = res.natural_language.cluster_recall;
        out_metrics->nl_cluster_precision = res.natural_language.cluster_precision;
        out_metrics->nl_reparsed_morphemes = res.natural_language.reparsed_morphemes;
        out_metrics->nl_refinement_passes = res.natural_language.refinement_passes;
        out_metrics->nl_consistent = res.natural_language.consistent ? 1 : 0;
    }
    return 0;
}

// ADR-0007: docs/adr/0007-verified-ast-prompt.md
// ADR-0011: docs/adr/0011-c-abi-and-python-bindings.md
const char* ae_engine_get_last_ast(const AEEngineHandle* handle) {
    if (!handle) return "";
    return handle->last_ast.c_str();
}

// ADR-0007: docs/adr/0007-verified-ast-prompt.md
const char* ae_engine_get_last_trace(const AEEngineHandle* handle) {
    if (!handle) return "";
    return handle->last_trace.c_str();
}

// ADR-0008: docs/adr/0008-natural-language-round-trip.md
const char* ae_engine_get_last_nl(const AEEngineHandle* handle) {
    if (!handle) return "";
    return handle->last_nl.c_str();
}

// ADR-0008:
// ././docs/adr/0008-natural-language-round-trip.md
const char* ae_engine_get_last_nl_feedback(const AEEngineHandle* handle) {
    if (!handle) return "";
    return handle->last_nl_feedback.c_str();
}

// ADR-0015: docs/adr/0015-wave-context-control.md
const char* ae_engine_get_last_wave_trace(const AEEngineHandle* handle) {
    if (!handle) return "";
    return handle->last_wave_trace.c_str();
}

} // extern "C"
