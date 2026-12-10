#pragma once
// ============================================================================
// AE Arch Engine (AE::mind1_v1.1_Stable) — Pure C ABI for Python/Rust/Go FFI
// Author: Andrey Firstov (IU5 BMSTU)
// ADR: docs/adr/0011-c-abi-and-python-bindings.md
// ============================================================================

#include "config.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ADR-0011: docs/adr/0011-c-abi-and-python-bindings.md
// Непрозрачный handle: клиент не видит C++-типы и не управляет памятью внутри.
typedef struct AEEngineHandle AEEngineHandle;

// ADR-0011: docs/adr/0011-c-abi-and-python-bindings.md
// POD-метрики фиксированного размера; поля должны совпадать с ae_engine.py.
typedef enum AEStatus {
    AE_STATUS_OK = 0,
    AE_STATUS_INVALID_ARGUMENT = 1,
    AE_STATUS_INFERENCE_ERROR = 2,
    AE_STATUS_BUFFER_TOO_SMALL = 3
} AEStatus;

typedef enum AEOutputField {
    AE_OUTPUT_AST = 0,
    AE_OUTPUT_TRACE = 1,
    AE_OUTPUT_NATURAL_LANGUAGE = 2,
    AE_OUTPUT_NATURAL_LANGUAGE_FEEDBACK = 3,
    AE_OUTPUT_WAVE_TRACE = 4,
    AE_OUTPUT_ERROR = 5
} AEOutputField;

// Versioned per-request controls. Initialize with ae_inference_request_init()
// so all optional controls use pipeline defaults (-1).
typedef struct AEInferenceRequest {
    uint32_t struct_size;
    uint32_t version;
    const char* query_utf8;
    int32_t rag_target_hint;
    int32_t dinitz_budget;
    int32_t dinitz_threshold;
    int32_t thought_root;
    int32_t time_ray_window;
    uint8_t run_time_ray_async;
    uint8_t reserved[7];
} AEInferenceRequest;

#define AE_INFERENCE_REQUEST_VERSION AE_CONFIG_INFERENCE_REQUEST_VERSION

// Initialize a request with the current struct size/version and default controls.
void ae_inference_request_init(AEInferenceRequest* request);

typedef struct AEInferenceMetrics {
    uint64_t morpheme_mask;
    int32_t matched_morphemes;
    int32_t centroid_id;
    int32_t centroid_hops;
    int32_t max_flow;
    int32_t path_bottleneck;
    int32_t path_length;
    int32_t path_nodes[32];
    double latency_us;
    double forward_cascade_score;
    double backward_consistency_score;
    int32_t anomalies_pruned;
    double time_ray_elapsed_us;
    size_t estimated_tokens;

    /* Natural-language round-trip (must stay in sync with ae_engine.py). */
    double nl_cluster_recall;
    double nl_cluster_precision;
    int32_t nl_reparsed_morphemes;
    int32_t nl_refinement_passes;
    int32_t nl_consistent;
} AEInferenceMetrics;

// ADR-0011: docs/adr/0011-c-abi-and-python-bindings.md
AEEngineHandle* ae_engine_create(int32_t rag_nodes, int32_t rag_avg_degree);
// ADR-0011: docs/adr/0011-c-abi-and-python-bindings.md
void ae_engine_destroy(AEEngineHandle* handle);

// ADR-0002: docs/adr/0002-morphemic-patricia-trie.md
// ADR-0011: docs/adr/0011-c-abi-and-python-bindings.md
void ae_engine_add_morpheme(AEEngineHandle* handle,
                            const char* word,
                            int32_t morpheme_id,
                            uint8_t morpheme_type,
                            uint64_t compatibility_mask);

// ADR-0005: docs/adr/0005-thought-graph-mst-lca.md
void ae_engine_reroot(AEEngineHandle* handle, int32_t new_root);

// ADR-0010: docs/adr/0010-unified-pipeline.md
// ADR-0011: docs/adr/0011-c-abi-and-python-bindings.md
int32_t ae_engine_infer(AEEngineHandle* handle,
                        const char* query_utf8,
                        int32_t target_hint,
                        AEInferenceMetrics* out_metrics);

// Flexible request API. Outputs remain owned by handle until the next inference
// or destroy. Multiple engines may be used independently; one handle must be
// externally synchronized across concurrent calls.
int32_t ae_engine_infer_v1(AEEngineHandle* handle,
                           const AEInferenceRequest* request,
                           AEInferenceMetrics* out_metrics);

// Copy any last-result text into a caller-owned UTF-8 buffer. `required_bytes`
// includes the trailing NUL. Pass buffer=NULL/capacity=0 to query the size.
// Returns AE_STATUS_BUFFER_TOO_SMALL if capacity is insufficient.
int32_t ae_engine_copy_last_output(const AEEngineHandle* handle,
                                   AEOutputField field,
                                   char* buffer,
                                   size_t capacity,
                                   size_t* required_bytes);

// Version and struct-size negotiation for FFI clients.
uint32_t ae_c_api_version(void);
size_t ae_inference_metrics_size(void);
size_t ae_inference_request_size(void);

// ADR-0007: docs/adr/0007-verified-ast-prompt.md
// ADR-0011: docs/adr/0011-c-abi-and-python-bindings.md
// Возвращают const char*, принадлежащий handle; живут до следующего infer/destroy.
const char* ae_engine_get_last_ast(const AEEngineHandle* handle);
const char* ae_engine_get_last_trace(const AEEngineHandle* handle);
// ADR-0008: docs/adr/0008-natural-language-round-trip.md
const char* ae_engine_get_last_nl(const AEEngineHandle* handle);
const char* ae_engine_get_last_nl_feedback(const AEEngineHandle* handle);
// ADR-0015: docs/adr/0015-wave-context-control.md
// JSON for the last request: per-tick node values, reader context, edge
// activity and the context command. Empty string if the trace is disabled.
const char* ae_engine_get_last_wave_trace(const AEEngineHandle* handle);

#ifdef __cplusplus
}
#endif
