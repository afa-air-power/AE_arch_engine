#include "ae_c_api.h"

#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void print_json_string(const char* text) {
    putchar('"');
    for (const unsigned char* p = (const unsigned char*)text; *p; ++p) {
        switch (*p) {
            case '"': fputs("\\\"", stdout); break;
            case '\\': fputs("\\\\", stdout); break;
            case '\b': fputs("\\b", stdout); break;
            case '\f': fputs("\\f", stdout); break;
            case '\n': fputs("\\n", stdout); break;
            case '\r': fputs("\\r", stdout); break;
            case '\t': fputs("\\t", stdout); break;
            default:
                if (*p < 0x20) printf("\\u%04x", (unsigned)*p);
                else putchar(*p);
        }
    }
    putchar('"');
}

static int copy_output(const AEEngineHandle* engine, AEOutputField field, char** output) {
    size_t required = 0;
    int32_t status = ae_engine_copy_last_output(engine, field, NULL, 0, &required);
    if (status != AE_STATUS_BUFFER_TOO_SMALL || required == 0) return status;
    *output = (char*)malloc(required);
    if (!*output) return -1;
    status = ae_engine_copy_last_output(engine, field, *output, required, &required);
    if (status != AE_STATUS_OK) {
        free(*output);
        *output = NULL;
    }
    return status;
}

static int parse_int(const char* value, int32_t* result) {
    char* end = NULL;
    errno = 0;
    long parsed = strtol(value, &end, 10);
    if (errno || !end || *end || parsed < INT32_MIN || parsed > INT32_MAX) return 0;
    *result = (int32_t)parsed;
    return 1;
}

static void usage(const char* program) {
    fprintf(stderr,
        "Usage: %s [--query TEXT] [--rag-nodes N] [--rag-degree N]\n"
        "          [--target-hint N] [--dinitz-budget N] [--dinitz-threshold N]\n"
        "          [--thought-root N] [--time-ray-window N] [--sync-time-ray]\n",
        program);
}

int main(int argc, char** argv) {
    const char* query = "граф знаний";
    int32_t rag_nodes = 128, rag_degree = 6;
    int32_t target_hint = -1, dinitz_budget = -1, dinitz_threshold = -1;
    int32_t thought_root = -1, time_ray_window = -1;
    int async_time_ray = 1;

    for (int i = 1; i < argc; ++i) {
        const char* option = argv[i];
        if (strcmp(option, "--sync-time-ray") == 0) {
            async_time_ray = 0;
            continue;
        }
        if (i + 1 >= argc) { usage(argv[0]); return 2; }
        const char* value = argv[++i];
        int32_t* destination = NULL;
        if (strcmp(option, "--query") == 0) query = value;
        else if (strcmp(option, "--rag-nodes") == 0) destination = &rag_nodes;
        else if (strcmp(option, "--rag-degree") == 0) destination = &rag_degree;
        else if (strcmp(option, "--target-hint") == 0) destination = &target_hint;
        else if (strcmp(option, "--dinitz-budget") == 0) destination = &dinitz_budget;
        else if (strcmp(option, "--dinitz-threshold") == 0) destination = &dinitz_threshold;
        else if (strcmp(option, "--thought-root") == 0) destination = &thought_root;
        else if (strcmp(option, "--time-ray-window") == 0) destination = &time_ray_window;
        else { usage(argv[0]); return 2; }
        if (destination && !parse_int(value, destination)) {
            fprintf(stderr, "Invalid integer for %s: %s\n", option, value);
            return 2;
        }
    }

    AEEngineHandle* engine = ae_engine_create(rag_nodes, rag_degree);
    if (!engine) { fputs("Engine creation failed\n", stderr); return 1; }

    AEInferenceRequest request;
    ae_inference_request_init(&request);
    request.query_utf8 = query;
    request.rag_target_hint = target_hint;
    request.dinitz_budget = dinitz_budget;
    request.dinitz_threshold = dinitz_threshold;
    request.thought_root = thought_root;
    request.time_ray_window = time_ray_window;
    request.run_time_ray_async = (uint8_t)async_time_ray;

    AEInferenceMetrics metrics;
    int32_t status = ae_engine_infer_v1(engine, &request, &metrics);
    if (status != AE_STATUS_OK) {
        char* error = NULL;
        if (copy_output(engine, AE_OUTPUT_ERROR, &error) == AE_STATUS_OK) {
            fprintf(stderr, "Inference failed (%d): %s\n", status, error);
            free(error);
        } else fprintf(stderr, "Inference failed (%d)\n", status);
        ae_engine_destroy(engine);
        return 1;
    }

    char *ast = NULL, *trace = NULL, *nl = NULL, *feedback = NULL, *wave = NULL;
    if (copy_output(engine, AE_OUTPUT_AST, &ast) != AE_STATUS_OK ||
        copy_output(engine, AE_OUTPUT_TRACE, &trace) != AE_STATUS_OK ||
        copy_output(engine, AE_OUTPUT_NATURAL_LANGUAGE, &nl) != AE_STATUS_OK ||
        copy_output(engine, AE_OUTPUT_NATURAL_LANGUAGE_FEEDBACK, &feedback) != AE_STATUS_OK ||
        copy_output(engine, AE_OUTPUT_WAVE_TRACE, &wave) != AE_STATUS_OK) {
        fputs("Could not copy inference output\n", stderr);
        free(ast); free(trace); free(nl); free(feedback); free(wave);
        ae_engine_destroy(engine);
        return 1;
    }

    printf("{\"api_version\":%" PRIu32 ",\"query\":", ae_c_api_version());
    print_json_string(query);
    printf(",\"metrics\":{\"morpheme_mask\":\"0x%" PRIX64
           "\",\"matched_morphemes\":%" PRId32 ",\"max_flow\":%" PRId32
           ",\"path_bottleneck\":%" PRId32 ",\"latency_us\":%.3f"
           ",\"nl_cluster_recall\":%.4f,\"nl_cluster_precision\":%.4f"
           ",\"nl_consistent\":%s,\"path\":[",
           metrics.morpheme_mask, metrics.matched_morphemes, metrics.max_flow,
           metrics.path_bottleneck, metrics.latency_us, metrics.nl_cluster_recall,
           metrics.nl_cluster_precision, metrics.nl_consistent ? "true" : "false");
    for (int32_t i = 0; i < metrics.path_length; ++i)
        printf("%s%d", i ? "," : "", metrics.path_nodes[i]);
    fputs("]},\"ast\":", stdout); print_json_string(ast);
    fputs(",\"trace\":", stdout); print_json_string(trace);
    fputs(",\"natural_language\":", stdout); print_json_string(nl);
    fputs(",\"natural_language_feedback\":", stdout); print_json_string(feedback);
    fputs(",\"wave_trace\":", stdout); fputs(wave, stdout);
    fputs("}\n", stdout);

    free(ast); free(trace); free(nl); free(feedback); free(wave);
    ae_engine_destroy(engine);
    return 0;
}
