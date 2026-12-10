#pragma once

/* Named public defaults, ABI constants and benchmark workload settings.
 * ABI-sensitive and topology constants must not be tuned independently of
 * clients and checkpoint formats. Algorithmic literals remain local until
 * their invariants and compatibility are explicitly defined.
 */

#define AE_CONFIG_API_VERSION 1u
#define AE_CONFIG_INFERENCE_REQUEST_VERSION 1u
#define AE_CONFIG_DEFAULT_RAG_NODES 100000
#define AE_CONFIG_DEFAULT_RAG_AVG_DEGREE 6
#define AE_CONFIG_DEFAULT_SUBGRAPH_NODES 64

/* Benchmark workload settings; changing these changes the measured work. */
#define AE_CONFIG_BENCH_KERNEL_ITERS 100000
#define AE_CONFIG_BENCH_TRIE_ITERS 200000
#define AE_CONFIG_BENCH_PARSER_ITERS 20000
#define AE_CONFIG_BENCH_CENTROID_ITERS 1000000
#define AE_CONFIG_BENCH_LCA_ITERS 1000000
#define AE_CONFIG_BENCH_REROOT_ITERS 200000
#define AE_CONFIG_BENCH_DINITZ_ITERS 200000
#define AE_CONFIG_BENCH_PIPELINE_SYNC_ITERS 2000
#define AE_CONFIG_BENCH_PIPELINE_ASYNC_ITERS 500
#define AE_CONFIG_BENCH_REPEATS 5
#define AE_CONFIG_BENCH_RAG_NODES 50000
#define AE_CONFIG_BENCH_RAG_AVG_DEGREE 6
#define AE_CONFIG_BENCH_TARGET_HINT 14158

#define AE_CONFIG_BENCHLINE_WIDTH 42

/* Internal implementation knob; does not change the API or benchmark load. */
#define AE_CONFIG_TAYLOR_UNROLL_FACTOR 1
