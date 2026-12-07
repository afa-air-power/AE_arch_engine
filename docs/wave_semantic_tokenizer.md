# Wave semantic tokenizer

`include/wave_semantic_tokenizer.hpp` is a deterministic, header-only translation
boundary from the public `WaveTrace` observables (`engine_pipeline.hpp`) to a
small stream of `WaveSemanticToken` records. It does **not** accept or inspect a
morpheme/source mask, query text, `InferenceResult`, or live neural state.

For each enabled trace, output order is fixed: tick-level temperature/context
symbols, node symbols in ascending node order, then active edges in the trace's
recorded order. Node symbols describe quiet, rising, falling, and stable signed
state. Magnitudes are bounded integer quantization, making the result suitable
for semantic caches, replay, and bindings. Invalid dimensions or non-finite
observables fail explicitly rather than producing nondeterministic tokens.

The optional pybind11 surface exports `WaveSemanticTokenizer`,
`WaveSemanticToken`, and `WaveSemanticSymbol`; the C++ API remains usable
without Python. `fingerprint()` provides a stable FNV-1a digest of the token
stream for contract tests and cache keys.

## Optional control-token policy

`AEEnginePipeline::enable_wave_control(false)` is default-off and preserves
existing behavior. When explicitly enabled, a deterministic bounded heuristic
may select only a longer Time-Ray window (8 to 16) when the trace contains
active context and a strong rising node. The decision is exposed in
`wave_control_decision`, including a reason for acceptance or rejection. It
never sees the query or morpheme mask, performs no I/O or external side
 effects, and does not mutate graph topology. This is a transparent heuristic,
not a trained agent.
