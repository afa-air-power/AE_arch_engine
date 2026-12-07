# Typed WaveControlBus

`WaveControlBus` translates deterministic semantic wave tokens into typed,
validated proposals and measured feedback. It is default-off, request-local,
allocation-bounded by the current trace, and cannot execute arbitrary code.

The legacy `WaveControlPolicy` API remains available. `ControlContext` (version 1) is the explicit request-local actuator API. It can
safely select the RAG target before lookup, and carries Dinitz budget/threshold,
thought-root, and Time-Ray controls with bounds validation. `infer_with_control`
keeps the legacy `infer` signature intact. RAG and graph storage are never
mutated: Dinitz runs on a value copy, while root requests remain diagnostic until
a transactional graph-copy actuator is added. Invalid versions/values fall back
to legacy defaults.
Thought-root requests remain diagnostics unless explicit context control is
enabled; topology mutation/spawn is intentionally outside this bus.

Feedback reports accepted/rejected counts, action, requested/observed values,
and aggregate wave activity. A future tick can consume these typed tokens
without changing the legacy inference signature.
