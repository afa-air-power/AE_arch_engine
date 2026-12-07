#include "engine_pipeline.hpp"
#include "wave_control.hpp"
#include "wave_semantic_tokenizer.hpp"
#include <cassert>

using namespace ae::mind;

int main() {
    WaveControlBus off;
    assert(off.propose({}).empty());
    auto disabled = off.validate({WaveControlAction::TIME_RAY_LONG, 16, 1});
    assert(!disabled.accepted && !disabled.enabled);

    WaveControlBus bus(true);
    auto decision = bus.validate({WaveControlAction::TIME_RAY_LONG, 16, 1});
    assert(decision.accepted && decision.time_ray_window == 16);
    auto rejected = bus.validate({WaveControlAction::TIME_RAY_LONG, 100, 1});
    assert(!rejected.accepted && rejected.reason_code == WaveControlReason::BOUNDS);

    WaveTrace trace;
    trace.enabled = true;
    trace.node_count = 1;
    WaveTraceTick tick;
    tick.node_values = {0.5F};
    tick.mean_abs_state = 0.5F;
    trace.ticks.push_back(tick);
    auto feedback = bus.measure(trace, decision);
    assert(feedback.accepted == 1 && feedback.tokens.size() == 1);

    AEEnginePipeline pipeline(128, 4);
    const auto edge_count = pipeline.thought_graph().all_edges.size();
    const auto root = pipeline.thought_graph().current_root;
    ControlContext context;
    context.rag_target_hint = 17;
    context.dinitz_budget = 1;
    context.dinitz_threshold = 1;
    context.thought_root = 3;
    context.time_ray_window = 4;
    const auto controlled_async = pipeline.infer_with_control("graph", context, true);
    const auto controlled_sync = pipeline.infer_with_control("graph", context, false);
    assert(controlled_async.centroid_id == pipeline.rag().locate_centroid_cluster(17).first);
    assert(controlled_async.max_flow <= 1);
    assert(controlled_async.time_ray.forward_cascade_score == controlled_sync.time_ray.forward_cascade_score);
    assert(controlled_async.time_ray.backward_consistency_score == controlled_sync.time_ray.backward_consistency_score);
    assert(pipeline.thought_graph().all_edges.size() == edge_count);
    assert(pipeline.thought_graph().current_root == root);

    ControlContext invalid = context;
    invalid.version = 99;
    bool threw = false;
    try { (void)pipeline.infer_with_control("graph", invalid, false); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    assert(pipeline.thought_graph().all_edges.size() == edge_count);
}
