// ADR: docs/adr/0010-unified-pipeline.md
#include "engine_pipeline.hpp"

#include <chrono>
#include <cmath>
#include <future>
#include <random>
#include "wave_semantic_tokenizer.hpp"
#include "wave_control.hpp"

namespace ae::mind {

std::vector<WaveControlProposal> WaveControlBus::propose(
    const std::vector<WaveSemanticToken>& tokens) const {
    std::vector<WaveControlProposal> result;
    if (!enabled_) return result;
    bool context = false;
    bool rising = false;
    bool feedback = false;
    for (const auto& token : tokens) {
        context |= token.symbol == WaveSemanticSymbol::CONTEXT_ACTIVE;
        rising |= token.symbol == WaveSemanticSymbol::RISING && token.magnitude >= 4;
        feedback |= token.symbol == WaveSemanticSymbol::FEEDBACK_ACTIVITY;
    }
    if (context && rising) result.push_back({WaveControlAction::TIME_RAY_LONG, 16, 1});
    if (context && feedback) result.push_back({WaveControlAction::DINITZ_FLOW_THRESHOLD, 1, 1});
    return result;
}

WaveControlDecision WaveControlBus::validate(const WaveControlProposal& proposal) const {
    WaveControlDecision result;
    result.enabled = enabled_;
    result.action = proposal.action;
    if (!enabled_) return result;
    result.reason_code = WaveControlReason::INVALID;
    result.reason = "unknown control action";
    switch (proposal.action) {
    case WaveControlAction::TIME_RAY_SHORT:
    case WaveControlAction::TIME_RAY_LONG:
        if (proposal.value >= 4 && proposal.value <= 16) {
            result.accepted = true; result.time_ray_window = proposal.value;
            result.reason_code = WaveControlReason::ACCEPTED; result.reason = "bounded time-ray window";
        } else { result.reason_code = WaveControlReason::BOUNDS; result.reason = "time-ray window out of bounds"; }
        break;
    case WaveControlAction::DINITZ_FLOW_THRESHOLD:
        if (proposal.value >= 0 && proposal.value <= 1000000) {
            result.accepted = true; result.flow_threshold = proposal.value;
            result.reason_code = WaveControlReason::ACCEPTED; result.reason = "bounded flow threshold";
        } else { result.reason_code = WaveControlReason::BOUNDS; result.reason = "flow threshold out of bounds"; }
        break;
    default:
        result.reason_code = WaveControlReason::UNSUPPORTED;
        result.reason = "actuator is not exposed by the current runtime";
        break;
    }
    return result;
}

WaveControlFeedback WaveControlBus::measure(const WaveTrace& trace,
                                             const WaveControlDecision& decision) const {
    WaveControlFeedback feedback;
    float activity = 0.0F;
    for (const auto& tick : trace.ticks) activity += tick.mean_abs_state;
    feedback.activity = activity;
    feedback.tokens.push_back({decision.action, decision.accepted, decision.time_ray_window,
                               trace.ticks.empty() ? 0 : static_cast<int>(trace.ticks.size()),
                               activity, decision.reason});
    if (decision.accepted) ++feedback.accepted; else ++feedback.rejected;
    return feedback;
}

ControlValidation WaveControlBus::validate(const ControlContext& context,
                                           int rag_nodes, int graph_nodes) const noexcept {
    ControlValidation result;
    if (context.version != ControlContext::CURRENT_VERSION) { result.valid = false; result.reason = "unsupported control context version"; return result; }
    if (rag_nodes <= 0 || graph_nodes <= 0) { result.valid = false; result.reason = "invalid graph dimensions"; return result; }
    if (context.rag_target_hint >= rag_nodes || context.rag_target_hint < -1 ||
        context.thought_root >= graph_nodes || context.thought_root < -1 ||
        context.dinitz_budget == 0 || context.dinitz_budget < -1 ||
        context.dinitz_budget > 1000000 || context.dinitz_threshold < -1 ||
        context.dinitz_threshold > 1000000 || context.time_ray_window == 0 ||
        context.time_ray_window < -1 ||
        (context.time_ray_window != -1 && context.time_ray_window < 4) ||
        context.time_ray_window > 16) { result.valid = false; result.reason = "control value out of bounds"; }
    return result;
}

std::vector<WaveControlDecision> WaveControlBus::actuate(const ControlContext& context,
                                                         int rag_nodes, int graph_nodes) const {
    std::vector<WaveControlDecision> result;
    const auto validation = validate(context, rag_nodes, graph_nodes);
    if (!validation.valid || !enabled_) return result;
    auto add = [&](WaveControlAction action, int value) {
        auto decision = validate({action, value, 1});
        if (decision.accepted) result.push_back(decision);
    };
    if (context.rag_target_hint >= 0) add(WaveControlAction::RAG_TARGET_HINT, context.rag_target_hint);
    if (context.dinitz_budget > 0) add(WaveControlAction::DINITZ_FLOW_BUDGET, context.dinitz_budget);
    if (context.dinitz_threshold >= 0) add(WaveControlAction::DINITZ_FLOW_THRESHOLD, context.dinitz_threshold);
    if (context.thought_root >= 0) add(WaveControlAction::THOUGHT_ROOT_REQUEST, context.thought_root);
    if (context.time_ray_window > 0) add(WaveControlAction::TIME_RAY_LONG, context.time_ray_window);
    return result;
}

WaveControlDecision WaveControlPolicy::decide(const WaveTrace& trace, bool enabled) const {
    WaveControlBus bus(enabled);
    if (!enabled) return bus.validate({});
    if (!trace.enabled || trace.ticks.empty()) {
        auto result = bus.validate({});
        result.reason = "no enabled wave trace";
        result.reason_code = WaveControlReason::INVALID;
        return result;
    }
    const auto tokens = WaveSemanticTokenizer{}.tokenize(trace);
    const auto proposals = bus.propose(tokens);
    return proposals.empty() ? bus.validate({}) : bus.validate(proposals.front());
}

namespace {

// Слово — та же граница, что использует морфемный trie: байты >= 0x80,
// латиница, цифры, '_' и апостроф.
bool is_word_byte(unsigned char byte) noexcept {
    return byte >= 0x80 || (byte >= '0' && byte <= '9') ||
           (byte >= 'A' && byte <= 'Z') || (byte >= 'a' && byte <= 'z') ||
           byte == '_' || byte == '\'';
}

std::size_t count_words(std::string_view text) noexcept {
    std::size_t words = 0;
    bool inside = false;
    for (char ch : text) {
        const bool word = is_word_byte(static_cast<unsigned char>(ch));
        if (word && !inside) ++words;
        inside = word;
    }
    return words;
}

// Captures the state that WaveNeuralCore leaves behind after one tick. The
// per-edge `activity` is the same product the tick added to the destination
// pending buffer: source state * edge weight * tick temperature.
void capture_wave_tick(const WaveNeuralCore& wave, std::size_t active,
                       std::size_t reader, WaveTraceTick& tick) {
    const std::size_t nodes = wave.neuron_count();
    tick.node_values.resize(nodes);
    float absolute_sum = 0.0F;
    for (std::size_t node = 0; node < nodes; ++node) {
        const float value = wave.value_data(node)[0];
        tick.node_values[node] = value;
        absolute_sum += std::abs(value);
    }
    tick.mean_abs_state =
        nodes == 0 ? 0.0F : absolute_sum / static_cast<float>(nodes);
    tick.active_nodes = static_cast<int>(active);
    tick.temperature = wave.temperature();
    tick.context = wave.context(reader);

    tick.edges.clear();
    for (std::size_t source = 0; source < nodes; ++source) {
        const float source_value = tick.node_values[source];
        for (const auto& edge : wave.outgoing_edges(source)) {
            tick.edges.push_back(WaveEdgeTrace{
                static_cast<int>(source),
                static_cast<int>(edge.destination),
                edge.weight,
                source_value * edge.weight * tick.temperature,
                edge.feedback});
        }
    }
}

} // namespace

// ADR-0010: docs/adr/0010-unified-pipeline.md
// Единый источник топологии: граф мыслей и сеть Диница строятся из одного
AEEnginePipeline::AEEnginePipeline(int rag_nodes, int rag_avg_degree)
    : intent_kernel_(42),
      trie_(),
      rag_(rag_nodes, rag_avg_degree),
      thought_graph_(),
      decoder_(DEFAULT_SUBGRAPH_NODES) {
    rag_.build_centroid_index();

    // Единый источник топологии: граф мыслей и сеть Диница строятся из одного
    // набора рёбер, поэтому цепочка, которую печатает AST, является настоящим
    // путём в остовном дереве (совпадают parent_id / depth / LCA).
    std::vector<ThoughtGraphTopology::Edge> topology;
    std::mt19937 sub_rng(2026);

    // 1. Семантические цепочки root -> sink. Инвариантная цепочка размечена
    //    тегами 0..4 (они всегда входят в BASE_MASK) и гарантирует, что путь
    //    существует при любой булевой маске. Остальные цепочки размечены
    //    тегами 28 + cluster, поэтому открываются только теми морфемными
    //    кластерами, которые реально встретились в запросе.
    struct ChainSpec {
        std::array<int, 6> nodes;
        MorphemicPatriciaTrie::Semantic cluster;
        bool invariant;
        int capacity;
        int step;
    };

    constexpr int sink = DEFAULT_SUBGRAPH_NODES - 1;
    const std::array<ChainSpec, 10> chains{{
        {{0, 8, 21, 38, 52, sink}, MorphemicPatriciaTrie::Semantic::GRAPH, true, 200, 20},
        {{0, 3, 17, 29, 47, sink}, MorphemicPatriciaTrie::Semantic::KNOW, false, 90, 10},
        {{0, 6, 24, 35, 49, sink}, MorphemicPatriciaTrie::Semantic::FLOW, false, 80, 10},
        {{0, 12, 27, 41, 56, sink}, MorphemicPatriciaTrie::Semantic::TEXT, false, 70, 10},
        {{0, 5, 19, 33, 45, sink}, MorphemicPatriciaTrie::Semantic::NUM, false, 60, 10},
        {{0, 10, 25, 37, 51, sink}, MorphemicPatriciaTrie::Semantic::COMPUTE, false, 55, 8},
        {{0, 14, 26, 39, 54, sink}, MorphemicPatriciaTrie::Semantic::MIND, false, 50, 8},
        {{0, 2, 16, 31, 44, sink}, MorphemicPatriciaTrie::Semantic::GRAPH, false, 45, 6},
        {{0, 7, 22, 34, 48, sink}, MorphemicPatriciaTrie::Semantic::NET, false, 40, 6},
        {{0, 11, 28, 40, 53, sink}, MorphemicPatriciaTrie::Semantic::ACTION, false, 35, 5},
    }};

    std::array<bool, DEFAULT_SUBGRAPH_NODES> used{};
    used[0] = true;
    used[sink] = true;
    for (const auto& chain : chains) {
        for (int node : chain.nodes) used[node] = true;
        int capacity = chain.capacity;
        for (std::size_t i = 0; i + 1 < chain.nodes.size(); ++i) {
            std::uint8_t tag = chain.invariant
                ? static_cast<std::uint8_t>(i)
                : static_cast<std::uint8_t>(28 + static_cast<int>(chain.cluster));
            topology.push_back({chain.nodes[i], chain.nodes[i + 1], capacity,
                                static_cast<int>(topology.size()), tag});
            capacity = std::max(1, capacity - chain.step);
        }
    }

    // 2. Ветви: оставшиеся вершины цепляются к более ранним. Тег — кластер,
    //    поэтому проводимость ветвей тоже зависит от морфемной маски.
    for (int i = 1; i < DEFAULT_SUBGRAPH_NODES; ++i) {
        if (used[i]) continue;
        int parent = static_cast<int>(sub_rng() % static_cast<unsigned>(i));
        int w = 40 + static_cast<int>(sub_rng() % 60);
        std::uint8_t tag = static_cast<std::uint8_t>(28 + sub_rng() % 20);
        topology.push_back({parent, i, w, static_cast<int>(topology.size()), tag});
    }

    // 3. Хорды создают циклы: в остовное дерево они не входят, но участвуют
    //    в максимальном потоке, поэтому max_flow зависит от маски запроса.
    for (int h = 0; h < 24; ++h) {
        int u = 1 + static_cast<int>(sub_rng() % (DEFAULT_SUBGRAPH_NODES / 2));
        int v = (DEFAULT_SUBGRAPH_NODES / 2) +
                static_cast<int>(sub_rng() % (DEFAULT_SUBGRAPH_NODES / 2));
        int w = 25 + static_cast<int>(sub_rng() % 50);
        std::uint8_t tag = static_cast<std::uint8_t>(28 + sub_rng() % 20);
        topology.push_back({u, v, w, static_cast<int>(topology.size()), tag});
    }

    thought_graph_.init_from_subgraph(DEFAULT_SUBGRAPH_NODES, topology);

    for (const auto& edge : topology) {
        decoder_.add_static_edge(edge.u, edge.v, edge.weight, edge.tag);
    }
}

// ADR-0002: docs/adr/0002-morphemic-patricia-trie.md
// ADR-0011: docs/adr/0011-c-abi-and-python-bindings.md
void AEEnginePipeline::add_morpheme(std::string_view word, int id,
                                    MorphemicPatriciaTrie::MorphemeType type,
                                    std::uint64_t compatibility_mask) {
    trie_.insert(word, id, type, compatibility_mask);
}

// ADR-0005: docs/adr/0005-thought-graph-mst-lca.md
void AEEnginePipeline::reroot_thought_graph(int new_root) noexcept {
    thought_graph_.reroot(new_root);
}

WaveTrainer AEEnginePipeline::make_wave_trainer() const {
    WaveNeuralCore wave(DEFAULT_SUBGRAPH_NODES, 1, WaveNeuralCore::Activation::tanh(), 1);
    auto parameters = wave.parameters();
    parameters.feedback_learning_rate = 0.0F;
    parameters.coefficient_learning_rate = 0.0F;
    wave.set_parameters(parameters);
    wave.set_node_role(0, WaveNeuralCore::NodeRole::CONTEXT_CONTROLLER);
    wave.set_node_role(sink_node_, WaveNeuralCore::NodeRole::CONTEXT_READER);
    for (const auto& edge : thought_graph_.all_edges) {
        if (edge.u == edge.v) continue;
        wave.add_edge(static_cast<std::size_t>(std::min(edge.u, edge.v)),
                      static_cast<std::size_t>(std::max(edge.u, edge.v)),
                      static_cast<float>(edge.weight) / 1000.0F);
    }
    return WaveTrainer(wave);
}

void AEEnginePipeline::apply_wave_trainer(const WaveTrainer& trainer) {
    WaveTrainer candidate = trainer;
    WaveNeuralCore runtime(DEFAULT_SUBGRAPH_NODES, 1, WaveNeuralCore::Activation::tanh(), 1);
    for (const auto& edge : thought_graph_.all_edges) {
        if (edge.u == edge.v) continue;
        runtime.add_edge(static_cast<std::size_t>(std::min(edge.u, edge.v)),
                         static_cast<std::size_t>(std::max(edge.u, edge.v)),
                         static_cast<float>(edge.weight) / 1000.0F);
    }
    runtime.set_node_role(0, WaveNeuralCore::NodeRole::CONTEXT_CONTROLLER);
    runtime.set_node_role(sink_node_, WaveNeuralCore::NodeRole::CONTEXT_READER);
    auto parameters = runtime.parameters();
    parameters.feedback_learning_rate = 0.0F;
    parameters.coefficient_learning_rate = 0.0F;
    parameters.temperature_gain = static_cast<float>(candidate.temperature_gain);
    parameters.temperature_limit = static_cast<float>(candidate.temperature_limit);
    parameters.damping = static_cast<float>(candidate.damping);
    parameters.context_gain = static_cast<float>(candidate.context_gain);
    runtime.set_parameters(parameters);
    candidate.apply_to(runtime);
    std::lock_guard lock(wave_trainer_mutex_);
    wave_trainer_ = std::move(candidate);
}

void AEEnginePipeline::clear_wave_trainer() noexcept {
    std::lock_guard lock(wave_trainer_mutex_);
    wave_trainer_.reset();
}

bool AEEnginePipeline::has_wave_trainer() const noexcept {
    std::lock_guard lock(wave_trainer_mutex_);
    return wave_trainer_.has_value();
}

// ADR-0010: docs/adr/0010-unified-pipeline.md
// ADR-0001/0002/0003/0004/0005: последовательность сигналов ядра.
CoreSignals AEEnginePipeline::compute_core_signals(std::string_view query,
                                                   int target_hint,
                                                   const ControlContext* control,
                                                   ThoughtGraphTopology* graph) {
    ThoughtGraphTopology& request_graph = graph ? *graph : thought_graph_;
    using namespace std::chrono;
    auto t0 = high_resolution_clock::now();

    CoreSignals signals{};
    signals.morphology = lang::select_parser(query)->parse(query);

    std::array<float, TaylorIntentKernel::INPUT_DIM> features{};
    for (std::size_t i = 0; i < features.size(); ++i) {
        char c = query.empty() ? 0 : query[i % query.size()];
        features[i] = static_cast<float>(static_cast<unsigned char>(c)) / 255.0f - 0.5f;
    }

    signals.intent = intent_kernel_.forward_taylor(features);
    // ADR-0015: the controller starts a request-local wave. The graph's
    // topology remains the shared source for the flow and verified path.
    WaveNeuralCore wave(DEFAULT_SUBGRAPH_NODES, 1, WaveNeuralCore::Activation::tanh(), 1);
    wave.set_node_role(0, WaveNeuralCore::NodeRole::CONTEXT_CONTROLLER);
    wave.set_node_role(sink_node_, WaveNeuralCore::NodeRole::CONTEXT_READER);
    for (const auto& edge : request_graph.all_edges) {
        if (edge.u == edge.v) continue;
        const auto from = static_cast<std::size_t>(std::min(edge.u, edge.v));
        const auto to = static_cast<std::size_t>(std::max(edge.u, edge.v));
        wave.add_edge(from, to, static_cast<float>(edge.weight) / 1000.0F);
    }
    {
        std::lock_guard lock(wave_trainer_mutex_);
        if (wave_trainer_) {
            auto parameters = wave.parameters();
            parameters.feedback_learning_rate = 0.0F;
            parameters.coefficient_learning_rate = 0.0F;
            parameters.temperature_gain = static_cast<float>(wave_trainer_->temperature_gain);
            parameters.temperature_limit = static_cast<float>(wave_trainer_->temperature_limit);
            parameters.damping = static_cast<float>(wave_trainer_->damping);
            parameters.context_gain = static_cast<float>(wave_trainer_->context_gain);
            wave.set_parameters(parameters);
            wave_trainer_->apply_to(wave);
        }
    }
    wave.inject(0, {signals.intent[0]});

    WaveTrace trace;
    trace.enabled = true;
    trace.node_count = static_cast<int>(wave.neuron_count());
    trace.vector_dimension = static_cast<int>(wave.vector_dimension());
    trace.ticks.reserve(3);
    for (int tick = 0; tick < 3; ++tick) {
        const std::size_t active = wave.step();
        WaveTraceTick captured;
        capture_wave_tick(wave, active, static_cast<std::size_t>(sink_node_),
                          captured);
        trace.ticks.push_back(std::move(captured));
    }
    if (!trace.ticks.empty()) {
        trace.final_node_values = trace.ticks.back().node_values;
        trace.final_context = trace.ticks.back().context;
    }
    trace.context_command = wave.context_command();
    signals.wave_control_decision = WaveControlPolicy{}.decide(trace, wave_control_enabled_);
    signals.wave_control_feedback = WaveControlBus{wave_control_enabled_}.measure(
        trace, signals.wave_control_decision);
    signals.wave_trace = std::move(trace);
    signals.wave_temperature = wave.temperature();
    if (wave_context_control_) {
        const auto command = wave.context_command();
        if (command.confidence > 0.0F && command.requested_root <
            static_cast<std::size_t>(DEFAULT_SUBGRAPH_NODES)) {
            request_graph.reroot(static_cast<int>(command.requested_root));
        }
        if (command.spawn_strength > 0.75F && command.spawn_parent != sink_node_) {
            const int child = static_cast<int>(command.spawn_parent);
            request_graph.append_context_edge(
                child, sink_node_, 1, static_cast<std::uint8_t>(28));
        }
    }
    if (control && control->thought_root >= 0) {
        request_graph.reroot(control->thought_root);
    }
    const auto morpheme_analysis = trie_.compile_morpheme_analysis(query, signals.intent);
    signals.morpheme_mask = morpheme_analysis.mask;
    signals.matched_morphemes = morpheme_analysis.matched_morphemes;
    signals.cluster_counts = morpheme_analysis.cluster_counts;
    // Дерево предложения: чанки, головы и поддержка по поддеревьям. Это тот же
    // детерминированный разбор, что и маска, но с сохранённой структурой.
    signals.sentence = trie_.compile_sentence_analysis(query, signals.intent);

    if (target_hint < 0) {
        std::uint64_t hash_val = signals.morpheme_mask ^
            static_cast<std::uint64_t>(query.size() * 1315423911ULL);
        target_hint = static_cast<int>(hash_val % static_cast<std::uint64_t>(rag_.n_nodes));
    }
    auto [cid, hops] = rag_.locate_centroid_cluster(target_hint);
    signals.centroid_id = cid;
    signals.centroid_hops = hops;

    DinitzGraphDecoder request_decoder = decoder_;
    request_decoder.apply_boolean_mask_and_reset(signals.morpheme_mask);
    signals.max_flow = request_decoder.max_flow_limited(0, sink_node_,
        control ? control->dinitz_budget : -1,
        control ? control->dinitz_threshold : -1);

    // Верифицированная цепочка — единственный путь root -> sink в остовном
    // дереве, то есть ровно те рёбра, по которым строятся parent_id / depth /
    // LCA в AST-промпте.
    signals.optimal_path = request_graph.path_between(0, sink_node_);

    int bottleneck = ThoughtGraphTopology::kInfWeight;
    for (std::size_t i = 1; i < signals.optimal_path.size(); ++i) {
        auto [lca_node, min_w] = request_graph.query_path_min_binup(
            signals.optimal_path[i - 1], signals.optimal_path[i]);
        (void)lca_node;
        bottleneck = std::min(bottleneck, min_w);
    }
    signals.path_bottleneck =
        bottleneck == ThoughtGraphTopology::kInfWeight ? 0 : bottleneck;

    auto t1 = high_resolution_clock::now();
    signals.latency_us = duration<double, std::micro>(t1 - t0).count();
    return signals;
}

// ADR-0012: docs/adr/0012-trainable-graph-contour.md
// ADR-0006: docs/adr/0006-time-ray-smoothing.md (синхронный режим для признаков)
// ADR-0008: docs/adr/0008-natural-language-round-trip.md
AlgorithmFeatureVector AEEnginePipeline::extract_features(std::string_view query,
                                                          int target_hint) {
    CoreSignals signals = compute_core_signals(query, target_hint, nullptr);

    // Time-Ray и обратный разбор NL выполняются синхронно: признаки должны
    // быть детерминированными, поэтому здесь не используется std::async.
    const TimeRayReport time_ray =
        run_async_time_ray(signals.optimal_path, thought_graph_,
                            signals.wave_control_decision.accepted ?
                                signals.wave_control_decision.time_ray_window : 8);

    const ASTPromptResult ast = compile_verified_ast_prompt(
        query, signals.centroid_id, signals.centroid_hops,
        signals.morpheme_mask, signals.max_flow, signals.optimal_path,
        thought_graph_);

    const NaturalLanguageReport nl = render_natural_language(
        query, signals.intent, signals.morpheme_mask,
        signals.max_flow, signals.path_bottleneck, trie_);

    int centroid_depth = 0;
    if (signals.centroid_id >= 0 &&
        static_cast<std::size_t>(signals.centroid_id) < rag_.centroid_depth.size()) {
        centroid_depth = rag_.centroid_depth[signals.centroid_id];
    }

    const lang::Language language = lang::detect_language(query);
    return build_algorithm_features(
        signals.intent,
        signals.morpheme_mask,
        signals.matched_morphemes,
        signals.cluster_counts,
        signals.sentence,
        trie_.morpheme_count(),
        count_words(query),
        query.size(),
        language == lang::Language::RUSSIAN,
        language == lang::Language::ENGLISH,
        signals.centroid_id,
        signals.centroid_hops,
        centroid_depth,
        rag_.n_nodes,
        signals.max_flow,
        signals.path_bottleneck,
        decoder_.edge_count,
        signals.optimal_path,
        thought_graph_,
        time_ray,
        nl.cluster_recall,
        nl.cluster_precision,
        nl.consistent,
        nl.refinement_passes,
        nl.reparsed_morphemes,
        ast.estimated_tokens);
}

// ADR-0010: docs/adr/0010-unified-pipeline.md
// ADR-0006: docs/adr/0006-time-ray-smoothing.md (std::async в infer)
// ADR-0007: docs/adr/0007-verified-ast-prompt.md
// ADR-0008: docs/adr/0008-natural-language-round-trip.md
InferenceResult AEEnginePipeline::infer_impl(std::string_view query,
                                              const ControlContext* control,
                                              bool run_time_ray_async) {
    const int target_hint = control ? control->rag_target_hint : -1;
    ThoughtGraphTopology request_graph = thought_graph_;
    CoreSignals signals = compute_core_signals(query, target_hint, control, &request_graph);

    InferenceResult res{};
    res.semantic_frame = parse_semantic_frame(query);
    res.morphology = std::move(signals.morphology);
    res.sentence = std::move(signals.sentence);
    res.intent_vector = signals.intent;
    res.morpheme_mask = signals.morpheme_mask;
    res.matched_morphemes = signals.matched_morphemes;
    res.centroid_id = signals.centroid_id;
    res.centroid_hops = signals.centroid_hops;
    res.max_flow = signals.max_flow;
    res.path_bottleneck = signals.path_bottleneck;
    res.wave_temperature = signals.wave_temperature;
    res.wave_trace = std::move(signals.wave_trace);
    res.wave_control_decision = signals.wave_control_decision;
    res.wave_control_feedback = signals.wave_control_feedback;
    res.optimal_path = std::move(signals.optimal_path);
    res.latency_us = signals.latency_us;

    if (run_time_ray_async) {
        auto fut = std::async(std::launch::async, [&]() {
            return run_async_time_ray(res.optimal_path, request_graph,
                control && control->time_ray_window > 0 ? control->time_ray_window :
                    (res.wave_control_decision.accepted ? res.wave_control_decision.time_ray_window : 8));
        });
        res.time_ray = fut.get();
    } else {
        res.time_ray = run_async_time_ray(res.optimal_path, request_graph,
            control && control->time_ray_window > 0 ? control->time_ray_window :
            (res.wave_control_decision.accepted ? res.wave_control_decision.time_ray_window : 8));
    }

    res.ast = compile_verified_ast_prompt(
        query, res.centroid_id, res.centroid_hops,
        res.morpheme_mask, res.max_flow, res.optimal_path, request_graph);

    // Замкнутый контур: интент + маска -> естественный язык -> обратный разбор
    // тем же парсером. Отчёт содержит текст и метрики сверки.
    res.natural_language = render_natural_language(
        query, res.intent_vector, res.morpheme_mask,
        res.max_flow, res.path_bottleneck, trie_);

    return res;
}

} // namespace ae::mind



namespace ae::mind {
InferenceResult AEEnginePipeline::infer_with_control(std::string_view query, const ControlContext& context, bool async) {
    const auto validation = WaveControlBus{true}.validate(context, rag_.n_nodes, thought_graph_.n);
    if (!validation.valid) throw std::invalid_argument(validation.reason);
    ThoughtGraphTopology request_graph = thought_graph_;
    return infer_impl(query, &context, async);
}
} // namespace ae::mind
