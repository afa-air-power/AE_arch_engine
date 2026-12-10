// ADR: docs/adr/0011-c-abi-and-python-bindings.md
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "../include/engine_pipeline.hpp"
#include "../include/wave_trainer.hpp"
#include "../include/wave_semantic_tokenizer.hpp"
#include "../include/wave_control.hpp"

namespace py = pybind11;
using namespace ae::mind;
namespace lang = ae::lang;

PYBIND11_MODULE(ae_mind_pybind, m) {
    m.doc() = "AE Arch Engine (AE::mind_v1.1_Stable) C++23 native pybind11 bindings";

    py::enum_<WaveControlAction>(m, "WaveControlAction")
        .value("NONE", WaveControlAction::NONE)
        .value("TIME_RAY_SHORT", WaveControlAction::TIME_RAY_SHORT)
        .value("TIME_RAY_LONG", WaveControlAction::TIME_RAY_LONG)
        .value("RAG_TARGET_HINT", WaveControlAction::RAG_TARGET_HINT)
        .value("RAG_CENTROID_SELECT", WaveControlAction::RAG_CENTROID_SELECT)
        .value("DINITZ_FLOW_BUDGET", WaveControlAction::DINITZ_FLOW_BUDGET)
        .value("DINITZ_FLOW_THRESHOLD", WaveControlAction::DINITZ_FLOW_THRESHOLD)
        .value("THOUGHT_ROOT_REQUEST", WaveControlAction::THOUGHT_ROOT_REQUEST);
    py::class_<ControlContext>(m, "ControlContext")
        .def(py::init<>())
        .def_readwrite("version", &ControlContext::version)
        .def_readwrite("rag_target_hint", &ControlContext::rag_target_hint)
        .def_readwrite("dinitz_budget", &ControlContext::dinitz_budget)
        .def_readwrite("dinitz_threshold", &ControlContext::dinitz_threshold)
        .def_readwrite("thought_root", &ControlContext::thought_root)
        .def_readwrite("time_ray_window", &ControlContext::time_ray_window);
    py::class_<WaveControlDecision>(m, "WaveControlDecision")
        .def_readonly("enabled", &WaveControlDecision::enabled)
        .def_readonly("accepted", &WaveControlDecision::accepted)
        .def_readonly("action", &WaveControlDecision::action)
        .def_readonly("time_ray_window", &WaveControlDecision::time_ray_window)
        .def_readonly("reason", &WaveControlDecision::reason)
        .def_readonly("rag_target_hint", &WaveControlDecision::rag_target_hint)
        .def_readonly("flow_budget", &WaveControlDecision::flow_budget)
        .def_readonly("flow_threshold", &WaveControlDecision::flow_threshold)
        .def_readonly("requested_root", &WaveControlDecision::requested_root);
    py::class_<WaveFeedbackToken>(m, "WaveFeedbackToken")
        .def_readonly("action", &WaveFeedbackToken::action)
        .def_readonly("applied", &WaveFeedbackToken::applied)
        .def_readonly("requested", &WaveFeedbackToken::requested)
        .def_readonly("observed", &WaveFeedbackToken::observed)
        .def_readonly("metric", &WaveFeedbackToken::metric)
        .def_readonly("reason", &WaveFeedbackToken::reason);
    py::class_<WaveControlFeedback>(m, "WaveControlFeedback")
        .def_readonly("tokens", &WaveControlFeedback::tokens)
        .def_readonly("accepted", &WaveControlFeedback::accepted)
        .def_readonly("rejected", &WaveControlFeedback::rejected)
        .def_readonly("activity", &WaveControlFeedback::activity)
        .def_readonly("stage", &WaveControlFeedback::stage);
    py::enum_<WaveSemanticSymbol>(m, "WaveSemanticSymbol")
        .value("QUIET", WaveSemanticSymbol::QUIET)
        .value("RISING", WaveSemanticSymbol::RISING)
        .value("FALLING", WaveSemanticSymbol::FALLING)
        .value("POSITIVE_STABLE", WaveSemanticSymbol::POSITIVE_STABLE)
        .value("NEGATIVE_STABLE", WaveSemanticSymbol::NEGATIVE_STABLE)
        .value("TEMPERATURE_LOW", WaveSemanticSymbol::TEMPERATURE_LOW)
        .value("TEMPERATURE_HIGH", WaveSemanticSymbol::TEMPERATURE_HIGH)
        .value("CONTEXT_ACTIVE", WaveSemanticSymbol::CONTEXT_ACTIVE)
        .value("EDGE_ACTIVITY", WaveSemanticSymbol::EDGE_ACTIVITY)
        .value("FEEDBACK_ACTIVITY", WaveSemanticSymbol::FEEDBACK_ACTIVITY);
    py::class_<WaveSemanticToken>(m, "WaveSemanticToken")
        .def_readonly("tick", &WaveSemanticToken::tick)
        .def_readonly("node", &WaveSemanticToken::node)
        .def_readonly("symbol", &WaveSemanticToken::symbol)
        .def_readonly("magnitude", &WaveSemanticToken::magnitude);
    py::class_<WaveSemanticTokenizer>(m, "WaveSemanticTokenizer")
        .def(py::init<>())
        .def("tokenize", &WaveSemanticTokenizer::tokenize)
        .def("fingerprint", &WaveSemanticTokenizer::fingerprint);
    py::class_<WaveControlPolicy>(m, "WaveControlPolicy")
        .def(py::init<>())
        .def("decide", [](const WaveControlPolicy& policy, const WaveTrace& trace, bool enabled) {
            return policy.decide(trace, enabled);
        }, py::arg("trace"), py::arg("enabled") = false);

    py::enum_<WaveTrainer::ActivationKind>(m, "WaveActivationKind")
        .value("TANH_POLYNOMIAL", WaveTrainer::ActivationKind::TANH_POLYNOMIAL)
        .value("IDENTITY", WaveTrainer::ActivationKind::IDENTITY)
        .value("RELU", WaveTrainer::ActivationKind::RELU)
        .value("SIGMOID", WaveTrainer::ActivationKind::SIGMOID)
        .value("BOUNDED", WaveTrainer::ActivationKind::BOUNDED)
        .value("SOFT_SIGN", WaveTrainer::ActivationKind::SOFT_SIGN);

    py::enum_<WaveTrainer::NodeRole>(m, "WaveNodeRole")
        .value("STANDARD", WaveTrainer::NodeRole::STANDARD)
        .value("CONTEXT_CONTROLLER", WaveTrainer::NodeRole::CONTEXT_CONTROLLER)
        .value("CONTEXT_READER", WaveTrainer::NodeRole::CONTEXT_READER);

    py::class_<WaveTrainer::Edge>(m, "WaveTrainingEdge")
        .def(py::init<std::size_t, std::size_t, double, bool>(),
             py::arg("source"), py::arg("destination"), py::arg("weight"), py::arg("feedback") = false)
        .def_readwrite("source", &WaveTrainer::Edge::source)
        .def_readwrite("destination", &WaveTrainer::Edge::destination)
        .def_readwrite("weight", &WaveTrainer::Edge::weight)
        .def_readwrite("feedback", &WaveTrainer::Edge::feedback);

    py::class_<WaveTrainer>(m, "WaveTrainer")
        .def(py::init<std::size_t, std::size_t>(), py::arg("nodes"), py::arg("vector_dimension") = 1)
        .def_property_readonly("vector_dimension", &WaveTrainer::vector_dimension)
        .def_readwrite("edges", &WaveTrainer::edges)
        .def_readwrite("coefficients", &WaveTrainer::coefficients)
        .def_readwrite("activation_kinds", &WaveTrainer::activation_kinds)
        .def_readwrite("roles", &WaveTrainer::roles)
        .def_readwrite("context_gains", &WaveTrainer::context_gains)
        .def_readwrite("derivative_coefficients", &WaveTrainer::derivative_coefficients)
        .def_readwrite("second_derivative_coefficients", &WaveTrainer::second_derivative_coefficients)
        .def_readwrite("context_gain", &WaveTrainer::context_gain)
        .def_readwrite("temperature_gain", &WaveTrainer::temperature_gain)
        .def_readwrite("temperature_limit", &WaveTrainer::temperature_limit)
        .def_readwrite("first_derivative_limit", &WaveTrainer::first_derivative_limit)
        .def_readwrite("second_derivative_limit", &WaveTrainer::second_derivative_limit)
        .def_readwrite("damping", &WaveTrainer::damping)
        .def("loss", [](const WaveTrainer& trainer, const std::vector<WaveTrainer::Vector>& inputs,
                        const WaveTrainer::Vector& target) {
            return trainer.forward(inputs, target).loss;
        }, py::arg("inputs"), py::arg("target"), py::call_guard<py::gil_scoped_release>())
        .def("loss_masked", [](const WaveTrainer& trainer, const std::vector<WaveTrainer::Vector>& inputs,
                               const WaveTrainer::Vector& target, const WaveTrainer::Vector& mask) {
            return trainer.forward_masked(inputs, target, mask).loss;
        }, py::arg("inputs"), py::arg("target"), py::arg("mask"), py::call_guard<py::gil_scoped_release>())
        .def("train_masked", &WaveTrainer::sgd_masked, py::arg("inputs"), py::arg("target"), py::arg("mask"),
             py::arg("learning_rate"), py::arg("max_norm") = 1.0, py::call_guard<py::gil_scoped_release>())
        .def("predict", [](const WaveTrainer& trainer, const std::vector<WaveTrainer::Vector>& inputs) {
            return trainer.forward(inputs, WaveTrainer::Vector(trainer.coefficients.size() * trainer.vector_dimension(), 0.0)).ticks.back().state;
        }, py::arg("inputs"), py::call_guard<py::gil_scoped_release>())
        .def("train_step", &WaveTrainer::sgd, py::arg("inputs"), py::arg("target"),
             py::arg("learning_rate"), py::arg("max_norm") = 1.0,
             py::call_guard<py::gil_scoped_release>());

    py::class_<TimeRayReport>(m, "TimeRayReport")
        .def_readonly("forward_cascade_score", &TimeRayReport::forward_cascade_score)
        .def_readonly("backward_consistency_score", &TimeRayReport::backward_consistency_score)
        .def_readonly("anomalies_pruned", &TimeRayReport::anomalies_pruned)
        .def_readonly("elapsed_us", &TimeRayReport::elapsed_us);

    py::class_<ASTPromptResult>(m, "ASTPromptResult")
        .def_readonly("ast_text", &ASTPromptResult::ast_text)
        .def_readonly("estimated_tokens", &ASTPromptResult::estimated_tokens)
        .def_readonly("explainable_trace", &ASTPromptResult::explainable_trace);

    py::class_<MorphemicPatriciaTrie::SentenceToken>(m, "SentenceToken")
        .def_readonly("text", &MorphemicPatriciaTrie::SentenceToken::text)
        .def_readonly("begin", &MorphemicPatriciaTrie::SentenceToken::begin)
        .def_readonly("end", &MorphemicPatriciaTrie::SentenceToken::end)
        .def_readonly("function_word", &MorphemicPatriciaTrie::SentenceToken::function_word)
        .def_readonly("starts_chunk", &MorphemicPatriciaTrie::SentenceToken::starts_chunk)
        .def_property_readonly("cluster_counts", [](const MorphemicPatriciaTrie::SentenceToken& token) {
            return std::vector<std::uint16_t>(token.analysis.cluster_counts.begin(),
                                               token.analysis.cluster_counts.end());
        });

    py::class_<MorphemicPatriciaTrie::SentenceNode>(m, "SentenceNode")
        .def_readonly("head_token", &MorphemicPatriciaTrie::SentenceNode::head_token)
        .def_readonly("parent", &MorphemicPatriciaTrie::SentenceNode::parent)
        .def_readonly("normalized_parent", &MorphemicPatriciaTrie::SentenceNode::normalized_parent)
        .def_readonly("depth", &MorphemicPatriciaTrie::SentenceNode::depth)
        .def_readonly("normalized_depth", &MorphemicPatriciaTrie::SentenceNode::normalized_depth)
        .def_readonly("begin_token", &MorphemicPatriciaTrie::SentenceNode::begin_token)
        .def_readonly("end_token", &MorphemicPatriciaTrie::SentenceNode::end_token)
        .def_property_readonly("cluster_counts", [](const MorphemicPatriciaTrie::SentenceNode& node) {
            return std::vector<std::uint16_t>(node.counts.begin(), node.counts.end());
        });

    py::class_<MorphemicPatriciaTrie::TreeRotation>(m, "TreeRotation")
        .def_readonly("child", &MorphemicPatriciaTrie::TreeRotation::child)
        .def_readonly("parent", &MorphemicPatriciaTrie::TreeRotation::parent)
        .def_readonly("pivot", &MorphemicPatriciaTrie::TreeRotation::pivot)
        .def_readonly("direction", &MorphemicPatriciaTrie::TreeRotation::direction)
        .def_readonly("before_depth", &MorphemicPatriciaTrie::TreeRotation::before_depth)
        .def_readonly("after_depth", &MorphemicPatriciaTrie::TreeRotation::after_depth);

    py::class_<MorphemicPatriciaTrie::SentenceAnalysis>(m, "SentenceAnalysis")
        .def_readonly("tokens", &MorphemicPatriciaTrie::SentenceAnalysis::tokens)
        .def_readonly("nodes", &MorphemicPatriciaTrie::SentenceAnalysis::nodes)
        .def_readonly("rotations", &MorphemicPatriciaTrie::SentenceAnalysis::rotations)
        .def_readonly("normalized_root", &MorphemicPatriciaTrie::SentenceAnalysis::normalized_root)
        .def_property_readonly("root_counts", [](const MorphemicPatriciaTrie::SentenceAnalysis& analysis) {
            return std::vector<std::uint16_t>(analysis.root_counts.begin(),
                                               analysis.root_counts.end());
        })
        .def_property_readonly("head_counts", [](const MorphemicPatriciaTrie::SentenceAnalysis& analysis) {
            return std::vector<std::uint16_t>(analysis.head_counts.begin(),
                                               analysis.head_counts.end());
        })
        .def_property_readonly("chunk_max_counts", [](const MorphemicPatriciaTrie::SentenceAnalysis& analysis) {
            return std::vector<std::uint16_t>(analysis.chunk_max_counts.begin(),
                                               analysis.chunk_max_counts.end());
        })
        .def_readonly("max_depth", &MorphemicPatriciaTrie::SentenceAnalysis::max_depth);

    py::class_<NaturalLanguageReport>(m, "NaturalLanguageReport")
        .def_readonly("text", &NaturalLanguageReport::text)
        .def_readonly("feedback", &NaturalLanguageReport::feedback)
        .def_readonly("cluster_recall", &NaturalLanguageReport::cluster_recall)
        .def_readonly("cluster_precision", &NaturalLanguageReport::cluster_precision)
        .def_readonly("reparsed_morphemes", &NaturalLanguageReport::reparsed_morphemes)
        .def_readonly("refinement_passes", &NaturalLanguageReport::refinement_passes)
        .def_readonly("consistent", &NaturalLanguageReport::consistent);

    py::class_<WaveNeuralCore::ContextCommand>(m, "WaveContextCommand")
        .def_readonly("requested_root", &WaveNeuralCore::ContextCommand::requested_root)
        .def_readonly("spawn_parent", &WaveNeuralCore::ContextCommand::spawn_parent)
        .def_readonly("spawn_strength", &WaveNeuralCore::ContextCommand::spawn_strength)
        .def_readonly("graph_shift", &WaveNeuralCore::ContextCommand::graph_shift)
        .def_readonly("confidence", &WaveNeuralCore::ContextCommand::confidence);

    py::class_<WaveEdgeTrace>(m, "WaveEdgeTrace")
        .def_readonly("source", &WaveEdgeTrace::source)
        .def_readonly("destination", &WaveEdgeTrace::destination)
        .def_readonly("weight", &WaveEdgeTrace::weight)
        .def_readonly("activity", &WaveEdgeTrace::activity)
        .def_readonly("feedback", &WaveEdgeTrace::feedback);

    py::class_<WaveTraceTick>(m, "WaveTraceTick")
        .def_readonly("node_values", &WaveTraceTick::node_values)
        .def_readonly("context", &WaveTraceTick::context)
        .def_readonly("edges", &WaveTraceTick::edges)
        .def_readonly("temperature", &WaveTraceTick::temperature)
        .def_readonly("active_nodes", &WaveTraceTick::active_nodes)
        .def_readonly("mean_abs_state", &WaveTraceTick::mean_abs_state);

    py::class_<WaveTrace>(m, "WaveTrace")
        .def_readonly("node_count", &WaveTrace::node_count)
        .def_readonly("vector_dimension", &WaveTrace::vector_dimension)
        .def_readonly("ticks", &WaveTrace::ticks)
        .def_readonly("final_node_values", &WaveTrace::final_node_values)
        .def_readonly("final_context", &WaveTrace::final_context)
        .def_readonly("context_command", &WaveTrace::context_command)
        .def_readonly("enabled", &WaveTrace::enabled);

    py::enum_<SemanticEvidenceKind>(m, "SemanticEvidenceKind")
        .value("NEGATION", SemanticEvidenceKind::negation)
        .value("MODALITY", SemanticEvidenceKind::modality)
        .value("TERM", SemanticEvidenceKind::term);
    py::class_<SemanticEvidence>(m, "SemanticEvidence")
        .def_readonly("kind", &SemanticEvidence::kind)
        .def_readonly("normalized", &SemanticEvidence::normalized)
        .def_readonly("begin", &SemanticEvidence::begin)
        .def_readonly("end", &SemanticEvidence::end);
    py::class_<SemanticFrame>(m, "SemanticFrame")
        .def_readonly("evidence", &SemanticFrame::evidence);
    m.def("parse_semantic_frame", &parse_semantic_frame, py::arg("text"));

    py::class_<InferenceResult>(m, "InferenceResult")
        .def_readonly("semantic_frame", &InferenceResult::semantic_frame)
        .def_readonly("intent_vector", &InferenceResult::intent_vector)
        .def_readonly("sentence", &InferenceResult::sentence)
        .def_readonly("morpheme_mask", &InferenceResult::morpheme_mask)
        .def_readonly("matched_morphemes", &InferenceResult::matched_morphemes)
        .def_readonly("centroid_id", &InferenceResult::centroid_id)
        .def_readonly("centroid_hops", &InferenceResult::centroid_hops)
        .def_readonly("max_flow", &InferenceResult::max_flow)
        .def_readonly("path_bottleneck", &InferenceResult::path_bottleneck)
        .def_readonly("wave_temperature", &InferenceResult::wave_temperature)
        .def_readonly("wave_control_decision", &InferenceResult::wave_control_decision)
        .def_readonly("wave_control_feedback", &InferenceResult::wave_control_feedback)
        .def_readonly("wave_trace", &InferenceResult::wave_trace)
        .def_readonly("optimal_path", &InferenceResult::optimal_path)
        .def_readonly("time_ray", &InferenceResult::time_ray)
        .def_readonly("ast", &InferenceResult::ast)
        .def_readonly("natural_language", &InferenceResult::natural_language)
        .def_readonly("latency_us", &InferenceResult::latency_us);

    // ---- Algorithm-derived feature vector -------------------------------
    py::class_<AlgorithmFeatureVector>(m, "AlgorithmFeatureVector")
        .def_readonly("values", &AlgorithmFeatureVector::values)
        .def_static("dim", []() { return AlgorithmFeatureVector::DIM; })
        .def_static("names", []() {
            std::vector<std::string> out;
            out.reserve(kAlgorithmFeatureNames.size());
            for (std::string_view name : kAlgorithmFeatureNames) {
                out.emplace_back(name);
            }
            return out;
        })
        .def("__len__", [](const AlgorithmFeatureVector&) {
            return AlgorithmFeatureVector::DIM;
        })
        .def("__getitem__", [](const AlgorithmFeatureVector& self, int index) {
            if (index < 0 || index >= AlgorithmFeatureVector::DIM) {
                throw py::index_error("feature index out of range");
            }
            return self[index];
        });

    // ---- Thought graph topology -----------------------------------------
    py::class_<ThoughtGraphTopology::Edge>(m, "ThoughtEdge")
        .def_readonly("u", &ThoughtGraphTopology::Edge::u)
        .def_readonly("v", &ThoughtGraphTopology::Edge::v)
        .def_readonly("weight", &ThoughtGraphTopology::Edge::weight)
        .def_readonly("id", &ThoughtGraphTopology::Edge::id)
        .def_readonly("tag", &ThoughtGraphTopology::Edge::tag);

    py::class_<ThoughtGraphTopology>(m, "ThoughtGraphTopology")
        .def_readonly("n", &ThoughtGraphTopology::n)
        .def_readonly("log_n", &ThoughtGraphTopology::log_n)
        .def_readonly("current_root", &ThoughtGraphTopology::current_root)
        .def_readonly("depth", &ThoughtGraphTopology::depth)
        .def_readonly("all_edges", &ThoughtGraphTopology::all_edges)
        .def_readonly("adj_mst", &ThoughtGraphTopology::adj_mst)
        .def_readonly("adj_horiz", &ThoughtGraphTopology::adj_horiz)
        .def("reroot", &ThoughtGraphTopology::reroot)
        .def("query_path_binup", &ThoughtGraphTopology::query_path_binup)
        .def("query_path_min_binup", &ThoughtGraphTopology::query_path_min_binup)
        .def("path_between", &ThoughtGraphTopology::path_between);

    // ---- Morphemic trie --------------------------------------------------
    py::class_<MorphemicPatriciaTrie>(m, "MorphemicPatriciaTrie")
        .def("morpheme_count", &MorphemicPatriciaTrie::morpheme_count)
        .def("contains", &MorphemicPatriciaTrie::contains)
        .def("compile_morpheme_mask",
             [](const MorphemicPatriciaTrie& self, std::string_view text,
                const std::array<float, 16>& intent) {
                 return self.compile_morpheme_mask(text, intent);
             },
             py::arg("text"), py::arg("intent"))
        .def("compile_morpheme_analysis",
             [](const MorphemicPatriciaTrie& self, std::string_view text,
                const std::array<float, 16>& intent) {
                 const auto analysis = self.compile_morpheme_analysis(text, intent);
                 return py::make_tuple(
                     analysis.mask,
                     analysis.matched_morphemes,
                     std::vector<std::uint16_t>(analysis.cluster_counts.begin(),
                                                analysis.cluster_counts.end()));
             },
             py::arg("text"), py::arg("intent"))
        .def("compile_sentence_analysis",
             [](const MorphemicPatriciaTrie& self, std::string_view text,
                const std::array<float, 16>& intent) {
                 const auto analysis = self.compile_sentence_analysis(text, intent);
                 py::list tokens;
                 for (const auto& token : analysis.tokens) {
                     py::dict item;
                     item["text"] = std::string(token.text);
                     item["begin"] = token.begin;
                     item["end"] = token.end;
                     item["function_word"] = token.function_word;
                     item["starts_chunk"] = token.starts_chunk;
                     item["counts"] = std::vector<std::uint16_t>(
                         token.analysis.cluster_counts.begin(),
                         token.analysis.cluster_counts.end());
                     tokens.append(item);
                 }
                 py::list nodes;
                 for (const auto& node : analysis.nodes) {
                     py::dict item;
                     item["head_token"] = node.head_token;
                     item["parent"] = node.parent;
                     item["normalized_parent"] = node.normalized_parent;
                     item["depth"] = node.depth;
                     item["normalized_depth"] = node.normalized_depth;
                     item["begin_token"] = node.begin_token;
                     item["end_token"] = node.end_token;
                     item["counts"] = std::vector<std::uint16_t>(
                         node.counts.begin(), node.counts.end());
                     nodes.append(item);
                 }
                 py::dict out;
                 py::list rotations;
                 for (const auto& rotation : analysis.rotations) {
                     py::dict item;
                     item["child"] = rotation.child;
                     item["parent"] = rotation.parent;
                     item["pivot"] = rotation.pivot;
                     item["direction"] = rotation.direction;
                     item["before_depth"] = rotation.before_depth;
                     item["after_depth"] = rotation.after_depth;
                     rotations.append(item);
                 }
                 out["tokens"] = tokens;
                 out["nodes"] = nodes;
                 out["rotations"] = rotations;
                 out["normalized_root"] = analysis.normalized_root;
                 out["root_counts"] = std::vector<std::uint16_t>(
                     analysis.root_counts.begin(), analysis.root_counts.end());
                 out["head_counts"] = std::vector<std::uint16_t>(
                     analysis.head_counts.begin(), analysis.head_counts.end());
                 out["chunk_max_counts"] = std::vector<std::uint16_t>(
                     analysis.chunk_max_counts.begin(),
                     analysis.chunk_max_counts.end());
                 out["max_depth"] = analysis.max_depth;
                 return out;
             },
             py::arg("text"), py::arg("intent"));

    // ---- Mega RAG centroid graph ----------------------------------------
    py::class_<MegaRAGCentroidGraph>(m, "MegaRAGCentroidGraph")
        .def_readonly("n_nodes", &MegaRAGCentroidGraph::n_nodes)
        .def_readonly("centroid_depth", &MegaRAGCentroidGraph::centroid_depth)
        .def_readonly("centroid_parent", &MegaRAGCentroidGraph::centroid_parent)
        .def_readonly("root_centroid", &MegaRAGCentroidGraph::root_centroid)
        .def("build_centroid_index", &MegaRAGCentroidGraph::build_centroid_index)
        .def("locate_centroid_cluster", &MegaRAGCentroidGraph::locate_centroid_cluster);

    // ---- Dinitz decoder --------------------------------------------------
    py::class_<DinitzGraphDecoder>(m, "DinitzGraphDecoder")
        .def(py::init<int>(), py::arg("nodes") = 64)
        .def_readonly("n", &DinitzGraphDecoder::n)
        .def_readonly("edge_count", &DinitzGraphDecoder::edge_count)
        .def("add_static_edge", &DinitzGraphDecoder::add_static_edge,
             py::arg("from"), py::arg("to"), py::arg("base_cap"), py::arg("tag"))
        .def("apply_boolean_mask_and_reset",
             &DinitzGraphDecoder::apply_boolean_mask_and_reset, py::arg("boolean_mask"))
        .def("max_flow", &DinitzGraphDecoder::max_flow, py::arg("s"), py::arg("t"));

    // ---- Language parsers -------------------------------------------------
    m.def("detect_language", [](std::string_view text) {
        switch (lang::detect_language(text)) {
            case lang::Language::RUSSIAN: return "russian";
            case lang::Language::ENGLISH: return "english";
            default: return "programming";
        }
    }, py::arg("text"));

    m.def("parse_morphemes", [](std::string_view text) {
        std::vector<std::string> out;
        if (lang::LanguageInterface* parser = lang::select_parser(text)) {
            for (const auto& morpheme : parser->parse(text).morphemes) {
                out.push_back(morpheme.text);
            }
        }
        return out;
    }, py::arg("text"));

    // ---- Pipeline --------------------------------------------------------
    py::class_<AEEnginePipeline>(m, "AEEnginePipeline")
        .def(py::init<int, int>(), py::arg("rag_nodes") = 100000, py::arg("rag_avg_degree") = 6)
        .def("reroot_thought_graph", &AEEnginePipeline::reroot_thought_graph, py::arg("new_root"))
        .def("make_wave_trainer", &AEEnginePipeline::make_wave_trainer)
        .def("apply_wave_trainer", &AEEnginePipeline::apply_wave_trainer, py::arg("trainer"))
        .def("clear_wave_trainer", &AEEnginePipeline::clear_wave_trainer)
        .def("has_wave_trainer", &AEEnginePipeline::has_wave_trainer)
        .def("extract_features", &AEEnginePipeline::extract_features,
             py::arg("query"), py::arg("target_hint") = -1)
        .def("infer_with_control", &AEEnginePipeline::infer_with_control,
             py::arg("query"), py::arg("context"),
             py::arg("run_time_ray_async") = true)
        .def("thought_graph", &AEEnginePipeline::thought_graph,
             py::return_value_policy::reference_internal)
        .def("trie", &AEEnginePipeline::trie,
             py::return_value_policy::reference_internal)
        .def("rag", &AEEnginePipeline::rag,
             py::return_value_policy::reference_internal)
        .def("decoder", py::overload_cast<>(&AEEnginePipeline::decoder),
             py::return_value_policy::reference_internal);
}
