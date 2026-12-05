#pragma once
// ADR-0018: docs/adr/0018-plasticity-and-shortcuts.md

#include "wave_architecture.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ae::mind {

// Record the actual signed contribution delivered by each edge on every tick,
// including empty ticks. A path traverses its first edge on tick t and its
// second on tick t+1; both ticks must still be in the history window.
class WavePathActivity {
public:
    using NodeId = HierarchicalWaveGraph::NodeId;
    using Scalar = HierarchicalWaveGraph::Scalar;
    static constexpr std::size_t history_length = 127;
    struct Contribution { NodeId source; NodeId destination; Scalar value; };
    struct Measurement { Scalar frequency; Scalar amplitude; };

    void record_tick(const std::vector<Contribution>& contributions) {
        for (std::size_t i = 0; i < contributions.size(); ++i) {
            if (!std::isfinite(contributions[i].value))
                throw std::invalid_argument("non-finite edge contribution");
            for (std::size_t j = 0; j < i; ++j)
                if (contributions[i].source == contributions[j].source &&
                    contributions[i].destination == contributions[j].destination)
                    throw std::invalid_argument("duplicate edge contribution");
        }
        history_[next_] = contributions;
        next_ = (next_ + 1) % history_length;
        if (size_ < history_length) ++size_;
    }

    [[nodiscard]] Measurement measure(NodeId source, NodeId intermediate, NodeId destination) const {
        std::size_t count = 0;
        Scalar sum = 0;
        const auto start = (next_ + history_length - size_) % history_length;
        for (std::size_t i = 1; i < size_; ++i) {
            const auto first = magnitude(history_[(start + i - 1) % history_length], source, intermediate);
            const auto second = magnitude(history_[(start + i) % history_length], intermediate, destination);
            if (first > 0 && second > 0) { ++count; sum += std::min(first, second); }
        }
        return {static_cast<Scalar>(count) / static_cast<Scalar>(history_length),
                count ? sum / static_cast<Scalar>(count) : Scalar{0}};
    }

private:
    static Scalar magnitude(const std::vector<Contribution>& tick, NodeId source, NodeId destination) {
        for (const auto& c : tick)
            if (c.source == source && c.destination == destination) return std::abs(c.value);
        return 0;
    }
    std::array<std::vector<Contribution>, history_length> history_{};
    std::size_t next_ = 0;
    std::size_t size_ = 0;
};

class WaveShortcuts {
public:
    using Connection = WaveArchitecture::Connection;
    using NodeId = HierarchicalWaveGraph::NodeId;
    using Scalar = HierarchicalWaveGraph::Scalar;

    // Per-neuron oscillation metric; history is owned by WaveNeuralCore.
    [[nodiscard]] static Scalar oscillation_amplitude(const HierarchicalWaveGraph& graph,
                                                       NodeId neuron) {
        return graph.core().oscillation_amplitude(neuron);
    }

    struct Candidate {
        NodeId source;
        NodeId intermediate;
        NodeId destination;
        Scalar weight;
    };

    // Only direct edges participate. Strength is abs(w1*w2), including at
    // the threshold. For parallel paths the strongest product wins; ties use
    // the lowest intermediate node. The result is sorted by strength, then ID.
    // The limit bounds returned candidates, not the work or temporary storage.
    [[nodiscard]] static std::vector<Candidate> analyze(
        std::size_t node_count, const std::vector<Connection>& snapshot,
        Scalar threshold, std::size_t limit, bool all_paths = false) {
        if (!std::isfinite(threshold) || threshold < 0 || threshold > 1)
            throw std::invalid_argument("shortcut threshold must be within [0,1]");
        std::vector<std::vector<Connection>> outgoing(node_count);
        for (const auto& edge : snapshot) {
            if (edge.source >= node_count || edge.destination >= node_count)
                throw std::out_of_range("shortcut snapshot node index");
            if (!std::isfinite(edge.weight) || std::abs(edge.weight) > 1)
                throw std::invalid_argument("shortcut snapshot weight must be within [-1,1]");
            if (!edge.feedback) outgoing[edge.source].push_back(edge);
        }
        std::vector<Candidate> candidates;
        for (NodeId source = 0; source < node_count; ++source) {
            for (const auto& first : outgoing[source]) {
                for (const auto& second : outgoing[first.destination]) {
                    const auto destination = second.destination;
                    const Scalar weight = first.weight * second.weight;
                    if (source == destination || std::abs(weight) < threshold) continue;
                    bool exists = false;
                    for (const auto& edge : snapshot)
                        if (edge.source == source && edge.destination == destination) { exists = true; break; }
                    if (exists) continue;
                    // A shortcut of an existing direct path cannot introduce a
                    // cycle unless the snapshot already contains a return path.
                    std::vector<bool> visited(node_count, false);
                    std::vector<NodeId> stack{destination};
                    visited[destination] = true;
                    while (!stack.empty() && !visited[source]) {
                        const auto node = stack.back(); stack.pop_back();
                        for (const auto& edge : outgoing[node]) {
                            if (!visited[edge.destination]) {
                                visited[edge.destination] = true;
                                stack.push_back(edge.destination);
                            }
                        }
                    }
                    if (visited[source]) continue;
                    const Candidate candidate{source, first.destination, destination, weight};
                    auto previous = std::find_if(candidates.begin(), candidates.end(), [&](const Candidate& c) {
                        return c.source == source && c.destination == destination;
                    });
                    if (all_paths || previous == candidates.end()) candidates.push_back(candidate);
                    else if (std::abs(weight) > std::abs(previous->weight) ||
                             (std::abs(weight) == std::abs(previous->weight) && first.destination < previous->intermediate))
                        *previous = candidate;
                }
            }
        }
        std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
            if (std::abs(a.weight) != std::abs(b.weight)) return std::abs(a.weight) > std::abs(b.weight);
            if (a.source != b.source) return a.source < b.source;
            return a.destination < b.destination;
        });
        if (candidates.size() > limit) candidates.resize(limit);
        return candidates;
    }

    // Call between ticks, with exclusive access to graph. Activity is measured
    // by the supplied monitor, never inferred from neuron amplitudes or weights.
    // A newly inserted edge always has magnitude .03.
    [[nodiscard]] static std::vector<Candidate> apply(
        HierarchicalWaveGraph& graph, const WavePathActivity& monitor,
        Scalar frequency_threshold, Scalar amplitude_threshold, std::size_t limit) {
        if (!std::isfinite(frequency_threshold) || frequency_threshold < 0 || frequency_threshold > 1 ||
            !std::isfinite(amplitude_threshold) || amplitude_threshold < 0 || amplitude_threshold > 1)
            throw std::invalid_argument("activity thresholds must be within [0,1]");
        std::vector<Candidate> applied;
        while (applied.size() < limit) {
            std::vector<Connection> snapshot;
            for (NodeId source = 0; source < graph.neuron_count(); ++source)
                for (const auto& edge : graph.core().outgoing_edges(source))
                    snapshot.push_back({source, edge.destination, edge.weight, edge.feedback});
            const auto topology = analyze(graph.neuron_count(), snapshot, 0,
                                          std::numeric_limits<std::size_t>::max(), true);
            std::vector<Candidate> candidates;
            for (const auto& path : topology) {
                const auto activity = monitor.measure(path.source, path.intermediate, path.destination);
                if (activity.frequency == 0 || activity.frequency < frequency_threshold || activity.amplitude < amplitude_threshold)
                    continue;
                const Scalar product = path.weight;
                candidates.push_back({path.source, path.intermediate, path.destination,
                                      product < 0 ? Scalar{-0.03F} : Scalar{0.03F}});
            }
            std::sort(candidates.begin(), candidates.end(), [&](const Candidate& a, const Candidate& b) {
                const auto aa = monitor.measure(a.source, a.intermediate, a.destination);
                const auto ab = monitor.measure(b.source, b.intermediate, b.destination);
                const Scalar sa = aa.frequency * aa.amplitude, sb = ab.frequency * ab.amplitude;
                if (sa != sb) return sa > sb;
                if (a.source != b.source) return a.source < b.source;
                return a.destination < b.destination;
            });
            bool inserted = false;
            for (const auto& candidate : candidates) {
                if (graph.core().outgoing_edges(candidate.source).size() >= graph.max_outgoing_per_node()) continue;
                graph.add_connection(candidate.source, candidate.destination, candidate.weight);
                applied.push_back(candidate);
                inserted = true;
                break;
            }
            if (!inserted) break;
        }
        return applied;
    }
};

} // namespace ae::mind
