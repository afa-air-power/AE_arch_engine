#pragma once
// ADR-0018: docs/adr/0018-plasticity-and-shortcuts.md

#include "wave_architecture.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace ae::mind {

// Snapshot analysis only: the current graph API does not expose its edges.
class WaveShortcuts {
public:
    using Connection = WaveArchitecture::Connection;
    using NodeId = HierarchicalWaveGraph::NodeId;
    using Scalar = HierarchicalWaveGraph::Scalar;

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
        Scalar threshold, std::size_t limit) {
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
                    if (previous == candidates.end()) candidates.push_back(candidate);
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

    // Call between ticks, with exclusive access to graph. Reanalyse after each
    // insertion so limits, existing links and cycle checks use current topology.
    [[nodiscard]] static std::vector<Candidate> apply(
        HierarchicalWaveGraph& graph, Scalar threshold, std::size_t limit) {
        std::vector<Candidate> applied;
        while (applied.size() < limit) {
            std::vector<Connection> snapshot;
            for (NodeId source = 0; source < graph.neuron_count(); ++source) {
                for (const auto& edge : graph.core().outgoing_edges(source)) {
                    snapshot.push_back({source, edge.destination, edge.weight, edge.feedback});
                }
            }
            const auto candidates = analyze(graph.neuron_count(), snapshot, threshold, snapshot.size());
            bool inserted = false;
            for (const auto& candidate : candidates) {
                if (graph.core().outgoing_edges(candidate.source).size() >=
                    graph.max_outgoing_per_node()) continue;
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
