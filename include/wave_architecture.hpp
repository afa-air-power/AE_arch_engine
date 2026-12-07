#pragma once
// ADR-0017: docs/adr/0017-heterogeneous-wave-architecture.md

#include "hierarchical_wave_graph.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ae::mind {

// Contiguous leaf groups of up to group_size nodes are collected in branches
// of eight. Each leaf splits into two local lanes that merge at its last node;
// its first node is its representative.
class WaveArchitecture {
public:
    using Graph = HierarchicalWaveGraph;
    using NodeId = Graph::NodeId;
    using Scalar = Graph::Scalar;

    struct Connection {
        NodeId source;
        NodeId destination;
        Scalar weight;
        bool feedback;
        bool operator==(const Connection&) const = default;
    };

    explicit WaveArchitecture(std::size_t neuron_count, std::size_t vector_dimension = 1,
                              std::size_t group_size = 16, std::size_t worker_count = 1)
        : graph_(neuron_count, vector_dimension, worker_count, 4), group_size_(group_size) {
        if (group_size < 5) throw std::invalid_argument("group size must be at least five");
        const std::size_t count = 1 + (neuron_count - 1) / group_size;
        leaf_groups_.reserve(count);
        for (std::size_t group = 0; group < count; ++group) {
            if (group % branch_size == 0) branch_ = graph_.add_group(1);
            const auto leaf = graph_.add_group(2, branch_);
            leaf_groups_.push_back(leaf);
            const auto cluster = graph_.add_cluster(leaf);
            const NodeId begin = group * group_size;
            const NodeId end = begin + std::min(group_size, neuron_count - begin);
            for (NodeId node = begin; node < end; ++node) {
                graph_.assign_node(node, cluster);
                const auto offset = node - begin;
                auto role = Graph::Role::INTEGRATOR;
                if (offset == 0) role = Graph::Role::INPUT;
                else if (offset == 1) role = Graph::Role::CONTROLLER;
                else if (offset == 2) role = Graph::Role::READER;
                else if (node == end - 1) role = Graph::Role::OUTPUT;
                graph_.set_role(node, role);
                using Function = Graph::ActivationKind;
                switch (role) {
                case Graph::Role::INPUT: graph_.set_activation(node, Function::LINEAR); break;
                case Graph::Role::CONTROLLER: graph_.set_activation(node, Function::TANH); break;
                case Graph::Role::READER: graph_.set_activation(node, Function::SOFT_SIGN); break;
                case Graph::Role::OUTPUT: graph_.set_activation(node, Function::BOUNDED); break;
                default: graph_.set_activation(node, offset % 2 == 0 ? Function::RELU : Function::TANH); break;
                }
            }
            // Split the body into two lanes and merge both lanes at the output.
            // The fan-out is deliberately bounded so the graph's out-degree
            // contract remains valid even when bridge and feedback edges exist.
            if (end - begin > 1) connect(begin, begin + 1, 0.75F, false);
            if (end - begin > 2) connect(begin, begin + 2, 0.7F, false);
            const NodeId output = end - 1;
            if (end - begin >= 4) {
                const NodeId lane_begin = begin + 3;
                for (NodeId node = lane_begin; node < output; ++node) {
                    connect(node - 2, node, 0.75F, false);
                }
                for (NodeId node = begin + 1; node < output; ++node) {
                    const NodeId cross_destination = node % 2 == begin % 2 ? node + 1 : node + 3;
                    if (cross_destination < output) connect(node, cross_destination, std::numeric_limits<float>::min(), false);
                }
                connect(output - 1, output, 0.75F, false);
                connect(output - 2, output, 0.7F, false);
            }
            if (end - begin > 1) connect(end - 1, begin, 0.2F, true);
            if (group > 0) {
                const NodeId previous = (group - 1) * group_size;
                connect(begin - 1, begin, 0.5F, false);
                connect(begin, previous, 0.2F, true);
            }
            const std::size_t leader_group = group - group % branch_size;
            if (group > leader_group + 1) {
                connect(begin, leader_group * group_size, 0.15F, true);
            }
        }
    }

    [[nodiscard]] Graph& graph() noexcept { return graph_; }
    [[nodiscard]] const Graph& graph() const noexcept { return graph_; }
    [[nodiscard]] std::size_t group_size() const noexcept { return group_size_; }
    [[nodiscard]] const std::vector<Graph::GroupId>& leaf_groups() const noexcept { return leaf_groups_; }
    [[nodiscard]] const std::vector<Connection>& connections() const noexcept { return connections_; }
    static constexpr std::size_t branch_size = 8;

private:
    void connect(NodeId source, NodeId destination, Scalar weight, bool feedback) {
        graph_.add_connection(source, destination, weight, feedback);
        connections_.push_back({source, destination, weight, feedback});
    }

    Graph graph_;
    std::size_t group_size_;
    Graph::GroupId branch_ = 0;
    std::vector<Graph::GroupId> leaf_groups_;
    std::vector<Connection> connections_;
};

} // namespace ae::mind
