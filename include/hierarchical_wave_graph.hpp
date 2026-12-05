#pragma once
// ADR-0016: docs/adr/0016-fractal-neuron-organization.md

#include "wave_neural_core.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ae::mind {

// A deterministic hierarchical facade over WaveNeuralCore.  Topology is kept
// as compact metadata here; only explicitly requested neural links are copied
// to the core, so large (25k+) graphs do not require a dense matrix.
class HierarchicalWaveGraph {
public:
    using Scalar = WaveNeuralCore::Scalar;
    using NodeId = std::size_t;
    using GroupId = std::size_t;
    using ClusterId = std::size_t;

    enum class Role : std::uint8_t { STANDARD, INPUT, INTEGRATOR, CONTROLLER, READER, OUTPUT };
    enum class ActivationKind : std::uint8_t { TANH, LINEAR, RELU, SOFT_SIGN, SIGMOID, BOUNDED };

    struct Group {
        GroupId id = 0;
        std::size_t level = 0;
        GroupId parent = 0;
        std::vector<GroupId> children;
        std::vector<ClusterId> clusters;
    };
    struct Cluster {
        ClusterId id = 0;
        GroupId group = 0;
        std::vector<NodeId> nodes;
    };
    struct ValidationReport {
        bool valid = true;
        std::string message;
        explicit operator bool() const noexcept { return valid; }
    };

    explicit HierarchicalWaveGraph(std::size_t neuron_count, std::size_t vector_dimension,
                                   std::size_t worker_count = 1,
                                   std::size_t max_outgoing_per_node = 64)
        : core_(checked_count(neuron_count, vector_dimension), vector_dimension, WaveNeuralCore::Activation::tanh(), worker_count),
          node_groups_(neuron_count, 0), node_clusters_(neuron_count, 0),
          node_positions_(neuron_count), roles_(neuron_count, Role::STANDARD),
          outgoing_count_(neuron_count, 0), max_outgoing_(max_outgoing_per_node) {
        if (max_outgoing_per_node == 0) throw std::invalid_argument("max outgoing must be non-zero");
        groups_.push_back(Group{0, 0, 0, {}, {0}});
        clusters_.push_back(Cluster{0, 0, {}});
        clusters_[0].nodes.reserve(neuron_count);
        for (NodeId node = 0; node < neuron_count; ++node) {
            clusters_[0].nodes.push_back(node);
            node_positions_[node] = node;
        }
    }

    [[nodiscard]] const WaveNeuralCore& core() const noexcept { return core_; }
    [[nodiscard]] std::size_t neuron_count() const noexcept { return core_.neuron_count(); }
    [[nodiscard]] std::size_t vector_dimension() const noexcept { return core_.vector_dimension(); }
    [[nodiscard]] std::size_t max_outgoing_per_node() const noexcept { return max_outgoing_; }
    [[nodiscard]] const std::vector<Group>& groups() const noexcept { return groups_; }
    [[nodiscard]] const std::vector<Cluster>& clusters() const noexcept { return clusters_; }
    [[nodiscard]] GroupId node_group(NodeId node) const { check_node(node); return node_groups_[node]; }
    [[nodiscard]] ClusterId node_cluster(NodeId node) const { check_node(node); return node_clusters_[node]; }

    GroupId add_group(std::size_t level, GroupId parent = 0) {
        check_group(parent);
        if (level != groups_[parent].level + 1) throw std::invalid_argument("group level must follow parent");
        const GroupId id = groups_.size();
        groups_.push_back(Group{id, level, parent, {}, {}});
        groups_[parent].children.push_back(id);
        return id;
    }

    ClusterId add_cluster(GroupId group) {
        check_group(group);
        const ClusterId id = clusters_.size();
        clusters_.push_back(Cluster{id, group, {}});
        groups_[group].clusters.push_back(id);
        return id;
    }

    void assign_node(NodeId node, ClusterId cluster) {
        check_node(node); check_cluster(cluster);
        const ClusterId old = node_clusters_[node];
        if (old == cluster) return;
        auto& old_nodes = clusters_[old].nodes;
        clusters_[cluster].nodes.push_back(node);
        const auto pos = node_positions_[node];
        const auto moved = old_nodes.back();
        old_nodes[pos] = moved;
        node_positions_[moved] = pos;
        old_nodes.pop_back();
        node_positions_[node] = clusters_[cluster].nodes.size() - 1;
        node_clusters_[node] = cluster;
        node_groups_[node] = clusters_[cluster].group;
    }

    void set_role(NodeId node, Role role, Scalar context_gain = 1.0F) {
        check_node(node);
        if (!std::isfinite(context_gain)) throw std::invalid_argument("context gain must be finite");
        core_.set_node_role(node, to_core_role(role), context_gain);
        roles_[node] = role;
    }

    [[nodiscard]] Role role(NodeId node) const { check_node(node); return roles_[node]; }

    void set_activation(NodeId node, ActivationKind kind) {
        check_node(node);
        core_.set_activation(node, activation(kind));
    }

    void set_activation(NodeId node, WaveNeuralCore::Activation function) {
        check_node(node);
        core_.set_activation(node, function);
    }

    void add_connection(NodeId source, NodeId destination, Scalar weight, bool feedback = false) {
        check_node(source); check_node(destination);
        if (!std::isfinite(weight) || std::abs(weight) > 1.0F)
            throw std::invalid_argument("connection weight must be finite and within [-1,1]");
        if (outgoing_count_[source] >= max_outgoing_)
            throw std::invalid_argument("per-node connection limit exceeded");
        core_.add_edge(source, destination, weight, feedback);
        ++outgoing_count_[source];
    }

    void set_parameters(WaveNeuralCore::GlobalParameters parameters) { core_.set_parameters(parameters); }
    void inject(NodeId node, const WaveNeuralCore::Vector& wave) { core_.inject(node, wave); }
    [[nodiscard]] std::size_t step() { return core_.step(); }
    void reset() noexcept { core_.reset(); }

    [[nodiscard]] ValidationReport validate() const noexcept {
        if (groups_.empty() || clusters_.empty()) return {false, "hierarchy is empty"};
        if (groups_[0].parent != 0 || groups_[0].level != 0) return {false, "invalid root group"};
        for (const auto& group : groups_) {
            if (group.id >= groups_.size() || group.parent >= groups_.size()) return {false, "invalid group reference"};
            if (group.id != 0 && group.level != groups_[group.parent].level + 1)
                return {false, "non-contiguous hierarchy level"};
        }
        for (NodeId node = 0; node < neuron_count(); ++node) {
            if (node_clusters_[node] >= clusters_.size() || node_groups_[node] >= groups_.size())
                return {false, "node has invalid ownership"};
        }
        return {};
    }

private:
    static std::size_t checked_count(std::size_t count, std::size_t dimension) {
        if (count == 0 || dimension == 0 || count - 1 > std::numeric_limits<std::uint32_t>::max() ||
            count > std::numeric_limits<std::size_t>::max() / dimension)
            throw std::invalid_argument("invalid graph dimensions");
        return count;
    }
    static WaveNeuralCore::Activation activation(ActivationKind kind) noexcept {
        using Activation = WaveNeuralCore::Activation;
        switch (kind) {
        case ActivationKind::TANH: return Activation::tanh();
        case ActivationKind::LINEAR: return Activation::identity();
        case ActivationKind::RELU: return Activation::relu();
        case ActivationKind::SOFT_SIGN: return Activation::soft_sign();
        case ActivationKind::SIGMOID: return Activation::sigmoid();
        case ActivationKind::BOUNDED: return Activation::bounded();
        }
        return Activation::tanh();
    }
    static WaveNeuralCore::NodeRole to_core_role(Role role) noexcept {
        if (role == Role::CONTROLLER) return WaveNeuralCore::NodeRole::CONTEXT_CONTROLLER;
        if (role == Role::READER) return WaveNeuralCore::NodeRole::CONTEXT_READER;
        return WaveNeuralCore::NodeRole::STANDARD;
    }
    void check_node(NodeId node) const { if (node >= neuron_count()) throw std::out_of_range("neuron index"); }
    void check_group(GroupId group) const { if (group >= groups_.size()) throw std::out_of_range("group index"); }
    void check_cluster(ClusterId cluster) const { if (cluster >= clusters_.size()) throw std::out_of_range("cluster index"); }

    WaveNeuralCore core_;
    std::vector<Group> groups_;
    std::vector<Cluster> clusters_;
    std::vector<GroupId> node_groups_;
    std::vector<ClusterId> node_clusters_;
    std::vector<std::size_t> node_positions_;
    std::vector<Role> roles_;
    std::vector<std::size_t> outgoing_count_;
    std::size_t max_outgoing_;
};

} // namespace ae::mind
