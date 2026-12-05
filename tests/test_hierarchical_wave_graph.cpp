#include "hierarchical_wave_graph.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>

int main() {
    using ae::mind::HierarchicalWaveGraph;
    using ae::mind::WaveNeuralCore;

    HierarchicalWaveGraph graph(8, 1, 1, 3);
    WaveNeuralCore::GlobalParameters parameters;
    parameters.coefficient_learning_rate = 0.0F;
    parameters.feedback_learning_rate = 0.0F;
    graph.set_parameters(parameters);
    const auto level_one = graph.add_group(1);
    const auto level_two = graph.add_group(2, level_one);
    const auto cluster = graph.add_cluster(level_two);
    graph.assign_node(0, cluster);
    graph.assign_node(1, cluster);
    assert(graph.node_group(0) == level_two);
    assert(graph.node_cluster(1) == cluster);
    assert(graph.validate());

    graph.set_role(0, HierarchicalWaveGraph::Role::CONTROLLER);
    graph.set_role(1, HierarchicalWaveGraph::Role::READER);
    graph.set_activation(0, HierarchicalWaveGraph::ActivationKind::LINEAR);
    graph.set_activation(1, HierarchicalWaveGraph::ActivationKind::SOFT_SIGN);
    graph.add_connection(0, 1, 0.75F);
    graph.add_connection(1, 2, 0.5F);
    graph.inject(0, {1.0F});
    assert(graph.step() == 1);
    assert(graph.step() >= 1);
    assert(std::fabs(graph.core().value(1)[0]) > 0.0F);
    assert(graph.core().context_command().confidence >= 0.0F);

    bool rejected = false;
    try { graph.add_connection(0, 2, 1.5F); } catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    graph.add_connection(0, 2, 0.25F);
    graph.add_connection(0, 3, 0.25F);
    rejected = false;
    try { graph.add_connection(0, 4, 0.25F); } catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);

    bool bad_level = false;
    try { graph.add_group(4, level_one); } catch (const std::invalid_argument&) { bad_level = true; }
    assert(bad_level);

    // Fixed worker count and insertion order make two equivalent graphs bitwise stable.
    HierarchicalWaveGraph second(8, 1, 1, 3);
    second.set_parameters(parameters);
    second.set_activation(0, HierarchicalWaveGraph::ActivationKind::LINEAR);
    second.set_activation(1, HierarchicalWaveGraph::ActivationKind::SOFT_SIGN);
    second.set_role(0, HierarchicalWaveGraph::Role::CONTROLLER);
    second.set_role(1, HierarchicalWaveGraph::Role::READER);
    second.add_connection(0, 1, 0.75F);
    second.add_connection(1, 2, 0.5F);
    second.add_connection(0, 2, 0.25F);
    second.add_connection(0, 3, 0.25F);
    second.inject(0, {1.0F});
    graph.reset();
    graph.inject(0, {1.0F});
    assert(graph.step() == second.step());
    for (std::size_t node = 0; node < 8; ++node)
        assert(graph.core().value(node) == second.core().value(node));

    // Metadata and sparse construction remain practical at the requested scale.
    HierarchicalWaveGraph large(25000, 1, 1, 2);
    assert(large.neuron_count() == 25000);
    assert(large.validate());
    large.add_connection(0, 24999, 1.0F);
    large.inject(0, {1.0F});
    assert(large.step() == 1);
    assert(large.step() == 1);
    assert(large.core().value(24999)[0] != 0.0F);

    std::cout << "hierarchical wave graph tests passed\n";
}
