#include "wave_architecture.hpp"

#include <algorithm>
#include <cassert>
#include <iostream>
#include <set>
#include <utility>
#include <stdexcept>
#include <vector>

int main() {
    using ae::mind::WaveArchitecture;
    using Role = WaveArchitecture::Graph::Role;

    WaveArchitecture architecture(25000, 1, 16);
    WaveArchitecture copy(25000, 1, 16);
    const auto& graph = architecture.graph();
    assert(graph.validate());
    assert(graph.neuron_count() == 25000);
    using Kind = ae::mind::WaveNeuralCore::Activation::Kind;
    assert(graph.core().activation(0).kind == Kind::IDENTITY);
    assert(graph.core().activation(1).kind == Kind::TANH_POLYNOMIAL);
    assert(graph.core().activation(2).kind == Kind::SOFT_SIGN);
    assert(graph.core().activation(4).kind == Kind::RELU);
    assert(graph.core().activation(15).kind == Kind::BOUNDED);
    assert(architecture.leaf_groups().size() == 1563);
    assert(architecture.connections() == copy.connections());
    assert(architecture.connections().size() < 3 * graph.neuron_count());
    std::vector<std::size_t> outgoing(graph.neuron_count());
    for (const auto& edge : architecture.connections()) {
        assert(edge.source < graph.neuron_count());
        assert(edge.destination < graph.neuron_count());
        assert(edge.source != edge.destination);
        assert(++outgoing[edge.source] <= 4);
    }
    for (std::size_t i = 0; i < architecture.leaf_groups().size(); ++i) {
        const auto group = architecture.leaf_groups()[i];
        const auto& leaf = graph.groups()[group];
        assert(leaf.level == 2);
        assert(graph.groups()[leaf.parent].level == 1);
        assert(leaf.clusters.size() == 1);
        const auto& nodes = graph.clusters()[leaf.clusters[0]].nodes;
        assert(nodes.size() == (i == 1562 ? 8 : 16));
        for (auto node : nodes) assert(graph.node_group(node) == group);
        assert(graph.role(i * 16) == Role::INPUT);
        assert(graph.role(i * 16 + 1) == Role::CONTROLLER);
        assert(graph.role(i * 16 + 2) == Role::READER);
        assert(graph.role(i * 16 + nodes.size() - 1) == Role::OUTPUT);
    }
    auto has = [&](std::size_t source, std::size_t dest, bool feedback) {
        for (const auto& edge : architecture.connections())
            if (edge.source == source && edge.destination == dest && edge.feedback == feedback) return true;
        return false;
    };
    assert(has(0, 1, false));
    assert(has(0, 2, false));
    assert(has(1, 3, false));
    assert(has(2, 4, false));
    assert(has(13, 15, false));
    assert(has(14, 15, false));
    assert(has(1, 4, false));
    assert(has(2, 3, false));
    assert(!has(1, 2, false));
    assert(!has(14, 15, true));
    assert(has(15, 0, true));
    assert(has(15, 16, false));
    assert(has(16, 0, true));
    assert(has(32, 0, true));

    for (std::size_t n = 1; n <= 21; ++n) {
        WaveArchitecture small(n, 1, 5);
        assert(small.graph().validate());
        assert(small.leaf_groups().size() == 1 + (n - 1) / 5);
        small.graph().inject(0, {1.0F});
        assert(small.graph().step() == 1);
        if (n > 1) {
            assert(small.graph().step() >= 1);
            assert(small.graph().core().value(1)[0] != 0.0F);
        }
    }
    for (std::size_t group_size = 5; group_size <= 20; ++group_size) {
        for (std::size_t n = 1; n <= 2 * group_size + 2; ++n) {
            WaveArchitecture sample(n, 1, group_size);
            assert(sample.graph().validate());
            std::vector<std::size_t> degrees(n);
            std::set<std::pair<std::size_t, std::size_t>> pairs;
            for (const auto& edge : sample.connections()) {
                assert(++degrees[edge.source] <= 4);
                assert(pairs.emplace(edge.source, edge.destination).second);
            }
            for (std::size_t begin = 0; begin < n; begin += group_size) {
                const auto end = std::min(n, begin + group_size);
                for (std::size_t node = begin + 1; node < end - 1; ++node) {
                    const auto destination = node % 2 == begin % 2 ? node + 1 : node + 3;
                    if (destination >= end - 1) continue;
                    bool found = false;
                    for (const auto& edge : sample.connections()) {
                        if (edge.source == node && edge.destination == destination) {
                            assert(edge.weight == std::numeric_limits<float>::min() && !edge.feedback);
                            found = true;
                        }
                    }
                    assert(found);
                }
            }
        }
    }
    bool rejected = false;
    try { WaveArchitecture invalid(10, 1, 4); } catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    std::cout << "wave architecture tests passed\n";
}
