#include "wave_shortcuts.hpp"

#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

int main() {
    using ae::mind::WaveShortcuts;
    using Connection = WaveShortcuts::Connection;
    const std::vector<Connection> edges{
        {0, 1, -0.8F, false}, {1, 3, 0.5F, false},
        {0, 2, 0.9F, false}, {2, 3, 0.8F, false},
        {3, 4, 1.0F, true}
    };
    const auto copy = edges;
    auto found = WaveShortcuts::analyze(5, edges, 0.4F, 10);
    assert(edges == copy);
    assert(found.size() == 1);
    assert(found[0].source == 0 && found[0].intermediate == 2 && found[0].destination == 3);
    assert(std::fabs(found[0].weight - 0.72F) < 1e-6F);
    assert(WaveShortcuts::analyze(5, edges, 0.73F, 10).empty());
    assert(WaveShortcuts::analyze(5, edges, 0.0F, 0).empty());
    auto negative = WaveShortcuts::analyze(3, {{0, 1, -1.0F, false}, {1, 2, 0.5F, false}}, 0.5F, 1);
    assert(negative.size() == 1 && negative[0].weight == -0.5F);
    assert(WaveShortcuts::analyze(3, {{0, 1, 1, false}, {1, 2, 1, false}, {0, 2, 1, true}}, 0, 5).empty());
    assert(WaveShortcuts::analyze(3, {{0, 1, 1, false}, {1, 2, 1, false}, {2, 0, 1, false}}, 0, 5).empty());
    bool threw = false;
    try { (void)WaveShortcuts::analyze(3, edges, 0, 1); } catch (const std::out_of_range&) { threw = true; }
    assert(threw);
    threw = false;
    try { (void)WaveShortcuts::analyze(3, {}, std::numeric_limits<float>::quiet_NaN(), 1); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);

    ae::mind::HierarchicalWaveGraph graph(3, 1, 1, 2);
    graph.add_connection(0, 1, -0.8F);
    graph.add_connection(1, 2, 0.5F);
    auto applied = WaveShortcuts::apply(graph, 0.3F, 1);
    assert(applied.size() == 1 && applied[0].source == 0 && applied[0].destination == 2);
    assert(graph.core().outgoing_edges(0).size() == 2);
    assert(std::fabs(graph.core().outgoing_edges(0).back().weight + 0.4F) < 1e-6F);
    assert(WaveShortcuts::apply(graph, 0.3F, 1).empty());

    ae::mind::HierarchicalWaveGraph full(3, 1, 1, 1);
    full.add_connection(0, 1, 1.0F);
    full.add_connection(1, 2, 1.0F);
    assert(WaveShortcuts::apply(full, 0.5F, 1).empty());
}
