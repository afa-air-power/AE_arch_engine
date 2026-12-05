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

    using Activity = ae::mind::WavePathActivity;
    Activity activity;
    // Four strong, synchronous traversals of 0->1->2.
    for (int tick = 0; tick < 4; ++tick) {
        activity.record_tick({{0, 1, 0.8F}, {9, 9, 0.1F}});
        activity.record_tick({{1, 2, 0.7F}});
    }
    // A rare path, a weak path, and a deliberately unsynchronised path.
    activity.record_tick({{2, 3, 1.0F}});
    activity.record_tick({{3, 4, 0.1F}});
    activity.record_tick({{4, 5, 1.0F}});
    activity.record_tick({});
    activity.record_tick({{5, 6, 1.0F}});
    activity.record_tick({{6, 7, 1.0F}});
    activity.record_tick({{7, 8, 1.0F}});
    const auto measured = activity.measure(0, 1, 2);
    assert(measured.frequency > 0.02F && measured.amplitude > 0.6F);
    assert(activity.measure(3, 4, 5).amplitude < 0.2F);
    assert(activity.measure(4, 5, 6).frequency == 0.0F);

    ae::mind::HierarchicalWaveGraph graph(3, 1, 1, 3);
    graph.add_connection(0, 1, -0.8F);
    graph.add_connection(1, 2, 0.5F);
    auto applied = WaveShortcuts::apply(graph, activity, 0.02F, 0.6F, 1);
    assert(applied.size() == 1 && applied[0].source == 0 && applied[0].destination == 2);
    assert(applied[0].weight == -0.03F);
    assert(graph.core().outgoing_edges(0).size() == 2);
    assert(std::fabs(graph.core().outgoing_edges(0).back().weight + 0.03F) < 1e-6F);
    assert(WaveShortcuts::apply(graph, activity, 0.02F, 0.6F, 1).empty());

    ae::mind::HierarchicalWaveGraph full(3, 1, 1, 1);
    full.add_connection(0, 1, 1.0F);
    full.add_connection(1, 2, 1.0F);
    assert(WaveShortcuts::apply(full, activity, 0.01F, 0.5F, 1).empty());

    threw = false;
    try { (void)WaveShortcuts::apply(graph, activity, -1.0F, 0.5F, 1); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
}
