#include "hierarchical_wave_graph.hpp"
#include <cassert>

using Core = ae::mind::WaveNeuralCore;

int main() {
    Core core(2, 1, Core::Activation::identity(), 1);
    Core::GlobalParameters p;
    p.coefficient_learning_rate = 0.0F;
    p.oscillation_threshold = 0.25F;
    core.set_parameters(p);
    for (std::size_t i = 0; i < Core::OSCILLATION_HISTORY_LENGTH; ++i) {
        core.inject(0, {i % 2 ? 1.0F : -1.0F});
        (void)core.step();
    }
    assert(core.oscillation_amplitude(0) > 0.25F);
    assert(core.oscillation_amplitude(1) == 0.0F);
    core.reset();
    assert(core.oscillation_amplitude(0) == 0.0F);

    ae::mind::HierarchicalWaveGraph graph(1, 1, 1, 1);
    graph.add_connection(0, 0, 0.01F, true);
    Core::GlobalParameters gp;
    gp.feedback_learning_rate = -0.01F;
    gp.temperature_gain = 1.0F;
    graph.set_parameters(gp);
    graph.inject(0, {1.0F});
    (void)graph.step();
    graph.add_connection(0, 0, 0.2F);
}
