#include "wave_training_plasticity.hpp"
#include <cassert>
#include <stdexcept>

using namespace ae::mind;

int main() {
    WaveNeuralCore core(3, 1);
    auto params = core.parameters();
    params.feedback_learning_rate = params.coefficient_learning_rate = 0;
    core.set_parameters(params);
    core.add_edge(0, 1, -0.5F);
    core.add_edge(1, 2, 0.5F);
    core.add_edge(2, 0, 0.0F, true);
    WaveTrainer trainer(core);
    WavePathActivity activity;
    activity.record_tick({{0, 1, 0.5F}});
    activity.record_tick({{1, 2, 0.5F}});
    auto candidates = WaveTrainingPlasticity::propose(trainer, activity, 0, 0, 4);
    assert(candidates.size() == 1 && candidates[0].weight == -0.03F);
    try {
        WaveTrainingPlasticity::apply(trainer, core, candidates, {0}, 3);
        assert(false);
    } catch (const std::invalid_argument&) {}
    assert(trainer.edges.size() == 3 && core.outgoing_edges(2).size() == 1);
    try {
        WaveTrainingPlasticity::apply(trainer, core, candidates, {}, 1);
        assert(false);
    } catch (const std::invalid_argument&) {}
    assert(trainer.edges.size() == 3);
    WaveTrainingPlasticity::apply(trainer, core, candidates, {2}, 2);
    assert(trainer.edges.size() == 3 && trainer.edges[1].source == 0);
    assert(!trainer.edges[1].feedback && core.outgoing_edges(2).empty());
    assert(core.outgoing_edges(0).size() == 2);
    assert(core.outgoing_edges(0)[1].weight == -0.03F);
    WaveTrainingPlasticity::check_compatible(trainer, core);
}
