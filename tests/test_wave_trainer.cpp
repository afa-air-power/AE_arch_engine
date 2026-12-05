#include "wave_trainer.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace ae::mind;

static void gradients(double limit, WaveTrainer::ActivationKind kind = WaveTrainer::ActivationKind::TANH_POLYNOMIAL) {
    WaveTrainer m(3);
    std::fill(m.activation_kinds.begin(), m.activation_kinds.end(), kind);
    m.temperature_gain = 0.8; m.temperature_limit = limit; m.damping = 0.9;
    m.coefficients = {{{0.12, 0.8, -0.1, 0.07, 0.03, -0.02}},
                      {{-0.04, 0.7, 0.2, -0.03, 0.02, 0.01}},
                      {{0.05, 0.9, -0.1, 0.04, -0.02, 0.03}}};
    m.edges = {{0, 1, 0.6}, {1, 2, -0.4}, {2, 0, 0.3}, {0, 2, 0.2}};
    std::vector<WaveTrainer::Vector> input = {{0.4, -0.2, 0.3}, {0.1, 0.2, -0.1}, {-0.1, 0.3, 0.2}, {0.2, -0.1, 0.1}};
    WaveTrainer::Vector target = {0.3, -0.2, 0.5};
    auto g = m.backward(input, target);
    const double h = 1e-6;
    auto check = [&](double& v, double expected) {
        double old = v; v = old + h; double a = m.forward(input, target).loss;
        v = old - h; double b = m.forward(input, target).loss; v = old;
        assert(std::abs((a - b) / (2 * h) - expected) < 2e-7);
    };
    for (std::size_t i = 0; i < m.edges.size(); ++i) check(m.edges[i].weight, g.weights[i]);
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t k = 0; k < 6; ++k) check(m.coefficients[i][k], g.coefficients[i][k]);
    double before = m.forward(input, target).loss;
    for (int i = 0; i < 100; ++i) m.sgd(input, target, 0.05, 0.3);
    assert(m.forward(input, target).loss < before);
}

static void core_comparison() {
    WaveNeuralCore core(3, 1, WaveNeuralCore::Activation::tanh(), 1);
    auto p = core.parameters(); p.feedback_learning_rate = 0; p.coefficient_learning_rate = 0;
    p.temperature_gain = 0.75F; p.temperature_limit = 0.35F; p.damping = 0.8F; core.set_parameters(p);
    core.set_activation(0, WaveNeuralCore::Activation::tanh_polynomial({0.1F, 0.7F, 0.2F, -0.1F, 0.05F, 0.03F}));
    core.add_edge(0, 1, 0.6F); core.add_edge(1, 2, -0.5F, true); core.add_edge(2, 0, 0.3F);
    WaveTrainer trainer(core);
    std::vector<WaveTrainer::Vector> inputs = {{0.4, -0.2, 0.3}, {0.1, 0.2, -0.1}, {0, 0, 0}, {-0.3, 0.2, 0.1}};
    auto result = trainer.forward(inputs, {0, 0, 0});
    for (std::size_t t = 0; t < inputs.size(); ++t) {
        for (std::size_t i = 0; i < 3; ++i) core.inject(i, {static_cast<float>(inputs[t][i])});
        (void)core.step();
        assert(std::abs(core.temperature() - result.ticks[t].temperature) < 1e-6);
        for (std::size_t i = 0; i < 3; ++i)
            assert(std::abs(core.value(i)[0] - result.ticks[t].state[i]) < 1e-6);
    }
    core.set_node_role(0, WaveNeuralCore::NodeRole::CONTEXT_CONTROLLER);
    bool rejected = false; try { WaveTrainer bad(core); } catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
}

static void all_activations() {
    using A = WaveNeuralCore::Activation;
    for (auto activation : {A::identity(), A::relu(), A::sigmoid(), A::bounded(), A::soft_sign(), A::tanh()}) {
        activation.coefficients = {0.1F, 0.7F, -0.2F, 0.05F, 0.03F, -0.01F};
        WaveNeuralCore core(1, 1, activation, 1);
        auto p = core.parameters(); p.feedback_learning_rate = 0; p.coefficient_learning_rate = 0;
        p.damping = 0.8F; core.set_parameters(p);
        WaveTrainer trainer(core);
        assert(trainer.activation_kinds[0] == activation.kind);
        std::vector<WaveTrainer::Vector> inputs = {{-2.0}, {-0.4}, {0.0}, {0.3}, {1.5}};
        auto result = trainer.forward(inputs, {0});
        for (std::size_t t = 0; t < inputs.size(); ++t) {
            core.inject(0, {static_cast<float>(inputs[t][0])});
            (void)core.step();
            assert(std::abs(core.value(0)[0] - result.ticks[t].state[0]) < 1e-6);
        }
        gradients(4.0, activation.kind);
        gradients(0.1, activation.kind);
    }
}

int main() {
    core_comparison(); all_activations();
    std::cout << "wave trainer tests passed\n";
}
