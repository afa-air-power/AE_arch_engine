#include "wave_architecture.hpp"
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
    m.derivative_coefficients = {0.3, -0.2, 0.4};
    m.second_derivative_coefficients = {-0.1, 0.25, 0.15};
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
    for (std::size_t i = 0; i < 3; ++i) check(m.derivative_coefficients[i], g.derivative_coefficients[i]);
    for (std::size_t i = 0; i < 3; ++i) check(m.second_derivative_coefficients[i], g.second_derivative_coefficients[i]);
    double before = m.forward(input, target).loss;
    for (int i = 0; i < 100; ++i) m.sgd(input, target, 0.05, 0.3);
    assert(m.forward(input, target).loss < before);
}

static void cross_lane_weights_are_trainable() {
    WaveArchitecture architecture(8, 1, 8);
    auto parameters = architecture.graph().core().parameters();
    parameters.feedback_learning_rate = 0;
    parameters.coefficient_learning_rate = 0;
    architecture.graph().set_parameters(parameters);
    WaveTrainer trainer(architecture.graph().core());
    std::size_t cross_index = trainer.edges.size();
    for (std::size_t i = 0; i < trainer.edges.size(); ++i) {
        if (trainer.edges[i].source == 1 && trainer.edges[i].destination == 4 && !trainer.edges[i].feedback) {
            cross_index = i;
            break;
        }
    }
    assert(cross_index < trainer.edges.size());
    assert(trainer.edges[cross_index].weight == std::numeric_limits<float>::min());
    const std::vector<WaveTrainer::Vector> input = {{0, 0.8, 0, 0, 0, 0, 0, 0},
                                                     {0, 0, 0, 0, 0, 0, 0, 0}};
    const WaveTrainer::Vector target = {0, 0, 0, 0, 0.4, 0, 0, 0};
    auto gradients = trainer.backward(input, target);
    assert(std::abs(gradients.weights[cross_index]) > 1e-12);
    const double before = trainer.edges[cross_index].weight;
    trainer.sgd(input, target, 0.1, 100.0);
    assert(trainer.edges[cross_index].weight != before);
}

static void core_comparison() {
    WaveNeuralCore core(3, 1, WaveNeuralCore::Activation::tanh(), 1);
    auto p = core.parameters(); p.feedback_learning_rate = 0; p.coefficient_learning_rate = 0;
    p.temperature_gain = 0.75F; p.temperature_limit = 0.35F; p.damping = 0.8F; core.set_parameters(p);
    core.set_activation(0, WaveNeuralCore::Activation::tanh_polynomial({0.1F, 0.7F, 0.2F, -0.1F, 0.05F, 0.03F}));
    core.add_edge(0, 1, 0.6F); core.add_edge(1, 2, -0.5F, true); core.add_edge(2, 0, 0.3F);
    core.set_derivative_coefficient(0, 0.3F);
    core.set_second_derivative_coefficient(1, -0.2F);
    WaveTrainer trainer(core);
    trainer.apply_to(core);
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
    WaveTrainer with_controller(core);
    assert(with_controller.roles[0] == WaveTrainer::NodeRole::CONTEXT_CONTROLLER);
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

static void multidimensional() {
    using A = WaveNeuralCore::Activation;
    for (double limit : {4.0, 0.15}) for (auto activation : {A::identity(), A::relu(), A::sigmoid(), A::bounded(), A::soft_sign(), A::tanh()}) {
        WaveNeuralCore core(3, 2, activation, 1);
        auto p = core.parameters(); p.feedback_learning_rate = 0; p.coefficient_learning_rate = 0;
        p.temperature_gain = 0.8F; p.temperature_limit = static_cast<float>(limit); p.damping = 0.9F;
        core.set_parameters(p);
        activation.coefficients = {0.12F, 0.8F, -0.1F, 0.07F, 0.03F, -0.02F};
        for (std::size_t i = 0; i < 3; ++i) core.set_activation(i, activation);
        core.add_edge(0, 1, 0.6F); core.add_edge(1, 2, -0.4F); core.add_edge(2, 0, 0.3F);
        WaveTrainer m(core);
        assert(m.vector_dimension() == 2);
        std::vector<WaveTrainer::Vector> input = {{0.4, 0, -0.2, 0.3, 0, 0}, {0.1, 0.2, -0.1, 0.4, 0.2, -0.1},
                                                   {-0.1, 0.3, 0.2, -0.2, 0.1, 0.4}, {0.2, -0.1, 0.1, 0.3, -0.2, 0.2}};
        WaveTrainer::Vector target = {0.3, -0.2, 0.5, 0.1, -0.1, 0.4};
        auto result = m.forward(input, target);
        for (std::size_t t = 0; t < input.size(); ++t) {
            for (std::size_t i = 0; i < 3; ++i)
                core.inject(i, {static_cast<float>(input[t][2*i]), static_cast<float>(input[t][2*i+1])});
            (void)core.step();
            assert(std::abs(core.temperature() - result.ticks[t].temperature) < 1e-6);
            for (std::size_t i = 0; i < 3; ++i) for (std::size_t c = 0; c < 2; ++c)
                assert(std::abs(core.value(i)[c] - result.ticks[t].state[2*i+c]) < 1e-6);
        }
        auto g = m.backward(input, target);
        auto check = [&](double& v, double expected) {
            double old = v, h = 1e-6; v = old + h; double a = m.forward(input, target).loss;
            v = old - h; double b = m.forward(input, target).loss; v = old;
            assert(std::abs((a - b) / (2*h) - expected) < 2e-7);
        };
        for (std::size_t i = 0; i < m.edges.size(); ++i) check(m.edges[i].weight, g.weights[i]);
        for (std::size_t i = 0; i < 3; ++i) for (std::size_t k = 0; k < 6; ++k) check(m.coefficients[i][k], g.coefficients[i][k]);
        double before = m.forward(input, target).loss;
        for (int i = 0; i < 20; ++i) m.sgd(input, target, 0.02, 0.3);
        assert(m.forward(input, target).loss < before);
    }
    bool rejected = false; try { WaveTrainer bad(2, 0); } catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    WaveTrainer m(2, 3);
    rejected = false; try { (void)m.forward({{1, 2}}, {0, 0, 0, 0, 0, 0}); } catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
}

static void apply_roundtrip() {
    WaveNeuralCore core(2, 2, WaveNeuralCore::Activation::tanh(), 1);
    auto p = core.parameters(); p.feedback_learning_rate = 0; p.coefficient_learning_rate = 0; core.set_parameters(p);
    core.add_edge(0, 1, 0.4F, true); core.add_edge(0, 0, -0.2F); core.add_edge(1, 0, 0.3F);
    WaveTrainer m(core);
    std::vector<WaveTrainer::Vector> input = {{0.2, 0.1, -0.3, 0.4}, {0.1, -0.2, 0.2, 0.3}};
    WaveTrainer::Vector target = {0.4, -0.1, 0.2, 0.3};
    m.sgd(input, target, 0.1, 1.0);
    m.apply_to(core);
    WaveTrainer imported(core);
    for (std::size_t i = 0; i < m.edges.size(); ++i) {
        assert(imported.edges[i].weight == static_cast<float>(m.edges[i].weight));
        assert(imported.edges[i].feedback == m.edges[i].feedback);
    }
    auto expected = m.forward(input, target);
    for (std::size_t t = 0; t < input.size(); ++t) {
        for (std::size_t i = 0; i < 2; ++i) core.inject(i, {static_cast<float>(input[t][2*i]), static_cast<float>(input[t][2*i+1])});
        (void)core.step();
        for (std::size_t i = 0; i < 2; ++i) for (std::size_t c = 0; c < 2; ++c)
            assert(std::abs(core.value(i)[c] - expected.ticks[t].state[2*i+c]) < 1e-6);
    }
    auto before = core.snapshot_parameters();
    auto reject = [&] {
        bool failed = false; try { m.apply_to(core); } catch (const std::invalid_argument&) { failed = true; }
        assert(failed);
        auto after = core.snapshot_parameters();
        for (std::size_t i = 0; i < 2; ++i) {
            assert(after.activations[i].coefficients == before.activations[i].coefficients);
            assert(after.activations[i].kind == before.activations[i].kind);
            for (std::size_t j = 0; j < before.outgoing[i].size(); ++j) {
                assert(after.outgoing[i][j].weight == before.outgoing[i][j].weight);
                assert(after.outgoing[i][j].feedback == before.outgoing[i][j].feedback);
            }
        }
    };
    m.coefficients[0][0] += 1; m.edges.back().weight = 1e100; reject();
    m.edges.back().weight = 0.3; std::swap(m.edges[0], m.edges[1]); reject(); std::swap(m.edges[0], m.edges[1]);
    m.edges[0].feedback = false; reject(); m.edges[0].feedback = true;
    core.set_node_role(1, WaveNeuralCore::NodeRole::CONTEXT_READER); reject(); core.set_node_role(1, WaveNeuralCore::NodeRole::STANDARD);
    p.damping = 0.5F; core.set_parameters(p); reject();
    p.damping = 1; p.feedback_learning_rate = 0.01F; core.set_parameters(p); reject();
    WaveNeuralCore wrong(2, 3); bool failed = false;
    try { m.apply_to(wrong); } catch (const std::invalid_argument&) { failed = true; } assert(failed);
}

static void context_training() {
    using R = WaveTrainer::NodeRole;
    WaveTrainer m(5, 2);
    m.roles = {R::CONTEXT_CONTROLLER, R::CONTEXT_CONTROLLER, R::CONTEXT_READER, R::CONTEXT_READER, R::STANDARD};
    m.context_gain = 0.7;
    m.context_gains = {0.3, -0.1, 1.3, -0.6, 2.0};
    m.temperature_gain = 0.8; m.damping = 0.9;
    m.edges = {{0, 2, 0.4}, {2, 1, -0.3}, {3, 4, 0.2}, {4, 0, 0.15}};
    for (auto& c : m.coefficients) c = {0.1, 0.8, -0.1, 0.03, 0.01, -0.02};
    std::vector<WaveTrainer::Vector> input = {
        {0.4, -0.2, 0.3, 0.1, 0, 0, 0.2, -0.1, 0.1, 0.2},
        {0.1, 0.2, -0.1, 0.1, 0.2, -0.1, 0.1, 0.3, -0.1, 0.2},
        {-0.1, 0.3, 0.2, -0.2, 0.1, 0.4, -0.2, 0.1, 0.3, 0.1},
        {0.2, -0.1, 0.1, 0.3, -0.2, 0.2, 0.3, -0.1, 0.2, -0.3}};
    WaveTrainer::Vector target(10, 0.2);
    auto run = m.forward(input, target);
    for (std::size_t t = 1; t < input.size(); ++t) {
        for (std::size_t c = 0; c < 2; ++c) {
            double expected = (run.ticks[t-1].state[c] + run.ticks[t-1].state[2+c]) * run.ticks[t-1].temperature;
            assert(std::abs(run.ticks[t].context[c] - expected) < 1e-12);
            for (std::size_t node = 0; node < 5; ++node) {
                auto i = node * 2 + c;
                double add = (node == 2 || node == 3) ? expected * m.context_gains[node] * m.context_gain : 0;
                assert(std::abs(run.ticks[t].effective_input[i] - run.ticks[t].input[i] - add) < 1e-12);
            }
        }
    }
    for (double limit : {4.0, 0.1}) {
        m.temperature_limit = limit;
        auto g = m.backward(input, target);
        auto check = [&](double& v, double expected) {
            double old = v, h = 1e-6; v = old + h; double a = m.forward(input, target).loss;
            v = old - h; double b = m.forward(input, target).loss; v = old;
            assert(std::abs((a-b)/(2*h) - expected) < 2e-7);
        };
        for (std::size_t i = 0; i < m.edges.size(); ++i) check(m.edges[i].weight, g.weights[i]);
        for (std::size_t i = 0; i < 5; ++i) {
            check(m.context_gains[i], g.context_gains[i]);
            for (std::size_t k = 0; k < 6; ++k) check(m.coefficients[i][k], g.coefficients[i][k]);
        }
        check(m.context_gain, g.context_gain);
    }
    WaveNeuralCore core(5, 2, WaveNeuralCore::Activation::tanh(), 1);
    auto p = core.parameters(); p.feedback_learning_rate = 0; p.coefficient_learning_rate = 0;
    p.temperature_gain = static_cast<float>(m.temperature_gain); p.temperature_limit = static_cast<float>(m.temperature_limit);
    p.damping = static_cast<float>(m.damping); p.context_gain = static_cast<float>(m.context_gain); core.set_parameters(p);
    for (std::size_t i = 0; i < 5; ++i) core.set_node_role(i, m.roles[i], static_cast<float>(m.context_gains[i]));
    for (const auto& e : m.edges) core.add_edge(e.source, e.destination, static_cast<float>(e.weight));
    WaveTrainer imported(core);
    assert(std::abs(imported.context_gains[2] - m.context_gains[2]) < 1e-6);
    m.apply_to(core);
    WaveTrainer roundtrip(core, m.context_gains);
    assert(roundtrip.roles == m.roles);
    assert(roundtrip.context_gain == static_cast<float>(m.context_gain));
    auto expected = roundtrip.forward(input, target);
    for (std::size_t t = 0; t < input.size(); ++t) {
        for (std::size_t i = 0; i < 5; ++i)
            core.inject(i, {static_cast<float>(input[t][2*i]), static_cast<float>(input[t][2*i+1])});
        (void)core.step();
        assert(std::abs(core.temperature() - expected.ticks[t].temperature) < 1e-6);
        for (std::size_t i = 0; i < 5; ++i)
            for (std::size_t c = 0; c < 2; ++c)
                assert(std::abs(core.value(i)[c] - expected.ticks[t].state[2*i+c]) < 1e-6);
    }
}

static void masked_training() {
    using R = WaveTrainer::NodeRole;
    WaveTrainer m(3, 2);
    m.roles = {R::CONTEXT_CONTROLLER, R::CONTEXT_READER, R::STANDARD};
    m.edges = {{0, 1, 0.4}, {1, 2, -0.3}, {2, 0, 0.2}};
    std::vector<WaveTrainer::Vector> input = {{0.4, -0.2, 0.3, 0.1, 0.2, -0.1},
                                               {0.1, 0.2, -0.1, 0.3, 0.2, 0.1},
                                               {0.2, -0.1, 0.1, 0.2, -0.2, 0.3}};
    WaveTrainer::Vector target = {0.3, -0.2, 0.5, 0.1, -0.1, 0.4};
    WaveTrainer::Vector mask = {0, 0, 1, 0, 0, 1};
    auto g = m.backward_masked(input, target, mask);
    auto check = [&](double& v, double expected) {
        double old = v, h = 1e-6; v = old + h; double a = m.forward_masked(input, target, mask).loss;
        v = old - h; double b = m.forward_masked(input, target, mask).loss; v = old;
        assert(std::abs((a - b) / (2 * h) - expected) < 2e-7);
    };
    for (std::size_t i = 0; i < m.edges.size(); ++i) check(m.edges[i].weight, g.weights[i]);
    for (std::size_t i = 0; i < 3; ++i) {
        check(m.context_gains[i], g.context_gains[i]);
        for (std::size_t k = 0; k < 6; ++k) check(m.coefficients[i][k], g.coefficients[i][k]);
    }
    check(m.context_gain, g.context_gain);
    assert(m.forward_masked(input, target, {1, 1, 1, 1, 1, 1}).loss == m.forward(input, target).loss);
    assert(m.forward_masked(input, target, {0, 0, 0, 0, 0, 0}).loss == 0);
    auto before_parameters = m.coefficients;
    assert(m.sgd_masked(input, target, {0, 0, 0, 0, 0, 0}, 0.1, 1) == 0);
    assert(m.coefficients == before_parameters);
    for (auto bad : {WaveTrainer::Vector{1}, WaveTrainer::Vector{0, 0, 0, 0, 0, 0.5}}) {
        bool rejected = false; try { (void)m.forward_masked(input, target, bad); } catch (const std::invalid_argument&) { rejected = true; }
        assert(rejected);
    }
    double before = m.forward_masked(input, target, mask).loss;
    for (int i = 0; i < 100; ++i) m.sgd_masked(input, target, mask, 0.05, 0.3);
    assert(m.forward_masked(input, target, mask).loss < before * 0.1);
}

static void derivative_limits() {
    WaveNeuralCore core(2, 1, WaveNeuralCore::Activation::identity(), 1);
    auto p = core.parameters(); p.feedback_learning_rate = 0; p.coefficient_learning_rate = 0;
    p.first_derivative_limit = 0.3F; p.second_derivative_limit = 0.12F; core.set_parameters(p);
    core.add_edge(0, 1, 0.4F);
    WaveTrainer m(core);
    std::vector<WaveTrainer::Vector> input = {{0.8, 0.2}, {0.8, -0.3}, {-0.8, 0.5}, {-0.5, 0.2}, {0.1, 0.1}};
    WaveTrainer::Vector target = {0.2, -0.4};
    auto run = m.forward(input, target);
    for (std::size_t t = 0; t < input.size(); ++t) {
        for (std::size_t i = 0; i < 2; ++i) core.inject(i, {static_cast<float>(input[t][i])});
        (void)core.step();
        for (std::size_t i = 0; i < 2; ++i) assert(std::abs(core.value(i)[0] - run.ticks[t].state[i]) < 1e-6);
    }
    auto g = m.backward(input, target);
    auto check = [&](double& v, double expected) {
        double old = v, h = 1e-6; v = old + h; double a = m.forward(input, target).loss;
        v = old - h; double b = m.forward(input, target).loss; v = old;
        assert(std::abs((a - b) / (2 * h) - expected) < 1e-7);
    };
    check(m.edges[0].weight, g.weights[0]);
    for (std::size_t i = 0; i < 2; ++i) for (std::size_t k = 0; k < 6; ++k) check(m.coefficients[i][k], g.coefficients[i][k]);
    core.reset();
    core.inject(0, {0.8F}); (void)core.step();
    assert(std::abs(core.value(0)[0] - 0.12F) < 1e-6);
    p.first_derivative_limit = -1; bool rejected = false;
    try { core.set_parameters(p); } catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
}

static void bounded_derivatives() {
    using A = WaveNeuralCore::Activation;
    for (double raw : {-20.0, -2.0, 0.0, 2.0, 20.0}) {
        WaveNeuralCore core(1, 2, A::identity(), 1);
        auto p = core.parameters(); p.feedback_learning_rate = 0; p.coefficient_learning_rate = 0; core.set_parameters(p);
        WaveTrainer m(core);
        m.derivative_coefficients = {raw};
        m.second_derivative_coefficients = {-raw};
        m.apply_to(core);
        WaveTrainer imported(core);
        assert(imported.derivative_coefficients[0] == raw);
        assert(imported.second_derivative_coefficients[0] == -raw);
        const std::vector<WaveTrainer::Vector> input = {{0.4, -0.3}, {0.1, 0.5}, {-0.2, 0.1}, {0.3, -0.4}};
        const WaveTrainer::Vector target = {0.2, -0.1};
        auto result = m.forward(input, target);
        for (std::size_t t = 0; t < input.size(); ++t) {
            core.inject(0, {static_cast<float>(input[t][0]), static_cast<float>(input[t][1])});
            (void)core.step();
            for (std::size_t c = 0; c < 2; ++c) {
                double prior = t ? result.ticks[t-1].raw[c] : 0;
                double older = t > 1 ? result.ticks[t-2].raw[c] : 0;
                double oldest = t > 2 ? result.ticks[t-3].raw[c] : 0;
                double expected = result.ticks[t].raw[c] - std::tanh(raw) * (prior - older)
                                  - (std::tanh(-raw) / 8.0) * (prior - 2 * older + oldest);
                assert(std::abs(result.ticks[t].state[c] - expected) < 1e-12);
                assert(std::abs(core.value(0)[c] - expected) < 1e-6);
            }
        }
        assert(std::abs(std::tanh(raw)) <= 1.0);
        assert(std::abs(std::tanh(-raw) / 8.0) <= 0.125);
        auto g = m.backward(input, target);
        auto check = [&](double& v, double expected) {
            double old = v, h = 1e-5;
            v = old + h; double a = m.forward(input, target).loss;
            v = old - h; double b = m.forward(input, target).loss; v = old;
            assert(std::abs((a - b) / (2 * h) - expected) < 1e-9);
        };
        check(m.derivative_coefficients[0], g.derivative_coefficients[0]);
        check(m.second_derivative_coefficients[0], g.second_derivative_coefficients[0]);
    }
}

int main() {
    bounded_derivatives(); derivative_limits(); cross_lane_weights_are_trainable(); core_comparison(); all_activations(); multidimensional(); apply_roundtrip(); context_training(); masked_training();
    std::cout << "wave trainer tests passed\n";
}
