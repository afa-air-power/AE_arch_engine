#pragma once
// ADR-0019: docs/adr/0019-native-wave-training.md

#include "wave_neural_core.hpp"
#include <array>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ae::mind {

// Experimental fixed-topology teaching model. Vectors are flattened node-major:
// index = node * vector_dimension() + component. Inputs are added to the
// pending buffer at each tick; loss is half the squared error of the final
// states. No context or online adaptation is modeled. At zero input the core
// suppresses propagation; its discontinuity is assigned zero branch derivative.
// Clamp boundaries likewise use a zero temperature derivative.
class WaveTrainer {
public:
    using Vector = std::vector<double>;
    struct Edge { std::size_t source, destination; double weight; bool feedback = false; };
    struct Gradients { std::vector<double> weights; std::vector<std::array<double, 6>> coefficients; };
    struct Tick { Vector input, state; double temperature; };
    struct Result { std::vector<Tick> ticks; double loss; };

    using ActivationKind = WaveNeuralCore::Activation::Kind;
    std::vector<std::array<double, 6>> coefficients;
    std::vector<ActivationKind> activation_kinds;
    std::vector<Edge> edges;
    double temperature_gain = 1.0, temperature_limit = 4.0, damping = 1.0;

    explicit WaveTrainer(std::size_t nodes) : WaveTrainer(nodes, 1) {}
    WaveTrainer(std::size_t nodes, std::size_t dimension)
        : coefficients(nodes), activation_kinds(nodes, ActivationKind::TANH_POLYNOMIAL), dimension_(dimension) {
        if (!nodes || !dimension) throw std::invalid_argument("empty trainer");
        if (nodes > Vector().max_size() / dimension) throw std::invalid_argument("trainer dimensions too large");
        for (auto& c : coefficients) c[1] = 1.0;
    }
    std::size_t vector_dimension() const noexcept { return dimension_; }

    // Import only the subset for which parameters remain fixed throughout a run.
    explicit WaveTrainer(const WaveNeuralCore& core) : WaveTrainer(core.neuron_count(), core.vector_dimension()) {
        const auto& p = core.parameters();
        if (p.feedback_learning_rate != 0 || p.coefficient_learning_rate != 0)
            throw std::invalid_argument("trainer requires online correction disabled");
        temperature_gain = p.temperature_gain; temperature_limit = p.temperature_limit; damping = p.damping;
        for (std::size_t i = 0; i < coefficients.size(); ++i) {
            if (core.node_role(i) != WaveNeuralCore::NodeRole::STANDARD)
                throw std::invalid_argument("unsupported role");
            activation_kinds[i] = core.activation(i).kind;
            for (std::size_t k = 0; k < 6; ++k) coefficients[i][k] = core.activation(i).coefficients[k];
            for (const auto& e : core.outgoing_edges(i)) edges.push_back({i, e.destination, e.weight, e.feedback});
        }
        validate();
    }

    // Runtime globals are not part of a parameter snapshot and must already match.
    void apply_to(WaveNeuralCore& core) const {
        validate();
        if (core.neuron_count() != coefficients.size() || core.vector_dimension() != dimension_)
            throw std::invalid_argument("trainer dimension mismatch");
        const auto& p = core.parameters();
        if (p.feedback_learning_rate != 0 || p.coefficient_learning_rate != 0 ||
            p.temperature_gain != to_scalar(temperature_gain) || p.temperature_limit != to_scalar(temperature_limit) || p.damping != to_scalar(damping))
            throw std::invalid_argument("core runtime parameters mismatch");
        auto snapshot = core.snapshot_parameters();
        std::size_t edge_index = 0;
        for (std::size_t i = 0; i < coefficients.size(); ++i) {
            if (core.node_role(i) != WaveNeuralCore::NodeRole::STANDARD)
                throw std::invalid_argument("unsupported role");
            snapshot.activations[i].kind = activation_kinds[i];
            for (std::size_t k = 0; k < 6; ++k)
                snapshot.activations[i].coefficients[k] = to_scalar(coefficients[i][k]);
            for (auto& edge : snapshot.outgoing[i]) {
                if (edge_index >= edges.size()) throw std::invalid_argument("edge topology mismatch");
                const auto& trained = edges[edge_index++];
                if (trained.source != i || trained.destination != edge.destination || trained.feedback != edge.feedback)
                    throw std::invalid_argument("edge topology mismatch");
                edge.weight = to_scalar(trained.weight);
            }
        }
        if (edge_index != edges.size()) throw std::invalid_argument("edge topology mismatch");
        core.apply_parameters(snapshot);
    }

    Result forward(const std::vector<Vector>& injections, const Vector& target) const {
        validate();
        const auto n = coefficients.size() * dimension_;
        if (injections.empty() || target.size() != n) throw std::invalid_argument("invalid sequence or target");
        for (double v : target) finite(v);
        Vector pending(n, 0.0);
        Result result{{}, 0.0};
        for (const auto& injection : injections) {
            if (injection.size() != n) throw std::invalid_argument("invalid injection size");
            Tick tick{pending, Vector(n), 0.0};
            double sum = 0;
            for (std::size_t i = 0; i < n; ++i) { finite(injection[i]); tick.input[i] += injection[i]; sum += tick.input[i]; }
            tick.temperature = std::clamp(sum * temperature_gain, -temperature_limit, temperature_limit);
            for (std::size_t node = 0; node < coefficients.size(); ++node)
                for (std::size_t component = 0; component < dimension_; ++component) {
                    const std::size_t i = node * dimension_ + component;
                    double x = base(activation_kinds[node], tick.input[i]).first, power = 1, y = 0;
                    for (double c : coefficients[node]) { y += c * power; power *= x; }
                    tick.state[i] = damping * y;
                }
            std::fill(pending.begin(), pending.end(), 0.0);
            for (const auto& e : edges) {
                bool active = false;
                for (std::size_t c = 0; c < dimension_; ++c) active |= tick.input[e.source * dimension_ + c] != 0.0;
                if (active) for (std::size_t c = 0; c < dimension_; ++c)
                    pending[e.destination * dimension_ + c] += tick.state[e.source * dimension_ + c] * e.weight * tick.temperature;
            }
            result.ticks.push_back(std::move(tick));
        }
        for (std::size_t i = 0; i < n; ++i) {
            double d = result.ticks.back().state[i] - target[i]; result.loss += 0.5 * d * d;
        }
        return result;
    }

    Gradients backward(const std::vector<Vector>& injections, const Vector& target) const {
        auto run = forward(injections, target);
        const auto n = coefficients.size() * dimension_;
        Gradients g{std::vector<double>(edges.size(), 0.0), std::vector<std::array<double, 6>>(coefficients.size())};
        Vector pending_gradient(n, 0.0);
        for (std::size_t t = run.ticks.size(); t-- > 0;) {
            const auto& tick = run.ticks[t];
            Vector state_gradient(n, 0.0), input_gradient(n, 0.0);
            if (t + 1 == run.ticks.size())
                for (std::size_t i = 0; i < n; ++i) state_gradient[i] = tick.state[i] - target[i];
            double temperature_gradient = 0;
            for (std::size_t j = 0; j < edges.size(); ++j) {
                const auto& e = edges[j];
                bool active = false;
                for (std::size_t c = 0; c < dimension_; ++c) active |= tick.input[e.source * dimension_ + c] != 0.0;
                if (!active) continue;
                for (std::size_t c = 0; c < dimension_; ++c) {
                    const auto source = e.source * dimension_ + c, destination = e.destination * dimension_ + c;
                    double upstream = pending_gradient[destination];
                    g.weights[j] += upstream * tick.state[source] * tick.temperature;
                    state_gradient[source] += upstream * e.weight * tick.temperature;
                    temperature_gradient += upstream * tick.state[source] * e.weight;
                }
            }
            double sum = 0; for (double v : tick.input) sum += v;
            double raw = sum * temperature_gain;
            double temp_input = (raw > -temperature_limit && raw < temperature_limit) ? temperature_gradient * temperature_gain : 0;
            for (std::size_t i = 0; i < n; ++i) {
                const auto node = i / dimension_;
                auto [x, base_derivative] = base(activation_kinds[node], tick.input[i]);
                double power = 1, derivative = 0;
                for (std::size_t k = 0; k < 6; ++k) {
                    g.coefficients[node][k] += state_gradient[i] * damping * power;
                    if (k) derivative += k * coefficients[node][k] * std::pow(x, static_cast<int>(k - 1));
                    power *= x;
                }
                input_gradient[i] = temp_input + state_gradient[i] * damping * derivative * base_derivative;
            }
            pending_gradient = std::move(input_gradient);
        }
        return g;
    }

    // Global L2 norm clipping; returns the loss before the update.
    double sgd(const std::vector<Vector>& injections, const Vector& target, double rate, double max_norm) {
        finite(rate); finite(max_norm);
        if (rate < 0 || max_norm <= 0) throw std::invalid_argument("invalid SGD parameters");
        auto loss = forward(injections, target).loss;
        auto g = backward(injections, target);
        double norm = 0;
        for (double v : g.weights) norm = std::hypot(norm, v);
        for (const auto& c : g.coefficients) for (double v : c) norm = std::hypot(norm, v);
        if (!std::isfinite(norm)) throw std::overflow_error("non-finite gradient");
        double scale = norm > max_norm ? max_norm / norm : 1.0;
        for (std::size_t i = 0; i < edges.size(); ++i) edges[i].weight -= rate * scale * g.weights[i];
        for (std::size_t i = 0; i < coefficients.size(); ++i)
            for (std::size_t k = 0; k < 6; ++k) coefficients[i][k] -= rate * scale * g.coefficients[i][k];
        return loss;
    }
private:
    std::size_t dimension_;
    // At ReLU and clamp corners choose the zero branch derivative.
    static std::pair<double, double> base(ActivationKind kind, double x) {
        switch (kind) {
        case ActivationKind::IDENTITY: return {x, 1};
        case ActivationKind::RELU: return {std::max(x, 0.0), x > 0 ? 1.0 : 0.0};
        case ActivationKind::SIGMOID: {
            double e = std::exp(x >= 0 ? -x : x);
            double y = x >= 0 ? 1 / (1 + e) : e / (1 + e);
            return {y, y * (1 - y)};
        }
        case ActivationKind::BOUNDED: return {std::clamp(x, -1.0, 1.0), x > -1 && x < 1 ? 1.0 : 0.0};
        case ActivationKind::SOFT_SIGN: {
            double d = 1 + std::abs(x);
            return {std::isinf(x) ? std::copysign(1.0, x) : x / d, 1 / d / d};
        }
        case ActivationKind::TANH_POLYNOMIAL: {
            double y = std::tanh(x); return {y, 1 - y * y};
        }
        }
        throw std::invalid_argument("invalid activation kind");
    }
    static void finite(double v) { if (!std::isfinite(v)) throw std::invalid_argument("non-finite value"); }
    static WaveNeuralCore::Scalar to_scalar(double v) {
        auto converted = static_cast<WaveNeuralCore::Scalar>(v);
        if (!std::isfinite(converted)) throw std::invalid_argument("parameter out of scalar range");
        return converted;
    }
    void validate() const {
        if (coefficients.empty()) throw std::invalid_argument("empty trainer");
        if (coefficients.size() > Vector().max_size() / dimension_) throw std::invalid_argument("trainer dimensions too large");
        if (activation_kinds.size() != coefficients.size()) throw std::invalid_argument("invalid activation count");
        for (auto kind : activation_kinds) (void)base(kind, 0.0);
        finite(temperature_gain); finite(temperature_limit); finite(damping);
        if (temperature_limit < 0) throw std::invalid_argument("negative temperature limit");
        for (const auto& c : coefficients) for (double v : c) finite(v);
        for (const auto& e : edges) {
            if (e.source >= coefficients.size() || e.destination >= coefficients.size()) throw std::invalid_argument("invalid edge");
            finite(e.weight);
        }
    }
};
} // namespace ae::mind
