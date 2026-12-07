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
// states. Online adaptation and context commands are not modeled. At zero input the core
// suppresses propagation; its discontinuity is assigned zero branch derivative.
// Clamp boundaries likewise use a zero temperature derivative.
class WaveTrainer {
public:
    using Vector = std::vector<double>;
    struct Edge { std::size_t source, destination; double weight; bool feedback = false; };
    struct Gradients { std::vector<double> weights; std::vector<std::array<double, 6>> coefficients; std::vector<double> context_gains; std::vector<double> derivative_coefficients; std::vector<double> second_derivative_coefficients; double context_gain = 0.0; };
    struct Tick { Vector input, state; double temperature; Vector context, effective_input, raw; };
    struct Result { std::vector<Tick> ticks; double loss; };

    using ActivationKind = WaveNeuralCore::Activation::Kind;
    using NodeRole = WaveNeuralCore::NodeRole;
    std::vector<std::array<double, 6>> coefficients;
    std::vector<ActivationKind> activation_kinds;
    std::vector<NodeRole> roles;
    std::vector<double> context_gains;
    // Raw parameters; effective temporal coefficients are their tanh.
    std::vector<double> derivative_coefficients;
    std::vector<double> second_derivative_coefficients;
    std::vector<Edge> edges;
    double temperature_gain = 1.0, temperature_limit = 4.0, damping = 1.0, context_gain = 1.0;
    double first_derivative_limit = 0.0, second_derivative_limit = 0.0;

    explicit WaveTrainer(std::size_t nodes) : WaveTrainer(nodes, 1) {}
    WaveTrainer(std::size_t nodes, std::size_t dimension)
        : coefficients(nodes), activation_kinds(nodes, ActivationKind::TANH_POLYNOMIAL), roles(nodes, NodeRole::STANDARD), context_gains(nodes, 1.0), derivative_coefficients(nodes, 0.0), second_derivative_coefficients(nodes, 0.0), dimension_(dimension) {
        if (!nodes || !dimension) throw std::invalid_argument("empty trainer");
        if (nodes > Vector().max_size() / dimension) throw std::invalid_argument("trainer dimensions too large");
        for (auto& c : coefficients) c[1] = 1.0;
    }
    std::size_t vector_dimension() const noexcept { return dimension_; }

    // Import only the subset for which parameters remain fixed throughout a run.
    explicit WaveTrainer(const WaveNeuralCore& core) : WaveTrainer(core, {}) {}
    // An explicit gains vector can override values imported from the core.
    WaveTrainer(const WaveNeuralCore& core, const Vector& gains) : WaveTrainer(core.neuron_count(), core.vector_dimension()) {
        if (!gains.empty() && gains.size() != coefficients.size()) throw std::invalid_argument("invalid context gain count");
        const auto& p = core.parameters();
        if (p.feedback_learning_rate != 0 || p.coefficient_learning_rate != 0)
            throw std::invalid_argument("trainer requires online correction disabled");
        temperature_gain = p.temperature_gain; temperature_limit = p.temperature_limit; damping = p.damping; context_gain = p.context_gain;
        first_derivative_limit = p.first_derivative_limit; second_derivative_limit = p.second_derivative_limit;
        for (std::size_t i = 0; i < coefficients.size(); ++i) {
            derivative_coefficients[i] = core.derivative_coefficient(i);
            second_derivative_coefficients[i] = core.second_derivative_coefficient(i);
            roles[i] = core.node_role(i);
            context_gains[i] = gains.empty() ? core.node_context_gain(i) : gains[i];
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
            p.temperature_gain != to_scalar(temperature_gain) || p.temperature_limit != to_scalar(temperature_limit) || p.damping != to_scalar(damping) || p.context_gain != to_scalar(context_gain) ||
            p.first_derivative_limit != to_scalar(first_derivative_limit) || p.second_derivative_limit != to_scalar(second_derivative_limit))
            throw std::invalid_argument("core runtime parameters mismatch");
        auto snapshot = core.snapshot_parameters();
        std::size_t edge_index = 0;
        for (std::size_t i = 0; i < coefficients.size(); ++i) {
            if (core.node_role(i) != roles[i])
                throw std::invalid_argument("role mismatch");
            (void)to_scalar(context_gains[i]);
            snapshot.derivative_coefficients[i] = to_scalar(derivative_coefficients[i]);
            snapshot.second_derivative_coefficients[i] = to_scalar(second_derivative_coefficients[i]);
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
        // Gains are not included in the core snapshot and have no getter.
        for (std::size_t i = 0; i < roles.size(); ++i)
            core.set_node_role(i, roles[i], to_scalar(context_gains[i]));
    }

    Result forward(const std::vector<Vector>& injections, const Vector& target) const {
        return forward_masked(injections, target, Vector(coefficients.size() * dimension_, 1.0));
    }

    // Mask entries are binary and use the same node-major layout as the target.
    Result forward_masked(const std::vector<Vector>& injections, const Vector& target, const Vector& mask) const {
        validate();
        validate_mask(mask);
        const auto n = coefficients.size() * dimension_;
        if (injections.empty() || target.size() != n) throw std::invalid_argument("invalid sequence or target");
        for (double v : target) finite(v);
        Vector pending(n, 0.0), context(dimension_, 0.0), previous(n, 0.0), previous_delta(n, 0.0), raw_previous(n, 0.0), raw_older(n, 0.0), raw_oldest(n, 0.0);
        Result result{{}, 0.0};
        for (const auto& injection : injections) {
            if (injection.size() != n) throw std::invalid_argument("invalid injection size");
            Tick tick{pending, Vector(n), 0.0, context, Vector(n), Vector(n)};
            double sum = 0;
            for (std::size_t i = 0; i < n; ++i) { finite(injection[i]); tick.input[i] += injection[i]; sum += tick.input[i]; }
            tick.temperature = std::clamp(sum * temperature_gain, -temperature_limit, temperature_limit);
            for (std::size_t node = 0; node < coefficients.size(); ++node)
                for (std::size_t component = 0; component < dimension_; ++component) {
                    const std::size_t i = node * dimension_ + component;
                    tick.effective_input[i] = tick.input[i] + (roles[node] == NodeRole::CONTEXT_READER ? context[component] * context_gains[node] * context_gain : 0.0);
                    double x = base(activation_kinds[node], tick.effective_input[i]).first, power = 1, y = 0;
                    for (double c : coefficients[node]) { y += c * power; power *= x; }
                    tick.raw[i] = y;
                    double value = damping * (y - std::tanh(derivative_coefficients[node]) * (raw_previous[i] - raw_older[i]) - (std::tanh(second_derivative_coefficients[node]) / 8.0) * (raw_previous[i] - 2.0 * raw_older[i] + raw_oldest[i]));
                    raw_oldest[i] = raw_older[i];
                    raw_older[i] = raw_previous[i]; raw_previous[i] = y;
                    if (first_derivative_limit > 0 || second_derivative_limit > 0) {
                        double delta = value - previous[i];
                        if (second_derivative_limit > 0)
                            delta = std::clamp(delta, previous_delta[i] - second_derivative_limit, previous_delta[i] + second_derivative_limit);
                        if (first_derivative_limit > 0)
                            delta = std::clamp(delta, -first_derivative_limit, first_derivative_limit);
                        value = previous[i] + delta;
                    }
                    previous_delta[i] = value - previous[i];
                    tick.state[i] = previous[i] = value;
                }
            std::fill(pending.begin(), pending.end(), 0.0);
            std::fill(context.begin(), context.end(), 0.0);
            // Controllers contribute to a global vector read by readers on the next
            // tick. Temperature is computed from pending waves, without context.
            for (std::size_t node = 0; node < roles.size(); ++node) {
                bool active = false;
                for (std::size_t c = 0; c < dimension_; ++c) active |= tick.effective_input[node * dimension_ + c] != 0.0;
                if (active && roles[node] == NodeRole::CONTEXT_CONTROLLER)
                    for (std::size_t c = 0; c < dimension_; ++c)
                        context[c] += tick.state[node * dimension_ + c] * tick.temperature;
            }
            for (const auto& e : edges) {
                bool active = false;
                for (std::size_t c = 0; c < dimension_; ++c) active |= tick.effective_input[e.source * dimension_ + c] != 0.0;
                if (active) for (std::size_t c = 0; c < dimension_; ++c)
                    pending[e.destination * dimension_ + c] += tick.state[e.source * dimension_ + c] * e.weight * tick.temperature;
            }
            result.ticks.push_back(std::move(tick));
        }
        for (std::size_t i = 0; i < n; ++i) {
            if (mask[i] != 0.0) {
                double d = result.ticks.back().state[i] - target[i]; result.loss += 0.5 * d * d;
            }
        }
        return result;
    }

    Gradients backward(const std::vector<Vector>& injections, const Vector& target) const {
        return backward_masked(injections, target, Vector(coefficients.size() * dimension_, 1.0));
    }

    Gradients backward_masked(const std::vector<Vector>& injections, const Vector& target, const Vector& mask) const {
        auto run = forward_masked(injections, target, mask);
        const auto n = coefficients.size() * dimension_;
        Gradients g{std::vector<double>(edges.size(), 0.0), std::vector<std::array<double, 6>>(coefficients.size()), std::vector<double>(coefficients.size(), 0.0), std::vector<double>(coefficients.size(), 0.0), std::vector<double>(coefficients.size(), 0.0)};
        Vector pending_gradient(n, 0.0), context_gradient(dimension_, 0.0);
        Vector carry_state(n, 0.0), carry_delta(n, 0.0);
        std::vector<Vector> raw_adj(run.ticks.size(), Vector(n, 0.0));
        for (std::size_t t = run.ticks.size(); t-- > 0;) {
            const auto& tick = run.ticks[t];
            Vector state_gradient(n, 0.0), input_gradient(n, 0.0);
            if (t + 1 == run.ticks.size())
                for (std::size_t i = 0; i < n; ++i) if (mask[i] != 0.0) state_gradient[i] = tick.state[i] - target[i];
            double temperature_gradient = 0;
            for (std::size_t j = 0; j < edges.size(); ++j) {
                const auto& e = edges[j];
                bool active = false;
                for (std::size_t c = 0; c < dimension_; ++c) active |= tick.effective_input[e.source * dimension_ + c] != 0.0;
                if (!active) continue;
                for (std::size_t c = 0; c < dimension_; ++c) {
                    const auto source = e.source * dimension_ + c, destination = e.destination * dimension_ + c;
                    double upstream = pending_gradient[destination];
                    g.weights[j] += upstream * tick.state[source] * tick.temperature;
                    state_gradient[source] += upstream * e.weight * tick.temperature;
                    temperature_gradient += upstream * tick.state[source] * e.weight;
                }
            }
            for (std::size_t node = 0; node < roles.size(); ++node) {
                bool active = false;
                for (std::size_t c = 0; c < dimension_; ++c) active |= tick.effective_input[node * dimension_ + c] != 0.0;
                if (active && roles[node] == NodeRole::CONTEXT_CONTROLLER)
                    for (std::size_t c = 0; c < dimension_; ++c) {
                        auto i = node * dimension_ + c;
                        state_gradient[i] += context_gradient[c] * tick.temperature;
                        temperature_gradient += context_gradient[c] * tick.state[i];
                    }
            }
            double sum = 0; for (double v : tick.input) sum += v;
            double raw = sum * temperature_gain;
            double temp_input = (raw > -temperature_limit && raw < temperature_limit) ? temperature_gradient * temperature_gain : 0;
            Vector previous_context_gradient(dimension_, 0.0);
            for (std::size_t i = 0; i < n; ++i) {
                const auto node = i / dimension_;
                auto [x, base_derivative] = base(activation_kinds[node], tick.effective_input[i]);
                double previous = t ? run.ticks[t - 1].state[i] : 0.0;
                double previous_delta = t ? previous - (t > 1 ? run.ticks[t - 2].state[i] : 0.0) : 0.0;
                double raw = 0.0, raw_power = 1.0;
                for (double c : coefficients[node]) { raw += c * raw_power; raw_power *= x; }
                double prior_raw = t ? run.ticks[t - 1].raw[i] : 0.0;
                double older_raw = t > 1 ? run.ticks[t - 2].raw[i] : 0.0;
                double oldest_raw = t > 2 ? run.ticks[t - 3].raw[i] : 0.0;
                const double d1 = std::tanh(derivative_coefficients[node]);
                const double d2 = std::tanh(second_derivative_coefficients[node]) / 8.0;
                double delta = damping * (raw - d1 * (prior_raw - older_raw) - d2 * (prior_raw - 2.0 * older_raw + oldest_raw)) - previous;
                double second_branch = 1.0, first_branch = 1.0;
                if (second_derivative_limit > 0) {
                    second_branch = delta > previous_delta - second_derivative_limit && delta < previous_delta + second_derivative_limit ? 1.0 : 0.0;
                    delta = std::clamp(delta, previous_delta - second_derivative_limit, previous_delta + second_derivative_limit);
                }
                if (first_derivative_limit > 0)
                    first_branch = delta > -first_derivative_limit && delta < first_derivative_limit ? 1.0 : 0.0;
                double total = state_gradient[i] + carry_state[i] + carry_delta[i];
                double delta_gradient = total * first_branch;
                double raw_gradient = delta_gradient * second_branch;
                double next_carry_state = total - carry_delta[i] - raw_gradient;
                double next_carry_delta = delta_gradient * (1.0 - second_branch);
                carry_state[i] = next_carry_state;
                carry_delta[i] = next_carry_delta;
                g.derivative_coefficients[node] -= raw_gradient * damping * (prior_raw - older_raw) * (1.0 - d1 * d1);
                g.second_derivative_coefficients[node] -= raw_gradient * damping * (prior_raw - 2.0 * older_raw + oldest_raw) * (1.0 - 64.0 * d2 * d2) / 8.0;
                if (t) raw_adj[t - 1][i] -= raw_gradient * damping * (d1 + d2);
                if (t > 1) raw_adj[t - 2][i] += raw_gradient * damping * (d1 + 2.0 * d2);
                if (t > 2) raw_adj[t - 3][i] -= raw_gradient * damping * d2;
                state_gradient[i] = raw_gradient * damping + raw_adj[t][i];
                double power = 1, derivative = 0;
                for (std::size_t k = 0; k < 6; ++k) {
                    g.coefficients[node][k] += state_gradient[i] * power;
                    if (k) derivative += k * coefficients[node][k] * std::pow(x, static_cast<int>(k - 1));
                    power *= x;
                }
                double effective_gradient = state_gradient[i] * derivative * base_derivative;
                input_gradient[i] = temp_input + effective_gradient;
                if (roles[node] == NodeRole::CONTEXT_READER) {
                    const auto c = i % dimension_;
                    previous_context_gradient[c] += effective_gradient * context_gains[node] * context_gain;
                    g.context_gains[node] += effective_gradient * tick.context[c] * context_gain;
                    g.context_gain += effective_gradient * tick.context[c] * context_gains[node];
                }
            }
            pending_gradient = std::move(input_gradient);
            context_gradient = std::move(previous_context_gradient);
        }
        return g;
    }

    // Global L2 norm clipping; returns the loss before the update.
    double sgd(const std::vector<Vector>& injections, const Vector& target, double rate, double max_norm) {
        return sgd_masked(injections, target, Vector(coefficients.size() * dimension_, 1.0), rate, max_norm);
    }

    double sgd_masked(const std::vector<Vector>& injections, const Vector& target, const Vector& mask, double rate, double max_norm) {
        finite(rate); finite(max_norm);
        if (rate < 0 || max_norm <= 0) throw std::invalid_argument("invalid SGD parameters");
        auto loss = forward_masked(injections, target, mask).loss;
        auto g = backward_masked(injections, target, mask);
        double norm = 0;
        for (double v : g.weights) norm = std::hypot(norm, v);
        for (const auto& c : g.coefficients) for (double v : c) norm = std::hypot(norm, v);
        for (double v : g.context_gains) norm = std::hypot(norm, v);
        for (double v : g.derivative_coefficients) norm = std::hypot(norm, v);
        for (double v : g.second_derivative_coefficients) norm = std::hypot(norm, v);
        if (!std::isfinite(norm)) throw std::overflow_error("non-finite gradient");
        double scale = norm > max_norm ? max_norm / norm : 1.0;
        for (std::size_t i = 0; i < edges.size(); ++i) edges[i].weight -= rate * scale * g.weights[i];
        for (std::size_t i = 0; i < coefficients.size(); ++i)
            for (std::size_t k = 0; k < 6; ++k) coefficients[i][k] -= rate * scale * g.coefficients[i][k];
        for (std::size_t i = 0; i < context_gains.size(); ++i) context_gains[i] -= rate * scale * g.context_gains[i];
        for (std::size_t i = 0; i < derivative_coefficients.size(); ++i) derivative_coefficients[i] -= rate * scale * g.derivative_coefficients[i];
        for (std::size_t i = 0; i < second_derivative_coefficients.size(); ++i) second_derivative_coefficients[i] -= rate * scale * g.second_derivative_coefficients[i];
        return loss;
    }
private:
    std::size_t dimension_;
    void validate_mask(const Vector& mask) const {
        if (mask.size() != coefficients.size() * dimension_) throw std::invalid_argument("invalid mask size");
        for (double v : mask) if (v != 0.0 && v != 1.0) throw std::invalid_argument("mask must be binary");
    }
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
        if (roles.size() != coefficients.size() || context_gains.size() != coefficients.size()) throw std::invalid_argument("invalid context count");
        for (auto role : roles) if (role != NodeRole::STANDARD && role != NodeRole::CONTEXT_CONTROLLER && role != NodeRole::CONTEXT_READER) throw std::invalid_argument("invalid role");
        for (double gain : context_gains) finite(gain);
        if (derivative_coefficients.size() != coefficients.size()) throw std::invalid_argument("invalid derivative coefficient count");
        for (double d : derivative_coefficients) finite(d);
        if (second_derivative_coefficients.size() != coefficients.size()) throw std::invalid_argument("invalid second derivative coefficient count");
        for (double d : second_derivative_coefficients) finite(d);
        if (activation_kinds.size() != coefficients.size()) throw std::invalid_argument("invalid activation count");
        for (auto kind : activation_kinds) (void)base(kind, 0.0);
        finite(temperature_gain); finite(temperature_limit); finite(damping); finite(context_gain);
        finite(first_derivative_limit); finite(second_derivative_limit);
        if (first_derivative_limit < 0 || second_derivative_limit < 0) throw std::invalid_argument("negative derivative limit");
        if (temperature_limit < 0) throw std::invalid_argument("negative temperature limit");
        for (const auto& c : coefficients) for (double v : c) finite(v);
        for (const auto& e : edges) {
            if (e.source >= coefficients.size() || e.destination >= coefficients.size()) throw std::invalid_argument("invalid edge");
            finite(e.weight);
        }
    }
};
} // namespace ae::mind
