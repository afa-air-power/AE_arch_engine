#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace ae::mind {

// Synchronous sparse wave graph. Forward links can be layered as a DAG;
// feedback links are delayed because every step writes only to next_pending.
class WaveNeuralCore {
public:
    using Scalar = float;
    using Vector = std::vector<Scalar>;
    static constexpr std::size_t MAX_POLYNOMIAL_DEGREE = 5;
    // The history belongs to each individual neuron (not to a hierarchical
    // cluster) and contains one amplitude-of-change sample per tick.
    static constexpr std::size_t OSCILLATION_HISTORY_LENGTH = 127;

    enum class NodeRole : std::uint8_t {
        STANDARD,
        CONTEXT_CONTROLLER,
        CONTEXT_READER
    };

    struct GlobalParameters {
        Scalar temperature_gain = 1.0F;
        Scalar temperature_limit = 4.0F;
        Scalar context_gain = 1.0F;
        Scalar feedback_learning_rate = 0.00001F;
        Scalar coefficient_learning_rate = 0.00001F;
        Scalar oscillation_epsilon = 0.001F;
        // Mean per-neuron change at which the transfer changes direction.
        Scalar oscillation_threshold = 0.001F;
        Scalar damping = 1.0F;
        // Per-component finite differences per tick; zero disables a limit.
        Scalar first_derivative_limit = 0.0F;
        Scalar second_derivative_limit = 0.0F;
    };

    struct Activation {
        enum class Kind : std::uint8_t { TANH_POLYNOMIAL, IDENTITY, RELU, SIGMOID, BOUNDED, SOFT_SIGN };

        // f(x) = sum(coefficients[i] * g(x)^i), where kind selects g.
        std::array<Scalar, MAX_POLYNOMIAL_DEGREE + 1> coefficients{};
        Kind kind = Kind::TANH_POLYNOMIAL;

        [[nodiscard]] Scalar operator()(Scalar x) const noexcept {
            Scalar base = 0.0F;
            switch (kind) {
            case Kind::IDENTITY: base = x; break;
            case Kind::RELU: base = std::max(x, 0.0F); break;
            case Kind::SIGMOID:
                if (x >= 0.0F) base = 1.0F / (1.0F + std::exp(-x));
                else { const Scalar e = std::exp(x); base = e / (1.0F + e); }
                break;
            case Kind::BOUNDED: base = std::clamp(x, -1.0F, 1.0F); break;
            case Kind::SOFT_SIGN:
                base = std::isinf(x) ? std::copysign(1.0F, x) : x / (1.0F + std::abs(x));
                break;
            case Kind::TANH_POLYNOMIAL: base = std::tanh(x); break;
            }
            // Skip zero terms, avoiding 0*infinity for unbounded base functions.
            Scalar result = coefficients[0];
            Scalar power = 1.0F;
            for (std::size_t i = 1; i < coefficients.size(); ++i) {
                power *= base;
                if (coefficients[i] != 0.0F) result += coefficients[i] * power;
            }
            return result;
        }

        static Activation tanh() noexcept {
            Activation result;
            result.coefficients[1] = 1.0F;
            return result;
        }

        static Activation tanh_polynomial(std::array<Scalar, MAX_POLYNOMIAL_DEGREE + 1> coefficients) noexcept {
            Activation result;
            result.coefficients = coefficients;
            return result;
        }

        static Activation identity() noexcept { return with_kind(Kind::IDENTITY); }
        static Activation relu() noexcept { return with_kind(Kind::RELU); }
        static Activation sigmoid() noexcept { return with_kind(Kind::SIGMOID); }
        // Hard clamp to [-1, 1].
        static Activation bounded() noexcept { return with_kind(Kind::BOUNDED); }
        static Activation soft_sign() noexcept { return with_kind(Kind::SOFT_SIGN); }

    private:
        static Activation with_kind(Kind kind) noexcept {
            Activation result;
            result.kind = kind;
            result.coefficients[1] = 1.0F;
            return result;
        }
    };

    struct Edge {
        std::uint32_t destination = 0;
        Scalar weight = 0.0F;
        bool feedback = false;
        Scalar previous_signal = 0.0F;
        bool remove_after_step = false;
    };

    struct EdgeParameter {
        std::uint32_t destination = 0;
        Scalar weight = 0.0F;
        bool feedback = false;
    };

    struct ParameterSnapshot {
        std::size_t vector_dimension = 0;
        std::vector<Activation> activations;
        std::vector<Scalar> derivative_coefficients;
        std::vector<Scalar> second_derivative_coefficients;
        std::vector<std::vector<EdgeParameter>> outgoing;
    };

    struct ContextCommand {
        std::size_t requested_root = 0;
        std::size_t spawn_parent = 0;
        Scalar spawn_strength = 0.0F;
        Scalar graph_shift = 0.0F;
        Scalar confidence = 0.0F;
    };

    WaveNeuralCore(std::size_t neuron_count, std::size_t vector_dimension,
                   Activation default_activation = Activation::tanh(),
                   std::size_t worker_count = 0)
        : dimension_(vector_dimension),
          activations_(neuron_count, default_activation),
          derivative_coefficients_(neuron_count, 0.0F),
          second_derivative_coefficients_(neuron_count, 0.0F),
          roles_(neuron_count, NodeRole::STANDARD),
          context_gains_(neuron_count, 1.0F),
          state_(neuron_count * vector_dimension, 0.0F),
          pending_(state_.size(), 0.0F),
          next_pending_(state_.size(), 0.0F),
          context_(state_.size(), 0.0F),
          next_context_(state_.size(), 0.0F),
          previous_state_(state_.size(), 0.0F),
          oscillation_history_(neuron_count),
          oscillation_history_sums_(neuron_count, 0.0F),
          outgoing_(neuron_count),
          worker_count_(normalise_worker_count(worker_count, neuron_count)) {
        if (neuron_count == 0 || vector_dimension == 0) {
            throw std::invalid_argument("WaveNeuralCore requires non-zero sizes");
        }
    }

    [[nodiscard]] std::size_t neuron_count() const noexcept { return outgoing_.size(); }
    [[nodiscard]] std::size_t vector_dimension() const noexcept { return dimension_; }
    [[nodiscard]] std::size_t worker_count() const noexcept { return worker_count_; }

    [[nodiscard]] const GlobalParameters& parameters() const noexcept { return parameters_; }

    void set_parameters(GlobalParameters parameters) {
        if (!std::isfinite(parameters.first_derivative_limit) || parameters.first_derivative_limit < 0 ||
            !std::isfinite(parameters.second_derivative_limit) || parameters.second_derivative_limit < 0)
            throw std::invalid_argument("invalid derivative limit");
        parameters_ = parameters;
    }

    void set_worker_count(std::size_t count) noexcept {
        worker_count_ = normalise_worker_count(count, neuron_count());
    }

    void set_activation(std::size_t neuron, Activation activation) {
        check_node(neuron);
        activations_[neuron] = activation;
    }

    [[nodiscard]] const Activation& activation(std::size_t neuron) const {
        check_node(neuron);
        return activations_[neuron];
    }

    // Setters, getters and snapshots expose raw parameters, not their tanh.
    void set_derivative_coefficient(std::size_t neuron, Scalar value) {
        check_node(neuron);
        if (!std::isfinite(value)) throw std::invalid_argument("invalid derivative coefficient");
        derivative_coefficients_[neuron] = value;
    }
    [[nodiscard]] Scalar derivative_coefficient(std::size_t neuron) const {
        check_node(neuron);
        return derivative_coefficients_[neuron];
    }

    void set_second_derivative_coefficient(std::size_t neuron, Scalar value) {
        check_node(neuron);
        if (!std::isfinite(value)) throw std::invalid_argument("invalid derivative coefficient");
        second_derivative_coefficients_[neuron] = value;
    }
    [[nodiscard]] Scalar second_derivative_coefficient(std::size_t neuron) const {
        check_node(neuron);
        return second_derivative_coefficients_[neuron];
    }

    void set_node_role(std::size_t neuron, NodeRole role, Scalar context_gain = 1.0F) {
        check_node(neuron);
        roles_[neuron] = role;
        context_gains_[neuron] = context_gain;
    }

    [[nodiscard]] NodeRole node_role(std::size_t neuron) const {
        check_node(neuron);
        return roles_[neuron];
    }

    [[nodiscard]] Scalar node_context_gain(std::size_t neuron) const {
        check_node(neuron);
        return context_gains_[neuron];
    }

    // Sparse graph: only explicitly added links consume edge storage/work.
    void add_edge(std::size_t source, std::size_t destination, Scalar weight,
                  bool feedback = false) {
        check_node(source);
        check_node(destination);
        outgoing_[source].push_back(
            Edge{static_cast<std::uint32_t>(destination), weight, feedback});
    }

    [[nodiscard]] const std::vector<Edge>& outgoing_edges(std::size_t neuron) const {
        check_node(neuron);
        return outgoing_[neuron];
    }

    [[nodiscard]] ParameterSnapshot snapshot_parameters() const {
        ParameterSnapshot snapshot;
        snapshot.vector_dimension = dimension_;
        snapshot.activations = activations_;
        snapshot.derivative_coefficients = derivative_coefficients_;
        snapshot.second_derivative_coefficients = second_derivative_coefficients_;
        snapshot.outgoing.resize(outgoing_.size());
        for (std::size_t source = 0; source < outgoing_.size(); ++source) {
            snapshot.outgoing[source].reserve(outgoing_[source].size());
            for (const Edge& edge : outgoing_[source]) {
                snapshot.outgoing[source].push_back(
                    EdgeParameter{edge.destination, edge.weight, edge.feedback});
            }
        }
        return snapshot;
    }

    // Validates a complete parameter snapshot without changing this core.
    void validate_parameters(const ParameterSnapshot& snapshot) const {
        if (snapshot.vector_dimension != dimension_ ||
            snapshot.activations.size() != neuron_count() ||
            (!snapshot.derivative_coefficients.empty() && snapshot.derivative_coefficients.size() != neuron_count()) ||
            (!snapshot.second_derivative_coefficients.empty() && snapshot.second_derivative_coefficients.size() != neuron_count()) ||
            snapshot.outgoing.size() != neuron_count()) {
            throw std::invalid_argument("parameter topology or dimension mismatch");
        }
        for (Scalar d : snapshot.derivative_coefficients)
            if (!std::isfinite(d)) throw std::invalid_argument("invalid derivative coefficient");
        for (Scalar d : snapshot.second_derivative_coefficients)
            if (!std::isfinite(d)) throw std::invalid_argument("invalid derivative coefficient");
        for (const Activation& activation : snapshot.activations) {
            if (static_cast<unsigned>(activation.kind) >
                static_cast<unsigned>(Activation::Kind::SOFT_SIGN)) {
                throw std::invalid_argument("invalid activation kind");
            }
            for (Scalar coefficient : activation.coefficients) {
                if (!std::isfinite(coefficient))
                    throw std::invalid_argument("non-finite activation coefficient");
            }
        }
        for (const auto& source_edges : snapshot.outgoing) {
            for (const EdgeParameter& edge : source_edges) {
                if (edge.destination >= neuron_count() || !std::isfinite(edge.weight))
                    throw std::invalid_argument("invalid edge parameter");
            }
        }
        for (std::size_t source = 0; source < neuron_count(); ++source) {
            if (snapshot.outgoing[source].size() != outgoing_[source].size())
                throw std::invalid_argument("edge topology mismatch");
            for (std::size_t i = 0; i < outgoing_[source].size(); ++i) {
                const Edge& current = outgoing_[source][i];
                const EdgeParameter& imported = snapshot.outgoing[source][i];
                if (current.destination != imported.destination ||
                    current.feedback != imported.feedback) {
                    throw std::invalid_argument("edge topology mismatch");
                }
            }
        }
    }

    // Applies a complete snapshot atomically. Feedback labels and runtime edge
    // state are deliberately retained from the destination core.
    void apply_parameters(const ParameterSnapshot& snapshot) {
        validate_parameters(snapshot);
        for (std::size_t node = 0; node < neuron_count(); ++node)
            activations_[node] = snapshot.activations[node];
        derivative_coefficients_ = snapshot.derivative_coefficients.empty() ? std::vector<Scalar>(neuron_count(), 0.0F) : snapshot.derivative_coefficients;
        second_derivative_coefficients_ = snapshot.second_derivative_coefficients.empty() ? std::vector<Scalar>(neuron_count(), 0.0F) : snapshot.second_derivative_coefficients;
        for (std::size_t source = 0; source < neuron_count(); ++source) {
            for (std::size_t i = 0; i < outgoing_[source].size(); ++i)
                outgoing_[source][i].weight = snapshot.outgoing[source][i].weight;
        }
    }

    // Rebuild topology only between sequences; resetting avoids carrying stale
    // pending waves or plasticity history across the structural boundary.
    void replace_topology(const std::vector<std::vector<EdgeParameter>>& topology) {
        if (topology.size() != neuron_count()) throw std::invalid_argument("topology node count mismatch");
        std::vector<std::vector<Edge>> replacement(neuron_count());
        for (std::size_t source = 0; source < topology.size(); ++source) {
            replacement[source].reserve(topology[source].size());
            for (const auto& edge : topology[source]) {
                if (edge.destination >= neuron_count() || !std::isfinite(edge.weight))
                    throw std::invalid_argument("invalid topology edge");
                replacement[source].push_back({edge.destination, edge.weight, edge.feedback});
            }
        }
        outgoing_.swap(replacement);
        reset();
    }

    void inject(std::size_t neuron, const Vector& wave) {
        check_node(neuron);
        if (wave.size() != dimension_) {
            throw std::invalid_argument("wave dimension does not match core");
        }
        add_to(pending_, neuron, wave);
    }

    // Runs one synchronous tick. Workers process disjoint source ranges into
    // private accumulators; deterministic reduction then merges them. This avoids
    // data races on fan-in nodes while retaining parallel propagation.
    [[nodiscard]] std::size_t step() {
        std::fill(next_pending_.begin(), next_pending_.end(), 0.0F);
        std::fill(next_context_.begin(), next_context_.end(), 0.0F);
        const Scalar raw_temperature = signal_sum(pending_);
        const Scalar temperature = std::clamp(
            raw_temperature * parameters_.temperature_gain,
            -parameters_.temperature_limit, parameters_.temperature_limit);
        const std::size_t workers = std::min(worker_count_, neuron_count());
        std::vector<std::vector<Scalar>> local_waves(
            workers, std::vector<Scalar>(state_.size(), 0.0F));
        std::vector<std::vector<Scalar>> local_context(
            workers, std::vector<Scalar>(state_.size(), 0.0F));
        std::vector<std::size_t> local_active(workers, 0);
        std::vector<std::thread> threads;
        threads.reserve(workers > 1 ? workers : 0);

        const auto run = [&](std::size_t worker) {
            const std::size_t begin = neuron_count() * worker / workers;
            const std::size_t end = neuron_count() * (worker + 1) / workers;
            for (std::size_t source = begin; source < end; ++source) {
                const std::size_t offset = source * dimension_;
                bool changed = false;
                for (std::size_t component = 0; component < dimension_; ++component) {
                    const Scalar input = pending_[offset + component] +
                        (roles_[source] == NodeRole::CONTEXT_READER
                             ? context_[component] * context_gains_[source] * parameters_.context_gain
                             : 0.0F);
                    const std::size_t i = offset + component;
                    Scalar raw = activations_[source](input);
                    Scalar value = (raw - std::tanh(derivative_coefficients_[source]) * (raw_previous_[i] - raw_older_[i]) - (std::tanh(second_derivative_coefficients_[source]) / 8.0F) * (raw_previous_[i] - 2.0F * raw_older_[i] + raw_oldest_[i])) * parameters_.damping;
                    raw_oldest_[i] = raw_older_[i];
                    raw_older_[i] = raw_previous_[i];
                    raw_previous_[i] = raw;
                    if (parameters_.first_derivative_limit > 0 || parameters_.second_derivative_limit > 0) {
                        Scalar delta = value - state_[i];
                        if (parameters_.second_derivative_limit > 0)
                            delta = std::clamp(delta, previous_delta_[i] - parameters_.second_derivative_limit,
                                               previous_delta_[i] + parameters_.second_derivative_limit);
                        if (parameters_.first_derivative_limit > 0)
                            delta = std::clamp(delta, -parameters_.first_derivative_limit, parameters_.first_derivative_limit);
                        value = state_[i] + delta;
                    }
                    previous_delta_[i] = value - state_[i];
                    state_scratch_[i] = value;
                    changed = changed || input != 0.0F;
                }
                if (!changed) continue;
                ++local_active[worker];
                const Scalar scale = temperature;
                if (roles_[source] == NodeRole::CONTEXT_CONTROLLER) {
                    for (std::size_t component = 0; component < dimension_; ++component) {
                        local_context[worker][component] +=
                            state_scratch_[offset + component] * scale;
                    }
                }
                for (Edge& edge : outgoing_[source]) {
                    const std::size_t destination =
                        static_cast<std::size_t>(edge.destination) * dimension_;
                    for (std::size_t component = 0; component < dimension_; ++component) {
                        local_waves[worker][destination + component] +=
                            state_scratch_[offset + component] * edge.weight * scale;
                        if (edge.feedback) {
                            const Scalar delta = std::clamp(
                                std::abs(scale) - std::abs(edge.previous_signal),
                                -parameters_.temperature_limit,
                                parameters_.temperature_limit);
                            const Scalar correction = parameters_.feedback_learning_rate * delta;
                            const Scalar previous_weight = edge.weight;
                            edge.weight = std::clamp(edge.weight + correction, -1.0F, 1.0F);
                            if (previous_weight != 0.0F && edge.weight == 0.0F)
                                edge.remove_after_step = true;
                            edge.previous_signal = scale;
                        }
                    }
                }
            }
        };

        for (std::size_t worker = 1; worker < workers; ++worker) {
            threads.emplace_back(run, worker);
        }
        run(0);
        for (auto& thread : threads) thread.join();
        for (auto& edges : outgoing_) {
            std::erase_if(edges, [](const Edge& edge) { return edge.remove_after_step; });
        }

        std::size_t active = 0;
        for (std::size_t worker = 0; worker < workers; ++worker) {
            active += local_active[worker];
            for (std::size_t i = 0; i < state_.size(); ++i) {
                next_pending_[i] += local_waves[worker][i];
                next_context_[i] += local_context[worker][i];
            }
        }
        state_.swap(state_scratch_);
        pending_.swap(next_pending_);
        context_.swap(next_context_);
        adapt_feedback_and_activation(temperature);
        temperature_ = temperature;
        ++tick_;
        return active;
    }

    [[nodiscard]] Scalar temperature() const noexcept { return temperature_; }

    [[nodiscard]] ContextCommand context_command() const noexcept {
        return command_;
    }

    void clear_context_command() noexcept {
        command_ = ContextCommand{};
    }

    [[nodiscard]] const Scalar* value_data(std::size_t neuron) const {
        check_node(neuron);
        return state_.data() + neuron * dimension_;
    }

    [[nodiscard]] Vector value(std::size_t neuron) const {
        check_node(neuron);
        const auto* begin = value_data(neuron);
        return Vector(begin, begin + dimension_);
    }

    [[nodiscard]] Vector context(std::size_t neuron) const {
        check_node(neuron);
        if (roles_[neuron] != NodeRole::CONTEXT_READER) return Vector(dimension_, 0.0F);
        const auto* begin = context_.data();
        return Vector(begin, begin + dimension_);
    }

    [[nodiscard]] std::uint64_t tick() const noexcept { return tick_; }

    // Mean absolute change over the fixed 127-tick history for one neuron.
    // This is per-neuron state, not a hierarchical-cluster measurement.
    [[nodiscard]] Scalar oscillation_amplitude(std::size_t neuron) const {
        check_node(neuron);
        return oscillation_history_sums_[neuron] /
            static_cast<Scalar>(OSCILLATION_HISTORY_LENGTH);
    }

    void set_oscillation_threshold(Scalar threshold) noexcept {
        parameters_.oscillation_threshold = std::max(threshold, 0.0F);
    }

    void reset() noexcept {
        std::fill(state_.begin(), state_.end(), 0.0F);
        std::fill(state_scratch_.begin(), state_scratch_.end(), 0.0F);
        std::fill(pending_.begin(), pending_.end(), 0.0F);
        std::fill(next_pending_.begin(), next_pending_.end(), 0.0F);
        std::fill(context_.begin(), context_.end(), 0.0F);
        std::fill(next_context_.begin(), next_context_.end(), 0.0F);
        std::fill(previous_state_.begin(), previous_state_.end(), 0.0F);
        std::fill(previous_delta_.begin(), previous_delta_.end(), 0.0F);
        std::fill(raw_previous_.begin(), raw_previous_.end(), 0.0F);
        std::fill(raw_older_.begin(), raw_older_.end(), 0.0F);
        std::fill(raw_oldest_.begin(), raw_oldest_.end(), 0.0F);
        for (auto& history : oscillation_history_) history.fill(0.0F);
        std::fill(oscillation_history_sums_.begin(), oscillation_history_sums_.end(), 0.0F);
        history_position_ = 0;
        temperature_ = 0.0F;
        command_ = ContextCommand{};
        tick_ = 0;
    }

private:
    static std::size_t normalise_worker_count(std::size_t requested,
                                               std::size_t nodes) noexcept {
        const std::size_t available = std::max(1U, std::thread::hardware_concurrency());
        return std::max<std::size_t>(1, std::min(nodes, requested == 0 ? available : requested));
    }

    void check_node(std::size_t node) const {
        if (node >= neuron_count()) throw std::out_of_range("neuron index");
    }

    void add_to(std::vector<Scalar>& target, std::size_t neuron,
                const Vector& wave) const {
        const std::size_t offset = neuron * dimension_;
        for (std::size_t component = 0; component < dimension_; ++component) {
            target[offset + component] += wave[component];
        }
    }

    static Scalar signal_sum(const std::vector<Scalar>& signals) noexcept {
        Scalar result = 0.0F;
        for (Scalar signal : signals) result += signal;
        return result;
    }

    void adapt_feedback_and_activation(Scalar) noexcept {
        for (std::size_t node = 0; node < neuron_count(); ++node) {
            Scalar change = 0.0F;
            const std::size_t offset = node * dimension_;
            for (std::size_t component = 0; component < dimension_; ++component) {
                const std::size_t i = offset + component;
                change += std::abs(state_[i] - previous_state_[i]);
                previous_state_[i] = state_[i];
            }
            change /= static_cast<Scalar>(dimension_);
            auto& history = oscillation_history_[node];
            oscillation_history_sums_[node] += change - history[history_position_];
            history[history_position_] = change;
            const Scalar amplitude = oscillation_amplitude(node);
            if (tick_ + 1 < OSCILLATION_HISTORY_LENGTH || amplitude <= 0.0F) continue;
            const Scalar threshold = std::max(parameters_.oscillation_threshold, 0.0F);
            const Scalar transfer = (threshold > 0.0F ?
                std::clamp(1.0F - amplitude / threshold, -1.0F, 1.0F) : -1.0F) *
                parameters_.coefficient_learning_rate;
            auto& activation = activations_[node];
            activation.coefficients[0] -= transfer;
            activation.coefficients[MAX_POLYNOMIAL_DEGREE] += transfer;
            const Scalar micro_transfer = transfer * 0.1F;
            activation.coefficients[1] -= micro_transfer;
            activation.coefficients[2] += micro_transfer;
            activation.coefficients[3] -= micro_transfer;
            activation.coefficients[4] += micro_transfer;
        }
        history_position_ = (history_position_ + 1) % OSCILLATION_HISTORY_LENGTH;
        Scalar controller = 0.0F;
        Scalar reader = 0.0F;
        std::size_t controller_node = 0;
        for (std::size_t node = 0; node < neuron_count(); ++node) {
            const Scalar signal = std::abs(state_[node * dimension_]);
            if (roles_[node] == NodeRole::CONTEXT_CONTROLLER && signal > controller) {
                controller = signal;
                controller_node = node;
            }
            if (roles_[node] == NodeRole::CONTEXT_READER) reader += signal;
        }
        command_.requested_root = controller_node;
        command_.spawn_parent = controller_node;
        command_.spawn_strength = std::clamp(controller, 0.0F, 1.0F);
        command_.graph_shift = std::clamp(controller - reader, -1.0F, 1.0F);
        command_.confidence = std::clamp(controller + reader, 0.0F, 1.0F);
    }

    std::size_t dimension_;
    GlobalParameters parameters_{};
    std::vector<Activation> activations_;
    std::vector<Scalar> derivative_coefficients_;
    std::vector<Scalar> second_derivative_coefficients_;
    std::vector<NodeRole> roles_;
    std::vector<Scalar> context_gains_;
    std::vector<Scalar> state_;
    std::vector<Scalar> state_scratch_ = std::vector<Scalar>(state_.size(), 0.0F);
    std::vector<Scalar> pending_;
    std::vector<Scalar> next_pending_;
    std::vector<Scalar> context_;
    std::vector<Scalar> next_context_;
    std::vector<Scalar> previous_state_;
    std::vector<Scalar> raw_previous_ = std::vector<Scalar>(state_.size(), 0.0F);
    std::vector<Scalar> raw_oldest_ = std::vector<Scalar>(state_.size(), 0.0F);
    std::vector<Scalar> raw_older_ = std::vector<Scalar>(state_.size(), 0.0F);
    std::vector<Scalar> previous_delta_ = std::vector<Scalar>(state_.size(), 0.0F);
    std::vector<std::array<Scalar, OSCILLATION_HISTORY_LENGTH>> oscillation_history_;
    std::vector<Scalar> oscillation_history_sums_;
    std::size_t history_position_ = 0;
    std::vector<std::vector<Edge>> outgoing_;
    std::size_t worker_count_;
    Scalar temperature_ = 0.0F;
    ContextCommand command_{};
    std::uint64_t tick_ = 0;
};

} // namespace ae::mind
