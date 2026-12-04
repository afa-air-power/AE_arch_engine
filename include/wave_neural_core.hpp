#pragma once

#include <cstddef>
#include <cstdint>
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ae::mind {

// Discrete wave propagation over a layered graph. Forward edges form the DAG;
// feedback edges are delayed and therefore affect the following tick.
class WaveNeuralCore {
public:
    using Scalar = float;
    using Vector = std::vector<Scalar>;
    static constexpr std::size_t MAX_POLYNOMIAL_DEGREE = 5;

    // f(x) = c0 + c1*tanh(x) + c2*tanh(x)^2 + ... + c5*tanh(x)^5.
    // Coefficients are per component, so the nonlinearity can be changed
    // without changing graph topology or propagation code.
    struct Activation {
        std::array<Scalar, MAX_POLYNOMIAL_DEGREE + 1> coefficients{};

        [[nodiscard]] Scalar operator()(Scalar x) const noexcept {
            const Scalar t = std::tanh(x);
            Scalar result = 0.0F;
            Scalar power = 1.0F;
            for (Scalar coefficient : coefficients) {
                result += coefficient * power;
                power *= t;
            }
            return result;
        }

        static Activation tanh() noexcept {
            Activation activation;
            activation.coefficients[1] = 1.0F;
            return activation;
        }
    };

    struct Edge {
        std::uint32_t destination = 0;
        Scalar weight = 0.0F;
        bool feedback = false;
    };

    WaveNeuralCore(std::size_t neuron_count, std::size_t vector_dimension,
                   Activation activation = Activation::tanh())
        : dimension_(vector_dimension), activation_(activation),
          state_(neuron_count * vector_dimension, 0.0F),
          pending_(state_.size(), 0.0F), next_pending_(state_.size(), 0.0F),
          outgoing_(neuron_count) {
        if (neuron_count == 0 || vector_dimension == 0) {
            throw std::invalid_argument("WaveNeuralCore requires non-zero sizes");
        }
    }

    [[nodiscard]] std::size_t neuron_count() const noexcept {
        return outgoing_.size();
    }

    [[nodiscard]] std::size_t vector_dimension() const noexcept {
        return dimension_;
    }

    void set_activation(Activation activation) noexcept {
        activation_ = activation;
    }

    [[nodiscard]] const Activation& activation() const noexcept {
        return activation_;
    }

    void add_edge(std::size_t source, std::size_t destination, Scalar weight,
                  bool feedback = false) {
        check_node(source);
        check_node(destination);
        outgoing_[source].push_back(
            Edge{static_cast<std::uint32_t>(destination), weight, feedback});
    }

    // Adds an external wave to the input buffer. It is consumed on the next tick.
    void inject(std::size_t neuron, const Vector& wave) {
        check_node(neuron);
        if (wave.size() != dimension_) {
            throw std::invalid_argument("wave dimension does not match core");
        }
        add_to(pending_, neuron, wave, 1.0F);
    }

    // Applies the accumulated front, then emits weighted fronts to the next tick.
    // All edges are synchronous: feedback can never modify a neuron in the same
    // tick in which it was produced.
    [[nodiscard]] std::size_t step() {
        std::fill(next_pending_.begin(), next_pending_.end(), 0.0F);
        std::size_t active = 0;
        for (std::size_t source = 0; source < neuron_count(); ++source) {
            const std::size_t offset = source * dimension_;
            bool changed = false;
            for (std::size_t component = 0; component < dimension_; ++component) {
                const Scalar delta = pending_[offset + component];
                state_[offset + component] =
                    activation_(state_[offset + component] + delta);
                changed = changed || delta != 0.0F;
            }
            if (!changed) continue;
            ++active;
            for (const Edge& edge : outgoing_[source]) {
                const std::size_t destination_offset =
                    static_cast<std::size_t>(edge.destination) * dimension_;
                for (std::size_t component = 0; component < dimension_; ++component) {
                    next_pending_[destination_offset + component] +=
                        state_[offset + component] * edge.weight;
                }
            }
        }
        pending_.swap(next_pending_);
        ++tick_;
        return active;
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

    [[nodiscard]] std::uint64_t tick() const noexcept { return tick_; }

    void reset() noexcept {
        std::fill(state_.begin(), state_.end(), 0.0F);
        std::fill(pending_.begin(), pending_.end(), 0.0F);
        std::fill(next_pending_.begin(), next_pending_.end(), 0.0F);
        tick_ = 0;
    }

private:
    void check_node(std::size_t node) const {
        if (node >= neuron_count()) throw std::out_of_range("neuron index");
    }

    void add_to(std::vector<Scalar>& target, std::size_t neuron,
                const Vector& wave, Scalar scale) const {
        const std::size_t offset = neuron * dimension_;
        for (std::size_t component = 0; component < dimension_; ++component) {
            target[offset + component] += wave[component] * scale;
        }
    }

    void add_scaled(std::vector<Scalar>& target, std::size_t destination,
                    const std::vector<Scalar>& source, std::size_t source_offset,
                    Scalar scale) const {
        const std::size_t destination_offset = destination * dimension_;
        for (std::size_t component = 0; component < dimension_; ++component) {
            target[destination_offset + component] +=
                source[source_offset + component] * scale;
        }
    }

    std::size_t dimension_;
    Activation activation_;
    std::vector<Scalar> state_;
    std::vector<Scalar> pending_;
    std::vector<Scalar> next_pending_;
    std::vector<std::vector<Edge>> outgoing_;
    std::uint64_t tick_ = 0;
};

} // namespace ae::mind
