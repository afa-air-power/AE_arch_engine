#include "wave_neural_core.hpp"

#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>

using Core = ae::mind::WaveNeuralCore;

static bool rejects(const Core& core, const Core::ParameterSnapshot& snapshot) {
    try {
        core.validate_parameters(snapshot);
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

int main() {
    Core source(3, 2, Core::Activation::identity());
    source.set_activation(0, Core::Activation::relu());
    source.set_activation(1, Core::Activation::sigmoid());
    source.add_edge(0, 1, 0.25F, false);
    source.add_edge(0, 2, -0.5F, true);
    source.add_edge(2, 1, 0.75F, false);

    Core destination(3, 2, Core::Activation::tanh());
    destination.add_edge(0, 1, -0.1F, false);
    destination.add_edge(0, 2, 0.2F, true);
    destination.add_edge(2, 1, -0.3F, false);

    const auto imported = source.snapshot_parameters();
    destination.validate_parameters(imported);
    destination.apply_parameters(imported);
    assert(destination.activation(0).kind == Core::Activation::Kind::RELU);
    assert(destination.activation(1).kind == Core::Activation::Kind::SIGMOID);
    assert(destination.outgoing_edges(0)[0].weight == 0.25F);
    assert(destination.outgoing_edges(0)[1].weight == -0.5F);
    assert(destination.outgoing_edges(0)[1].feedback);
    assert(destination.outgoing_edges(2)[0].weight == 0.75F);

    auto invalid = imported;
    invalid.activations[0].coefficients[0] = std::numeric_limits<float>::quiet_NaN();
    assert(rejects(destination, invalid));
    assert(destination.activation(0).kind == Core::Activation::Kind::RELU);
    assert(destination.outgoing_edges(0)[0].weight == 0.25F);

    invalid = imported;
    invalid.outgoing[0][0].weight = std::numeric_limits<float>::infinity();
    assert(rejects(destination, invalid));

    invalid = imported;
    invalid.outgoing[0].pop_back();
    assert(rejects(destination, invalid));

    invalid = imported;
    invalid.outgoing[0][0].destination = 2;
    assert(rejects(destination, invalid));

    invalid = imported;
    invalid.outgoing[0][0].feedback = true;
    assert(rejects(destination, invalid));

    invalid = imported;
    invalid.vector_dimension = 1;
    assert(rejects(destination, invalid));

    invalid = imported;
    invalid.activations.pop_back();
    assert(rejects(destination, invalid));

    bool threw = false;
    try {
        destination.apply_parameters(invalid);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
    assert(destination.outgoing_edges(0)[0].weight == 0.25F);
}
