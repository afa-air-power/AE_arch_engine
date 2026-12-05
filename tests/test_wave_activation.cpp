#include "wave_neural_core.hpp"

#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>

using Core = ae::mind::WaveNeuralCore;
using Activation = Core::Activation;

static bool near(float a, float b) { return std::abs(a - b) < 1e-6F; }

int main() {
    const auto identity = Activation::identity();
    const auto relu = Activation::relu();
    const auto sigmoid = Activation::sigmoid();
    const auto bounded = Activation::bounded();
    const auto soft_sign = Activation::soft_sign();
    const float inf = std::numeric_limits<float>::infinity();
    assert(identity(-2.0F) == -2.0F && identity(2.0F) == 2.0F);
    assert(relu(-2.0F) == 0.0F && relu(2.0F) == 2.0F);
    assert(near(sigmoid(0.0F), 0.5F));
    assert(near(sigmoid(2.0F), 1.0F / (1.0F + std::exp(-2.0F))));
    assert(near(sigmoid(-2.0F), 1.0F - sigmoid(2.0F)));
    assert(sigmoid(inf) == 1.0F && sigmoid(-inf) == 0.0F);
    assert(bounded(-2.0F) == -1.0F && bounded(2.0F) == 1.0F);
    assert(bounded(0.25F) == 0.25F);
    assert(near(soft_sign(-2.0F), -2.0F / 3.0F));
    assert(soft_sign(inf) == 1.0F && soft_sign(-inf) == -1.0F);

    Activation legacy{};
    legacy.coefficients = {0.25F, 1.0F, -0.5F, 0.0F, 0.0F, 0.1F};
    const auto polynomial = Activation::tanh_polynomial(legacy.coefficients);
    for (float x : {-3.0F, -0.5F, 0.0F, 0.5F, 3.0F}) {
        const float t = std::tanh(x);
        assert(near(legacy(x), 0.25F + t - 0.5F * t * t + 0.1F * t * t * t * t * t));
        assert(near(polynomial(x), legacy(x)));
        assert(near(Activation::tanh()(x), t));
    }

    Core core(4, 2, identity, 2);
    Core::GlobalParameters params;
    params.coefficient_learning_rate = 0.0F;
    core.set_parameters(params);
    core.set_activation(1, relu);
    core.set_activation(2, sigmoid);
    core.set_activation(3, legacy);
    for (std::size_t node = 0; node < 4; ++node) core.inject(node, {-1.0F, 2.0F});
    assert(core.step() == 4);
    assert(core.value(0)[0] == -1.0F && core.value(0)[1] == 2.0F);
    assert(core.value(1)[0] == 0.0F && core.value(1)[1] == 2.0F);
    assert(near(core.value(2)[0], sigmoid(-1.0F)));
    assert(near(core.value(3)[1], legacy(2.0F)));
    bool threw = false;
    try { core.set_activation(4, identity); } catch (const std::out_of_range&) { threw = true; }
    assert(threw);

    params.coefficient_learning_rate = 0.1F;
    core.set_parameters(params);
    const auto before = core.activation(3).coefficients;
    (void)core.step();
    assert(core.activation(0).coefficients == identity.coefficients);
    assert(core.activation(3).coefficients != before);
    core.reset();
    assert(core.activation(1).kind == Activation::Kind::RELU);
}
