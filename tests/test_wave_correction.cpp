#include "wave_neural_core.hpp"

#include <cassert>
#include <cmath>
#include <numeric>

using Core = ae::mind::WaveNeuralCore;

static bool near(float a, float b) { return std::abs(a - b) < 1e-6F; }

static void check_correction(float input, float expected_transfer) {
    Core core(2, 1, Core::Activation::tanh_polynomial({0.2F, 0.3F, 0.4F, 0.5F, 0.6F, 0.7F}), 1);
    Core::GlobalParameters params;
    params.coefficient_learning_rate = 0.1F;
    params.oscillation_epsilon = 1.0F;
    core.set_parameters(params);
    const auto before = core.activation(0).coefficients;
    core.inject(0, {input});
    (void)core.step();
    for (std::size_t node = 0; node < core.neuron_count(); ++node) {
        const auto& after = core.activation(node).coefficients;
        assert(near(after[0] - before[0], -expected_transfer));
        assert(near(after[5] - before[5], expected_transfer));
        assert(near(after[1] - before[1], -expected_transfer * 0.1F));
        assert(near(after[2] - before[2], expected_transfer * 0.1F));
        assert(near(after[3] - before[3], -expected_transfer * 0.1F));
        assert(near(after[4] - before[4], expected_transfer * 0.1F));
        assert(near(std::accumulate(before.begin(), before.end(), 0.0F),
                    std::accumulate(after.begin(), after.end(), 0.0F)));
    }
}

int main() {
    check_correction(0.0F, 0.1F);
    check_correction(1.0F, 0.0F);
    check_correction(2.0F, -0.1F);
}
