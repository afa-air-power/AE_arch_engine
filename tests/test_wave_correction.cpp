#include "wave_neural_core.hpp"

#include <cassert>
#include <cmath>
#include <numeric>

using Core = ae::mind::WaveNeuralCore;

static void check(float input, float threshold, float expected) {
    Core core(2, 1, Core::Activation::identity(), 1);
    Core::GlobalParameters params;
    params.coefficient_learning_rate = 0.1F;
    params.oscillation_threshold = threshold;
    core.set_parameters(params);
    const auto before = core.activation(0).coefficients;
    for (std::size_t tick = 0; tick < Core::OSCILLATION_HISTORY_LENGTH; ++tick) {
        core.inject(0, {tick % 2 == 0 ? input : -input});
        (void)core.step();
        if (tick + 1 < Core::OSCILLATION_HISTORY_LENGTH)
            assert(core.activation(0).coefficients == before);
    }
    const auto after = core.activation(0).coefficients;
    assert(core.activation(1).coefficients == before);
    assert(std::abs(after[0] - before[0] + expected) < 1e-6F);
    assert(std::abs(after[5] - before[5] - expected) < 1e-6F);
    assert(std::abs(std::accumulate(before.begin(), before.end(), 0.0F) -
                    std::accumulate(after.begin(), after.end(), 0.0F)) < 1e-6F);
}

int main() {
    constexpr float factor = 253.0F / 127.0F;
    check(0.0F, 1.0F, 0.0F);
    check(0.25F / factor, 1.0F, 0.075F);
    check(1.0F / factor, 1.0F, 0.0F);
    check(1.5F / factor, 1.0F, -0.05F);
    check(3.0F / factor, 1.0F, -0.1F);
    check(0.25F, 0.0F, -0.1F);
}
