"""Smoke test for the native C++ trainer binding."""

import ae_mind_pybind as ae


def main():
    model = ae.WaveTrainer(2)
    assert model.context_gain == 1.0
    model.edges = [ae.WaveTrainingEdge(0, 1, 0.6)]
    inputs = [[0.5, 0.1], [0.2, 0.15], [0.1, 0.2]]
    target = [0.2, 0.6]
    assert len(model.predict(inputs)) == 2
    model.activation_kinds = [ae.WaveActivationKind.IDENTITY, ae.WaveActivationKind.TANH_POLYNOMIAL]
    before = model.loss(inputs, target)
    for _ in range(100):
        model.train_step(inputs, target, 0.05, 0.3)
    after = model.loss(inputs, target)
    assert after < before * 0.1, (before, after)
    vector_model = ae.WaveTrainer(2, 3)
    assert vector_model.vector_dimension == 3
    assert len(vector_model.predict([[0.2] * 6])) == 6
    inputs = [[0.2] * 6, [0.1] * 6]
    target = [0.0, 0.1, 0.8, 0.3, -0.5, 0.2]
    mask = [0, 0, 1, 0, 1, 0]
    prediction = vector_model.predict(inputs)
    expected = sum(0.5 * (prediction[i] - target[i]) ** 2 for i in (2, 4))
    assert abs(vector_model.loss_masked(inputs, target, mask) - expected) < 1e-12
    assert vector_model.loss_masked(inputs, target, [1] * 6) == vector_model.loss(inputs, target)
    assert vector_model.loss_masked(inputs, target, [0] * 6) == 0
    for bad in ([1], [0, 0, 0, 0, 0, 0.5]):
        try:
            vector_model.loss_masked(inputs, target, bad)
            assert False, "invalid mask accepted"
        except ValueError:
            pass
    before_masked = vector_model.loss_masked(inputs, target, mask)
    for _ in range(100):
        vector_model.train_masked(inputs, target, mask, 0.05, 0.3)
    assert vector_model.loss_masked(inputs, target, mask) < before_masked * 0.1
    print(f"native loss: {before:.6f} -> {after:.6f}")


if __name__ == "__main__":
    main()
