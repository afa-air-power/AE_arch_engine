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
    print(f"native loss: {before:.6f} -> {after:.6f}")


if __name__ == "__main__":
    main()
