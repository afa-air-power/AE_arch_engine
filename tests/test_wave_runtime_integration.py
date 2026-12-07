import pytest

ae = pytest.importorskip("ae_mind_pybind")
from training.wave_runtime import create_training_checkpoint, load_into_pipeline
from training.native_wave_checkpoint import load_checkpoint, save_checkpoint


def test_runtime_checkpoint_and_transactional_rejection(tmp_path):
    pipeline = ae.AEEnginePipeline(128, 6)
    checkpoint = tmp_path / "wave.json"
    create_training_checkpoint(pipeline, checkpoint)
    model = load_checkpoint(checkpoint)
    model.temperature_gain = 0.0
    save_checkpoint(model, checkpoint)
    load_into_pipeline(pipeline, checkpoint)
    assert pipeline.has_wave_trainer()
    assert pipeline.infer_with_control("граф знаний", ae.ControlContext(), False).wave_temperature == 0.0
    incompatible = ae.WaveTrainer(2)
    with pytest.raises((ValueError, RuntimeError)):
        pipeline.apply_wave_trainer(incompatible)
    assert pipeline.has_wave_trainer()
    assert pipeline.infer_with_control("граф знаний", ae.ControlContext(), False).wave_temperature == 0.0
    pipeline.clear_wave_trainer()
    assert not pipeline.has_wave_trainer()
    result = pipeline.infer_with_control("граф знаний", ae.ControlContext(), False)
    assert result.wave_temperature != 0.0
    assert result.wave_trace.enabled
    assert len(result.wave_trace.ticks) == 3
    assert result.wave_trace.node_count == 64
    assert result.wave_trace.ticks[0].edges
    assert result.wave_trace.context_command.requested_root >= 0
