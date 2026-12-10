import ae_mind_pybind as ae


def test_pipeline_exposes_request_local_lexical_evidence():
    engine = ae.AEEnginePipeline(128, 6)
    text = "НЕ, модель может"
    result = engine.infer_with_control(text, ae.ControlContext(), False)
    evidence = result.semantic_frame.evidence
    assert [x.normalized for x in evidence] == ["not", "model", "possibility"]
    data = text.encode("utf-8")
    assert [data[x.begin:x.end].decode("utf-8") for x in evidence] == ["НЕ", "модель", "может"]
    next_result = engine.infer_with_control("без ИИ", ae.ControlContext(), False)
    assert [x.normalized for x in next_result.semantic_frame.evidence] == ["not", "artificial_intelligence"]
    assert len(evidence) == 3


def test_standalone_parser_matches_pipeline():
    text = "model MUST not"
    direct = ae.parse_semantic_frame(text)
    engine = ae.AEEnginePipeline(128, 6)
    result = engine.infer_with_control(text, ae.ControlContext(), False)
    assert [(x.normalized, x.begin, x.end) for x in direct.evidence] == [
        (x.normalized, x.begin, x.end) for x in result.semantic_frame.evidence
    ]
