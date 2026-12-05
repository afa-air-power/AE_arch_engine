from pathlib import Path

from benchmarks.run_ae_offline import CORPUS, run, validate_manual_qa
from training.evaluate_agents import load_jsonl


def test_corpus_has_ru_en_manual_qa_annotations():
    cases = load_jsonl(CORPUS)
    assert len(cases) == 8
    assert not validate_manual_qa(cases)
    assert {case.expected["qa"]["language"] for case in cases} == {"ru", "en"}
    assert all(case.metadata["qa_scope"] == "manual expected fields only" for case in cases)


def test_real_ae_offline_corpus_checks_engine_invariants():
    report = run(rag_nodes=128)
    assert report.aggregate["errors"] == 0
    assert report.aggregate["passed"] == report.aggregate["total"] == 8
    assert report.aggregate["verification_rate"] == 1.0
    assert all(case.metadata["verification_scope"] == "AE engine output/trace only" for case in report.cases)


def test_custom_corpus_path_is_supported():
    assert Path(CORPUS).name == "ae_offline_corpus.jsonl"
