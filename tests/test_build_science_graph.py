import json

import pytest

from tools.build_science_graph import build, license_allowed, split_for


def doc(id, **changes):
    value = {"id": id, "title": "Title", "abstract": "Abstract", "topics": ["Physics"],
             "references": [], "source": "example", "license": "CC-BY-4.0"}
    value.update(changes)
    return value


def write_input(path, docs):
    path.write_text("".join(json.dumps(item) + "\n" for item in docs), encoding="utf-8")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_graph_endpoints_provenance_and_reproducibility(tmp_path):
    source = tmp_path / "input.jsonl"
    docs = [doc("a", references=["b", "missing", "excluded"]), doc("b", topics=["Physics", "Math"]),
            doc("excluded", license="unknown")]
    write_input(source, docs)
    build(source, tmp_path / "one", include_abstract=True, seed="seed")
    write_input(source, list(reversed(docs)))
    build(source, tmp_path / "two", include_abstract=True, seed="seed")
    for name in ("nodes.jsonl", "edges.jsonl", "samples.jsonl"):
        assert (tmp_path / "one" / name).read_bytes() == (tmp_path / "two" / name).read_bytes()
    nodes = read_jsonl(tmp_path / "one" / "nodes.jsonl")
    edges = read_jsonl(tmp_path / "one" / "edges.jsonl")
    samples = read_jsonl(tmp_path / "one" / "samples.jsonl")
    ids = {node["id"] for node in nodes}
    assert all(edge["source"] in ids and edge["target"] in ids for edge in edges)
    assert len([edge for edge in edges if edge["type"] == "cites"]) == 1
    assert len([node for node in nodes if node["type"] == "section"]) == 2
    assert all(sample["label_kind"] == "weak_topic" and sample["provenance"]["field"] == "topics" for sample in samples)
    assert all(sample["split"] == "train" for sample in samples)
    assert all(sample["document_split"] == split_for(sample["document_id"], "seed") == "train" for sample in samples)
    assert all("root" not in sample and "route" not in sample for sample in samples)


def test_duplicates_and_validation(tmp_path):
    source = tmp_path / "input"
    write_input(source, [doc("x"), doc("x")])
    assert build(source, tmp_path / "out")["documents"] == 1
    write_input(source, [doc("x"), doc("x", title="different", license="unknown")])
    with pytest.raises(ValueError, match="conflicting duplicate"):
        build(source, tmp_path / "out")
    for invalid in ({"id": "x"}, doc("x", topics="wrong"), doc("", references=[])):
        write_input(source, [invalid])
        with pytest.raises(ValueError, match="line 1"):
            build(source, tmp_path / "out")
    source.write_text("not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        build(source, tmp_path / "out")


def test_license_policy_and_split(tmp_path):
    assert license_allowed("cc-by-4.0")
    assert not license_allowed("unknown")
    assert not license_allowed("cc-by-nc-4.0", allow_unknown=True)
    assert license_allowed("cc-by-nc-4.0", allow_noncommercial=True)
    assert license_allowed("unknown", allow_unknown=True)
    assert split_for("abc", "seed") == split_for("abc", "seed")
    assert {split_for(str(i)) for i in range(1000)} == {"train", "val", "test"}
    source = tmp_path / "input"
    write_input(source, [doc("open"), doc("nc", license="CC-BY-NC-4.0"), doc("unknown", license="unknown")])
    assert build(source, tmp_path / "default")["documents"] == 1
    assert build(source, tmp_path / "nc", allow_noncommercial=True)["documents"] == 2
    assert build(source, tmp_path / "unknown", allow_unknown=True)["documents"] == 2
    assert build(source, tmp_path / "all", allow_unknown=True, allow_noncommercial=True)["documents"] == 3
    assert not any(n["type"] == "section" for n in read_jsonl(tmp_path / "all" / "nodes.jsonl"))


def test_limits_and_input_output_collision(tmp_path):
    source = tmp_path / "nodes.jsonl"
    write_input(source, [doc("a"), doc("b")])
    with pytest.raises(ValueError, match="max_documents"):
        build(source, tmp_path / "other", max_documents=1)
    with pytest.raises(ValueError, match="input must not"):
        build(source, tmp_path)
