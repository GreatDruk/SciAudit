import json
import shutil
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from src.paper_loader import PaperLoader, bids_by_instance

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "data" / "examples"


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    shutil.copytree(EXAMPLES, root / "data")
    shutil.copytree(ROOT / "schemas", root / "schemas")
    return root


def input_record(**fields: object) -> dict:
    original = json.loads((EXAMPLES / "inputs.jsonl").read_bytes())
    return {**original, "article_path": "data/SYNTH_P01.json", **fields}


def write_inputs(path: Path, *rows: dict) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def test_paper_preserves_content_metadata_and_order() -> None:
    loader = PaperLoader(ROOT)
    paper = loader.load_paper("data/examples/SYNTH_P01.json")
    document = json.loads((EXAMPLES / "SYNTH_P01.json").read_bytes())
    assert paper.paper_id == document["paper_id"]
    assert paper.title == document["title"]
    assert paper.source is not None
    assert paper.source.url == document["source"]["url"]
    assert paper.source.year == document["source"]["year"]
    assert paper.source.authors == tuple(document["source"]["authors"])
    assert [block.bid for block in paper.blocks] == [
        row["bid"] for row in document["blocks"]
    ]
    assert [block.text for block in paper.blocks] == [
        row["text"] for row in document["blocks"]
    ]
    result = paper.get_block("b003")
    assert (result.kind, result.section, result.page, result.label) == (
        "table",
        "Results",
        3,
        "Table 1",
    )
    assert paper.blocks_by_bid["b003"] is result


def test_models_and_lookup_are_read_only() -> None:
    (example,) = PaperLoader(ROOT).load_inputs(EXAMPLES / "inputs.jsonl")
    with pytest.raises(FrozenInstanceError):
        example.claim.text = "Changed"
    with pytest.raises(FrozenInstanceError):
        example.paper.blocks[0].text = "Changed"
    with pytest.raises(TypeError):
        example.paper.blocks_by_bid["missing"] = example.paper.blocks[0]
    with pytest.raises(KeyError, match="missing"):
        example.paper.get_block("missing")


def test_optional_metadata_and_schema_supported_string_pages(project: Path) -> None:
    data = {
        "paper_id": "SYNTH_P01",
        "title": "Example title",
        "source": {"doi": "example-doi", "authors": [], "year": 2026},
        "blocks": [
            {
                "bid": "appendix_b",
                "kind": "text",
                "text": "Example.",
                "page": "A-2",
                "label": "",
            },
            {"bid": "main", "kind": "heading", "text": "Heading"},
        ],
    }
    (project / "data" / "SYNTH_P01.json").write_text(json.dumps(data), encoding="utf-8")
    claim = {
        "text": "An assertion.",
        "claim_type": "example",
        "source_location": "",
        "scope": "Appendix A",
    }
    path = write_inputs(project / "scope.jsonl", input_record(claim=claim))
    (example,) = PaperLoader(project).load_inputs(path)
    assert example.claim.text == claim["text"]
    assert example.claim.claim_type == "example"
    assert example.claim.source_location == ""
    assert example.claim.scope == "Appendix A"
    assert example.paper.source is not None
    assert (
        example.paper.source.url,
        example.paper.source.doi,
        example.paper.source.authors,
    ) == (
        None,
        "example-doi",
        (),
    )
    assert example.paper.get_block("appendix_b").page == "A-2"
    assert example.paper.get_block("appendix_b").label == ""
    assert example.paper.get_block("main").section is None
    assert example.paper.get_block("main").page is None


def test_article_cache_is_based_on_normalized_path(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loader = PaperLoader(project)
    original = loader.schemas.read
    reads = []

    def track_reads(kind: str, path: Path):
        if kind == "paper":
            reads.append(path)
        return original(kind, path)

    monkeypatch.setattr(loader.schemas, "read", track_reads)
    path = write_inputs(
        project / "multiple.jsonl",
        input_record(instance_id="direct"),
        input_record(instance_id="alias", article_path="data/../data/SYNTH_P01.json"),
    )
    first, second = loader.load_inputs(path)
    assert reads == [project / "data" / "SYNTH_P01.json"]
    assert first.paper is second.paper is loader.load_paper(reads[0])
    assert second.claim.article_path == "data/../data/SYNTH_P01.json"


def test_reordered_article_with_same_paper_id_has_separate_cache_entry() -> None:
    loader = PaperLoader(ROOT)
    (original,) = loader.load_inputs(EXAMPLES / "inputs.jsonl")
    reordered, paraphrase = loader.load_inputs(
        EXAMPLES / "robustness_inputs.example.jsonl"
    )
    assert reordered.paper.paper_id == original.paper.paper_id
    assert reordered.paper is not original.paper
    assert reordered.paper.blocks != original.paper.blocks
    assert paraphrase.paper is original.paper
    assert bids_by_instance((original, reordered)) == {
        original.claim.instance_id: original.paper.blocks_by_bid,
        reordered.claim.instance_id: reordered.paper.blocks_by_bid,
    }


def test_path_resolution_uses_project_root(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_inputs(project / "inputs.jsonl", input_record())
    monkeypatch.chdir(project.parent)
    (example,) = PaperLoader(project).load_inputs(path)
    assert example.claim.article_path == "data/SYNTH_P01.json"
    assert example.paper.paper_id == "SYNTH_P01"
