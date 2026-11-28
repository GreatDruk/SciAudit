import json
from collections import Counter
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from src.prep.sources import PAPERS, Paper, cached_source, sha256, validate_pdf

ROOT = Path(__file__).resolve().parents[1]
TABLES = {
    "particle_transformer": ((7, 7, 8, 8, 9, 9), 57),
    "math_perturb": ((5, 14, 14, 15, 16, 17, 18, 19), 133),
    "melon": ((8, 8, 8, 8, 20), 36),
    "d_gara": ((6, 6, 7, 10), 20),
}


@pytest.mark.integration
@pytest.mark.parametrize("paper", PAPERS, ids=lambda paper: paper.paper_id)
def test_pinned_article_outputs(paper: Paper) -> None:
    cache_root = ROOT / "data" / "raw"
    filename = ROOT / "data" / "papers" / f"{paper.paper_id}.json"
    if (
        not (cache_root / paper.revision / "checksums.json").exists()
        or not filename.exists()
    ):
        pytest.skip(
            "Run prepare_papers.py download and build for the real-paper integration checks"
        )
    source = cached_source(cache_root, paper)
    validate_pdf(
        (source.path / "paper.pdf").read_bytes(), paper, title=source.metadata["title"]
    )
    raw = filename.read_bytes()
    corpus = json.loads(raw)
    schema = json.loads((ROOT / "schemas" / "paper.schema.json").read_bytes())
    Draft202012Validator(schema).validate(corpus)
    report_path = ROOT / "logs" / "prep" / f"{paper.paper_id}_report.json"
    report = json.loads(report_path.read_bytes())
    assert report["source_sha256"] == source.hashes
    assert report["output_sha256"] == sha256(raw)
    assert corpus["paper_id"] == paper.paper_id
    blocks = corpus["blocks"]
    assert [b["bid"] for b in blocks] == [
        f"b{i:03d}" for i in range(1, len(blocks) + 1)
    ]
    assert all(1 <= block["page"] <= report["pdf_pages"] for block in blocks)
    captions = {b["label"]: b["page"] for b in blocks if b["kind"] == "caption"}
    rows = [b for b in blocks if b["kind"] == "table"]
    named_tables = {b["label"] for b in rows if b["label"].startswith("Table ")}
    expected_pages, expected_rows = TABLES[paper.paper_id]
    assert len(named_tables) == len(expected_pages) and len(rows) == expected_rows
    assert [captions[f"Table {i}"] for i in range(1, len(named_tables) + 1)] == list(
        expected_pages
    )
    assert all(b["page"] == captions[b["label"]] for b in rows)
    assert all(
        item["numeric_tokens"] == item["ordered_matches"]
        for item in report["table_numeric_checks"].values()
    )
    assert not [
        issue
        for issue in report["numbers_unmatched_on_page"]
        if issue["label"] in named_tables
    ]
    assert any(b["kind"] == "heading" for b in blocks)


def test_all_claims_use_the_unmodified_teacher_schema() -> None:
    source = ROOT / "data" / "submission" / "inputs.jsonl"
    schema = json.loads((ROOT / "schemas" / "claim_input.schema.json").read_bytes())
    validator = Draft202012Validator(schema)
    claims = [
        json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()
    ]
    assert len({claim["instance_id"] for claim in claims}) == len(claims) == 24
    assert Counter(claim["paper_id"] for claim in claims) == {
        p.paper_id: 6 for p in PAPERS
    }
    for row in claims:
        validator.validate(row)
        assert row["article_path"] == f"data/papers/{row['paper_id']}.json"
        assert row["claim"]["source_location"]
