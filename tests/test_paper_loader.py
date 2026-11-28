import json
import os
import shutil
import subprocess
from collections import Counter
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from src.paper_loader import PaperLoader, bids_by_instance
from src.validation import DataValidationError, Record, validate_references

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


@pytest.mark.parametrize("absolute", [False, True])
def test_article_path_cannot_escape_project(project: Path, absolute: bool) -> None:
    outside = project.parent / "outside.json"
    shutil.copyfile(EXAMPLES / "SYNTH_P01.json", outside)
    article_path = str(outside) if absolute else "../outside.json"
    path = write_inputs(
        project / "escape.jsonl", input_record(article_path=article_path)
    )
    with pytest.raises(
        DataValidationError, match=r"escape\.jsonl:1: article_path .* is outside"
    ):
        PaperLoader(project).load_inputs(path)


def test_article_symlink_cannot_escape_project(project: Path) -> None:
    outside = project.parent / "outside"
    outside.mkdir()
    shutil.copyfile(EXAMPLES / "SYNTH_P01.json", outside / "paper.json")
    link = project / "linked"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        if os.name != "nt":
            pytest.skip(f"Creating symlinks is unavailable: {exc}")
        # NTFS directory junctions are available without symlink privileges.
        junction = subprocess.run(
            ["cmd.exe", "/c", "mklink", "/J", str(link), str(outside)],
            capture_output=True,
        )
        if junction.returncode:
            pytest.skip("Creating symlinks and junctions is unavailable")
    with pytest.raises(DataValidationError, match="is outside"):
        PaperLoader(project).load_paper("linked/paper.json")


@pytest.mark.skipif(os.name != "nt", reason="Windows path syntax")
@pytest.mark.parametrize(
    "article_path", [r"C:paper.json", r"\paper.json", "data/NUL.json", "data/a:extra"]
)
def test_ambiguous_and_reserved_windows_paths(project: Path, article_path: str) -> None:
    with pytest.raises(DataValidationError, match="invalid article_path"):
        PaperLoader(project).load_paper(article_path)


def test_missing_article_can_be_loaded_after_a_failed_attempt(project: Path) -> None:
    loader = PaperLoader(project)
    missing = project / "missing.json"
    inputs = write_inputs(
        project / "inputs.jsonl", input_record(article_path="missing.json")
    )
    with pytest.raises(
        DataValidationError, match=r"inputs\.jsonl:1: .*missing\.json: cannot read"
    ):
        loader.load_inputs(inputs)
    shutil.copyfile(EXAMPLES / "SYNTH_P01.json", missing)
    assert loader.load_inputs(inputs)[0].paper.paper_id == "SYNTH_P01"


def test_damaged_paper_preserves_both_file_locations(project: Path) -> None:
    (project / "data" / "SYNTH_P01.json").write_text("{\n  !\n}\n", encoding="utf-8")
    inputs = write_inputs(project / "inputs.jsonl", input_record())
    with pytest.raises(
        DataValidationError,
        match=r"inputs\.jsonl:1: .*SYNTH_P01\.json:2:3: invalid JSON",
    ):
        PaperLoader(project).load_inputs(inputs)


def test_repeated_bid_is_rejected_with_the_second_block_location(project: Path) -> None:
    paper = project / "data" / "SYNTH_P01.json"
    data = json.loads(paper.read_bytes())
    data["blocks"][1]["bid"] = data["blocks"][0]["bid"]
    paper.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(
        DataValidationError, match=r"blocks\[1\]\.bid: duplicate bid 'b001'"
    ):
        PaperLoader(project).load_paper("data/SYNTH_P01.json")


def test_duplicate_input_instance_and_paper_id_mismatch(project: Path) -> None:
    path = project / "inputs.jsonl"
    loader = PaperLoader(project)
    write_inputs(path, input_record(), input_record())
    with pytest.raises(
        DataValidationError, match=r"inputs\.jsonl:2: duplicate instance_id"
    ):
        loader.load_inputs(path)
    write_inputs(path, input_record(paper_id="OTHER"))
    with pytest.raises(
        DataValidationError, match=r"inputs\.jsonl:1: paper_id 'OTHER'.*'SYNTH_P01'"
    ):
        loader.load_inputs(path)


def test_evidence_uses_each_instances_path_even_for_the_same_paper_id(
    project: Path,
) -> None:
    variant = project / "data" / "variant.json"
    data = json.loads((project / "data" / "SYNTH_P01.json").read_bytes())
    data["blocks"] = [data["blocks"][0], {**data["blocks"][2], "bid": "variant-result"}]
    variant.write_text(json.dumps(data), encoding="utf-8")
    path = write_inputs(
        project / "instances.jsonl",
        input_record(instance_id="base"),
        input_record(instance_id="variant", article_path="data/variant.json"),
    )
    allowed = bids_by_instance(PaperLoader(project).load_inputs(path))
    for instance in ("base", "variant"):
        validate_references(
            "prediction",
            [
                Record(
                    "result:1",
                    {
                        "instance_id": instance,
                        "verdict": "warranted",
                        "predicted_eids": ["b001"],
                    },
                )
            ],
            allowed,
        )
    with pytest.raises(
        DataValidationError, match=r"unknown bid\(s\) for 'variant': b003"
    ):
        validate_references(
            "prediction",
            [
                Record(
                    "result:2",
                    {
                        "instance_id": "variant",
                        "verdict": "warranted",
                        "predicted_eids": ["b003"],
                    },
                )
            ],
            allowed,
        )


@pytest.mark.integration
def test_loader_reads_all_frozen_papers_and_submission_claims() -> None:
    expected = {"particle_transformer", "math_perturb", "melon", "d_gara"}
    if not all(
        (ROOT / "data" / "papers" / f"{paper_id}.json").is_file()
        for paper_id in expected
    ):
        pytest.skip("Build the pinned paper JSONs before the real-corpus loader check")
    examples = PaperLoader(ROOT).load_inputs(
        ROOT / "data" / "submission" / "inputs.jsonl"
    )
    assert Counter(example.claim.paper_id for example in examples) == dict.fromkeys(
        expected, 6
    )
    assert (
        len({example.claim.instance_id for example in examples}) == len(examples) == 24
    )
    assert len({id(example.paper) for example in examples}) == 4
    assert (
        sum(len(paper.blocks) for paper in {example.paper for example in examples})
        == 679
    )
