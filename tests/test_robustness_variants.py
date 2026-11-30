"""Robustness variants: formats, human paraphrases, pairing and approval gates."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from src.approval import (
    ApprovalError,
    VariantApproval,
    original_identities,
    read_approvals,
    read_manifest,
    verify_input,
    verify_paper,
)
from src.paper_loader import PaperLoader
from src.robustness import (
    PARAPHRASE_REVIEW_CRITERIA,
    FormatPaper,
    RobustnessError,
    build_variants,
    check_equivalence,
    format_paper,
    numeric_tokens,
    read_json,
    read_jsonl,
)
from src.run_files import fingerprint
from src.validation import Record, Schemas, read_records

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
SYNTH = ROOT / "data/examples/SYNTH_P01.json"

CLAIM_TEXTS = [
    "Method Z achieves 82.0% accuracy on Dataset A.",
    "Baseline R reaches 79.5% accuracy on Dataset A.",
    "Method Z outperforms Baseline R by 2.5 percentage points.",
    "The evaluation uses a held-out split of Dataset A.",
    "Accuracy is the only metric reported for Method Z.",
    "No experiments on other datasets are included.",
    "Method Z and Baseline R use the same training conditions.",
    "The difference is significant in this synthetic example.",
]
PARAPHRASE_TEXTS = [f"A person restated the finding: {text}" for text in CLAIM_TEXTS]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _make_project(tmp_path: Path, count: int = 8) -> dict:
    root = tmp_path
    papers = root / "papers"
    papers.mkdir(parents=True)
    paper = read_json(SYNTH)
    source = papers / "SYNTH_P01.json"
    source.write_text(json.dumps(paper, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    before = source.read_bytes()
    inputs = []
    for index, text in enumerate(CLAIM_TEXTS[:count]):
        claim = {
            "text": text,
            "claim_type": "numerical_performance",
            "source_location": f"Results, page {index % 4 + 1}",
        }
        if index % 2:
            claim["scope"] = "Dataset A only."
        inputs.append(
            {
                "instance_id": f"c{index + 1:02d}",
                "paper_id": "SYNTH_P01",
                "article_path": "papers/SYNTH_P01.json",
                "claim": claim,
            }
        )
    paraphrases = [
        {
            "source_instance_id": row["instance_id"],
            "paraphrase": PARAPHRASE_TEXTS[index],
        }
        for index, row in enumerate(inputs)
    ]
    _write_jsonl(root / "inputs.jsonl", inputs)
    _write_jsonl(root / "paraphrases.jsonl", paraphrases)
    return {
        "root": root,
        "paper": paper,
        "paper_bytes": before,
        "inputs": inputs,
        "paraphrases": paraphrases,
    }


@pytest.fixture
def project(tmp_path: Path) -> dict:
    return _make_project(tmp_path)


def _run(script: str, *args: str | int | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPTS / script), *map(str, args)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        check=False,
    )


def _run_format(project: dict, seed: int = 0) -> subprocess.CompletedProcess[str]:
    return _run(
        "make_format_variant.py",
        "--root",
        project["root"],
        "--paper",
        "papers/SYNTH_P01.json",
        "--out",
        "papers/SYNTH_P01_format.json",
        "--seed",
        seed,
    )


def _run_build(project: dict, *extra: str) -> subprocess.CompletedProcess[str]:
    return _run(
        "build_robustness_inputs.py",
        "--root",
        project["root"],
        "--inputs",
        "inputs.jsonl",
        "--paraphrases",
        "paraphrases.jsonl",
        "--format-map",
        "SYNTH_P01=papers/SYNTH_P01_format.json",
        "--out-dir",
        "robustness",
        *extra,
    )


def _format_papers(paper: dict, path: str = "papers/SYNTH_P01_format.json") -> dict:
    return {"SYNTH_P01": FormatPaper(path, format_paper(paper))}


def _unit_build(project: dict, *, allowed: bool = True, **overrides) -> tuple[list, list]:
    arguments = {
        "inputs": project["inputs"],
        "paraphrases": project["paraphrases"],
        "format_papers": _format_papers(project["paper"]),
        "original_papers": {"SYNTH_P01": project["paper"]},
        "allow_fewer": allowed,
    }
    arguments.update(overrides)
    return build_variants(**arguments)


def _approval(
    record: Record,
    paper_path: Path,
    *,
    transformation: str,
    author: str = "author",
    reviewer: str = "reviewer",
    paper_sha256: str | None = None,
) -> VariantApproval:
    return VariantApproval(
        record.data["instance_id"],
        transformation,
        author,
        reviewer,
        reviewer,
        fingerprint(record.data),
        paper_sha256 or sha256(paper_path.read_bytes()).hexdigest(),
    )


def _confirmed(manifest: dict[str, dict], checked_by: str = "reviewer") -> dict[str, dict]:
    return {
        variant_id: {
            **row,
            "semantic_equivalence_checked": True,
            "checked_by": checked_by,
        }
        for variant_id, row in manifest.items()
    }


def _approval_row(approval: VariantApproval) -> dict:
    return {
        "variant_instance_id": approval.variant_instance_id,
        "transformation": approval.transformation,
        "author": approval.author,
        "reviewer": approval.reviewer,
        "checked_by": approval.checked_by,
        "input_sha256": approval.input_sha256,
        "paper_sha256": approval.paper_sha256,
    }


def test_eight_claims_get_one_pair_and_agree_with_the_manifest(project: dict) -> None:
    result = _run_format(project)
    assert result.returncode == 0, result.stderr
    (project["root"] / "robustness").mkdir()
    (project["root"] / "robustness/inputs.jsonl").write_bytes(b"")
    (project["root"] / "robustness/manifest.jsonl").write_bytes(b"")
    result = _run_build(project)
    assert result.returncode == 0, result.stderr
    assert PARAPHRASE_REVIEW_CRITERIA == (
        "methods and models",
        "datasets",
        "numbers",
        "metrics",
        "conditions",
        "direction of comparison",
        "quantifiers",
        "scope",
        "strength of claim",
    )

    out = project["root"] / "robustness"
    variant_inputs = read_jsonl(out / "inputs.jsonl")
    manifest = read_jsonl(out / "manifest.jsonl")
    assert len(variant_inputs) == 16
    assert len(manifest) == 16
    assert not (out / "approvals.jsonl").exists()
    assert (project["root"] / "papers/SYNTH_P01.json").read_bytes() == project["paper_bytes"]

    source_by_id = {row["instance_id"]: row for row in project["inputs"]}
    variant_by_id = {row["instance_id"]: row for row in variant_inputs}
    assert len(variant_by_id) == len(variant_inputs)
    assert set(variant_by_id) & set(source_by_id) == set()

    grouped: dict[str, list[dict]] = {}
    for row in manifest:
        assert set(row) == {
            "source_instance_id",
            "variant_instance_id",
            "transformation",
            "semantic_equivalence_checked",
            "checked_by",
        }
        assert row["semantic_equivalence_checked"] is False
        assert row["checked_by"] is None
        grouped.setdefault(row["source_instance_id"], []).append(row)

    assert len(grouped) == 8
    for source_id, rows in grouped.items():
        assert {row["transformation"] for row in rows} == {
            "claim_paraphrase",
            "article_format",
        }
        assert len(rows) == 2
        source = source_by_id[source_id]
        for row in rows:
            variant = variant_by_id[row["variant_instance_id"]]
            assert row["variant_instance_id"].startswith(source_id)
            if row["transformation"] == "claim_paraphrase":
                assert variant["article_path"] == source["article_path"]
                assert variant["claim"]["text"] != source["claim"]["text"]
                assert {
                    key: value for key, value in variant["claim"].items() if key != "text"
                } == {
                    key: value for key, value in source["claim"].items() if key != "text"
                }
                assert {
                    key: value for key, value in variant.items() if key not in {"instance_id", "claim"}
                } == {
                    key: value for key, value in source.items() if key not in {"instance_id", "claim"}
                }
            else:
                assert variant["claim"] == source["claim"]
                assert variant["article_path"] == "papers/SYNTH_P01_format.json"
                assert {
                    key: value for key, value in variant.items() if key not in {"instance_id", "article_path"}
                } == {
                    key: value for key, value in source.items() if key not in {"instance_id", "article_path"}
                }

    loader = PaperLoader(project["root"], Schemas(ROOT / "schemas"))
    examples = loader.load_inputs(out / "inputs.jsonl")
    assert len(examples) == 16
    original = loader.load_paper("papers/SYNTH_P01.json")
    formatted = loader.load_paper("papers/SYNTH_P01_format.json")
    assert [block.bid for block in formatted.blocks] == [block.bid for block in original.blocks]
    assert formatted.blocks_by_bid["b003"].text == original.blocks_by_bid["b003"].text
    assert [block.text for block in formatted.blocks] != [block.text for block in original.blocks]
    for example in examples:
        if example.claim.instance_id.endswith("_format"):
            assert example.paper is formatted
        else:
            assert example.paper is original


def test_format_variant_changes_prose_whitespace_only(project: dict) -> None:
    paper = project["paper"]
    variant = format_paper(paper, seed=0)
    assert check_equivalence(paper, variant) == []
    assert variant["paper_id"] == paper["paper_id"]
    assert variant["title"] == paper["title"]
    assert variant["source"] == paper["source"]
    assert [block["bid"] for block in variant["blocks"]] == [
        block["bid"] for block in paper["blocks"]
    ]
    assert variant["blocks"][2]["text"] == paper["blocks"][2]["text"]
    assert any(
        before["text"] != after["text"]
        for before, after in zip(paper["blocks"], variant["blocks"])
    )
    for before, after in zip(paper["blocks"], variant["blocks"]):
        assert {key: value for key, value in before.items() if key != "text"} == {
            key: value for key, value in after.items() if key != "text"
        }
        if before["kind"] != "table":
            assert "".join(before["text"].split()) == "".join(after["text"].split())
            assert before["text"].split() == after["text"].split()

    formula = {
        "paper_id": "SYNTH_F",
        "title": "Formula fixture",
        "blocks": [
            {
                "bid": "b001",
                "kind": "text",
                "text": "The formula $E = m c^2$ and **bold claim** stay fixed.",
            }
        ],
    }
    changed = format_paper(formula, seed=0)
    text = changed["blocks"][0]["text"]
    assert text != formula["blocks"][0]["text"]
    assert "$E = m c^2$" in text
    assert "**bold claim**" in text
    assert check_equivalence(formula, changed) == []


@pytest.mark.parametrize(
    ("mutation", "expected"),
    [
        (lambda paper: paper["blocks"][3].update(text=paper["blocks"][3]["text"].replace("82.0", "82.1")), "numeric tokens differ"),
        (lambda paper: paper["blocks"][0].update(text=paper["blocks"][0]["text"].replace("Method", "Approach")), "word tokens differ"),
        (lambda paper: paper["blocks"][0].update(text=paper["blocks"][0]["text"].replace("Method", "Method,")), "non-whitespace text differs"),
        (lambda paper: paper["blocks"][0].update(text=paper["blocks"][0]["text"].replace("Method Z", "MethodZ")), "word tokens differ"),
        (lambda paper: paper["blocks"][2].update(text=paper["blocks"][2]["text"].replace(":", "|")), "table text differs"),
        (lambda paper: paper["blocks"].pop(), "bid sequence differs"),
        (lambda paper: paper["blocks"][0].update(page=99), "block metadata differs"),
        (lambda paper: paper["blocks"][0].update(text=paper["blocks"][0]["text"].replace("Dataset", "dataset")), "word tokens differ"),
    ],
)
def test_equivalence_detects_structural_or_text_changes(project: dict, mutation, expected: str) -> None:
    variant = format_paper(project["paper"], seed=0)
    mutation(variant)
    problems = check_equivalence(project["paper"], variant)
    assert any(expected in problem for problem in problems)


def test_build_rejects_unknown_duplicate_incomplete_and_invalid_pairs(project: dict) -> None:
    paper = project["paper"]
    with pytest.raises(RobustnessError, match="unknown source instance"):
        _unit_build(
            project,
            paraphrases=project["paraphrases"]
            + [{"source_instance_id": "ghost", "paraphrase": "Unknown."}],
        )
    with pytest.raises(RobustnessError, match="duplicate source_instance_id"):
        _unit_build(
            project,
            paraphrases=project["paraphrases"] + [project["paraphrases"][0]],
        )
    with pytest.raises(RobustnessError, match="incomplete variant pair"):
        _unit_build(project, format_papers={})
    with pytest.raises(RobustnessError, match="at least 8"):
        _unit_build(project, allowed=False, paraphrases=[])
    with pytest.raises(RobustnessError, match="at least 8"):
        _unit_build(
            {**project, "inputs": project["inputs"][:7], "paraphrases": project["paraphrases"][:7]},
            allowed=False,
        )
    with pytest.raises(RobustnessError, match="duplicate instance_id"):
        _unit_build(project, inputs=project["inputs"] + [project["inputs"][0]])

    colliding = [
        *project["inputs"],
        {**project["inputs"][0], "instance_id": "c01_paraphrase"},
    ]
    with pytest.raises(RobustnessError, match="duplicate variant id"):
        _unit_build(
            project,
            inputs=colliding,
            paraphrases=project["paraphrases"]
            + [{"source_instance_id": "c01_paraphrase", "paraphrase": "Collision."}],
        )

    broken = format_paper(paper)
    broken["blocks"][2]["text"] = broken["blocks"][2]["text"].replace(":", "|")
    with pytest.raises(RobustnessError, match="not equivalent"):
        _unit_build(
            project,
            format_papers={"SYNTH_P01": FormatPaper("papers/broken.json", broken)},
        )
    with pytest.raises(RobustnessError, match="does not change"):
        _unit_build(
            project,
            format_papers={"SYNTH_P01": FormatPaper("papers/same.json", paper)},
        )
    with pytest.raises(RobustnessError, match="does not match"):
        _unit_build(
            project,
            format_papers={
                "SYNTH_P01": FormatPaper("papers/other.json", {**format_paper(paper), "paper_id": "OTHER"})
            },
        )


def test_approval_gate_covers_pending_self_review_and_post_approval_mutation(project: dict) -> None:
    assert _run_format(project).returncode == 0
    assert _run_build(project).returncode == 0
    root = project["root"]
    out = root / "robustness"
    records = {
        record.data["instance_id"]: record
        for record in read_records(out / "inputs.jsonl", jsonl=True)
    }
    manifest = read_manifest(out / "manifest.jsonl")
    originals = original_identities([root / "inputs.jsonl"])
    assert len(manifest) == 16

    paraphrase_id = "c01_paraphrase"
    format_id = "c01_format"
    paraphrase_record = records[paraphrase_id]
    format_record = records[format_id]
    original_path = root / "papers/SYNTH_P01.json"
    format_path = root / "papers/SYNTH_P01_format.json"

    pending = _approval(paraphrase_record, original_path, transformation="claim_paraphrase")
    with pytest.raises(ApprovalError, match="unconfirmed_variant"):
        verify_input(
            paraphrase_record,
            originals=originals,
            manifest=manifest,
            approvals={paraphrase_id: pending},
        )
    confirmed = _confirmed(manifest)
    with pytest.raises(ApprovalError, match="approval_missing"):
        verify_input(
            paraphrase_record,
            originals=originals,
            manifest=confirmed,
            approvals={},
        )

    paraphrase_approval = _approval(
        paraphrase_record, original_path, transformation="claim_paraphrase"
    )
    assert (
        verify_input(
            paraphrase_record,
            originals=originals,
            manifest=confirmed,
            approvals={paraphrase_id: paraphrase_approval},
        )
        == sha256(original_path.read_bytes()).hexdigest()
    )
    verify_paper(original_path, original_path.read_bytes(), paraphrase_approval.paper_sha256)

    format_approval = _approval(format_record, format_path, transformation="article_format")
    assert (
        verify_input(
            format_record,
            originals=originals,
            manifest=confirmed,
            approvals={format_id: format_approval},
        )
        == sha256(format_path.read_bytes()).hexdigest()
    )
    verify_paper(format_path, format_path.read_bytes(), format_approval.paper_sha256)

    self_reviewed = _approval(
        paraphrase_record,
        original_path,
        transformation="claim_paraphrase",
        author="reviewer",
    )
    with pytest.raises(ApprovalError, match="self_review"):
        verify_input(
            paraphrase_record,
            originals=originals,
            manifest=confirmed,
            approvals={paraphrase_id: self_reviewed},
        )
    with pytest.raises(ApprovalError, match="reviewer_mismatch"):
        verify_input(
            paraphrase_record,
            originals=originals,
            manifest=_confirmed(manifest, checked_by="someone_else"),
            approvals={paraphrase_id: paraphrase_approval},
        )
    mismatched = _approval(
        paraphrase_record, original_path, transformation="article_format"
    )
    with pytest.raises(ApprovalError, match="manifest_mismatch"):
        verify_input(
            paraphrase_record,
            originals=originals,
            manifest=confirmed,
            approvals={paraphrase_id: mismatched},
        )
    mutated = Record(
        "inputs.jsonl:1",
        {
            **paraphrase_record.data,
            "claim": {**paraphrase_record.data["claim"], "text": "Post-approval mutation."},
        },
    )
    with pytest.raises(ApprovalError, match="input_digest_mismatch"):
        verify_input(
            mutated,
            originals=originals,
            manifest=confirmed,
            approvals={paraphrase_id: paraphrase_approval},
        )
    with pytest.raises(ApprovalError, match="paper_digest_mismatch"):
        verify_paper(format_path, format_path.read_bytes() + b"\n", format_approval.paper_sha256)

    approvals = {}
    for variant_id, row in manifest.items():
        record = records[variant_id]
        paper = root / record.data["article_path"]
        approvals[variant_id] = _approval(
            record, paper, transformation=row["transformation"]
        )
    approvals_path = root / "approvals.jsonl"
    _write_jsonl(approvals_path, [_approval_row(item) for item in approvals.values()])
    loaded_approvals = read_approvals(approvals_path)
    assert set(loaded_approvals) == set(approvals)

    loader = PaperLoader(root, Schemas(ROOT / "schemas"))
    examples = loader.load_inputs(
        out / "inputs.jsonl",
        split="development",
        roles={"SYNTH_P01": "development"},
        verify=lambda record, claim: verify_input(
            record,
            originals=originals,
            manifest=confirmed,
            approvals=loaded_approvals,
        ),
    )
    assert len(examples) == 16
    assert sum(example.paper.blocks_by_bid["b003"].text == "Table 1. Test accuracy on Dataset A: Method Z = 82.0%; Baseline R = 79.5%." for example in examples) == 16

    changed_inputs = root / "changed_inputs.jsonl"
    rows = read_jsonl(out / "inputs.jsonl")
    rows[0]["claim"]["text"] = "Post-approval mutation."
    _write_jsonl(changed_inputs, rows)
    with pytest.raises(ApprovalError, match="input_digest_mismatch"):
        PaperLoader(root, Schemas(ROOT / "schemas")).load_inputs(
            changed_inputs,
            split="development",
            roles={"SYNTH_P01": "development"},
            verify=lambda record, claim: verify_input(
                record,
                originals=originals,
                manifest=confirmed,
                approvals=loaded_approvals,
            ),
        )


def test_cli_refuses_overwrite_incomplete_runs_and_leaves_source_intact(project: dict) -> None:
    first = _run_format(project)
    assert first.returncode == 0, first.stderr
    assert (project["root"] / "papers/SYNTH_P01.json").read_bytes() == project["paper_bytes"]
    second = _run_format(project)
    assert second.returncode == 1
    assert "output exists" in second.stderr
    assert (project["root"] / "papers/SYNTH_P01.json").read_bytes() == project["paper_bytes"]

    same = _run(
        "make_format_variant.py",
        "--root",
        project["root"],
        "--paper",
        "papers/SYNTH_P01.json",
        "--out",
        "papers/SYNTH_P01.json",
    )
    assert same.returncode == 1
    assert "must not overwrite" in same.stderr
    assert (project["root"] / "papers/SYNTH_P01.json").read_bytes() == project["paper_bytes"]

    built = _run_build(project)
    assert built.returncode == 0, built.stderr
    again = _run_build(project)
    assert again.returncode == 1
    assert "output exists" in again.stderr

    seven = _make_project(project["root"] / "seven", count=7)
    assert _run_format(seven).returncode == 0
    fewer = _run_build(seven)
    assert fewer.returncode == 1
    assert "at least 8" in fewer.stderr
    assert not (seven["root"] / "robustness/inputs.jsonl").exists()


def test_build_cli_rejects_unknown_source_and_incomplete_pairs(project: dict) -> None:
    assert _run_format(project).returncode == 0
    root = project["root"]
    unknown = root / "unknown.jsonl"
    _write_jsonl(
        unknown,
        project["paraphrases"]
        + [{"source_instance_id": "ghost", "paraphrase": "Unknown."}],
    )
    result = _run(
        "build_robustness_inputs.py",
        "--root",
        root,
        "--inputs",
        "inputs.jsonl",
        "--paraphrases",
        "unknown.jsonl",
        "--format-map",
        "SYNTH_P01=papers/SYNTH_P01_format.json",
        "--out-dir",
        "unknown-out",
    )
    assert result.returncode == 1
    assert "unknown source instance" in result.stderr
    assert not (root / "unknown-out/inputs.jsonl").exists()

    partial = root / "partial.jsonl"
    _write_jsonl(partial, project["paraphrases"][:7])
    result = _run(
        "build_robustness_inputs.py",
        "--root",
        root,
        "--inputs",
        "inputs.jsonl",
        "--paraphrases",
        "partial.jsonl",
        "--format-map",
        "SYNTH_P01=papers/SYNTH_P01_format.json",
        "--out-dir",
        "partial-out",
    )
    assert result.returncode == 1
    assert "at least 8" in result.stderr
    assert not (root / "partial-out/inputs.jsonl").exists()


def _single_paper(text: str, *, kind: str = "text") -> dict:
    return {
        "paper_id": "SYNTH_ONE",
        "title": "One block",
        "blocks": [{"bid": "b001", "kind": kind, "text": text}],
    }


def _mutated(paper: dict, text: str) -> dict:
    variant = json.loads(json.dumps(paper))
    variant["blocks"][0]["text"] = text
    return variant


@pytest.mark.parametrize(
    ("before", "after", "kind"),
    [
        ("1-2", "1 -2", "text"),
        ("1\u22122", "1 \u22122", "text"),
        ("1+2", "1 +2", "text"),
        ("2019-2020", "2019 -2020", "text"),
        ("| 5-3 |", "| 5 -3 |", "table"),
        ("`print('a b')`", "`print('a\nb')`", "text"),
        ("`a b`", "`a\u00a0b`", "text"),
        (r"$\text{new york}$", "$\\text{new\nyork}$", "text"),
        ("foo_bar", "foo_ bar", "text"),
        ("alpha beta", "alpha\x0cbeta", "text"),
        ("alpha beta", "alpha\x0bbeta", "text"),
        ("alpha beta", "alpha\u2028beta", "text"),
    ],
)
def test_equivalence_refuses_review_accepted_whitespace_mutations(
    before: str, after: str, kind: str
) -> None:
    paper = _single_paper(before, kind=kind)
    assert check_equivalence(paper, _mutated(paper, after))


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        ("Method Z", "method Z", "word tokens differ"),
        ("A B.", "B A.", "non-whitespace text differs"),
        ("Method Z", "MethodZ", "word tokens differ"),
        ("results\u00ad", "results", "non-whitespace text differs"),
        ("results\u00b9", "results \u00b9", "non-whitespace text differs"),
        ("H\u2082O", "H \u2082O", "non-whitespace text differs"),
        ("82.0", "82. 0", "numeric tokens differ"),
        ("5000", "5 000", "numeric tokens differ"),
        ("| a |", "| b |", "table text differs"),
    ],
)
def test_equivalence_keeps_review_refused_cases_refused(
    before: str, after: str, expected: str
) -> None:
    kind = "table" if before.startswith("|") else "text"
    paper = _single_paper(before, kind=kind)
    problems = check_equivalence(paper, _mutated(paper, after))
    assert any(expected in problem for problem in problems)


def test_generated_format_passes_its_own_check_for_seeds_0_25(project: dict) -> None:
    paper = project["paper"]
    for seed in range(26):
        variant = format_paper(paper, seed=seed)
        assert variant["blocks"][2]["text"] == paper["blocks"][2]["text"]
        assert check_equivalence(paper, variant) == []


def test_generator_never_reflows_protected_spans_across_lines() -> None:
    paper = _single_paper(
        "Code `a b` and math $x\ny$ plus **bold text** stay."
    )
    for seed in range(26):
        text = format_paper(paper, seed=seed)["blocks"][0]["text"]
        assert "`a b`" in text
        assert "$x\ny$" in text
        assert "**bold text**" in text
        assert check_equivalence(paper, _mutated(paper, text)) == []


@pytest.mark.parametrize(
    "text",
    ["`a b`", "$a b$", "**a b**", r"\(a b\)", r"\[a b\]"],
)
def test_format_paper_keeps_only_protected_spans_byte_identical(text: str) -> None:
    paper = _single_paper(text)
    assert format_paper(paper, seed=0)["blocks"][0]["text"] == text


def test_numeric_tokens_treat_unicode_minus_as_a_sign() -> None:
    assert numeric_tokens("changes of \u22125 and \u22120.5 percent") == [
        "\u22125",
        "\u22120.5",
    ]


def test_format_paper_refuses_hyphen_line_break_with_code() -> None:
    with pytest.raises(RobustnessError, match="hyphen_line_break_unsupported"):
        format_paper(_single_paper("A pre-\ntrained model."))


@pytest.mark.parametrize("text", ["\u7eaf\u4e2d\u6587\u6587\u672c\u3002", "\u6df7\u5408 CJK \u6587\u672c\u3002"])
def test_format_paper_refuses_cjk_with_code(text: str) -> None:
    with pytest.raises(RobustnessError, match="cjk_reflow_unsupported"):
        format_paper(_single_paper(text))


def _second_paper(project: dict) -> dict:
    paper = project["paper"]
    return {
        **paper,
        "paper_id": "SYNTH_P02",
        "title": "Second synthetic paper",
        "blocks": [dict(block) for block in paper["blocks"]],
    }


def _second_inputs() -> list[dict]:
    return [
        {
            "instance_id": f"d{index:02d}",
            "paper_id": "SYNTH_P02",
            "article_path": "papers/SYNTH_P02.json",
            "claim": {"text": f"Second paper claim {index}."},
        }
        for index in range(1, 7)
    ]


def test_exactly_eight_claims_from_two_papers_works(project: dict) -> None:
    paper_one = project["paper"]
    paper_two = _second_paper(project)
    inputs_one = [dict(row) for row in project["inputs"][:4]]
    inputs_two = _second_inputs()
    paraphrases = [
        {
            "source_instance_id": row["instance_id"],
            "paraphrase": f"A person restated {row['instance_id']}.",
        }
        for row in inputs_one + inputs_two[:4]
    ]
    format_papers = {
        "SYNTH_P01": FormatPaper(
            "papers/SYNTH_P01_format.json", format_paper(paper_one)
        ),
        "SYNTH_P02": FormatPaper(
            "papers/SYNTH_P02_format.json", format_paper(paper_two)
        ),
    }
    variant_inputs, manifest = build_variants(
        inputs_one + inputs_two,
        paraphrases,
        format_papers,
        {"SYNTH_P01": paper_one, "SYNTH_P02": paper_two},
    )
    selected = {row["instance_id"] for row in inputs_one + inputs_two[:4]}
    assert len(variant_inputs) == 16
    assert len(manifest) == 16
    assert {row["source_instance_id"] for row in manifest} == selected
    assert not any(row["variant_instance_id"].startswith("d05") for row in manifest)
    assert not any(row["variant_instance_id"].startswith("d06") for row in manifest)


def test_unparaphrased_claim_of_mapped_paper_is_skipped_not_validated(
    project: dict,
) -> None:
    paper = project["paper"]
    inputs = [dict(row) for row in project["inputs"]] + _second_inputs()
    format_papers = {
        **_format_papers(paper),
        "SYNTH_P02": FormatPaper("papers/missing.json", {"paper_id": "WRONG"}),
    }
    variant_inputs, manifest = build_variants(
        inputs,
        project["paraphrases"],
        format_papers,
        {"SYNTH_P01": paper},
    )
    assert len(variant_inputs) == 16
    assert len(manifest) == 16
    assert all(not row["variant_instance_id"].startswith("d") for row in manifest)


@pytest.mark.parametrize(
    ("before", "after", "code"),
    [
        ("A pre-\ntrained model.", "A pre-\ntrained  model.", "hyphen_line_break_unsupported"),
        ("\u7eaf\u4e2d\u6587\u6587\u672c\u3002", "\u7eaf\u4e2d\u6587 \u6587\u672c\u3002", "cjk_reflow_unsupported"),
    ],
)
def test_equivalence_refuses_ambiguous_hyphen_and_cjk_with_code(
    before: str, after: str, code: str
) -> None:
    paper = _single_paper(before)
    problems = check_equivalence(paper, _mutated(paper, after))
    assert any(code in problem for problem in problems)
