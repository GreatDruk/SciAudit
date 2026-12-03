"""Robustness report: pairing, byte verification and hand-computed metrics."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from run import METHODS
from src.approval import (
    VariantApproval,
    original_identities,
    read_manifest,
    verify_input,
)
from src.evaluation import score_predictions
from src.paper_loader import PaperLoader
from src.robustness import (
    FormatPaper,
    build_variants,
    format_paper,
    read_json,
    write_json,
)
from src.robustness_report import (
    ReportError,
    RunOutcomes,
    build_robustness_report,
    jaccard,
    read_run,
    trust_root_digests,
)
from src.run_config import Config, build_provenance
from src.run_files import final_fingerprint, fingerprint, json_text, publication_record
from src.routing import PAPER_SOURCES, load_paper_roles
from src.validation import DataValidationError, Record, Schemas, read_records

ROOT = Path(__file__).resolve().parents[1]
SYNTH = ROOT / "data/examples/SYNTH_P01.json"
SCHEMAS = Schemas(ROOT / "schemas")
ALGORITHM = "a" * 64
GOLD_SHA256 = "0" * 64

CLAIM_TEXTS = [
    "Method Z achieves 82.0% accuracy on Dataset A.",
    "Baseline R reaches 79.5% accuracy on Dataset A.",
]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _pred(instance_id: str, verdict: str, *eids: str) -> Record:
    return Record(
        f"pred:{instance_id}",
        {
            "instance_id": instance_id,
            "verdict": verdict,
            "confidence": 0.9,
            "predicted_eids": list(eids),
            "issue_tags": [],
            "rationale_short": "Fixture rationale.",
        },
    )


def _gold(instance_id: str, verdict: str, *eids: str) -> Record:
    return Record(
        f"gold:{instance_id}",
        {
            "instance_id": instance_id,
            "method": "final",
            "verdict": verdict,
            "supporting_eids": list(eids),
            "rationale": "Fixture rationale.",
            "annotator_id": "student_01",
            "reviewer_id": "student_02",
            "changes_from_raw": [],
            "review_status": "agreed",
            "human_minutes": 3.0,
        },
    )


def _outcomes(
    label: str,
    predictions: dict[str, Record],
    bids: dict[str, set[str]],
    *,
    failures: dict[str, str] | None = None,
    inputs_digest: str = "0" * 64,
    seed: int | None = 1,
    split: str = "development",
    method: str = "agent",
    algorithm: str = ALGORITHM,
) -> RunOutcomes:
    return RunOutcomes(
        label,
        {
            "method": method,
            "algorithm_fingerprint": algorithm,
            "run_fingerprint": f"run-{label}",
            "identity": {"inputs_sha256": inputs_digest, "seed": seed, "split": split},
        },
        predictions,
        failures or {},
        bids,
    )


def _pair(source: str, transformation: str = "claim_paraphrase") -> dict:
    suffix = "_paraphrase" if transformation == "claim_paraphrase" else "_format"
    return {
        "source_instance_id": source,
        "variant_instance_id": source + suffix,
        "transformation": transformation,
        "semantic_equivalence_checked": True,
        "checked_by": "student_02",
    }


def _manifest(*rows: dict) -> dict[str, dict]:
    return {row["variant_instance_id"]: row for row in rows}


def _bids(*ids: str) -> dict[str, set[str]]:
    """Hand fixtures: one shared evidence universe for the given input IDs."""
    return {key: {"b1", "b2", "b3"} for key in ids}


# ---------------------------------------------------------------------------
# Metrics on hand-computed fixtures
# ---------------------------------------------------------------------------


def test_metrics_on_hand_computed_fixture() -> None:
    # s1: matched pair, same verdict, changed evidence, correct both sides.
    # s2: original prediction, variant technical failure, Gold present.
    # s3: matched check impossible (variant missing), Gold missing.
    original = _outcomes(
        "orig-1",
        {
            "s1": _pred("s1", "warranted", "b1", "b2"),
            "s2": _pred("s2", "overclaimed", "b3"),
            "s3": _pred("s3", "insufficient"),
        },
        _bids("s1", "s2", "s3"),
    )
    variant = _outcomes(
        "var-1",
        {"s1_paraphrase": _pred("s1_paraphrase", "warranted", "b1", "b3")},
        _bids("s1_paraphrase", "s2_paraphrase", "s3_paraphrase"),
        failures={"s2_paraphrase": "timeout"},
    )
    gold = [_gold("s1", "warranted", "b1", "b2"), _gold("s2", "warranted", "b3")]

    report = build_robustness_report(
        [(original, variant)], manifest=_manifest(_pair("s1"), _pair("s2"), _pair("s3")),
        gold=gold, gold_sha256=GOLD_SHA256,
    )

    assert report["n_repeats"] == 1
    assert report["n_manifest_entries"] == 3
    assert report["algorithm_fingerprint"] == ALGORITHM
    assert report["submission_repeat"] is None
    assert report["runs"] == [
        {"repeat": 1, "seed": 1, "original": "orig-1", "variant": "var-1"}
    ]
    assert report["gold"] == {"n_records": 2, "missing_sources": ["s3"]}

    row = report["transformations"]["claim_paraphrase"]["per_repeat"][0]
    assert (row["n_expected"], row["n_matched"], row["n_excluded"]) == (3, 1, 2)
    assert row["n_gold_cohort"] == 2
    assert row["verdict_unchanged"] == {"numerator": 1, "denominator": 1, "value": 1.0}
    assert row["exact_evidence_set_match"] == {"numerator": 0, "denominator": 1, "value": 0.0}
    assert row["mean_jaccard"] == pytest.approx(1 / 3)  # {b1} over {b1, b2, b3}
    # Missing and failed variant outcomes stay in the Gold denominators.
    assert row["accuracy_before"] == {"numerator": 1, "denominator": 2, "value": 0.5}
    assert row["accuracy_after"] == {"numerator": 1, "denominator": 2, "value": 0.5}
    assert row["accuracy_delta"] == pytest.approx(0.0)
    assert row["evidence_precision_before"] == {"numerator": 3, "denominator": 3, "value": 1.0}
    assert row["evidence_precision_after"] == {"numerator": 1, "denominator": 2, "value": 0.5}
    assert row["evidence_precision_delta"] == pytest.approx(-0.5)
    assert row["evidence_recall_before"] == {"numerator": 3, "denominator": 3, "value": 1.0}
    assert row["evidence_recall_after"] == {"numerator": 1, "denominator": 3, "value": pytest.approx(1 / 3)}
    assert row["evidence_recall_delta"] == pytest.approx(1 / 3 - 1)
    assert [
        (case["source_instance_id"], case["original"]["outcome"], case["variant"]["outcome"])
        for case in row["exclusions"]
    ] == [("s2", "prediction", "technical_failure"), ("s3", "prediction", "missing")]
    assert row["exclusions"][0]["variant"]["failure_reason"] == "timeout"

    claims = {claim["source_instance_id"]: claim for claim in row["claims"]}
    first = claims["s1"]
    assert first["matched"] is True
    assert first["verdict_unchanged"] is True
    assert first["exact_evidence_set_match"] is False
    assert first["evidence_jaccard"] == pytest.approx(1 / 3)
    assert first["verdict_correct_before"] is True
    assert first["verdict_correct_after"] is True
    assert first["evidence_precision_before"] == 1.0
    assert first["evidence_precision_after"] == 0.5
    assert first["evidence_recall_before"] == 1.0
    assert first["evidence_recall_after"] == 0.5
    second = claims["s2"]
    assert second["matched"] is False
    assert second["variant"]["failure_reason"] == "timeout"
    assert second["verdict_correct_before"] is False
    assert second["verdict_correct_after"] is False
    assert second["evidence_precision_before"] == 1.0
    assert second["evidence_precision_after"] is None
    assert second["evidence_recall_after"] == 0.0
    third = claims["s3"]
    assert third["gold_verdict"] is None
    assert third["verdict_correct_before"] is None
    assert third["evidence_precision_before"] is None


def test_zero_denominators_empty_gold_and_both_empty_jaccard() -> None:
    original = _outcomes(
        "o",
        {"a1": _pred("a1", "insufficient"), "a2": _pred("a2", "warranted", "b1")},
        _bids("a1", "a2"),
    )
    variant = _outcomes(
        "v", {"a1_format": _pred("a1_format", "insufficient")}, _bids("a1_format", "a2_format")
    )
    report = build_robustness_report(
        [(original, variant)],
        manifest=_manifest(_pair("a1", "article_format"), _pair("a2", "article_format")),
        gold=(), gold_sha256=GOLD_SHA256,
    )
    row = report["transformations"]["article_format"]["per_repeat"][0]
    assert (row["n_expected"], row["n_matched"], row["n_excluded"]) == (2, 1, 1)
    assert row["verdict_unchanged"] == {"numerator": 1, "denominator": 1, "value": 1.0}
    assert row["exact_evidence_set_match"] == {"numerator": 1, "denominator": 1, "value": 1.0}
    assert row["mean_jaccard"] == 1.0  # both evidence sets are empty
    assert row["n_gold_cohort"] == 0
    for name in (
        "accuracy_before",
        "accuracy_after",
        "evidence_precision_before",
        "evidence_precision_after",
        "evidence_recall_before",
        "evidence_recall_after",
    ):
        assert row[name] == {"numerator": 0, "denominator": 0, "value": None}
    for name in ("accuracy_delta", "evidence_precision_delta", "evidence_recall_delta"):
        assert row[name] is None
    assert report["gold"] == {"n_records": 0, "missing_sources": ["a1", "a2"]}


def test_no_matched_pairs_report_null_stability_but_scored_accuracy() -> None:
    manifest = _manifest(_pair("a1"))
    original = _outcomes("o", {"a1": _pred("a1", "warranted", "b1")}, {"a1": {"b1"}})
    variant = _outcomes("v", {}, {"a1_paraphrase": {"b1"}})
    report = build_robustness_report(
        [(original, variant)], manifest=manifest, gold=[_gold("a1", "warranted", "b1")],
        gold_sha256=GOLD_SHA256,
    )
    row = report["transformations"]["claim_paraphrase"]["per_repeat"][0]
    assert row["n_matched"] == 0
    assert row["verdict_unchanged"] == {"numerator": 0, "denominator": 0, "value": None}
    assert row["exact_evidence_set_match"] == {"numerator": 0, "denominator": 0, "value": None}
    assert row["mean_jaccard"] is None
    assert row["n_gold_cohort"] == 1
    assert row["accuracy_before"] == {"numerator": 1, "denominator": 1, "value": 1.0}
    assert row["accuracy_after"] == {"numerator": 0, "denominator": 1, "value": 0.0}
    assert row["accuracy_delta"] == pytest.approx(-1.0)


def test_jaccard_is_defined_for_empty_sets() -> None:
    assert jaccard(set(), set()) == 1.0
    assert jaccard({"b1"}, set()) == 0.0
    assert jaccard({"b1", "b2"}, {"b2", "b3"}) == pytest.approx(1 / 3)


def test_three_pairs_with_differing_seeds_stay_separate() -> None:
    manifest = _manifest(_pair("s1"), _pair("s1", "article_format"))
    gold = [_gold("s1", "warranted", "b1")]
    original_bids = _bids("s1")
    variant_bids = _bids("s1_paraphrase", "s1_format")
    repeats = []
    for seed in (1, 2, 3):
        original = _outcomes(
            f"orig-{seed}", {"s1": _pred("s1", "warranted", "b1")}, original_bids, seed=seed
        )
        variant = _outcomes(
            f"var-{seed}",
            {
                "s1_paraphrase": _pred("s1_paraphrase", "warranted", "b1"),
                "s1_format": _pred("s1_format", "warranted", "b1"),
            },
            variant_bids,
            seed=seed,
        )
        repeats.append((original, variant))
    report = build_robustness_report(
        repeats, manifest=manifest, gold=gold, submission_repeat=3, gold_sha256=GOLD_SHA256
    )
    assert report["n_repeats"] == 3
    assert [run["seed"] for run in report["runs"]] == [1, 2, 3]
    assert report["submission_repeat"] == 3
    assert report["gold"]["missing_sources"] == []
    for name in ("claim_paraphrase", "article_format"):
        rows = report["transformations"][name]["per_repeat"]
        assert [row["repeat"] for row in rows] == [1, 2, 3]
        assert all(
            row["n_matched"] == 1
            and row["verdict_unchanged"]["value"] == 1.0
            and row["accuracy_before"]["value"] == 1.0
            and row["accuracy_after"]["value"] == 1.0
            and not row["exclusions"]
            for row in rows
        )


def _base_fixture() -> tuple:
    manifest = _manifest(_pair("s1"))
    gold = [_gold("s1", "warranted", "b1")]
    original_bids = _bids("s1")
    variant_bids = _bids("s1_paraphrase")
    original = _outcomes("o1", {"s1": _pred("s1", "warranted", "b1")}, original_bids)
    variant = _outcomes(
        "v1", {"s1_paraphrase": _pred("s1_paraphrase", "warranted", "b1")}, variant_bids
    )
    return manifest, gold, original_bids, variant_bids, original, variant


@pytest.mark.parametrize(
    ("case", "code"),
    [
        ("reused_original", "reused_run"),
        ("same_run_twice", "reused_run"),
        ("seed_mismatch", "seed_mismatch"),
        ("algorithm_drift", "algorithm_drift"),
        ("inconsistent_inputs", "inconsistent_inputs"),
        ("conflicting_outcomes", "conflicting_outcomes"),
        ("invalid_submission_repeat", "invalid_submission_repeat"),
        ("unexpected_prediction_id", "unknown instance_id"),
        ("gold_not_final", "method 'final'"),
        ("unknown_gold_id", "unknown instance_id"),
        ("missing_run_seed", "invalid_run_manifest"),
        ("variant_in_original_run", "unexpected_id"),
        ("missing_original_input", "incomplete_original_inputs"),
        ("missing_variant_input", "incomplete_variant_inputs"),
        ("extra_variant_input", "unexpected_id: extra"),
        ("blank_manifest_source", "invalid_manifest"),
        ("unknown_transformation", "invalid_manifest"),
        ("invalid_transformation_type", "invalid_manifest"),
        ("empty_manifest", "empty_manifest"),
        ("no_repeats", "no_repeats"),
    ],
)
def test_report_rejects_broken_pairings(case: str, code: str) -> None:
    manifest, gold, original_bids, variant_bids, original, variant = _base_fixture()
    arguments: dict = {
        "repeats": [(original, variant)],
        "manifest": manifest,
        "gold": gold,
        "gold_sha256": GOLD_SHA256,
    }
    if case == "no_repeats":
        arguments["repeats"] = []
    elif case == "empty_manifest":
        arguments["manifest"] = {}
    elif case == "reused_original":
        second = _outcomes(
            "v2", {"s1_paraphrase": _pred("s1_paraphrase", "warranted", "b1")}, variant_bids
        )
        arguments["repeats"] = [(original, variant), (original, second)]
    elif case == "same_run_twice":
        arguments["repeats"] = [(original, original)]
    elif case == "seed_mismatch":
        arguments["repeats"] = [
            (original, _outcomes("v1", {"s1_paraphrase": _pred("s1_paraphrase", "warranted", "b1")}, variant_bids, seed=2))
        ]
    elif case == "algorithm_drift":
        arguments["repeats"] = [
            (
                original,
                _outcomes(
                    "v1", {"s1_paraphrase": _pred("s1_paraphrase", "warranted", "b1")}, variant_bids,
                    algorithm="b" * 64,
                ),
            )
        ]
    elif case == "inconsistent_inputs":
        first = _outcomes("o2", {"s1": _pred("s1", "warranted", "b1")}, original_bids, inputs_digest="1" * 64)
        second = _outcomes(
            "v2", {"s1_paraphrase": _pred("s1_paraphrase", "warranted", "b1")}, variant_bids
        )
        arguments["repeats"] = [(original, variant), (first, second)]
    elif case == "conflicting_outcomes":
        arguments["repeats"] = [
            (
                original,
                _outcomes(
                    "v1",
                    {"s1_paraphrase": _pred("s1_paraphrase", "warranted", "b1")},
                    variant_bids,
                    failures={"s1_paraphrase": "timeout"},
                ),
            )
        ]
    elif case == "invalid_submission_repeat":
        arguments["submission_repeat"] = 2
    elif case == "unexpected_prediction_id":
        arguments["repeats"] = [
            (
                _outcomes("o1", {"s1": _pred("s1", "warranted", "b1"), "sx": _pred("sx", "warranted", "b1")}, original_bids),
                variant,
            )
        ]
    elif case == "gold_not_final":
        data = dict(gold[0].data)
        data["method"] = "manual"
        arguments["gold"] = [Record(gold[0].location, data)]
    elif case == "unknown_gold_id":
        arguments["gold"] = [*gold, _gold("sx", "warranted", "b1")]
    elif case == "missing_run_seed":
        del original.run["identity"]["seed"]
    elif case == "variant_in_original_run":
        arguments["repeats"] = [
            (
                _outcomes(
                    "o1",
                    {"s1": _pred("s1", "warranted", "b1"), "s1_paraphrase": _pred("s1_paraphrase", "warranted", "b1")},
                    _bids("s1", "s1_paraphrase"),
                ),
                variant,
            )
        ]
    elif case == "missing_original_input":
        arguments["manifest"] = _manifest(_pair("s1"), _pair("s2"))
        variant_bids["s2_paraphrase"] = {"b1"}
    elif case == "missing_variant_input":
        arguments["manifest"] = _manifest(_pair("s1"), _pair("s2"))
        original_bids["s2"] = {"b1"}
    elif case == "extra_variant_input":
        variant_bids["extra"] = {"b1"}
    elif case == "blank_manifest_source":
        arguments["manifest"] = _manifest({**_pair("s1"), "source_instance_id": ""})
    elif case == "unknown_transformation":
        arguments["manifest"] = _manifest({**_pair("s1"), "transformation": "other"})
    elif case == "invalid_transformation_type":
        arguments["manifest"] = _manifest({**_pair("s1"), "transformation": []})
    with pytest.raises((ReportError, DataValidationError), match=code):
        build_robustness_report(**arguments)


# ---------------------------------------------------------------------------
# read_run over a synthetic project with committed run manifests
# ---------------------------------------------------------------------------


def _project(tmp_path: Path, *, paper_id: str = "SYNTH_P01") -> dict:
    root = tmp_path
    paper = read_json(SYNTH)
    paper["paper_id"] = paper_id
    papers = root / "papers"
    papers.mkdir()
    source = papers / f"{paper_id}.json"
    source.write_text(json.dumps(paper, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    variant_paper = format_paper(paper, seed=0)
    format_path = papers / f"{paper_id}_format.json"
    format_path.write_text(
        json.dumps(variant_paper, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    inputs = [
        {
            "instance_id": f"c0{index + 1}",
            "paper_id": paper_id,
            "article_path": f"papers/{paper_id}.json",
            "claim": {
                "text": text,
                "claim_type": "numerical_performance",
                "source_location": "Results, page 3",
            },
        }
        for index, text in enumerate(CLAIM_TEXTS)
    ]
    inputs_path = root / "inputs.jsonl"
    _write_jsonl(inputs_path, inputs)
    paraphrases = [
        {"source_instance_id": row["instance_id"], "paraphrase": f"A person restated the finding: {text}"}
        for row, text in zip(inputs, CLAIM_TEXTS)
    ]
    variant_inputs, manifest_rows = build_variants(
        inputs,
        paraphrases,
        {paper_id: FormatPaper(f"papers/{format_path.name}", variant_paper)},
        {paper_id: paper},
        allow_fewer=True,
    )
    variants_path = root / "robustness" / "inputs.jsonl"
    _write_jsonl(variants_path, variant_inputs)
    manifest_path = root / "robustness" / "manifest.jsonl"
    _write_jsonl(
        manifest_path,
        [
            {**row, "semantic_equivalence_checked": True, "checked_by": "student_02"}
            for row in manifest_rows
        ],
    )

    originals = original_identities([inputs_path])
    manifest = read_manifest(manifest_path)
    variant_records = {
        record.data["instance_id"]: record
        for record in read_records(variants_path, jsonl=True)
    }
    approvals = {}
    for variant_id, row in manifest.items():
        record = variant_records[variant_id]
        paper_path = root / record.data["article_path"]
        approvals[variant_id] = VariantApproval(
            variant_id,
            row["transformation"],
            "student_01",
            "student_02",
            "student_02",
            fingerprint(record.data),
            sha256(paper_path.read_bytes()).hexdigest(),
        )
    approvals_path = root / "robustness" / "approvals.jsonl"
    _write_jsonl(
        approvals_path,
        [
            {
                "variant_instance_id": approval.variant_instance_id,
                "transformation": approval.transformation,
                "author": approval.author,
                "reviewer": approval.reviewer,
                "checked_by": approval.checked_by,
                "input_sha256": approval.input_sha256,
                "paper_sha256": approval.paper_sha256,
            }
            for approval in approvals.values()
        ],
    )

    _write_jsonl(root / "data/examples/paper_sources.jsonl", [{"paper_id": paper_id}])
    gold = [_gold("c01", "warranted", "b003"), _gold("c02", "overclaimed", "b004")]
    gold_path = root / "final_annotations.jsonl"
    _write_jsonl(gold_path, [record.data for record in gold])
    return {
        "root": root,
        "originals": originals,
        "manifest": manifest,
        "approvals": approvals,
        "inputs_path": inputs_path,
        "variants_path": variants_path,
        "manifest_path": manifest_path,
        "approvals_path": approvals_path,
        "gold": gold,
        "gold_path": gold_path,
    }


@pytest.fixture
def project(tmp_path: Path) -> dict:
    return _project(tmp_path)


def _prediction_row(instance_id: str, verdict: str, *eids: str) -> dict:
    return {
        "instance_id": instance_id,
        "verdict": verdict,
        "confidence": 0.9,
        "predicted_eids": list(eids),
        "issue_tags": [],
        "rationale_short": "Fixture rationale.",
    }


def _variant_rows() -> list[dict]:
    return [
        _prediction_row("c01_paraphrase", "warranted", "b003"),
        _prediction_row("c02_paraphrase", "overclaimed", "b004"),
        _prediction_row("c01_format", "warranted", "b003"),
        _prediction_row("c02_format", "overclaimed", "b004"),
    ]


def _trust_roots(project: dict) -> dict:
    return trust_root_digests(
        {
            "originals": (project["inputs_path"],),
            "paper_sources": tuple(project["root"] / name for name in PAPER_SOURCES),
            "manifest": (project["manifest_path"],),
            "approvals": (project["approvals_path"],),
        }
    )


def _write_run(
    project: dict, name: str, inputs_path: Path, rows: list[dict], *, seed: int = 7,
    method: str = "agent",
) -> Path:
    root = project["root"]
    snapshot = inputs_path.read_bytes()
    config = Config(
        method=method, backend="fake", model="fake", split="development", seed=seed
    )
    examples = PaperLoader(root, SCHEMAS).load_inputs(
        inputs_path,
        split="development",
        roles=load_paper_roles(root),
        snapshot=snapshot,
        verify=lambda record, claim: verify_input(
            record,
            originals=project["originals"],
            manifest=project["manifest"],
            approvals=project["approvals"],
        ),
    )
    predictions_path = root / "runs" / f"{name}-predictions.jsonl"
    failures_path = root / "runs" / f"{name}-failures.jsonl"
    _write_jsonl(predictions_path, rows)
    _write_jsonl(failures_path, [])
    provenance = build_provenance(config, inputs_path, snapshot, METHODS[method], examples)
    provenance["trust_roots"] = _trust_roots(project)
    publication = publication_record(
        provenance,
        {
            "predictions": sha256(predictions_path.read_bytes()).hexdigest(),
            "failures": sha256(failures_path.read_bytes()).hexdigest(),
        },
    )
    directory = root / "runs" / name
    directory.mkdir(parents=True)
    write_json(
        directory / "run.json",
        {
            **provenance,
            "output": str(predictions_path),
            "failures": str(failures_path),
            "sanitized_export": None,
            "publication": publication,
            "final_fingerprint": final_fingerprint(provenance, publication),
        },
    )
    return directory


def _read_run(project: dict, directory: Path, *, approvals=None, manifest=None) -> RunOutcomes:
    return read_run(
        directory,
        root=project["root"],
        originals=project["originals"],
        manifest=project["manifest"] if manifest is None else manifest,
        approvals=project["approvals"] if approvals is None else approvals,
        trust_roots=_trust_roots(project),
        schemas=SCHEMAS,
    )


def _rewrite_run(directory: Path, data: dict) -> None:
    data["config_sha256"] = fingerprint(data["config"])
    data["algorithm_fingerprint"] = fingerprint(data["identity"]["algorithm"])
    data["run_fingerprint"] = fingerprint(data["identity"])
    data["final_fingerprint"] = final_fingerprint(data, data["publication"])
    (directory / "run.json").write_text(json_text(data) + "\n", encoding="utf-8")


@pytest.mark.parametrize(
    ("case", "code"),
    [
        ("missing_config_seed", "invalid_run_manifest"),
        ("invalid_effective_config", "invalid_run_manifest"),
        ("different_config_model", "identity_config_mismatch"),
        ("missing_algorithm_config_digest", "invalid_run_manifest"),
        ("invalid_identity", "invalid_run_manifest"),
        ("bad_config_digest", "config_digest_mismatch"),
        ("missing_publication_predictions", "publication_mismatch"),
        ("changed_failures", "failures_digest_mismatch"),
        ("conflicting_outcomes", "conflicting_outcomes"),
    ],
)
def test_read_run_rejects_invalid_provenance_and_failures(
    project: dict, case: str, code: str
) -> None:
    directory = _write_run(project, "var-1", project["variants_path"], _variant_rows())
    data = read_json(directory / "run.json")
    if case == "missing_config_seed":
        del data["config"]["seed"]
    elif case == "invalid_effective_config":
        data["effective_config"] = []
    elif case == "different_config_model":
        data["config"]["model"] = "different-model"
    elif case == "missing_algorithm_config_digest":
        del data["identity"]["algorithm"]["config_sha256"]
    elif case == "invalid_identity":
        del data["identity"]["seed"]
    elif case == "missing_publication_predictions":
        del data["publication"]["sha256"]["predictions"]
    elif case in {"changed_failures", "conflicting_outcomes"}:
        path = Path(data["failures"])
        _write_jsonl(path, [{"instance_id": "c01_paraphrase", "reason": "timeout"}])
        if case == "conflicting_outcomes":
            data["publication"]["sha256"]["failures"] = sha256(path.read_bytes()).hexdigest()
    _rewrite_run(directory, data)
    if case == "bad_config_digest":
        data["config_sha256"] = "0" * 64
        (directory / "run.json").write_text(json_text(data) + "\n", encoding="utf-8")
    with pytest.raises(ReportError, match=code):
        _read_run(project, directory)


def test_read_run_rejects_consistent_baseline_run(project: dict) -> None:
    directory = _write_run(project, "baseline", project["inputs_path"], [], method="baseline")
    with pytest.raises(ReportError, match="method_not_agent"):
        _read_run(project, directory)


@pytest.mark.parametrize("case", ["frozen_synthetic", "approved_variant", "development"])
def test_empty_trust_roots_are_reserved_for_frozen_synthetic_inputs(
    tmp_path: Path, case: str
) -> None:
    paper_id = "development_fixture" if case == "development" else "SYNTH_P01"
    project = _project(tmp_path, paper_id=paper_id)
    inputs = project["variants_path"] if case == "approved_variant" else project["inputs_path"]
    directory = _write_run(project, "relabeled", inputs, [])
    data = read_json(directory / "run.json")
    data["trust_roots"] = {}
    for key in ("identity", "config", "effective_config"):
        data[key]["split"] = "synthetic"
    _rewrite_run(directory, data)
    if case != "frozen_synthetic":
        with pytest.raises(ReportError, match="synthetic_input_required"):
            _read_run(project, directory)
    else:
        assert set(_read_run(project, directory).bids) == {"c01", "c02"}


def test_read_run_verifies_bytes_and_reports_paired_outcomes(project: dict) -> None:
    original_dir = _write_run(
        project,
        "orig-1",
        project["inputs_path"],
        [_prediction_row("c01", "warranted", "b003"), _prediction_row("c02", "overclaimed", "b004")],
    )
    variant_dir = _write_run(project, "var-1", project["variants_path"], _variant_rows())
    original = _read_run(project, original_dir)
    variant = _read_run(project, variant_dir)

    assert set(original.predictions) == {"c01", "c02"}
    assert set(variant.predictions) == {"c01_paraphrase", "c02_paraphrase", "c01_format", "c02_format"}
    assert original.run["identity"]["seed"] == variant.run["identity"]["seed"] == 7
    assert "b003" in variant.bids["c01_format"]

    report = build_robustness_report(
        [(original, variant)], manifest=project["manifest"], gold=project["gold"],
        gold_sha256=sha256(project["gold_path"].read_bytes()).hexdigest(),
    )
    assert report["gold"] == {"n_records": 2, "missing_sources": []}
    for name in ("claim_paraphrase", "article_format"):
        row = report["transformations"][name]["per_repeat"][0]
        assert row["n_expected"] == 2
        assert row["n_matched"] == 2
        assert row["verdict_unchanged"] == {"numerator": 2, "denominator": 2, "value": 1.0}
        assert row["exact_evidence_set_match"]["value"] == 1.0
        assert row["mean_jaccard"] == 1.0
        assert row["accuracy_before"]["value"] == 1.0
        assert row["accuracy_after"]["value"] == 1.0
        assert row["accuracy_delta"] == 0.0
        assert not row["exclusions"]


@pytest.mark.parametrize(
    ("case", "code"),
    [
        ("tampered_inputs", "inputs_digest_mismatch"),
        ("tampered_predictions", "predictions_digest_mismatch"),
        ("tampered_identity", "identity_mismatch"),
        ("tampered_final_fingerprint", "final_fingerprint_mismatch"),
        ("unconfirmed_manifest", "unconfirmed_variant"),
        ("self_review", "self_review"),
        ("mutated_paper", "does not match its approval"),
        ("unexpected_prediction_id", "unexpected_id"),
        ("stray_approval", "unexpected_id"),
    ],
)
def test_read_run_rejects_tampering(project: dict, case: str, code: str) -> None:
    rows = _variant_rows()
    if case == "unexpected_prediction_id":
        rows = [*rows, _prediction_row("c99", "warranted", "b003")]
    directory = _write_run(project, "var-1", project["variants_path"], rows)
    manifest = project["manifest"]
    approvals = project["approvals"]

    if case == "tampered_inputs":
        rows_in = [json.loads(line) for line in project["variants_path"].read_text().splitlines()]
        rows_in[0]["claim"]["text"] += " Post-approval mutation."
        _write_jsonl(project["variants_path"], rows_in)
    elif case == "tampered_predictions":
        path = project["root"] / "runs/var-1-predictions.jsonl"
        rows_p = [json.loads(line) for line in path.read_text().splitlines()]
        rows_p[0]["verdict"] = "contradicted"
        _write_jsonl(path, rows_p)
    elif case in ("tampered_identity", "tampered_final_fingerprint"):
        path = directory / "run.json"
        data = json.loads(path.read_text())
        if case == "tampered_identity":
            data["identity"]["seed"] = 999
        else:
            data["final_fingerprint"] = "0" * 64
        path.write_text(json.dumps(data) + "\n", encoding="utf-8")
    elif case == "unconfirmed_manifest":
        rows_m = [json.loads(line) for line in project["manifest_path"].read_text().splitlines()]
        for row in rows_m:
            row["semantic_equivalence_checked"] = False
        _write_jsonl(project["manifest_path"], rows_m)
        manifest = read_manifest(project["manifest_path"])
    elif case == "self_review":
        approval = project["approvals"]["c01_paraphrase"]
        approvals = {
            **project["approvals"],
            "c01_paraphrase": VariantApproval(
                approval.variant_instance_id,
                approval.transformation,
                "student_02",
                "student_02",
                "student_02",
                approval.input_sha256,
                approval.paper_sha256,
            ),
        }
    elif case == "mutated_paper":
        path = project["root"] / "papers/SYNTH_P01_format.json"
        path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    elif case == "stray_approval":
        approvals = {**project["approvals"], "c99": project["approvals"]["c01_paraphrase"]}

    with pytest.raises(DataValidationError, match=code):
        _read_run(project, directory, approvals=approvals, manifest=manifest)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


_REPORT_CLI = (
    "import sys\n"
    "from pathlib import Path\n"
    "import src.approval as approval\n"
    "approval.ORIGINAL_INPUTS = (Path(sys.argv[1]),)\n"
    "from scripts.robustness_report import main\n"
    "raise SystemExit(main(sys.argv[2:]))\n"
)


def _report_command(project: dict, *extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            _REPORT_CLI,
            str(project["inputs_path"]),
            "--root",
            str(project["root"]),
            "--manifest",
            "robustness/manifest.jsonl",
            "--approvals",
            "robustness/approvals.jsonl",
            "--gold",
            "final_annotations.jsonl",
            *extra,
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )


def test_report_cli_writes_json(tmp_path: Path) -> None:
    project = _project(tmp_path)
    original_rows = [
        _prediction_row("c01", "warranted", "b003"),
        _prediction_row("c02", "overclaimed", "b004"),
    ]
    original_1 = _write_run(project, "orig-1", project["inputs_path"], original_rows, seed=1)
    variant_1 = _write_run(project, "var-1", project["variants_path"], _variant_rows(), seed=1)
    original_2 = _write_run(project, "orig-2", project["inputs_path"], original_rows, seed=2)
    variant_2 = _write_run(project, "var-2", project["variants_path"], _variant_rows(), seed=2)

    result = _report_command(
        project,
        "--original-run", str(original_1),
        "--variant-run", str(variant_1),
        "--original-run", str(original_2),
        "--variant-run", str(variant_2),
        "--submission-repeat", "2",
        "--out", "report.json",
    )
    assert result.returncode == 0, result.stderr
    assert "claim_paraphrase" in result.stdout
    assert "article_format" in result.stdout

    report = json.loads((tmp_path / "report.json").read_text())
    assert report["n_repeats"] == 2
    assert report["submission_repeat"] == 2
    assert report["gold_sha256"] == sha256(
        (tmp_path / "final_annotations.jsonl").read_bytes()
    ).hexdigest()
    assert [run["seed"] for run in report["runs"]] == [1, 2]
    for name in ("claim_paraphrase", "article_format"):
        assert len(report["transformations"][name]["per_repeat"]) == 2
        assert all(
            row["n_matched"] == 2 and row["verdict_unchanged"]["value"] == 1.0
            for row in report["transformations"][name]["per_repeat"]
        )


def test_report_cli_requires_paired_runs_and_approvals(tmp_path: Path) -> None:
    project = _project(tmp_path)
    rows = [
        json.loads(line)
        for line in project["approvals_path"].read_text(encoding="utf-8").splitlines()
    ]
    _write_jsonl(project["approvals_path"], rows[:-1])
    original = _write_run(
        project, "orig-1", project["inputs_path"],
        [_prediction_row("c01", "warranted", "b003"), _prediction_row("c02", "overclaimed", "b004")],
    )
    variant = _write_run(project, "var-1", project["variants_path"], _variant_rows())

    unpaired = _report_command(
        project, "--original-run", str(original), "--original-run", str(original),
        "--variant-run", str(variant),
    )
    assert unpaired.returncode == 2
    assert "--variant-run" in unpaired.stderr

    denied = _report_command(
        project, "--original-run", str(original), "--variant-run", str(variant),
    )
    assert denied.returncode == 1
    assert not denied.stdout
    assert "approval_missing" in denied.stderr


# ---------------------------------------------------------------------------
# Review 11: F1-F5 fixes plus the guards the mutation round left uncovered
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("insert_unregistered", [False, True], ids=["changed", "unregistered"])
def test_cli_rejects_original_inputs_flag_and_reads_frozen_originals(
    project: dict, monkeypatch, capsys, insert_unregistered: bool
) -> None:
    from scripts import robustness_report as cli

    monkeypatch.setattr(cli, "ORIGINAL_INPUTS", (project["inputs_path"],))
    original = _write_run(
        project, "orig-1", project["inputs_path"],
        [_prediction_row("c01", "warranted", "b003"), _prediction_row("c02", "overclaimed", "b004")],
    )
    variant = _write_run(project, "var-1", project["variants_path"], _variant_rows())
    argv = [
        "--root", str(project["root"]),
        "--manifest", "robustness/manifest.jsonl",
        "--approvals", "robustness/approvals.jsonl",
        "--gold", "final_annotations.jsonl",
        "--original-run", str(original),
        "--variant-run", str(variant),
    ]
    with pytest.raises(SystemExit) as exit_info:
        cli.main([*argv, "--original-inputs", "inputs.jsonl"])
    assert exit_info.value.code == 2
    assert cli.main([*argv, "--out", "report.json"]) == 0

    changed_inputs = project["root"] / "untrusted.jsonl"
    rows = [record.data for record in read_records(project["inputs_path"], jsonl=True)]
    if insert_unregistered:
        rows.append({**rows[0], "instance_id": "unregistered_fixture"})
        code = "unregistered_input"
    else:
        rows[0]["claim"]["text"] += " Changed after freezing."
        code = "original_record_changed"
    _write_jsonl(changed_inputs, rows)
    run = read_json(original / "run.json")
    run["input"] = str(changed_inputs)
    run["identity"]["inputs_sha256"] = sha256(changed_inputs.read_bytes()).hexdigest()
    run["publication"] = publication_record(run, run["publication"]["sha256"])
    _rewrite_run(original, run)
    assert cli.main([*argv, "--out", "untrusted-report.json"]) == 1
    assert code in capsys.readouterr().err
    assert not (project["root"] / "untrusted-report.json").exists()


def test_cli_rejects_byte_identical_trust_files_under_another_root(project: dict) -> None:
    original = _write_run(project, "orig", project["inputs_path"], [])
    variant = _write_run(project, "var", project["variants_path"], _variant_rows())
    copied_root = project["root"] / "other-root"
    for name in ("papers", "data", "robustness"):
        shutil.copytree(project["root"] / name, copied_root / name)
    shutil.copyfile(project["gold_path"], copied_root / project["gold_path"].name)

    result = _report_command(
        project, "--root", str(copied_root), "--original-run", str(original),
        "--variant-run", str(variant), "--out", "report.json",
    )
    assert result.returncode == 1
    assert "trust_roots_mismatch" in result.stderr
    assert not (copied_root / "report.json").exists()


def test_report_cli_selects_gold_for_the_manifest_and_accepts_portable_run_paths(
    project: dict, monkeypatch, capsys,
) -> None:
    from scripts import robustness_report as cli

    trusted = project["inputs_path"]
    rows = [record.data for record in read_records(trusted, jsonl=True)]
    subset = project["root"] / "selected.jsonl"
    _write_jsonl(subset, rows)
    _write_jsonl(trusted, [*rows, {**rows[0], "instance_id": "c03"}])
    project["originals"] = original_identities((trusted,))
    monkeypatch.setattr(cli, "ORIGINAL_INPUTS", (trusted,))
    gold_path = project["gold_path"]
    gold = [record.data for record in read_records(gold_path, jsonl=True)]
    _write_jsonl(gold_path, [*gold, {**gold[0], "instance_id": "c03"}])

    original = _write_run(project, "orig", subset, [])
    variant = _write_run(project, "var", project["variants_path"], _variant_rows())
    for directory in (original, variant):
        path = directory / "run.json"
        run = json.loads(path.read_text(encoding="utf-8"))
        run["trust_roots"] = {
            category: {
                (name.replace('\\', "/") if '\\' in name else name.replace("/", '\\')): digest
                for name, digest in entries.items()
            }
            for category, entries in run["trust_roots"].items()
        }
        path.write_text(json.dumps(run) + "\n", encoding="utf-8")

    assert cli.main([
        "--root", str(project["root"]),
        "--manifest", "robustness/manifest.jsonl",
        "--approvals", "robustness/approvals.jsonl",
        "--gold", str(gold_path),
        "--original-run", str(original),
        "--variant-run", str(variant),
        "--out", "selected-report.json",
    ]) == 0, capsys.readouterr().err
    result = read_json(project["root"] / "selected-report.json")
    assert result["gold"] == {"n_records": 2, "missing_sources": []}
    assert result["gold_sha256"] == sha256(gold_path.read_bytes()).hexdigest()


def test_read_run_requires_trust_roots_and_report_records_gold_digest(project: dict) -> None:
    directory = _write_run(
        project, "orig-1", project["inputs_path"],
        [_prediction_row("c01", "warranted", "b003"), _prediction_row("c02", "overclaimed", "b004")],
    )
    variant = _write_run(project, "var-1", project["variants_path"], _variant_rows())
    path = directory / "run.json"
    data = json.loads(path.read_text())

    missing = {key: value for key, value in data.items() if key != "trust_roots"}
    path.write_text(json.dumps(missing) + "\n", encoding="utf-8")
    with pytest.raises(DataValidationError, match="invalid_run_manifest"):
        _read_run(project, directory)

    forged = json.loads(json.dumps(data))
    name = next(iter(forged["trust_roots"]["manifest"]))
    forged["trust_roots"]["manifest"][name] = "0" * 64
    path.write_text(json.dumps(forged) + "\n", encoding="utf-8")
    with pytest.raises(DataValidationError, match="trust_roots_mismatch"):
        _read_run(project, directory)

    path.write_text(json.dumps(data) + "\n", encoding="utf-8")
    gold_sha256 = sha256(project["gold_path"].read_bytes()).hexdigest()
    report = build_robustness_report(
        [(_read_run(project, directory), _read_run(project, variant))],
        manifest=project["manifest"],
        gold=project["gold"],
        gold_sha256=gold_sha256,
    )
    assert report["gold_sha256"] == gold_sha256


def test_identity_binds_to_config_and_pairs_pin_method_and_split(project: dict) -> None:
    directory = _write_run(
        project, "orig-1", project["inputs_path"],
        [_prediction_row("c01", "warranted", "b003"), _prediction_row("c02", "overclaimed", "b004")],
    )
    path = directory / "run.json"
    pristine = json.loads(path.read_text())

    forged = json.loads(json.dumps(pristine))
    forged["identity"]["seed"] = 99
    forged["run_fingerprint"] = fingerprint(forged["identity"])
    forged["final_fingerprint"] = final_fingerprint(forged, forged["publication"])
    path.write_text(json.dumps(forged) + "\n", encoding="utf-8")
    with pytest.raises(DataValidationError, match="identity_config_mismatch"):
        _read_run(project, directory)

    forged = json.loads(json.dumps(pristine))
    forged["method"] = "baseline"
    forged["publication"]["method"] = "baseline"
    forged["final_fingerprint"] = final_fingerprint(forged, forged["publication"])
    path.write_text(json.dumps(forged) + "\n", encoding="utf-8")
    with pytest.raises(DataValidationError, match="identity_config_mismatch"):
        _read_run(project, directory)

    original = _outcomes(
        "o1", {"s1": _pred("s1", "warranted", "b1")}, _bids("s1"), method="baseline"
    )
    variant = _outcomes(
        "v1", {"s1_paraphrase": _pred("s1_paraphrase", "warranted", "b1")},
        _bids("s1_paraphrase"),
    )
    with pytest.raises(ReportError, match="method_not_agent"):
        build_robustness_report(
            [(original, variant)], manifest=_manifest(_pair("s1")),
            gold=[_gold("s1", "warranted", "b1")], gold_sha256=GOLD_SHA256,
        )

    original = _outcomes(
        "o1", {"s1": _pred("s1", "warranted", "b1")}, _bids("s1"), split="development"
    )
    variant = _outcomes(
        "v1", {"s1_paraphrase": _pred("s1_paraphrase", "warranted", "b1")},
        _bids("s1_paraphrase"), split="control",
    )
    with pytest.raises(ReportError, match="split_mismatch"):
        build_robustness_report(
            [(original, variant)], manifest=_manifest(_pair("s1")),
            gold=[_gold("s1", "warranted", "b1")], gold_sha256=GOLD_SHA256,
        )


def test_all_missing_predictions_report_undefined_precision() -> None:
    original = _outcomes("o", {}, _bids("s1"))
    variant = _outcomes("v", {}, _bids("s1_paraphrase"))
    report = build_robustness_report(
        [(original, variant)], manifest=_manifest(_pair("s1")),
        gold=[_gold("s1", "warranted", "b1")], gold_sha256=GOLD_SHA256,
    )
    row = report["transformations"]["claim_paraphrase"]["per_repeat"][0]
    assert row["n_gold_cohort"] == 1
    assert row["evidence_precision_before"] == {"numerator": 0, "denominator": 0, "value": None}
    assert row["evidence_precision_after"] == {"numerator": 0, "denominator": 0, "value": None}
    claim = row["claims"][0]
    assert claim["evidence_precision_before"] is None
    assert claim["evidence_precision_after"] is None
    # Scorer semantics elsewhere keep missing outcomes in real denominators.
    assert row["accuracy_before"] == {"numerator": 0, "denominator": 1, "value": 0.0}
    assert row["evidence_recall_before"] == {"numerator": 0, "denominator": 1, "value": 0.0}


def test_metrics_preserve_scorer_accuracy_and_exact_empty_evidence() -> None:
    gold = [_gold("s1", "insufficient")]
    original = _outcomes("o", {"s1": _pred("s1", "insufficient")}, _bids("s1"))
    variant = _outcomes(
        "v", {}, _bids("s1_paraphrase"), failures={"s1_paraphrase": "timeout"}
    )
    report = build_robustness_report(
        [(original, variant)], manifest=_manifest(_pair("s1")), gold=gold,
        gold_sha256=GOLD_SHA256,
    )
    row = report["transformations"]["claim_paraphrase"]["per_repeat"][0]
    before = score_predictions(gold, list(original.predictions.values()))
    after = score_predictions(gold, [], failures={"s1": "timeout"})
    assert row["accuracy_before"] == before["verdict"]["accuracy"] == {
        "numerator": 1, "denominator": 1, "value": 1.0,
    }
    assert row["accuracy_after"] == after["verdict"]["accuracy"] == {
        "numerator": 0, "denominator": 1, "value": 0.0,
    }
    for metric in ("precision", "recall"):
        assert row[f"evidence_{metric}_before"] == before["evidence"]["micro"][metric] == {
            "numerator": 0, "denominator": 0, "value": 1.0,
        }
        assert row["claims"][0][f"evidence_{metric}_before"] == 1.0
        assert row["claims"][0][f"evidence_{metric}_after"] is None
        assert after["evidence"]["micro"][metric]["value"] == 0.0
        assert row[f"evidence_{metric}_after"]["value"] is None

def test_manifest_rejects_duplicate_source_transformation() -> None:
    original = _outcomes("o", {"s1": _pred("s1", "warranted", "b1")}, _bids("s1"))
    variant = _outcomes(
        "v", {"s1_paraphrase": _pred("s1_paraphrase", "warranted", "b1")},
        _bids("s1_paraphrase", "s1_alt"),
    )
    manifest = _manifest(_pair("s1"), {**_pair("s1"), "variant_instance_id": "s1_alt"})
    with pytest.raises(ReportError, match="duplicate_transformation"):
        build_robustness_report(
            [(original, variant)], manifest=manifest,
            gold=[_gold("s1", "warranted", "b1")], gold_sha256=GOLD_SHA256,
        )


def test_publication_record_must_match_run_provenance(project: dict) -> None:
    directory = _write_run(project, "var-1", project["variants_path"], _variant_rows())
    path = directory / "run.json"
    data = json.loads(path.read_text())
    data["publication"]["inputs_sha256"] = "1" * 64
    data["final_fingerprint"] = final_fingerprint(data, data["publication"])
    path.write_text(json.dumps(data) + "\n", encoding="utf-8")
    with pytest.raises(DataValidationError, match="publication_mismatch"):
        _read_run(project, directory)


def test_selected_papers_must_match_loaded_inputs(project: dict) -> None:
    directory = _write_run(project, "var-1", project["variants_path"], _variant_rows())
    path = directory / "run.json"
    data = json.loads(path.read_text())
    data["identity"]["selected_papers"][0]["sha256"] = "2" * 64
    data["run_fingerprint"] = fingerprint(data["identity"])
    data["final_fingerprint"] = final_fingerprint(data, data["publication"])
    path.write_text(json.dumps(data) + "\n", encoding="utf-8")
    with pytest.raises(DataValidationError, match="selected_papers_mismatch"):
        _read_run(project, directory)


def test_manifest_variant_ids_must_not_collide_with_originals(project: dict) -> None:
    directory = _write_run(
        project, "orig-1", project["inputs_path"],
        [_prediction_row("c01", "warranted", "b003"), _prediction_row("c02", "overclaimed", "b004")],
    )
    manifest = {
        **project["manifest"],
        "c01": {**project["manifest"]["c01_paraphrase"], "variant_instance_id": "c01"},
    }
    with pytest.raises(DataValidationError, match="variant_in_originals"):
        _read_run(project, directory, manifest=manifest)
