import json
import sys
from collections.abc import Sequence
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from scripts import evaluate_retrieval as benchmark
from src.paper_loader import Block, Claim, Paper, PaperInput, PaperLoader
from src.retrieval import RetrievalConfig, Retriever
from src.retrieval_dense import FloatMatrix
from src.validation import DataValidationError, Record

EXAMPLES = benchmark.ROOT / "data/examples"


class LocalTestEncoder:
    def __init__(self, **kwargs: object) -> None:
        assert kwargs["local_files_only"] is True

    def encode_queries(self, texts: Sequence[str]) -> FloatMatrix:
        return np.ones((len(texts), 2), dtype=np.float32)

    def encode_passages(
        self, texts: Sequence[str]
    ) -> tuple[FloatMatrix, tuple[int, ...]]:
        return self.encode_queries(texts), tuple(range(len(texts)))


def test_benchmark_uses_real_cutoffs_and_reuses_warm_indexes() -> None:
    paper = Paper(
        "synthetic",
        "Latency",
        (
            Block("seed", "text", "latency latency latency", "Results", page=1),
            Block("adjacent", "text", "Test setup.", "Results", page=1),
            Block("other", "text", "Other work.", "Introduction", page=1),
            Block("second", "text", "latency", "Results", page=2),
            Block("third", "text", "latency with condition", "Results", page=3),
        ),
    )
    example = PaperInput(Claim("a", paper.paper_id, "test.json", "latency"), paper)
    next_example = replace(example, claim=replace(example.claim, instance_id="b"))
    config = RetrievalConfig(
        mode="bm25", expand=True, max_expansions=1, metadata_weight=0
    )
    report = benchmark.benchmark_configuration(
        Retriever(config), [example, next_example], {"a": ["adjacent"], "b": []}
    )
    assert report["cold_indexing"]["sample_count"] == 1
    assert report["by_cutoff"]["3"]["recall"]["value"] == 1
    assert report["by_cutoff"]["3"]["mrr"]["value"] == pytest.approx(1 / 3)
    assert report["by_cutoff"]["20"]["mrr"]["value"] == 0.25
    ranked = report["by_cutoff"]["3"]["per_instance"]["a"]["ranking"]
    assert [item["bid"] for item in ranked] == ["seed", "second", "adjacent"]
    assert [item["rank"] for item in ranked] == [1, 2, 3]
    assert all(isinstance(item["score"], float) for item in ranked)
    assert report["by_cutoff"]["3"]["per_paper"]["synthetic"]["recall"]["value"] == 1
    assert (
        report["by_cutoff"]["3"]["per_paper"]["synthetic"]["warm_retrieval"][
            "sample_count"
        ]
        == 2
    )
    for scores in report["by_cutoff"].values():
        assert scores["warm_retrieval"]["sample_count"] == 2
        assert scores["warm_retrieval"]["total_seconds"] >= 0
        assert scores["empty_gold_ids"] == ["b"]


def test_ablation_configurations_change_only_the_intended_features() -> None:
    configs = benchmark.configurations("cpu", None)
    base = RetrievalConfig(local_files_only=True)
    assert configs == {
        "bm25_only": replace(base, mode="bm25", metadata_weight=0),
        "dense_only": replace(base, mode="dense"),
        "hybrid_rrf": base,
        "hybrid_scientific": replace(base, rerank=True),
        "hybrid_scientific_expanded": replace(base, rerank=True, expand=True),
    }


def test_cohort_requires_gold_for_every_selected_instance() -> None:
    examples = PaperLoader(benchmark.ROOT).load_inputs(EXAMPLES / "inputs.jsonl")
    with pytest.raises(
        DataValidationError, match="missing final gold for development: demo_01"
    ):
        benchmark.select_cohort(examples, (), "development")


def test_development_excludes_melon_without_requiring_its_final_gold() -> None:
    loader = PaperLoader(benchmark.ROOT)
    (dev,) = loader.load_inputs(EXAMPLES / "inputs.jsonl")
    (gold,) = loader.schemas.read("annotation", EXAMPLES / "final_annotations.jsonl")
    control = PaperInput(
        replace(dev.claim, paper_id="melon", instance_id="control"),
        replace(dev.paper, paper_id="melon"),
    )
    selected, evidence = benchmark.select_cohort((dev, control), (gold,), "development")
    assert selected == [dev]
    assert evidence == {"demo_01": ["b003"]}
    with pytest.raises(
        DataValidationError, match="missing final gold for control: control"
    ):
        benchmark.select_cohort((dev, control), (gold,), "control")
    control_gold = Record("synthetic", {**gold.data, "instance_id": "control"})
    selected, evidence = benchmark.select_cohort(
        (dev, control), (gold, control_gold), "control"
    )
    assert selected == [control]
    assert evidence == {"control": ["b003"]}


def test_retrieval_cli_runs_all_ablations_on_teacher_examples(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("src.retrieval.E5Encoder", LocalTestEncoder)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_retrieval",
            "--gold",
            str(EXAMPLES / "final_annotations.jsonl"),
            "--inputs",
            str(EXAMPLES / "inputs.jsonl"),
        ],
    )
    assert benchmark.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["split"] == "development"
    assert report["instance_ids"] == ["demo_01"]
    assert len(report["results"]) == 5
    assert report["configuration"]["cutoffs"] == [1, 3, 5, 10, 20]
    assert (
        report["code"]["algorithm_sha256"]
        == benchmark.code_version(benchmark.ROOT)["algorithm_sha256"]
    )
    assert (
        report["data"]["inputs_sha256"]
        == sha256((EXAMPLES / "inputs.jsonl").read_bytes()).hexdigest()
    )
    assert (
        report["data"]["gold_sha256"]
        == sha256((EXAMPLES / "final_annotations.jsonl").read_bytes()).hexdigest()
    )
    paper = report["data"]["papers"]["data/examples/SYNTH_P01.json"]
    assert (
        paper["sha256"]
        == sha256((EXAMPLES / "SYNTH_P01.json").read_bytes()).hexdigest()
    )
    for result in report["results"].values():
        assert result["cold_indexing"]["sample_count"] == 1
        assert result["by_cutoff"]["20"]["precision"]["value"] == 0.05
        assert result["by_cutoff"]["20"]["complete_evidence_recall"]["value"] == 1


def test_control_cli_requires_development_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_retrieval",
            "--gold",
            "gold",
            "--inputs",
            "inputs",
            "--split",
            "control",
        ],
    )
    with pytest.raises(SystemExit) as error:
        benchmark.main()
    assert error.value.code == 2


def test_control_requires_unchanged_parameters_and_development_origin(
    tmp_path: Path,
) -> None:
    snapshot = benchmark.configuration_snapshot(benchmark.configurations("cpu", None))
    code = {"algorithm_sha256": "code", "git_commit": "old-commit"}
    data = {"papers_lock_sha256": "corpus", "gold_sha256": "dev-gold"}
    report = {
        "split": "development",
        "configuration": snapshot,
        "code": code,
        "data": data,
    }
    path = tmp_path / "development.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    benchmark.validate_development_report(
        path,
        snapshot,
        {**code, "git_commit": "new-commit"},
        {**data, "gold_sha256": "control-gold"},
    )
    with pytest.raises(DataValidationError, match="configuration differs"):
        benchmark.validate_development_report(
            path, {**snapshot, "cutoffs": [1, 3]}, code, data
        )
    with pytest.raises(DataValidationError, match="algorithm differs"):
        benchmark.validate_development_report(
            path, snapshot, {"algorithm_sha256": "changed"}, data
        )
    with pytest.raises(DataValidationError, match="corpus manifest differs"):
        benchmark.validate_development_report(
            path, snapshot, code, {"papers_lock_sha256": "changed"}
        )
    path.write_text(json.dumps({**report, "split": "control"}), encoding="utf-8")
    with pytest.raises(
        DataValidationError, match="expected a development benchmark report"
    ):
        benchmark.validate_development_report(path, snapshot, code, data)


def test_control_cli_only_searches_control_inputs(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    loader = PaperLoader(benchmark.ROOT)
    (dev,) = loader.load_inputs(EXAMPLES / "inputs.jsonl")
    (gold,) = loader.schemas.read("annotation", EXAMPLES / "final_annotations.jsonl")
    control = PaperInput(
        replace(dev.claim, paper_id="melon", instance_id="control"),
        replace(dev.paper, paper_id="melon"),
    )
    monkeypatch.setattr(PaperLoader, "load_inputs", lambda self, path: (dev, control))
    monkeypatch.setattr("src.retrieval.E5Encoder", LocalTestEncoder)
    gold_path = tmp_path / "gold.jsonl"
    gold_path.write_text(
        json.dumps({**gold.data, "instance_id": "control"}) + "\n", encoding="utf-8"
    )
    report_path = tmp_path / "development.json"
    data = benchmark.data_provenance(
        benchmark.ROOT,
        EXAMPLES / "inputs.jsonl",
        EXAMPLES / "final_annotations.jsonl",
        [dev],
    )
    report_path.write_text(
        json.dumps(
            {
                "split": "development",
                "code": benchmark.code_version(benchmark.ROOT),
                "data": data,
                "configuration": benchmark.configuration_snapshot(
                    benchmark.configurations("cpu", None)
                ),
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_retrieval",
            "--gold",
            str(gold_path),
            "--inputs",
            str(EXAMPLES / "inputs.jsonl"),
            "--split",
            "control",
            "--development-report",
            str(report_path),
        ],
    )
    assert benchmark.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["split"] == "control"
    assert report["paper_ids"] == ["melon"]
    assert report["instance_ids"] == ["control"]
    assert report["data"]["gold_sha256"] != data["gold_sha256"]
    for result in report["results"].values():
        assert [build["paper_id"] for build in result["cold_indexing"]["builds"]] == [
            "melon"
        ]
