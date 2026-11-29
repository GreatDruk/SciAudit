import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.score import read_failures
from src.validation import DataValidationError

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "data/examples/final_annotations.jsonl"
PREDICTIONS = ROOT / "data/examples/agent_raw.jsonl"
INPUTS = ROOT / "data/examples/inputs.jsonl"


def run_score(
    *args: str | Path, pred: Path = PREDICTIONS
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            ROOT / "scripts/score.py",
            "--gold",
            GOLD,
            "--pred",
            pred,
            *args,
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("with_inputs", [False, True])
def test_score_teacher_examples(with_inputs: bool) -> None:
    result = run_score(*(["--inputs", INPUTS] if with_inputs else []))
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["verdict"]["accuracy"]["value"] == 1
    assert report["evidence"]["exact_set_match"]["value"] == 1
    assert list(report["per_paper"]) == (["SYNTH_P01"] if with_inputs else [])


def test_score_cli_checks_evidence_references(tmp_path: Path) -> None:
    bad_path = tmp_path / "bad-prediction.jsonl"
    data = json.loads(PREDICTIONS.read_text(encoding="utf-8"))
    data["predicted_eids"] = ["does-not-exist"]
    bad_path.write_text(json.dumps(data) + "\n", encoding="utf-8")
    result = run_score("--inputs", INPUTS, pred=bad_path)
    assert result.returncode == 1
    assert not result.stdout
    assert "unknown bid(s)" in result.stderr


def test_score_cli_distinguishes_explicit_technical_failure(tmp_path: Path) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.touch()
    failures = tmp_path / "failures.jsonl"
    failures.write_text(
        '{"instance_id":"demo_01","reason":"timeout"}\n', encoding="utf-8"
    )
    result = run_score("--failures", failures, "--inputs", INPUTS, pred=empty)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["verdict"]["technical_failure_count"] == 1
    assert report["verdict"]["accuracy"]["denominator"] == 1
    assert report["per_instance"][0]["failure_reason"] == "timeout"


@pytest.mark.parametrize(
    ("lines", "message"),
    [
        ('{"instance_id":"id","reason":" "}\n', "non-empty"),
        ('{"instance_id":"id","reason":0}\n', "non-empty"),
        ('{"instance_id":"id","reason":"timeout"}\n' * 2, "duplicate instance_id"),
    ],
)
def test_failure_log_rejects_malformed_or_duplicate_rows(
    tmp_path: Path, lines: str, message: str
) -> None:
    path = tmp_path / "failures.jsonl"
    path.write_text(lines, encoding="utf-8")
    with pytest.raises(DataValidationError, match=message):
        read_failures(path)
