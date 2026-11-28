import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = Path("data/examples")
SCRIPT = ROOT / "scripts" / "validate.py"


def run_validation(
    *args: str | Path, cwd: Path = ROOT
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, args)],
        cwd=cwd,
        capture_output=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )


@pytest.mark.parametrize(
    ("kind", "name"),
    [
        ("paper", "SYNTH_P01.json"),
        ("input", "inputs.jsonl"),
        ("prediction", "agent_raw.jsonl"),
        ("annotation", "manual.jsonl"),
        ("review", "reviews.jsonl"),
    ],
)
def test_cli_accepts_the_teacher_examples(kind: str, name: str) -> None:
    arguments = (
        ["--inputs", str(EXAMPLES / "inputs.jsonl")]
        if kind not in {"input", "paper"}
        else []
    )
    result = run_validation("--kind", kind, "--path", EXAMPLES / name, *arguments)
    assert (result.returncode, result.stdout.strip(), result.stderr) == (
        0,
        "OK (1 records)",
        "",
    )


def test_cli_can_resolve_project_articles_from_another_directory(
    tmp_path: Path,
) -> None:
    result = run_validation(
        "--kind", "input", "--path", ROOT / EXAMPLES / "inputs.jsonl", cwd=tmp_path
    )
    assert (result.returncode, result.stdout.strip()) == (0, "OK (1 records)")


def test_cli_reports_the_invalid_reference(tmp_path: Path) -> None:
    source = json.loads((ROOT / EXAMPLES / "agent_raw.jsonl").read_bytes())
    source["predicted_eids"] = ["unknown"]
    path = tmp_path / "prediction.jsonl"
    path.write_text(json.dumps(source) + "\n", encoding="utf-8")
    result = run_validation(
        "--kind", "prediction", "--path", path, "--inputs", EXAMPLES / "inputs.jsonl"
    )
    assert result.returncode == 1
    assert f"{path}:1: predicted_eids contains unknown bid(s)" in result.stderr
    assert "unknown" in result.stderr
    assert not result.stdout


def test_cli_reports_duplicate_bids_in_an_explicit_paper_file(tmp_path: Path) -> None:
    paper = json.loads((ROOT / EXAMPLES / "SYNTH_P01.json").read_bytes())
    paper["blocks"][1]["bid"] = paper["blocks"][0]["bid"]
    path = tmp_path / "paper.json"
    path.write_text(json.dumps(paper), encoding="utf-8")
    result = run_validation("--kind", "paper", "--path", path)
    assert result.returncode == 1
    assert "duplicate bid 'b001'" in result.stderr


@pytest.mark.parametrize("kind", ["prediction", "annotation", "review"])
def test_cli_requires_inputs_for_referential_validation(kind: str) -> None:
    result = run_validation("--kind", kind, "--path", EXAMPLES / "agent_raw.jsonl")
    assert result.returncode == 2
    assert f"--inputs is required for {kind}" in result.stderr


def test_cli_accepts_an_empty_result_without_claiming_completeness(
    tmp_path: Path,
) -> None:
    path = tmp_path / "empty.jsonl"
    path.touch()
    result = run_validation(
        "--kind", "prediction", "--path", path, "--inputs", EXAMPLES / "inputs.jsonl"
    )
    assert (result.returncode, result.stdout.strip(), result.stderr) == (
        0,
        "OK (0 records)",
        "",
    )
