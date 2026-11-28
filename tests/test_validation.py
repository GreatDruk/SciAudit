import json
from pathlib import Path

import pytest

from src.validation import (
    DataValidationError,
    Schemas,
    read_records,
    validate_references,
)

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "data" / "examples"
EVIDENCE = {
    "prediction": ("agent_raw.jsonl", "predicted_eids"),
    "annotation": ("manual.jsonl", "supporting_eids"),
    "review": ("reviews.jsonl", "suggested_eids"),
}


def example(kind: str, **updates: object) -> dict:
    filename, _ = EVIDENCE[kind]
    return {**json.loads((EXAMPLES / filename).read_bytes()), **updates}


def write_record(path: Path, data: dict) -> Path:
    path.write_text(json.dumps(data) + "\n", encoding="utf-8")
    return path


def test_jsonl_accepts_crlf_and_unicode_inside_strings(tmp_path: Path) -> None:
    path = tmp_path / "records.jsonl"
    text = "First\u2028second\u0085third"
    row = json.dumps({"text": text}, ensure_ascii=False)
    path.write_bytes(f"{row}\r\n{row}".encode("utf-8"))
    assert [
        (record.location, record.data["text"])
        for record in read_records(path, jsonl=True)
    ] == [
        (f"{path}:1", text),
        (f"{path}:2", text),
    ]


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (b'{"key": 1}\n{"key": 2, "key": 3}\n', "duplicate JSON key 'key'"),
        (b'{"outer": {"key": 1, "key": 2}}\n', "duplicate JSON key 'key'"),
        (rb'{"key": 1, "\u006bey": 2}', "duplicate JSON key 'key'"),
        (b'{}\n{"key": NaN}', "non-finite JSON number 'NaN'"),
        (b'{}\n{"key": Infinity}', "non-finite JSON number 'Infinity'"),
        (b'{}\n{"key": -Infinity}', "non-finite JSON number '-Infinity'"),
        (b'{}\n{"key": 1e999}', "non-finite JSON number '1e999'"),
        (b'{}\n{"key":}', "invalid JSON: Expecting value"),
        (b"{}\n[]", "expected a JSON object"),
        (b"{}\n\n", "invalid JSON: Expecting value"),
        (b'{}\n{"key": "\xff"}', "invalid UTF-8"),
    ],
)
def test_jsonl_read_rejects_invalid_rows_with_a_location(
    tmp_path: Path, content: bytes, expected: str
) -> None:
    path = tmp_path / "records.jsonl"
    path.write_bytes(content)
    line = 1 if b"\n" not in content.rstrip(b"\n") and content != b"{}\n\n" else 2
    with pytest.raises(DataValidationError) as caught:
        read_records(path, jsonl=True)
    assert str(caught.value).startswith(f"{path}:{line}")
    assert expected in str(caught.value)


def test_empty_dataset_is_valid_but_empty_paper_is_not(tmp_path: Path) -> None:
    path = tmp_path / "empty"
    path.touch()
    assert read_records(path, jsonl=True) == ()
    with pytest.raises(DataValidationError, match=r"empty:1:1: invalid JSON"):
        read_records(path, jsonl=False)


def test_multiline_paper_syntax_error_reports_its_line_and_column(
    tmp_path: Path,
) -> None:
    path = tmp_path / "paper.json"
    path.write_bytes(b'{\n  "paper_id": @\n}')
    with pytest.raises(DataValidationError, match=r"paper\.json:2:15: invalid JSON"):
        read_records(path, jsonl=False)


def test_teacher_integer_schema_accepts_an_integral_json_number(tmp_path: Path) -> None:
    path = tmp_path / "paper.json"
    path.write_text(
        '{"paper_id":"sample","title":"Test","blocks":[{"bid":"b001","kind":"text",'
        '"text":"Text","page":2.0}]}',
        encoding="utf-8",
    )
    (record,) = Schemas(ROOT / "schemas").read("paper", path)
    assert record.data["blocks"][0]["page"] == 2
    assert type(record.data["blocks"][0]["page"]) is int


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("verdict", "abstain"),
        ("verdict", "unwarranted"),
        ("issue_tags", ["invented"]),
        ("issue_tags", ["other", "other"]),
        ("issue_tags", "other"),
        ("confidence", -0.01),
        ("confidence", 1.01),
        ("confidence", True),
        ("confidence", "0.5"),
        ("predicted_eids", ["b003", "b003"]),
        ("predicted_eids", [3]),
    ],
)
def test_prediction_schema_reports_invalid_fields(
    tmp_path: Path, field: str, value: object
) -> None:
    path = write_record(
        tmp_path / "output.jsonl", example("prediction", **{field: value})
    )
    with pytest.raises(DataValidationError, match=rf"output\.jsonl:1: \$\.{field}\b"):
        Schemas(ROOT / "schemas").read("prediction", path)


@pytest.mark.parametrize("confidence", ["1.00000000000000000000001", "-1e-400"])
def test_confidence_ranges_do_not_round_invalid_values_into_bounds(
    tmp_path: Path, confidence: str
) -> None:
    path = tmp_path / "output.jsonl"
    data = example("prediction", confidence=None)
    path.write_text(
        json.dumps(data).replace('"confidence": null', f'"confidence": {confidence}'),
        encoding="utf-8",
    )
    with pytest.raises(DataValidationError, match=r"\$\.confidence"):
        Schemas(ROOT / "schemas").read("prediction", path)
