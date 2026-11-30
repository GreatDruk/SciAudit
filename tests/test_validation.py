import json
from decimal import Decimal
from pathlib import Path

import pytest

from src.validation import (
    DataValidationError,
    Schemas,
    parse_json_object,
    read_records,
    validate_references,
    validate_schema,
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


@pytest.mark.parametrize("kind", EVIDENCE)
def test_reference_checks_for_valid_schema_records(tmp_path: Path, kind: str) -> None:
    _, field = EVIDENCE[kind]
    schema = Schemas(ROOT / "schemas")
    path = tmp_path / "results.jsonl"
    allowed = {"demo_01": {"b001", "b003"}, "other": {"b001", "b777"}}

    records = schema.read(
        kind, write_record(path, example(kind, **{field: ["b001", "b003"]}))
    )
    validate_references(kind, records, allowed)
    records = schema.read(kind, write_record(path, example(kind, **{field: ["b777"]})))
    with pytest.raises(DataValidationError, match=rf"results\.jsonl:1: {field}.*b777"):
        validate_references(kind, records, allowed)
    records = schema.read(
        kind, write_record(path, example(kind, instance_id="unknown"))
    )
    with pytest.raises(
        DataValidationError, match=r"results\.jsonl:1: unknown instance_id"
    ):
        validate_references(kind, records, allowed)


@pytest.mark.parametrize("kind", EVIDENCE)
def test_duplicate_result_instance_is_rejected_at_the_second_record(
    tmp_path: Path, kind: str
) -> None:
    path = tmp_path / "results.jsonl"
    path.write_text((json.dumps(example(kind)) + "\n") * 2, encoding="utf-8")
    records = Schemas(ROOT / "schemas").read(kind, path)
    with pytest.raises(
        DataValidationError, match=r"results\.jsonl:2: duplicate instance_id"
    ):
        validate_references(kind, records, {"demo_01": {"b003"}})


@pytest.mark.parametrize("kind", ["prediction", "annotation"])
@pytest.mark.parametrize(
    "verdict", ["warranted", "contradicted", "overclaimed", "insufficient"]
)
def test_evidence_requirements_are_semantic_not_schema_checks(
    tmp_path: Path, kind: str, verdict: str
) -> None:
    _, field = EVIDENCE[kind]
    path = write_record(
        tmp_path / "empty_evidence.jsonl", example(kind, verdict=verdict, **{field: []})
    )
    records = Schemas(ROOT / "schemas").read(kind, path)
    if verdict == "insufficient":
        validate_references(kind, records, {"demo_01": {"b003"}})
        with pytest.raises(DataValidationError, match="unknown instance_id"):
            validate_references(kind, records, {})
    else:
        with pytest.raises(DataValidationError, match=f"requires non-empty {field}"):
            validate_references(kind, records, {"demo_01": {"b003"}})


def test_review_may_omit_its_suggested_evidence(tmp_path: Path) -> None:
    path = write_record(
        tmp_path / "review.jsonl", example("review", suggested_verdict="warranted")
    )
    records = Schemas(ROOT / "schemas").read("review", path)
    validate_references("review", records, {"demo_01": {"b003"}})


@pytest.mark.parametrize(
    ("text", "diagnostic", "column"),
    [
        ('{"outer": {"key": 1, "key": 2}}', "invalid JSON: duplicate JSON key 'key'", None),
        ('{"key":}', "invalid JSON: Expecting value", 8),
        ("[]", "expected a JSON object", None),
        ('{"key": NaN}', "invalid JSON: non-finite JSON number 'NaN'", None),
        ('{"key": Infinity}', "invalid JSON: non-finite JSON number 'Infinity'", None),
        ('{"key": -Infinity}', "invalid JSON: non-finite JSON number '-Infinity'", None),
        ('{"key": 1e999}', "invalid JSON: non-finite JSON number '1e999'", None),
        ("", "invalid JSON: Expecting value", 1),
    ],
)
def test_text_and_jsonl_reject_the_same_invalid_records(
    tmp_path: Path, text: str, diagnostic: str, column: int | None
) -> None:
    path = tmp_path / "records.jsonl"
    path.write_text(f"{{}}\n{text}\n", encoding="utf-8")
    with pytest.raises(DataValidationError) as text_error:
        parse_json_object(text, location="model response")
    with pytest.raises(DataValidationError) as file_error:
        read_records(path, jsonl=True)
    text_location = "model response"
    file_location = f"{path}:2"
    if column is not None:
        text_location += f":1:{column}"
        file_location += f":{column}"
    assert str(text_error.value) == f"{text_location}: {diagnostic}"
    assert str(file_error.value) == f"{file_location}: {diagnostic}"


@pytest.mark.parametrize(
    ("literal", "number"),
    [("0.123456789012345678901", Decimal("0.123456789012345678901")), ("1.0", 1)],
)
def test_text_preserves_exact_numbers_through_validation(
    tmp_path: Path, literal: str, number: Decimal | int
) -> None:
    schemas = Schemas(ROOT / "schemas")
    data = example("prediction", confidence=None)
    text = json.dumps(data).replace('"confidence": null', f'"confidence": {literal}')
    path = tmp_path / "prediction.jsonl"
    path.write_text(text, encoding="utf-8")
    record = parse_json_object(text, location=f"{path}:1")
    validate_schema(schemas.validator("prediction"), record.data, record.location)
    assert (record,) == schemas.read("prediction", path)
    assert record.data["confidence"] == number
    assert type(record.data["confidence"]) is type(number)


def test_text_schema_rejection_is_distinct_from_parsing(tmp_path: Path) -> None:
    schemas = Schemas(ROOT / "schemas")
    path = tmp_path / "inputs.jsonl"
    data = json.loads((EXAMPLES / "inputs.jsonl").read_bytes())
    write_record(path, {**data, "predicted_eids": ["b003"]})
    record = parse_json_object(path.read_text(encoding="utf-8"), location=f"{path}:1")
    with pytest.raises(DataValidationError) as text_error:
        validate_schema(schemas.validator("input"), record.data, record.location)
    with pytest.raises(DataValidationError) as file_error:
        schemas.read("input", path)
    assert str(text_error.value) == str(file_error.value)
    assert str(text_error.value).startswith(f"{path}:1: $: Additional properties")
    assert "predicted_eids" in str(text_error.value)


def test_text_reports_exact_position_in_malformed_crlf_json() -> None:
    with pytest.raises(DataValidationError) as error:
        parse_json_object(
            '{\r\n  "first": 1,\r\n  "second": }\r\n', location="model response"
        )
    assert str(error.value) == "model response:3:13: invalid JSON: Expecting value"
