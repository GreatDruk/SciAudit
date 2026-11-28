import json
from pathlib import Path

import pytest

from src.validation import DataValidationError, read_records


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
