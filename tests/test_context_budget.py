import json
import sys
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest

import run as runner
from src.baseline import (
    BASELINE_PROMPT,
    prediction_outcome,
    run_baseline,
)
from src.context import LocalTokenizerCounter, Utf8ByteCounter, block_payload
from src.llm import (
    Completion,
    FailureOutcome,
    FakeClient,
    OpenAIClient,
    PredictionOutcome,
    StageFailure,
    StageSuccess,
    stage_messages,
)
from src.paper_loader import Block, Claim, Paper, PaperInput
from src.retrieval import Retriever
from src.validation import Schemas


class WorstCaseBPE:
    """A byte-level tokenizer with the full byte alphabet and no merges."""

    method = "test_no_merges"

    def count(self, body):
        return len(body)


def expected_budget(
    prompt, payload, reserve, *, structured=True, framing=256, temperature=0
):
    envelope = {
        "model": "fake",
        "temperature": temperature,
        "max_tokens": reserve,
        "messages": [
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": json.dumps(
                    payload, separators=(",", ":"), ensure_ascii=False, sort_keys=True
                ),
            },
        ],
    }
    if structured:
        envelope["response_format"] = {"type": "json_object"}
    serialized = json.dumps(envelope, separators=(",", ":"), sort_keys=True)
    return len(serialized.encode()) + framing + reserve


@pytest.mark.parametrize("counter", [Utf8ByteCounter(), WorstCaseBPE()])
def test_serialized_budget_boundary_and_usage(counter):
    prompt = "Система 📚\t2026\n"
    payload = {
        "claim": "日本語 1234567\x00\x1f",
        "blocks": [{"bid": "b1", "text": 'π \t\r\n "\\' * 30}],
        "blind_assessment": {"confidence": 0.12345, "rationale_short": "α"},
        "preliminary": {"predicted_eids": ["b1"]},
    }
    reserve = 17
    limit = expected_budget(prompt, payload, reserve)
    client = FakeClient(["{}"])
    completion = Completion(client, 0, reserve, limit, counter=counter)
    result = completion.request(prompt, payload, stage="comparison")
    assert result.trace.content_calls == 1
    budget = result.trace.budget
    assert budget.method == counter.method
    assert (
        budget.limit_tokens,
        budget.input_tokens,
        budget.reserved_output_tokens,
    ) == (limit, limit - reserve, reserve)
    assert result.trace.context_bids == ("b1",)
    response = result.trace.response
    assert (
        response.prompt_tokens
        is response.completion_tokens
        is response.total_tokens
        is None
    )

    for smaller in (
        replace(completion, context_budget_tokens=limit - 1),
        replace(completion, max_tokens=reserve + 1),
    ):
        failure = smaller.request(prompt, payload, stage="comparison")
        assert isinstance(failure, StageFailure)
        assert failure.reason == "context_budget_exceeded"
        assert failure.trace.content_calls == 0
        assert failure.trace.context_bids == ()
        assert not failure.trace.budget.fits
    assert len(client.calls) == 1

    plain_limit = expected_budget(prompt, payload, reserve, structured=False)
    assert plain_limit < limit
    plain = replace(
        completion,
        client=FakeClient(["{}"]),
        context_budget_tokens=plain_limit,
        response_format_json=False,
    )
    assert plain.request(prompt, payload, stage="plain").trace.content_calls == 1


@pytest.mark.parametrize("fallback", [False, True])
def test_http_budget_at_exact_wire_boundary(fallback, monkeypatch):
    monkeypatch.setenv("SCIAUDIT_TEST_KEY", "offline-test")
    requests = []
    usage = {"prompt_tokens": 81, "completion_tokens": 7, "total_tokens": 88}

    def open_request(request, *, timeout):
        requests.append(request.data)
        return BytesIO(
            json.dumps(
                {
                    "model": "served-model",
                    "usage": usage,
                    "choices": [
                        {"message": {"content": "{}"}, "finish_reason": "stop"}
                    ],
                }
            ).encode()
        )

    client = OpenAIClient(
        backend="provider",
        model="requested-model",
        base_url="https://stub.invalid/v1",
        api_key_env="SCIAUDIT_TEST_KEY",
        supports_seed=not fallback,
        supports_json_mode=not fallback,
        allow_json_fallback=fallback,
        opener=open_request,
    )
    prompt = "Система 📚\t2026\n"
    payload = {"claim": "日本語", "blocks": [{"bid": "b1", "text": "π\n" * 30}]}
    reserve = 17
    client.complete(
        stage_messages(prompt, payload),
        temperature=0.25,
        max_tokens=reserve,
        seed=123,
        response_format_json=True,
    )
    (wire_body,) = requests
    envelope = json.loads(wire_body)
    assert envelope["model"] == "requested-model"
    assert envelope["temperature"] == 0.25
    assert envelope["max_tokens"] == reserve
    assert json.loads(envelope["messages"][1]["content"]) == payload
    assert envelope.get("seed") == (None if fallback else 123)
    assert envelope.get("response_format") == (
        None if fallback else {"type": "json_object"}
    )

    limit = len(wire_body) + 256 + reserve
    completion = Completion(client, 0.25, reserve, limit, seed=123)
    result = completion.request(prompt, payload, stage="comparison")
    assert isinstance(result, StageSuccess)
    assert requests == [wire_body, wire_body]
    assert result.trace.budget.input_tokens == len(wire_body) + 256
    assert result.trace.context_bids == ("b1",)
    for field, value in usage.items():
        assert getattr(result.trace.response, field) == value

    failure = replace(completion, context_budget_tokens=limit - 1).request(
        prompt, payload, stage="comparison"
    )
    assert failure.reason == "context_budget_exceeded"
    assert failure.trace.content_calls == 0
    assert requests == [wire_body, wire_body]


def test_framing_allowance_is_configurable(tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"framing_allowance_tokens": 37}', encoding="utf-8")
    logs = tmp_path / "logs"
    assert (
        runner.main(
            [
                "--method",
                "baseline",
                "--input",
                str(runner.EXAMPLE_INPUT),
                "--output",
                str(tmp_path / "predictions.jsonl"),
                "--log-dir",
                str(logs),
                "--config",
                str(path),
            ]
        )
        == 0
    )
    (trace_path,) = logs.glob("*/trace.jsonl")
    budget = json.loads(trace_path.read_text(encoding="utf-8"))["stages"][0]["trace"][
        "budget"
    ]
    assert budget["method"] == "utf8_byte_estimate"
    (example,) = runner.PaperLoader(runner.ROOT).load_inputs(runner.EXAMPLE_INPUT)
    payload = {
        "claim": example.claim.text,
        "blocks": block_payload(example.paper.blocks),
    }
    assert (
        budget["input_tokens"]
        == expected_budget(BASELINE_PROMPT, payload, 1024, framing=37, temperature=0.0)
        - 1024
    )


def test_local_counter_configuration_loads_verified_bytes(tmp_path, monkeypatch):
    path = tmp_path / "tokenizer.json"
    path.write_bytes(b"{}")
    calls = []

    class Tokenizer:
        @classmethod
        def from_str(cls, text):
            calls.append(text)
            return cls()

        def no_truncation(self):
            calls.append("no_truncation")

        def no_padding(self):
            calls.append("no_padding")

        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            return SimpleNamespace(ids=list(text.encode()))

    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=Tokenizer))
    monkeypatch.setenv("SCIAUDIT_CONTEXT_TOKENIZER", str(tmp_path / "ignored.json"))
    config = runner.Config(
        method="baseline",
        tokenizer_path=path,
        tokenizer_sha256=sha256(b"{}").hexdigest(),
    )
    prompt, payload, reserve = "λόγος", {"claim": "82\t%"}, 23
    limit = expected_budget(prompt, payload, reserve)
    client = FakeClient(["{}"])
    completion = Completion(client, 0, reserve, limit, counter=config.context_counter())
    assert isinstance(Completion(client, 0, reserve, limit).counter, Utf8ByteCounter)
    outcome = completion.request(prompt, payload, stage="test")
    assert outcome.trace.budget.method == "local_tokenizer_estimate"
    assert outcome.trace.budget.input_tokens + reserve == limit
    assert calls == ["{}", "no_truncation", "no_padding"]
    assert len(client.calls) == 1


@pytest.mark.parametrize(
    ("exists", "code"),
    [(False, "context_tokenizer_missing"), (True, "context_tokenizer_sha256_mismatch")],
)
def test_tokenizer_file_has_specific_config_errors(tmp_path, capsys, exists, code):
    path = tmp_path / "tokenizer.json"
    if exists:
        path.write_bytes(b"changed")
    settings = tmp_path / "run.json"
    settings.write_text(
        json.dumps(
            {
                "tokenizer_path": str(path),
                "tokenizer_sha256": sha256(b"expected").hexdigest(),
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "predictions.jsonl"
    assert (
        runner.main(
            [
                "--method",
                "baseline",
                "--input",
                str(runner.EXAMPLE_INPUT),
                "--output",
                str(output),
                "--config",
                str(settings),
                "--log-dir",
                str(tmp_path / "logs"),
            ]
        )
        == 1
    )
    assert capsys.readouterr().err.strip() == f"{path}: {code}"
    assert not output.exists()


def test_packing_settings_and_sources_enter_identity(tmp_path, monkeypatch):
    config = runner.Config(method="baseline")
    method = runner.METHODS["baseline"]

    def identity(settings):
        return runner.build_identity(settings, b"synthetic", method=method).algorithm

    original = identity(config)
    assert {
        "src/context.py",
        "src/llm.py",
        "src/baseline.py",
        "src/retrieval.py",
        "src/retrieval_lexical.py",
        "src/prep/lexical.py",
    } <= original.source_sha256.keys()
    assert (
        original.config_sha256
        != identity(replace(config, framing_allowance_tokens=37)).config_sha256
    )
    tokenizer = replace(
        config,
        tokenizer_path=tmp_path / "tokenizer.json",
        tokenizer_sha256=sha256(b"one").hexdigest(),
    )
    digest_changed = replace(tokenizer, tokenizer_sha256=sha256(b"two").hexdigest())
    assert identity(tokenizer).config_sha256 != identity(digest_changed).config_sha256
    before = identity(tokenizer)
    monkeypatch.setattr(LocalTokenizerCounter, "method", "changed_tokenizer_estimate")
    assert before.config_sha256 != identity(tokenizer).config_sha256


def test_real_local_tokenizer_file(tmp_path):
    tokenizers = pytest.importorskip(
        "tokenizers", reason="local tokenizer library absent"
    )
    path = tmp_path / "tokenizer.json"
    alphabet = tokenizers.pre_tokenizers.ByteLevel.alphabet()
    tokenizer = tokenizers.Tokenizer(
        tokenizers.models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[])
    )
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(
        add_prefix_space=False
    )
    tokenizer.enable_truncation(max_length=3)
    tokenizer.enable_padding(length=100)
    tokenizer.save(str(path))
    counter = LocalTokenizerCounter(path, sha256(path.read_bytes()).hexdigest())
    text = "π🧪 123456\t\r\n\x00"
    assert counter.count(text.encode()) == len(text.encode())


@pytest.fixture
def example():
    blocks = (
        Block("b001", "paragraph", "filler", section="needle"),
        Block("b002", "paragraph", "needle"),
        Block("b003", "paragraph", "needle " * 500),
        Block("b004", "paragraph", "needle"),
        Block("b005", "paragraph", "filler", section="needle"),
    )
    return PaperInput(
        Claim("example", "p1", "unused", "needle", source_location="PRIVATE_LOCATION"),
        Paper("p1", "PRIVATE_TITLE", blocks),
    )


@pytest.fixture
def searches(monkeypatch):
    calls = []
    retrieve = Retriever.retrieve

    def spy(self, paper, query, **kwargs):
        result = retrieve(self, paper, query, **kwargs)
        calls.append((self.config, paper, query, kwargs, result))
        return result

    monkeypatch.setattr(Retriever, "retrieve", spy)
    return calls


def run_at_budget(example, indices, *, evidence=("b002",), adjustment=0):
    answer = {
        "verdict": "warranted",
        "predicted_eids": evidence,
        "confidence": 0.9,
        "issue_tags": [],
        "rationale_short": "The synthetic result matches.",
    }
    blocks = tuple(example.paper.blocks[i] for i in indices)
    payload = {"claim": example.claim.text, "blocks": block_payload(blocks)}
    reserve = 17
    limit = expected_budget(BASELINE_PROMPT, payload, reserve) + adjustment
    client = FakeClient([json.dumps(answer)])
    completion = Completion(client, 0, reserve, limit, counter=WorstCaseBPE())
    outcome = run_baseline(example, completion, Schemas(Path("schemas")))
    return outcome, client, payload


def test_full_paper_at_boundary_bypasses_retriever(example, searches):
    outcome, client, expected = run_at_budget(example, range(5))
    assert isinstance(outcome, PredictionOutcome)
    assert searches == []
    ((_, user),) = client.calls
    assert json.loads(user.content) == expected
    assert (
        "PRIVATE_TITLE" not in user.content and "PRIVATE_LOCATION" not in user.content
    )
    trace = outcome.stages[0].trace
    assert trace.context_bids == tuple(block.bid for block in example.paper.blocks)
    assert (
        trace.budget.input_tokens + trace.budget.reserved_output_tokens
        == trace.budget.limit_tokens
    )


@pytest.mark.parametrize("indices", [(1,), (0, 1, 3)])
def test_overflow_uses_bm25_then_unscored_and_sends_document_order(
    example, searches, indices
):
    first, first_client, payload = run_at_budget(example, indices)
    second, second_client, _ = run_at_budget(example, indices)
    assert isinstance(first, PredictionOutcome)
    assert first == second
    assert first_client.calls == second_client.calls
    ((_, user),) = first_client.calls
    assert json.loads(user.content) == payload
    assert first.stages[0].trace.context_bids == tuple(
        b["bid"] for b in payload["blocks"]
    )
    assert len(searches) == 2
    for config, paper, query, kwargs, result in searches:
        assert (config.mode, config.metadata_weight) == ("bm25", 0)
        assert config.rerank is config.expand is False
        assert paper is example.paper and query == example.claim.text
        assert kwargs == {"top_k": len(paper.blocks)}
        assert result.indexed_blocks == len(paper.blocks)
        assert [c.block.bid for c in result.candidates] == ["b003", "b002", "b004"]
        assert result.candidates[1].score == result.candidates[2].score


@pytest.mark.parametrize(
    ("evidence", "reason"),
    [
        (("b004",), "reference_error"),
        (("unknown",), "reference_error"),
        (("b002", "b002"), "schema_error"),
    ],
)
def test_evidence_must_be_unique_and_present_in_this_call(example, evidence, reason):
    outcome, client, _ = run_at_budget(example, (1,), evidence=evidence)
    assert isinstance(outcome, FailureOutcome)
    assert outcome.reason == reason
    assert outcome.failure.trace.context_bids == ("b002",)
    assert outcome.failure.trace.content_calls == len(client.calls) == 1


@pytest.mark.parametrize(
    ("adjustment", "reason", "retrieval_calls"),
    [
        (0, "context_no_block_fits", 1),
        (-1, "context_budget_exceeded", 0),
    ],
)
def test_baseline_preflight_failures(
    example, searches, adjustment, reason, retrieval_calls
):
    outcome, client, _ = run_at_budget(example, (), adjustment=adjustment)
    assert isinstance(outcome, FailureOutcome)
    assert outcome.reason == reason
    trace = outcome.failure.trace
    assert trace.context_bids == ()
    assert not trace.budget.fits
    assert trace.content_calls == 0
    assert client.calls == []
    assert len(searches) == retrieval_calls


def test_blind_priority_is_independent_and_comparison_can_pin(example):
    blocks = example.paper.blocks
    prompt, claim, reserve = "Assess the evidence", {"claim": "needle"}, 17
    priority_bids = ("b004", "b002", "b003")
    blind_limit = expected_budget(
        prompt, {**claim, "blocks": block_payload((blocks[3],))}, reserve
    )
    client = FakeClient(["{}", "{}"])
    blind = Completion(client, 0, reserve, blind_limit, counter=WorstCaseBPE())
    for citation, position in (("b002", 1), ("b004", 3)):
        preliminary = {"predicted_eids": [citation]}
        blind_blocks = blind.fitting_blocks(
            prompt, claim, blocks, stage="blind", priority_bids=priority_bids
        )
        assert blind_blocks == (blocks[3],)
        blind.request(
            prompt,
            {**claim, "blocks": block_payload(blind_blocks)},
            stage="blind",
        )
        comparison_payload = {
            **claim,
            "preliminary": preliminary,
            "blind_assessment": {"reason": "result"},
        }
        comparison_limit = expected_budget(
            prompt,
            {**comparison_payload, "blocks": block_payload((blocks[position],))},
            reserve,
        )
        comparison = replace(blind, context_budget_tokens=comparison_limit)
        assert comparison.fitting_blocks(
            prompt,
            comparison_payload,
            blocks,
            stage="comparison",
            priority_bids=priority_bids,
            pinned_bids=(citation,),
        ) == (blocks[position],)
        failure = replace(
            comparison, context_budget_tokens=comparison_limit - 1
        ).fitting_blocks(
            prompt,
            comparison_payload,
            blocks,
            stage="comparison",
            priority_bids=priority_bids,
            pinned_bids=(citation,),
        )
        assert isinstance(failure, StageFailure)
        assert failure.reason == "context_budget_exceeded"
        assert failure.trace.context_bids == ()
        assert failure.trace.content_calls == 0
        assert failure.trace.budget.input_tokens + reserve == comparison_limit
    assert len(client.calls) == 2 and client.calls[0] == client.calls[1]


def test_completion_uses_only_payload_blocks_for_context_bids():
    payload = {
        "claim": "needle",
        "blocks": [{"bid": "b002", "text": "needle"}],
        "preliminary": {"predicted_eids": ["b003"]},
    }
    client = FakeClient([runner.EXAMPLE_ANSWER])
    completion = Completion(client, 0, 17, 4000)
    stage = completion.request("Compare.", payload, stage="comparison")
    assert stage.trace.context_bids == ("b002",)
    assert prediction_outcome("synthetic", stage, Schemas(Path("schemas"))).reason == (
        "reference_error"
    )
    with pytest.raises(TypeError, match="context_bids"):
        completion.request(
            "Compare.", payload, stage="comparison", context_bids=("b003",)
        )


def test_overflow_prefers_later_higher_ranked_block(searches):
    example = PaperInput(
        Claim("example", "p1", "unused", "needle"),
        Paper(
            "p1",
            "Synthetic",
            (
                Block("b001", "paragraph", "needle filler"),
                Block("b002", "paragraph", "needle needle"),
            ),
        ),
    )
    # Both blocks serialize to the same size and each fits alone.
    low, high = example.paper.blocks
    assert len(json.dumps(block_payload((low,)))) == len(
        json.dumps(block_payload((high,)))
    )
    outcome, client, expected = run_at_budget(example, (1,))
    (search,) = searches
    assert [c.block.bid for c in search[-1].candidates] == ["b002", "b001"]
    assert isinstance(outcome, PredictionOutcome)
    assert outcome.stages[0].trace.context_bids == ("b002",)
    ((_, user),) = client.calls
    assert json.loads(user.content) == expected
