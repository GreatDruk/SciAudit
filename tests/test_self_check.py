"""Self-check stage: blind assessment, comparison and the disable switch."""

import json
import subprocess
import sys
from dataclasses import asdict

import pytest

import run as runner
from run import EXAMPLE_INPUT, ROOT, Config
from src.agent import run_agent
from src.llm import (
    Completion,
    FailureOutcome,
    FakeClient,
    LLMResponse,
    LLMTransportError,
    PredictionOutcome,
    StageFailure,
    StageSuccess,
)
from src.paper_loader import PaperLoader
from src.run_files import validate_outcome
from src.self_check import (
    ASSESSMENT_PROMPT,
    SELF_CHECK_PROMPT,
    comparison_stage,
    with_query_limit,
)
from src.validation import parse_json_object
from tests.test_agent_tracer import ANALYSIS, bm25

INSTANCE = "demo_01"
PRELIMINARY_MARK = "PRIVATE_MARK_PRELIMINARY"


def prediction(bid="b003", rationale="Table 1 reports 82.0% for Method Z on Dataset A.", **changes) -> str:
    data = {
        "verdict": "warranted",
        "predicted_eids": [bid],
        "confidence": 0.9,
        "issue_tags": [],
        "rationale_short": rationale,
    }
    return json.dumps({**data, **changes})


def assessment(**changes) -> str:
    return prediction(rationale="Table 1 supports the claim.", **changes)


def comparison(final=None, reason="Retained: the cited table row supports the claim.", queries=None) -> str:
    data = {
        "prediction": json.loads(final if final is not None else prediction()),
        "review_reason": reason,
    }
    if queries is not None:
        data["search_queries"] = queries
    return json.dumps(data)


def parsed(text: str) -> dict:
    return parse_json_object(text, location="test").data


@pytest.fixture
def loader() -> PaperLoader:
    return PaperLoader(ROOT)


@pytest.fixture
def example(loader: PaperLoader):
    (item,) = loader.load_inputs(EXAMPLE_INPUT)
    return item


def run(
    example,
    loader,
    answers,
    *,
    self_check=True,
    retriever=None,
    max_queries=4,
    max_tokens=1024,
    context_budget_tokens=32768,
):
    client = FakeClient(answers)
    completion = Completion(client, 0, max_tokens, context_budget_tokens)
    return (
        run_agent(
            example,
            completion,
            loader.schemas,
            retriever=retriever or bm25(),
            max_queries=max_queries,
            self_check=self_check,
        ),
        client,
    )


def journal(outcome) -> dict:
    return {
        "instance_id": outcome.instance_id,
        "stages": [asdict(stage) for stage in outcome.stages],
    }


def test_blind_assessment_receives_claim_and_candidates_without_preliminary(
    example, loader
) -> None:
    preliminary = prediction(rationale=PRELIMINARY_MARK)
    result, client = run(
        example,
        loader,
        [ANALYSIS, preliminary, assessment(), comparison(final=preliminary)],
    )
    assert isinstance(result, PredictionOutcome)
    assert [stage.trace.stage for stage in result.stages] == [
        "analysis",
        "retrieval",
        "verification",
        "self_check_assessment",
        "self_check_comparison",
    ]
    assert client.call_types == [
        "secondary_call",
        "main_call",
        "secondary_call",
        "secondary_call",
    ]
    assert len(client.calls) == 4

    blind_system, blind_user = client.calls[2]
    assert blind_system.content == ASSESSMENT_PROMPT
    blind = json.loads(blind_user.content)
    assert set(blind) == {"claim", "blocks"}
    assert PRELIMINARY_MARK not in blind_user.content
    assert not any("instance_id" in block for block in blind["blocks"])

    compare_system, compare_user = client.calls[3]
    assert compare_system.content == with_query_limit(SELF_CHECK_PROMPT, 4)
    compared = json.loads(compare_user.content)
    assert set(compared) == {"claim", "preliminary", "assessment", "blocks"}
    assert compared["preliminary"] == json.loads(preliminary)
    assert compared["assessment"] == json.loads(assessment())
    assert PRELIMINARY_MARK in compare_user.content

    assessment_trace = result.stages[3].trace
    comparison_trace = result.stages[4].trace
    assert assessment_trace.context_bids
    assert comparison_trace.context_bids
    assert set(assessment_trace.context_bids) == {
        block["bid"] for block in blind["blocks"]
    }


def test_blind_requests_are_byte_identical_when_only_preliminary_citations_vary(
    example, loader, monkeypatch
) -> None:
    sent = []
    send = FakeClient.send

    def capture(client, request, **kwargs):
        sent.append(request.body)
        return send(client, request, **kwargs)

    monkeypatch.setattr(FakeClient, "send", capture)

    def attempt(cited):
        preliminary = prediction(bid=cited, rationale="Shared rationale.")
        return run(
            example,
            loader,
            [
                ANALYSIS,
                preliminary,
                assessment(verdict="insufficient", predicted_eids=[]),
            ],
            max_tokens=100,
            context_budget_tokens=3328,
        )

    first, _ = attempt("b003")
    second, _ = attempt("b004")
    # This budget exercises blind packing. The comparison prompt and answers
    # already exceed it, so neither run sends a comparison request.
    assert len(sent) == 6
    assert all(isinstance(result.stages[3], StageSuccess) for result in (first, second))
    assert sent[2] == sent[5]
    candidates = {row["bid"] for row in first.stages[1].trace.candidates}
    assert set(first.stages[3].trace.context_bids) == {"b003", "b001"} < candidates
    assert "b004" in candidates
    assert "b003" in first.stages[2].trace.context_bids
    assert "b004" in second.stages[2].trace.context_bids


def test_comparison_rejects_extra_top_level_key(example, loader) -> None:
    reply = json.dumps({**json.loads(comparison()), "extra": "unexpected"})
    result = comparison_stage(
        example,
        parsed(prediction()),
        parsed(assessment()),
        example.paper.blocks,
        Completion(FakeClient([reply]), 0, 1024, 32768),
        loader.schemas,
        4,
    )
    assert isinstance(result, StageFailure)
    assert result.reason == "schema_error"
    assert result.trace.response.text == reply


def test_comparison_rejects_retrieved_bid_outside_its_context(example, loader) -> None:
    candidates = bm25().retrieve(
        example.paper,
        example.claim.text,
        subqueries=tuple(parsed(ANALYSIS)["search_queries"]),
    ).candidates
    blocks = tuple(candidate.block for candidate in candidates)
    assert "b004" in {block.bid for block in blocks}
    result = comparison_stage(
        example,
        parsed(prediction()),
        parsed(assessment()),
        blocks,
        Completion(FakeClient([comparison(final=prediction(bid="b004"))]), 0, 100, 4400),
        loader.schemas,
        4,
    )
    assert "b003" in result.trace.context_bids
    assert "b004" not in result.trace.context_bids
    assert isinstance(result, StageFailure)
    assert result.reason == "reference_error"


def test_comparison_retains_preliminary_and_records_reason(example, loader) -> None:
    preliminary = prediction()
    result, client = run(
        example, loader, [ANALYSIS, preliminary, assessment(), comparison(final=preliminary)]
    )
    assert isinstance(result, PredictionOutcome)
    trace = result.stages[4].trace
    assert trace.decision == "retain"
    assert trace.preliminary == parsed(preliminary)
    assert trace.final == trace.preliminary
    assert trace.review_reason == "Retained: the cited table row supports the claim."
    assert result.prediction.data == {**parsed(preliminary), "instance_id": INSTANCE}


def test_comparison_revises_verdict_evidence_and_rationale(example, loader) -> None:
    preliminary = prediction(bid="b004", rationale="Method Z reaches 82.0 percent accuracy.")
    revised = prediction(bid="b003", rationale="Table 1 reports 82.0% accuracy.")
    result, client = run(
        example,
        loader,
        [ANALYSIS, preliminary, assessment(), comparison(final=revised, reason="b003 states the value precisely.")],
    )
    assert isinstance(result, PredictionOutcome)
    trace = result.stages[4].trace
    assert trace.decision == "revise"
    assert trace.preliminary == parsed(preliminary)
    assert trace.final == parsed(revised)
    assert trace.review_reason == "b003 states the value precisely."
    assert result.prediction.data == {**parsed(revised), "instance_id": INSTANCE}
    # Revised evidence must exist in the deciding call's context.
    assert "b003" in trace.context_bids
    assert set(trace.final["predicted_eids"]) <= set(trace.context_bids)


def test_numeric_mismatch_is_diagnostic_and_revision_is_recorded(example, loader) -> None:
    preliminary = prediction(rationale="The result was 99%.")
    revised = prediction(
        verdict="insufficient",
        predicted_eids=[],
        rationale="The cited evidence does not resolve the claim.",
    )
    result, client = run(
        example,
        loader,
        [
            ANALYSIS,
            preliminary,
            assessment(),
            comparison(final=revised, reason="The preliminary rationale misstated a value."),
        ],
    )
    assert isinstance(result, PredictionOutcome)
    trace = result.stages[4].trace
    assert trace.decision == "revise"
    assert trace.review_reason == "The preliminary rationale misstated a value."
    assert trace.diagnostics["preliminary_rationale_numbers_absent"] == ["99%"]
    assert result.prediction.data["verdict"] == "insufficient"


def test_numeric_mismatch_alone_does_not_change_a_verdict(example, loader) -> None:
    mismatched = prediction(rationale="The result was 99%.")
    result, client = run(
        example,
        loader,
        [ANALYSIS, mismatched, assessment(), comparison(final=mismatched)],
    )
    assert isinstance(result, PredictionOutcome)
    trace = result.stages[4].trace
    assert trace.decision == "retain"
    assert trace.final["verdict"] == "warranted"
    assert result.prediction.data["verdict"] == "warranted"
    assert trace.diagnostics["final_rationale_numbers_absent"] == ["99%"]


def test_comparison_carries_a_validated_final_answer_with_refined_queries(
    example, loader
) -> None:
    revised = prediction(bid="b003", rationale="Table 1 reports 82.0% accuracy.")
    queries = ["Method Z accuracy table", "Baseline R comparison"]
    result, client = run(
        example,
        loader,
        [
            ANALYSIS,
            prediction(bid="b004", rationale="Restated."),
            assessment(),
            comparison(final=revised, reason="Primary evidence located.", queries=queries),
        ],
    )
    assert isinstance(result, PredictionOutcome)
    trace = result.stages[4].trace
    assert trace.search_queries == queries
    assert trace.final == parsed(revised)
    assert result.prediction.data == {**parsed(revised), "instance_id": INSTANCE}
    # This fixture has no additional candidates, so the comparison still answers.
    assert result.stages[-1].trace.stage == "iterative_retrieval"
    assert result.stages[-1].record.data["new_context_bids"] == []
    assert len(client.calls) == 4


@pytest.mark.parametrize(
    "queries",
    [
        ["x" * 513],
        ["Duplicate query", "duplicate query"],
        ["   "],
    ],
    ids=["over-long", "duplicate", "blank"],
)
def test_bounded_query_text_rejects_invalid_search_requests(
    example, loader, queries
) -> None:
    result, client = run(
        example,
        loader,
        [ANALYSIS, prediction(), assessment(), comparison(queries=queries)],
    )
    assert isinstance(result, FailureOutcome)
    assert result.reason == "schema_error"
    assert result.failure.trace.stage == "self_check_comparison"


def test_too_many_search_queries_fail_the_comparison(example, loader) -> None:
    result, client = run(
        example,
        loader,
        [ANALYSIS, prediction(), assessment(), comparison(queries=["a1", "a2", "a3"])],
        max_queries=2,
    )
    assert isinstance(result, FailureOutcome)
    assert result.reason == "schema_error"


def test_extra_nested_key_fails_with_raw_reply_retained(example, loader) -> None:
    reply = comparison(final=prediction(extra=1))
    result, client = run(
        example, loader, [ANALYSIS, prediction(), assessment(), reply]
    )
    assert isinstance(result, FailureOutcome)
    assert result.reason == "schema_error"
    trace = result.failure.trace
    assert trace.preliminary == parsed(prediction())
    assert trace.response.text == reply
    assert trace.content_calls == 1
    assert len(client.calls) == 4


@pytest.mark.parametrize(
    "reply, reason",
    [
        ('{"prediction": {},', "invalid_json"),
        ('{"prediction": {"verdict": "warranted"}, "review_reason": "x",}', "invalid_json"),
        (
            '{"verdict": "warranted", "predicted_eids": ["b003"], "confidence": 0.9,'
            ' "issue_tags": [], "rationale_short": "r", "review_reason": "x"}',
            "schema_error",
        ),
    ],
    ids=["malformed", "trailing-comma", "misplaced-keys"],
)
def test_malformed_and_misplaced_output_fail_without_structural_repairs(
    example, loader, reply, reason
) -> None:
    result, client = run(
        example, loader, [ANALYSIS, prediction(), assessment(), reply]
    )
    assert isinstance(result, FailureOutcome)
    assert result.reason == reason
    trace = result.failure.trace
    assert trace.repairs == ()
    assert trace.preliminary == parsed(prediction())
    assert trace.response.text == reply
    assert len(client.calls) == 4


@pytest.mark.parametrize(
    "wrap, repairs",
    [
        (lambda text: "```json\n" + text + "\n```", ("markdown_fence",)),
        (lambda text: "﻿" + text, ("bom",)),
        (lambda text: "﻿```json\n" + text + "\n```", ("bom", "markdown_fence")),
    ],
    ids=["fence", "bom", "bom-fence"],
)
def test_only_outer_fence_and_bom_repairs_are_logged(example, loader, wrap, repairs) -> None:
    final = prediction(bid="b003", rationale="Table 1 reports 82.0% accuracy.")
    reply = wrap(comparison(final=final, reason="Primary evidence located."))
    result, client = run(
        example, loader, [ANALYSIS, prediction(), assessment(), reply]
    )
    assert isinstance(result, PredictionOutcome)
    trace = result.stages[4].trace
    assert trace.repairs == repairs
    assert trace.response.text == reply
    assert result.prediction.data == {**parsed(final), "instance_id": INSTANCE}


def test_truncated_comparison_output_is_a_technical_failure(example, loader) -> None:
    truncated = LLMResponse(
        comparison(), model="fake", finish_reason="length"
    )
    result, client = run(
        example, loader, [ANALYSIS, prediction(), assessment(), truncated]
    )
    assert isinstance(result, FailureOutcome)
    assert result.reason == "truncated_response"
    assert result.failure.trace.preliminary == parsed(prediction())


@pytest.mark.parametrize("failing", ["assessment", "comparison"])
def test_transport_error_fails_instance_with_preliminary_kept(
    example, loader, failing
) -> None:
    answers = [ANALYSIS, prediction(), assessment(), comparison()]
    answers[2 if failing == "assessment" else 3] = LLMTransportError("down")
    result, client = run(example, loader, answers)
    assert isinstance(result, FailureOutcome)
    assert result.reason == "transport_error"
    assert result.failure.trace.preliminary == parsed(prediction())
    assert [stage.trace.stage for stage in result.stages][-1] == (
        "self_check_assessment" if failing == "assessment" else "self_check_comparison"
    )


@pytest.mark.parametrize(
    "stage, change, reason",
    [
        ("assessment", {"predicted_eids": ["b003", "b003"]}, "schema_error"),
        ("assessment", {"predicted_eids": ["b099"]}, "reference_error"),
        ("comparison", {"predicted_eids": ["b003", "b003"]}, "schema_error"),
        ("comparison", {"predicted_eids": ["b099"]}, "reference_error"),
    ],
    ids=["assessment-duplicate", "assessment-absent", "comparison-duplicate", "comparison-absent"],
)
def test_duplicate_or_absent_evidence_fails_deterministic_validation(
    example, loader, stage, change, reason
) -> None:
    broken = prediction(**change)
    answers = (
        [ANALYSIS, prediction(), broken]
        if stage == "assessment"
        else [ANALYSIS, prediction(), assessment(), comparison(final=broken)]
    )
    result, client = run(example, loader, answers)
    assert isinstance(result, FailureOutcome)
    assert result.reason == reason
    assert result.failure.trace.preliminary == parsed(prediction())


def test_uncited_preliminary_fails_before_any_self_check_request(
    example, loader
) -> None:
    uncited = prediction(predicted_eids=[])
    result, client = run(example, loader, [ANALYSIS, uncited])
    assert isinstance(result, FailureOutcome)
    assert result.reason == "reference_error"
    assert [stage.trace.stage for stage in result.stages] == [
        "analysis",
        "retrieval",
        "verification",
    ]
    assert len(client.calls) == 2


def test_disabled_self_check_sends_no_request_and_publishes_the_preliminary(
    example, loader
) -> None:
    preliminary = prediction()
    result, client = run(
        example, loader, [ANALYSIS, preliminary], self_check=False
    )
    assert isinstance(result, PredictionOutcome)
    assert len(client.calls) == 2
    assert [stage.trace.stage for stage in result.stages] == [
        "analysis",
        "retrieval",
        "verification",
    ]
    assert result.prediction.data == {**parsed(preliminary), "instance_id": INSTANCE}
    assert result.stages[-1].trace.context_bids


def test_disable_switch_is_a_cli_flag_and_run_identity_key(tmp_path) -> None:
    enabled = runner.build_identity(
        Config(method="agent", self_check=True), b"", method=runner.METHODS["agent"]
    )
    disabled = runner.build_identity(
        Config(method="agent", self_check=False), b"", method=runner.METHODS["agent"]
    )
    assert enabled.algorithm.config_sha256 != disabled.algorithm.config_sha256
    assert enabled.fingerprint != disabled.fingerprint

    result = subprocess.run(
        [
            sys.executable,
            "-B",
            str(ROOT / "run.py"),
            "--method",
            "agent",
            "--backend",
            "fake",
            "--input",
            str(EXAMPLE_INPUT),
            "--output",
            str(tmp_path / "predictions.jsonl"),
            "--log-dir",
            str(tmp_path / "logs"),
            "--retrieval",
            "bm25",
            "--no-self-check",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    (directory,) = (tmp_path / "logs").iterdir()
    manifest = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    assert manifest["config"]["self_check"] is False
    assert manifest["content_calls"] == 2


def test_self_check_journal_validates_full_and_failed_stage_sequences(
    example, loader
) -> None:
    bids = {INSTANCE: tuple(block.bid for block in example.paper.blocks)}
    validator = loader.schemas.validator("prediction")

    complete, _ = run(
        example, loader, [ANALYSIS, prediction(), assessment(), comparison()]
    )
    assert isinstance(complete, PredictionOutcome)
    assert (
        validate_outcome(
            INSTANCE,
            complete.prediction.data,
            journal(complete),
            bids,
            validator,
            "trace", settings=Config(method="agent").effective_snapshot(),
        )
        == 4
    )

    failed, _ = run(
        example,
        loader,
        [ANALYSIS, prediction(), assessment(), comparison(final=prediction(extra=1))],
    )
    assert isinstance(failed, FailureOutcome)
    published = {"instance_id": INSTANCE, "reason": failed.reason}
    assert (
        validate_outcome(
            INSTANCE, published, journal(failed), bids, validator, "trace", settings=Config(method="agent").effective_snapshot(),
        )
        == 4
    )


def test_comparison_prompt_states_the_enforced_reply_shape() -> None:
    assert "an object with exactly five fields" in SELF_CHECK_PROMPT
    assert "Add no other keys at either level" in SELF_CHECK_PROMPT
