"""Offline coverage of the refined retrieval handoff and its terminal paths."""

import json
from dataclasses import replace

import pytest

import run as runner
from scripts.score import read_failures
from src.agent import run_agent
from src.iterative import FINAL_VERIFICATION_PROMPT
from src.llm import Completion, FailureOutcome, FakeClient, PredictionOutcome
from src.paper_loader import Block, Claim, Paper, PaperInput
from src.retrieval import (
    QueryMatch,
    RetrievalCandidate,
    RetrievalConfig,
    RetrievalQuery,
    RetrievalResult,
    RetrievalTimings,
)
from src.retrieval_structure import ExpansionLink
from src.run_files import RunError, safe_trace, validate_outcome
from src.validation import Schemas
from tests.test_agent_tracer import ANALYSIS, cli, payloads, score
from tests.test_self_check import assessment, comparison, journal, parsed, prediction

QUERIES = ["alternative condition", "primary results"]
FIRST = ("b003", "b001", "b002", "b004", "b005")
PRELIMINARY = prediction("b002")
ASSESSMENT = prediction("b003")
FALLBACK = prediction("b004", rationale="The comparison supports the original scope.")
FINAL = prediction("b006", rationale="The refined search located the primary result.")
INSUFFICIENT = prediction(
    verdict="insufficient", predicted_eids=[],
    rationale="The available blocks do not include the requested experimental condition.",
)


class SearchSpy:
    config = RetrievalConfig(mode="bm25", top_k=5)

    def __init__(self, rankings):
        self.rankings = iter(rankings)
        self.calls = []

    def retrieve(self, paper, query, *, subqueries=(), top_k=None):
        self.calls.append((paper, query, tuple(subqueries), top_k))
        keys = next(self.rankings)
        if isinstance(keys, ValueError):
            raise keys
        candidates = tuple(
            RetrievalCandidate(
                paper.blocks_by_bid[bid],
                score=1000 * len(self.calls) if bid == "b005" else 0.01,
                rrf_score=0.01,
                matches=(QueryMatch(0, 0.01, rank, None, None),),
                expansion=(
                    ExpansionLink("b006", "adjacent_prose") if bid == "b003" and query == QUERIES[0]
                    else None
                ),
            )
            for rank, bid in enumerate(keys, 1)
        )
        queries = (RetrievalQuery(query, 1.0, True),)
        return RetrievalResult(
            candidates, queries, "bm25", len(paper.blocks), 0,
            len(self.calls) > 1, RetrievalTimings(),
        )


@pytest.fixture
def example():
    paper = Paper(
        "P", "Synthetic paper",
        tuple(Block(f"b{i:03}", "text", f"Evidence block {i}.", "Results") for i in range(1, 8)),
    )
    return PaperInput(Claim("demo_01", "P", "paper.json", "Method Z reaches 82.0%."), paper)


@pytest.fixture
def schemas():
    return Schemas(runner.ROOT / "schemas")


def request(fallback=FALLBACK, queries=QUERIES):
    reply = json.loads(comparison(final=fallback, queries=queries))
    if fallback is None:
        del reply["prediction"]
    return json.dumps(reply)


def run(example, schemas, rankings, reply, *, final=FINAL, budget=32768, counter=None, **options):
    retriever = SearchSpy(rankings)
    client = FakeClient([ANALYSIS, PRELIMINARY, ASSESSMENT, reply, final])
    settings = {} if counter is None else {"counter": counter}
    outcome = run_agent(
        example, Completion(client, 0, 100, budget, **settings), schemas,
        retriever=retriever, **options,
    )
    return outcome, client, retriever


def check_trace(outcome, example, schemas, trace=None, **limits):
    result = (
        outcome.prediction.data if isinstance(outcome, PredictionOutcome)
        else {"instance_id": outcome.instance_id, "reason": outcome.reason}
    )
    return validate_outcome(
        outcome.instance_id, result, trace or journal(outcome),
        {outcome.instance_id: example.paper.blocks_by_bid}, schemas.validator("prediction"),
        "test", settings=runner.Config(method="agent", **limits).effective_snapshot(),
    )


@pytest.mark.parametrize("fallback", [FALLBACK, None, prediction("b007")])
def test_refined_primary_queries_search_full_paper_and_fuse_ranks(example, schemas, fallback):
    outcome, client, retriever = run(
        example, schemas, [FIRST, ("b006", "b003", "b005"), ("b003", "b006")],
        request(fallback),
    )
    assert isinstance(outcome, PredictionOutcome)
    assert outcome.prediction.data == {**parsed(FINAL), "instance_id": "demo_01"}
    assert len(client.calls) == check_trace(outcome, example, schemas) == 5
    assert all(paper is example.paper for paper, *_ in retriever.calls)
    assert [call[1:] for call in retriever.calls[1:]] == [(query, (), 5) for query in QUERIES]
    comparison_stage, retrieval, verification = outcome.stages[-3:]
    assert comparison_stage.trace.preliminary == parsed(PRELIMINARY)
    assert comparison_stage.trace.final == (parsed(FALLBACK) if fallback == FALLBACK else None)
    assert [search["queries"] for search in retrieval.trace.searches] == [
        [{"text": query, "weight": 1.0, "is_primary": True}] for query in QUERIES
    ]
    merged = retrieval.trace.candidates
    assert [row["bid"] for row in merged] == ["b003", "b006", "b005", "b001", "b002", "b004"]
    best = merged[0]
    assert [(row["round"], row["search_index"], row["rank"]) for row in best["provenance"]] == [
        (1, 0, 1), (2, 0, 2), (2, 1, 1),
    ]
    assert best["provenance"][1]["expansion"] == {"reason": "adjacent_prose", "seed_bid": "b006"}
    assert best["rrf_score"] == pytest.approx(2 / 61 + 1 / 62)
    assert client.calls[-1][0].content == FINAL_VERIFICATION_PROMPT
    assert [block["bid"] for block in payloads(client)[-1]["blocks"]] == list(verification.trace.context_bids)
    assert verification.trace.context_bids == tuple(f"b{i:03}" for i in range(1, 7))
    safe = safe_trace(journal(outcome), {"demo_01": example.paper.blocks_by_bid})
    assert QUERIES[0] not in json.dumps(safe)
    assert safe["stages"][-1]["context_bids"] == list(verification.trace.context_bids)


@pytest.mark.parametrize(
    "options, rankings, expected_searches",
    [
        ({"iterative_retrieval": False}, [FIRST], 0),
        ({"max_iterations": 0}, [FIRST], 0),
        ({"max_content_calls": 4}, [FIRST], 0),
        ({}, [FIRST, ("b003",), ()], 2),
    ],
    ids=["disabled", "iteration-exhausted", "call-cap-exhausted", "no-new-block"],
)
@pytest.mark.parametrize(
    "fallback, reason",
    [(FALLBACK, None), (None, "schema_error"), (prediction("b006"), "reference_error")],
    ids=["valid", "absent", "outside-comparison"],
)
def test_search_terminal_paths_use_only_the_same_comparison_answer(
    example, schemas, options, rankings, expected_searches, fallback, reason,
):
    outcome, client, retriever = run(example, schemas, rankings, request(fallback), **options)
    settings = {
        {"max_iterations": "agent_max_iterations", "max_content_calls": "agent_max_content_calls"}.get(key, key): value
        for key, value in options.items()
    }
    assert len(client.calls) == check_trace(outcome, example, schemas, **settings) == 4
    assert len(retriever.calls) == 1 + expected_searches
    assert outcome.stages[4].trace.preliminary == parsed(PRELIMINARY)
    if expected_searches and reason is None:
        # No new block: nothing was packed for a final request.
        assert outcome.stages[-1].record.data == {"new_context_bids": []}
    if reason is None:
        assert isinstance(outcome, PredictionOutcome)
        assert outcome.prediction.data == {**parsed(FALLBACK), "instance_id": "demo_01"}
    else:
        assert isinstance(outcome, FailureOutcome)
        assert outcome.reason == reason


def test_no_request_does_not_search_again(example, schemas):
    outcome, client, retriever = run(example, schemas, [FIRST], request(queries=[]))
    assert isinstance(outcome, PredictionOutcome)
    assert len(client.calls) == 4
    assert len(retriever.calls) == 1


@pytest.mark.parametrize("cap", range(4))
def test_call_cap_is_checked_at_every_initial_dispatch(example, schemas, cap):
    outcome, client, _ = run(example, schemas, [FIRST], request(), max_content_calls=cap)
    assert isinstance(outcome, FailureOutcome)
    assert outcome.reason == "content_call_limit"
    assert outcome.failure.trace.content_calls == 0
    assert len(client.calls) == check_trace(outcome, example, schemas, agent_max_content_calls=cap) == cap


@pytest.mark.parametrize(
    "answer, reason",
    [(INSUFFICIENT, None), ('{"verdict":', "invalid_json"), (prediction("b007"), "reference_error")],
    ids=["scientifically-inconclusive", "malformed", "outside-final-context"],
)
def test_final_verification_respects_the_answering_context(example, schemas, answer, reason):
    outcome, client, _ = run(example, schemas, [FIRST, ("b006",), ()], request(), final=answer)
    assert len(client.calls) == check_trace(outcome, example, schemas) == 5
    assert outcome.stages[-1].trace.stage == "final_verification"
    assert "b007" not in outcome.stages[-1].trace.context_bids
    if reason is None:
        assert isinstance(outcome, PredictionOutcome)
        assert outcome.prediction.data["verdict"] == "insufficient"
        assert outcome.prediction.data["rationale_short"] == parsed(INSUFFICIENT)["rationale_short"]
    else:
        assert isinstance(outcome, FailureOutcome)
        assert outcome.reason == reason


def with_long_block(example, bid):
    paper = Paper(
        example.paper.paper_id, example.paper.title,
        tuple(replace(block, text="x" * 12000) if block.bid == bid else block for block in example.paper.blocks),
    )
    return replace(example, paper=paper)


def test_budget_preserves_citations_and_initial_priority_before_fused_rank(example, schemas):
    example = with_long_block(example, "b005")
    outcome, client, _ = run(
        example, schemas, [FIRST, ("b005", "b006"), ("b005", "b006")],
        request(), budget=6500,
    )
    assert isinstance(outcome, PredictionOutcome)
    assert len(client.calls) == 5
    retrieval, verification = outcome.stages[-2:]
    assert retrieval.trace.candidates[0]["bid"] == "b005"
    assert set(retrieval.record.data["pinned_bids"]) == {"b001", "b002", "b003", "b004"}
    assert verification.trace.context_bids == ("b001", "b002", "b003", "b004", "b006")
    assert verification.trace.budget.fits


@pytest.mark.parametrize("fallback", [FALLBACK, None, prediction("b006")])
def test_new_block_that_does_not_fit_uses_terminal_fallback(example, schemas, fallback):
    example = with_long_block(example, "b006")
    outcome, client, retriever = run(
        example, schemas, [FIRST, ("b006",), ()], request(fallback), budget=6500,
    )
    assert len(client.calls) == check_trace(outcome, example, schemas) == 4
    assert len(retriever.calls) == 3
    if fallback == FALLBACK:
        assert isinstance(outcome, PredictionOutcome)
        assert outcome.prediction.data == {**parsed(FALLBACK), "instance_id": "demo_01"}
        assert outcome.stages[-1].record.data["new_context_bids"] == []
    else:
        assert isinstance(outcome, FailureOutcome)
        assert outcome.reason == ("schema_error" if fallback is None else "reference_error")


def test_encoder_query_error_is_technical_and_completed_search_is_logged(example, schemas):
    outcome, client, retriever = run(
        example, schemas, [FIRST, ("b006",), ValueError("E5 query exceeds its token limit")],
        request(),
    )
    assert isinstance(outcome, FailureOutcome)
    assert outcome.reason == "invalid_query"
    assert len(client.calls) == check_trace(outcome, example, schemas) == 4
    assert len(retriever.calls) == 3
    assert outcome.failure.trace.searches[0]["candidates"][0]["bid"] == "b006"
    assert outcome.failure.trace.searches[1]["reason"] == "invalid_query"


def test_final_context_budget_failure_is_technical_even_with_valid_fallback(example, schemas):
    class TightFinalBudget:
        method = "test"

        def count(self, body):
            if b"Decide the final verdict" in body and b"b002" in body:
                return 6500
            return len(body)

    outcome, client, _ = run(
        example, schemas, [FIRST, ("b006",), ()], request(),
        budget=6500, counter=TightFinalBudget(),
    )
    assert isinstance(outcome, FailureOutcome)
    assert outcome.reason == "context_budget_exceeded"
    assert outcome.failure.trace.stage == "final_verification"
    assert len(client.calls) == check_trace(outcome, example, schemas) == 4


def test_analysis_query_length_is_validated_before_search(example, schemas):
    analysis = json.loads(ANALYSIS)
    analysis["search_queries"] = ["x" * 513]
    client = FakeClient([json.dumps(analysis)])
    retriever = SearchSpy([])
    outcome = run_agent(
        example, Completion(client, 0, 100, 32768), schemas, retriever=retriever,
    )
    assert isinstance(outcome, FailureOutcome)
    assert outcome.reason == "schema_error"
    assert len(client.calls) == 1
    assert not retriever.calls


def test_journal_requires_a_request_and_real_new_context_for_final_verification(example, schemas):
    outcome, _, _ = run(example, schemas, [FIRST, ("b006",), ()], request())
    assert isinstance(outcome, PredictionOutcome)
    trace = journal(outcome)
    trace["stages"][4]["trace"]["search_queries"] = []
    with pytest.raises(RunError, match="invalid_checkpoint_trace"):
        check_trace(outcome, example, schemas, trace)
    trace = journal(outcome)
    trace["stages"][5]["record"]["data"]["new_context_bids"] = ["b007"]
    with pytest.raises(RunError, match="invalid_checkpoint_trace"):
        check_trace(outcome, example, schemas, trace)


@pytest.mark.parametrize(
    "flags, configured, resolved, expected_calls",
    [
        (["--no-self-check"], {}, {"self_check": False, "iterative_retrieval": True}, 2),
        (["--no-iterative-retrieval"], {}, {"self_check": True, "iterative_retrieval": False}, 4),
        (
            ["--agent-max-iterations", "0", "--agent-max-content-calls", "4"],
            {"agent_max_iterations": 1, "agent_max_content_calls": 5},
            {"agent_max_iterations": 0, "agent_max_content_calls": 4}, 4,
        ),
    ],
)
def test_cli_ablation_and_limits_are_resolved_and_fingerprinted(tmp_path, flags, configured, resolved, expected_calls):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(configured))
    result = cli(
        "run.py", "--method", "agent", "--split", "synthetic", "--retrieval", "bm25",
        "--input", str(runner.EXAMPLE_INPUT), "--output", str(tmp_path / "predictions.jsonl"),
        "--log-dir", str(tmp_path / "logs"), "--config", str(config_path), *flags,
    )
    assert result.returncode == 0, result.stderr
    (log_dir,) = (tmp_path / "logs").iterdir()
    manifest = json.loads((log_dir / "run.json").read_text())
    assert manifest["content_calls"] == expected_calls
    assert all(manifest["effective_config"][key] == value for key, value in resolved.items())
    default = runner.Config(method="agent")
    default_id = runner.build_identity(default, b"", method=runner.METHODS["agent"])
    for key, value in resolved.items():
        if getattr(default, key) != value:
            variant = runner.build_identity(
                replace(default, **{key: value}), b"", method=runner.METHODS["agent"],
            )
            assert default_id.algorithm.config_sha256 != variant.algorithm.config_sha256


@pytest.mark.parametrize("final, expected_rc", [("valid", 0), ("malformed", 1)])
def test_full_run_publishes_refined_outcome_and_reopens_it(tmp_path, monkeypatch, final, expected_rc):
    paths = runner.RunPaths(
        runner.EXAMPLE_INPUT, tmp_path / "predictions.jsonl", tmp_path / "failures.jsonl", tmp_path / "logs",
    )
    spy = SearchSpy([("b003", "b001"), ("b004",), ("b002",)])
    monkeypatch.setattr(runner, "Retriever", lambda config: spy)
    config = runner.Config(method="agent", retrieval=spy.config)
    client = FakeClient([
        ANALYSIS, prediction(), assessment(), request(prediction()),
        prediction() if final == "valid" else '{"verdict":',
    ])
    assert runner.run(config, paths, client=client) == expected_rc
    (directory,) = paths.log_dir.iterdir()
    manifest = json.loads((directory / "run.json").read_text())
    assert manifest["content_calls"] == len(client.calls) == 5
    if expected_rc:
        assert read_failures(paths.failures) == {"demo_01": "invalid_json"}
        assert paths.predictions.read_bytes() == b""
    else:
        validation = cli(
            "scripts/validate.py", "--kind", "prediction", "--path", str(paths.predictions),
            "--inputs", str(paths.inputs),
        )
        assert validation.returncode == 0, validation.stderr
        assert score(paths)["verdict"]["accuracy"]["value"] == 1
    resumed = replace(paths, log_dir=directory, resume=True)
    unused = FakeClient([])
    assert runner.run(config, resumed, client=unused) == expected_rc
    assert not unused.calls


def test_more_than_one_extra_iteration_is_refused(example, schemas):
    with pytest.raises(ValueError, match="agent_max_iterations"):
        runner.Config(method="agent", agent_max_iterations=2)
    with pytest.raises(ValueError, match="max_iterations"):
        run(example, schemas, (("b001",),), request(FALLBACK), max_iterations=2)
