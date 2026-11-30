import json
import subprocess
import sys
from dataclasses import asdict, replace
from decimal import Decimal

import pytest

import run as runner
from run import EXAMPLE_ANSWER, EXAMPLE_INPUT, METHODS, ROOT, Config, RunPaths
from scripts.score import read_failures
from src.agent import ANALYSIS_PROMPT, VERIFICATION_PROMPT, run_agent
from src.self_check import with_query_limit
from src.llm import (
    Completion,
    FailureOutcome,
    FakeClient,
    LLMTransportError,
    PredictionOutcome,
    StageSuccess,
)
from src.paper_loader import Block, Claim, Paper, PaperInput, PaperLoader
from src.retrieval import RetrievalConfig, Retriever
from src.run_files import RunError, validate_outcome
from src.validation import Schemas
from tests.test_retrieval_dense import VectorEncoder

GOLD = ROOT / "data/examples/final_annotations.jsonl"

ANALYSIS = json.dumps(
    {
        "methods": ["Method Z"],
        "datasets": ["Dataset A"],
        "metrics": ["accuracy"],
        "numbers": ["82.0%"],
        "conditions": ["held-out evaluation split"],
        "comparison_direction": "Method Z above Baseline R",
        "scope": "Dataset A test split",
        "subclaims": ["Method Z reaches 82.0% accuracy"],
        "search_queries": ["Method Z accuracy", "Baseline R comparison"],
    }
)
ANALYSIS_DATA = json.loads(ANALYSIS)


@pytest.fixture
def loader() -> PaperLoader:
    return PaperLoader(ROOT)


@pytest.fixture
def example(loader: PaperLoader) -> PaperInput:
    (item,) = loader.load_inputs(EXAMPLE_INPUT)
    return item


def bm25(**changes) -> Retriever:
    settings = dict(
        mode="bm25",
        metadata_weight=0,
        rerank=False,
        expand=False,
        local_files_only=True,
    )
    config = RetrievalConfig(**{**settings, **changes})
    return Retriever(config)


def run(
    example: PaperInput,
    loader: PaperLoader,
    answers: list,
    *,
    retriever: Retriever | None = None,
    max_queries: int = 4,
    self_check: bool = False,
    **settings,
) -> tuple[PredictionOutcome | FailureOutcome, FakeClient]:
    client = FakeClient(answers)
    completion = Completion(
        client, settings.pop("temperature", 0), settings.pop("max_tokens", 1024),
        settings.pop("context_budget_tokens", 32768), **settings
    )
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


def payloads(client: FakeClient) -> list[dict]:
    return [json.loads(messages[1].content) for messages in client.calls]


def test_analysis_sees_only_claim_text_and_verification_gets_analysis_and_rules(
    example, loader
) -> None:
    sentinels = {
        "source_location": "PRIVATE_LOCATION",
        "claim_type": "PRIVATE_TYPE",
        "scope": "PRIVATE_SCOPE",
        "paper_id": "PRIVATE_PAPER",
        "article_path": "PRIVATE_PATH",
        "instance_id": "PRIVATE_ID",
    }
    example = replace(example, claim=replace(example.claim, **sentinels))
    result, client = run(example, loader, [ANALYSIS, EXAMPLE_ANSWER])
    assert isinstance(result, PredictionOutcome)
    assert result.instance_id == "PRIVATE_ID"
    assert client.call_types == ["secondary_call", "main_call"]
    assert len(client.calls) == 2

    (analysis_system, analysis_user), (verification_system, verification_user) = (
        client.calls
    )
    assert analysis_system.content == with_query_limit(ANALYSIS_PROMPT, 4)
    assert (analysis_system.role, analysis_user.role) == ("system", "user")
    assert set(json.loads(analysis_user.content)) == {"claim"}
    assert json.loads(analysis_user.content)["claim"] == example.claim.text
    assert all(
        value not in analysis_user.content for value in sentinels.values()
    )

    assert verification_system.content == VERIFICATION_PROMPT
    verification = json.loads(verification_user.content)
    assert set(verification) == {"claim", "analysis", "blocks"}
    assert verification["claim"] == example.claim.text
    assert verification["analysis"] == ANALYSIS_DATA
    assert all(value not in verification_user.content for value in sentinels.values())
    assert not any("instance_id" in block for block in verification["blocks"])

    for rule in (
        "warranted: primary evidence supports the original claim at its stated scope and strength.",
        "overclaimed: the evidence supports a narrower or weaker statement",
        "contradicted: relevant data directly conflict",
        "insufficient: after searching and analyzing the supplied blocks",
        "conditions and comparison direction",
        "relative changes versus percentage points",
        "rounding, strict and non-strict bounds, quantifiers, and the scope and strength",
        "A restatement in the Abstract, Introduction or Conclusion is not sufficient by itself.",
        "Do not assume results from a plot whose data are unavailable.",
        "Cite only supplied bids.",
        "primary results, tables, measurements and analyses over restatements",
        "same-run analysis",
    ):
        assert rule in verification_system.content


def test_stage_traces_cover_models_retrieval_and_context(example, loader) -> None:
    result, client = run(example, loader, [ANALYSIS, EXAMPLE_ANSWER])
    assert isinstance(result, PredictionOutcome)
    analysis, retrieval, verification = result.stages
    assert [stage.trace.stage for stage in result.stages] == [
        "analysis",
        "retrieval",
        "verification",
    ]
    assert isinstance(analysis, StageSuccess)
    assert analysis.record.data == ANALYSIS_DATA
    assert analysis.trace.content_calls == 1
    assert analysis.trace.call_type == "secondary_call"

    log = retrieval.record.data
    assert retrieval.trace.content_calls == 0
    assert [query["is_primary"] for query in log["queries"]] == [True, False, False]
    assert [query["text"] for query in log["queries"]] == [
        example.claim.text,
        *ANALYSIS_DATA["search_queries"],
    ]
    assert [round(query["weight"], 6) for query in log["queries"]] == [0.6, 0.2, 0.2]
    assert log["config"]["mode"] == "bm25"
    assert log["config"]["top_k"] == 10
    assert log["config"]["cache_dir"] is None
    assert log["indexed_blocks"] == len(example.paper.blocks)
    assert [candidate["rank"] for candidate in log["candidates"]] == list(
        range(1, len(log["candidates"]) + 1)
    )
    assert all(
        {"bid", "score", "rrf_score", "matches", "scientific", "expansion"}
        <= candidate.keys()
        for candidate in log["candidates"]
    )
    assert set(log["timings"]) == {
        "index_seconds",
        "bm25_seconds",
        "dense_seconds",
        "fusion_seconds",
        "rerank_seconds",
        "expansion_seconds",
    }
    payload = payloads(client)[1]
    assert tuple(block["bid"] for block in payload["blocks"]) == verification.trace.context_bids
    assert verification.trace.context_bids
    assert verification.trace.content_calls == 1
    assert sum(stage.trace.content_calls for stage in result.stages) == 2


def test_expansion_provenance_is_logged(loader) -> None:
    paper = Paper(
        "P",
        "Paper",
        (
            Block("b000", "text", "alpha result five percent", "Results"),
            Block("b001", "text", "supporting discussion", "Results"),
            Block("b002", "text", "beta unrelated", "Methods"),
            Block("b003", "text", "gamma unrelated", "Methods"),
        ),
    )
    example = PaperInput(Claim("demo_x", "P", "paper.json", "alpha result five percent"), paper)
    retriever = bm25(expand=True, top_k=3)
    result, _ = run(example, loader, [ANALYSIS, EXAMPLE_ANSWER.replace("b003", "b000")], retriever=retriever)
    assert isinstance(result, PredictionOutcome)
    candidates = result.stages[1].record.data["candidates"]
    expanded = [candidate for candidate in candidates if candidate["expansion"]]
    assert expanded
    assert expanded[0]["expansion"]["seed_bid"] == "b000"
    assert expanded[0]["expansion"]["reason"] == "adjacent_prose"


class SpyRetriever(Retriever):
    def __init__(self, config: RetrievalConfig, encoder=None) -> None:
        super().__init__(config, encoder=encoder)
        self.calls: list[tuple[str, tuple[str, ...], int | None]] = []

    def retrieve(self, paper, query, *, subqueries=(), top_k=None):
        self.calls.append((query, tuple(subqueries), top_k))
        return super().retrieve(paper, query, subqueries=subqueries, top_k=top_k)


def test_one_retriever_is_reused_and_validated_subqueries_are_forwarded(
    example, loader
) -> None:
    retriever = SpyRetriever(RetrievalConfig(mode="bm25", metadata_weight=0, rerank=False, top_k=4))
    outcomes, cache_hits = [], []
    for instance_id in ("demo_01", "demo_02"):
        claim = replace(example.claim, instance_id=instance_id)
        result, _ = run(
            replace(example, claim=claim),
            loader,
            [ANALYSIS, EXAMPLE_ANSWER],
            retriever=retriever,
        )
        assert isinstance(result, PredictionOutcome)
        outcomes.append(result)
        cache_hits.append(result.stages[1].record.data["cache_hit"])
    expected = (example.claim.text, tuple(ANALYSIS_DATA["search_queries"]), 4)
    assert retriever.calls == [expected, expected]
    assert cache_hits == [False, True]
    assert outcomes[0].instance_id == "demo_01"
    assert outcomes[1].instance_id == "demo_02"


def mutate(drop=(), **changes) -> str:
    data = {**ANALYSIS_DATA, **changes}
    for name in drop:
        data.pop(name)
    return json.dumps(data)


@pytest.mark.parametrize(
    ("analysis", "max_queries"),
    [
        (mutate(search_queries=["a", "b", "c", "d", "e"]), 4),
        (mutate(search_queries=["same", "same"]), 4),
        (mutate(search_queries=["valid", "   "]), 4),
        (mutate(methods=[["not", "a", "string"]]), 4),
        (mutate(methods=[" "]), 4),
        (mutate(drop=("scope",)), 4),
        (mutate(search_queries=["a", "b"]), 1),
    ],
)
def test_malformed_analysis_fails_before_retrieval_or_verification(
    example, loader, analysis, max_queries
) -> None:
    result, client = run(
        example, loader, [analysis], max_queries=max_queries
    )
    assert isinstance(result, FailureOutcome)
    assert result.reason == "schema_error"
    assert len(client.calls) == 1
    (stage,) = result.stages
    assert stage.trace.stage == "analysis"
    assert stage.trace.content_calls == 1


def test_invalid_analysis_json_is_a_stage_failure(example, loader) -> None:
    result, client = run(example, loader, ['{"methods":'])
    assert isinstance(result, FailureOutcome)
    assert result.reason == "invalid_json"
    assert len(client.calls) == 1
    assert result.failure.trace.stage == "analysis"


def test_analysis_transport_failure_is_stage_specific(example, loader) -> None:
    result, client = run(example, loader, [LLMTransportError("timed out", transport_attempts=1)])
    assert isinstance(result, FailureOutcome)
    assert result.reason == "transport_error"
    assert len(client.calls) == 1
    assert result.failure.trace.stage == "analysis"


class LongQueryEncoder(VectorEncoder):
    def encode_queries(self, texts):
        raise ValueError("query 1 exceeds E5's 508-token payload limit")


def test_over_long_query_is_a_retrieval_failure(example, loader) -> None:
    retriever = Retriever(RetrievalConfig(mode="dense", top_k=3), encoder=LongQueryEncoder())
    result, client = run(example, loader, [ANALYSIS], retriever=retriever)
    assert isinstance(result, FailureOutcome)
    assert result.reason == "invalid_query"
    assert len(client.calls) == 1
    retrieval = result.stages[-1]
    assert retrieval.trace.stage == "retrieval"
    assert retrieval.trace.content_calls == 0
    assert [stage.trace.stage for stage in result.stages] == ["analysis", "retrieval"]


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ('{"verdict":', "invalid_json"),
        (EXAMPLE_ANSWER.replace("warranted", "supported"), "schema_error"),
        (EXAMPLE_ANSWER.replace("b003", "missing"), "reference_error"),
        (EXAMPLE_ANSWER.replace('["b003"]', "[]"), "reference_error"),
    ],
)
def test_invalid_verification_stops_before_any_further_stage(
    example, loader, answer, reason
) -> None:
    result, client = run(example, loader, [ANALYSIS, answer])
    assert isinstance(result, FailureOutcome)
    assert result.reason == reason
    assert len(client.calls) == 2
    verification = result.stages[-1]
    assert verification.trace.stage == "verification"
    assert [stage.trace.stage for stage in result.stages] == [
        "analysis",
        "retrieval",
        "verification",
    ]


def test_verification_context_is_budgeted_to_ranked_candidates(example, loader) -> None:
    result, client = run(
        example,
        loader,
        [ANALYSIS, EXAMPLE_ANSWER],
        context_budget_tokens=3200,
        max_tokens=100,
    )
    assert isinstance(result, PredictionOutcome)
    retrieval, verification = result.stages[1:]
    ranked = [candidate["bid"] for candidate in retrieval.record.data["candidates"]]
    assert verification.trace.context_bids == (ranked[0],)
    assert set(verification.trace.context_bids) < set(ranked)
    payload = payloads(client)[1]
    assert [block["bid"] for block in payload["blocks"]] == [ranked[0]]


def test_max_queries_must_be_positive(example, loader) -> None:
    with pytest.raises(ValueError, match="max_queries"):
        run(example, loader, [ANALYSIS], max_queries=0)


def journal(outcome) -> dict:
    return {
        "instance_id": outcome.instance_id,
        "stages": [asdict(stage) for stage in outcome.stages],
    }


def test_agent_journal_shape_accepts_and_checks_stage_sequence(example, loader) -> None:
    result, _ = run(example, loader, [ANALYSIS, EXAMPLE_ANSWER])
    assert isinstance(result, PredictionOutcome)
    bids = {
        example.claim.instance_id: tuple(block.bid for block in example.paper.blocks)
    }
    validator = loader.schemas.validator("prediction")
    assert (
        validate_outcome(
            example.claim.instance_id,
            result.prediction.data,
            journal(result),
            bids,
            validator,
            "trace",
            settings=Config(method="agent", self_check=False).effective_snapshot(),
        )
        == 2
    )
    broken = journal(result)
    broken["stages"] = broken["stages"][1:]
    with pytest.raises(RunError, match="invalid_checkpoint_trace"):
        validate_outcome(
            example.claim.instance_id,
            result.prediction.data,
            broken,
            bids,
            validator,
            "trace",
            settings=Config(method="agent", self_check=False).effective_snapshot(),
        )


def test_agent_journal_shape_accepts_a_stage_failure(example, loader) -> None:
    result, _ = run(example, loader, ['{"methods":[]}'])
    assert isinstance(result, FailureOutcome)
    bids = {
        example.claim.instance_id: tuple(block.bid for block in example.paper.blocks)
    }
    published = {"instance_id": example.claim.instance_id, "reason": result.reason}
    assert (
        validate_outcome(
            example.claim.instance_id,
            published,
            journal(result),
            bids,
            loader.schemas.validator("prediction"),
            "trace",
            settings=Config(method="agent", self_check=False).effective_snapshot(),
        )
        == 1
    )


def test_agent_cli_publishes_a_stage_failure(tmp_path) -> None:
    paths = RunPaths(
        EXAMPLE_INPUT,
        tmp_path / "predictions.jsonl",
        tmp_path / "predictions.failures.jsonl",
        tmp_path / "logs",
    )
    config = Config(
        method="agent",
        retrieval=RetrievalConfig(mode="bm25", metadata_weight=0, rerank=False),
    )
    assert (
        runner.run(config, paths, client=FakeClient(['{"methods":[]}'])) == 1
    )
    assert paths.predictions.read_bytes() == b""
    assert read_failures(paths.failures) == {"demo_01": "schema_error"}
    (directory,) = paths.log_dir.iterdir()
    manifest = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    assert (manifest["written"], manifest["failed"], manifest["content_calls"]) == (0, 1, 1)
    trace = json.loads((directory / "trace.jsonl").read_text(encoding="utf-8"))
    assert [stage["trace"]["stage"] for stage in trace["stages"]] == ["analysis"]


def cli(script: str, *args) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", ROOT / script, *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def score(paths: RunPaths) -> dict:
    result = cli(
        "scripts/score.py",
        "--inputs", str(paths.inputs),
        "--gold", str(GOLD),
        "--pred", str(paths.predictions),
        "--failures", str(paths.failures),
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_agent_cli_validates_scores_and_traces_two_calls(tmp_path) -> None:
    paths = RunPaths(
        EXAMPLE_INPUT,
        tmp_path / "predictions.jsonl",
        tmp_path / "predictions.failures.jsonl",
        tmp_path / "logs",
    )
    result = cli(
        "run.py",
        "--method", "agent",
        "--backend", "fake",
        "--input", str(paths.inputs),
        "--output", str(paths.predictions),
        "--log-dir", str(paths.log_dir),
        "--retrieval", "bm25",
        "--top-k", "4",
        "--no-self-check",
    )
    assert result.returncode == 0, result.stderr
    assert paths.predictions.read_bytes().count(b"\n") == 1
    (prediction,) = Schemas(ROOT / "schemas").read("prediction", paths.predictions)
    assert prediction.data["confidence"] == Decimal("0.9")
    assert paths.failures.read_bytes() == b""

    validation = cli(
        "scripts/validate.py",
        "--kind", "prediction",
        "--path", str(paths.predictions),
        "--inputs", str(paths.inputs),
    )
    assert validation.returncode == 0, validation.stderr
    assert "OK (1 records)" in validation.stdout
    report = score(paths)
    assert report["verdict"]["accuracy"] == {"numerator": 1, "denominator": 1, "value": 1}
    assert report["evidence"]["exact_set_match"]["value"] == 1

    (directory,) = paths.log_dir.iterdir()
    manifest = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    assert manifest["method"] == "agent"
    assert manifest["content_calls"] == 2
    trace = json.loads((directory / "trace.jsonl").read_text(encoding="utf-8"))
    assert [stage["trace"]["stage"] for stage in trace["stages"]] == [
        "analysis",
        "retrieval",
        "verification",
    ]
    assert trace["stages"][1]["record"]["data"]["config"]["mode"] == "bm25"
    assert trace["stages"][1]["record"]["data"]["config"]["top_k"] == 4
    assert trace["stages"][2]["trace"]["context_bids"]


def test_method_declaration_fingerprints_agent_prompts() -> None:
    assert set(METHODS["agent"].prompts) == {
        "analysis",
        "verification",
        "self_check_assessment",
        "self_check_comparison",
        "final_verification",
    }
    identity = runner.build_identity(
        Config(method="agent"), b"", method=METHODS["agent"]
    )
    assert set(identity.algorithm.prompt_sha256) == {
        "analysis",
        "verification",
        "self_check_assessment",
        "self_check_comparison",
        "final_verification",
    }
    assert runner.Config(method="agent").agent_max_queries == 4
    assert runner.Config(method="agent").self_check is True


def test_journal_stages_are_bound_to_the_method(example, loader) -> None:
    result, _ = run(example, loader, [ANALYSIS, EXAMPLE_ANSWER])
    bids = {
        example.claim.instance_id: tuple(block.bid for block in example.paper.blocks)
    }
    validator = loader.schemas.validator("prediction")

    def check(trace, method):
        return validate_outcome(
            example.claim.instance_id, result.prediction.data, trace, bids, validator, "trace",
            settings=Config(method=method, self_check=False).effective_snapshot(),
        )

    lone = journal(result)
    lone["stages"] = lone["stages"][2:]
    lone["stages"][0]["trace"]["stage"] = "baseline"
    assert check(lone, "baseline") == 1
    doubled = journal(result)
    doubled["stages"][2]["trace"]["context_bids"] *= 2
    for trace, method in ((lone, "agent"), (journal(result), "baseline"), (doubled, "agent")):
        with pytest.raises(RunError, match="invalid_checkpoint_trace"):
            check(trace, method)


@pytest.mark.parametrize("limit", (1, 4))
def test_query_limit_is_stated_in_the_prompt(example, loader, limit) -> None:
    _, client = run(example, loader, [ANALYSIS, EXAMPLE_ANSWER], max_queries=limit)
    system = client.calls[0][0].content
    assert f"at most {limit} entries in search_queries" in system
