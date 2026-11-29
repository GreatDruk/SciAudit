from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import pytest

from src.paper_loader import Block, Paper
from src.retrieval import RetrievalConfig, Retriever, reciprocal_rank_fusion
from src.retrieval_dense import FloatMatrix


class ConstantEncoder:
    def encode_queries(self, texts: Sequence[str]) -> FloatMatrix:
        return np.ones((len(texts), 2), dtype=np.float32)

    def encode_passages(
        self, texts: Sequence[str]
    ) -> tuple[FloatMatrix, tuple[int, ...]]:
        return self.encode_queries(texts), tuple(range(len(texts)))


def test_rrf_counts_one_based_ranks_and_missing_candidates() -> None:
    actual = reciprocal_rank_fusion([((1, 0), 1), ((0, 2), 1), ((), 1)])
    assert actual == pytest.approx({0: 1 / 62 + 1 / 61, 1: 1 / 61, 2: 1 / 62})
    assert reciprocal_rank_fusion([]) == {}
    assert reciprocal_rank_fusion([((0, 0, 1), 0.4)], constant=4) == pytest.approx(
        {0: 0.4 / 5, 1: 0.4 / 6}
    )


def test_aspects_are_ranked_independently_and_share_a_bounded_budget() -> None:
    paper = Paper(
        "id",
        "Example",
        (
            Block("b1", "text", "model accuracy"),
            Block("b2", "text", "dataset construction"),
            Block("b3", "text", "hardware latency"),
        ),
    )
    retriever = Retriever(RetrievalConfig(mode="bm25"))
    result = retriever.retrieve(
        paper,
        "model accuracy",
        subqueries=(
            "",
            "DATASET construction",
            " dataset\nconstruction ",
            "model accuracy",
            "latency",
        ),
    )
    assert [query.weight for query in result.queries] == pytest.approx([0.6, 0.2, 0.2])
    assert [query.is_primary for query in result.queries] == [True, False, False]
    assert [candidate.block.bid for candidate in result.candidates] == [
        "b1",
        "b2",
        "b3",
    ]
    assert [candidate.matches[0].query_index for candidate in result.candidates] == [
        0,
        1,
        2,
    ]
    assert result.candidates[0].matches[0].bm25_rank == 1
    assert result.candidates[0].rrf_score == pytest.approx(0.6 / 61)


def test_sparse_mode_never_creates_an_embedding_encoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_if_loaded(*args: object, **kwargs: object) -> None:
        pytest.fail("Sparse retrieval tried to load a dense model")

    monkeypatch.setattr("src.retrieval.E5Encoder", fail_if_loaded)
    block = Block("b1", "text", "benchmark data")
    retriever = Retriever(RetrievalConfig(mode="bm25"))
    result = retriever.retrieve(Paper("id", "Example", (block,)), "benchmark")
    assert result.candidates[0].block is block
    assert result.candidates[0].matches[0].dense_score is None
    assert result.passage_chunks == 0


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_ties_and_limits_are_deterministic(mode: str) -> None:
    paper = Paper(
        "id",
        "Example",
        tuple(Block(bid, "text", "same text") for bid in ("z", "a", "b")),
    )
    retriever = Retriever(RetrievalConfig(mode=mode), encoder=ConstantEncoder())
    first = retriever.retrieve(paper, "same", top_k=2)
    second = retriever.retrieve(paper, "same", top_k=2)
    assert first.candidates == second.candidates
    assert [c.block.bid for c in first.candidates] == ["z", "a"]
    assert [c.score for c in first.candidates] == sorted(
        (c.score for c in first.candidates), reverse=True
    )
    assert retriever.retrieve(paper, "same", top_k=0).candidates == ()
    with pytest.raises(ValueError, match="top_k"):
        retriever.retrieve(paper, "same", top_k=-1)


def test_empty_results_and_subqueries_without_a_primary_query() -> None:
    paper = Paper("id", "Example", (Block("z", "text", "benchmark"),))
    retriever = Retriever(RetrievalConfig(mode="bm25"))
    assert retriever.retrieve(paper, " \n", subqueries=(" ",)).candidates == ()
    assert retriever.retrieve(paper, "absent").candidates == ()
    assert retriever.retrieve(replace(paper, blocks=()), "benchmark").candidates == ()
    result = retriever.retrieve(
        paper, "", subqueries=(" benchmark", "Benchmark", "unmatched")
    )
    assert [query.weight for query in result.queries] == [0.5, 0.5]
    assert [query.is_primary for query in result.queries] == [False, False]
    assert len(result.candidates) == 1


def test_whitespace_changes_do_not_change_sparse_or_hybrid_order() -> None:
    blocks = (
        Block("model", "text", "Net-5 has 90% accuracy on Data-X."),
        Block("other", "text", "Other model latency is −1 ms."),
    )
    paper = Paper("id", "Example", blocks)
    variant = replace(
        paper,
        blocks=(
            replace(blocks[0], text="Net-\n5 has\t90 \n% accuracy on Data-X."),
            blocks[1],
        ),
    )
    for mode in ("bm25", "hybrid"):
        retriever = Retriever(RetrievalConfig(mode=mode), encoder=ConstantEncoder())
        first = retriever.retrieve(paper, "Net-5 accuracy 90 %")
        second = retriever.retrieve(variant, "Net-\n5 \n accuracy 90%")
        assert [c.block.bid for c in first.candidates] == [
            c.block.bid for c in second.candidates
        ]
        assert [c.score for c in first.candidates] == pytest.approx(
            [c.score for c in second.candidates]
        )


def test_reranking_preserves_context_matched_counterevidence() -> None:
    paper = Paper(
        "id",
        "Example",
        (
            Block("unrelated", "table", "Other architecture F1 82% on Data-Y."),
            Block("contrary", "text", "Net-X accuracy on Data-1 was 80%."),
            Block("matching", "table", "Net-X accuracy on Data-1 was 82%."),
        ),
    )
    config = RetrievalConfig(mode="hybrid", rerank=True)
    result = Retriever(config, encoder=ConstantEncoder()).retrieve(
        paper, "Net-X accuracy on Data-1 was 82%", top_k=2
    )
    assert [c.block.bid for c in result.candidates] == ["matching", "contrary"]
    features = result.candidates[1].scientific
    assert features is not None and features.number_overlap == 0
    direct = Retriever(
        replace(config, rerank=False), encoder=ConstantEncoder()
    ).retrieve(paper, "Net-X")
    assert all(c.scientific is None for c in direct.candidates)


def test_expansion_can_add_caption_and_comparison_row_without_losing_the_seed() -> None:
    paper = Paper(
        "id",
        "Example",
        (
            Block(
                "caption",
                "caption",
                "Threshold setup and units.",
                "Results",
                label="Table 2",
            ),
            Block(
                "seed",
                "table",
                "Net-X accuracy Data-1 was 82%.",
                "Results",
                label="Table 2",
            ),
            Block("baseline", "table", "Baseline was 79%.", "Results", label="Table 2"),
            Block(
                "extra", "table", "Auxiliary conditions.", "Results", label="Table 2"
            ),
            Block("wrong", "text", "This interprets Table 20.", "Results", page=2),
        ),
    )
    retriever = Retriever(RetrievalConfig(mode="bm25", expand=True, metadata_weight=0))
    result = retriever.retrieve(paper, "Net-X accuracy versus Data-1 on test", top_k=4)
    by_id = {c.block.bid: c for c in result.candidates}
    assert list(by_id) == ["seed", "caption", "baseline"]
    assert by_id["seed"].expansion is None
    assert by_id["caption"].expansion is not None
    assert by_id["caption"].expansion.reason == "shared_label_caption"
    assert by_id["baseline"].expansion is not None
    assert by_id["baseline"].expansion.seed_bid == "seed"
    assert by_id["baseline"].expansion.reason == "labeled_baseline_row"
    assert len(retriever.retrieve(paper, "Net-X", top_k=1).candidates) == 1


def test_expansion_respects_seed_and_budget_limits_and_preserves_direct_top() -> None:
    paper = Paper(
        "id",
        "Example",
        (
            Block("best", "text", "latency latency latency", "Results", page=5),
            Block("adjacent", "text", "Test setup.", "Results", page=5),
            Block("unrelated", "text", "Something else.", "Introduction", page=5),
            Block("second", "text", "latency", "Results", page=6),
        ),
    )
    config = RetrievalConfig(
        mode="bm25", expand=True, max_expansions=1, expansion_per_seed=1
    )
    result = Retriever(config).retrieve(paper, "latency", top_k=3)
    assert [c.block.bid for c in result.candidates] == ["best", "second", "adjacent"]
    assert sum(c.expansion is not None for c in result.candidates) == 1
    assert result.candidates[-1].expansion is not None
    assert result.candidates[-1].expansion.reason == "adjacent_prose"


@pytest.mark.parametrize(
    "params",
    [
        {"b": -1},
        {"k1": float("nan")},
        {"subquery_share": 1},
        {"rrf_constant": 0},
        {"batch_size": 0},
        {"device": "other"},
    ],
)
def test_bad_configuration_is_rejected(params: dict) -> None:
    with pytest.raises(ValueError):
        RetrievalConfig(**params)
