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
