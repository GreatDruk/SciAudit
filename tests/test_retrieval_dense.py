from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import pytest

from src.paper_loader import Block, Paper
from src.retrieval import RetrievalConfig, Retriever
from src.retrieval_dense import DenseIndex, FloatMatrix, token_windows


class VectorEncoder:
    def __init__(self) -> None:
        self.passage_calls = 0
        self.query_calls = 0

    def encode_queries(self, texts: Sequence[str]) -> FloatMatrix:
        self.query_calls += 1
        return np.asarray([[5.0, 0.0] for _ in texts], dtype=np.float32)

    def encode_passages(
        self, texts: Sequence[str]
    ) -> tuple[FloatMatrix, tuple[int, ...]]:
        self.passage_calls += 1
        parents, vectors = [], []
        for i, text in enumerate(texts):
            for chunk in text.split("|"):
                parents.append(i)
                if "relevant" in chunk:
                    vectors.append((2, 0))
                elif "opposite" in chunk:
                    vectors.append((-8, 0))
                else:
                    vectors.append((4, 3))
        return np.asarray(vectors, dtype=np.float32), tuple(parents)


def test_cosine_and_max_pooling_across_chunks() -> None:
    encoder = VectorEncoder()
    index = DenseIndex.build(encoder, ["other|relevant", "other", "opposite"])
    scores = index.scores(encoder, ["query", "another aspect"])
    np.testing.assert_allclose(scores, [[1.0, 0.8, -1.0], [1.0, 0.8, -1.0]])
    assert index.parents == (0, 0, 1, 2)


@pytest.mark.parametrize(
    ("count", "expected"),
    [
        (0, [[]]),
        (4, [[0, 1, 2, 3]]),
        (5, [[0, 1, 2, 3], [3, 4]]),
        (7, [[0, 1, 2, 3], [3, 4, 5, 6]]),
        (8, [[0, 1, 2, 3], [3, 4, 5, 6], [6, 7]]),
    ],
)
def test_token_windows_keep_last_token_without_duplicate_tail(
    count: int, expected: list[list[int]]
) -> None:
    assert list(token_windows(list(range(count)), capacity=4, overlap=1)) == expected


def test_embedding_cache_reuses_only_the_exact_paper_version() -> None:
    encoder = VectorEncoder()
    retriever = Retriever(RetrievalConfig(mode="dense"), encoder=encoder)
    paper = Paper(
        "p",
        "Example",
        (Block("b1", "text", "other|relevant"), Block("b2", "text", "other")),
    )
    first = retriever.retrieve(paper, "claim", top_k=1)
    second = retriever.retrieve(paper, "new claim", subqueries=("another aspect",))
    variant = replace(
        paper, blocks=(replace(paper.blocks[0], text="opposite"), paper.blocks[1])
    )
    third = retriever.retrieve(variant, "claim", top_k=1)
    assert not first.cache_hit and second.cache_hit and not third.cache_hit
    assert encoder.passage_calls == 2 and encoder.query_calls == 3
    assert (first.passage_chunks, third.passage_chunks) == (3, 2)
    assert first.candidates[0].block is paper.blocks[0]
    assert third.candidates[0].block is variant.blocks[1]


def test_index_cache_eviction_is_bounded() -> None:
    encoder = VectorEncoder()
    retriever = Retriever(
        RetrievalConfig(mode="dense", index_cache_size=1), encoder=encoder
    )
    first = Paper("a", "First", (Block("b1", "text", "relevant"),))
    second = replace(first, paper_id="b")
    for paper in (first, second, first):
        assert not retriever.retrieve(paper, "query").cache_hit
    assert encoder.passage_calls == 3
