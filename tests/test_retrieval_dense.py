from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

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
