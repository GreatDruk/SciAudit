"""Local E5 inference and exact cosine search over passage chunks."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    pass

E5_MODEL = "intfloat/e5-small-v2"
E5_REVISION = "ffb93f3bd4047442299a41ebb6fa998a38507c52"
E5_LIMIT = 512
E5_PAYLOAD_LIMIT = E5_LIMIT - 4  # CLS, SEP, and the two prefix tokens.
FloatMatrix = NDArray[np.float32]


class DenseEncoder(Protocol):
    def encode_queries(self, texts: Sequence[str]) -> FloatMatrix: ...

    def encode_passages(
        self, texts: Sequence[str]
    ) -> tuple[FloatMatrix, tuple[int, ...]]: ...


def token_windows(ids: list[int], capacity: int, overlap: int) -> Iterator[list[int]]:
    """Cover every token, with overlap at boundaries and no redundant final window."""
    if not 0 <= overlap < capacity:
        raise ValueError("chunk overlap must be smaller than the payload capacity")
    start = 0
    while True:
        end = start + capacity
        yield ids[start:end]
        if end >= len(ids):
            break
        start = end - overlap


def _unit_rows(vectors: FloatMatrix, rows: int) -> FloatMatrix:
    array = np.asarray(vectors, dtype=np.float32)
    if array.ndim != 2 or len(array) != rows or not array.shape[1]:
        raise ValueError("encoder returned an invalid embedding shape")
    norm = np.linalg.norm(array, axis=1, keepdims=True)
    if np.any(norm <= 0) or not np.isfinite(norm).all():
        raise ValueError("encoder returned a zero or non-finite embedding")
    return array / norm


@dataclass(frozen=True)
class DenseIndex:
    vectors: FloatMatrix
    parents: tuple[int, ...]
    block_count: int

    @classmethod
    def build(cls, encoder: DenseEncoder, passages: Sequence[str]) -> DenseIndex:
        vectors, parents = encoder.encode_passages(passages)
        if set(parents) != set(range(len(passages))):
            raise ValueError(
                "encoder must return at least one chunk per original block"
            )
        return cls(_unit_rows(vectors, len(parents)), parents, len(passages))

    def scores(self, encoder: DenseEncoder, queries: Sequence[str]) -> FloatMatrix:
        queries_normalized = _unit_rows(encoder.encode_queries(queries), len(queries))
        if queries_normalized.shape[1] != self.vectors.shape[1]:
            raise ValueError("query and passage embedding dimensions differ")
        cosine = np.clip(queries_normalized @ self.vectors.T, -1.0, 1.0)
        blocks = np.full((len(queries), self.block_count), -np.inf, dtype=np.float32)
        for row, scores in zip(blocks, cosine, strict=True):
            np.maximum.at(row, np.asarray(self.parents), scores)
        return blocks
