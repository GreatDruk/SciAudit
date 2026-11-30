"""Local E5 inference and exact cosine search over passage chunks."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, Protocol

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from torch import nn
    from transformers import PreTrainedTokenizerBase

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


class E5Encoder:
    def __init__(
        self,
        *,
        device: str = "cpu",
        batch_size: int = 16,
        chunk_overlap: int = 64,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
    ) -> None:
        self.device = device
        self.batch_size = batch_size
        self.chunk_overlap = chunk_overlap
        self.cache_dir = cache_dir
        self.local_files_only = local_files_only
        self._lock = RLock()
        self._backend: tuple[PreTrainedTokenizerBase, nn.Module] | None = None

    def _initialize(self) -> tuple[PreTrainedTokenizerBase, nn.Module]:
        with self._lock:
            if self._backend is None:
                from torch import cuda
                from transformers import AutoModel, AutoTokenizer

                if self.device.startswith("cuda") and not cuda.is_available():
                    raise RuntimeError(
                        "CUDA was requested for E5, but PyTorch cannot access CUDA"
                    )
                options = {
                    "revision": E5_REVISION,
                    "cache_dir": self.cache_dir,
                    "local_files_only": self.local_files_only,
                    "trust_remote_code": False,
                    "token": False,
                }
                tokenizer = AutoTokenizer.from_pretrained(E5_MODEL, **options)
                model = AutoModel.from_pretrained(E5_MODEL, use_safetensors=True, **options)
                self._backend = tokenizer, model.to(self.device).eval()
            return self._backend

    def encode_queries(self, texts: Sequence[str]) -> FloatMatrix:
        matrix, _ = self._encode(texts, "query: ", split=False)
        return matrix

    def encode_passages(
        self, texts: Sequence[str]
    ) -> tuple[FloatMatrix, tuple[int, ...]]:
        return self._encode(texts, "passage: ", split=True)

    def _encode(
        self, texts: Sequence[str], prefix: str, *, split: bool
    ) -> tuple[FloatMatrix, tuple[int, ...]]:
        import torch

        with self._lock:
            tokenizer, model = self._initialize()
            prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
            capacity = (
                E5_LIMIT - len(prefix_ids) - tokenizer.num_special_tokens_to_add(pair=False)
            )
            token_ids = tokenizer(
                list(texts),
                add_special_tokens=False,
                truncation=False,
                verbose=False,
                return_attention_mask=False,
            )["input_ids"]
            chunks = []
            parents = []
            for index, ids in enumerate(token_ids):
                if not split and len(ids) > capacity:
                    raise ValueError(
                        f"query {index + 1} exceeds E5's {capacity}-token payload limit"
                    )
                for chunk in token_windows(
                    ids, capacity, self.chunk_overlap if split else 0
                ):
                    chunks.append(
                        tokenizer.build_inputs_with_special_tokens(prefix_ids + chunk)
                    )
                    parents.append(index)
            vectors = []
            for start in range(0, len(chunks), self.batch_size):
                # BERT uses all-zero token type IDs for single sequences.
                batch = tokenizer.pad(
                    {"input_ids": chunks[start : start + self.batch_size]},
                    padding=True,
                    return_tensors="pt",
                ).to(self.device)
                with torch.inference_mode():
                    hidden = model(**batch).last_hidden_state
                    mask = batch["attention_mask"].unsqueeze(-1).bool()
                    mean = hidden.masked_fill(~mask, 0).sum(dim=1) / mask.sum(dim=1)
                    unit_vectors = torch.nn.functional.normalize(mean, p=2, dim=1)
                vectors.append(unit_vectors.float().cpu().numpy())
            return np.concatenate(vectors), tuple(parents)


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
