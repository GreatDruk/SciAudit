from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.paper_loader import Block, Paper, PaperLoader
from src.retrieval import RetrievalConfig, Retriever
from src.retrieval_dense import DenseIndex, E5Encoder, FloatMatrix, token_windows

ROOT = Path(__file__).resolve().parents[1]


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


@pytest.mark.embedding
def test_pinned_e5_on_the_teacher_example_and_a_long_block() -> None:
    if os.environ.get("SCIAUDIT_TEST_E5") != "1":
        pytest.skip("Set SCIAUDIT_TEST_E5=1 and cache the pinned E5 model to run")
    import torch

    (example,) = PaperLoader(ROOT).load_inputs(ROOT / "data/examples/inputs.jsonl")
    encoder = E5Encoder(local_files_only=True, batch_size=2)
    query = example.claim.text
    embeddings = encoder.encode_queries([query])
    assert embeddings.shape == (1, 384)
    np.testing.assert_allclose(np.linalg.norm(embeddings, axis=1), [1], atol=1e-6)
    tokenizer, model = encoder._initialize()
    for prefix, actual in (
        ("query: ", embeddings),
        ("passage: ", encoder.encode_passages([query])[0]),
    ):
        batch = tokenizer(prefix + query, return_tensors="pt")
        with torch.inference_mode():
            expected_embedding = torch.nn.functional.normalize(
                model(**batch).last_hidden_state.mean(dim=1)
            ).numpy()
        np.testing.assert_allclose(actual, expected_embedding, atol=1e-6)
    natural = " ".join(["paragraph"] * 530) + " " + example.paper.blocks[-1].text
    long = replace(example.paper.blocks[-1], text=natural)
    paper = replace(example.paper, blocks=(*example.paper.blocks[:-1], long))
    index = DenseIndex.build(encoder, [block.text for block in paper.blocks])
    assert index.parents.count(len(paper.blocks) - 1) >= 2
    original_result = Retriever(
        RetrievalConfig(mode="hybrid", local_files_only=True), encoder=encoder
    ).retrieve(example.paper, query, top_k=3)
    assert len(original_result.candidates) == 3
    assert all(
        c.block is example.paper.get_block(c.block.bid)
        for c in original_result.candidates
    )
    result = Retriever(RetrievalConfig(mode="dense"), encoder=encoder).retrieve(
        paper, query
    )
    cosine = (embeddings @ index.vectors.T)[0]
    expected = max(
        score
        for parent, score in zip(index.parents, cosine, strict=True)
        if parent == len(paper.blocks) - 1
    )
    candidate = next(c for c in result.candidates if c.block is long)
    assert candidate.score == pytest.approx(expected, abs=1e-6)
    assert candidate.block.text == natural
    with pytest.raises(ValueError, match="exceeds E5"):
        encoder.encode_queries([natural])
