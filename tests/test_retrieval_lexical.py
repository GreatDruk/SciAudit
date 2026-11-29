import math

import pytest

from src.paper_loader import Block
from src.retrieval_lexical import BM25Index, scientific_features, tokenize


def test_bm25_matches_manual_okapi_calculation() -> None:
    blocks = (
        Block("a", "text", "accuracy accuracy held-out"),
        Block("b", "text", "accuracy benchmark"),
        Block("c", "text", "irrelevant"),
    )
    index = BM25Index(blocks, k1=1.5, b=0.75, metadata_weight=0)
    idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
    term_a = idf * (2 * 2.5) / (2 + 1.5 * (0.25 + 0.75 * 3 / 2))
    term_b = idf * (1 * 2.5) / (1 + 1.5 * (0.25 + 0.75 * 2 / 2))
    assert index.scores(tokenize("accuracy accuracy")) == pytest.approx(
        (term_a, term_b, 0)
    )


def test_bm25_missing_metadata_and_repetition() -> None:
    blocks = (
        Block(
            "a",
            "text",
            "isolated",
            section="benchmark benchmark benchmark",
            label="benchmark",
        ),
        Block("b", "text", "isolated", section="benchmark"),
        Block("c", "text", "benchmark"),
    )
    index = BM25Index(blocks, k1=1.5, b=0.75, metadata_weight=0.15)
    score_a, score_b, score_c = index.scores(tokenize("benchmark"))
    assert 0 < score_a == score_b < score_c
    assert index.scores(tokenize("None")) == (0, 0, 0)
    pure = BM25Index(blocks, k1=1.5, b=0.75, metadata_weight=0)
    assert pure.scores(tokenize("benchmark"))[:2] == (0, 0)


def test_scientific_tokenization_preserves_names_and_measured_values() -> None:
    terms = tokenize(
        r"ＧＰＴ-4o Llama-3.1-8B CIFAR-10 ImageNet1K 3.5B ResNet50 "
        r"$-82.0\%$, 182, 82, 0.82, 82 %, +82 percentage points, 3.0 ms, −3s"
    )
    assert terms.tokens[:6] == (
        "gpt-4o",
        "llama-3.1-8b",
        "cifar-10",
        "imagenet1k",
        "3.5b",
        "resnet50",
    )
    assert terms.numbers == {"-82%", "182", "82", "0.82", "82%", "82pp", "3ms", "-3s"}


def test_word_units_scientific_notation_and_latex() -> None:
    terms = tokenize(
        r"\(\Delta R\) 2.50e-4 2.5 \times 10^{-4} 2.5×10⁻⁴ 80 per cent 10–25"
    )
    assert terms.tokens == (
        "δ",
        "r",
        "0.00025",
        "0.00025",
        "0.00025",
        "80%",
        "10",
        "25",
    )
    assert tokenize("1e10000 -1e-10000").numbers == {"1e10000", "-1e-10000"}
    assert tokenize("100,000.5 \n 100000.50").tokens == ("100000.5", "100000.5")


def test_neutral_spacing_preserves_tokens() -> None:
    assert tokenize("GPT-4o\nmeasured − 0.82 \n per\tcent") == tokenize(
        "GPT-\n4o measured -0.82%"
    )
    assert tokenize("GPT‑4o").tokens == ("gpt-4o",)
    assert tokenize("$-2$ percentage points").numbers == {"-2pp"}


def test_numeric_only_match_cannot_get_context_bonus() -> None:
    query = tokenize("Net-X has 82% accuracy on Data-1")
    matching = tokenize("Net-X measured 82% accuracy on Data-1")
    counterexample = tokenize("Net-X measured 81% accuracy on Data-1")
    unrelated = tokenize("OtherNet energy 82% in Data-2")
    match, contrary, other = (
        scientific_features(query, text, "table", {}, context_threshold=0.5)
        for text in (matching, counterexample, unrelated)
    )
    assert match.number_bonus_eligible and match.table_context
    assert contrary.number_overlap == 0 and contrary.table_context
    assert (
        other.number_overlap == 1
        and not other.number_bonus_eligible
        and not other.table_context
    )
    assert match.value > contrary.value > other.value
