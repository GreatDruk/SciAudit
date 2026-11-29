from src.retrieval_lexical import tokenize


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
