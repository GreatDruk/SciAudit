from src.prep.coverage import coverage
from src.prep.latex_blocks import Block
from src.prep.lexical import numbers
from src.prep.pdf_pages import PageIndex, PdfLine, PdfPage, assign_pages


def page(*lines: str) -> PdfPage:
    return PdfPage(
        "\n".join(lines),
        tuple(PdfLine(text, 50, 25 * i, bold=True) for i, text in enumerate(lines)),
        600,
        800,
    )


def test_exact_signed_numbers_and_scientific_notation() -> None:
    values = numbers("182 -82 +82 82.00 0.5 1.20 × 10⁻⁵ 1.20e-5 $0.95$% 8,182")
    assert values == {
        "182": 1,
        "-82": 1,
        "+82": 1,
        "82.00": 1,
        "0.5": 1,
        "1.20e-5": 2,
        "0.95%": 1,
        "8,182": 1,
    }
    assert "82" not in values


def test_prose_crossing_pages_and_ambiguous_text() -> None:
    first = (
        "We measured six input families using exactly one controlled evaluation setup."
    )
    second = (
        "The results confirm that the remaining effect is constrained to "
        "the adjusted score within the defined population."
    )
    repeated = "Repeated fragment with matching nearby terms."
    index = PageIndex.from_pages([page(repeated, first), page(second, repeated)])
    blocks = [
        Block("text", "Results", f"{first} {second}"),
        Block("text", "Results", repeated),
    ]
    crossing, ambiguous = assign_pages(blocks, index)
    assert (crossing.page, crossing.continuation, crossing.method) == (
        1,
        2,
        "continuation",
    )
    assert ambiguous.uncertain and set((ambiguous.page, *ambiguous.alternatives)) == {
        1,
        2,
    }


def test_caption_prevents_matching_another_table_and_checks_order() -> None:
    index = PageIndex.from_pages(
        [
            page(
                "Table 2. Separate experiment with similar values",
                "Model X 82.00 81.00",
            ),
            page("Table 1. Experiment with changed conditions", "Model X 81.00 82.00"),
        ]
    )
    blocks = [
        Block(
            "caption",
            "Results",
            "Table 1: Experiment with changed conditions",
            "Table 1",
            anchor="Experiment with changed conditions",
            group=3,
        ),
        Block(
            "table",
            "Results",
            "Model X | first = 82.00 | second = 81.00",
            "Table 1",
            ("Model X", "82.00", "81.00"),
            group=3,
        ),
    ]
    caption, row = assign_pages(blocks, index)
    assert caption.page == row.page == 2
    assert row.row_numeric_tokens == 2 and row.row_ordered_numeric_matches == 1
    assert row.uncertain


def test_numbered_heading_beats_an_earlier_prose_mention() -> None:
    index = PageIndex.from_pages(
        [
            page("We describe the model versions in the appendix.", "Model versions."),
            page("A. Model versions", "All evaluated models have pinned versions."),
        ]
    )
    (match,) = assign_pages(
        [Block("heading", "A Model versions", "Model versions")], index
    )
    assert (match.page, match.method) == (2, "printed_heading")


def test_coverage_discounts_out_of_order_and_wrong_page_tokens() -> None:
    index = PageIndex.from_pages(
        [
            page("alpha beta gamma delta epsilon zeta"),
            page("theta iota kappa lambda mu nu"),
        ]
    )
    blocks = [Block("text", "Results", "gamma alpha epsilon beta zeta delta")]
    matches = assign_pages(blocks, index)
    result = coverage(index, blocks, matches)
    assert result["covered"] == 0
    assert result["pdf_lines"] == 2


def test_printed_headings_exclude_repeated_content_outside_the_section() -> None:
    sample = "Matching terms are sometimes repeated verbatim elsewhere in the paper."
    index = PageIndex.from_pages(
        [
            page(sample),
            page("2. Main experiment", "Matching terms repeat elsewhere in the paper."),
            page("3. Follow-up results", sample),
        ]
    )
    blocks = [
        Block("heading", "2 Main experiment", "Main experiment"),
        Block("text", "2 Main experiment", sample),
        Block("heading", "3 Follow-up results", "Follow-up results"),
    ]
    matches = assign_pages(blocks, index)
    assert matches[1].page != 1


def test_prose_continuation_with_one_trailing_line() -> None:
    body = (
        "Our main experiment includes several distinct configurations with identical "
        "input preprocessing and a shared evaluation protocol across all reported runs. "
        "The model applies a carefully documented numerical procedure to the full "
        "dataset and compares each configuration against the same reference result."
    )
    tail = "This ensures comparisons across models remain interpretable."
    index = PageIndex.from_pages(
        [
            page("Uniform comparisons across models are useful.", body),
            page(tail, "2. Future work"),
        ]
    )
    (match,) = assign_pages([Block("text", "Results", f"{body} {tail}")], index)
    assert (match.page, match.continuation, match.method) == (1, 2, "continuation")
