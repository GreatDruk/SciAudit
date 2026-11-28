from pathlib import Path

import pytest

from src.prep.latex_blocks import parse_latex_paper
from src.prep.latex_text import TextConverter, parse_bbl, parse_bib
from src.prep.latex_utils import (
    collect_macros,
    expand_inputs,
    expand_macros,
    strip_comments,
)
from src.prep.sources import PreparationError
from src.prep.tables import parse_table


def test_comments_keep_paragraph_and_escaped_percent() -> None:
    source = (
        "first part\n% a comment\nsecond part 50\\% % trailing comment\nmore\n\nnext"
    )
    assert (
        strip_comments(source).strip() == "first part\nsecond part 50\\% more\n\nnext"
    )


def test_macro_optional_arguments_and_literal_markers() -> None:
    macros, remaining = collect_macros(
        r"\newcommand{\score}[2][mean]{#1: #2}\newcommand{\model}{Example\xspace} prose"
    )
    assert remaining.strip() == "prose"
    assert expand_macros(r"\model uses \score{#1}", macros) == "Example uses mean: #1"
    assert expand_macros(r"\score[max]{82.0}", macros) == "max: 82.0"
    cycle, _ = collect_macros(r"\newcommand{\loop}{\loop}")
    with pytest.raises(PreparationError, match="Cyclic"):
        expand_macros(r"\loop", cycle)


def test_nested_inputs_and_verbatim(tmp_path: Path) -> None:
    directory = tmp_path / "parts"
    directory.mkdir()
    (tmp_path / "main.tex").write_text(r"\input{parts/middle}", encoding="utf-8")
    (directory / "middle.tex").write_text(r"\input{leaf}", encoding="utf-8")
    (directory / "leaf.tex").write_text(
        r"50\% \verb|%\input{ignored}|", encoding="utf-8"
    )
    literals = []
    assert expand_inputs(tmp_path, "main.tex", literals).startswith("50\\%")
    assert literals[0].code == r"%\input{ignored}"
    assert literals[0].inline


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        (r"\input{missing}", "Missing TeX include"),
        (r"\input{main}", "Cyclic TeX include"),
        (r"\input{../outside.tex}", "escapes source root"),
        (r"\input C:/outside.tex", "Unsupported TeX include"),
    ],
)
def test_include_errors(tmp_path: Path, contents: str, message: str) -> None:
    (tmp_path / "main.tex").write_text(contents, encoding="utf-8")
    with pytest.raises(PreparationError, match=message):
        expand_inputs(tmp_path, "main.tex", [])


def test_invalid_encoding_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_bytes(b"\xff\xfe broken")
    with pytest.raises(PreparationError, match="Invalid UTF-8"):
        expand_inputs(tmp_path, "main.tex", [])


def test_math_fonts_and_references() -> None:
    convert = TextConverter(
        {"tab:result": ("Table", "2")}, {"qu20": ("Qu & Gouskos", "2020")}
    )
    assert convert(r"\texttt{|pid|==11} and \textsf{train}") == "|pid|==11 and train"
    assert (
        convert(r"see Table~\ref{tab:result} \citep{qu20}")
        == "see Table 2 (Qu & Gouskos, 2020)"
    )
    math = r"$a=\frac{1}{2}\land b\ne\varnothing$"
    assert math in convert("Result: " + math)
    assert (
        convert(r"$-1.20 \times 10^{-5}\pm0.02$", table_cell=True)
        == "-1.20 ×10^{-5}±0.02"
    )
    assert "missing" in convert(r"\cite{missing} and \eqref{eq:unknown}")
    assert "Unresolved citation: missing" in convert.warnings
    assert "Unresolved cross-reference: eq:unknown" in convert.warnings


def test_bibliography_fallback_preserves_year_suffixes() -> None:
    bbl = r"\bibitem[Komiske et~al.(2019{\natexlab{a}})]{key} Reference."
    assert parse_bbl(bbl)["key"] == ("Komiske et al.", "2019a")
    bib = r"""
@article{b, author={Ann Lu and Bo Ma and Cy Li}, year={2024}, title={Second}}
@article{a, author={Ann Lu and Bo Ma and Cy Li}, year={2024}, title={First}}
@article{c, author={Ann Lu and Yi Zhao}, year={2024}, title={Third}}
"""
    assert parse_bib(bib) == {
        "a": ("Lu et al.", "2024a"),
        "b": ("Lu et al.", "2024b"),
        "c": ("Lu & Zhao", "2024"),
    }


def test_numeric_subheaders_and_combined_spans() -> None:
    table = r"""
\toprule
\multirow{2}{*}{Model} & \multicolumn{2}{c}{Accuracy (\%)} \\
\cmidrule(r){2-3}
& 0.5 & 0.9 \\
\midrule
\multirow{2}{*}{Example} & \textbf{82.00} & $-1.20 \pm 0.05$ \\
& --- & \\[2pt]
\bottomrule
"""
    first, second = parse_table(
        "tabular", table, TextConverter({}), "Table 4", "Thresholds."
    )
    assert "Model = Example" in first.text and "Model = Example" in second.text
    assert "Accuracy (%) / 0.5 = **82.00**" in first.text
    assert "Accuracy (%) / 0.9 = -1.20 ±0.05" in first.text
    assert "Accuracy (%) / 0.9 = [blank]" in second.text


def test_tblr_explicit_slots_and_model_group() -> None:
    body = r"""
\SetCell[r=2]{c} Model & \SetCell[c=2]{c} Avg. & \\
& UA & ASR \\
\SetCell[r=2]{c} GPT & 1.0\% & 2.0\% \\
& 1.5\% & 3.0\% \\
Other & 5.0\% & 6.0\% \\
"""
    rows = parse_table("tblr", body, TextConverter({}), "Table 1", "")
    assert len(rows) == 3
    assert rows[0].text.endswith("Model = GPT | Avg. / UA = 1.0% | Avg. / ASR = 2.0%")
    assert rows[1].values == ("GPT", "1.5%", "3.0%")
    assert rows[2].values == ("Other", "5.0%", "6.0%")
    with pytest.raises(PreparationError, match="non-empty placeholder"):
        parse_table(
            "tblr",
            body.replace("Avg. &", "Avg. & Lost"),
            TextConverter({}),
            "Table 1",
            "",
        )


def test_negative_multirow_and_nested_cell() -> None:
    body = r"""
Model & Split & Count \\\midrule
& Train & 15 \\
\multirow{-2}{*}{\begin{tabular}{c}Model\\A\end{tabular}} & Test & 10 \\
Other & Train & 18 \\
"""
    rows = parse_table("tabular", body, TextConverter({}), "Table 1", "")
    assert [row.values for row in rows] == [
        ("Model A", "Train", "15"),
        ("Model A", "Test", "10"),
        ("Other", "Train", "18"),
    ]


def test_custom_listing_math_and_appendix(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        r"""
\documentclass{article}
\newfloat{listing}{tb}{lst}{}
\begin{document}
\begin{abstract}Abstract text.\end{abstract}
\section{Analysis}
See \autoref{lst:rule} and \eqref{eq:score}.
\begin{equation}
  x=\sqrt{82.0}\label{eq:score}
\end{equation}
\begin{listing}[ht]
\caption{A configuration.}\label{lst:rule}
\begin{lstlisting}[language=yaml]
    key: "value: 100%"
      nested_key: '\unexpanded'
\end{lstlisting}
\end{listing}
\begin{thebibliography}{1}
\bibitem{omit} Omit bibliography.
\end{thebibliography}
\appendix
\section{Extra analyses}
Source appendix.
\end{document}
""",
        encoding="utf-8",
    )
    result = parse_latex_paper(tmp_path)
    assert any(block.text == "See Listing 1 and (1)." for block in result.blocks)
    assert any(
        block.label == "Equation 1" and r"\sqrt{82.0}" in block.text
        for block in result.blocks
    )
    assert any(
        block.label == "Listing 1" and 'key: "value: 100%"\n  nested_key' in block.text
        for block in result.blocks
    )
    assert any(block.section == "A Extra analyses" for block in result.blocks)
    assert all("Omit bibliography" not in block.text for block in result.blocks)


def test_align_split_counts_as_one_printed_equation(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        r"""
\begin{document}
\begin{abstract}Equation counting.\end{abstract}
\begin{align}
\begin{split}
x &= 1,\\
y &= 2\label{eq:pair}
\end{split}
\end{align}
\begin{equation}
z=3
\end{equation}
See \eqref{eq:pair}.
\end{document}
""",
        encoding="utf-8",
    )
    result = parse_latex_paper(tmp_path)
    assert [block.label for block in result.blocks if block.kind == "other"] == [
        "Equation 1",
        "Equation 2",
    ]
    assert result.blocks[-1].text == "See (1)."


def test_box_keeps_multiline_typography_group(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        r"""
\begin{document}
\begin{abstract}Abstract text.\end{abstract}
\begin{framed}
{\ttfamily First line.

Second line.}
\end{framed}
\end{document}
""",
        encoding="utf-8",
    )
    result = parse_latex_paper(tmp_path)
    assert "First line." in result.blocks[-1].text
    assert "Second line." in result.blocks[-1].text
    assert r"\ttfamily" not in result.blocks[-1].text
    assert not [message for message in result.warnings if "parse error" in message]


@pytest.mark.parametrize("blank_line", ["", "\n"])
def test_uncaptioned_graphics_preserve_adjacent_prose(
    tmp_path: Path, blank_line: str
) -> None:
    source = r"""
\begin{document}
\begin{abstract}Study abstract.\end{abstract}
\section{Analysis}
The decrease was 25\%
\begin{wrapfigure}{r}{0.1\textwidth}
  \centering
  \includegraphics[width=\linewidth]{chart.pdf}
  \label{fig:chart}
\end{wrapfigure}
"""
    following_text = "Next paragraph." if blank_line else "for the evaluated model."
    (tmp_path / "main.tex").write_text(
        source + blank_line + following_text + "\n" + r"\end{document}",
        encoding="utf-8",
    )
    result = parse_latex_paper(tmp_path)
    paragraphs = [b.text for b in result.blocks if b.kind == "text"]
    expected = (
        ["The decrease was 25%", "Next paragraph."]
        if blank_line
        else ["The decrease was 25% for the evaluated model."]
    )
    assert paragraphs == ["Study abstract.", *expected]
    assert result.warnings == ["Figure without caption in section '1 Analysis'"]
