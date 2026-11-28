"""Render LaTeX prose, references, and bibliography citations."""

from __future__ import annotations

import re
from collections.abc import Callable

from pylatexenc.latex2text import LatexNodes2Text
from pylatexenc.latexwalker import (
    LatexEnvironmentNode,
    LatexMathNode,
    LatexWalker,
    LatexWalkerError,
)

from .latex_utils import read_group
from .lexical import number_sequence
from .sources import PreparationError

MATH_ENVS = frozenset(
    {
        "align",
        "align*",
        "alignat",
        "alignat*",
        "equation",
        "equation*",
        "gather",
        "gather*",
        "multline",
        "multline*",
        "displaymath",
        "math",
    }
)
MATH_SYMBOLS = {
    "pm": "±",
    "mp": "∓",
    "times": "×",
    "cdot": "·",
    "leq": "≤",
    "geq": "≥",
    "le": "≤",
    "ge": "≥",
    "approx": "≈",
    "uparrow": "↑",
    "downarrow": "↓",
    "rightarrow": "→",
    "to": "→",
    "land": "∧",
    "lor": "∨",
    "neg": "¬",
    "wedge": "∧",
    "vee": "∨",
    "lnot": "¬",
    "%": "%",
}
SCALAR_MATH = re.compile(r"[\d\s.,%±∓+\-−–×·<>=≤≥≈↑↓()\[\]a-zA-Z^{}]*")


class ScientificText(LatexNodes2Text):
    def __init__(self, warnings: set[str], table_cell: bool = False) -> None:
        super().__init__(math_mode="verbatim", strict_latex_spaces=False)
        self.warnings = warnings
        self.table_cell = table_cell

    def node_to_text(self, node, textcol: int = 0) -> str:
        if isinstance(node, LatexMathNode):
            source = node.latex_verbatim()
            if self.table_cell and node.displaytype == "inline":
                start, end = node.delimiters
                plain = source[len(start) : -len(end)].strip()
                plain = re.sub(
                    r"\\([a-zA-Z]+|%)\s*", lambda m: MATH_SYMBOLS.get(m[1], m[0]), plain
                )
                if SCALAR_MATH.fullmatch(plain):
                    return plain
            return source
        if isinstance(node, LatexEnvironmentNode) and node.environmentname in MATH_ENVS:
            return node.latex_verbatim()
        return super().node_to_text(node, textcol=textcol)

    def macro_node_to_text(self, node) -> str:
        spec = self.latex_context.get_macro_spec(node.macroname)
        if spec is None:
            self.warnings.add(f"Preserved unsupported TeX command: \\{node.macroname}")
            return node.latex_verbatim()
        return super().macro_node_to_text(node)


NOISE_PATTERNS = [
    r"\\label\s*\{[^{}]*\}",
    r"\\(?:v|h)skip\s*-?[\d.]+\s*(?:in|pt|mm|cm|em|ex|bp)(?:\s*(?:plus|minus)\s*-?[\d.]+\s*(?:in|pt|mm|cm|em|ex|fil+))*",
    r"\\(?:v|h)space\*?\s*\{[^{}]*\}",
    r"\\resizebox\*?\s*\{[^{}]*\}\s*\{[^{}]*\}",
    r"\\scalebox\s*\{[^{}]*\}",
    r"\\(?:setlength|addtolength|setcounter|addtocounter)\s*\{?\\?[^{}]*\}?\s*\{[^{}]*\}",
    r"\\renewcommand\s*\{?\\arraystretch\}?\s*\{[^{}]*\}",
    r"\\renewcommand\s*\{?\\[A-Za-z]+\}?\s*\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}",
    r"\\definecolor\s*\{[^{}]*\}\s*\{[^{}]*\}\s*\{[^{}]*\}",
    r"\\(?:textcolor|colorbox)\s*(?:\[[^\]]*\])?\s*\{[^{}]*\}",
    r"\\color\s*(?:\[[^\]]*\])?\s*\{[^{}]*\}",
    r"\\(?:rowcolor|cellcolor|columncolor)\s*(?:\[[^\]]*\])?\s*\{[^{}]*\}",
    r"\\arrayrulecolor\s*\{[^{}]*\}",
    r"\\raisebox\s*\{[^{}]*\}(?:\s*\[[^\]]*\])*",
    r"\\vphantom\s*\{[^{}]*\}",
    r"\\includegraphics\s*(?:\[[^\]]*\])?\s*\{[^{}]*\}",
    r"\\begin\{minipage\}\s*(?:\[[^\]]*\])*\s*\{[^{}]*\}",
    r"\\end\{minipage\}",
    r"\\begin\{(?:wrapfigure|wraptable)\}\s*(?:\[[^\]]*\])?\s*\{[^{}]*\}\s*(?:\[[^\]]*\])?\s*\{[^{}]*\}",
    r"\\(?:centering|noindent|smallskip|medskip|bigskip|newpage|clearpage|par|centerline|hfill|vfill|small|footnotesize|scriptsize|tiny|normalsize|large|Large|selectfont)(?![A-Za-z])",
    r"\\fontsize\s*\{[^{}]*\}\s*\{[^{}]*\}",
    r"\\(?:onecolumn|twocolumn|phantomsection|ttfamily|bfseries|bf)(?![A-Za-z])",
    r"\\captionsetup\s*\{[^{}]*\}",
    r"\\hdashrule\s*(?:\[[^\]]*\])?\s*(?:\{[^{}]*\}\s*){3}",
]
NOISE_RE = re.compile("|".join(f"(?:{p})" for p in NOISE_PATTERNS))


def _sub_cmd_with_group(text: str, cmd: str, fn: Callable[[str], str]) -> str:
    """Replace \\cmd{arg} (balanced) with fn(arg)."""
    pat = re.compile(r"\\" + cmd + r"\*?(?![A-Za-z])")
    out, pos = [], 0
    for m in pat.finditer(text):
        if m.start() < pos:
            continue
        _, i = read_group(text, m.end(), "[", "]")
        g, j = read_group(text, i)
        if g is None:
            continue
        out.append(text[pos : m.start()])
        out.append(fn(g))
        pos = j
    out.append(text[pos:])
    return "".join(out)


# pylatexenc 2.11 silently drops the argument of several font macros (e.g. \texttt,
# \textsf). They carry real content (column names, variable names), so unwrap them.
UNWRAP_MACROS = [
    "texttt",
    "textsf",
    "textrm",
    "textup",
    "textmd",
    "textsl",
    "textnormal",
    "textit",
    "emph",
    "textbf",
    "underline",
    "mbox",
    "hbox",
    "ensuremath",
]
PIPE = "\u2223"  # pylatexenc swallows text between literal '|' characters


def _ding(n: int) -> str:
    # pifont circled numbers: 172-181 (white), 182-191 (black), 192-201, 202-211
    for base in (172, 182, 192, 202):
        if base <= n < base + 10:
            return f"({n - base + 1})"
    return ""


def parse_bbl(text: str) -> dict[str, tuple[str, str]]:
    """natbib .bbl -> {key: (short authors, year)}, e.g. ('Qu & Gouskos', '2020')."""
    l2t = LatexNodes2Text()
    out: dict[str, tuple[str, str]] = {}
    for m in re.finditer(r"\\bibitem\s*(?=\[)", text):
        opt, i = read_group(text, m.end(), "[", "]")
        key, _ = read_group(text, i)
        if opt is None or key is None:
            continue
        opt = re.sub(
            r"\{\\natexlab\{(\w)\}\}|\\natexlab\{(\w)\}",
            lambda x: x.group(1) or x.group(2),
            opt,
        )
        depth, cut = 0, None
        for k, c in enumerate(opt):
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            elif c == "(" and depth == 0:
                cut = k
                break
        if cut is None:
            continue
        close = opt.find(")", cut)
        short = (
            re.sub(r"\s+", " ", l2t.latex_to_text(opt[:cut]))
            .replace("\u00a0", " ")
            .strip()
        )
        short = short.replace(" and ", " & ")
        year = opt[cut + 1 : close].strip()
        out[key.strip()] = (short, year)
    return out


def _bib_surname(name: str) -> str:
    """BibTeX-like last name: 'Last, First' or 'First von Last'; a braced name is kept whole."""
    name = name.strip()
    if name.startswith("{") and name.endswith("}"):
        return name[1:-1].strip()
    if "," in name:
        return name.split(",", 1)[0].strip()
    toks = name.split()
    for k, t in enumerate(toks[1:-1], start=1):
        if t[:1].islower():  # von part
            return " ".join(toks[k:])
    return toks[-1] if toks else ""


def parse_bib(text: str) -> dict[str, tuple[str, str]]:
    """Fallback for sources shipped with .bib but no .bbl: {key: (short authors, year)}
    in natbib author-year style ('Yang et al.', 'Qu & Gouskos'). As in the AAAI .bst, only
    entries with the same full surname list and year get a/b/... suffixes (by title)."""
    l2t = LatexNodes2Text()
    entries: list[tuple[str, list[str], str, str]] = []
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", text):
        if m.group(1).lower() in ("comment", "string", "preamble"):
            continue
        start = m.start() + text[m.start() :].index("{")
        body, _ = read_group(text, start)
        fields: dict[str, str] = {}
        for f in re.finditer(r"(\w+)\s*=\s*", body or ""):
            j = f.end()
            if j < len(body) and body[j] == "{":
                val, _ = read_group(body, j)
            elif j < len(body) and body[j] == '"':
                close = body.find('"', j + 1)
                val = body[j + 1 : close if close > 0 else len(body)]
            else:
                val = re.match(r"[^,\s}]*", body[j:]).group(0)
            fields.setdefault(f.group(1).lower(), val or "")
        names = [
            n for n in re.split(r"\s+and\s+", fields.get("author", "")) if n.strip()
        ]
        surnames = [l2t.latex_to_text(_bib_surname(n)).strip() for n in names]
        entries.append(
            (
                m.group(2),
                surnames,
                re.sub(r"\D", "", fields.get("year", "")),
                fields.get("title", ""),
            )
        )
    out: dict[str, tuple[str, str]] = {}
    groups: dict[tuple[str, ...], list[tuple[str, str, str]]] = {}
    for key, sn, year, title in entries:
        if not sn or not year:
            continue
        others = sn[-1].lower() == "others"
        if len(sn) == 1:
            short = sn[0]
        elif len(sn) == 2 and not others:
            short = f"{sn[0]} & {sn[1]}"
        else:
            short = f"{sn[0]} et al."
        groups.setdefault((year, *[s.lower() for s in sn]), []).append(
            (key, short, title)
        )
    for (year, *_), items in groups.items():
        if len(items) == 1:
            out[items[0][0]] = (items[0][1], year)
            continue
        for k, (key, short, _) in enumerate(sorted(items, key=lambda x: x[2].lower())):
            out[key] = (short, year + "abcdefghijklmnopqrstuvwxyz"[k])
    return out


class TextConverter:
    def __init__(
        self,
        labels: dict[str, tuple[str, str]],
        cites: dict[str, tuple[str, str]] | None = None,
    ) -> None:
        # label -> (kind name e.g. "Table", number e.g. "3")
        self.labels = labels
        self.cites = cites or {}
        self.warnings: set[str] = set()

    def _cite(self, m: re.Match[str]) -> str:
        cmd, opts, keys = (
            m.group(1),
            re.findall(r"\[([^\]]*)\]", m.group(2) or ""),
            m.group(3),
        )
        items = []
        for key in (key.strip() for key in keys.split(",")):
            if key in self.cites:
                items.append(self.cites[key])
            else:
                self.warnings.add(f"Unresolved citation: {key}")
                items.append((f"[citation {key}]", ""))
        # '&' must be escaped, otherwise pylatexenc treats it as an alignment tab and drops it
        items = [(a.replace("&", r"\&"), y) for a, y in items]
        pre = post = ""
        if len(opts) == 1:
            post = opts[0]
        elif len(opts) >= 2:
            pre, post = opts[0], opts[1]
        if cmd == "citet":
            body = "; ".join(f"{a} ({y})" for a, y in items)
            return body + (f", {post}" if post else "")
        if cmd == "citeauthor":
            return "; ".join(a for a, _ in items)
        if cmd in ("citeyear", "citeyearpar"):
            years = "; ".join(y or a for a, y in items)
            return f"({years})" if cmd.endswith("par") else years
        body = "; ".join(f"{a}, {y}" if y else a for a, y in items)
        if cmd == "citealp":
            return body
        return (
            "("
            + (f"{pre} " if pre else "")
            + body
            + (f", {post}" if post else "")
            + ")"
        )

    def _ref(self, key: str, with_kind: bool) -> str:
        parts = []
        for k in key.split(","):
            k = k.strip()
            kind, num = self.labels.get(k, ("", ""))
            if not num:
                self.warnings.add(f"Unresolved cross-reference: {k}")
                num = f"[ref {k}]"
            parts.append(f"{kind} {num}".strip() if with_kind else num)
        return ", ".join(parts)

    def preprocess(self, s: str) -> str:
        s = _sub_cmd_with_group(s, "footnote", lambda g: f" (Footnote: {g})")
        s = _sub_cmd_with_group(s, "footnotetext", lambda g: f" (Footnote: {g})")
        s = re.sub(r"\\nocite\s*\{[^{}]*\}", "", s)
        s = re.sub(
            r"\\(cite[a-zA-Z]*)\*?\s*((?:\[[^\]]*\]\s*)*)\{([^{}]*)\}", self._cite, s
        )
        s = re.sub(
            r"\\(?:checkmark|cmark)(?![A-Za-z])|\\ding\s*\{51\}|\\ding\s*\{52\}", "✓", s
        )
        s = re.sub(r"\\xmark(?![A-Za-z])|\\ding\s*\{55\}|\\ding\s*\{56\}", "✗", s)
        s = re.sub(r"\\symbol\s*\{92\}", lambda _: r"\textbackslash{}", s)
        s = re.sub(r"\\link\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"\1 (\2)", s)
        s = re.sub(r"\\ding\s*\{(\d+)\}", lambda m: _ding(int(m[1])) or m[0], s)
        s = re.sub(r"(?<!\\)\|", PIPE, s)
        s = re.sub(
            r"\\(?:autoref|cref|Cref)\s*\{([^{}]*)\}",
            lambda m: self._ref(m.group(1), True),
            s,
        )
        s = re.sub(
            r"\\eqref\s*\{([^{}]*)\}", lambda m: f"({self._ref(m.group(1), False)})", s
        )
        s = re.sub(
            r"\\(?:ref|pageref)\s*\{([^{}]*)\}",
            lambda m: self._ref(m.group(1), False),
            s,
        )
        s = re.sub(r"\\url\s*\{([^{}]*)\}", r"\1", s)
        for cmd in UNWRAP_MACROS:
            s = _sub_cmd_with_group(s, cmd, lambda g: "{" + g + "}")
        s = re.sub(r"\\href\s*\{[^{}]*\}", "", s)
        s = NOISE_RE.sub(" ", s)
        return s

    def __call__(
        self, latex: str, *, table_cell: bool = False, keep_lines: bool = False
    ) -> str:
        s = self.preprocess(latex)
        try:
            nodes, _, _ = LatexWalker(s, tolerant_parsing=False).get_latex_nodes()
        except LatexWalkerError as exc:
            self.warnings.add(f"Retained original TeX after parse error: {exc.msg}")
            return latex.strip()
        t = ScientificText(self.warnings, table_cell).nodelist_to_text(nodes)
        t = t.replace("\u00a0", " ").replace(PIPE, "|")
        if table_cell and number_sequence(s) != number_sequence(t):
            raise PreparationError(
                f"Table cell conversion changed numeric tokens: {latex[:140]!r}"
            )
        if keep_lines:
            return "\n".join(line.strip() for line in t.splitlines()).strip()
        t = re.sub(r"[ \t]*\n[ \t]*", " ", t)
        t = re.sub(r"\s{2,}", " ", t)
        t = re.sub(r"\s+([,.;:)])", r"\1", t)
        t = re.sub(r"\(\s+", "(", t)
        return t.strip()


# --------------------------------------------------------------------------
