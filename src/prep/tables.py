"""Read logical cells and emit self-contained LaTeX table rows."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .latex_text import TextConverter
from .latex_utils import find_env_end, read_group, skip_ws
from .sources import PreparationError

TAB_ENVS = [
    "tabular*",
    "tabularx",
    "tabulary",
    "tabular",
    "longtblr",
    "tblr",
    "longtable",
]
TAB_BEGIN_RE = re.compile(
    r"\\begin\{(" + "|".join(re.escape(e) for e in TAB_ENVS) + r")\}"
)
RULE_RE = re.compile(
    r"\\(?:toprule|midrule|bottomrule|hline|hdashline|"
    r"specialrule\s*\{[^{}]*\}\s*\{[^{}]*\}\s*\{[^{}]*\}|"
    r"cmidrule\s*(?:\([^)]*\))?\s*\{[^{}]*\}|cline\s*\{[^{}]*\}|"
    r"addlinespace\s*(?:\[[^\]]*\])?)(?![A-Za-z])"
)
FULL_RULE_RE = re.compile(r"\\(?:midrule|hline|hdashline|specialrule)(?![A-Za-z])")
NUMERIC_RE = re.compile(
    r"[\s\d.,%±∓+\-−–()\[\]/×·x*~<>≤≥≈↑↓Ee^{}]*\d"
    r"[\s\d.,%±∓+\-−–()\[\]/×·x*~<>≤≥≈↑↓Ee^{}]*"
)


def is_numeric(t: str) -> bool:
    t = t.replace("**", "").strip()
    return t in {"-", "–", "—", "N/A", "n/a"} or bool(NUMERIC_RE.fullmatch(t))


def find_tabulars(body: str) -> list[tuple[str, str]]:
    """Return [(env, inner_body)] for top-level tabular-like environments."""
    res = []
    pos = 0
    while True:
        m = TAB_BEGIN_RE.search(body, pos)
        if not m:
            break
        env = m.group(1)
        end, after = find_env_end(body, m.end(), env)
        inner = body[m.end() : end]
        # skip column spec arguments
        i = 0
        if env in ("tabular*", "tabularx", "tabulary"):
            _, i = read_group(inner, i)  # width
        _, i = read_group(inner, i, "[", "]")
        _, i = read_group(inner, i)  # spec (for tblr: the whole key-value config)
        res.append((env, inner[i:]))
        pos = after
    return res


def flatten_inner_tabulars(s: str) -> str:
    """Keep inner table row and cell boundaries inside their parent cell."""
    pat = re.compile(
        r"\\begin\{tabular\}\s*(?:\[[^\]]*\])?\s*\{[^{}]*\}"
        r"((?:(?!\\begin\{tabular\}).)*?)\\end\{tabular\}",
        re.S,
    )

    def render(match: re.Match[str]) -> str:
        rows = [
            split_depth0(row, "&")
            for row in split_depth0(match[1], "\\\\")
            if row.strip()
        ]
        if all(len(row) == 1 for row in rows):
            return "{" + " ".join(row[0].strip() for row in rows) + "}"
        content = " / ".join(r" \& ".join(cell.strip() for cell in row) for row in rows)
        return "{[nested table: " + content + "]}"

    while True:
        new = pat.sub(render, s)
        if new == s:
            return s
        s = new


def split_depth0(s: str, sep: str) -> list[str]:
    """Split on sep ('\\\\' or '&') outside groups and nested environments."""
    parts, depth, cursor, i = [], 0, 0, 0
    environments: list[str] = []
    marker = re.compile(r"\\(begin|end)\{([^{}]+)\}")
    while i < len(s):
        match = marker.match(s, i)
        if match:
            if match[1] == "begin":
                environments.append(match[2])
            elif not environments or environments.pop() != match[2]:
                raise PreparationError(f"Unbalanced nested TeX environment: {match[2]}")
            i = match.end()
            continue
        if depth == 0 and not environments and s.startswith(sep, i):
            parts.append(s[cursor:i])
            i += len(sep)
            if sep == "\\\\":
                _, i = read_group(s, i, "[", "]")
            cursor = i
            continue
        if s[i] == "\\":
            i += 2
            continue
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
        i += 1
    if depth or environments:
        raise PreparationError(
            "Unbalanced TeX group or environment while splitting rows"
        )
    parts.append(s[cursor:])
    return parts


@dataclass
class Cell:
    latex: str
    colspan: int = 1
    rowspan: int = 1


def parse_cell(raw: str) -> Cell:
    s = raw.strip()
    colspan = rowspan = 1
    m = re.match(r"\\SetCell\s*(?:\[([^\]]*)\])?\s*\{[^{}]*\}", s)
    if m:
        opts = m.group(1) or ""
        r = re.search(r"r\s*=\s*(\d+)", opts)
        c = re.search(r"c\s*=\s*(\d+)", opts)
        rowspan = int(r.group(1)) if r else 1
        colspan = int(c.group(1)) if c else 1
        s = s[m.end() :].strip()
    m = re.match(r"\\multicolumn\b\s*", s)
    if m:
        n, i = read_group(s, m.end())
        _, i = read_group(s, i)
        content, _ = read_group(s, i)
        if not n or not n.strip().isdigit() or content is None:
            raise PreparationError(f"Invalid multicolumn: {raw[:120]}")
        colspan = int(n)
        s = (content or "").strip()
    m = re.match(r"\\multirow\b\s*", s)
    if m:
        i = m.end()
        _, i = read_group(s, i, "[", "]")
        n, i = read_group(s, i)
        _, i = read_group(s, i, "[", "]")
        w, i2 = read_group(s, i)
        if w is None:  # \multirow{2}*{...}
            j = skip_ws(s, i)
            i2 = j + 1 if j < len(s) and s[j] == "*" else i
        _, i3 = read_group(s, i2, "[", "]")
        content, _ = read_group(s, i3)
        if not n or not re.fullmatch(r"-?\d+", n.strip()) or content is None:
            raise PreparationError(f"Unsupported multirow span: {raw[:120]}")
        rowspan = int(n)
        s = (content or "").strip()
    if not 0 < colspan <= 256 or not 0 < abs(rowspan) <= 1024:
        raise PreparationError("Table cell span is outside the supported range")
    return Cell(s, colspan, rowspan)


BOLD_RE = re.compile(r"\\textbf|\\bf(?![A-Za-z])|\\bfseries|\\mathbf|\\boldsymbol")


@dataclass(frozen=True)
class TableRow:
    values: tuple[str, ...]
    text: str


@dataclass(frozen=True)
class GridCell:
    text: str = ""
    bold: bool = False
    colspan: int = 1
    continuation: bool = False


def parse_table(
    env: str, body: str, conv: TextConverter, label: str, caption: str
) -> list[TableRow]:
    body = flatten_inner_tabulars(body)
    raw_rows = split_depth0(body, "\\\\")
    rows: list[list[Cell]] = []
    rule_before: list[bool] = []
    pending_rule = False
    for rr in raw_rows:
        had_rule = bool(FULL_RULE_RE.search(rr))
        rest = RULE_RE.sub(" ", rr)
        rest = re.sub(
            r"\\(?:rowcolor|cellcolor)\s*(?:\[[^\]]*\])?\s*\{[^{}]*\}", " ", rest
        )
        if not rest.strip():
            pending_rule = pending_rule or had_rule
            continue
        rows.append([parse_cell(c) for c in split_depth0(rest, "&")])
        rule_before.append(pending_rule or had_rule)
        pending_rule = False
    if not rows:
        return []

    grid = _make_grid(rows, env in {"tblr", "longtblr"}, conv, label)
    ncols = max(map(len, grid))
    for row_number, row in enumerate(grid, 1):
        if len(row) < ncols:
            conv.warnings.add(
                f"{label}: row {row_number} has {len(row)} of {ncols} logical columns"
            )
            row.extend(GridCell() for _ in range(ncols - len(row)))
    # A horizontal rule can delimit headings that are themselves numeric.
    header = next((i for i in range(1, min(5, len(grid))) if rule_before[i]), 0)
    if not header and len(grid) > 1:
        first_numeric = next(
            (
                i
                for i, row in enumerate(grid[:5])
                if any(
                    re.search(r"\d", cell.text) and is_numeric(cell.text)
                    for cell in row[1:]
                )
            ),
            0,
        )
        if first_numeric:
            header = first_numeric
            conv.warnings.add(f"{label}: inferred header from adjacent rows")
        else:
            conv.warnings.add(f"{label}: no explicit header boundary")
    colnames = _headers(grid[:header], ncols)
    result: list[TableRow] = []
    group = ""
    prefix = f"{label} ({caption})" if caption else label
    for row in grid[header:]:
        visible = [cell for cell in row if cell.text and not cell.continuation]
        if (
            len(visible) == 1
            and visible[0].colspan == ncols
            and ncols > 1
            and not is_numeric(visible[0].text)
        ):
            group = visible[0].text
            continue
        fields: list[str] = []
        values: list[str] = []
        for column, cell in enumerate(row):
            if cell.continuation:
                continue
            name = " / ".join(dict.fromkeys(colnames[column : column + cell.colspan]))
            value = cell.text
            if not value and not name:
                continue
            if value:
                values.append(value)
            if value and cell.bold:
                value = f"**{value}**"
            fields.append(f"{name} = {value or '[blank]'}" if name else value)
        if not values:
            continue
        context = f" [{group}]" if group else ""
        result.append(
            TableRow(tuple(values), f"{prefix} - row{context}: " + " | ".join(fields))
        )
    return result


def _make_grid(
    rows: list[list[Cell]], explicit_slots: bool, conv: TextConverter, label: str
) -> list[list[GridCell]]:
    grid: list[list[GridCell]] = []
    spans: list[tuple[int, int, int]] = []
    for row_index, cells in enumerate(rows):
        row: list[GridCell] = []
        raw_index = 0
        while raw_index < len(cells):
            cell = cells[raw_index]
            text = conv(cell.latex, table_cell=True)
            column = len(row)
            row.append(GridCell(text, bool(BOLD_RE.search(cell.latex)), cell.colspan))
            row.extend(
                GridCell(text, continuation=True) for _ in range(cell.colspan - 1)
            )
            if cell.rowspan != 1:
                spans.append((row_index, column, cell.rowspan))
            raw_index += 1
            if explicit_slots and cell.colspan > 1:
                placeholders = cells[raw_index : raw_index + cell.colspan - 1]
                if any(slot.latex for slot in placeholders):
                    raise PreparationError(
                        f"{label}: non-empty placeholder inside SetCell colspan"
                    )
                raw_index += cell.colspan - 1
        grid.append(row)
    for anchor, column, span in spans:
        step = 1 if span > 0 else -1
        for row in range(anchor + step, anchor + span, step):
            if not 0 <= row < len(grid):
                raise PreparationError(f"{label}: multirow extends past the table")
            source = grid[anchor][column : column + grid[anchor][column].colspan]
            for offset, cell in enumerate(source, column):
                if offset >= len(grid[row]) or grid[row][offset].text:
                    raise PreparationError(
                        f"{label}: conflicting multirow at row {row + 1}, column {offset + 1}"
                    )
                grid[row][offset] = cell
    return grid


def _headers(rows: list[list[GridCell]], width: int) -> list[str]:
    headers = []
    for column in range(width):
        parts = [
            row[column].text for row in rows if column < len(row) and row[column].text
        ]
        headers.append(" / ".join(dict.fromkeys(parts)))
    return headers


# --------------------------------------------------------------------------
