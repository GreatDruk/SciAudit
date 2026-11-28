"""Extract ordered prose, headings, captions, tables, and listings."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .latex_text import MATH_ENVS, TextConverter, parse_bbl, parse_bib
from .latex_utils import (
    VERBATIM_TOKEN_RE,
    Verbatim,
    collect_macros,
    expand_inputs,
    expand_macros,
    find_env_end,
    read_group,
    read_tex,
)
from .sources import PreparationError
from .tables import TAB_BEGIN_RE, find_tabulars, parse_table, split_depth0

BOX_ENVS = ["framed", "tcolorbox", "mdframed"]
FLOAT_ENVS = [
    "table*",
    "table",
    "wraptable",
    "figure*",
    "figure",
    "wrapfigure",
    "algorithm*",
    "algorithm",
]
LIST_RE = re.compile(
    r"\\(?:begin|end)\{(?:itemize|enumerate|description)\}(?:\s*\[[^\]]*\])?"
)


def collect_float_names(text: str) -> dict[str, str]:
    defaults: dict[str, str] = {}
    names: dict[str, str] = {}
    for m in re.finditer(r"\\(newfloat|floatname)(?![A-Za-z@])", text):
        env, i = read_group(text, m.end())
        if not env or not env.strip():
            continue
        env = env.strip()
        if m[1] == "newfloat":
            placement, i = read_group(text, i)
            extension, _ = read_group(text, i)
            if placement is not None and extension is not None:
                defaults[env] = env.capitalize()
        else:
            name, _ = read_group(text, i)
            if name and name.strip():
                names[env] = name.strip()
    return {env: names.get(env, default) for env, default in defaults.items()}


@dataclass
class Block:
    kind: str
    section: str
    text: str
    label: str | None = None
    values: tuple[str, ...] = ()
    anchor: str = ""
    group: int | None = None


@dataclass
class Event:
    type: str  # text | section | float | abstract | appendix
    payload: dict


def tokenize(body: str, float_names: dict[str, str]) -> list[Event]:
    envs = FLOAT_ENVS + BOX_ENVS + ["abstract", "thebibliography", *sorted(MATH_ENVS)]
    envs += [variant for env in float_names for variant in (env, env + "*")]
    token_re = re.compile(
        r"\\(?P<sec>section|subsection|subsubsection|paragraph|subparagraph)"
        r"(?P<star>\*?)(?![A-Za-z])"
        r"|\\begin\{(?P<env>" + "|".join(re.escape(env) for env in envs) + r")\}"
        r"|\\(?P<appendix>appendix)(?![A-Za-z])"
        r"|\\(?P<bib>bibliography|bibliographystyle|printbibliography)(?![A-Za-z])"
    )
    events: list[Event] = []
    pos = 0
    while True:
        m = token_re.search(body, pos)
        if not m:
            events.append(Event("text", {"latex": body[pos:]}))
            break
        events.append(Event("text", {"latex": body[pos : m.start()]}))
        if m.group("sec"):
            _, i = read_group(body, m.end(), "[", "]")
            title, i = read_group(body, i)
            events.append(
                Event(
                    "section",
                    {
                        "level": m.group("sec"),
                        "star": bool(m.group("star")),
                        "title": title or "",
                    },
                )
            )
            pos = i
        elif m.group("env"):
            env = m.group("env")
            start = m.end()
            end, after = find_env_end(body, start, env)
            if env in MATH_ENVS:
                events.append(
                    Event(
                        "math",
                        {
                            "env": env,
                            "body": body[start:end],
                            "source": body[m.start() : after],
                        },
                    )
                )
            elif env != "thebibliography":
                if env in FLOAT_ENVS or env.removesuffix("*") in float_names:
                    _, start = read_group(body, start, "[", "]")
                if env in {"wrapfigure", "wraptable"}:
                    _, start = read_group(body, start)
                    _, start = read_group(body, start, "[", "]")
                    _, start = read_group(body, start)
                event_type = (
                    env if env == "abstract" else "box" if env in BOX_ENVS else "float"
                )
                events.append(Event(event_type, {"env": env, "body": body[start:end]}))
            pos = after
        elif m.group("appendix"):
            events.append(Event("appendix", {}))
            pos = m.end()
        else:  # bibliography commands: drop with their argument
            _, i = read_group(body, m.end(), "[", "]")
            _, i = read_group(body, i)
            pos = i
    return events


def float_kind(env: str, float_names: dict[str, str]) -> str:
    name = float_names.get(env.removesuffix("*"))
    if name is not None:
        return name
    if env.startswith("table") or env == "wraptable":
        return "Table"
    if env.startswith("figure") or env == "wrapfigure":
        return "Figure"
    return "Algorithm"


def commands_with_argument(body: str, pattern: str) -> list[tuple[int, int, str]]:
    commands = []
    cursor = 0
    for m in re.finditer(pattern, body):
        if m.start() < cursor:
            continue
        _, i = read_group(body, m.end(), "[", "]")
        g, end = read_group(body, i)
        if g is not None:
            commands.append((m.start(), end, g))
            cursor = end
    return commands


CAPTION = r"\\caption(?:of\s*\{[^{}]*\})?\*?(?![A-Za-z])"
LABEL = re.compile(r"\\label\s*\{([^{}]*)\}")


def number_everything(
    events: list[Event], float_names: dict[str, str]
) -> dict[str, tuple[str, str]]:
    """First pass: assign numbers to sections/floats and build the label map."""
    labels: dict[str, tuple[str, str]] = {}
    sec = sub = subsub = 0
    appendix = False
    counters: dict[str, int] = {}
    last_section_num: str | None = None
    equation = 0
    for ev in events:
        if ev.type == "appendix":
            appendix, sec, sub, subsub = True, 0, 0, 0
        elif ev.type == "section":
            lvl, star = ev.payload["level"], ev.payload["star"]
            if lvl in {"paragraph", "subparagraph"} or star:
                ev.payload["num"] = None
                continue
            if lvl == "section":
                sec, sub, subsub = sec + 1, 0, 0
            elif lvl == "subsection":
                sub, subsub = sub + 1, 0
            else:
                subsub += 1
            top = chr(ord("A") + sec - 1) if appendix else str(sec)
            num = (
                top
                + (f".{sub}" if lvl != "section" else "")
                + (f".{subsub}" if lvl == "subsubsection" else "")
            )
            ev.payload["num"] = num
            last_section_num = num
        elif ev.type == "float":
            kind = float_kind(ev.payload["env"], float_names)
            if commands_with_argument(ev.payload["body"], CAPTION):
                counters[kind] = counters.get(kind, 0) + 1
                ev.payload["num"] = str(counters[kind])
                for lm in re.finditer(r"\\label\s*\{([^{}]*)\}", ev.payload["body"]):
                    labels[lm.group(1)] = (kind, str(counters[kind]))
            else:
                ev.payload["num"] = None
        elif ev.type == "math":
            env, body = ev.payload["env"], ev.payload["body"]
            rows = (
                split_depth0(body, "\\\\")
                if env.startswith(("align", "gather"))
                else [body]
            )
            numbers = []
            for row in rows:
                if not row.strip():
                    continue
                numbered = not env.endswith("*") and env not in {"displaymath", "math"}
                numbered = numbered and not re.search(r"\\(?:nonumber|notag)\b", row)
                equation += numbered
                tag = commands_with_argument(row, r"\\tag\*?(?![A-Za-z])")
                number = tag[0][2] if tag else str(equation) if numbered else ""
                if number:
                    numbers.append(number)
                for match in LABEL.finditer(row):
                    if number:
                        labels[match[1]] = ("Equation", number)
            ev.payload["numbers"] = numbers
        elif ev.type == "text":
            latex = ev.payload["latex"]
            for lm in re.finditer(r"\\label\s*\{([^{}]*)\}", latex):
                key = lm.group(1)
                if latex[: lm.start()].strip() == "" and last_section_num:
                    labels[key] = ("Section", last_section_num)
            if latex.strip():
                last_section_num = None
    return labels


def box_text(body: str, conv: TextConverter) -> str:
    opts, i = read_group(body, 0, "[", "]")
    title = ""
    if opts:
        tm = re.search(r"title\s*=\s*(\{(?:[^{}]|\{[^{}]*\})*\}|[^,\]]+)", opts)
        if tm:
            argument = tm[1].strip()
            title = conv(argument[1:-1] if argument.startswith("{") else argument)
    parts = [conv(p, keep_lines=True) for p in split_paragraphs(body[i:])]
    txt = "\n".join(p for p in parts if p)
    return f"[{title}] {txt}" if title and txt else txt


def split_paragraphs(latex: str) -> list[str]:
    latex = LIST_RE.sub("\n\n", latex)
    latex = re.sub(
        r"\\item\s*(?:\[([^\]]*)\])?",
        lambda m: "\n\n" + (f"{m.group(1)} " if m.group(1) else "• "),
        latex,
    )
    parts = []
    depth = cursor = 0
    # A typesetting group can span several blank lines, especially in boxes.
    boundaries = re.finditer(r"\\par\b|\\[^\w\s]|[{}]|\n[ \t]*\n+", latex)
    for match in boundaries:
        marker = match[0]
        if marker == "{":
            depth += 1
        elif marker == "}":
            depth -= 1
        elif depth == 0 and (marker == r"\par" or marker.startswith("\n")):
            parts.append(latex[cursor : match.start()])
            cursor = match.end()
    parts.append(latex[cursor:])
    return [part for part in parts if part.strip()]


@dataclass
class ParsedPaper:
    title: str
    blocks: list[Block]
    warnings: list[str]


def parse_latex_paper(src_dir: Path, main_tex: str = "main.tex") -> ParsedPaper:
    verbatim: list[Verbatim] = []
    full = expand_inputs(src_dir, main_tex, verbatim)
    macros, full = collect_macros(full)
    full = expand_macros(full, macros)
    float_names = collect_float_names(full)
    warnings: list[str] = []

    # Title
    dm = re.search(r"\\begin\{document\}", full)
    if dm is None:
        raise PreparationError("No document environment in the active TeX source")
    end, _ = find_env_end(full, dm.end(), "document")
    body = full[dm.end() : end]
    abstract = re.search(r"\\begin\{abstract\}", body)
    if abstract:
        body = body[abstract.start() :]
    else:
        warnings.append("no abstract environment found")

    events = tokenize(body, float_names)
    labels = number_everything(events, float_names)
    cites: dict[str, tuple[str, str]] = {}
    for bbl in sorted(src_dir.rglob("*.bbl")):
        cites.update(parse_bbl(read_tex(bbl)))
    if not cites:
        for bib in sorted(src_dir.rglob("*.bib")):
            cites.update(parse_bib(read_tex(bib)))
        if cites:
            warnings.append(
                "no .bbl found: citations rebuilt from .bib (author-year approximation)"
            )
    conv = TextConverter(labels, cites)
    join_prose_around_empty_wraps(events, conv)
    titles = commands_with_argument(full, r"\\(?:icmltitle|title)(?![A-Za-z])")
    title = conv(titles[0][2].replace("\\\\", " ")) if titles else ""
    blocks: list[Block] = []
    section = "Front matter"
    for group, event in enumerate(events):
        payload = event.payload
        if event.type == "appendix":
            continue
        if event.type == "abstract":
            section = "Abstract"
            blocks.extend(prose_blocks(payload["body"], section, conv, verbatim))
        elif event.type == "section":
            heading = conv(payload["title"])
            if payload["level"] not in {"paragraph", "subparagraph"}:
                number = payload.get("num")
                section = f"{number} {heading}" if number else heading
            blocks.append(Block("heading", section, heading))
        elif event.type == "math":
            numbers = payload["numbers"]
            label = "Equation " + ", ".join(numbers) if numbers else None
            source = LABEL.sub("", payload["source"]).strip()
            blocks.append(Block("other", section, source, label=label))
        elif event.type == "text":
            blocks.extend(prose_blocks(payload["latex"], section, conv, verbatim))
        elif event.type == "box":
            value = box_text(payload["body"], conv)
            if value:
                blocks.append(Block("text", section, restore_literals(value, verbatim)))
        elif event.type == "float":
            blocks.extend(
                float_blocks(event, group, section, conv, float_names, verbatim)
            )
    if not blocks:
        raise PreparationError("No scientific content extracted from the source")
    return ParsedPaper(title, blocks, warnings + sorted(conv.warnings))


def join_prose_around_empty_wraps(events: list[Event], conv: TextConverter) -> None:
    for i in range(1, len(events) - 1):
        event = events[i]
        if event.type != "float" or event.payload["env"] != "wrapfigure":
            continue
        if conv.preprocess(event.payload["body"]).strip():
            continue
        before, after = events[i - 1], events[i + 1]
        if before.type != "text" or after.type != "text":
            continue
        left, right = before.payload["latex"], after.payload["latex"]
        if not left.strip() or not right.strip():
            continue
        paragraph_break = re.search(r"\n[ \t]*\n[ \t]*\Z", left) or re.match(
            r"[ \t]*\n[ \t]*\n", right
        )
        separator = "\n\n" if paragraph_break else " "
        after.payload["latex"] = left.rstrip() + separator + right.lstrip()
        before.payload["latex"] = ""


def restore_literals(text: str, verbatim: list[Verbatim]) -> str:
    return VERBATIM_TOKEN_RE.sub(lambda m: verbatim[int(m[1])].code, text)


def prose_blocks(
    latex: str, section: str, conv: TextConverter, verbatim: list[Verbatim]
) -> list[Block]:
    blocks = []
    for paragraph in split_paragraphs(latex):
        text = restore_literals(conv(paragraph), verbatim)
        if text and not re.fullmatch(r"[\W_]*", text):
            blocks.append(Block("text", section, text))
    return blocks


def float_blocks(
    event: Event,
    group: int,
    section: str,
    conv: TextConverter,
    float_names: dict[str, str],
    verbatim: list[Verbatim],
) -> list[Block]:
    payload = event.payload
    kind = float_kind(payload["env"], float_names)
    number = payload.get("num")
    label = f"{kind} {number}" if number else kind
    body = payload["body"]
    captions = commands_with_argument(body, CAPTION)
    caption = " ".join(
        restore_literals(conv(value), verbatim) for _, _, value in captions
    )
    for start, end, _ in reversed(captions):
        body = body[:start] + body[end:]
    blocks = []
    if caption:
        blocks.append(
            Block(
                "caption",
                section,
                f"{label}: {caption}",
                label,
                anchor=caption,
                group=group,
            )
        )
    else:
        conv.warnings.add(f"{label} without caption in section {section!r}")
    if kind == "Algorithm":
        source = LABEL.sub("", body).strip()
        blocks.append(
            Block(
                "other", section, f"{label} (pseudocode):\n{source}", label, group=group
            )
        )
        return blocks

    def listing(match: re.Match[str]) -> str:
        literal = verbatim[int(match[1])]
        if literal.inline:
            return match[0]
        blocks.append(
            Block(
                "other",
                section,
                f"{label} (content): {literal.code}",
                label,
                anchor=literal.code,
                group=group,
            )
        )
        return ""

    body = VERBATIM_TOKEN_RE.sub(listing, body)
    boxes = re.compile(r"\\begin\{(" + "|".join(BOX_ENVS) + r")\}")
    while match := boxes.search(body):
        end, after = find_env_end(body, match.end(), match[1])
        value = restore_literals(box_text(body[match.end() : end], conv), verbatim)
        if value:
            blocks.append(
                Block(
                    "text",
                    section,
                    f"{label} (content): {value}",
                    label,
                    anchor=value,
                    group=group,
                )
            )
        body = body[: match.start()] + body[after:]
    for env, table in find_tabulars(body):
        for row in parse_table(env, table, conv, label, caption):
            blocks.append(
                Block(
                    "table",
                    section,
                    restore_literals(row.text, verbatim),
                    label,
                    row.values,
                    caption,
                    group,
                )
            )
    while match := TAB_BEGIN_RE.search(body):
        _, after = find_env_end(body, match.end(), match[1])
        body = body[: match.start()] + body[after:]
    notes = restore_literals(conv(body), verbatim)
    if notes and re.search(r"[A-Za-z]{2}", notes):
        blocks.append(
            Block(
                "text",
                section,
                f"{label} (notes): {notes}",
                label,
                anchor=notes,
                group=group,
            )
        )
    if kind == "Table" and not any(block.kind == "table" for block in blocks):
        raise PreparationError(f"{label}: no table rows found in {section}")
    return blocks
