"""Balanced TeX syntax, safe includes, and local macro expansion."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from textwrap import dedent

from .sources import PreparationError


def strip_comments(src: str) -> str:
    """Remove TeX comments. A comment also eats the newline and the leading
    whitespace of the next line, exactly as TeX does, so no spurious paragraph
    breaks appear where whole lines were commented out."""
    out: list[str] = []
    eat_next_indent = False
    for line in src.split("\n"):
        if eat_next_indent:
            line = line.lstrip()
        cut = None
        i = 0
        while True:
            j = line.find("%", i)
            if j < 0:
                break
            k, n = j - 1, 0
            while k >= 0 and line[k] == "\\":
                n += 1
                k -= 1
            if n % 2 == 0:
                cut = j
                break
            i = j + 1
        if cut is None:
            out.append(line + "\n")
            eat_next_indent = False
        else:
            out.append(line[:cut])
            eat_next_indent = True
    text = "".join(out)
    text = re.sub(r"\\begin\{comment\}.*?\\end\{comment\}", "", text, flags=re.S)
    text = re.sub(r"\\iffalse\b.*?\\fi\b", "", text, flags=re.S)
    return text


def skip_ws(s: str, i: int) -> int:
    while i < len(s) and s[i] in " \t\n":
        i += 1
    return i


def read_group(
    s: str, i: int, open_ch: str = "{", close_ch: str = "}"
) -> tuple[str | None, int]:
    """If s[i:] (after whitespace) starts with open_ch, return (content, index after
    the matching close_ch). Otherwise (None, i)."""
    j = skip_ws(s, i)
    if j >= len(s) or s[j] != open_ch:
        return None, i
    depth = 0
    k = j
    while k < len(s):
        c = s[k]
        if c == "\\":
            k += 2
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return s[j + 1 : k], k + 1
        elif open_ch == "[" and c == "{":
            # skip braces inside optional args
            _, k2 = read_group(s, k)
            k = k2
            continue
        k += 1
    raise PreparationError(f"Unclosed TeX group at offset {j}")


def read_arg(s: str, i: int) -> tuple[str, int]:
    """Read one mandatory TeX argument: a brace group or a single token."""
    g, j = read_group(s, i)
    if g is not None:
        return g, j
    j = skip_ws(s, i)
    if j < len(s) and s[j] == "\\":
        m = re.match(r"\\[A-Za-z@]+|\\.", s[j:])
        return m.group(0), j + len(m.group(0))
    return (s[j], j + 1) if j < len(s) else ("", j)


def find_env_end(s: str, start: int, env: str) -> tuple[int, int]:
    """Given index right after \\begin{env}, return (content_end, after_end)."""
    pat = re.compile(r"\\(begin|end)\{" + re.escape(env) + r"\}")
    depth = 1
    for m in pat.finditer(s, start):
        depth += 1 if m.group(1) == "begin" else -1
        if depth == 0:
            return m.start(), m.end()
    raise PreparationError(f"Unclosed TeX environment: {env}")


# --------------------------------------------------------------------------
# \input expansion and macros
# --------------------------------------------------------------------------

INPUT_RE = re.compile(
    r"(?<!\\)\\(?:input|include)(?![A-Za-z@])\s*(?:\{([^{}]+)\}|([^\s{}\\]+))"
)
# Match escaped backslashes, percent signs and comments before looking for environments.
VERBATIM_RE = re.compile(
    r"\\[\\%]|%[^\n]*|\\begin\{(?P<env>lstlisting|verbatim\*?|minted)\}"
    r"(?P<code>.*?)\\end\{(?P=env)\}|(?P<inline>\\verb\*?(?P<delim>[^a-zA-Z\s])"
    r"(?P<literal>[^\n]*?)(?P=delim))",
    re.S,
)
VERBATIM_TOKEN_RE = re.compile(r"\x00(\d+)\x00")


@dataclass(frozen=True)
class Verbatim:
    code: str
    inline: bool = False


def read_tex(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise PreparationError(
            f"Invalid UTF-8 in {path.name} at byte {exc.start}"
        ) from exc


def expand_inputs(root: Path, main_tex: str, verbatim: list[Verbatim]) -> str:
    root = root.resolve()
    return _expand_file(root, root / main_tex, (), verbatim, [0])


def _expand_file(
    root: Path,
    path: Path,
    chain: tuple[Path, ...],
    verbatim: list[Verbatim],
    expanded_size: list[int],
) -> str:
    path = path.resolve()
    if not path.is_relative_to(root):
        raise PreparationError(f"TeX include escapes source root: {path.name!r}")
    if path in chain:
        cycle = " -> ".join(p.relative_to(root).as_posix() for p in (*chain, path))
        raise PreparationError(f"Cyclic TeX include: {cycle}")
    if len(chain) >= 64:
        raise PreparationError("TeX include nesting exceeds 64 files")
    if not path.is_file():
        raise PreparationError(f"Missing TeX file: {path.relative_to(root).as_posix()}")
    text = read_tex(path)
    expanded_size[0] += len(text)
    if expanded_size[0] > 16_000_000:
        raise PreparationError("Expanded TeX input exceeds the size limit")

    def protect(m: re.Match[str]) -> str:
        if m["inline"]:
            verbatim.append(Verbatim(m["literal"], inline=True))
            return f"\x00{len(verbatim) - 1}\x00"
        env = m["env"]
        if env is None:
            return m[0]
        code = m["code"]
        if env in {"lstlisting", "minted"} and code.lstrip(" \t").startswith("["):
            _, start = read_group(code, 0, "[", "]")
            code = code[start:]
        if env == "minted":
            _, start = read_group(code, 0)
            code = code[start:]
        # Remove the line boundaries belonging to the environment delimiters.
        code = re.sub(r"\A[ \t]*\n|\n[ \t]*\Z", "", code)
        verbatim.append(Verbatim(dedent(code)))
        return f"\x00{len(verbatim) - 1}\x00"

    text = strip_comments(VERBATIM_RE.sub(protect, text))

    def include(match: re.Match[str]) -> str:
        name = (match[1] or match[2]).strip()
        relative = Path(name)
        if relative.is_absolute() or "\\" in name or ":" in name or not name:
            raise PreparationError(f"Unsupported TeX include in {path.name}: {name!r}")
        candidates = dict.fromkeys((root / relative, path.parent / relative))
        for candidate in candidates:
            for resolved in (candidate, candidate.with_name(candidate.name + ".tex")):
                if not resolved.resolve().is_relative_to(root):
                    raise PreparationError(f"TeX include escapes source root: {name!r}")
                if resolved.is_file():
                    return _expand_file(
                        root, resolved, (*chain, path), verbatim, expanded_size
                    )
        raise PreparationError(
            f"Missing TeX include {name!r} in {path.relative_to(root)}"
        )

    expanded = INPUT_RE.sub(include, text)
    if re.search(r"(?<!\\)\\(?:input|include|includeonly)(?![A-Za-z@])", expanded):
        raise PreparationError(f"Unsupported TeX include syntax in {path.name}")
    return expanded


@dataclass
class Macro:
    nargs: int
    default: str | None
    body: str


NEWCMD_RE = re.compile(r"\\(?:newcommand|providecommand|DeclareRobustCommand)\*?\s*")
DEF_RE = re.compile(r"\\def\s*(\\[A-Za-z@]+)\s*(?=\{)")


def collect_macros(text: str) -> tuple[dict[str, Macro], str]:
    """Collect \\newcommand / \\def definitions; return macros and text without them.
    \\renewcommand is deliberately ignored (it redefines LaTeX internals such as
    \\footnotesize, which must not be expanded into text)."""
    macros: dict[str, Macro] = {}
    spans: list[tuple[int, int]] = []
    for m in NEWCMD_RE.finditer(text):
        i = m.end()
        name, i2 = read_group(text, i)
        if name is None:
            nm = re.match(r"\s*(\\[A-Za-z@]+)", text[i:])
            if not nm:
                continue
            name, i2 = nm.group(1), i + nm.end()
        name = name.strip()
        if not re.fullmatch(r"\\[A-Za-z@]+", name):
            continue
        nargs_s, i3 = read_group(text, i2, "[", "]")
        nargs = int(nargs_s) if nargs_s and nargs_s.strip().isdigit() else 0
        default, i4 = read_group(text, i3, "[", "]") if nargs_s else (None, i3)
        body, i5 = read_group(text, i4)
        if body is None:
            continue
        macros[name[1:]] = Macro(nargs, default, body)
        spans.append((m.start(), i5))
    for m in DEF_RE.finditer(text):
        body, end = read_group(text, m.end())
        if body is None:
            continue
        macros[m.group(1)[1:]] = Macro(0, None, body)
        spans.append((m.start(), end))
    for a, b in sorted(spans, reverse=True):
        text = text[:a] + text[b:]
    return macros, text


def expand_macros(text: str, macros: dict[str, Macro]) -> str:
    if not macros:
        return text
    names = sorted(macros, key=len, reverse=True)
    pat = re.compile(r"\\(" + "|".join(re.escape(n) for n in names) + r")(?![A-Za-z@])")
    for _ in range(32):
        out: list[str] = []
        pos = 0
        changed = False
        for m in pat.finditer(text):
            if m.start() < pos:
                continue
            mac = macros[m.group(1)]
            i = m.end()
            args: list[str] = []
            if mac.nargs:
                n_req = mac.nargs
                if mac.default is not None:
                    opt, i2 = read_group(text, i, "[", "]")
                    args.append(opt if opt is not None else mac.default)
                    i = i2
                    n_req -= 1
                for _ in range(n_req):
                    a, i = read_arg(text, i)
                    args.append(a)
            body = re.sub(
                r"#([1-9])",
                lambda arg: args[int(arg[1]) - 1]
                if int(arg[1]) <= len(args)
                else arg[0],
                mac.body,
            )
            out.append(text[pos : m.start()])
            out.append(body)
            pos = i
            changed = True
        out.append(text[pos:])
        text = "".join(out)
        if len(text) > 16_000_000:
            raise PreparationError("Expanded macro output exceeds the size limit")
        if not changed:
            break
    else:
        unresolved = pat.search(text)
        if unresolved:
            raise PreparationError(
                f"Cyclic or too deeply nested TeX macro: {unresolved[0]}"
            )
    return re.sub(r"\\xspace(?![A-Za-z])", "", text)


# --------------------------------------------------------------------------
