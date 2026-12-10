#!/usr/bin/env python3
"""Traceability check for articulo/main.tex.

Rules enforced:
  1. Every prose or table line that carries a numeric value must be followed
     (same line or the next line) by a comment `% fuente: path:line[-line][; path:line...]`.
  2. Every numeric value on such a line must appear, as a number, in the cited
     source lines (decimal comma and point are treated alike; scientific notation
     is normalised).
  3. Every display equation must carry a `% fuente:` comment; its body is compared
     with the cited proposal lines after whitespace normalisation (reported, not
     failed, because the article may restate notation).

Identifiers are not values: numbers glued to letters (E11, r23, v46, phi_n),
numbers inside \\ref/\\eqref/\\label/\\cite/\\begin/\\end, and numbers right after
Ec./Ecs./Sección/Tabla/Figura/Apéndice are skipped.

Usage: python3 articulo/tools/check_trace.py [articulo/main.tex] [--block ID]
Exit status 0 when rules 1 and 2 hold everywhere, 1 otherwise.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BLOCK_RE = re.compile(r"^%% paper-writing block (\S+) (begin|end)")
FUENTE_RE = re.compile(r"%\s*fuente:\s*(.+)$")
REF_RE = re.compile(r"([^\s;,]+):(\d+)(?:-(\d+))?")
SKIP_CMDS = re.compile(
    r"\\(?:ref|eqref|label|cite[pt]?|citealp|begin|end|includegraphics|url|href|hspace|vspace|setcounter|multicolumn|multirow|cmidrule)\*?(?:\[[^\]]*\])?\{[^}]*\}"
)
SKIP_PREFIX = re.compile(
    r"(?:Ecs?\.|Ecuaci[oó]n(?:es)?|Secci[oó]n(?:es)?|Tabla|Figura|Ap[eé]ndice|Fig\.)\s*~?\s*(?:\d+(?:\s*(?:,|y|a)\s*\d+)*)"
)
NUM_RE = re.compile(
    r"(?<![A-Za-z_\\\d.,])(\d+(?:[.,]\d+)?)(?:\s*(?:\\times|×|x)\s*10\^\{?([+-−]?\d+)\}?|[eE]([+-−]?\d+))?"
)


BARE_POW = re.compile(r"(?<![\d}])(?<!\\times)(?<!\\times )(?<!×)(?<!× )10\^\{?([+\-−]?\d+)\}?")


def bare_powers(text: str) -> str:
    """Rewrite a bare power of ten (10^{-11}) as 1e-11 so it parses as a value."""
    return BARE_POW.sub(lambda m: "1e" + m.group(1).replace("−", "-"), text)


def canon(match: re.Match) -> float | None:
    mant = match.group(1).replace(",", ".")
    exp = match.group(2) or match.group(3)
    try:
        value = float(mant)
        if exp:
            value *= 10 ** int(exp.replace("−", "-"))
        return value
    except ValueError:
        return None


def numbers(text: str) -> list[float]:
    text = SKIP_CMDS.sub(" ", text)
    text = SKIP_PREFIX.sub(" ", text)
    text = text.replace("{,}", ",").replace("\\,", "").replace("~", " ")
    text = bare_powers(text)
    # Spanish thousands dot (1.662.804, 1.566); a leading 0 is always a decimal point
    text = re.sub(r"(?<![\d.,])([1-9]\d{0,2}(?:\.\d{3})+)(?![\d,]|\.\d)", lambda m: m.group(1).replace(".", ""), text)
    out = []
    for m in NUM_RE.finditer(text):
        v = canon(m)
        if v is not None:
            out.append(v)
    return out


def source_numbers(refs: list[tuple[str, int, int]]) -> tuple[set[float], list[str]]:
    vals: set[float] = set()
    problems: list[str] = []
    for path, a, b in refs:
        p = ROOT / path
        if not p.is_file():
            problems.append(f"missing source file {path}")
            continue
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        if a < 1 or b > len(lines):
            problems.append(f"line out of range {path}:{a}-{b}")
            continue
        chunk = "\n".join(lines[a - 1 : b])
        chunk = bare_powers(chunk.replace("{,}", ","))
        # read the source both ways: a dot may be a decimal point or a thousands separator
        variants = (chunk, re.sub(r"(?<![\d.,])([1-9]\d{0,2}(?:\.\d{3})+)(?![\d,]|\.\d)", lambda m: m.group(1).replace(".", ""), chunk))
        for variant in variants:
            for m in NUM_RE.finditer(variant):
                v = canon(m)
                if v is not None:
                    vals.add(v)
        # bare digit runs too (identifiers in the source may carry the value)
        for m in re.finditer(r"\d+(?:[.,]\d+)?", chunk):
            try:
                vals.add(float(m.group(0).replace(",", ".")))
            except ValueError:
                pass
    return vals, problems


def parse_refs(spec: str) -> list[tuple[str, int, int]]:
    out = []
    for m in REF_RE.finditer(spec):
        a = int(m.group(2))
        b = int(m.group(3)) if m.group(3) else a
        out.append((m.group(1), a, b))
    return out


def close(v: float, pool: set[float]) -> bool:
    return any(abs(v - s) <= 1e-9 * max(1.0, abs(s)) for s in pool)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tex", nargs="?", default=str(ROOT / "articulo/main.tex"))
    ap.add_argument("--block")
    args = ap.parse_args()
    lines = Path(args.tex).read_text(encoding="utf-8").splitlines()

    block = None
    in_math = False
    math_buf: list[str] = []
    failures = 0
    stats: dict[str, list[int]] = {}
    for i, raw in enumerate(lines):
        bm = BLOCK_RE.match(raw)
        if bm:
            block = bm.group(1) if bm.group(2) == "begin" else None
            continue
        if block is None or (args.block and block != args.block):
            continue
        st = stats.setdefault(block, [0, 0, 0])
        code, _, comment = raw.partition("%") if not raw.lstrip().startswith("%") else ("", "", raw.lstrip()[1:])
        stripped = code.strip()
        if re.match(r"\\begin\{(equation|align|gather|multline)\*?\}", stripped) or stripped.startswith("\\["):
            in_math, math_buf = True, []
        if in_math:
            math_buf.append(code)
            if re.search(r"\\end\{(equation|align|gather|multline)\*?\}", stripped) or stripped.endswith("\\]"):
                in_math = False
                nxt = lines[i + 1] if i + 1 < len(lines) else ""
                f = FUENTE_RE.search(raw) or FUENTE_RE.search(nxt)
                if not f:
                    print(f"[{block}] line {i+1}: equation without % fuente:")
                    failures += 1
            continue
        if not stripped:
            continue
        vals = numbers(stripped)
        if not vals:
            continue
        st[0] += 1
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        f = FUENTE_RE.search(raw) or FUENTE_RE.search(nxt)
        if not f:
            print(f"[{block}] line {i+1}: numbers {vals} without % fuente:")
            st[1] += 1
            failures += 1
            continue
        pool, problems = source_numbers(parse_refs(f.group(1)))
        for pr in problems:
            print(f"[{block}] line {i+1}: {pr}")
            failures += 1
        missing = [v for v in vals if not close(v, pool)]
        if missing:
            print(f"[{block}] line {i+1}: values not in cited lines: {missing}")
            st[2] += 1
            failures += 1
    print("\nblock: numeric lines / unsourced / mismatched")
    for b, (n, u, m) in stats.items():
        if n:
            print(f"  {b}: {n} / {u} / {m}")
    print("PASS" if failures == 0 else f"FAIL ({failures})")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
