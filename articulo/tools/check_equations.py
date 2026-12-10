#!/usr/bin/env python3
"""Compare every display equation of articulo/main.tex with the proposal block it cites.

An article equation (equation/align/gather/multline environment or \\[...\\]) must be
followed by `% fuente: proposals/<file>.md:<line>` naming any line inside the
`$$ ... $$` block of the source revision (usually the `\\tag{N}` line).
Both bodies are normalised (tags, labels, spacing commands and whitespace removed;
\\left/\\right and \\bigl/\\bigr sizing dropped) and compared.

Verdicts per equation:
  MATCH    identical after normalisation
  ALIGN    identical once line breaks and alignment (&, \\\\, aligned/split) are also
           ignored: the equation was only broken to fit one column
  DIFF     differs; a character-level excerpt of the first divergence is printed
  PROSE    sourced only to experiments/, handoff/e6-runbook.md or analysis/ prose (a metric or rule v46 states in words);
           listed for manual review
  NOSRC    no `% fuente:` pointing at a proposals/ display block or experiments/ line

The article may legitimately restate notation; a DIFF is reviewed by hand, never
auto-failed. Exit status is 0 unless an equation has no usable source (NOSRC).

Usage: python3 articulo/tools/check_equations.py [articulo/main.tex] [--block ID]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BLOCK_RE = re.compile(r"^%% paper-writing block (\S+) (begin|end)")
FUENTE_RE = re.compile(r"%\s*fuente:\s*(.+)$")
REF_RE = re.compile(r"(proposals/[^\s;,]+\.md):(\d+)")
PROSE_RE = re.compile(r"((?:experiments/[^\s;,]+\.md|handoff/e6-runbook\.md|analysis/[^\s;,]+)):(\d+)")
BEGIN_RE = re.compile(r"\\begin\{(equation|align|gather|multline)\*?\}")
END_RE = re.compile(r"\\end\{(equation|align|gather|multline)\*?\}")


def normalise(tex: str) -> str:
    tex = re.sub(r"(?m)%.*$", "", tex)
    tex = re.sub(r"\\(?:tag|label)\{[^}]*\}", "", tex)
    tex = re.sub(r"\\(?:begin|end)\{(?:equation|align|gather|multline)\*?\}", "", tex)
    tex = tex.replace("$$", "").replace("\\[", "").replace("\\]", "")
    tex = re.sub(r"\\(?:left|right|bigl|bigr|Bigl|Bigr|biggl|biggr|big|Big)(?![A-Za-z])", "", tex)
    tex = re.sub(r"\\[,;:!]|\\q?quad(?![A-Za-z])|~", "", tex)
    tex = re.sub(r"\\(?:nonumber|notag)(?![A-Za-z])", "", tex)
    tex = re.sub(r"\s+", "", tex)
    tex = tex.rstrip(".,")
    return tex


def unalign(tex: str) -> str:
    tex = re.sub(r"\\(?:begin|end)\{(?:aligned|split|gathered|multlined)\}(?:\[[^\]]*\])?", "", tex)
    tex = tex.replace("\\\\", "").replace("&", "")
    tex = re.sub(r"\\(?:h?phantom)\{[^}]*\}", "", tex)
    return normalise(tex)


def source_block(path: Path, line: int) -> str | None:
    lines = path.read_text(encoding="utf-8").splitlines()
    i = line - 1
    if not (0 <= i < len(lines)):
        return None
    start = i
    while start >= 0 and lines[start].strip() != "$$" and not lines[start].lstrip().startswith("$$"):
        start -= 1
    if start < 0:
        return None
    end = start + 1 if lines[start].strip() == "$$" else start
    if lines[start].strip() != "$$" and lines[start].strip().endswith("$$") and lines[start].strip() != "$$":
        return lines[start]
    while end < len(lines) and "$$" not in lines[end]:
        end += 1
    if end >= len(lines) or end < i:
        return None
    return "\n".join(lines[start : end + 1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tex", nargs="?", default=str(ROOT / "articulo/main.tex"))
    ap.add_argument("--block")
    args = ap.parse_args()
    lines = Path(args.tex).read_text(encoding="utf-8").splitlines()
    block = None
    buf: list[str] | None = None
    counts = {"MATCH": 0, "ALIGN": 0, "DIFF": 0, "PROSE": 0, "NOSRC": 0}
    for i, raw in enumerate(lines):
        bm = BLOCK_RE.match(raw)
        if bm:
            block = bm.group(1) if bm.group(2) == "begin" else None
            continue
        if block is None or (args.block and block != args.block):
            continue
        code = raw.split("%", 1)[0] if not raw.lstrip().startswith("%") else ""
        if buf is None and (BEGIN_RE.search(code) or code.strip().startswith("\\[")):
            buf = []
        if buf is None:
            continue
        buf.append(raw)
        if END_RE.search(code) or code.strip().endswith("\\]"):
            body = "\n".join(buf)
            buf = None
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            f = FUENTE_RE.search(raw) or FUENTE_RE.search(nxt)
            refs = REF_RE.findall(f.group(1)) if f else []
            if not refs and f and PROSE_RE.search(f.group(1)):
                counts["PROSE"] += 1
                print(f"PROSE [{block}] line {i+1}: {f.group(1).strip()[:120]}")
                continue
            if not refs:
                counts["NOSRC"] += 1
                print(f"NOSRC [{block}] line {i+1}")
                continue
            src_bodies = []
            for p, ln in refs:
                sb = source_block(ROOT / p, int(ln))
                if sb:
                    src_bodies.append((p, ln, sb))
            if not src_bodies:
                counts["NOSRC"] += 1
                print(f"NOSRC [{block}] line {i+1}: cited line is not inside a $$ block")
                continue
            art = normalise(body)
            src = "".join(normalise(sb) for _, _, sb in src_bodies)
            if art == src:
                counts["MATCH"] += 1
                continue
            if unalign(body) == "".join(unalign(sb) for _, _, sb in src_bodies):
                counts["ALIGN"] += 1
                continue
            counts["DIFF"] += 1
            k = next((j for j, (a, b) in enumerate(zip(art, src)) if a != b), min(len(art), len(src)))
            print(f"DIFF  [{block}] line {i+1} vs {src_bodies[0][0].split('/')[-1]}:{src_bodies[0][1]}")
            print(f"      article: …{art[max(0,k-40):k+60]}")
            print(f"      source : …{src[max(0,k-40):k+60]}")
    print(f"MATCH {counts['MATCH']}  ALIGN {counts['ALIGN']}  DIFF {counts['DIFF']}  PROSE {counts['PROSE']}  NOSRC {counts['NOSRC']}")
    return 1 if counts["NOSRC"] else 0


if __name__ == "__main__":
    sys.exit(main())
