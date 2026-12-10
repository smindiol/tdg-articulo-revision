#!/usr/bin/env bash
# Verifies the review repository: source integrity, numeric traceability,
# equations against their proposal revision, and (if LaTeX is present) the build.
set -uo pipefail
cd "$(dirname "$0")/.."
status=0

echo "== Integridad de las fuentes (MANIFEST.sha256)"
python3 - <<'PY' || status=1
import hashlib, sys
bad = 0
for line in open("MANIFEST.sha256", encoding="utf-8"):
    digest, path = line.rstrip("\n").split("  ", 1)
    if hashlib.sha256(open(path, "rb").read()).hexdigest() != digest:
        print("MODIFICADO:", path); bad += 1
print("OK" if not bad else f"{bad} archivo(s) difieren del manifiesto")
sys.exit(1 if bad else 0)
PY

echo "== Trazabilidad numérica"
python3 articulo/tools/check_trace.py || status=1

echo "== Ecuaciones frente a la revisión de origen"
python3 articulo/tools/check_equations.py || status=1

if command -v pdflatex >/dev/null 2>&1 && command -v bibtex >/dev/null 2>&1; then
  echo "== Compilación (en una copia temporal; no modifica articulo/main.pdf)"
  tmp=$(mktemp -d)
  cp -r articulo "$tmp/"
  (cd "$tmp/articulo" && pdflatex -interaction=nonstopmode main >/dev/null \
     && bibtex main >/dev/null \
     && pdflatex -interaction=nonstopmode main >/dev/null \
     && pdflatex -interaction=nonstopmode main >/dev/null) || true
  errors=$(grep -c '^!' "$tmp/articulo/main.log" || true)
  undefined=$(grep -c 'undefined' "$tmp/articulo/main.log" || true)
  echo "errores de LaTeX: ${errors}; avisos de referencias o citas indefinidas: ${undefined}"
  [ "${errors}" = "0" ] || status=1
  rm -rf "$tmp"
else
  echo "== Compilación omitida: no se encontró pdflatex o bibtex"
fi

exit $status
