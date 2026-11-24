#!/bin/bash
# Build embedding.pdf. Run from anywhere. The figures must exist already
# (python paper/embedding/fig*.py from the repo root).
# Intermediate files go to a build directory outside the repo.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
TEXBIN=/orcd/software/community/001/pkg/tex-live/20251104/bin/x86_64-linux
[ -d "$TEXBIN" ] && export PATH="$TEXBIN:$PATH"
OUT="${TEXBUILD:-${TMPDIR:-/tmp}/embedding_texbuild_$USER}"
mkdir -p "$OUT"
cd "$HERE"
run() { pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$OUT" embedding.tex > "$OUT/pdflatex.out" 2>&1 || { tail -30 "$OUT/pdflatex.out"; exit 1; }; }
run
# bibtex will not write to an absolute path, so run it inside the build directory
(cd "$OUT" && BIBINPUTS="$HERE:" bibtex embedding > bibtex.out 2>&1) || { cat "$OUT/bibtex.out"; exit 1; }
run
run
cp "$OUT/embedding.pdf" "$HERE/embedding.pdf"
grep -E "Warning|Overfull" "$OUT/embedding.log" | sort | uniq -c | sort -rn | head -20
echo "wrote $HERE/embedding.pdf"
