#!/bin/bash
# Build a draft to PDF. Run from anywhere.
#   bash paper/embedding/build.sh                      builds embedding.pdf
#   bash paper/embedding/build.sh embedding_reduced    builds embedding_reduced.pdf
# The figures must exist already (python paper/embedding/fig*.py from the repo root).
# Intermediate files go to a build directory outside the repo.
set -e
DOC="${1:-embedding}"
HERE="$(cd "$(dirname "$0")" && pwd)"
TEXBIN=/orcd/software/community/001/pkg/tex-live/20251104/bin/x86_64-linux
[ -d "$TEXBIN" ] && export PATH="$TEXBIN:$PATH"
OUT="${TEXBUILD:-${TMPDIR:-/tmp}/embedding_texbuild_$USER}"
mkdir -p "$OUT"
cd "$HERE"
run() { pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$OUT" "$DOC.tex" > "$OUT/pdflatex.out" 2>&1 || { tail -30 "$OUT/pdflatex.out"; exit 1; }; }
run
# bibtex will not write to an absolute path, so run it inside the build directory
(cd "$OUT" && BIBINPUTS="$HERE:" bibtex "$DOC" > bibtex.out 2>&1) || { cat "$OUT/bibtex.out"; exit 1; }
run
run
cp "$OUT/$DOC.pdf" "$HERE/$DOC.pdf"
grep -E "Warning|Overfull" "$OUT/$DOC.log" | sort | uniq -c | sort -rn | head -20
echo "wrote $HERE/$DOC.pdf"
