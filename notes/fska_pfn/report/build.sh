#!/usr/bin/env bash
# Regenerate the numerical figures and tables from the saved experiment artifacts, then build main.pdf.
# Usage (from anywhere): notes/fska_pfn/report/build.sh
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
PY=${PY:-/home/fer/miniconda3/envs/torch/bin/python}
"$PY" "$HERE/make_report_artifacts.py"
cd "$HERE"
pdflatex -interaction=nonstopmode -halt-on-error main.tex > build.log
bibtex main >> build.log
pdflatex -interaction=nonstopmode -halt-on-error main.tex >> build.log
pdflatex -interaction=nonstopmode -halt-on-error main.tex >> build.log
grep -E "undefined|Overfull|^!" main.log || echo "no undefined references, overfull boxes or errors"
echo "built $HERE/main.pdf ($(pdfinfo main.pdf | awk '/Pages/ {print $2}') pages)"
