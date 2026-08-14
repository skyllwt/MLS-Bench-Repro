#!/usr/bin/env bash
# survey-fetch.sh <slug> <arxiv-id> [github-url] [hf-dataset]
# 按 docs/survey/CONVENTION.md 拉齐 paper(pdf+tex) / code / data。幂等，可重跑。
set -uo pipefail

SLUG="${1:?slug}"; ARXIV="${2:-}"; GH="${3:-}"; HFDS="${4:-}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIR="$ROOT/docs/survey/$SLUG"
SSD="$SCRATCH/survey/$SLUG"
export PATH="$PATH:/root/.local/bin"

mkdir -p "$DIR"/{paper/tex,site} "$SSD"/{code,data}
ln -sfn "$SSD/code" "$DIR/code"
ln -sfn "$SSD/data" "$DIR/data"

ok(){ echo "  ✓ $*"; }; bad(){ echo "  ✗ $*"; }

if [[ -n "$ARXIV" ]]; then
  echo "[paper] arXiv $ARXIV"
  curl -sSL --max-time 120 -o "$DIR/paper/paper.pdf" "https://arxiv.org/pdf/$ARXIV" \
    && [[ $(stat -c%s "$DIR/paper/paper.pdf") -gt 20000 ]] && ok "paper.pdf $(du -h "$DIR/paper/paper.pdf"|cut -f1)" || bad "pdf"
  pdftotext "$DIR/paper/paper.pdf" "$DIR/paper/paper.txt" 2>/dev/null && ok "paper.txt" || bad "pdftotext"
  curl -sSL --max-time 180 -o /tmp/eprint-$SLUG "https://arxiv.org/e-print/$ARXIV" \
    && tar -xzf /tmp/eprint-$SLUG -C "$DIR/paper/tex" 2>/dev/null \
    && ok "tex: $(find "$DIR/paper/tex" -name '*.tex' | wc -l) .tex" || bad "e-print (可能是单文件/非gz)"
fi

if [[ -n "$GH" ]]; then
  echo "[code] $GH"
  NAME=$(basename "$GH" .git)
  if [[ -d "$SSD/code/$NAME/.git" ]]; then git -C "$SSD/code/$NAME" pull -q && ok "pull $NAME"
  else git clone -q --depth 1 --recurse-submodules "$GH" "$SSD/code/$NAME" && ok "clone $NAME $(du -sh "$SSD/code/$NAME"|cut -f1)" || bad "clone"; fi
fi

if [[ -n "$HFDS" ]]; then
  echo "[data] hf:$HFDS"
  hf download "$HFDS" --repo-type dataset --local-dir "$SSD/data/$(basename "$HFDS")" >/dev/null 2>&1 \
    && ok "data $(du -sh "$SSD/data/$(basename "$HFDS")"|cut -f1)" || bad "hf download"
fi

echo "[done] $DIR"; ls "$DIR"
