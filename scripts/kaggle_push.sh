#!/usr/bin/env bash
# Публикует исходники текущего коммита в приватный датасет Kaggle и запускает ноутбук.
# scripts/kaggle_push.sh <kernel-slug> <configs...> [-- extra make_notebook flags]
set -euo pipefail
cd "$(dirname "$0")/.."
KAGGLE=.venv/bin/kaggle
USER=$($KAGGLE config view | awk '/username/{print $3}')
SLUG="$1"; shift
CONFIGS=(); EXTRA=()
while [ $# -gt 0 ]; do if [ "$1" = "--" ]; then shift; EXTRA=("$@"); break; fi; CONFIGS+=("$1"); shift; done
REF=$(git rev-parse HEAD); SHORT=${REF:0:7}
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "uncommitted changes"; exit 1; }

DS=$(mktemp -d); trap 'rm -rf "$DS"' EXIT
git archive --format=tar HEAD | (mkdir -p "$DS/x" && tar x -C "$DS/x")
echo "$REF" > "$DS/x/COMMIT"
tar czf "$DS/src-$SHORT.tar.gz" -C "$DS/x" . && rm -rf "$DS/x"
cat > "$DS/dataset-metadata.json" <<J
{"title": "ai-tutor-src", "id": "$USER/ai-tutor-src", "licenses": [{"name": "other"}]}
J
if $KAGGLE datasets status "$USER/ai-tutor-src" >/dev/null 2>&1; then
  $KAGGLE datasets version -p "$DS" -m "src $SHORT" -q --dir-mode zip
else
  $KAGGLE datasets create -p "$DS" -q
fi
for _ in $(seq 1 30); do
  st=$($KAGGLE datasets status "$USER/ai-tutor-src" 2>/dev/null || true); echo "dataset: $st"
  [ "$st" = "ready" ] && break; sleep 10
done

KD=kaggle/kernels/$SLUG; mkdir -p "$KD"
.venv/bin/python scripts/make_notebook.py --ref "$REF" --configs "${CONFIGS[@]}" "${EXTRA[@]}" --out "$KD/notebook.ipynb"
cat > "$KD/kernel-metadata.json" <<J
{"id": "$USER/$SLUG", "title": "$SLUG", "code_file": "notebook.ipynb", "language": "python",
 "kernel_type": "notebook", "is_private": true, "enable_gpu": true, "enable_internet": true,
 "machine_shape": "NvidiaTeslaT4", "dataset_sources": ["$USER/ai-tutor-src"], "competition_sources": [], "kernel_sources": []}
J
$KAGGLE kernels push -p "$KD" --accelerator NvidiaTeslaT4
