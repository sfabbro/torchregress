#!/usr/bin/env bash
# Build the GitHub Pages tree with two channels:
#
#   site_pages/        stable: newest final vX.Y.Z tag reachable from HEAD, or HEAD
#                      when this checkout is that release and the tag is not pushed yet
#   site_pages/edge/   edge: tip of origin/main (or HEAD), with an "Edge docs" banner
#
# Each channel is built from its own tree: pages, configuration and assets. The one
# exception is docs/benchmarks/, which stable takes from this checkout: those pages
# report a dated benchmark run, not the API of a release.
#
# Usage:
#   pixi run bash scripts/build_docs_pages.sh
#   pixi run bash scripts/build_docs_pages.sh --root-from-head   # local smoke: stable = HEAD
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

SITE_URL_BASE="${TORCHREGRESS_DOCS_URL:-https://astroai.github.io/torchregress}"
OUT="${TORCHREGRESS_DOCS_OUT:-$ROOT/site_pages}"
ROOT_FROM_HEAD=0
for arg in "$@"; do
  case "$arg" in
    --root-from-head) ROOT_FROM_HEAD=1 ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

if command -v zensical >/dev/null 2>&1; then
  ZENSICAL=(zensical)
elif command -v pixi >/dev/null 2>&1; then
  ZENSICAL=(pixi run --manifest-path "$ROOT/pixi.toml" zensical)
else
  echo "error: need zensical on PATH or pixi" >&2
  exit 1
fi
PYTHON="$(command -v python || command -v python3)"

# build_tree WORKDIR SITE_URL SITE_NAME CHANNEL DEST
build_tree() {
  local workdir=$1 site_url=$2 site_name=$3 channel=$4 dest=$5
  sed -e "s|^site_url = .*|site_url = \"$site_url\"|" \
      -e "s|^site_name = .*|site_name = \"$site_name\"|" \
      "$workdir/zensical.toml" > "$workdir/zensical.pages.toml"
  printf '\n[project.extra]\ndocs_channel = "%s"\n' "$channel" >> "$workdir/zensical.pages.toml"
  (
    cd "$workdir"
    rm -rf site
    "${ZENSICAL[@]}" build --clean --strict -f zensical.pages.toml
  )
  mkdir -p "$dest"
  find "$dest" -mindepth 1 -maxdepth 1 ! -name edge -exec rm -rf {} +
  cp -a "$workdir/site"/. "$dest/"
  rm -rf "$workdir/site" "$workdir/zensical.pages.toml"
}

rm -rf "$OUT"
mkdir -p "$OUT"

STABLE_REF="$("$PYTHON" "$ROOT/scripts/docs_pages.py")"
[[ "$ROOT_FROM_HEAD" -eq 1 ]] && STABLE_REF="HEAD"

echo "==> stable docs from $STABLE_REF -> $OUT/"
if [[ "$STABLE_REF" == "HEAD" ]]; then
  build_tree "$ROOT" "${SITE_URL_BASE}/" "torchregress" "stable" "$OUT"
else
  WORK="$(mktemp -d "${TMPDIR:-/tmp}/torchregress-docs-stable.XXXXXX")"
  git worktree add --quiet --detach "$WORK" "$STABLE_REF"
  rm -rf "$WORK/docs/benchmarks"
  cp -a "$ROOT/docs/benchmarks" "$WORK/docs/benchmarks"
  build_tree "$WORK" "${SITE_URL_BASE}/" "torchregress" "stable" "$OUT"
  git worktree remove --force "$WORK"
fi

echo "==> edge docs -> $OUT/edge/"
EDGE_SRC="$ROOT"
EDGE_WORK=""
if git rev-parse --verify --quiet origin/main >/dev/null \
  && [[ "$(git rev-parse HEAD)" != "$(git rev-parse origin/main)" ]] \
  && [[ "${TORCHREGRESS_EDGE_FROM_HEAD:-0}" != 1 ]]; then
  EDGE_WORK="$(mktemp -d "${TMPDIR:-/tmp}/torchregress-docs-edge.XXXXXX")"
  git worktree add --quiet --detach "$EDGE_WORK" origin/main
  EDGE_SRC="$EDGE_WORK"
  echo "    (origin/main at $(git -C "$EDGE_WORK" rev-parse --short HEAD))"
fi
build_tree "$EDGE_SRC" "${SITE_URL_BASE}/edge/" "torchregress (edge)" "edge" "$OUT/edge"
EDGE_SHA="$(git -C "$EDGE_SRC" rev-parse --short HEAD)"
[[ -n "$EDGE_WORK" ]] && git worktree remove --force "$EDGE_WORK"

NOW="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
printf 'channel=edge\ncommit=%s\nbuilt=%s\n' "$EDGE_SHA" "$NOW" > "$OUT/edge/EDGE_BUILD.txt"
printf 'channel=stable\nref=%s\nbuilt=%s\n' "$STABLE_REF" "$NOW" > "$OUT/STABLE_BUILD.txt"
echo "pages tree ready: $OUT (stable $STABLE_REF, edge $EDGE_SHA)"
