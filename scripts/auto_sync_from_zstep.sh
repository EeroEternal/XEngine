#!/usr/bin/env bash
# Copyright (c) 2026 XEngine Contributors
# SPDX-License-Identifier: MIT
#
# Automated, fail-closed `zstep/origin/main -> XEngine` synchronizer.
#
# Fetches both repositories, checks `.zstep-sync-sha` against `zstep`'s
# `origin/main`, applies bijective transforms inside an isolated temporary
# worktree (never touching active local checkouts), runs full intranet Linux
# CI (`./scripts/ci_linux.sh --quiet`), and only on green CI commits and pushes
# (`--mode push-main` or `--mode pr`).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XENGINE_REPO="$(cd "${SCRIPT_DIR}/.." && pwd)"
ZSTEP_REPO="$(cd "${XENGINE_REPO}/.." && pwd)/zstep"
MODE="push-main"
SKIP_CI=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: ./scripts/auto_sync_from_zstep.sh [options]

Options:
  --zstep-repo <path>    Path to local zstep checkout (default: ../zstep)
  --xengine-repo <path>  Path to local XEngine checkout (default: repo root)
  --mode <push-main|pr>  Delivery mode after green CI (default: push-main)
  --skip-ci              Skip ./scripts/ci_linux.sh (not recommended)
  --dry-run              Preview pending commits/files without mutating or pushing
  -h, --help             Show this help message
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --zstep-repo)
      ZSTEP_REPO="${2:?--zstep-repo requires a value}"
      shift 2
      ;;
    --xengine-repo)
      XENGINE_REPO="${2:?--xengine-repo requires a value}"
      shift 2
      ;;
    --mode)
      MODE="${2:?--mode requires a value}"
      shift 2
      ;;
    --skip-ci)
      SKIP_CI=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [ "$MODE" != "push-main" ] && [ "$MODE" != "pr" ]; then
  echo "Error: --mode must be 'push-main' or 'pr', got '$MODE'" >&2
  exit 2
fi

LOCK_DIR="${TMPDIR:-/tmp}/xengine-auto-sync.lock"
if ! mkdir "$LOCK_DIR" 2>/dev/null; then
  if [ -f "${LOCK_DIR}/pid" ] && kill -0 "$(cat "${LOCK_DIR}/pid" 2>/dev/null || echo 0)" 2>/dev/null; then
    echo "[auto-sync] another sync process is already running (pid $(cat "${LOCK_DIR}/pid")); skipping."
    exit 0
  fi
  rm -rf "$LOCK_DIR"
  mkdir "$LOCK_DIR"
fi
printf '%s\n' "$$" >"${LOCK_DIR}/pid"

TMP_WT=""
cleanup() {
  if [ -n "$TMP_WT" ] && [ -d "$TMP_WT" ]; then
    git -C "$XENGINE_REPO" worktree remove --force "$TMP_WT" >/dev/null 2>&1 || rm -rf "$TMP_WT"
  fi
  rm -rf "$LOCK_DIR"
}
trap cleanup EXIT

echo "[auto-sync] $(date -u '+%Y-%m-%dT%H:%M:%SZ') fetching origin in zstep and XEngine..."
git -C "$ZSTEP_REPO" fetch --tags origin main
git -C "$XENGINE_REPO" fetch --tags origin main

NEW_SHA="$(git -C "$ZSTEP_REPO" rev-parse origin/main)"
LAST_SHA="$(git -C "$XENGINE_REPO" show origin/main:.zstep-sync-sha 2>/dev/null | tr -d '[:space:]' || true)"
if [ -z "$LAST_SHA" ] && [ -f "${XENGINE_REPO}/.zstep-sync-sha" ]; then
  LAST_SHA="$(tr -d '[:space:]' <"${XENGINE_REPO}/.zstep-sync-sha")"
fi

if [ -z "$LAST_SHA" ]; then
  echo "Error: missing .zstep-sync-sha in XEngine; cannot determine base commit." >&2
  exit 2
fi

if [ "$LAST_SHA" = "$NEW_SHA" ]; then
  echo "[auto-sync] up to date with zstep@${NEW_SHA:0:7}."
  exit 0
fi

if ! git -C "$ZSTEP_REPO" merge-base --is-ancestor "$LAST_SHA" "$NEW_SHA"; then
  echo "Error: zstep ${LAST_SHA:0:7} is not an ancestor of origin/main (${NEW_SHA:0:7}); manual reconciliation required." >&2
  exit 3
fi

SUMMARY="$(git -C "$ZSTEP_REPO" log --oneline --first-parent "${LAST_SHA}..${NEW_SHA}")"
echo "[auto-sync] pending zstep commits (${LAST_SHA:0:7}..${NEW_SHA:0:7}):"
echo "$SUMMARY"

if [ "$DRY_RUN" -eq 1 ]; then
  "${XENGINE_REPO}/scripts/sync_engine.sh" sync \
    --direction zstep-to-xengine \
    --zstep-repo "$ZSTEP_REPO" \
    --xengine-repo "$XENGINE_REPO" \
    --rev "${LAST_SHA}..${NEW_SHA}" \
    --dry-run
  exit 0
fi

TMP_WT="$(mktemp -d "${TMPDIR:-/tmp}/xengine-sync-wt.XXXXXX")"
rm -rf "$TMP_WT"
git -C "$XENGINE_REPO" worktree prune
git -C "$XENGINE_REPO" worktree add --detach "$TMP_WT" origin/main

"${TMP_WT}/scripts/sync_engine.sh" sync \
  --direction zstep-to-xengine \
  --zstep-repo "$ZSTEP_REPO" \
  --xengine-repo "$TMP_WT" \
  --rev "${LAST_SHA}..${NEW_SHA}"

printf '%s\n' "$NEW_SHA" >"${TMP_WT}/.zstep-sync-sha"

if [ -z "$(git -C "$TMP_WT" status --porcelain)" ]; then
  echo "[auto-sync] no effective file changes."
  exit 0
fi

if [ "$SKIP_CI" -eq 0 ]; then
  echo "[auto-sync] running intranet Linux CI gate..."
  if [ "$(uname -s)" = "Linux" ]; then
    (cd "$TMP_WT" && ./scripts/ci_linux.sh --local --quiet)
  else
    (cd "$TMP_WT" && ./scripts/ci_linux.sh --quiet)
  fi
fi

COMMIT_MSG="$(printf 'sync: auto-sync zstep %s..%s\n\nSynced zstep origin/main commits:\n%s\n' "${LAST_SHA:0:7}" "${NEW_SHA:0:7}" "$SUMMARY")"
git -C "$TMP_WT" add -A
git -C "$TMP_WT" commit -m "$COMMIT_MSG"
SYNCED_X_SHA="$(git -C "$TMP_WT" rev-parse --short=7 HEAD)"

if [ "$MODE" = "push-main" ]; then
  git -C "$TMP_WT" push origin HEAD:refs/heads/main
  # Mirror any release tag (v*) pointing directly at NEW_SHA in zstep.
  for tag in $(git -C "$ZSTEP_REPO" tag --points-at "$NEW_SHA" 'v*'); do
    if ! git -C "$XENGINE_REPO" rev-parse -q --verify "refs/tags/${tag}" >/dev/null 2>&1; then
      git -C "$TMP_WT" tag -a "$tag" -m "XEngine ${tag} (auto-synced with zstep ${tag})"
      git -C "$TMP_WT" push origin "refs/tags/${tag}"
      echo "[auto-sync] mirrored tag ${tag}"
    fi
  done
  # Fast-forward local XEngine main if currently clean and on main.
  if [ "$(git -C "$XENGINE_REPO" branch --show-current 2>/dev/null || true)" = "main" ] \
    && [ -z "$(git -C "$XENGINE_REPO" status --porcelain)" ]; then
    git -C "$XENGINE_REPO" pull --ff-only origin main >/dev/null 2>&1 || true
  fi
  echo "[auto-sync] pushed XEngine main @ ${SYNCED_X_SHA} (synced to zstep@${NEW_SHA:0:7})."
else
  SYNC_BRANCH="sync/zstep-${NEW_SHA:0:7}"
  git -C "$TMP_WT" push --force-with-lease origin "HEAD:refs/heads/${SYNC_BRANCH}"
  if command -v gh >/dev/null 2>&1; then
    EXISTING_PR="$(gh pr list --repo EeroEternal/XEngine --head "$SYNC_BRANCH" --state open --json number -q '.[0].number' 2>/dev/null || true)"
    if [ -z "$EXISTING_PR" ]; then
      gh pr create --repo EeroEternal/XEngine \
        --base main \
        --head "$SYNC_BRANCH" \
        --title "sync: align XEngine with zstep ${NEW_SHA:0:7}" \
        --body "$(printf 'Automated bijective sync from `zstep` `%s..%s` (verified green via `./scripts/ci_linux.sh --quiet`).\n\n```\n%s\n```' "${LAST_SHA:0:7}" "${NEW_SHA:0:7}" "$SUMMARY")"
    else
      echo "[auto-sync] updated existing PR #${EXISTING_PR} on ${SYNC_BRANCH}."
    fi
  fi
fi
