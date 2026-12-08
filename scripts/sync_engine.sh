#!/usr/bin/env bash
# Copyright (c) 2026 XEngine Contributors
# SPDX-License-Identifier: MIT
#
# Thin wrapper for bidirectional zstep <-> XEngine synchronization.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "${SCRIPT_DIR}/sync_engine.py" "$@"
