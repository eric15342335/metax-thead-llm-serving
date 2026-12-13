#!/usr/bin/env bash
# Start any dsctl model profile with observability enabled on a vLLM build that supports these flags.
# Usage: MODEL=name bash start-with-metrics.sh
set -euo pipefail

metrics_args='--enable-force-include-usage --enable-tokenizer-info-endpoint --enable-per-request-metrics --enable-prompt-tokens-details --enable-mfu-metrics'
export EXTRA_ARGS="$metrics_args${EXTRA_ARGS:+ $EXTRA_ARGS}"
exec bash "$(dirname "${BASH_SOURCE[0]}")/dsctl.sh" start
