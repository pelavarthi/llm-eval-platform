#!/bin/sh
# Run the end-to-end demo: the full eval pipeline on the golden
# datasets, with the guarantees checked, not just shown.
set -e
cd "$(dirname "$0")"
exec python3 demo.py "$@"
