#!/usr/bin/env bash
# Scripted 30-second demo session (bash / macOS / Linux).
# Run from the repository root after: pip install -e .   (or: pip install .)
# Used by docs/demo.md and suited to `asciinema rec demo.cast -c "bash docs/demo.sh"`.
set -euo pipefail

clear
echo '$ agent-forensics analyze examples/refund_trace.json'
agent-forensics analyze examples/refund_trace.json
sleep 2
echo
echo '$ agent-forensics analyze examples/tool_drift_trace.json'
agent-forensics analyze examples/tool_drift_trace.json
sleep 2
echo
echo '$ agent-forensics analyze examples/tool_drift_trace.json --baseline examples/baselines'
agent-forensics analyze examples/tool_drift_trace.json --baseline examples/baselines
sleep 3
