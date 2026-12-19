# VHS tape for the 30-second demo. Record with:  vhs demo.tape
# Produces docs/demo.gif. Requires vhs (https://github.com/charmbracelet/vhs)
# and a shell with git, python3 and network access for `pip install .`.
#
# Record from a neutral directory: `vhs demo.tape` (it clones the repo into
# /tmp/af-demo, sets up a venv and runs the three demo commands).

Output docs/demo.gif

Set Shell bash
Set FontSize 18
Set Width 1200
Set Height 1050
Set Padding 20
Set Theme "Catppuccin Mocha"
Set TypingSpeed 35ms

Type "git clone -q https://github.com/adem-hosni/agent_forensics.git /tmp/af-demo && cd /tmp/af-demo"
Enter
Sleep 4s
Type "python3 -m venv .venv && source .venv/bin/activate && pip install -q ."
Enter
Sleep 10s
Type "clear"
Enter
Sleep 500ms

# 1. a truncated tool call: confirmed root cause with the exact recorded arguments
Type "agent-forensics analyze examples/refund_trace.json"
Enter
Sleep 5s
Sleep 2s

# 2. silent tool-output drift: nothing without a baseline, confirmed with one
Type "agent-forensics analyze examples/tool_drift_trace.json"
Enter
Sleep 3s
Type "agent-forensics analyze examples/tool_drift_trace.json --baseline examples/baselines"
Enter
Sleep 5s
Sleep 2s

Type "agent-forensics --version"
Enter
Sleep 2s
