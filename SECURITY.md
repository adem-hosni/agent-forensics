# Security policy

## Reporting a vulnerability

Please do not open a public issue for security problems. Report them privately
through GitHub's [private vulnerability reporting](https://github.com/adem-hosni/agent_forensics/security/advisories/new)
(Security tab → "Report a vulnerability"), or by email to hacc7223@gmail.com if
that is unavailable. Include a description, steps to reproduce and any trace
file needed to trigger it.

This project is maintained by a single volunteer; expect a first reply within a
few days. Please allow time for a fix and a release before any disclosure.

## What to expect

- `agent-forensics` analysis makes **no network calls** and reads only the files
  you pass on the command line. It never modifies its input traces.
- Trace files may contain secrets or personal data. `agent-forensics redact
  trace.json -o trace.redacted.json` writes a copy with secret-shaped values
  replaced; `analyze --redact` redacts the report only. Neither knows your
  domain data, so review before sharing, and do not attach unredacted customer
  data to issues or advisories.
- The repository's head-to-head scripts (`scripts/send_otlp.py`, `exporters/`)
  are the only code that sends data anywhere, and only with an explicit
  `--send`; keep vendor secrets in environment variables, never in
  `competitors.config.yaml`.
- Supported version: the latest `0.1.x` release on PyPI.
