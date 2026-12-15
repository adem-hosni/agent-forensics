"""Send an OTLP/JSON export to a competitor endpoint (written, not run by CI).

Reads ``competitors.config.yaml`` for the endpoint, header names and the names
of the environment variables that hold the secrets. The secrets themselves are
only read from the environment at send time and are always masked in output.

Usage::

    python -m scripts.send_otlp --target phoenix --dir out/otel_genai          # dry run
    python -m scripts.send_otlp --target phoenix --dir out/otel_genai --send

``--dry-run`` is the default: it prints method, URL, masked headers and payload
size per file and sends nothing. ``--send`` is required to actually POST.
Retries (max 3 tries, fixed backoff) happen on HTTP 429 and 5xx only.

Tests mock the HTTP layer (``http.client.HTTPSConnection``); this script is
never executed against a real endpoint by the repository.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import sys
import time
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_CONFIG = REPO_ROOT / "competitors.config.yaml"
TARGETS = ("phoenix", "braintrust", "langsmith")
BODY_EXCERPT_CHARS = 200


# ------------------------------------------------------------------ config


@dataclass
class Target:
    name: str
    url: str
    headers: list[str] = field(default_factory=list)
    secret_env: list[str] = field(default_factory=list)
    project_field: str = ""
    project_env: str = ""


@dataclass
class Settings:
    timeout_seconds: float = 30.0
    retry_attempts: int = 3
    retry_backoff_seconds: float = 2.0


@dataclass
class Config:
    targets: dict[str, Target]
    settings: Settings = field(default_factory=Settings)


def load_config(path: Path | str = DEFAULT_CONFIG) -> Config:
    """Parse the YAML config (PyYAML). Missing file = every target unconfigured."""
    path = Path(path)
    if not path.exists():
        return Config(targets={name: Target(name=name, url="") for name in TARGETS})
    import yaml  # local import: only the sender needs it

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    targets: dict[str, Target] = {}
    for name in TARGETS:
        entry = (data.get("targets") or {}).get(name) or {}
        targets[name] = Target(
            name=name,
            url=str(entry.get("url") or ""),
            headers=[str(h) for h in entry.get("headers") or []],
            secret_env=[str(v) for v in entry.get("secret_env") or []],
            project_field=str(entry.get("project_field") or ""),
            project_env=str(entry.get("project_env") or ""),
        )
    settings_raw = data.get("settings") or {}
    settings = Settings(
        timeout_seconds=float(settings_raw.get("timeout_seconds", 30)),
        retry_attempts=int(settings_raw.get("retry_attempts", 3)),
        retry_backoff_seconds=float(settings_raw.get("retry_backoff_seconds", 2)),
    )
    return Config(targets=targets, settings=settings)


# ------------------------------------------------------------------ masking


def validate_target(target: Target) -> list[str]:
    """List configuration problems for one target (empty when it is sendable)."""
    problems: list[str] = []
    if not target.url:
        problems.append(f"target {target.name!r}: url is empty (set it in the config)")
    if len(target.headers) != len(target.secret_env):
        problems.append(
            f"target {target.name!r}: {len(target.headers)} header name(s) but "
            f"{len(target.secret_env)} secret_env name(s)"
        )
    if bool(target.project_field) != bool(target.project_env):
        problems.append(
            f"target {target.name!r}: project_field and project_env must be set together"
        )
    return problems


def mask_secret(value: str) -> str:
    if not value:
        return "<missing>"
    if len(value) <= 4:
        return "*" * len(value)
    return value[:2] + "*" * (len(value) - 4) + value[-2:]


def build_headers(
    target: Target, environ: Optional[dict[str, str]] = None, *, mask: bool = True
) -> dict[str, str]:
    """Header name -> value from the env vars named in the config."""
    environ = os.environ if environ is None else environ
    headers: dict[str, str] = {"content-type": "application/json"}
    if len(target.headers) != len(target.secret_env):
        raise ValueError(
            f"target {target.name!r}: header names and secret env names differ in length"
        )
    for header, env_name in zip(target.headers, target.secret_env):
        value = environ.get(env_name, "")
        headers[header] = mask_secret(value) if mask else value
    if target.project_field and target.project_env:
        project = environ.get(target.project_env, "")
        if project:
            headers[target.project_field] = project
    return headers


def payload_files(directory: Path | str) -> list[Path]:
    """Only the span files: MANIFEST.json is never sent."""
    directory = Path(directory)
    return sorted(p for p in directory.glob("*.otlp.json") if p.is_file())


# ------------------------------------------------------------------ transport


def post(
    url: str,
    body: bytes,
    headers: dict[str, str],
    timeout: float,
    *,
    connection_factory: Optional[Any] = None,
) -> tuple[int, str]:
    """One OTLP/HTTP JSON POST; returns ``(status, body_excerpt)``."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"invalid endpoint url {url!r}")
    factory = connection_factory or (
        http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    )
    path = parts.path or "/"
    if parts.query:
        path += "?" + parts.query

    # One connection per attempt: ``http.client`` keeps the response open until
    # it is read, so a reused connection must not be closed before the read.
    class _Factory:
        def __call__(self):
            return factory(parts.hostname, parts.port, timeout=timeout)

    with closing(_Factory()()) as conn:
        conn.request("POST", path, body=body, headers=headers)
        response = conn.getresponse()
        text = response.read().decode("utf-8", errors="replace")
        return int(response.status), text[:BODY_EXCERPT_CHARS]


def send_file(
    target: Target,
    config: Config,
    path: Path,
    environ: Optional[dict[str, str]] = None,
    *,
    connection_factory: Optional[Any] = None,
    sleep=time.sleep,
    dry_run: bool = True,
) -> dict:
    """Send (or describe) one file; retries 429/5xx with fixed backoff."""
    body = path.read_bytes()
    headers = build_headers(target, environ, mask=False)
    result: dict[str, Any] = {
        "file": path.name,
        "bytes": len(body),
        "attempts": 0,
        "status": None,
        "body": "",
        "sent": False,
        "error": "",
    }
    if dry_run:
        return result
    if not target.url:
        result["error"] = "target has no url configured"
        return result
    attempts = max(1, config.settings.retry_attempts)
    for attempt in range(1, attempts + 1):
        result["attempts"] = attempt
        try:
            status, excerpt = post(
                target.url,
                body,
                headers,
                config.settings.timeout_seconds,
                connection_factory=connection_factory,
            )
        except (OSError, ValueError, http.client.HTTPException) as exc:
            result["status"] = None
            result["body"] = ""
            result["error"] = mask_text(str(exc), headers)
            if attempt == attempts:
                break
            sleep(config.settings.retry_backoff_seconds)
            continue
        result["status"] = status
        result["body"] = mask_text(excerpt, headers)
        if status in (429,) or 500 <= status < 600:
            if attempt == attempts:
                break
            sleep(config.settings.retry_backoff_seconds)
            continue
        result["sent"] = 200 <= status < 300
        break
    return result


def mask_text(text: str, headers: dict[str, str]) -> str:
    masked = text
    for value in headers.values():
        if value and len(value) > 4:
            masked = masked.replace(value, mask_secret(value))
    return masked[:BODY_EXCERPT_CHARS]


# ------------------------------------------------------------------ CLI


def describe(target: Target, path: Path, config: Config, environ=None) -> list[str]:
    body_size = path.stat().st_size
    headers = build_headers(target, environ, mask=True)
    lines = [
        f"POST {target.url or '<no url configured>'}",
        "  headers: " + json.dumps(headers, sort_keys=True),
        f"  file: {path.name} ({body_size} bytes)",
    ]
    if target.project_field and not target.project_env:
        lines.append("  project: <not configured>")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Send an OTLP/JSON export to a tool.")
    parser.add_argument("--target", choices=TARGETS, required=True)
    parser.add_argument("--dir", required=True, help="export directory (contains *.otlp.json)")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--send", action="store_true", help="actually send (default: dry run)")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    target = config.targets[args.target]
    problems = validate_target(target)
    if args.send and problems:
        print("config incomplete, refusing to send:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 2
    if args.send:
        missing = [name for name in target.secret_env if not os.environ.get(name)]
        if missing:
            print("missing environment variables:", ", ".join(missing), file=sys.stderr)
            return 2
    files = payload_files(args.dir)
    if not files:
        print(f"no *.otlp.json in {args.dir}", file=sys.stderr)
        return 2
    dry_run = not args.send
    if dry_run:
        print(f"DRY RUN — {args.target} (pass --send to transmit)")
    for path in files:
        if dry_run:
            print("\n".join(describe(target, path, config)))
            continue
        result = send_file(target, config, path, dry_run=False)
        status = result["status"] if result["status"] is not None else "error"
        print(
            f"{result['file']:<40} {str(status):<6} attempts={result['attempts']} "
            f"bytes={result['bytes']} {result['body'] or result['error']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
