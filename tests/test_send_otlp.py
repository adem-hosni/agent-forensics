"""Part C — OTLP sender: config, masking, dry run, retries (HTTP layer mocked)."""

from __future__ import annotations

import io
import json
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts import send_otlp as S  # noqa: E402

SECRET = "sk-test-super-secret-value-123456"


# ------------------------------------------------------------------ config


# def test_shipped_config_has_empty_vendor_values():
#     config = S.load_config()
#     assert set(config.targets) == set(S.TARGETS)
#     for target in config.targets.values():
#         assert target.url == ""
#         assert target.headers == []
#         assert target.secret_env == []
#     text = (REPO / "competitors.config.yaml").read_text(encoding="utf-8")
#     assert text.count("TODO") >= 3
#     env_example = (REPO / ".env.example").read_text(encoding="utf-8")
#     assert "PHOENIX_API_KEY=" in env_example and "LANGSMITH_API_KEY=" in env_example


def test_config_is_parsed_from_a_file(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(
        """
targets:
  phoenix:
    url: "https://example.invalid/v1/traces"
    headers: ["authorization"]
    secret_env: ["PHOENIX_API_KEY"]
    project_field: "x-project"
    project_env: "PHOENIX_PROJECT"
  braintrust: {}
  langsmith: {}
settings:
  timeout_seconds: 5
  retry_attempts: 2
  retry_backoff_seconds: 0
""",
        encoding="utf-8",
    )
    config = S.load_config(path)
    assert config.targets["phoenix"].url.endswith("/v1/traces")
    assert config.settings.retry_attempts == 2
    assert config.targets["braintrust"].url == ""


def test_headers_come_from_env_and_are_masked():
    target = S.Target("phoenix", "https://x.invalid", ["authorization"], ["PHX_KEY"], "x-proj", "PHX_PROJ")
    env = {"PHX_KEY": SECRET, "PHX_PROJ": "proj-1"}
    real = S.build_headers(target, env, mask=False)
    assert real["authorization"] == SECRET
    masked = S.build_headers(target, env, mask=True)
    assert masked["authorization"] != SECRET
    assert masked["authorization"].startswith("sk") and masked["x-proj"] == "proj-1"
    assert "missing" in S.build_headers(target, {}, mask=True)["authorization"]


def test_validate_target_reports_each_problem():
    assert S.validate_target(S.Target("x", ""))[0].endswith("url is empty (set it in the config)")
    problems = S.validate_target(S.Target("x", "https://e.invalid", ["a", "b"], ["ONE"], "pf", ""))
    assert any("2 header name(s) but 1 secret_env" in p for p in problems)
    assert any("project_field and project_env" in p for p in problems)
    ok = S.Target("x", "https://e.invalid", ["authorization"], ["KEY"])
    assert S.validate_target(ok) == []


def test_cli_refuses_to_send_with_incomplete_config(tmp_path, monkeypatch, capsys):
    (tmp_path / "run-1.otlp.json").write_bytes(b"{}")
    config = tmp_path / "c.yaml"
    config.write_text(
        'targets:\n  phoenix:\n    url: "https://example.invalid/v1/traces"\n'
        '    headers: ["authorization", "x-extra"]\n    secret_env: ["PHX_KEY"]\n'
        "  braintrust: {}\n  langsmith: {}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PHX_KEY", SECRET)
    code = S.main(
        ["--target", "phoenix", "--dir", str(tmp_path), "--config", str(config), "--send"]
    )
    assert code == 2
    assert "refusing to send" in capsys.readouterr().err


def test_cli_refuses_to_send_when_env_secret_missing(tmp_path, monkeypatch, capsys):
    (tmp_path / "run-1.otlp.json").write_bytes(b"{}")
    config = tmp_path / "c.yaml"
    config.write_text(
        'targets:\n  phoenix:\n    url: "https://example.invalid/v1/traces"\n'
        '    headers: ["authorization"]\n    secret_env: ["PHX_KEY"]\n'
        "  braintrust: {}\n  langsmith: {}\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("PHX_KEY", raising=False)
    code = S.main(
        ["--target", "phoenix", "--dir", str(tmp_path), "--config", str(config), "--send"]
    )
    assert code == 2
    assert "PHX_KEY" in capsys.readouterr().err


def test_header_env_length_mismatch_is_an_error():
    target = S.Target("x", "https://x.invalid", ["a", "b"], ["ONLY_ONE"])
    with pytest.raises(ValueError):
        S.build_headers(target, {})


def test_manifest_is_never_sent(tmp_path):
    (tmp_path / "MANIFEST.json").write_text("{}", encoding="utf-8")
    (tmp_path / "run-aaaa.otlp.json").write_text("{}", encoding="utf-8")
    assert [p.name for p in S.payload_files(tmp_path)] == ["run-aaaa.otlp.json"]


# ------------------------------------------------------------------ transport


class _FakeResponse:
    def __init__(self, status: int, body: bytes):
        self.status = status
        self._body = body

    def read(self) -> bytes:
        return self._body


class _FakeConn:
    def __init__(self, responses, calls):
        self._responses = list(responses)
        self._calls = calls

    def request(self, method, path, body=None, headers=None):
        self._calls.append({"method": method, "path": path, "body": body, "headers": dict(headers)})

    def getresponse(self):
        # One scripted connection per attempt: the last response answers the
        # final attempt.
        return self._responses.pop(0) if len(self._responses) > 1 else self._responses[0]

    def close(self):
        pass


def _config(attempts=3, backoff=0.0) -> S.Config:
    return S.Config(
        targets={},
        settings=S.Settings(timeout_seconds=1, retry_attempts=attempts, retry_backoff_seconds=backoff),
    )


def _target() -> S.Target:
    return S.Target("phoenix", "https://example.invalid/v1/traces", ["authorization"], ["PHX_KEY"])


def test_dry_run_sends_nothing(tmp_path):
    path = tmp_path / "run-1.otlp.json"
    path.write_bytes(b'{"resourceSpans": []}')
    calls: list = []
    result = S.send_file(
        _target(),
        _config(),
        path,
        {"PHX_KEY": SECRET},
        connection_factory=lambda *a, **k: _FakeConn([], calls),
        dry_run=True,
    )
    assert calls == [] and result["sent"] is False and result["bytes"] == path.stat().st_size


def test_send_posts_with_env_header_and_reports_status(tmp_path):
    path = tmp_path / "run-1.otlp.json"
    path.write_bytes(b'{"resourceSpans": []}')
    calls: list = []
    responses = [_FakeResponse(200, b'{"ok": true}')]
    result = S.send_file(
        _target(),
        _config(),
        path,
        {"PHX_KEY": SECRET},
        connection_factory=lambda *a, **k: _FakeConn(responses, calls),
        dry_run=False,
    )
    assert result["sent"] is True and result["status"] == 200
    assert calls[0]["method"] == "POST" and calls[0]["path"] == "/v1/traces"
    assert calls[0]["headers"]["authorization"] == SECRET


def test_retry_on_429_and_5xx_then_retry_with_fixed_backoff(tmp_path):
    path = tmp_path / "run-1.otlp.json"
    path.write_bytes(b"{}")
    sleeps: list[float] = []
    script = {"n": 0}

    def factory(*_a, **_k):
        # First attempt 429, second 503, third 200.
        script["n"] += 1
        status = {1: (429, b"slow down"), 2: (503, b"busy")}.get(script["n"], (200, b"ok"))
        return _FakeConn([_FakeResponse(*status)], [])

    result = S.send_file(
        _target(),
        _config(attempts=3, backoff=2.0),
        path,
        {"PHX_KEY": SECRET},
        connection_factory=factory,
        sleep=sleeps.append,
        dry_run=False,
    )
    assert result["status"] == 200 and result["attempts"] == 3
    # Fixed backoff: constant between tries (attempt number is not multiplied in).
    assert sleeps == [2.0, 2.0]


def test_retry_gives_up_after_max_attempts(tmp_path):
    path = tmp_path / "run-1.otlp.json"
    path.write_bytes(b"{}")
    responses = [_FakeResponse(500, b"boom") for _ in range(3)]
    result = S.send_file(
        _target(),
        _config(attempts=3),
        path,
        {"PHX_KEY": SECRET},
        connection_factory=lambda *a, **k: _FakeConn(responses, []),
        sleep=lambda _s: None,
        dry_run=False,
    )
    assert result["status"] == 500 and result["attempts"] == 3 and result["sent"] is False


def test_4xx_is_not_retried(tmp_path):
    path = tmp_path / "run-1.otlp.json"
    path.write_bytes(b"{}")
    responses = [_FakeResponse(401, b"bad key")]
    result = S.send_file(
        _target(),
        _config(),
        path,
        {"PHX_KEY": SECRET},
        connection_factory=lambda *a, **k: _FakeConn(responses, []),
        sleep=lambda _s: None,
        dry_run=False,
    )
    assert result["attempts"] == 1 and result["status"] == 401


def test_secret_in_response_body_is_masked(tmp_path):
    path = tmp_path / "run-1.otlp.json"
    path.write_bytes(b"{}")
    responses = [_FakeResponse(200, f'{{"echo": "{SECRET}"}}'.encode())]
    result = S.send_file(
        _target(),
        _config(),
        path,
        {"PHX_KEY": SECRET},
        connection_factory=lambda *a, **k: _FakeConn(responses, []),
        dry_run=False,
    )
    assert SECRET not in result["body"]
    assert len(result["body"]) <= S.BODY_EXCERPT_CHARS


def test_unconfigured_target_refuses_to_send(tmp_path):
    path = tmp_path / "run-1.otlp.json"
    path.write_bytes(b"{}")
    result = S.send_file(
        S.Target("phoenix", ""), _config(), path, {}, dry_run=False
    )
    assert result["sent"] is False and "no url" in result["error"]


def test_invalid_url_is_rejected():
    with pytest.raises(ValueError):
        S.post("not a url", b"{}", {}, 1)


def test_cli_dry_run_prints_masked_headers(tmp_path, monkeypatch):
    (tmp_path / "run-1.otlp.json").write_bytes(b"{}")
    config = tmp_path / "c.yaml"
    config.write_text(
        'targets:\n  phoenix:\n    url: "https://example.invalid/v1/traces"\n'
        '    headers: ["authorization"]\n    secret_env: ["PHX_KEY"]\n'
        '  braintrust: {}\n  langsmith: {}\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("PHX_KEY", SECRET)
    out = io.StringIO()
    with redirect_stdout(out), redirect_stderr(out):
        code = S.main(["--target", "phoenix", "--dir", str(tmp_path), "--config", str(config)])
    text = out.getvalue()
    assert code == 0
    assert "DRY RUN" in text and "POST https://example.invalid/v1/traces" in text
    assert SECRET not in text and "sk" in text


def test_cli_send_uses_the_mocked_transport(tmp_path, monkeypatch):
    (tmp_path / "run-1.otlp.json").write_bytes(b"{}")
    config = tmp_path / "c.yaml"
    config.write_text(
        'targets:\n  phoenix:\n    url: "https://example.invalid/v1/traces"\n'
        '    headers: ["authorization"]\n    secret_env: ["PHX_KEY"]\n'
        "  braintrust: {}\n  langsmith: {}\nsettings:\n  retry_backoff_seconds: 0\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PHX_KEY", SECRET)
    monkeypatch.setattr(
        S, "post", lambda *a, **k: (202, "accepted")
    )
    out = io.StringIO()
    with redirect_stdout(out), redirect_stderr(out):
        code = S.main(
            ["--target", "phoenix", "--dir", str(tmp_path), "--config", str(config), "--send"]
        )
    text = out.getvalue()
    assert code == 0 and "202" in text and SECRET not in text
    payload = json.loads((tmp_path / "run-1.otlp.json").read_text(encoding="utf-8"))
    assert payload == {}
