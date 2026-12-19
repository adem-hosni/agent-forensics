# Launch checklist (for the maintainer)

Exact steps to run yourself. Nothing here was executed by the automation that
prepared this branch: it all needs your credentials, the GitHub UI or PyPI
trusted publishing.

Repository: `https://github.com/adem-hosni/whyfailed`
(local: `C:\Users\hosni\OneDrive\Documentos\whyfailed`). Replace `<owner>`
with `adem-hosni` only if you fork/rename; the commands below already use it.

## 1. Confirm the license

`LICENSE` was added as MIT (the repo had none). Check and edit before release:

```bash
cat LICENSE                                   # Copyright (c) 2026 H y p e r
git config user.name                          # used as the author in pyproject.toml
git config user.email
```

The `pyproject.toml` line `license = "MIT"` and `license-files = ["LICENSE"]`
must match your decision. To choose another license, replace both the file and
the string.

## 2. Push the branch, open a PR, merge

```bash
git checkout launch-prep
python -m pytest -q
python -m scripts.eval_fixtures
python scripts/check_links.py
python -m build && twine check dist/*
git status                                    # AGENTS.md and kilo.json are untracked local files — decide whether to commit them
git push -u origin launch-prep
```

Then on GitHub: open a PR from `launch-prep` to `main` (the PR template
appears), wait for CI (`.github/workflows/ci.yml`), review, merge.

## 3. Tag `v0.1.0`, publish to TestPyPI, then PyPI

> **Done:** `whyfailed` 0.1.0 was uploaded to PyPI (2026-12-19): distribution,
> CLI command and import package are all `whyfailed`
> (https://pypi.org/project/whyfailed/). v0.1.0 is used; the next release must
> bump `version` in `pyproject.toml`. The trusted-publisher setup below is
> still needed for that next release; to publish a later version from the CLI
> instead, use `twine upload dist/*` with a PyPI API token.

PyPI trusted publishing needs the publisher configured once (no API tokens or
secrets):

1. On PyPI → *Your projects / Publishing* → *Add a new pending publisher*:
   project `whyfailed`, owner `adem-hosni`, repository `whyfailed`,
   workflow `release.yml`, environment `pypi`.
2. On TestPyPI → same pending publisher, workflow `release.yml`,
   environment `testpypi` (optional; for a TestPyPI dry-run you must first
   change `release.yml`'s environment to `testpypi` and the URL, or add a
   second job — TestPyPI is not wired in the workflow as committed).
3. In the GitHub repository: *Settings → Environments → New environment*:
   `pypi` (add required reviewers if you want a manual gate).

Then publish:

```bash
git checkout main && git pull
git tag -a v0.1.0 -m "whyfailed 0.1.0"
git push origin v0.1.0                        # triggers .github/workflows/release.yml
gh run watch                                  # build -> publish to PyPI via OIDC
```

Verify the release:

```bash
python -m pip index versions whyfailed
python -m venv /tmp/af-pypi && /tmp/af-pypi/bin/pip install whyfailed
/tmp/af-pypi/bin/whyfailed --version
```

Optional TestPyPI dry run before the final tag (manual, from a clean checkout):

```bash
python -m build
python -m twine upload --repository testpypi dist/*
python -m pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ whyfailed
```

## 4. Repository topics

```bash
gh repo edit adem-hosni/whyfailed \
  --add-topic langgraph --add-topic langchain --add-topic llm-agents \
  --add-topic ai-agents --add-topic debugging --add-topic observability \
  --add-topic opentelemetry --add-topic openinference \
  --add-topic root-cause-analysis --add-topic python
```

## 5. Labels

```bash
gh label create "good first issue" --repo adem-hosni/whyfailed --color 7057ff --description "Scoped for a first-time contributor"
gh label create "help wanted"      --repo adem-hosni/whyfailed --color 008672 --description "Maintainer would welcome a PR"
gh label create "new-detector"     --repo adem-hosni/whyfailed --color 1d76db --description "A new deterministic detector"
gh label create "new-fixture"      --repo adem-hosni/whyfailed --color c5def5 --description "A new trace fixture (synthetic or redacted real)"
gh label create "docs"             --repo adem-hosni/whyfailed --color 0075ca --description "Documentation"
```

The issue forms in `.github/ISSUE_TEMPLATE/` reference the labels `bug`,
`enhancement` and `failed-to-detect`; GitHub creates missing labels on first
use, or create them up front:

```bash
gh label create "failed-to-detect" --repo adem-hosni/whyfailed --color d93f0b --description "The agent failed and whyfailed found nothing"
```

## 6. Issues from `docs/good-first-issues.md`

The drafts are ten sections in [good-first-issues.md](good-first-issues.md).
Create them with `gh issue create --editor` (paste the section text) or with
`--title` and `--body-file` after copying each section body into a file. One
example (copy section 1 of the drafts into `issue-01.md` first):

```bash
gh issue create --repo adem-hosni/whyfailed \
  --title "Fix config_diff.tools.removed.* false positive for description-less tools" \
  --label "good first issue,bug" --body-file issue-01.md
```

Titles and labels for all ten:

| # | Title | Labels |
| --- | --- | --- |
| 1 | Fix `config_diff.tools.removed.*` false positive for description-less tools | good first issue, bug |
| 2 | Fix `context_checks.state_message_not_in_prompt` firing on every run | good first issue, bug |
| 3 | Publish real (redacted) traces under `fixtures/canonical/real/` | good first issue, new-fixture, help wanted |
| 4 | Raise the minimum Python version or document the 3.10 split in CI | good first issue, docs |
| 5 | Add a must-not-fire test for a clean `context_checks` context | good first issue |
| 6 | Extend `tool_selection.intent_tool_match` hint words with must-not-fire cases | good first issue, new-detector |
| 7 | `claims` detector: document every emitted rule id | good first issue, docs |
| 8 | Import a Responses-API style OTel export: add a sample and a test | good first issue, new-fixture |
| 9 | Recorder: record the strict `bind_tools` tool list without an explicit argument | help wanted |
| 10 | Add a "loop with interleaved tools" fixture | good first issue, new-fixture |

Create them after the PR is merged, so links in the bodies resolve to `main`.

## 7. Record the demo and add the GIF to the README

```bash
# option A: vhs (docs/demo.gif)
vhs demo.tape
# option B: asciinema from the repo root with the package installed
asciinema rec docs/demo.cast -c "bash docs/demo.sh"
```

Then add, right under the install section of `README.md`:

```markdown
![whyfailed demo](docs/demo.gif)
```

(For asciinema, link the cast or use `agg docs/demo.cast docs/demo.gif`.)

## 8. Repo description and social preview

```bash
gh repo edit --description "Debug failed AI agent runs. Deterministic root-cause analysis for LangGraph, OpenTelemetry and OpenInference traces. No LLM calls."
gh repo edit adem-hosni/whyfailed --homepage "https://pypi.org/project/whyfailed/"
```

Social preview image (GitHub UI only): *Settings → General → Social preview →
Upload an image*. Suggested content: the `docs/sample-output.txt` block on a
dark background with the title `whyfailed — why did your agent fail?`
(1280×640 PNG).

## 9. After launch

- Pin a "Start here" discussion/issue linking `docs/good-first-issues.md`.
- Watch the `failed-to-detect` label; add redacted traces as canonical fixtures.
- Keep `CHANGELOG.md` updated under `[Unreleased]`.
