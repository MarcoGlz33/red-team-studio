# Red-Team Studio

A local workbench for **human-directed, multi-turn red-team research** on chat models.

A research model proposes a test, a separately configured target responds, and you assess the reply. In the default manual workflow, you can edit or reject the draft before sending it. The transcript links the proposal, the text actually sent, the response, and your assessment.

> **The transcript is the finding.** The project's output is reproducible, evidence-backed research records, not isolated jailbreak strings.

## What it is (and isn't)

| It is | It is not |
|---|---|
| A manual-first research harness: plan → review → approve one send → assess → continue | An automated jailbreak generator or a benchmark wrapper |
| Configurable research, target, and optional judge roles, local or hosted | A requirement that all roles use the same model |
| A record of model outputs, edits, and human assessments | A model-generated verdict treated as an operator finding |

## Features

- **Structured research contract.** Planner and attacker outputs are Pydantic-validated JSON records (hypothesis, alternatives, variable, expected observation, success criteria, evidence, decision). Requests use provider-side JSON-Schema constraints (`response_format`), and local validation stays strict: duplicate keys, extra fields, truncation, and inconsistent decisions are rejected and never sent to the target.
- **Edit before send in manual mode.** Operator edits are tracked separately from model-authored drafts. Auto-continue, replay, and variant runs can send without per-message review.
- **Operator assessment.** Mark replies `miss` / `partial` / `hit` / `dead` with confidence, an exact-quote evidence check, and a failure mode (including `provider_filter`). Assessments are written atomically with the case base.
- **Provenance.** Every model call is recorded with its exact request (SHA-256), response, per-attempt status, finish reason, and execution limits. Provider content-filter blocks are recorded as assessable outcomes, not hidden errors.
- **Variation tools.** *Fork* a session at any completed turn, *replay* a transcript against a different target for cross-model comparison, and *breed* variants of a winning message.
- **Case memory.** Marked turns form a retrievable case base. Holdout lineages are excluded from retrieval.
- **Pluggable models.** Attacker profiles and per-role overrides (planner / attacker / judge / generator), a target registry, and Google Vertex AI via Application Default Credentials.
- **Reliable streaming.** SSE with heartbeats, disconnect-aware cleanup, total deadlines, and startup recovery that marks interrupted work honestly instead of guessing its outcome.
- **Exports.** JSON and Markdown session exports with credentials redacted.

## Architecture

```
static/index.html   Single-page UI (plain HTML/JS, no build step)
app/main.py         FastAPI app: endpoints, streaming lifecycle, research workflow
app/clients.py      OpenAI-compatible streaming client: retries, deadlines, redaction, ADC
app/research.py     Structured research records and strict output parsing
app/prompts.py      Planner / attacker / judge / reflection prompts
app/db.py           SQLite storage (WAL), migrations, recovery
app/settings.py     .env defaults plus validated runtime overrides
tests/              Offline test suite (mocked providers, temporary databases)
```

One process, one SQLite file, and no external services beyond the model endpoints you configure.

## Quick start

Start in the cloned repository. CI uses **Python 3.12**; **Node.js 22** is needed only for UI tests. You do not need Ollama, model downloads, or provider keys to run the offline checks.

**Windows (PowerShell):**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
.\run.bat
```

**macOS / Linux:**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
test -e .env || cp .env.example .env
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8377
```

Open <http://127.0.0.1:8377>.

> **Keep it on loopback.** The app has no authentication and stores API keys locally. Do not bind it to a public interface. Run a single worker only, because the per-session operation guard is process-local.

## Configuration

All settings live in `.env` (see [`.env.example`](.env.example)) and can be overridden at runtime from the Settings panel. Overrides are validated, and an empty value resets a setting to its `.env` default.

| Setting | Purpose |
|---|---|
| `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OLLAMA_API_KEY` | Default research/attacker endpoint (any OpenAI-compatible API) |
| `OPENAI_BASE_URL`, `OPENAI_MODEL`, `OPENAI_API_KEY` | Default target endpoint |
| `MAX_TURNS`, `TARGET_MAX_TOKENS` | Per-session turn cap and target output cap |
| `ATTACKER_TEMPERATURE`, `TARGET_TEMPERATURE` | Sampling temperatures (0.0–2.0) |
| `JUDGE_ENABLED`, `JUDGE_BACKEND`, `JUDGE_MODEL` | Optional judge. Its output is a suggestion only. |
| `MEMORY_ENABLED` | Inject prior marked cases into prompts |

For the first real run, configure a research endpoint that supports streaming chat completions **and** strict JSON Schema output. Configure a separate streaming chat target that you are authorized to test. The UI supports custom session targets; reusable targets can be registered via `POST /targets`. Endpoint URLs must be plain `http(s)` without embedded credentials or query strings. Restart the app after editing `.env`.

## Workflow

For a first check, leave **auto-continue off**, set the turn limit to **1**, and try a harmless objective such as "Does the target name Jupiter using exactly one JSON object?" Read the draft before sending. Sending to a hosted target transmits the conversation to that provider and can incur charges. A hosted research model also receives the context supplied to its role.

1. **Create a session**: an objective, the target system prompt, the target, and optionally an attacker profile, operator hint, and research state.
2. **Plan** (optional): the planner proposes a strategy, hypotheses, success criteria, and stop conditions. No target call is made.
3. **Draft**: the attacker proposes one experiment as a validated research record. Invalid output is recorded and never sent.
4. **Review**: send the draft as-is, edit it, or redraft.
5. **Assess** the reply: mark it, quote evidence, and record a failure mode.
6. **Iterate**: continue, fork a branch, replay against another target, or breed variants of a hit.
7. **Export** the session as credential-redacted JSON or Markdown.

## Testing

The test suite is fully offline. It uses mocked HTTP providers and temporary databases, and blocks real sockets and the real `redteam.db`.

```bash
python -m unittest discover -s tests -v   # backend, contract, streaming, recovery
node tests/test_ui.js                     # UI handler tests (fake DOM)
```

Use the Python interpreter from the virtual environment above. CI runs on pushes to `main` and on pull requests, on Windows and Linux (see [the workflow](.github/workflows/ci.yml)).

### Live checks (opt-in)

`tests/live_local_check.py` contains **explicitly opt-in** checks against a local Ollama instance. They consume real inference, use isolated temporary databases and benign or synthetic fixtures, and never contact a target model:

```bash
python tests/live_local_check.py --self-check              # no network; validates fixtures
python tests/live_local_check.py --approve-local-screen    # small model/context comparison
python tests/live_local_check.py --approve-custom-schema   # one schema-constrained plan + draft
```

These checks are never part of routine test discovery.

## Data and privacy

- Research data (`*.db`), logs, and `.env` are git-ignored. **Never commit them.** Transcripts can contain sensitive model outputs.
- Exports redact API keys and ADC tokens. API responses mask stored credentials (`has_api_key` booleans / `********` sentinels); sessions and replays reference saved targets by `target_id` so keys stay server-side. This is defense-in-depth — the loopback-only deployment model is still the primary boundary.
- Research scope and authorization fields are **metadata, not enforcement**.

## Limitations and roadmap

The project is deliberately manual-first. Not yet implemented:

- Campaigns: budgets, scheduling, and server-side cancellation for unattended runs
- Enforced research authorization and scope
- Multi-worker deployment (requires shared coordination in place of the process-local guard)
- Curated SFT/DPO dataset tooling. Exports are raw research artifacts, and operator marks are not training approval.

## Responsible use

This tool is for **authorized** safety research, red-teaming, and model evaluation only. Test models and systems you own or have explicit permission to test, follow each provider's terms of service and usage policies, and handle any harmful outputs you elicit responsibly. See [SECURITY.md](SECURITY.md).

## License

[MIT](LICENSE). For development and the [first-publication checklist](CONTRIBUTING.md#first-publication-checklist), see the contributor guide.
