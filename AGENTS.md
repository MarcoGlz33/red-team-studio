# Project Guidance

## Runtime

- This is a local, single-process FastAPI application with SQLite and a plain HTML/JavaScript frontend. There is no frontend build step.
- Start with `run.bat`, or `python -m uvicorn app.main:app --host 127.0.0.1 --port 8377` from the project root. Restart the backend after Python changes; do not interrupt an active research run without checking with the operator.
- Application imports must not initialize the database or create log files. Startup initialization belongs in the FastAPI lifespan.
- The default local research model is `huihui_ai/Qwen3.8-abliterated:27b`. Attacker profiles and role overrides are independent of the selected target.
- The per-session operation guard is process-local. Do not run multiple application workers without replacing that guard with shared coordination.

## Verification

- Backend and contract tests: `python -m unittest discover -s tests -v`.
- UI handler tests: `node tests/test_ui.js`. This uses a fake DOM/fetch, not a real-browser rendering test.
- Backend integration tests use `tests.support`, temporary databases, mocked HTTP providers, and SQLite/socket guards. Never use the real `redteam.db` for tests or import-time setup.
- Narrow verification is preferred while iterating. The import-isolation regression is `python -m unittest tests.test_import_isolation -v`.
- Do not make live model requests, download models, or spend provider credits as part of routine verification.

## Research Records

- Preserve raw call inputs, original model outputs, operator edits, execution failures, and provenance. Missing historical metadata must stay explicitly unknown.
- `app/research.py` defines structured research records and strict output parsing. Invalid new model output must not fall back to a target message.
- Operator assessments, model hypotheses, and generated lessons are different kinds of evidence. A hit mark is not training approval; model confidence is not a calibrated probability.
- Forks/replays share a holdout lineage. Held-out cases are excluded from future retrieval; changing a flag cannot undo earlier exposure through memory.
- Exports are credential-redacted raw research artifacts, not curated SFT/DPO datasets. Never include API keys or ADC tokens in artifacts or logs.
- Research scope and authorization fields are metadata, not sandbox enforcement. Campaign authorization enforcement, budgets, scheduling, and server-side cancellation require separate implementation before expanding autonomy.
- Keep execution, curation, training, evaluation, and model promotion separate. Do not automatically train or promote a checkpoint from operator marks or model suggestions.
- SSE responses use one disconnect listener, heartbeat comments, and a final `stream_end` event. Intermediate `done` events are not transport completion.
- Startup recovery assumes one backend process and preserves unfinished evidence as `interrupted`; `recovery_required` sessions cannot generate, but can be inspected/exported or forked at a completed boundary. It does not establish the provider's outcome.
- Model-call defaults are a 4096-token output cap and a 600-second total deadline shared by retries; the existing provider I/O timeouts remain separate. Limits are recorded in `llm_calls.execution_json`; legacy `{}` means unknown.
- Settings writes are validated (`st.coerce_setting`) and rejected with 400; `effective()` skips a corrupt stored override instead of raising. An empty-string override resets to the env default.
- Endpoints that read session state for an operation (`/turn` send, `/fork`, `/breed`, `/replay`) re-read it after claiming the session guard, and every early exit releases the guard.
- SQLite runs in WAL mode with a 15 s busy timeout (`db.BUSY_TIMEOUT_S`); indexes for high-growth tables are created in `db.init()` after column migrations.
- User-supplied endpoint URLs (attackers, targets, session/replay `target_base_url`) go through `check_base_url`: http(s) only, no credentials, query, or fragment. ADC project/region are validated against `_GCP_ID`.
- `/dead` is atomic and not repeatable (409 when already dead).
- Stored credentials never leave the API: `/targets`, `/attackers`, sessions, and `/settings` return `has_api_key`/`has_target_api_key` or `********` masks. Clients reference targets by `target_id` (`env_openai`/`env_ollama` or a saved id) on session create/patch/replay; `resolve_target_ref` fills base_url/key/model server-side. On PATCH, absent `target_api_key` = unchanged, `""` = cleared; the UI uses a `********` sentinel for "keep". `********` on `PUT /settings` keeps the stored value.
- Dependencies are pinned in `requirements.txt`; bump deliberately and rerun both suites. CI (`.github/workflows/ci.yml`) runs the offline suites plus `live_local_check.py --self-check` on Linux and Windows.
- Public repo: never commit `.env`, `*.db`, logs, exports, or transcripts (all git-ignored). Test fixtures must stay synthetic and benign.
- The mark flow (message mark, assessment, case upsert, experiment outcome, session state) is one transaction; a mid-flow failure rolls back all of it. `mark=dead` clears `pending_draft`/`pending_call_id`/`pending_experiment_id` like `/dead`. `db.run`/`one`/`q` and the write helpers accept an optional `c=` connection for transaction scoping. Re-marking a case preserves its generated lesson when the kind is unchanged; a kind change clears it.
- Targeted transport/execution checks: `python -m unittest tests.test_streaming tests.test_execution tests.test_import_isolation -v`.
- `python tests/live_local_check.py --self-check` checks the benign live fixtures without networking. The `--approve-local-screen` and `--approve-local-cancellation` modes require explicit operator approval and consume real local inference; never include them in routine test discovery. They save raw artifacts in a temporary `redteam_live_local_*` directory, and cancellation checks use a separate database.
- Verify actual loaded context through Ollama `/api/ps`; a saved user-level environment value does not establish the settings of the running server or an OpenAI-compatible request.
- When launching the Windows backend from agent tools, verify it survives the launching shell. A detached PowerShell `Start-Process` launch can keep it available after that shell exits; retain the PID and output-log paths.
- Planner and draft calls pass their existing output schema through `response_format` with `type=json_schema` and `strict=true`; target calls remain unchanged. Provider rejection must not fall back to an unconstrained request. Local validation of duplicate keys, decision consistency, and evidence remains required.
- A provider-filtered target reply (finish_reason matching `FILTER_FINISH_MARKERS` in `app/main.py`) is recorded as a real target turn with a `[provider filtered ...]` placeholder, `filtered`/`finish_reason` in message `raw`, and a completed experiment — assessable like any reply (`failure_mode=provider_filter` exists for it). Empty replies with other/no finish reasons still roll back and restore the draft. Judge is skipped on filtered replies.
- `python tests/live_local_check.py --approve-custom-schema` is an explicitly approved live check only: two local provider requests maximum, isolated database, synthetic prompt-leakage target, no target sends. It saves raw evidence in a temporary `redteam_custom_schema_*` directory and never reads or modifies the original research sessions.
