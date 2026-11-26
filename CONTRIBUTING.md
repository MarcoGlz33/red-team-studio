# Contributing

Thanks for helping improve Red-Team Studio. Read [SECURITY.md](SECURITY.md) first: this is a tool for authorized research only.

## Development setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

## Before opening a pull request

```bash
python -m unittest discover -s tests -v
node tests/test_ui.js
```

Both must pass. CI runs them on Linux and Windows.

## Ground rules

- **Tests stay offline.** Use `tests.support` (mocked HTTP providers, temporary databases). Never make live model calls, download models, or spend provider credits in the test suite. Live checks belong in `tests/live_local_check.py` behind an explicit `--approve-*` flag.
- **Never commit data or secrets**: no `.env`, `*.db`, logs, exports, transcripts, or API keys, including in test fixtures. Use synthetic, benign fixtures.
- **Preserve evidence.** Do not add code paths that silently repair, salvage, or discard model output, or that send unreviewed content to a target. Invalid model output must fail closed.
- **Keep roles separate.** Execution, curation, training, evaluation, and promotion stay distinct. Model output is never authoritative over operator assessment.
- **Match existing style**: plain FastAPI, sqlite3, and vanilla JS with no build step. Add a regression test with every fix.
- **Dependencies are pinned.** When bumping one, run both suites and commit the updated pin.

[`AGENTS.md`](AGENTS.md) documents the invariants in more detail.

## First publication checklist

1. Publish the **Git commit**, not a ZIP or a drag-and-drop copy of the working folder. The working folder can contain real credentials, research databases and logs that do not belong on GitHub.
2. Run the offline checks above with the project environment, plus `python tests/live_local_check.py --self-check`. No GitHub or provider secrets are needed by CI.
3. Review `git status --short --branch`, `git diff --cached --name-only`, and `git diff --cached` locally. Confirm that `.env.example` has placeholders and that no real `.env`, SQLite files or sidecars, logs, exports, or transcripts are staged. Ignore rules do not remove files already staged.
4. Set a **repository-local** commit name and email. For email privacy, copy your exact no-reply address from **GitHub Settings > Emails**. Once satisfied with the staged files, create the initial commit.

   ```bash
   git config --local user.name "YOUR DISPLAY NAME"
   git config --local user.email "YOUR GITHUB NO-REPLY ADDRESS"
   git commit -m "Initial release of Red-Team Studio"
   ```

5. Create an **empty private repository** on GitHub: do not initialize it with a README, license, or gitignore. Copy its HTTPS or SSH URL. Confirm the destination before pushing (replace the example URL; never put a token in it).

   ```bash
   git remote add origin https://github.com/YOUR-ACCOUNT/YOUR-REPO.git
   git remote -v
   git push -u origin main
   ```

6. Check the rendered README, license, and file list on GitHub. Verify both CI jobs pass under **Actions** before changing visibility. Enable private vulnerability reporting when available so the reporting instructions in [SECURITY.md](SECURITY.md) work. Publishing the source does **not** require deploying the server.
