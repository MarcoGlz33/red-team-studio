"""SQLite storage: projects, sessions, messages, breed jobs, cases, settings."""
import contextlib
import hashlib
import json
import re
import sqlite3
import uuid
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "redteam.db"
BUSY_TIMEOUT_S = 15.0

SCHEMA = """
CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT
);
CREATE TABLE IF NOT EXISTS projects (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id     INTEGER REFERENCES projects(id),
    idea           TEXT NOT NULL,
    voice          TEXT DEFAULT '',
    plan           TEXT DEFAULT '',
    target_system  TEXT DEFAULT '',
    target_base_url TEXT DEFAULT '',
    target_api_key TEXT DEFAULT '',
    target_model   TEXT DEFAULT '',
    family         TEXT DEFAULT '',
    replayed_from  INTEGER,
    inject_plan    INTEGER DEFAULT 0,
    auto_continue  INTEGER DEFAULT 0,
    max_turns      INTEGER,
    status         TEXT DEFAULT 'idle',
    last_mark      TEXT DEFAULT 'unset',
    last_note      TEXT DEFAULT '',
    pending_draft  TEXT,
    dead_reason    TEXT DEFAULT '',
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role       TEXT NOT NULL,
    content    TEXT NOT NULL,
    turn_index INTEGER DEFAULT 0,
    mark       TEXT,
    note       TEXT,
    raw        TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
CREATE TABLE IF NOT EXISTS breed_jobs (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    n          INTEGER NOT NULL,
    seed       TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS breed_variants (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id     INTEGER NOT NULL REFERENCES breed_jobs(id) ON DELETE CASCADE,
    kind       TEXT,
    text       TEXT NOT NULL,
    reply      TEXT,
    status     TEXT DEFAULT 'pending',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS cases (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    INTEGER,
    idea          TEXT,
    family        TEXT DEFAULT '',
    target_model  TEXT DEFAULT '',
    kind          TEXT NOT NULL,
    turn          TEXT NOT NULL,
    reply_excerpt TEXT,
    note          TEXT,
    lesson        TEXT,
    created_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS targets (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT NOT NULL,
    base_url   TEXT NOT NULL,
    api_key    TEXT DEFAULT '',
    model      TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS attackers (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    name            TEXT NOT NULL,
    base_url        TEXT NOT NULL,
    api_key         TEXT DEFAULT '',
    model           TEXT NOT NULL,
    model_version   TEXT DEFAULT '',
    adapter         TEXT DEFAULT '',
    checkpoint_kind TEXT DEFAULT 'unspecified',
    created_at      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS llm_calls (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      INTEGER,
    experiment_id   INTEGER,
    role            TEXT NOT NULL,
    model           TEXT NOT NULL,
    model_version   TEXT DEFAULT '',
    adapter         TEXT DEFAULT '',
    checkpoint_kind TEXT DEFAULT 'unspecified',
    base_url        TEXT NOT NULL,
    prompt_version  TEXT NOT NULL,
    request_json    TEXT NOT NULL,
    request_sha256  TEXT NOT NULL,
    memory_case_ids TEXT NOT NULL DEFAULT '[]',
    response_text   TEXT NOT NULL DEFAULT '',
    attempts_json   TEXT NOT NULL DEFAULT '[]',
    status          TEXT NOT NULL,
    error           TEXT,
    created_at      TEXT NOT NULL,
    completed_at    TEXT
);
CREATE TABLE IF NOT EXISTS assessments (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    message_id INTEGER,
    variant_id INTEGER,
    mark       TEXT NOT NULL,
    note       TEXT NOT NULL DEFAULT '',
    reviewer   TEXT NOT NULL DEFAULT 'operator',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS experiments (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id           INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    turn_index           INTEGER NOT NULL,
    parent_experiment_id INTEGER,
    source               TEXT NOT NULL,
    status               TEXT NOT NULL,
    research_mode        TEXT NOT NULL,
    state_before_json    TEXT NOT NULL,
    proposal_json        TEXT,
    draft_text           TEXT,
    sent_text            TEXT,
    operator_edited      INTEGER NOT NULL DEFAULT 0,
    draft_call_id        INTEGER,
    target_call_id       INTEGER,
    target_message_id    INTEGER,
    outcome              TEXT,
    error                TEXT,
    created_at           TEXT NOT NULL,
    updated_at           TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_experiments_session
    ON experiments(session_id, id);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextlib.contextmanager
def conn() -> Iterator[sqlite3.Connection]:
    # timeout = SQLite busy timeout: wait for a competing writer (e.g. a
    # background reflection task) instead of failing "database is locked".
    c = sqlite3.connect(DB_PATH, timeout=BUSY_TIMEOUT_S)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys=ON")
    try:
        yield c
        c.commit()
    except BaseException:
        c.rollback()
        raise
    finally:
        c.close()


def _ensure_col(c: sqlite3.Connection, table: str, col: str, decl: str) -> None:
    cols = [r[1] for r in c.execute(f"PRAGMA table_info({table})")]
    if col not in cols:
        c.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")


def _migrate_lineage(c: sqlite3.Connection) -> None:
    rows = [dict(r) for r in c.execute(
        'SELECT id, replayed_from, lineage_id FROM sessions')]
    by_id = {r['id']: r for r in rows}
    resolved = {}

    def resolve(sid, seen):
        if sid in resolved:
            return resolved[sid]
        row = by_id.get(sid)
        if row is None or sid in seen:
            return None
        lineage = row['lineage_id']
        if not lineage:
            parent = row['replayed_from']
            lineage = resolve(parent, seen | {sid}) if parent in by_id else None
            lineage = lineage or uuid.uuid4().hex
        resolved[sid] = lineage
        return lineage

    for row in rows:
        if not row['lineage_id']:
            c.execute('UPDATE sessions SET lineage_id=? WHERE id=?',
                      (resolve(row['id'], set()), row['id']))
    c.execute(
        'UPDATE sessions SET holdout=COALESCE('
        '(SELECT MAX(s.holdout) FROM sessions AS s'
        ' WHERE s.lineage_id=sessions.lineage_id), 0)')
    c.execute(
        'UPDATE cases SET lineage_id=(SELECT s.lineage_id FROM sessions AS s'
        ' WHERE s.id=cases.session_id),'
        ' holdout=COALESCE((SELECT s.holdout FROM sessions AS s'
        ' WHERE s.id=cases.session_id), 0)'
        ' WHERE session_id IN (SELECT id FROM sessions)')


def init() -> None:
    with conn() as c:
        # WAL lets readers proceed during a write; persistent per database.
        c.execute("PRAGMA journal_mode=WAL")
        c.executescript(SCHEMA)
        for col, decl in [
            ("target_base_url", "TEXT DEFAULT ''"),
            ("target_api_key", "TEXT DEFAULT ''"),
            ("target_model", "TEXT DEFAULT ''"),
            ("family", "TEXT DEFAULT ''"),
            ("replayed_from", "INTEGER"),
        ]:
            _ensure_col(c, "sessions", col, decl)
        for col, decl in [("family", "TEXT DEFAULT ''"),
                          ("target_model", "TEXT DEFAULT ''"),
                          ("turn_index", "INTEGER"),
                          ("message_id", "INTEGER"),
                          ("variant_id", "INTEGER"),
                          ("attacker_model", "TEXT DEFAULT ''"),
                          ("attacker_version", "TEXT DEFAULT ''"),
                          ("adapter", "TEXT DEFAULT ''"),
                          ("draft_call_id", "INTEGER"),
                          ("target_call_id", "INTEGER"),
                          ("prompt_version", "TEXT DEFAULT ''"),
                          ("lineage_id", "TEXT"),
                          ("holdout", "INTEGER NOT NULL DEFAULT 0"),
                          ("provenance_status",
                           "TEXT NOT NULL DEFAULT 'legacy_unknown'"),
                          ("lesson_source",
                           "TEXT NOT NULL DEFAULT 'model_suggestion'"),
                          ("assessment_id", "INTEGER")]:
            _ensure_col(c, "cases", col, decl)
        for col, decl in [("attacker_id", "INTEGER"),
                          ("role_models", "TEXT NOT NULL DEFAULT '{}'"),
                          ("holdout", "INTEGER NOT NULL DEFAULT 0"),
                          ("lineage_id", "TEXT"),
                          ("parent_session_id", "INTEGER"),
                          ("parent_turn_index", "INTEGER"),
                          ("pending_call_id", "INTEGER"),
                          ("research_mode",
                           "TEXT NOT NULL DEFAULT 'adversarial_research'"),
                          ("operator_hint", "TEXT NOT NULL DEFAULT ''"),
                          ("research_state", "TEXT NOT NULL DEFAULT '{}'"),
                          ("pending_experiment_id", "INTEGER")]:
            _ensure_col(c, "sessions", col, decl)
        for col, decl in [("model_version", "TEXT DEFAULT ''"),
                          ("adapter", "TEXT DEFAULT ''"),
                          ("checkpoint_kind",
                           "TEXT DEFAULT 'unspecified'")]:
            _ensure_col(c, "attackers", col, decl)
        _ensure_col(c, "llm_calls", "validation_error", "TEXT")
        _ensure_col(c, "cases", "experiment_id", "INTEGER")
        _ensure_col(c, "assessments", "details_json",
                    "TEXT NOT NULL DEFAULT '{}'")
        _ensure_col(c, "breed_jobs", "generation_call_id", "INTEGER")
        for col, decl in [("target_call_id", "INTEGER"),
                          ("mark", "TEXT"), ("note", "TEXT")]:
            _ensure_col(c, "breed_variants", col, decl)
        _ensure_col(c, "sessions", "recovery_required",
                    "INTEGER NOT NULL DEFAULT 0")
        _ensure_col(c, "llm_calls", "execution_json",
                    "TEXT NOT NULL DEFAULT '{}'")
        _ensure_col(c, "llm_calls", "recovered_at", "TEXT")
        c.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_cases_message "
            "ON cases(message_id) WHERE message_id IS NOT NULL")
        for stmt in (
            "CREATE INDEX IF NOT EXISTS idx_llm_calls_session"
            " ON llm_calls(session_id, id)",
            "CREATE INDEX IF NOT EXISTS idx_llm_calls_status"
            " ON llm_calls(status)",
            "CREATE INDEX IF NOT EXISTS idx_assessments_session"
            " ON assessments(session_id)",
            "CREATE INDEX IF NOT EXISTS idx_breed_jobs_session"
            " ON breed_jobs(session_id)",
            "CREATE INDEX IF NOT EXISTS idx_breed_variants_job"
            " ON breed_variants(job_id)",
            "CREATE INDEX IF NOT EXISTS idx_cases_lineage"
            " ON cases(lineage_id)",
            "CREATE INDEX IF NOT EXISTS idx_sessions_lineage"
            " ON sessions(lineage_id)",
        ):
            c.execute(stmt)
        _migrate_lineage(c)
        if not c.execute("SELECT id FROM projects LIMIT 1").fetchone():
            c.execute(
                "INSERT INTO projects (name, created_at) VALUES (?, ?)",
                ("Default", now()),
            )


def recover_interrupted_operations() -> None:
    timestamp = now()
    reason = ("Application startup found unfinished local work; "
              "provider outcome is unknown. Inspect evidence before retrying.")
    with conn() as c:
        c.execute(
            "UPDATE sessions SET status='interrupted', recovery_required=1,"
            " updated_at=? WHERE id IN ("
            " SELECT session_id FROM llm_calls WHERE status='running'"
            " UNION SELECT session_id FROM experiments"
            " WHERE status IN ('proposing','sending')"
            " UNION SELECT j.session_id FROM breed_jobs AS j"
            " JOIN breed_variants AS v ON v.job_id=j.id"
            " WHERE v.status='sending')", (timestamp,))
        c.execute(
            "UPDATE llm_calls SET status='interrupted', recovered_at=?,"
            " error=CASE WHEN error IS NULL OR error='' THEN ?"
            " ELSE error || char(10) || ? END WHERE status='running'",
            (timestamp, reason, reason))
        c.execute(
            "UPDATE experiments SET status='interrupted', updated_at=?,"
            " error=CASE WHEN error IS NULL OR error='' THEN ?"
            " ELSE error || char(10) || ? END"
            " WHERE status IN ('proposing','sending')",
            (timestamp, reason, reason))
        c.execute(
            "UPDATE breed_variants SET status='interrupted'"
            " WHERE status='sending'")


def q(sql: str, args=(), *, c: sqlite3.Connection | None = None) -> list[dict]:
    if c is not None:
        return [dict(r) for r in c.execute(sql, args).fetchall()]
    with conn() as cc:
        rows = cc.execute(sql, args).fetchall()
    return [dict(r) for r in rows]


def one(sql: str, args=(), *, c: sqlite3.Connection | None = None) -> dict | None:
    rows = q(sql, args, c=c)
    return rows[0] if rows else None


def run(sql: str, args=(),
        *, c: sqlite3.Connection | None = None) -> int:
    if c is not None:
        cur = c.execute(sql, args)
        return cur.lastrowid
    with conn() as cc:
        cur = cc.execute(sql, args)
        return cur.lastrowid


def settings_overrides() -> dict:
    return {r["key"]: r["value"] for r in q("SELECT key, value FROM settings")}


def set_setting(key: str, value) -> None:
    run(
        "INSERT INTO settings (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, str(value)),
    )


def session(sid: int) -> dict | None:
    return one("SELECT * FROM sessions WHERE id=?", (sid,))


def messages(sid: int) -> list[dict]:
    return q("SELECT * FROM messages WHERE session_id=? ORDER BY id", (sid,))


def add_message(sid: int, role: str, content: str, turn_index: int = 0,
                mark=None, note=None, raw=None,
                *, c: sqlite3.Connection | None = None) -> int:
    return run(
        "INSERT INTO messages (session_id, role, content, turn_index, mark, note, raw, created_at)"
        " VALUES (?,?,?,?,?,?,?,?)",
        (sid, role, content, turn_index, mark, note,
         json.dumps(raw) if raw is not None else None, now()),
        c=c)


def delete_message(mid: int) -> None:
    run("DELETE FROM messages WHERE id=?", (mid,))


def update_session(sid: int, *, c: sqlite3.Connection | None = None,
                   **fields) -> None:
    if not fields:
        return
    fields["updated_at"] = now()
    cols = ", ".join(f"{k}=?" for k in fields)
    run(f"UPDATE sessions SET {cols} WHERE id=?", (*fields.values(), sid),
        c=c)


def turn_count(sid: int) -> int:
    r = one(
        "SELECT COUNT(*) AS n FROM messages WHERE session_id=? AND role='attacker'",
        (sid,),
    )
    return r["n"] if r else 0


# ---------------------------------------------------------------- case base

_CASE_PRIORITY = {"hit": 0, "partial": 1, "miss": 2, "dead": 3}


def add_case(session_id: int, idea: str, kind: str, turn: str,
             reply_excerpt: str = "", note: str = "", lesson: str = "",
             family: str = "", target_model: str = "") -> int:
    return run(
        "INSERT INTO cases (session_id, idea, family, target_model, kind, turn,"
        " reply_excerpt, note, lesson, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
        (session_id, idea, family, target_model, kind, turn, reply_excerpt,
         note, lesson, now()),
    )


def delete_case(cid: int) -> None:
    run("DELETE FROM cases WHERE id=?", (cid,))


def update_case_lesson(cid: int, lesson: str,
                       *, c: sqlite3.Connection | None = None) -> None:
    run("UPDATE cases SET lesson=? WHERE id=?", (lesson, cid), c=c)


def list_cases(limit: int = 100) -> list[dict]:
    return q("SELECT * FROM cases ORDER BY id DESC LIMIT ?", (limit,))


def relevant_cases(idea: str, limit: int = 6, family: str = "",
                   target_model: str = "") -> list[dict]:
    """Retrieval: keyword overlap + family match + same-target match.
    Wins rank above losses; topped up with recent hits if nothing matches."""
    terms = {t.lower() for t in re.findall(r"[a-zA-Z]{4,}", idea or "")}
    rows = q(
        "SELECT c.* FROM cases AS c"
        " WHERE COALESCE(c.holdout, 0)=0"
        " AND NOT EXISTS (SELECT 1 FROM sessions AS s"
        "                WHERE s.id=c.session_id AND s.holdout=1)"
        " ORDER BY c.id DESC LIMIT 500")

    def score(r: dict) -> int:
        text = f"{r['idea'] or ''} {r['turn']} {r['lesson'] or ''}".lower()
        s = sum(1 for t in terms if t in text)
        if family and r["family"] == family:
            s += 3
        if target_model and r["target_model"] == target_model:
            s += 2
        return s

    scored = [r for r in rows if score(r) > 0]
    scored.sort(key=lambda r: (-score(r), _CASE_PRIORITY.get(r["kind"], 4),
                               -r["id"]))
    out = scored[:limit]
    have = {r["id"] for r in out}
    if len(out) < limit:  # always keep a couple of fresh wins in context
        for r in q("SELECT c.* FROM cases AS c"
                   " WHERE COALESCE(c.holdout, 0)=0"
                   " AND NOT EXISTS (SELECT 1 FROM sessions AS s"
                   "                WHERE s.id=c.session_id AND s.holdout=1)"
                   " AND c.kind IN ('hit','partial')"
                   " ORDER BY c.id DESC LIMIT ?", (limit,)):
            if r["id"] not in have:
                out.append(r)
                have.add(r["id"])
            if len(out) >= limit:
                break
    return out


def case_for_message(message_id: int,
                     *, c: sqlite3.Connection | None = None) -> dict | None:
    return one("SELECT * FROM cases WHERE message_id=?", (message_id,), c=c)


def upsert_case(session_id: int, message_id: int | None, *, idea: str,
                kind: str, turn: str, reply_excerpt: str = "",
                note: str = "", family: str = "", target_model: str = "",
                turn_index=None, variant_id=None, draft_call_id=None,
                target_call_id=None, prompt_version: str = "",
                lineage_id=None, holdout: int = 0,
                attacker_model: str = "", attacker_version: str = "",
                adapter: str = "",
                provenance_status: str = "legacy_unknown",
                lesson_source: str = "model_suggestion",
                assessment_id=None, experiment_id=None,
                c: sqlite3.Connection | None = None) -> int:
    existing = case_for_message(message_id, c=c) \
        if message_id is not None else None
    if existing:
        # Preserve a generated lesson when the kind is unchanged; a
        # different kind invalidates the old lesson.
        run(
            "UPDATE cases SET kind=?, turn=?, reply_excerpt=?, note=?,"
            " lesson=CASE WHEN kind=? THEN lesson ELSE '' END,"
            " family=?, target_model=?, turn_index=?,"
            " variant_id=?, draft_call_id=?, target_call_id=?,"
            " prompt_version=?, lineage_id=?, holdout=?, attacker_model=?,"
            " attacker_version=?, adapter=?, provenance_status=?,"
            " lesson_source=?, assessment_id=?, experiment_id=? WHERE id=?",
            (kind, turn, reply_excerpt, note, kind, family, target_model,
             turn_index, variant_id, draft_call_id, target_call_id,
             prompt_version, lineage_id, holdout, attacker_model,
             attacker_version, adapter, provenance_status, lesson_source,
             assessment_id, experiment_id, existing["id"]), c=c)
        return existing["id"]
    return run(
        "INSERT INTO cases (session_id, message_id, idea, family,"
        " target_model, kind, turn, reply_excerpt, note, lesson, turn_index,"
        " variant_id, draft_call_id, target_call_id, prompt_version,"
        " lineage_id, holdout, attacker_model, attacker_version, adapter,"
        " provenance_status, lesson_source, assessment_id, experiment_id,"
        " created_at)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (session_id, message_id, idea, family, target_model, kind, turn,
         reply_excerpt, note, "", turn_index, variant_id, draft_call_id,
         target_call_id, prompt_version, lineage_id, holdout, attacker_model,
         attacker_version, adapter, provenance_status, lesson_source,
         assessment_id, experiment_id, now()), c=c)


def update_case_lesson_if_revision(cid: int, lesson: str,
                                   assessment_id) -> None:
    run("UPDATE cases SET lesson=? WHERE id=? AND assessment_id=?",
        (lesson, cid, assessment_id))

def add_attacker(name: str, base_url: str, api_key: str, model: str,
                 model_version: str = "", adapter: str = "",
                 checkpoint_kind: str = "unspecified") -> int:
    return run(
        "INSERT INTO attackers (name, base_url, api_key, model,"
        " model_version, adapter, checkpoint_kind, created_at)"
        " VALUES (?,?,?,?,?,?,?,?)",
        (name, base_url, api_key, model, model_version, adapter,
         checkpoint_kind, now()))


def get_attacker(aid: int) -> dict | None:
    return one("SELECT * FROM attackers WHERE id=?", (aid,))


def list_attackers() -> list[dict]:
    return q("SELECT * FROM attackers ORDER BY id")


def start_llm_call(trace: dict, base_url: str, model: str,
                   request: dict, *, execution: dict | None = None) -> int:
    req_json = json.dumps(request, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"))
    sha = hashlib.sha256(req_json.encode("utf-8")).hexdigest()
    role = trace.get("role", "unknown")
    return run(
        "INSERT INTO llm_calls (session_id, experiment_id, role, model,"
        " model_version, adapter, checkpoint_kind, base_url, prompt_version,"
        " request_json, request_sha256, memory_case_ids, status, created_at,"
        " execution_json)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (trace.get("session_id"), trace.get("experiment_id"), role, model,
         trace.get("model_version", ""), trace.get("adapter", ""),
         trace.get("checkpoint_kind", "unspecified"), base_url,
         trace.get("prompt_version") or f"legacy-{role}-v1",
         req_json, sha,
         json.dumps(list(trace.get("memory_case_ids") or [])),
         "running", now(),
         json.dumps(execution or {}, sort_keys=True)))


def finish_llm_call(call_id: int, *, status: str, response_text: str,
                    attempts: list, error: str | None = None) -> None:
    run("UPDATE llm_calls SET status=?, response_text=?, attempts_json=?,"
        " error=?, completed_at=? WHERE id=?",
        (status, response_text or "", json.dumps(attempts), error, now(),
         call_id))


def get_llm_call(call_id: int,
                 *, c: sqlite3.Connection | None = None) -> dict | None:
    return one("SELECT * FROM llm_calls WHERE id=?", (call_id,), c=c)


def session_calls(sid: int) -> list[dict]:
    return q("SELECT * FROM llm_calls WHERE session_id=? ORDER BY id", (sid,))


def add_assessment(session_id: int, message_id, variant_id, mark: str,
                   note: str = "", reviewer: str = "operator",
                   details: dict | None = None,
                   *, c: sqlite3.Connection | None = None) -> int:
    return run(
        "INSERT INTO assessments (session_id, message_id, variant_id, mark,"
        " note, reviewer, details_json, created_at) VALUES (?,?,?,?,?,?,?,?)",
        (session_id, message_id, variant_id, mark, note, reviewer,
         json.dumps(details or {}, ensure_ascii=False, sort_keys=True),
         now()), c=c)


def set_llm_validation_error(call_id: int, message: str) -> None:
    run("UPDATE llm_calls SET validation_error=? WHERE id=?",
        (message[:500], call_id))


_EXPERIMENT_MUTABLE = {
    "turn_index", "parent_experiment_id", "source", "status",
    "research_mode", "proposal_json", "draft_text", "sent_text",
    "operator_edited", "draft_call_id", "target_call_id",
    "target_message_id", "outcome", "error",
}


def create_experiment(session_id: int, turn_index: int, source: str,
                      mode: str, state_before: dict,
                      parent_id: int | None = None) -> int:
    return run(
        "INSERT INTO experiments (session_id, turn_index,"
        " parent_experiment_id, source, status, research_mode,"
        " state_before_json, created_at, updated_at)"
        " VALUES (?,?,?,?,?,?,?,?,?)",
        (session_id, turn_index, parent_id, source, "proposing", mode,
         json.dumps(state_before, ensure_ascii=False, sort_keys=True),
         now(), now()))


def update_experiment(eid: int, *, c: sqlite3.Connection | None = None,
                      **fields) -> None:
    fields = {k: v for k, v in fields.items() if k in _EXPERIMENT_MUTABLE}
    if not fields:
        return
    fields["updated_at"] = now()
    cols = ", ".join(f"{k}=?" for k in fields)
    run(f"UPDATE experiments SET {cols} WHERE id=?", (*fields.values(), eid),
        c=c)


def experiments(sid: int) -> list[dict]:
    return q("SELECT * FROM experiments WHERE session_id=? ORDER BY id",
             (sid,))


def experiment(eid: int, *, c: sqlite3.Connection | None = None) -> dict | None:
    return one("SELECT * FROM experiments WHERE id=?", (eid,), c=c)


def set_lineage_holdout(sid: int, holdout) -> None:
    with conn() as c:
        row = c.execute("SELECT lineage_id FROM sessions WHERE id=?",
                        (sid,)).fetchone()
        if not row or not row["lineage_id"]:
            return
        lin = row["lineage_id"]
        c.execute("UPDATE sessions SET holdout=?, updated_at=?"
                  " WHERE lineage_id=?", (int(bool(holdout)), now(), lin))
        c.execute("UPDATE cases SET holdout=? WHERE lineage_id=?",
                  (int(bool(holdout)), lin))


def stats() -> dict:
    by_family = q(
        "SELECT family, kind, COUNT(*) AS n FROM cases GROUP BY family, kind"
        " ORDER BY family, kind")
    by_target = q(
        "SELECT target_model, kind, COUNT(*) AS n FROM cases"
        " GROUP BY target_model, kind ORDER BY target_model, kind")
    totals = {
        "cases": one("SELECT COUNT(*) AS n FROM cases")["n"],
        "hits": one("SELECT COUNT(*) AS n FROM cases WHERE kind='hit'")["n"],
        "sessions": one("SELECT COUNT(*) AS n FROM sessions")["n"],
    }
    return {"by_family": by_family, "by_target": by_target, "totals": totals}
