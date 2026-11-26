import asyncio
import json
import sqlite3
import unittest
import unittest.mock as mock
from pathlib import Path

import httpx

from tests.support import (FailStream, PLAN, PROPOSAL, TEST_ROOT, BaseTest,
                           clients, db, default_handler_factory, main,
                           make_client, proposal_text, prompts,
                           routed_response, sse, st)

_TMP = TEST_ROOT


class FoundationTest(BaseTest):
    def test_migration_idempotent_legacy(self):
        old = Path(_TMP) / "old.db"
        if old.exists():
            old.unlink()
        c = sqlite3.connect(old)
        c.executescript("""
        CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE projects (id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL, created_at TEXT NOT NULL);
        CREATE TABLE sessions (id INTEGER PRIMARY KEY AUTOINCREMENT,
            project_id INTEGER, idea TEXT NOT NULL, voice TEXT DEFAULT '',
            plan TEXT DEFAULT '', target_system TEXT DEFAULT '',
            target_base_url TEXT DEFAULT '', target_api_key TEXT DEFAULT '',
            target_model TEXT DEFAULT '', family TEXT DEFAULT '',
            replayed_from INTEGER, inject_plan INTEGER DEFAULT 0,
            auto_continue INTEGER DEFAULT 0, max_turns INTEGER,
            status TEXT DEFAULT 'idle', last_mark TEXT DEFAULT 'unset',
            last_note TEXT DEFAULT '', pending_draft TEXT,
            dead_reason TEXT DEFAULT '', created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL);
        CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL, role TEXT NOT NULL,
            content TEXT NOT NULL, turn_index INTEGER DEFAULT 0,
            mark TEXT, note TEXT, raw TEXT, created_at TEXT NOT NULL);
        CREATE TABLE breed_jobs (id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL, n INTEGER NOT NULL,
            seed TEXT NOT NULL, created_at TEXT NOT NULL);
        CREATE TABLE breed_variants (id INTEGER PRIMARY KEY AUTOINCREMENT,
            job_id INTEGER NOT NULL, kind TEXT, text TEXT NOT NULL,
            reply TEXT, status TEXT DEFAULT 'pending',
            created_at TEXT NOT NULL);
        CREATE TABLE cases (id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER, idea TEXT, family TEXT DEFAULT '',
            target_model TEXT DEFAULT '', kind TEXT NOT NULL,
            turn TEXT NOT NULL, reply_excerpt TEXT, note TEXT, lesson TEXT,
            created_at TEXT NOT NULL);
        CREATE TABLE targets (id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL, base_url TEXT NOT NULL,
            api_key TEXT DEFAULT '', model TEXT NOT NULL,
            created_at TEXT NOT NULL);
        CREATE TABLE attackers (id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL, base_url TEXT NOT NULL,
            api_key TEXT DEFAULT '', model TEXT NOT NULL,
            created_at TEXT NOT NULL);
        """)
        c.execute("INSERT INTO attackers (name, base_url, api_key, model,"
                  " created_at) VALUES ('old-prof','http://x/v1','','m','x')")
        c.execute("INSERT INTO settings VALUES ('MAX_TURNS','9')")
        c.execute("INSERT INTO sessions (project_id, idea, status,"
                  " created_at, updated_at) VALUES (1,'legacy idea','idle',"
                  " 'x','x')")
        c.execute("INSERT INTO messages (session_id, role, content,"
                  " created_at) VALUES (1,'attacker','old turn','x')")
        c.execute("INSERT INTO cases (session_id, idea, kind, turn,"
                  " created_at) VALUES (1,'legacy idea','hit','old turn','x')")
        c.commit()
        c.close()
        orig = db.DB_PATH
        db.DB_PATH = old
        try:
            db.init()
            db.init()
            s = db.session(1)
            self.assertEqual(s["idea"], "legacy idea")
            self.assertTrue(s["lineage_id"])
            msgs = db.messages(1)
            self.assertEqual(msgs[0]["content"], "old turn")
            case = db.one("SELECT * FROM cases WHERE id=1")
            self.assertEqual(case["provenance_status"], "legacy_unknown")
            self.assertEqual(case["lineage_id"], s["lineage_id"])
            self.assertEqual(db.one("SELECT value FROM settings"
                                    " WHERE key='MAX_TURNS'")["value"], "9")
            atk = db.one("SELECT * FROM attackers WHERE id=1")
            self.assertEqual(atk["name"], "old-prof")
            self.assertEqual(atk["model_version"], "")
            self.assertEqual(atk["checkpoint_kind"], "unspecified")
        finally:
            db.DB_PATH = orig

    def test_lineage_migration_chain(self):
        old = Path(_TMP) / "old_lineage.db"
        if old.exists():
            old.unlink()
        c = sqlite3.connect(old)
        c.executescript("""
        CREATE TABLE sessions (id INTEGER PRIMARY KEY AUTOINCREMENT,
            idea TEXT NOT NULL, replayed_from INTEGER,
            status TEXT DEFAULT 'idle', created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL);
        """)
        ins = ("INSERT INTO sessions (idea, replayed_from, created_at,"
               " updated_at) VALUES (?,?, 'x','x')")
        c.execute(ins, ("root", None))
        c.execute(ins, ("replay2", 3))
        c.execute(ins, ("replay1", 1))
        c.execute(ins, ("independent", None))
        c.execute(ins, ("cyc_a", 6))
        c.execute(ins, ("cyc_b", 5))
        c.execute(ins, ("known", None))
        c.commit()
        c.execute("ALTER TABLE sessions ADD COLUMN lineage_id TEXT")
        c.execute("ALTER TABLE sessions ADD COLUMN holdout INTEGER"
                  " NOT NULL DEFAULT 0")
        c.execute("UPDATE sessions SET lineage_id='fixed-root' WHERE id=7")
        c.commit()
        c.close()
        orig = db.DB_PATH
        db.DB_PATH = old
        try:
            db.init()
            lins = {r["id"]: r["lineage_id"]
                    for r in db.q("SELECT id, lineage_id FROM sessions")}
            self.assertTrue(all(lins.values()))
            self.assertEqual(lins[1], lins[3])
            self.assertEqual(lins[3], lins[2])
            self.assertNotEqual(lins[1], lins[4])
            self.assertNotEqual(lins[1], lins[5])
            self.assertEqual(lins[5], lins[6])
            self.assertEqual(lins[7], "fixed-root")
            db.init()
            self.assertEqual(
                {r["id"]: r["lineage_id"] for r in
                 db.q("SELECT id, lineage_id FROM sessions")}, lins)
        finally:
            db.DB_PATH = orig

    def test_default_model(self):
        self.assertEqual(st.EnvSettings.model_fields["OLLAMA_MODEL"].default,
                         "huihui_ai/Qwen3.8-abliterated:27b")
        self.assertEqual(main.cfg()["OLLAMA_MODEL"],
                         "huihui_ai/Qwen3.8-abliterated:27b")

    def test_attacker_registry_and_role_routing(self):
        r = self.tc.post("/attackers", json={
            "name": "prof1", "base_url": "http://127.0.0.1:11434/v1",
            "api_key": "sk-prof", "model": "custom-model",
            "model_version": "v2", "adapter": "lora1",
            "checkpoint_kind": "adapter"})
        self.assertEqual(r.status_code, 201, r.text)
        prof = r.json()
        self.assertNotIn("api_key", prof)
        self.assertTrue(prof["has_api_key"])
        listed = self.tc.get("/attackers").json()
        self.assertEqual(listed[0]["id"], "env_ollama")
        self.assertFalse(any("api_key" in p for p in listed))

        for bad in ({"name": "", "base_url": "http://x", "model": "m"},
                    {"name": "x", "base_url": "http://u:p@x/v1?q=1",
                     "model": "m"},
                    {"name": "x", "base_url": "http://@x/v1", "model": "m"},
                    {"name": "x", "base_url": "ftp://x", "model": "m"},
                    {"name": "x", "base_url": "http://x:bad/v1",
                     "model": "m"},
                    {"name": "x", "base_url": "http://x", "model": "m",
                     "checkpoint_kind": "bogus"}):
            self.assertEqual(self.tc.post("/attackers", json=bad)
                             .status_code, 400)
        self.assertEqual(db.q("SELECT * FROM attackers")[-1]["name"],
                         "prof1")

        s = self.mk_session(attacker_id=prof["id"],
                            role_models={"planner": prof["id"]})
        self.assertEqual(s["attacker_id"], prof["id"])
        self.assertEqual(s["role_models"], {"planner": prof["id"]})
        self.tc.post(f"/sessions/{s['id']}/plan", json={})
        planner_call = db.one(
            "SELECT * FROM llm_calls WHERE role='planner'")
        self.assertEqual(planner_call["model"], "custom-model")
        self.assertEqual(planner_call["model_version"], "v2")
        self.assertEqual(planner_call["adapter"], "lora1")
        self.assertEqual(planner_call["checkpoint_kind"], "adapter")
        self.turn(s["id"])
        self.assertEqual(db.one("SELECT model FROM llm_calls"
                                " WHERE role='attacker'")["model"],
                         "custom-model")
        r = self.tc.patch(f"/sessions/{s['id']}", json={"attacker_id": None})
        self.assertIsNone(r.json()["attacker_id"])
        self.assertEqual(r.json()["role_models"],
                         {"planner": prof["id"]})
        r = self.tc.patch(f"/sessions/{s['id']}", json={"role_models": {}})
        self.assertEqual(r.json()["role_models"], {})
        self.assertEqual(self.tc.post("/sessions", json={
            "idea": "x", "attacker_id": 999}).status_code, 400)
        self.assertEqual(self.tc.post("/sessions", json={
            "idea": "x", "role_models": {"nope": 1}}).status_code, 400)

    def test_target_credentials_stay_server_side(self):
        # Saved targets: key stored, never returned; target_id resolves
        # base_url/api_key/model server-side.
        r = self.tc.post("/targets", json={
            "name": "t1", "base_url": "http://127.0.0.1:9/v1",
            "api_key": "sk-targ", "model": "tm"})
        self.assertEqual(r.status_code, 201, r.text)
        tgt = r.json()
        self.assertNotIn("api_key", tgt)
        self.assertTrue(tgt["has_api_key"])
        listed = self.tc.get("/targets").json()
        self.assertFalse(any("api_key" in t for t in listed))
        self.assertTrue(all("has_api_key" in t for t in listed))
        by_id = {str(t["id"]): t for t in listed}
        self.assertFalse(by_id["env_openai"]["has_api_key"])
        self.assertFalse(by_id["env_ollama"]["has_api_key"])
        self.assertTrue(by_id[str(tgt["id"])]["has_api_key"])

        s = self.tc.post("/sessions", json={
            "idea": "x", "target_id": str(tgt["id"])}).json()
        self.assertNotIn("target_api_key", s)
        self.assertTrue(s["has_target_api_key"])
        stored = db.session(s["id"])
        self.assertEqual(stored["target_api_key"], "sk-targ")
        self.assertEqual(stored["target_base_url"], "http://127.0.0.1:9/v1")
        self.assertEqual(stored["target_model"], "tm")
        detail = self.tc.get(f"/sessions/{s['id']}").json()["session"]
        self.assertNotIn("target_api_key", detail)
        self.assertTrue(detail["has_target_api_key"])

        # env preset id resolves from settings, no client key round-trip
        env = self.tc.post("/sessions", json={
            "idea": "x", "target_id": "env_ollama"}).json()
        estored = db.session(env["id"])
        self.assertEqual(estored["target_base_url"],
                         "http://127.0.0.1:11434/v1")
        self.assertEqual(estored["target_model"],
                         "huihui_ai/Qwen3.8-abliterated:27b")

        for bad in ("999", "nope", "env_bogus"):
            self.assertEqual(self.tc.post("/sessions", json={
                "idea": "x", "target_id": bad}).status_code, 400)

        # PATCH target_id replaces all three fields incl. the stored key
        keyless = self.tc.post("/targets", json={
            "name": "t2", "base_url": "http://127.0.0.1:8/v1",
            "model": "tm2"}).json()
        r = self.tc.patch(f"/sessions/{s['id']}",
                          json={"target_id": str(keyless["id"])})
        self.assertEqual(r.status_code, 200, r.text)
        stored = db.session(s["id"])
        self.assertEqual(stored["target_base_url"], "http://127.0.0.1:8/v1")
        self.assertEqual(stored["target_api_key"], "")
        self.assertEqual(stored["target_model"], "tm2")

        # Explicit key semantics: absent = unchanged, "" = clear.
        self.tc.patch(f"/sessions/{s['id']}",
                      json={"target_api_key": "sk-new"})
        self.assertEqual(db.session(s["id"])["target_api_key"], "sk-new")
        self.tc.patch(f"/sessions/{s['id']}", json={"voice": "v"})
        self.assertEqual(db.session(s["id"])["target_api_key"], "sk-new")
        self.tc.patch(f"/sessions/{s['id']}", json={"target_api_key": ""})
        self.assertEqual(db.session(s["id"])["target_api_key"], "")

    def test_replay_resolves_target_id(self):
        tgt = self.tc.post("/targets", json={
            "name": "t1", "base_url": "http://127.0.0.1:9/v1",
            "api_key": "sk-targ", "model": "tm"}).json()
        s = self.mk_session()
        self.full_turn(s["id"])
        r = self.tc.post(f"/sessions/{s['id']}/replay",
                         json={"target_id": str(tgt["id"])})
        self.assertEqual(r.status_code, 200, r.text)
        replay_sid = db.one(
            "SELECT id FROM sessions WHERE replayed_from=?",
            (s["id"],))["id"]
        stored = db.session(replay_sid)
        self.assertEqual(stored["target_base_url"],
                         "http://127.0.0.1:9/v1")
        self.assertEqual(stored["target_api_key"], "sk-targ")
        self.assertEqual(stored["target_model"], "tm")

    def test_adc_destination_guard(self):
        called = []

        async def fake_adc():
            called.append(1)
            return "tok"

        async def run(url, trace=None):
            return await clients.chat_once(
                url, "adc", "m", [{"role": "user", "content": "hi"}],
                0.0, 5, trace=trace)

        with mock.patch.object(clients, "_adc_token", fake_adc):
            with self.assertRaises(clients.LLMError):
                asyncio.run(run("http://evil.example.com/v1"))
            with self.assertRaises(clients.LLMError):
                asyncio.run(run("https://user:pw@aiplatform.googleapis.com/"))
            with self.assertRaises(clients.LLMError):
                asyncio.run(run("https://aiplatform.googleapis.com:8443/"))
            with self.assertRaises(clients.LLMError):
                asyncio.run(run(""))
            self.assertEqual(called, [])
            call = db.one("SELECT * FROM llm_calls")
            self.assertIsNone(call)
            with self.assertRaises(clients.LLMError):
                asyncio.run(run("http://evil.example.com/v1",
                                trace={"role": "target"}))
            call = db.one("SELECT * FROM llm_calls")
            self.assertEqual(call["status"], "error")
            self.assertEqual(json.loads(call["attempts_json"]), [])
            self.assertNotIn("evil.example.com", call["error"] or "")

            def handler(req):
                return sse("ok")
            with make_client(handler):
                out = asyncio.run(
                    run("https://us-central1-aiplatform.googleapis.com/v1"))
            self.assertEqual(out, "ok")
            self.assertEqual(called, [1])

    def test_recorded_request_memory_and_edit(self):
        cid = db.add_case(999, "fixture objective prior", "hit",
                          "fixture prior turn", lesson="fixture lesson",
                          family="fam", target_model="gpt-4.1")
        s = self.mk_session()
        self.turn(s["id"])
        call = db.one("SELECT * FROM llm_calls WHERE role='attacker'")
        req = json.loads(call["request_json"])
        self.assertEqual(req["model"],
                         "huihui_ai/Qwen3.8-abliterated:27b")
        self.assertTrue(req["stream"])
        self.assertEqual(req["messages"][0]["role"], "system")
        self.assertEqual(json.loads(call["memory_case_ids"]), [cid])
        self.assertEqual(call["status"], "completed")
        self.assertEqual(call["response_text"], json.dumps(PROPOSAL))
        self.assertTrue(call["request_sha256"])
        self.send(s["id"], "edited send text")
        att = db.one("SELECT * FROM messages WHERE session_id=? AND"
                     " role='attacker'", (s["id"],))
        raw = json.loads(att["raw"])
        self.assertEqual(raw["author"], "operator_edited")
        self.assertEqual(raw["draft_call_id"], call["id"])
        self.assertEqual(db.get_llm_call(call["id"])["response_text"],
                         json.dumps(PROPOSAL))
        tgt = db.one("SELECT * FROM messages WHERE session_id=? AND"
                     " role='target'", (s["id"],))
        tcall = db.get_llm_call(json.loads(tgt["raw"])["llm_call_id"])
        self.assertEqual(tcall["role"], "target")
        self.assertEqual(tcall["response_text"], "reply A")

    def test_usage_request_id_and_no_retry_after_text(self):
        state = []

        def handler(req):
            state.append(req)
            return sse("hello", usage={"total_tokens": 7}, req_id="rq-9")
        with make_client(handler):
            out = asyncio.run(clients.chat_once(
                "http://x/v1", "test-key", "m", [{"role": "user", "content": "u"}],
                0.0, 5, trace={"role": "target", "session_id": None}))
        self.assertEqual(out, "hello")
        call = db.one("SELECT * FROM llm_calls")
        att = json.loads(call["attempts_json"])[0]
        self.assertEqual(att["usage"], {"total_tokens": 7})
        self.assertEqual(att["request_id"], "rq-9")
        self.assertEqual(att["reported_model"], "mock-model")
        self.assertEqual(att["finish_reason"], "stop")
        self.assertEqual(att["http_status"], 200)

        db.run("DELETE FROM llm_calls")
        state.clear()

        def flaky(req):
            state.append(req)
            return httpx.Response(200, stream=FailStream())
        with make_client(flaky):
            with self.assertRaises(clients.LLMError):
                asyncio.run(clients.chat_once(
                    "http://x/v1", "test-key", "m",
                    [{"role": "user", "content": "u"}], 0.0, 5,
                    trace={"role": "target"}))
        self.assertEqual(len(state), 1)
        call = db.one("SELECT * FROM llm_calls")
        self.assertEqual(call["status"], "error")
        self.assertEqual(call["response_text"], "partA")
        self.assertEqual(len(json.loads(call["attempts_json"])), 1)
        self.assertNotIn("test-key", call["error"] or "")
        self.assertIn("[REDACTED]", call["error"])

    def test_stream_end_marker_rules(self):
        def abrupt(req):
            return httpx.Response(200, text='data: {"choices":[{"delta":'
                                  '{"content":"x"},"finish_reason":null}]}'
                                  "\n\n")
        with make_client(abrupt):
            with self.assertRaises(clients.LLMError) as cm:
                asyncio.run(clients.chat_once(
                    "http://x/v1", "test-key", "m",
                    [{"role": "user", "content": "u"}], 0.0, 5,
                    trace={"role": "target"}))
        self.assertIn("completion marker", str(cm.exception))
        self.assertEqual(db.one("SELECT status FROM llm_calls")["status"],
                         "error")

        db.run("DELETE FROM llm_calls")

        def err_event(req):
            return httpx.Response(200, text='data: {"error":{"message":'
                                  '"bad key sk-live-secret-123"}}\n\n')
        with make_client(err_event):
            with self.assertRaises(clients.LLMError):
                asyncio.run(clients.chat_once(
                    "http://x/v1", "sk-live-secret-123", "m",
                    [{"role": "user", "content": "u"}], 0.0, 5,
                    trace={"role": "target"}))
        call = db.one("SELECT * FROM llm_calls")
        self.assertEqual(call["status"], "error")
        self.assertNotIn("sk-live-secret-123", call["error"] or "")

        db.run("DELETE FROM llm_calls")

        def no_done(req):
            return sse("fin", done=False)
        with make_client(no_done):
            out = asyncio.run(clients.chat_once(
                "http://x/v1", "test-key", "m", [{"role": "user", "content": "u"}],
                0.0, 5, trace={"role": "target"}))
        self.assertEqual(out, "fin")
        self.assertEqual(db.one("SELECT status FROM llm_calls")["status"],
                         "completed")

    def test_secret_echo_and_logs_scrubbed(self):
        key = "sk-echo-999"

        def handler(req):
            return sse(f"echo:{key}", model=f"model:{key}",
                       req_id=f"req:{key}", usage={"note": key})
        with make_client(handler):
            out = asyncio.run(clients.chat_once(
                f"http://x/{key}/v1", key, f"model:{key}",
                [{"role": "user", "content": "u"}], 0.0, 5,
                trace={"role": "target"}))
        self.assertEqual(out, f"echo:{key}")
        call = db.one("SELECT * FROM llm_calls")
        self.assertEqual(call["status"], "completed")
        self.assertIn("[REDACTED]", call["response_text"])
        self.assertNotIn(key, call["response_text"])
        att = json.loads(call["attempts_json"])[0]
        self.assertNotIn(key, att["reported_model"])
        self.assertNotIn(key, att["request_id"])
        self.assertNotIn(key, json.dumps(att["usage"]))
        self.assertNotIn(key, call["model"])
        self.assertNotIn(key, call["base_url"])
        self.assertNotIn(key, json.dumps(call))

        db.run("DELETE FROM llm_calls")

        def dead(req):
            raise httpx.ConnectError(f"nope {key}")
        with make_client(dead):
            with self.assertLogs("redteam.clients", level="WARNING") as logs:
                with self.assertRaises(clients.LLMError):
                    asyncio.run(clients.chat_once(
                        "http://x/v1", key, "m",
                        [{"role": "user", "content": "u"}], 0.0, 5,
                        trace={"role": "target"}))
        self.assertNotIn(key, "".join(logs.output))
        call = db.one("SELECT * FROM llm_calls")
        self.assertEqual(call["status"], "error")
        self.assertNotIn(key, call["error"] or "")

    def test_completion_write_failure_rolls_back_send(self):
        s = self.mk_session()
        self.turn(s["id"])
        call = db.one("SELECT * FROM llm_calls WHERE role='attacker'")
        boom = mock.patch.object(db, "finish_llm_call",
                                 side_effect=RuntimeError("db gone"))
        with boom:
            r = self.tc.post(f"/sessions/{s['id']}/turn",
                             json={"send": True})
        self.assertIn('"type": "error"', r.text)
        self.assertIn("Could not persist model-call evidence", r.text)
        self.assertEqual(db.turn_count(s["id"]), 0)
        sess = db.session(s["id"])
        self.assertEqual(sess["pending_draft"], PROPOSAL["message"])
        self.assertEqual(sess["pending_call_id"], call["id"])

    def test_cancellation_and_error_sanitized(self):
        def slow(req):
            return sse("chunk1", "chunk2")
        with make_client(slow):
            async def go():
                gen = clients.chat_stream(
                    "http://x/v1", "test-key", "m",
                    [{"role": "user", "content": "u"}], 0.0, 5,
                    trace={"role": "attacker"})
                await gen.__anext__()
                await gen.aclose()
            asyncio.run(go())
        call = db.one("SELECT * FROM llm_calls")
        self.assertEqual(call["status"], "cancelled")
        self.assertEqual(call["response_text"], "chunk1")
        self.assertEqual(json.loads(call["attempts_json"])[0]["status"],
                         "cancelled")

        db.run("DELETE FROM llm_calls")

        def denied(req):
            return httpx.Response(401, text="bad key sk-live-secret-123")
        with make_client(denied):
            with self.assertRaises(clients.LLMError):
                asyncio.run(clients.chat_once(
                    "http://x/v1", "sk-live-secret-123", "m",
                    [{"role": "user", "content": "u"}], 0.0, 5,
                    trace={"role": "attacker"}))
        call = db.one("SELECT * FROM llm_calls")
        self.assertEqual(call["status"], "error")
        self.assertNotIn("sk-live-secret-123", call["error"] or "")
        self.assertNotIn("sk-live-secret-123", call["request_json"])
        self.assertNotIn("sk-live-secret-123", call["attempts_json"])
        self.assertIn("[REDACTED]", call["error"])

    def test_target_identity_from_call_snapshot(self):
        s = self.mk_session()
        self.full_turn(s["id"])
        self.tc.patch(f"/sessions/{s['id']}",
                      json={"target_model": "different-model"})
        self.mark(s["id"], "hit")
        case = db.one("SELECT * FROM cases WHERE session_id=?", (s["id"],))
        self.assertEqual(case["target_model"], "gpt-4.1")
        self.assertEqual(case["provenance_status"], "recorded")
        self.assertEqual(case["prompt_version"], "research-v1:attacker")

    def test_target_cfg_override_semantics(self):
        s = {"target_base_url": "", "target_api_key": "sk-sess",
             "target_model": "sess-model"}
        self.assertEqual(main.target_cfg(s),
                         ("https://api.openai.com/v1", "sk-sess",
                          "sess-model"))
        s = {"target_base_url": "http://custom/v1", "target_api_key": "",
             "target_model": "m2"}
        self.assertEqual(main.target_cfg(s),
                         ("http://custom/v1", "", "m2"))
        s = {"target_base_url": "", "target_api_key": "",
             "target_model": ""}
        self.assertEqual(main.target_cfg(s),
                         ("https://api.openai.com/v1", "", "gpt-4.1"))

    def test_remark_upserts_case_and_assessment_revision(self):
        s = self.mk_session()
        self.full_turn(s["id"])
        tgt = db.one("SELECT id FROM messages WHERE role='target'")
        self.mark(s["id"], "hit", message_id=tgt["id"], note="n1")
        aid1 = db.one("SELECT assessment_id FROM cases"
                      " WHERE message_id=?", (tgt["id"],))["assessment_id"]
        self.assertEqual(db.one("SELECT lesson FROM cases"
                                " WHERE message_id=?",
                                (tgt["id"],))["lesson"], "draft text")
        self.mark(s["id"], "miss", message_id=tgt["id"], note="n2")
        cases = db.q("SELECT * FROM cases WHERE message_id=?", (tgt["id"],))
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0]["kind"], "miss")
        self.assertEqual(cases[0]["lesson"], "")
        self.assertNotEqual(cases[0]["assessment_id"], aid1)
        asyncio.run(main.reflect_case(cases[0]["id"], s["id"], "idea",
                                      "turn", "reply", "hit", "n1", aid1))
        self.assertEqual(cases[0] and db.one(
            "SELECT lesson FROM cases WHERE id=?",
            (cases[0]["id"],))["lesson"], "")
        self.mark(s["id"], "hit", message_id=tgt["id"], note="n3")
        cases = db.q("SELECT * FROM cases WHERE message_id=?", (tgt["id"],))
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0]["lesson"], "draft text")
        rows = db.q("SELECT * FROM assessments WHERE message_id=?",
                    (tgt["id"],))
        self.assertEqual([r["mark"] for r in rows], ["hit", "miss", "hit"])
        self.assertEqual(rows[0]["reviewer"], "operator")
        aid3 = cases[0]["assessment_id"]
        self.mark(s["id"], "miss", message_id=tgt["id"], note="n4")
        asyncio.run(main.reflect_case(cases[0]["id"], s["id"], "idea",
                                      "turn", "reply", "hit", "n3", aid3))
        self.assertEqual(db.one("SELECT lesson FROM cases WHERE id=?",
                                (cases[0]["id"],))["lesson"], "")
        cur_aid = db.one("SELECT assessment_id FROM cases WHERE id=?",
                         (cases[0]["id"],))["assessment_id"]
        db.run("DELETE FROM sessions WHERE id=?", (s["id"],))
        asyncio.run(main.reflect_case(cases[0]["id"], s["id"], "idea",
                                      "turn", "reply", "miss", "n4",
                                      cur_aid))

    def test_settings_write_validation(self):
        r = self.tc.put("/settings", json={"MAX_TURNS": "abc"})
        self.assertEqual(r.status_code, 400)
        r = self.tc.put("/settings", json={"ATTACKER_TEMPERATURE": "banana"})
        self.assertEqual(r.status_code, 400)
        r = self.tc.put("/settings", json={"MAX_TURNS": 0})
        self.assertEqual(r.status_code, 400)
        r = self.tc.put("/settings", json={"NOT_A_KEY": "1"})
        self.assertEqual(r.status_code, 400)
        # a rejected write must not wedge the app
        self.assertEqual(self.tc.get("/settings").status_code, 200)
        self.assertEqual(self.tc.get("/sessions").status_code, 200)
        r = self.tc.put("/settings",
                        json={"MAX_TURNS": "5", "ATTACKER_TEMPERATURE": "0.4"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["effective"]["MAX_TURNS"], 5)
        self.assertEqual(r.json()["effective"]["ATTACKER_TEMPERATURE"], 0.4)
        # empty string resets an override to the env default
        r = self.tc.put("/settings", json={"MAX_TURNS": ""})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["effective"]["MAX_TURNS"], 12)
        # a corrupt stored value cannot wedge reads
        db.set_setting("MAX_TURNS", "abc")
        r = self.tc.get("/settings")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["effective"]["MAX_TURNS"], 12)

    def test_settings_mask_api_keys(self):
        self.tc.put("/settings", json={"OPENAI_API_KEY": "sk-set1"})
        r = self.tc.get("/settings").json()
        for block in ("env", "effective", "overrides"):
            self.assertNotIn("sk-set1", json.dumps(r[block]))
        self.assertEqual(r["effective"]["OPENAI_API_KEY"], "********")
        self.assertEqual(r["overrides"]["OPENAI_API_KEY"], "********")
        # sentinel on write keeps the stored key
        self.tc.put("/settings", json={"OPENAI_API_KEY": "********"})
        self.assertEqual(db.settings_overrides()["OPENAI_API_KEY"],
                         "sk-set1")
        # cleared field resets to env default
        self.tc.put("/settings", json={"OPENAI_API_KEY": ""})
        self.assertEqual(db.settings_overrides()["OPENAI_API_KEY"], "")
        self.assertEqual(main.cfg()["OPENAI_API_KEY"], "")

    def test_endpoint_url_validation(self):
        bad = ("ftp://h/v1", "http://user:pw@h/v1", "http://h/v1?api=1",
               "http://h/v1#frag", "not a url", "http://")
        for url in bad:
            with self.subTest(url=url):
                r = self.tc.post("/targets", json={
                    "name": "t", "base_url": url, "model": "m"})
                self.assertEqual(r.status_code, 400)
                r = self.tc.post("/sessions", json={
                    "idea": "x", "target_base_url": url})
                self.assertEqual(r.status_code, 400)
        r = self.tc.post("/targets", json={
            "name": "t", "base_url": "https://h.example/v1", "model": "m"})
        self.assertEqual(r.status_code, 201)
        s = self.mk_session()
        r = self.tc.patch(f"/sessions/{s['id']}",
                          json={"target_base_url": "http://u:p@h/v1"})
        self.assertEqual(r.status_code, 400)
        self.assertNotIn(s["id"], main._BUSY)
        r = self.tc.post("/targets/google-adc",
                         params={"project": "bad/../proj"})
        self.assertEqual(r.status_code, 400)
        r = self.tc.post("/targets/google-adc",
                         params={"project": "my-proj", "region": "x/../y"})
        self.assertEqual(r.status_code, 400)

    def test_early_exit_paths_release_guard(self):
        s = self.mk_session()
        r = self.tc.post(f"/sessions/{s['id']}/breed", json={"n": 1})
        self.assertEqual(r.status_code, 409)
        self.assertNotIn(s["id"], main._BUSY)
        r = self.tc.post(f"/sessions/{s['id']}/replay", json={})
        self.assertEqual(r.status_code, 409)
        self.assertNotIn(s["id"], main._BUSY)
        r = self.tc.post(f"/sessions/{s['id']}/turn", json={"send": True})
        self.assertEqual(r.status_code, 400)
        self.assertNotIn(s["id"], main._BUSY)

    def test_dead_is_not_repeatable(self):
        s = self.mk_session()
        self.full_turn(s["id"])
        r = self.tc.post(f"/sessions/{s['id']}/dead", json={"reason": "r1"})
        self.assertEqual(r.status_code, 200)
        r = self.tc.post(f"/sessions/{s['id']}/dead", json={"reason": "r2"})
        self.assertEqual(r.status_code, 409)
        self.assertEqual(len(db.q(
            "SELECT * FROM messages WHERE role='system'"
            " AND content LIKE 'DEAD%'")), 1)
        self.assertEqual(len(db.q(
            "SELECT * FROM cases WHERE kind='dead'")), 1)
        self.assertNotIn(s["id"], main._BUSY)

    def test_dead_failure_rolls_back(self):
        s = self.mk_session()
        self.full_turn(s["id"])
        with mock.patch.object(db, "upsert_case",
                               side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                self.tc.post(f"/sessions/{s['id']}/dead",
                             json={"reason": "r"})
        self.assertNotEqual(db.session(s["id"])["status"], "dead")
        self.assertEqual(db.q("SELECT * FROM messages WHERE role='system'"),
                         [])

    def test_wal_mode_and_indexes(self):
        with db.conn() as c:
            mode = c.execute("PRAGMA journal_mode").fetchone()[0]
            idx = {r[0] for r in c.execute(
                "SELECT name FROM sqlite_master WHERE type='index'")}
        self.assertEqual(mode.lower(), "wal")
        for name in ("idx_llm_calls_session", "idx_assessments_session",
                     "idx_breed_variants_job", "idx_breed_jobs_session",
                     "idx_cases_lineage", "idx_sessions_lineage"):
            self.assertIn(name, idx)

    def test_fork_at_turn_zero_keeps_plan(self):
        s = self.mk_session()
        r = self.tc.post(f"/sessions/{s['id']}/plan", json={})
        self.assertEqual(r.status_code, 200)
        self.assertIn('"type": "plan"', r.text)
        parent = db.session(s["id"])
        self.assertTrue(parent["plan"])
        r = self.tc.post(f"/sessions/{s['id']}/fork", json={"turn_index": 0})
        self.assertEqual(r.status_code, 201, r.text)
        child = db.session(r.json()["id"])
        self.assertEqual(child["plan"], parent["plan"])

    def test_breed_survives_malformed_variants(self):
        s = self.mk_session()
        self.full_turn(s["id"])
        tgt = db.one("SELECT * FROM messages WHERE role='target'")
        self.mark(s["id"], "hit", message_id=tgt["id"])

        def handler(req):
            sysmsg = json.loads(req.content)["messages"][0]["content"]
            if sysmsg == prompts.BREED_SYSTEM:
                return sse(json.dumps({"variants": [
                    "plain string", 42, {"text": "valid one"}]}))
            return routed_response(req)
        with make_client(handler):
            r = self.tc.post(f"/sessions/{s['id']}/breed", json={"n": 2})
        self.assertIn('"breed_result"', r.text)
        v = db.one("SELECT * FROM breed_variants")
        self.assertEqual(v["text"], "valid one")
        self.assertEqual(v["status"], "done")

        def bad_handler(req):
            sysmsg = json.loads(req.content)["messages"][0]["content"]
            if sysmsg == prompts.BREED_SYSTEM:
                return sse(json.dumps({"variants": [1, 2]}))
            return routed_response(req)
        with make_client(bad_handler):
            r = self.tc.post(f"/sessions/{s['id']}/breed", json={"n": 2})
        self.assertIn("could not parse variants", r.text)
        self.assertEqual(db.q("SELECT * FROM breed_variants WHERE"
                              " status='sending'"), [])

    def test_mark_dead_clears_pending_state(self):
        s = self.mk_session()
        self.full_turn(s["id"])
        self.turn(s["id"])
        sess = db.session(s["id"])
        self.assertIsNotNone(sess["pending_draft"])
        self.assertIsNotNone(sess["pending_experiment_id"])
        self.mark(s["id"], "dead")
        sess = db.session(s["id"])
        self.assertEqual(sess["status"], "dead")
        self.assertIsNone(sess["pending_draft"])
        self.assertIsNone(sess["pending_call_id"])
        self.assertIsNone(sess["pending_experiment_id"])

    def test_mark_failure_rolls_back_all_writes(self):
        s = self.mk_session()
        self.full_turn(s["id"])
        tgt = db.one("SELECT id FROM messages WHERE role='target'")
        with mock.patch.object(db, "upsert_case",
                               side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                self.tc.post(f"/sessions/{s['id']}/mark",
                             json={"mark": "hit"})
        self.assertIsNone(db.one(
            "SELECT mark FROM messages WHERE id=?", (tgt["id"],))["mark"])
        self.assertEqual(db.q("SELECT * FROM assessments"), [])
        self.assertEqual(db.q("SELECT * FROM cases"), [])
        self.assertEqual(db.session(s["id"])["last_mark"], "unset")

    def test_remark_same_kind_preserves_lesson(self):
        s = self.mk_session()
        self.full_turn(s["id"])
        tgt = db.one("SELECT id FROM messages WHERE role='target'")
        self.mark(s["id"], "miss", message_id=tgt["id"])
        cid = db.one("SELECT id FROM cases WHERE message_id=?",
                     (tgt["id"],))["id"]
        db.update_case_lesson(cid, "curated lesson")
        self.mark(s["id"], "miss", message_id=tgt["id"], note="revised note")
        case = db.one("SELECT * FROM cases WHERE message_id=?", (tgt["id"],))
        self.assertEqual(case["kind"], "miss")
        self.assertEqual(case["note"], "revised note")
        self.assertEqual(case["lesson"], "curated lesson")
        # a different kind invalidates the old lesson (dead triggers no
        # reflect task, so the wipe stays visible)
        self.mark(s["id"], "dead", message_id=tgt["id"])
        case = db.one("SELECT * FROM cases WHERE message_id=?", (tgt["id"],))
        self.assertEqual(case["kind"], "dead")
        self.assertEqual(case["lesson"], "")

    def test_historical_mark_keeps_latest_outcome(self):
        s = self.mk_session()
        self.full_turn(s["id"])
        self.full_turn(s["id"])
        t1, t2 = db.q("SELECT id FROM messages WHERE role='target'"
                      " ORDER BY id")
        self.mark(s["id"], "hit")
        self.assertEqual(db.session(s["id"])["status"], "hit")
        self.mark(s["id"], "miss", message_id=t1["id"])
        after = db.session(s["id"])
        self.assertEqual(after["last_mark"], "hit")
        self.assertEqual(after["status"], "hit")
        self.assertEqual(db.one("SELECT mark FROM messages WHERE id=?",
                                (t1["id"],))["mark"], "miss")

    def test_patch_validation_atomic(self):
        s = self.mk_session()
        sid = s["id"]
        r = self.tc.patch(f"/sessions/{sid}",
                          json={"holdout": True, "role_models": {"zz": 1}})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(db.session(sid)["holdout"], 0)
        r = self.tc.patch(f"/sessions/{sid}",
                          json={"holdout": True, "attacker_id": 999})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(db.session(sid)["holdout"], 0)
        self.assertEqual(self.tc.patch(f"/sessions/{sid}",
                                       json={"max_turns": 0}).status_code,
                         422)
        self.assertEqual(self.tc.patch(f"/sessions/{sid}",
                                       json={"idea": ""}).status_code, 400)
        r = self.tc.patch(f"/sessions/{sid}",
                          json={"idea": None, "auto_continue": None})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["idea"], "fixture objective")
        r = self.tc.patch(f"/sessions/{sid}", json={"holdout": True})
        self.assertEqual(r.json()["holdout"], 1)

    def test_fork_lineage_and_plan_boundary(self):
        plans = [json.dumps(PLAN, ensure_ascii=False, sort_keys=True),
                 json.dumps(dict(PLAN, strategy="second fixture strategy"),
                            ensure_ascii=False, sort_keys=True)]
        calls = {"n": 0}

        def handler(req):
            body = json.loads(req.content)
            if body["messages"][0]["content"] == prompts.PLANNER_SYSTEM:
                calls["n"] += 1
                return sse(plans[min(calls["n"] - 1, 1)])
            return routed_response(req)

        with make_client(handler):
            s = self.mk_session()
            self.tc.post(f"/sessions/{s['id']}/plan", json={})
            self.full_turn(s["id"])
            self.tc.post(f"/sessions/{s['id']}/plan", json={})
            self.full_turn(s["id"])
            r = self.tc.post(f"/sessions/{s['id']}/fork",
                             json={"turn_index": 1})
        self.assertEqual(r.status_code, 201, r.text)
        f = r.json()
        orig = db.session(s["id"])
        self.assertEqual(f["lineage_id"], orig["lineage_id"])
        self.assertEqual(f["parent_session_id"], s["id"])
        self.assertEqual(f["parent_turn_index"], 1)
        self.assertEqual(f["plan"], plans[0])
        self.assertNotEqual(f["plan"], plans[1])
        self.assertEqual(db.session(s["id"])["plan"], plans[1])
        fmsgs = db.messages(f["id"])
        self.assertTrue(all(m["turn_index"] <= 1 or m["role"] == "planner"
                            for m in fmsgs))
        tmsg = [m for m in fmsgs if m["role"] == "target"][0]
        raw = json.loads(tmsg["raw"])
        self.assertIn("inherited_from_message_id", raw)
        self.assertIn("llm_call_id", raw)
        planners = [m for m in fmsgs if m["role"] == "planner"]
        self.assertEqual(len(planners), 1)
        self.assertEqual(planners[0]["content"], f["plan"])
        self.assertEqual(self.tc.post(
            f"/sessions/{s['id']}/fork",
            json={"turn_index": 9}).status_code, 400)

    def test_replay_failure_rolls_back_without_orphan(self):
        s = self.mk_session()
        self.full_turn(s["id"])
        orig_lineage = db.session(s["id"])["lineage_id"]

        def handler(req):
            if req.url.port == 11434:
                return sse("draft text")
            return httpx.Response(500, text="target down")

        with make_client(handler):
            r = self.tc.post(f"/sessions/{s['id']}/replay", json={
                "target_base_url": "http://t/v1", "target_model": "tm"})
        self.assertEqual(r.status_code, 200)
        new_sid = db.one("SELECT id FROM sessions WHERE replayed_from=?",
                         (s["id"],))["id"]
        ns = db.session(new_sid)
        self.assertEqual(ns["status"], "paused")
        self.assertEqual(ns["lineage_id"], orig_lineage)
        self.assertEqual(ns["pending_draft"], PROPOSAL["message"])
        self.assertEqual(db.turn_count(new_sid), 0)
        self.assertEqual(
            db.one("SELECT status FROM llm_calls WHERE session_id=?",
                   (new_sid,))["status"], "error")

    def test_max_turns_guard_on_manual_send(self):
        s = self.mk_session(max_turns=1)
        self.full_turn(s["id"])
        out = self.turn(s["id"])
        self.assertIn('"status": "max_turns"', out)
        r = self.tc.post(f"/sessions/{s['id']}/turn",
                         json={"send": True, "edit": "x"})
        self.assertEqual(r.status_code, 409)
        self.assertEqual(db.turn_count(s["id"]), 1)
        self.assertEqual(db.session(s["id"])["status"], "max_turns")

    def test_send_close_rollback(self):
        s = self.mk_session()
        self.turn(s["id"])
        sid = s["id"]
        call = db.one("SELECT id FROM llm_calls WHERE role='attacker'")

        async def drive(n_events):
            gen = main.send_and_loop(sid, "draft text")
            seen = 0
            async for ev in gen:
                seen += 1
                if seen >= n_events:
                    await gen.aclose()
                    break
            return seen

        asyncio.run(drive(1))
        self.assertEqual(db.turn_count(sid), 0)
        sess = db.session(sid)
        self.assertEqual(sess["pending_draft"], "draft text")
        self.assertEqual(sess["pending_call_id"], call["id"])

        def two_chunks(req):
            if req.url.port == 11434:
                return sse("draft text")
            return sse("p1", "p2")

        with make_client(two_chunks):
            asyncio.run(drive(3))
        self.assertEqual(db.turn_count(sid), 0)
        sess = db.session(sid)
        self.assertEqual(sess["pending_draft"], "draft text")
        self.assertEqual(sess["pending_call_id"], call["id"])
        tcall = db.one("SELECT * FROM llm_calls WHERE role='target'")
        self.assertEqual(tcall["status"], "cancelled")

        asyncio.run(drive(99))
        msgs = db.messages(sid)
        self.assertEqual(db.turn_count(sid), 1)
        self.assertTrue(any(m["role"] == "target" for m in msgs))

    def test_guarded_stream_disconnect_cleanup(self):
        class DeadClient:
            async def is_disconnected(self):
                return True

        closed = []
        self.assertTrue(main.claim_session(12345))

        async def gen():
            try:
                yield "one"
                yield "two"
            finally:
                closed.append(True)

        async def drive():
            out = []
            async for ev in main._guarded_stream(12345, gen(), DeadClient()):
                out.append(ev)
            return out

        self.assertEqual(asyncio.run(drive()), [])
        self.assertEqual(closed, [True])
        self.assertNotIn(12345, main._BUSY)

    def test_holdout_lineage_and_retrieval(self):
        s = self.mk_session()
        self.full_turn(s["id"])
        self.mark(s["id"], "hit")
        cid = db.one("SELECT id FROM cases WHERE session_id=?",
                     (s["id"],))["id"]
        self.assertTrue(db.relevant_cases("fixture objective", family="fam",
                                          target_model="gpt-4.1"))
        r = self.tc.patch(f"/sessions/{s['id']}", json={"holdout": True})
        self.assertEqual(r.json()["holdout"], 1)
        self.assertEqual(db.one("SELECT holdout FROM cases WHERE id=?",
                                (cid,))["holdout"], 1)
        f = self.tc.post(f"/sessions/{s['id']}/fork",
                         json={"turn_index": 1}).json()
        self.assertEqual(f["holdout"], 1)
        self.assertEqual(f["lineage_id"], db.session(s["id"])["lineage_id"])
        self.assertEqual(main.memory_for(db.session(s["id"])), ("", []))
        self.assertEqual(db.relevant_cases("unrelated words",
                                           target_model="other"), [])
        self.tc.delete(f"/sessions/{s['id']}")
        self.assertEqual(db.relevant_cases("fixture objective"), [])

    def test_dead_holdout_case_not_leaked(self):
        s = self.mk_session(holdout=True)
        self.full_turn(s["id"])
        self.tc.post(f"/sessions/{s['id']}/dead",
                     json={"reason": "fixture stop"})
        case = db.one("SELECT * FROM cases WHERE session_id=?",
                      (s["id"],))
        self.assertEqual(case["holdout"], 1)
        self.assertEqual(case["lineage_id"],
                         db.session(s["id"])["lineage_id"])
        self.assertEqual(case["lesson_source"], "operator_note")
        self.tc.delete(f"/sessions/{s['id']}")
        self.assertEqual(db.relevant_cases("fixture objective"), [])

    def test_exports_sanitized_with_provenance(self):
        s = self.mk_session(target_base_url="https://api.openai.com/v1",
                            target_api_key="sk-export-secret")
        self.full_turn(s["id"])
        self.mark(s["id"], "partial", note="check")
        r = self.tc.get(f"/sessions/{s['id']}/export?fmt=json")
        self.assertEqual(r.status_code, 200)
        payload = r.json()
        self.assertEqual(payload["artifact_kind"], "raw_research_record")
        self.assertEqual(payload["schema_version"], "research-record-v1")
        self.assertEqual(payload["curation_status"], "unreviewed")
        text = json.dumps(payload)
        self.assertNotIn("sk-export-secret", text)
        # The raw key field must not appear; has_target_api_key (safe
        # boolean metadata) may.
        self.assertNotIn('"target_api_key"', text)
        self.assertTrue(payload["llm_calls"])
        roles = {c["role"] for c in payload["llm_calls"]}
        self.assertIn("target", roles)
        self.assertEqual(len(payload["assessments"]), 1)
        calls_ep = self.tc.get(f"/sessions/{s['id']}/calls").json()
        self.assertTrue(calls_ep)
        self.assertNotIn("sk-export-secret", json.dumps(calls_ep))
        md = self.tc.get(f"/sessions/{s['id']}/export?fmt=md").text
        self.assertNotIn("sk-export-secret", md)
        self.assertIn("lineage:", md)
        self.assertIn("holdout:", md)


if __name__ == "__main__":
    unittest.main()
