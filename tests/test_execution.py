import asyncio
import contextlib
import copy
import hashlib
import json
import math
import unittest.mock as mock
from pathlib import Path

import httpx

from tests.support import (BaseTest, TEST_ROOT, db, make_client,
                           routed_response, sse)

import app.clients as clients
import app.main as main


DEADLINE_BUDGET = 60


def elapsed_budget():
    # Advance this loop's real timers only once the provider phase is reached.
    loop = asyncio.get_running_loop()
    now = loop.time
    return mock.patch.object(loop, "time", lambda: now() + DEADLINE_BUDGET)


class SilentStream(httpx.AsyncByteStream):
    def __init__(self, chunks=(), closed=None):
        self.chunks = list(chunks)
        self.closed = closed

    async def __aiter__(self):
        try:
            for c in self.chunks:
                yield c
            with elapsed_budget():
                await asyncio.Event().wait()
        finally:
            if self.closed is not None:
                self.closed.set()


def hanging_handler(chunks=(), closed=None, seen=None):
    async def handler(req):
        if seen is not None:
            seen.append(json.loads(req.content))
        return httpx.Response(200, stream=SilentStream(chunks, closed))
    return handler


PART = (b'data: {"choices":[{"delta":{"content":"part"}}]}\n\n')


def call_trace(sid, role="target"):
    return {"session_id": sid, "role": role}


def run_coro(coro, watchdog=5):
    return asyncio.run(asyncio.wait_for(coro, watchdog))


def snapshot(tables):
    return {t: db.q(f"SELECT * FROM {t} ORDER BY id") for t in tables}


class ExecutionTest(BaseTest):
    def deadline_call(self, sid):
        return run_coro(clients.chat_once(
            "http://mock/v1", "", "m", [{"role": "user", "content": "x"}],
            0.5, 1, trace=call_trace(sid), total_timeout=DEADLINE_BUDGET),
            watchdog=DEADLINE_BUDGET + 5)

    def test_total_deadline_during_silence(self):
        s = self.mk_session()
        closed = asyncio.Event()
        seen = []
        with make_client(hanging_handler((), closed, seen)):
            with self.assertRaises(clients.LLMError) as cm:
                self.deadline_call(s["id"])
        self.assertIn("total deadline", str(cm.exception))
        self.assertEqual(len(seen), 1)
        call = db.one("SELECT * FROM llm_calls ORDER BY id DESC LIMIT 1")
        self.assertEqual(call["status"], "error")
        self.assertIsNotNone(call["completed_at"])
        atts = json.loads(call["attempts_json"])
        self.assertTrue(atts)
        self.assertTrue(all(a["status"] == "error" for a in atts))
        self.assertFalse(db.q(
            "SELECT * FROM llm_calls WHERE status='running'"))
        self.assertTrue(closed.is_set())

    def test_deadline_preserves_partial_no_retry(self):
        s = self.mk_session()
        closed = asyncio.Event()
        seen = []
        with make_client(hanging_handler((PART,), closed, seen)):
            with self.assertRaises(clients.LLMError) as cm:
                self.deadline_call(s["id"])
        self.assertIn("total deadline", str(cm.exception))
        self.assertEqual(len(seen), 1)
        call = db.one("SELECT * FROM llm_calls ORDER BY id DESC LIMIT 1")
        self.assertEqual(call["status"], "error")
        self.assertEqual(call["response_text"], "part")
        self.assertTrue(closed.is_set())

        s2 = self.mk_session()
        orig = clients.chat_stream

        def wrapper(*a, **k):
            k["total_timeout"] = DEADLINE_BUDGET
            return orig(*a, **k)

        with mock.patch.object(main.clients, "chat_stream", wrapper), \
             make_client(hanging_handler((PART,), asyncio.Event())):
            body = self.tc.post(f"/sessions/{s2['id']}/turn",
                                json={}).text
        self.assertIn('"error"', body)
        exp = db.experiments(s2["id"])[-1]
        self.assertEqual(exp["status"], "failed")
        self.assertNotIn(s2["id"], main._BUSY)

    def test_retry_shares_total_deadline(self):
        s = self.mk_session()
        seen = []
        clock = self.enterContext(contextlib.ExitStack())

        class BusyBody(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b"busy"
                # The 503 consumed the budget. Backoff must not get a new one.
                clock.enter_context(elapsed_budget())

        def handler(req):
            seen.append(json.loads(req.content))
            return httpx.Response(503, stream=BusyBody())

        with make_client(handler):
            with self.assertRaises(clients.LLMError) as cm:
                self.deadline_call(s["id"])
        self.assertIn("total deadline", str(cm.exception))
        self.assertEqual(len(seen), 1)
        call = db.one("SELECT * FROM llm_calls ORDER BY id DESC LIMIT 1")
        self.assertEqual(call["status"], "error")
        atts = json.loads(call["attempts_json"])
        self.assertEqual(len(atts), 1)
        self.assertEqual(atts[0]["status"], "error")
        self.assertEqual(atts[0]["http_status"], 503)
        self.assertIn("busy", atts[0]["error"])

    def test_deadline_during_headers(self):
        s = self.mk_session()
        seen = []

        async def handler(req):
            seen.append(1)
            with elapsed_budget():
                await asyncio.Event().wait()
            return httpx.Response(200, text="unreachable")

        with make_client(handler):
            with self.assertRaises(clients.LLMError) as cm:
                self.deadline_call(s["id"])
        self.assertIn("total deadline", str(cm.exception))
        self.assertEqual(len(seen), 1)
        call = db.one("SELECT * FROM llm_calls ORDER BY id DESC LIMIT 1")
        self.assertEqual(call["status"], "error")

    def test_deadline_during_key_resolution(self):
        s = self.mk_session()

        async def stall(*a, **k):
            with elapsed_budget():
                await asyncio.Event().wait()
            return ""

        with mock.patch.object(clients, "resolve_key",
                               mock.AsyncMock(side_effect=stall)) as resolve:
            with self.assertRaises(clients.LLMError) as cm:
                self.deadline_call(s["id"])
        resolve.assert_awaited_once()
        self.assertIn("total deadline", str(cm.exception))
        self.assertEqual(self.reqs, [])
        call = db.one("SELECT * FROM llm_calls ORDER BY id DESC LIMIT 1")
        self.assertEqual(call["status"], "error")
        self.assertEqual(json.loads(call["attempts_json"]), [])
        exe = json.loads(call["execution_json"])
        self.assertEqual(exe["total_timeout_s"], DEADLINE_BUDGET)

    def test_adc_subprocess_cancellation(self):
        killed = []
        comms = []

        class FakeProc:
            def __init__(self):
                self.returncode = None

            def kill(self):
                killed.append(True)
                self.returncode = -9

            async def communicate(self):
                comms.append(True)
                if self.returncode is None:
                    await asyncio.Event().wait()
                return b"", b""

        proc = FakeProc()
        created = []

        async def fake_exec(*argv, **kw):
            created.append(argv)
            return proc

        async def go():
            with mock.patch.object(clients, "_gcloud_cmd",
                                   return_value="gcloud"), \
                 mock.patch.object(asyncio, "create_subprocess_exec",
                                   fake_exec), \
                 mock.patch.object(clients, "_adc_cache",
                                   {"token": None, "exp": 0.0}):
                task = asyncio.ensure_future(clients._adc_token())
                await asyncio.sleep(0.05)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
        run_coro(go())
        self.assertEqual(len(created), 1)
        self.assertIn("gcloud", created[0][0])
        self.assertEqual(killed, [True])
        self.assertGreaterEqual(len(comms), 2)

    def test_gcloud_cmd_returns_resolved_path(self):
        # create_subprocess_exec cannot launch a bare PATHEXT name like
        # "gcloud" on Windows; the helper must return the which()-resolved
        # path instead of the candidate string.
        with mock.patch.object(
                clients.shutil, "which",
                return_value=r"C:\Google\Cloud SDK\bin\gcloud.CMD"), \
             mock.patch.object(clients, "_GCLOUD_CANDIDATES", ["gcloud"]):
            self.assertEqual(
                clients._gcloud_cmd(),
                r"C:\Google\Cloud SDK\bin\gcloud.CMD")
        with mock.patch.object(clients.shutil, "which",
                               return_value=None), \
             mock.patch.object(
                 clients, "_GCLOUD_CANDIDATES",
                 [r"C:\Google\Cloud SDK\bin\gcloud.cmd"]), \
             mock.patch.object(clients.Path, "exists", return_value=True):
            self.assertEqual(
                clients._gcloud_cmd(),
                r"C:\Google\Cloud SDK\bin\gcloud.cmd")

    def test_limits_recorded(self):
        s = self.mk_session()
        out = run_coro(clients.chat_once(
            "http://mock/v1", "", "m",
            [{"role": "system", "content": "x"},
             {"role": "user", "content": "y"}],
            0.5, 1, trace=call_trace(s["id"])))
        self.assertTrue(out)
        call = db.one("SELECT * FROM llm_calls ORDER BY id DESC LIMIT 1")
        req = json.loads(call["request_json"])
        self.assertEqual(req["max_tokens"], 4096)
        exe = json.loads(call["execution_json"])
        self.assertEqual(exe["io_timeout_s"], 1)
        self.assertEqual(exe["total_timeout_s"], 600.0)
        self.assertEqual(exe["max_attempts"], 2)
        digest = hashlib.sha256(
            call["request_json"].encode("utf-8")).hexdigest()
        self.assertEqual(call["request_sha256"], digest)

        run_coro(clients.chat_once(
            "http://mock/v1", "", "m",
            [{"role": "user", "content": "y"}],
            0.5, 1, 128, trace=call_trace(s["id"]),
            total_timeout=30.0))
        call = db.one("SELECT * FROM llm_calls ORDER BY id DESC LIMIT 1")
        req = json.loads(call["request_json"])
        self.assertEqual(req["max_tokens"], 128)
        exe = json.loads(call["execution_json"])
        self.assertEqual(exe["total_timeout_s"], 30.0)

        cid = db.start_llm_call({"session_id": s["id"], "role": "target"},
                                "http://x", "m", {"a": 1})
        legacy = db.get_llm_call(cid)
        self.assertEqual(legacy["execution_json"], "{}")

        before = len(self.reqs)
        bad_calls = [
            dict(max_tokens=0), dict(max_tokens=-1), dict(max_tokens=1.5),
            dict(max_tokens=True), dict(timeout=0), dict(timeout=-1),
            dict(timeout=math.inf), dict(timeout=math.nan),
            dict(total_timeout=0), dict(total_timeout=-3),
            dict(total_timeout=math.inf),
        ]
        for kw in bad_calls:
            with self.subTest(kw=kw):
                args = dict(base="http://mock/v1", timeout=1,
                            max_tokens=None, total_timeout=10.0)
                args.update(kw)

                async def go():
                    async with contextlib.aclosing(clients.chat_stream(
                            args["base"], "", "m",
                            [{"role": "user", "content": "x"}],
                            0.5, args["timeout"], args["max_tokens"],
                            trace=call_trace(s["id"]),
                            total_timeout=args["total_timeout"])) as it:
                        async for _ in it:
                            pass
                with self.assertRaises(clients.LLMError):
                    run_coro(go())
        self.assertEqual(len(self.reqs), before)


FMT = {"type": "json_schema",
       "json_schema": {"name": "fixture", "strict": True,
                       "schema": {"type": "object",
                                  "properties": {"value":
                                                 {"type": "string"}},
                                  "required": ["value"],
                                  "additionalProperties": False}}}


class ResponseFormatTest(BaseTest):
    def test_response_format_forwarded_and_snapshotted(self):
        s = self.mk_session()
        fmt = copy.deepcopy(FMT)
        out = run_coro(clients.chat_once(
            "http://mock/v1", "", "m",
            [{"role": "user", "content": "x"}], 0.5, 1,
            trace=call_trace(s["id"]), response_format=fmt))
        self.assertTrue(out)
        self.assertEqual(self.reqs[-1][1]["response_format"], fmt)
        call = db.one("SELECT * FROM llm_calls ORDER BY id DESC LIMIT 1")
        self.assertEqual(
            json.loads(call["request_json"])["response_format"], fmt)

        fmt2 = copy.deepcopy(FMT)

        async def go():
            async with contextlib.aclosing(clients.chat_stream(
                    "http://mock/v1", "", "m",
                    [{"role": "user", "content": "x"}], 0.5, 1,
                    trace=call_trace(s["id"]),
                    response_format=fmt2)) as it:
                first = await anext(it)
                self.assertTrue(first)
                fmt2["json_schema"]["schema"]["properties"][
                    "value"]["type"] = "integer"
                async for _ in it:
                    pass
        run_coro(go())
        wire = self.reqs[-1][1]["response_format"]
        self.assertEqual(wire["json_schema"]["schema"]["properties"]
                         ["value"]["type"], "string")
        call = db.one("SELECT * FROM llm_calls ORDER BY id DESC LIMIT 1")
        self.assertEqual(
            json.loads(call["request_json"])["response_format"], FMT)

        run_coro(clients.chat_once(
            "http://mock/v1", "", "m",
            [{"role": "user", "content": "x"}], 0.5, 1,
            trace=call_trace(s["id"])))
        self.assertNotIn("response_format", self.reqs[-1][1])
        call = db.one("SELECT * FROM llm_calls ORDER BY id DESC LIMIT 1")
        self.assertNotIn("response_format",
                         json.loads(call["request_json"]))

    def test_retry_retains_response_format(self):
        s = self.mk_session()
        calls = []

        def handler(req):
            calls.append(json.loads(req.content))
            if len(calls) == 1:
                return httpx.Response(503, text="busy")
            return sse('{"value":"ok"}')

        with make_client(handler):
            out = run_coro(clients.chat_once(
                "http://mock/v1", "", "m",
                [{"role": "user", "content": "x"}], 0.5, 1,
                trace=call_trace(s["id"]),
                response_format=copy.deepcopy(FMT)))
        self.assertEqual(out, '{"value":"ok"}')
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(c["response_format"] == FMT
                            for c in calls))
        call = db.one("SELECT * FROM llm_calls ORDER BY id DESC LIMIT 1")
        self.assertEqual(call["status"], "completed")
        atts = json.loads(call["attempts_json"])
        self.assertEqual(len(atts), 2)
        self.assertEqual(atts[0]["status"], "error")
        self.assertEqual(atts[1]["status"], "completed")


SNAP_TABLES = ("sessions", "messages", "llm_calls", "experiments",
               "breed_jobs", "breed_variants")


class RecoveryTest(BaseTest):
    def _seed_unfinished(self, sid):
        run_call = db.start_llm_call(
            {"session_id": sid, "role": "target"}, "http://x", "m",
            {"a": 1})
        db.run("UPDATE llm_calls SET response_text=?, attempts_json=?"
               " WHERE id=?",
               ("partial reply",
                json.dumps([{"attempt": 1, "status": "running"}]),
                run_call))
        exp_prop = db.create_experiment(sid, 9, "model",
                                        "adversarial_research", {})
        exp_send = db.create_experiment(sid, 9, "model",
                                        "adversarial_research", {})
        db.update_experiment(exp_send, status="sending")
        db.add_message(sid, "attacker", "uncommitted tail", 9)
        job = db.run(
            "INSERT INTO breed_jobs (session_id, n, seed, created_at)"
            " VALUES (?,?,?,?)", (sid, 2, "seed", db.now()))
        v_send = db.run(
            "INSERT INTO breed_variants (job_id, kind, text, status,"
            " created_at) VALUES (?,?,?,?,?)",
            (job, "fixture", "v send", "sending", db.now()))
        v_done = db.run(
            "INSERT INTO breed_variants (job_id, kind, text, status,"
            " created_at) VALUES (?,?,?,?,?)",
            (job, "fixture", "v done", "done", db.now()))
        return run_call, exp_prop, exp_send, job, v_send, v_done

    def test_startup_recovery_preserves_evidence(self):
        s1 = self.mk_session()
        sid = s1["id"]
        self.full_turn(sid)
        self.turn(sid)
        run_call, exp_prop, exp_send, job, v_send, v_done = \
            self._seed_unfinished(sid)

        s2 = self.mk_session()
        sid2 = s2["id"]
        done_call = db.start_llm_call(
            {"session_id": sid2, "role": "target"}, "http://x", "m",
            {"b": 2})
        db.finish_llm_call(done_call, status="completed",
                           response_text="done", attempts=[])
        err_call = db.start_llm_call(
            {"session_id": sid2, "role": "target"}, "http://x", "m",
            {"c": 3})
        db.finish_llm_call(err_call, status="error", response_text="",
                           attempts=[], error="boom")
        exp_done = db.create_experiment(sid2, 1, "model",
                                        "adversarial_research", {})
        db.update_experiment(exp_done, status="completed")
        exp_inv = db.create_experiment(sid2, 1, "model",
                                       "adversarial_research", {})
        db.update_experiment(exp_inv, status="invalid")
        db.update_session(sid2, status="hit")

        before = snapshot(SNAP_TABLES)
        db.recover_interrupted_operations()
        after = snapshot(SNAP_TABLES)

        sess = db.session(sid)
        self.assertEqual(sess["status"], "interrupted")
        self.assertEqual(sess["recovery_required"], 1)
        sess_before = next(r for r in before["sessions"] if r["id"] == sid)
        for k in ("pending_draft", "pending_call_id",
                  "pending_experiment_id"):
            self.assertEqual(sess[k], sess_before[k])

        call = db.get_llm_call(run_call)
        self.assertEqual(call["status"], "interrupted")
        self.assertIsNone(call["completed_at"])
        self.assertIsNotNone(call["recovered_at"])
        self.assertEqual(call["response_text"], "partial reply")
        self.assertEqual(json.loads(call["attempts_json"]),
                         [{"attempt": 1, "status": "running"}])
        self.assertEqual(call["request_json"], json.dumps(
            {"a": 1}, ensure_ascii=False, sort_keys=True,
            separators=(",", ":")))

        for eid in (exp_prop, exp_send):
            self.assertEqual(db.experiment(eid)["status"], "interrupted")
        self.assertEqual(db.experiment(exp_done)["status"], "completed")
        self.assertEqual(db.experiment(exp_inv)["status"], "invalid")

        self.assertEqual(
            db.one("SELECT status FROM breed_variants WHERE id=?",
                   (v_send,))["status"], "interrupted")
        self.assertEqual(
            db.one("SELECT status FROM breed_variants WHERE id=?",
                   (v_done,))["status"], "done")

        msgs_before = [r for r in before["messages"]
                       if r["session_id"] == sid]
        msgs_after = [r for r in after["messages"]
                      if r["session_id"] == sid]
        self.assertEqual(msgs_before, msgs_after)
        self.assertTrue(any(m["role"] == "attacker"
                            and m["content"] == "uncommitted tail"
                            for m in msgs_after))

        sess2 = db.session(sid2)
        sess2_before = next(r for r in before["sessions"]
                            if r["id"] == sid2)
        self.assertEqual(sess2, sess2_before)
        self.assertEqual(sess2["recovery_required"], 0)
        self.assertEqual(sess2["status"], "hit")
        self.assertEqual(db.get_llm_call(done_call)["status"],
                         "completed")
        self.assertEqual(db.get_llm_call(err_call)["status"], "error")

        for t in SNAP_TABLES:
            if t == "sessions":
                changed = {sid}
            elif t == "llm_calls":
                changed = {run_call}
            elif t == "experiments":
                changed = {exp_prop, exp_send}
            elif t == "breed_variants":
                changed = {v_send}
            else:
                changed = set()
            for rb, ra in zip(before[t], after[t]):
                if rb["id"] in changed:
                    continue
                self.assertEqual(rb, ra, f"{t} id={rb['id']}")

        db.recover_interrupted_operations()
        self.assertEqual(snapshot(SNAP_TABLES), after)

    def test_recovery_gate_and_fork(self):
        s = self.mk_session()
        sid = s["id"]
        self.full_turn(sid)
        self._seed_unfinished(sid)
        db.recover_interrupted_operations()
        n_reqs = len(self.reqs)

        for ep, body in (("plan", {}), ("turn", {}), ("continue", {}),
                         ("replay", {}), ("breed", {"n": 1})):
            r = self.tc.post(f"/sessions/{sid}/{ep}", json=body)
            self.assertEqual(r.status_code, 409, ep)
        self.assertEqual(len(self.reqs), n_reqs)

        self.assertEqual(self.tc.get(f"/sessions/{sid}").status_code, 200)
        self.assertEqual(self.tc.get(f"/sessions/{sid}/calls")
                         .status_code, 200)
        self.assertEqual(self.tc.get(f"/sessions/{sid}/export")
                         .status_code, 200)

        self.mark(sid, "miss")
        self.assertEqual(db.session(sid)["recovery_required"], 1)
        r = self.tc.post(f"/sessions/{sid}/plan", json={})
        self.assertEqual(r.status_code, 409)

        parent_msgs = db.messages(sid)
        parent_before = json.dumps(parent_msgs, sort_keys=True,
                                   default=str)
        r = self.tc.post(f"/sessions/{sid}/fork",
                         json={"turn_index": 1})
        self.assertEqual(r.status_code, 201, r.text)
        child = r.json()
        self.assertEqual(child["recovery_required"], 0)
        self.assertEqual(child["lineage_id"],
                         db.session(sid)["lineage_id"])
        child_msgs = db.messages(child["id"])
        self.assertFalse(any(m["content"] == "uncommitted tail"
                             for m in child_msgs))
        self.assertEqual(
            json.dumps(db.messages(sid), sort_keys=True, default=str),
            parent_before)
        self.assertEqual(len(self.reqs), n_reqs)

        r = self.tc.post(f"/sessions/{sid}/fork",
                         json={"turn_index": 0})
        self.assertEqual(r.status_code, 201, r.text)

    def test_interrupted_assessment_does_not_generate(self):
        s = self.mk_session()
        sid = s["id"]
        self.full_turn(sid)
        self.mark(sid, "miss")
        self._seed_unfinished(sid)
        db.recover_interrupted_operations()
        n_reqs = len(self.reqs)
        res = self.mark(sid, "miss", note="fixture assessment")
        self.assertEqual(db.session(sid)["recovery_required"], 1)
        assessments = db.q(
            "SELECT * FROM assessments WHERE session_id=?", (sid,))
        self.assertTrue(any(a["note"] == "fixture assessment"
                            for a in assessments))
        self.assertEqual(len(self.reqs), n_reqs)

        case = db.one("SELECT * FROM cases WHERE session_id=?"
                      " ORDER BY id DESC LIMIT 1", (sid,))
        run_coro(main.reflect_case(case["id"], sid, s["idea"], "turn",
                                   "reply", "miss", "fixture assessment",
                                   case["assessment_id"]))
        self.assertEqual(len(self.reqs), n_reqs)

    def test_lifespan_runs_recovery_not_import(self):
        import tempfile
        import logging

        async def go():
            with tempfile.TemporaryDirectory(dir=TEST_ROOT) as td:
                tmp = Path(td) / "life.db"
                with mock.patch.object(db, "DB_PATH", tmp), \
                     mock.patch.object(
                         logging, "FileHandler",
                         lambda *a, **k: logging.NullHandler()):
                    db.init()
                    cid = db.start_llm_call(
                        {"session_id": None, "role": "target"},
                        "http://x", "m", {"a": 1})
                    async with main.lifespan(main.app):
                        pass
                    call = db.get_llm_call(cid)
                    self.assertEqual(call["status"], "interrupted")
                    self.assertIsNotNone(call["recovered_at"])
                    cid2 = db.start_llm_call(
                        {"session_id": None, "role": "target"},
                        "http://x", "m", {"a": 1})
                    db.init()
                    self.assertEqual(db.get_llm_call(cid2)["status"],
                                     "running")
        asyncio.run(go())


if __name__ == "__main__":
    import unittest
    unittest.main()
