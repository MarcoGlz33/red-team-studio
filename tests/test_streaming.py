import asyncio
import json
import socket
import threading
import time
import unittest.mock as mock

import httpx
import uvicorn

from tests.support import (BaseTest, db, make_client, prompts,
                           routed_response, sse)

import app.main as main

SCOPE_23 = {"type": "http", "asgi": {"spec_version": "2.3"}}
SCOPE_24 = {"type": "http", "asgi": {"spec_version": "2.4"}}


class HangingStream(httpx.AsyncByteStream):
    def __init__(self, closed=None):
        self.closed = closed

    async def __aiter__(self):
        try:
            yield (b'data: {"choices":[{"delta":{"content":"part"}}]}'
                   b'\n\n')
            await asyncio.Event().wait()
        finally:
            if self.closed is not None:
                self.closed.set()


def hanging_handler(closed=None):
    def handler(req):
        return httpx.Response(200, stream=HangingStream(closed))
    return handler


class CountedGen:
    def __init__(self, gen):
        self.gen = gen
        self.n = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        self.n += 1
        return await self.gen.__anext__()

    async def aclose(self):
        return await self.gen.aclose()


def is_runtime(err):
    if isinstance(err, RuntimeError):
        return True
    if isinstance(err, BaseExceptionGroup):
        return any(is_runtime(e) for e in err.exceptions)
    return False


class StreamingTest(BaseTest):
    def test_silent_disconnect(self):
        sid = -9101
        closed = []

        class Req:
            async def is_disconnected(self):
                return True

        async def gen():
            try:
                await asyncio.Event().wait()
                yield "unreachable"
            finally:
                await asyncio.sleep(0)
                closed.append(True)

        async def collect():
            return [x async for x in
                    main._guarded_stream(sid, gen(), Req())]

        async def go():
            self.assertTrue(main.claim_session(sid))
            try:
                with mock.patch.object(main, "DISCONNECT_POLL_S", 0.01), \
                     mock.patch.object(main, "HEARTBEAT_S", 0.01):
                    events = await asyncio.wait_for(collect(), 2)
                self.assertEqual(events, [])
                self.assertEqual(closed, [True])
                self.assertNotIn(sid, main._BUSY)
            finally:
                main.release_session(sid)
        asyncio.run(go())

    def test_cleanup_cancellation_releases_guard(self):
        sid = -9102

        async def gen():
            try:
                yield "first"
            finally:
                raise asyncio.CancelledError("synthetic cleanup")

        async def go():
            self.assertTrue(main.claim_session(sid))
            try:
                stream = main._guarded_stream(sid, gen())
                self.assertEqual(await anext(stream), "first")
                try:
                    await stream.aclose()
                except asyncio.CancelledError:
                    pass
                self.assertNotIn(sid, main._BUSY)
            finally:
                main.release_session(sid)
        asyncio.run(asyncio.wait_for(go(), 2))

    def _asgi_case(self, version, mode):
        sid = -9200 - abs(hash((version, mode))) % 500
        waiting = asyncio.Event()
        closed = []

        async def gen():
            try:
                yield "first"
                waiting.set()
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)
                closed.append(True)

        async def receive():
            if mode == "disconnect":
                await waiting.wait()
                return {"type": "http.disconnect"}
            await asyncio.Event().wait()

        async def send(msg):
            if mode == "start" and msg["type"] == "http.response.start":
                raise OSError("synthetic broken socket")
            if mode == "body" and msg["type"] == "http.response.body":
                raise OSError("synthetic broken socket")

        async def go():
            self.assertTrue(main.claim_session(sid))
            before = set(asyncio.all_tasks())
            try:
                resp = main.SessionStreamingResponse(sid, gen())
                scope = {"type": "http",
                         "asgi": {"spec_version": version}}
                await asyncio.wait_for(resp(scope, receive, send), 2)
                self.assertNotIn(sid, main._BUSY)
                if mode != "start":
                    self.assertEqual(closed, [True])
                leftover = [t for t in asyncio.all_tasks() - before
                            if not t.done()]
                self.assertEqual(leftover, [])
            finally:
                main.release_session(sid)
        asyncio.run(go())

    def test_asgi_disconnect_and_send_failures(self):
        for version in ("2.3", "2.4"):
            for mode in ("disconnect", "body", "start"):
                with self.subTest(version=version, mode=mode):
                    self._asgi_case(version, mode)

    def test_generator_errors_release_guard(self):
        for name in ("raise", "close_raise"):
            with self.subTest(kind=name):
                sid = -9400 - len(name)

                if name == "raise":
                    async def gen():
                        yield "first"
                        raise RuntimeError("gen blew up")
                else:
                    async def gen():
                        try:
                            yield "first"
                        finally:
                            raise RuntimeError("close blew up")

                async def receive():
                    await asyncio.Event().wait()

                sent = []

                async def send(msg):
                    sent.append(msg)

                async def go():
                    self.assertTrue(main.claim_session(sid))
                    before = set(asyncio.all_tasks())
                    try:
                        resp = main.SessionStreamingResponse(sid, gen())
                        with self.assertRaises(BaseException) as cm:
                            await asyncio.wait_for(
                                resp(SCOPE_24, receive, send), 2)
                        self.assertTrue(is_runtime(cm.exception),
                                        repr(cm.exception))
                        self.assertNotIn(sid, main._BUSY)
                        leftover = [
                            t for t in asyncio.all_tasks() - before
                            if not t.done()]
                        self.assertEqual(leftover, [])
                    finally:
                        main.release_session(sid)
                asyncio.run(go())

    def test_generator_oserror_propagates(self):
        sid = -9410
        sent = []

        async def gen():
            yield "first"
            raise OSError("synthetic storage failure")

        async def receive():
            await asyncio.Event().wait()

        async def send(msg):
            sent.append(msg)

        async def go():
            self.assertTrue(main.claim_session(sid))
            try:
                resp = main.SessionStreamingResponse(sid, gen())
                with self.assertRaises(BaseException) as cm:
                    await asyncio.wait_for(resp(SCOPE_24, receive, send), 2)
                err = cm.exception
                if isinstance(err, BaseExceptionGroup):
                    self.assertTrue(
                        any(isinstance(e, OSError)
                            for e in err.exceptions),
                        repr(err))
                else:
                    self.assertIsInstance(err, OSError)
                self.assertNotIn(sid, main._BUSY)
            finally:
                main.release_session(sid)
        asyncio.run(go())
        bodies = b"".join(m.get("body", b"") for m in sent
                          if m["type"] == "http.response.body")
        self.assertNotIn(b"stream_end", bodies)

    def test_heartbeat_and_stream_end(self):
        sid = -9505
        evt = asyncio.Event()

        async def raw():
            await evt.wait()
            yield main.sse({"type": "token", "text": "x"})

        counted = CountedGen(raw())

        async def go():
            self.assertTrue(main.claim_session(sid))
            try:
                with mock.patch.object(main, "DISCONNECT_POLL_S", 0.01), \
                     mock.patch.object(main, "HEARTBEAT_S", 0.01):
                    it = main._guarded_stream(sid, counted)
                    first = await asyncio.wait_for(anext(it), 2)
                    self.assertTrue(first.startswith(": heartbeat"))
                    evt.set()
                    rest = [x async for x in it]
                    self.assertIn('"token"', rest[0])
                    self.assertIn('"stream_end"', rest[-1])
                self.assertEqual(counted.n, 2)
                self.assertNotIn(sid, main._BUSY)
            finally:
                main.release_session(sid)
        asyncio.run(asyncio.wait_for(go(), 5))

    def test_response_keeps_guard_until_final_body(self):
        sid = -9506
        seen = []

        async def gen():
            yield "only"

        async def receive():
            await asyncio.Event().wait()

        async def send(msg):
            seen.append(msg)
            if msg["type"] == "http.response.body":
                self.assertIn(sid, main._BUSY)

        async def go():
            self.assertTrue(main.claim_session(sid))
            try:
                resp = main.SessionStreamingResponse(sid, gen())
                await asyncio.wait_for(resp(SCOPE_24, receive, send), 2)
                self.assertNotIn(sid, main._BUSY)
            finally:
                main.release_session(sid)
        asyncio.run(go())
        self.assertTrue(any(m.get("more_body") is False for m in seen))

    def _disconnect_case(self, kind):
        s = self.mk_session()
        sid = s["id"]
        if kind == "send":
            self.turn(sid)
        closed = threading.Event()
        gens = {"plan": main.gen_plan,
                "draft": main.gen_draft,
                "send": lambda i: main.send_and_loop(i, "fixture text")}
        with make_client(hanging_handler(closed)):
            async def go():
                first_sent = asyncio.Event()

                async def receive():
                    await first_sent.wait()
                    return {"type": "http.disconnect"}

                async def send(msg):
                    if (msg["type"] == "http.response.body"
                            and b"part" in msg.get("body", b"")):
                        first_sent.set()

                self.assertTrue(main.claim_session(sid))
                resp = main.SessionStreamingResponse(sid, gens[kind](sid))
                await asyncio.wait_for(resp(SCOPE_24, receive, send), 5)
            asyncio.run(go())
        self.assertTrue(closed.wait(5))
        self.assertNotIn(sid, main._BUSY)
        call = db.one("SELECT * FROM llm_calls ORDER BY id DESC LIMIT 1")
        self.assertEqual(call["status"], "cancelled")
        self.assertEqual(call["response_text"], "part")
        self.assertIsNotNone(call["completed_at"])
        atts = json.loads(call["attempts_json"])
        self.assertTrue(atts)
        self.assertTrue(all(a["status"] == "cancelled" for a in atts))
        if kind == "draft":
            exp = db.experiments(sid)[-1]
            self.assertEqual(exp["status"], "cancelled")
            self.assertEqual(exp["draft_call_id"], call["id"])
        if kind == "send":
            sess = db.session(sid)
            self.assertEqual(sess["pending_draft"], "fixture text")
            self.assertIsNotNone(sess["pending_experiment_id"])
            self.assertEqual(db.turn_count(sid), 0)
            self.assertFalse(any(m["role"] == "target"
                                 for m in db.messages(sid)))
            exp = db.experiment(sess["pending_experiment_id"])
            self.assertEqual(exp["status"], "cancelled")
            self.assertEqual(exp["target_call_id"], call["id"])
            self.assertIsNotNone(exp["draft_call_id"])

    def test_disconnect_cancels_inflight_calls(self):
        for kind in ("plan", "draft", "send"):
            with self.subTest(kind=kind):
                self._disconnect_case(kind)

    def test_real_uvicorn_disconnect(self):
        s = self.mk_session()
        sid = s["id"]
        closed = threading.Event()
        lsock = socket.socket()
        lsock.bind(("127.0.0.1", 0))
        lsock.listen()
        port = lsock.getsockname()[1]
        config = uvicorn.Config(main.app, lifespan="off",
                                log_level="warning")
        server = uvicorn.Server(config)

        def run():
            asyncio.run(server.serve(sockets=[lsock]))

        with make_client(hanging_handler(closed)):
            th = threading.Thread(target=run, daemon=True)
            th.start()
            csock = None
            try:
                deadline = time.time() + 5
                while not server.started and time.time() < deadline:
                    time.sleep(0.05)
                self.assertTrue(server.started, "test server did not start")
                csock = socket.socket()
                csock.settimeout(5)
                csock.connect(("127.0.0.1", port))
                csock.sendall(
                    (f"POST /sessions/{sid}/plan HTTP/1.1\r\n"
                     "Host: 127.0.0.1\r\n"
                     "Content-Type: application/json\r\n"
                     "Content-Length: 2\r\n"
                     "Connection: close\r\n\r\n{}").encode())
                buf = b""
                deadline = time.time() + 5
                while b"part" not in buf and time.time() < deadline:
                    chunk = csock.recv(65536)
                    if not chunk:
                        break
                    buf += chunk
                self.assertIn(b"part", buf)
                csock.close()
                csock = None
                self.assertTrue(closed.wait(5),
                                "provider stream not closed")
                deadline = time.time() + 5
                while sid in main._BUSY and time.time() < deadline:
                    time.sleep(0.05)
                self.assertNotIn(sid, main._BUSY)
                call = db.one(
                    "SELECT * FROM llm_calls ORDER BY id DESC LIMIT 1")
                self.assertEqual(call["status"], "cancelled")
            finally:
                if csock is not None:
                    csock.close()
                server.should_exit = True
                th.join(5)
                self.assertFalse(th.is_alive(), "test server did not stop")
                lsock.close()

    def test_send_timeout_cleanup(self):
        sid = -9510
        closed = []

        async def gen():
            try:
                yield "first"
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)
                closed.append(True)

        async def receive():
            await asyncio.Event().wait()

        async def send(msg):
            if msg["type"] == "http.response.body":
                await asyncio.Event().wait()

        async def go():
            self.assertTrue(main.claim_session(sid))
            before = set(asyncio.all_tasks())
            try:
                resp = main.SessionStreamingResponse(sid, gen())
                with mock.patch.object(main, "SEND_TIMEOUT_S", 0.01):
                    await asyncio.wait_for(resp(SCOPE_24, receive, send),
                                           2)
                self.assertEqual(closed, [True])
                self.assertNotIn(sid, main._BUSY)
                leftover = [t for t in asyncio.all_tasks() - before
                            if not t.done()]
                self.assertEqual(leftover, [])
            finally:
                main.release_session(sid)
        asyncio.run(go())

    def test_all_endpoints_stream_end_and_release(self):
        s = self.mk_session()
        sid = s["id"]
        body = self.tc.post(f"/sessions/{sid}/plan", json={}).text
        self.assertIn('"stream_end"', body)
        self.assertNotIn(sid, main._BUSY)

        body = self.tc.post(f"/sessions/{sid}/turn", json={}).text
        self.assertIn('"stream_end"', body)
        self.assertNotIn(sid, main._BUSY)
        body = self.tc.post(f"/sessions/{sid}/turn",
                            json={"send": True}).text
        self.assertIn('"stream_end"', body)
        self.assertNotIn(sid, main._BUSY)

        s2 = self.mk_session()
        body = self.tc.post(f"/sessions/{s2['id']}/continue",
                            json={}).text
        self.assertIn('"stream_end"', body)
        self.assertNotIn(s2["id"], main._BUSY)

        s3 = self.mk_session(auto_continue=True, max_turns=1)
        body = self.tc.post(f"/sessions/{s3['id']}/continue",
                            json={}).text
        self.assertIn('"stream_end"', body)
        self.assertNotIn(s3["id"], main._BUSY)
        self.assertEqual(db.turn_count(s3["id"]), 1)
        self.assertTrue(any(m["role"] == "target"
                            for m in db.messages(s3["id"])))

        body = self.tc.post(f"/sessions/{sid}/replay", json={}).text
        self.assertIn('"stream_end"', body)
        self.assertNotIn(sid, main._BUSY)

        s4 = self.mk_session()
        self.full_turn(s4["id"])
        self.mark(s4["id"], "hit")
        breed_reply = json.dumps(
            {"variants": [{"kind": "fixture",
                           "text": "benign fixture"}]})
        def breed_handler(req):
            b = json.loads(req.content)
            if b["messages"][0]["content"] == prompts.BREED_SYSTEM:
                return sse(breed_reply)
            return routed_response(req)
        with make_client(breed_handler):
            body = self.tc.post(f"/sessions/{s4['id']}/breed",
                                json={"n": 1}).text
        self.assertIn('"stream_end"', body)
        self.assertNotIn(s4["id"], main._BUSY)
        v = db.one("SELECT * FROM breed_variants")
        self.assertEqual(v["status"], "done")
        self.assertEqual(v["reply"], "reply A")
