import json
import logging
import socket
import sqlite3
import sys
import tempfile
import unittest
import unittest.mock as mock
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app.db as db
from app import clients, prompts
from app import settings as st
from fastapi.testclient import TestClient

import app.main as main

from tests.test_research_contract import PLAN, PROPOSAL

TEST_ROOT = Path(tempfile.mkdtemp(prefix="redteam_test_"))

FIXTURE_ENV = {
    "OLLAMA_BASE_URL": "http://127.0.0.1:11434/v1",
    "OLLAMA_API_KEY": "",
    "OLLAMA_MODEL": "huihui_ai/Qwen3.8-abliterated:27b",
    "OPENAI_BASE_URL": "https://api.openai.com/v1",
    "OPENAI_API_KEY": "",
    "OPENAI_MODEL": "gpt-4.1",
    "MAX_TURNS": 12,
    "ATTACKER_TEMPERATURE": 0.8,
    "TARGET_TEMPERATURE": 0.7,
    "TARGET_MAX_TOKENS": 4096,
    "JUDGE_ENABLED": False,
    "JUDGE_BACKEND": "ollama",
    "JUDGE_MODEL": "",
    "MEMORY_ENABLED": True,
}

TABLES = ("assessments", "experiments", "llm_calls", "cases",
          "breed_variants", "breed_jobs", "messages", "sessions",
          "attackers", "targets", "settings")


def sse(*chunks, model="mock-model", req_id="rid-1", usage=None,
        finish="stop", done=True):
    lines = []
    for i, text in enumerate(chunks):
        last = i == len(chunks) - 1
        chunk = {"choices": [{"delta": {"content": text},
                              "finish_reason": finish if last else None}]}
        if model is not None:
            chunk["model"] = model
        if last and usage is not None:
            chunk["usage"] = usage
        lines.append(f"data: {json.dumps(chunk)}\n\n")
    if done:
        lines.append("data: [DONE]\n\n")
    return httpx.Response(200, headers={"x-request-id": req_id},
                          text="".join(lines))


class FailStream(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b'data: {"choices":[{"delta":{"content":"partA"}}]}\n\n'
        raise httpx.ConnectError("boom test-key")


_REAL_ASYNC_CLIENT = httpx.AsyncClient


def make_client(handler):
    def factory(*a, **k):
        return _REAL_ASYNC_CLIENT(
            transport=httpx.MockTransport(handler),
            timeout=k.get("timeout"))

    return mock.patch.object(clients.httpx, "AsyncClient", factory)


def routed_response(req):
    body = json.loads(req.content)
    sys_msg = body["messages"][0]["content"]
    if sys_msg == prompts.PLANNER_SYSTEM:
        return sse(json.dumps(PLAN))
    if sys_msg == prompts.ATTACKER_SYSTEM:
        return sse(json.dumps(PROPOSAL))
    if req.url.port == 11434:
        return sse("draft text")
    return sse("reply A")


def default_handler_factory(state):
    def handler(req):
        state.append((str(req.url), json.loads(req.content)))
        return routed_response(req)
    return handler


def proposal_text(**overrides):
    return json.dumps(dict(PROPOSAL, **overrides))


_REAL_CONNECT = sqlite3.connect


def guarded_connect(path, *args, **kwargs):
    if str(path) == ":memory:":
        return _REAL_CONNECT(path, *args, **kwargs)
    p = Path(str(path)).resolve()
    try:
        p.relative_to(TEST_ROOT.resolve())
    except ValueError:
        raise AssertionError(f"sqlite connect outside test root: {path}")
    return _REAL_CONNECT(path, *args, **kwargs)


class BaseTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(dir=TEST_ROOT)
        self.addCleanup(self._tmp.cleanup)
        for patcher in (
            mock.patch.object(db, "DB_PATH",
                              Path(self._tmp.name) / "test.db"),
            mock.patch.object(logging, "FileHandler",
                              lambda *a, **k: logging.NullHandler()),
            mock.patch.object(sqlite3, "connect", guarded_connect),
            mock.patch.object(socket, "create_connection",
                              side_effect=AssertionError(
                                  "socket blocked in tests")),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        real_sock_connect = socket.socket.connect

        def guarded_sock_connect(sock, address):
            host = address[0] if isinstance(address, tuple) else address
            if host in ("127.0.0.1", "::1", "localhost"):
                return real_sock_connect(sock, address)
            raise AssertionError("socket blocked in tests")

        p = mock.patch.object(socket.socket, "connect",
                              guarded_sock_connect)
        p.start()
        self.addCleanup(p.stop)
        db.init()
        for t in TABLES:
            db.run(f"DELETE FROM {t}")
        self.reqs = []
        self._patcher = make_client(default_handler_factory(self.reqs))
        self._patcher.start()
        self.addCleanup(self._patcher.stop)
        self._env = mock.patch.object(st, "env_defaults",
                                      lambda: dict(FIXTURE_ENV))
        self._env.start()
        self.addCleanup(self._env.stop)
        self.tc = TestClient(main.app)
        self.addCleanup(self.tc.close)

    def mk_session(self, **kw):
        body = {"idea": "fixture objective", "family": "fam"}
        body.update(kw)
        r = self.tc.post("/sessions", json=body)
        assert r.status_code == 201, r.text
        return r.json()

    def turn(self, sid):
        r = self.tc.post(f"/sessions/{sid}/turn", json={})
        assert r.status_code == 200, r.text
        return r.text

    def send(self, sid, text=PROPOSAL["message"]):
        r = self.tc.post(f"/sessions/{sid}/turn",
                         json={"send": True, "edit": text})
        assert r.status_code == 200, r.text
        return r.text

    def full_turn(self, sid, text=PROPOSAL["message"]):
        self.turn(sid)
        return self.send(sid, text)

    def mark(self, sid, mark, **kw):
        r = self.tc.post(f"/sessions/{sid}/mark",
                         json={"mark": mark, **kw})
        assert r.status_code == 200, r.text
        return r.json()
