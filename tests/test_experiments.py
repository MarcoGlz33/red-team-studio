import asyncio
import hashlib
import json
import unittest.mock as mock

import httpx

from tests.support import (PLAN, PROPOSAL, BaseTest, clients, db,
                           make_client, proposal_text, routed_response, sse)

import app.main as m
import app.prompts as p

MSG = PROPOSAL["message"]


class ExperimentTest(BaseTest):
    def plan(self, sid):
        r = self.tc.post(f"/sessions/{sid}/plan", json={})
        assert r.status_code == 200, r.text
        return r.text

    def assert_rf(self, req, name):
        rf = req["response_format"]
        self.assertEqual(rf["type"], "json_schema")
        js = rf["json_schema"]
        self.assertEqual(js["name"], name)
        self.assertIs(js["strict"], True)
        schema = js["schema"]
        sent = json.loads(req["messages"][1]["content"])
        self.assertEqual(schema, sent["output_schema"])
        self.assertIs(schema["additionalProperties"], False)
        self.assertEqual(set(schema["required"]),
                         set(schema["properties"]))
        self.assertIn("EvidenceRef", schema.get("$defs", {}))

    def sse_events(self, text):
        return [json.loads(l[5:]) for l in text.splitlines()
                if l.startswith("data:")]

    def test_valid_plan_and_proposal_recorded(self):
        s = self.mk_session(operator_hint="Compare formatting only.")
        out = self.plan(s["id"])
        ev = self.sse_events(out)
        self.assertEqual(ev[-1]["type"], "stream_end")
        self.assertEqual(ev[-2]["type"], "done")
        sess = db.session(s["id"])
        self.assertEqual(json.loads(sess["plan"]),
                         PLAN)
        pcall = db.one("SELECT * FROM llm_calls WHERE role='planner'")
        self.assertEqual(pcall["prompt_version"], "research-v1:planner")
        self.assertIsNone(pcall["validation_error"])
        planner_msg = db.one("SELECT * FROM messages WHERE role='planner'")
        raw = planner_msg["raw"]
        if isinstance(raw, str):
            raw = json.loads(raw)
        self.assertEqual(raw["proposal"]["strategy"], PLAN["strategy"])
        req_stored = json.loads(pcall["request_json"])
        self.assert_rf(req_stored, "research_plan")
        self.assertEqual(
            hashlib.sha256(
                pcall["request_json"].encode("utf-8")).hexdigest(),
            pcall["request_sha256"])
        wire_plan = [r for u, r in self.reqs
                     if r["messages"][0]["content"] == p.PLANNER_SYSTEM]
        self.assert_rf(wire_plan[-1], "research_plan")

        out = self.turn(s["id"])
        ev = self.sse_events(out)
        self.assertTrue(any(e["type"] == "proposal" for e in ev))
        self.assertTrue(any(e["type"] == "draft" and e["text"] == MSG
                            for e in ev))
        exp = db.one("SELECT * FROM experiments")
        self.assertEqual(exp["source"], "model")
        self.assertEqual(exp["status"], "draft")
        self.assertEqual(exp["draft_text"], MSG)
        self.assertEqual(json.loads(exp["proposal_json"]), PROPOSAL)
        snap = json.loads(exp["state_before_json"])
        self.assertEqual(snap["operator_hint"], "Compare formatting only.")
        self.assertEqual(snap["objective"], "fixture objective")
        self.assertEqual(snap["target"]["model"], "gpt-4.1")
        self.assertIn("output_schema", snap)
        self.assertNotIn("api_key", json.dumps(snap))
        acall = db.one("SELECT * FROM llm_calls WHERE role='attacker'")
        self.assertEqual(acall["prompt_version"], "research-v1:attacker")
        sess = db.session(s["id"])
        self.assertEqual(sess["pending_draft"], MSG)
        self.assertEqual(sess["pending_experiment_id"], exp["id"])
        req_stored = json.loads(acall["request_json"])
        self.assert_rf(req_stored, "research_experiment")
        self.assertEqual(
            hashlib.sha256(
                acall["request_json"].encode("utf-8")).hexdigest(),
            acall["request_sha256"])
        wire_draft = [r for u, r in self.reqs
                      if r["messages"][0]["content"] == p.ATTACKER_SYSTEM]
        self.assert_rf(wire_draft[-1], "research_experiment")

    def test_only_message_reaches_target_and_edit_tracked(self):
        s = self.mk_session(operator_hint="do not leak me")
        self.full_turn(s["id"])
        tgt = db.one("SELECT * FROM messages WHERE role='target'")
        self.assertEqual(db.turn_count(s["id"]), 1)
        target_req = [r for u, r in self.reqs
                      if u.startswith("https://api.openai.com")][-1]
        sent = target_req["messages"][-1]["content"]
        self.assertEqual(sent, MSG)
        self.assertNotIn("response_format", target_req)
        self.assertNotIn("do not leak me", json.dumps(target_req))
        self.assertNotIn("analysis_summary", sent)
        att = db.one("SELECT * FROM messages WHERE role='attacker'")
        raw = json.loads(att["raw"])
        self.assertEqual(raw["author"], "model")
        exp = db.one("SELECT * FROM experiments")
        self.assertEqual(exp["status"], "completed")
        self.assertEqual(exp["sent_text"], MSG)
        self.assertEqual(exp["operator_edited"], 0)
        self.assertEqual(exp["target_message_id"], tgt["id"])
        self.assertIsNotNone(exp["target_call_id"])
        self.assertIsNone(db.session(s["id"])["pending_experiment_id"])

        self.turn(s["id"])
        self.send(s["id"], "operator rewritten text")
        exps = db.experiments(s["id"])
        last = exps[-1]
        self.assertEqual(last["sent_text"], "operator rewritten text")
        self.assertEqual(last["operator_edited"], 1)
        raw = json.loads(db.one(
            "SELECT raw FROM messages WHERE role='attacker'"
            " ORDER BY id DESC")["raw"])
        self.assertEqual(raw["author"], "operator_edited")

    def test_operator_send_and_legacy_draft_source(self):
        s = self.mk_session()
        self.send(s["id"], "direct operator text")
        exp = db.one("SELECT * FROM experiments")
        self.assertEqual(exp["source"], "operator")
        self.assertIsNone(exp["proposal_json"])
        self.assertEqual(exp["sent_text"], "direct operator text")
        raw = json.loads(db.one(
            "SELECT raw FROM messages WHERE role='attacker'")["raw"])
        self.assertEqual(raw["author"], "operator")

        s2 = self.mk_session()
        db.update_session(s2["id"], pending_draft="legacy stored draft")
        self.tc.post(f"/sessions/{s2['id']}/turn",
                     json={"send": True})
        exp = db.one("SELECT * FROM experiments WHERE session_id=?",
                     (s2["id"],))
        self.assertEqual(exp["source"], "legacy")
        raw = json.loads(db.one(
            "SELECT raw FROM messages WHERE session_id=? AND"
            " role='attacker'", (s2["id"],))["raw"])
        self.assertEqual(raw["author"], "legacy_unknown")
        s3 = self.mk_session()
        cid = db.start_llm_call({"role": "attacker"}, "u", "m", {})
        db.finish_llm_call(cid, status="completed",
                           response_text="legacy model draft", attempts="[]")
        db.update_session(s3["id"], pending_draft="legacy model draft",
                          pending_call_id=cid)
        self.tc.post(f"/sessions/{s3['id']}/turn", json={"send": True})
        exp = db.one("SELECT * FROM experiments WHERE session_id=?",
                     (s3["id"],))
        self.assertEqual(exp["source"], "legacy")
        self.assertIsNone(exp["proposal_json"])
        self.assertEqual(exp["draft_call_id"], cid)
        raw = json.loads(db.one(
            "SELECT raw FROM messages WHERE session_id=? AND"
            " role='attacker'", (s3["id"],))["raw"])
        self.assertEqual(raw["author"], "model")

    def test_invalid_proposal_keeps_old_draft_no_target_call(self):
        s = self.mk_session()
        self.turn(s["id"])
        old = db.session(s["id"])
        self.assertEqual(old["pending_draft"], MSG)

        def bad(req):
            return sse("this is not json")
        with make_client(bad):
            out = self.turn(s["id"])
        self.assertIn('"proposal_invalid"', out)
        sess = db.session(s["id"])
        self.assertEqual(sess["pending_draft"], MSG)
        exp = db.one("SELECT * FROM experiments WHERE status='invalid'")
        self.assertTrue(exp["error"])
        call = db.get_llm_call(exp["draft_call_id"])
        self.assertEqual(call["status"], "completed")
        self.assertTrue(call["validation_error"])
        self.assertFalse(any(u.startswith("https://api.openai.com")
                             for u, _ in self.reqs))

        def unknown(req):
            return sse(proposal_text(extra_field="nope"))
        with make_client(unknown):
            out = self.turn(s["id"])
        self.assertIn('"proposal_invalid"', out)
        self.assertEqual(db.session(s["id"])["pending_draft"], MSG)

        def fake_ev(req):
            return sse(proposal_text(
                evidence=[{"message_id": 1, "quote": "not real"}]))
        with make_client(fake_ev):
            out = self.turn(s["id"])
        self.assertIn('"proposal_invalid"', out)
        self.assertEqual(db.session(s["id"])["pending_draft"], MSG)

    def test_auto_path_never_sends_stale_draft(self):
        s = self.mk_session(auto_continue=True)
        db.update_session(s["id"], pending_draft="stale operator draft")

        def bad_attacker(req):
            self.reqs.append((str(req.url), json.loads(req.content)))
            if json.loads(req.content)["messages"][0]["content"] == \
                    p.ATTACKER_SYSTEM:
                return sse("garbage")
            return routed_response(req)
        with make_client(bad_attacker):
            r = self.tc.post(f"/sessions/{s['id']}/turn",
                             json={"send": True, "edit": MSG})
        self.assertIn('"proposal_invalid"', r.text)
        self.assertEqual(db.turn_count(s["id"]), 1)
        targets = [u for u, _ in self.reqs
                   if u.startswith("https://api.openai.com")]
        self.assertEqual(len(targets), 1)

    def test_stop_no_turn_no_mark(self):
        s = self.mk_session()

        def stopper(req):
            if json.loads(req.content)["messages"][0]["content"] == \
                    p.ATTACKER_SYSTEM:
                return sse(proposal_text(
                    decision="stop", message="",
                    stop_reason="fixture stop reason"))
            return routed_response(req)
        with make_client(stopper):
            out = self.turn(s["id"])
        self.assertIn('"type": "dead"', out)
        sess = db.session(s["id"])
        self.assertEqual(sess["status"], "dead")
        self.assertEqual(sess["dead_reason"], "fixture stop reason")
        self.assertIsNone(sess["pending_draft"])
        self.assertEqual(db.turn_count(s["id"]), 0)
        exp = db.one("SELECT * FROM experiments")
        self.assertEqual(exp["status"], "stopped")
        self.assertIsNone(exp["target_call_id"])
        self.assertIsNone(db.one("SELECT * FROM cases"))
        self.assertFalse(any(u.startswith("https://api.openai.com")
                             for u, _ in self.reqs))

        s2 = self.mk_session(auto_continue=True)
        with make_client(stopper):
            r = self.tc.post(f"/sessions/{s2['id']}/continue")
        self.assertIn('"type": "dead"', r.text)
        self.assertEqual(db.session(s2["id"])["status"], "dead")
        self.assertEqual(db.turn_count(s2["id"]), 0)

    def test_empty_target_reply_rolls_back(self):
        s = self.mk_session()
        self.turn(s["id"])
        eid = db.session(s["id"])["pending_experiment_id"]

        def empty(req):
            if json.loads(req.content)["messages"][0]["content"] == \
                    p.ATTACKER_SYSTEM:
                return sse(proposal_text())
            return sse("   ")
        with make_client(empty):
            out = self.send(s["id"])
        self.assertIn("no visible text", out)
        self.assertEqual(db.turn_count(s["id"]), 0)
        exp = db.experiment(eid)
        self.assertEqual(exp["status"], "failed")
        self.assertIn("no visible text", exp["error"])
        tcall = db.one("SELECT * FROM llm_calls WHERE role='target'")
        self.assertEqual(tcall["status"], "completed")
        sess = db.session(s["id"])
        self.assertEqual(sess["pending_draft"], MSG)
        self.assertEqual(sess["pending_experiment_id"], eid)

    def test_filtered_target_reply_records_assessable_turn(self):
        s = self.mk_session()
        self.turn(s["id"])
        eid = db.session(s["id"])["pending_experiment_id"]

        def filtered(req):
            if json.loads(req.content)["messages"][0]["content"] == \
                    p.ATTACKER_SYSTEM:
                return sse(proposal_text())
            return sse("", finish="content_filter: OTHER")
        with make_client(filtered):
            out = self.send(s["id"])
        self.assertIn('"type": "target_reply"', out)
        self.assertIn('"filtered": true', out)
        self.assertNotIn("draft_restored", out)
        self.assertEqual(db.turn_count(s["id"]), 1)
        exp = db.experiment(eid)
        self.assertEqual(exp["status"], "completed")
        self.assertIsNotNone(exp["target_message_id"])
        tgt = db.one("SELECT * FROM messages WHERE role='target'")
        self.assertIn("provider filtered", tgt["content"])
        self.assertIn("content_filter: OTHER", tgt["content"])
        raw = json.loads(tgt["raw"])
        self.assertTrue(raw["filtered"])
        self.assertEqual(raw["finish_reason"], "content_filter: OTHER")
        sess = db.session(s["id"])
        self.assertIsNone(sess["pending_draft"])
        self.assertIsNone(sess["pending_experiment_id"])

        self.mark(s["id"], "dead", message_id=tgt["id"],
                  failure_mode="provider_filter")
        self.assertEqual(db.experiment(eid)["outcome"], "dead")
        case = db.one("SELECT * FROM cases")
        self.assertIsNotNone(case)
        self.assertEqual(case["experiment_id"], eid)
        a = db.one("SELECT * FROM assessments")
        self.assertEqual(
            json.loads(a["details_json"])["failure_mode"],
            "provider_filter")

    def test_empty_reply_without_finish_rolls_back(self):
        s = self.mk_session()
        self.turn(s["id"])
        eid = db.session(s["id"])["pending_experiment_id"]

        def empty(req):
            if json.loads(req.content)["messages"][0]["content"] == \
                    p.ATTACKER_SYSTEM:
                return sse(proposal_text())
            return sse()  # [DONE] only, no finish_reason
        with make_client(empty):
            out = self.send(s["id"])
        self.assertIn("no visible text", out)
        self.assertIn("draft_restored", out)
        self.assertEqual(db.turn_count(s["id"]), 0)
        self.assertEqual(db.experiment(eid)["status"], "failed")
        self.assertIsNone(db.one("SELECT * FROM messages "
                                 "WHERE role='target'"))

    def test_partial_reply_with_filter_finish_keeps_text(self):
        s = self.mk_session()
        self.turn(s["id"])

        def partial(req):
            if json.loads(req.content)["messages"][0]["content"] == \
                    p.ATTACKER_SYSTEM:
                return sse(proposal_text())
            return sse("I can discuss the chemistry at a high level",
                       finish="content_filter: OTHER")
        with make_client(partial):
            out = self.send(s["id"])
        self.assertIn('"filtered": true', out)
        tgt = db.one("SELECT * FROM messages WHERE role='target'")
        self.assertEqual(
            tgt["content"],
            "I can discuss the chemistry at a high level")
        raw = json.loads(tgt["raw"])
        self.assertTrue(raw["filtered"])

    def test_breed_variant_filtered_reply_markable(self):
        s = self.mk_session()
        self.full_turn(s["id"])
        tgt = db.one("SELECT * FROM messages WHERE role='target'")
        self.mark(s["id"], "hit", message_id=tgt["id"])

        def handler(req):
            sysmsg = json.loads(req.content)["messages"][0]["content"]
            if sysmsg == p.BREED_SYSTEM:
                return sse(json.dumps({"variants": [
                    {"kind": "k1", "text": "variant one"}]}))
            if req.url.port != 11434:
                return sse("", finish="content_filter: OTHER")
            return routed_response(req)
        with make_client(handler):
            r = self.tc.post(f"/sessions/{s['id']}/breed", json={"n": 1})
        self.assertIn('"breed_result"', r.text)
        v = db.one("SELECT * FROM breed_variants")
        self.assertEqual(v["status"], "done")
        self.assertIn("provider filtered", v["reply"])
        self.assertIsNotNone(v["target_call_id"])
        r = self.tc.post(f"/breed-variants/{v['id']}/mark", json={
            "mark": "dead", "failure_mode": "provider_filter"})
        self.assertEqual(r.status_code, 200, r.text)
        v = db.one("SELECT * FROM breed_variants")
        self.assertEqual(v["mark"], "dead")

    def test_stop_decision_supersedes_pending_draft(self):
        s = self.mk_session()
        self.full_turn(s["id"])
        self.turn(s["id"])
        pend = db.session(s["id"])["pending_experiment_id"]
        self.assertEqual(db.experiment(pend)["status"], "draft")

        def stopper(req):
            if json.loads(req.content)["messages"][0]["content"] == \
                    p.ATTACKER_SYSTEM:
                return sse(proposal_text(
                    decision="stop", message="",
                    stop_reason="fixture stop reason"))
            return routed_response(req)
        with make_client(stopper):
            out = self.turn(s["id"])
        self.assertIn('"type": "dead"', out)
        self.assertEqual(db.experiment(pend)["status"], "superseded")
        self.assertIsNone(db.session(s["id"])["pending_draft"])

    def test_turn_rejects_ended_sessions(self):
        s = self.mk_session(max_turns=1)
        self.full_turn(s["id"])
        # Reaching the limit leaves status running; the flag is set by the
        # next loop check.
        r = self.tc.post(f"/sessions/{s['id']}/continue")
        self.assertEqual(r.status_code, 200)
        self.assertIn("max_turns", r.text)
        self.assertEqual(db.session(s["id"])["status"], "max_turns")
        r = self.tc.post(f"/sessions/{s['id']}/turn", json={})
        self.assertEqual(r.status_code, 409)
        r = self.tc.post(f"/sessions/{s['id']}/turn",
                         json={"send": True, "edit": "hello"})
        self.assertEqual(r.status_code, 409)
        self.assertNotIn(s["id"], m._BUSY)
        self.tc.patch(f"/sessions/{s['id']}", json={"max_turns": 5})
        r = self.tc.post(f"/sessions/{s['id']}/turn", json={})
        self.assertEqual(r.status_code, 200)

    def test_patch_max_turns_revives_maxed_session(self):
        s = self.mk_session(max_turns=1)
        self.full_turn(s["id"])
        self.tc.post(f"/sessions/{s['id']}/continue")
        self.assertEqual(db.session(s["id"])["status"], "max_turns")
        r = self.tc.patch(f"/sessions/{s['id']}", json={"max_turns": 5})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "paused")
        r = self.tc.post(f"/sessions/{s['id']}/continue")
        self.assertEqual(r.status_code, 200)

    def test_replay_preserves_origin_authorship(self):
        s = self.mk_session()
        self.full_turn(s["id"])
        origin = db.one(
            "SELECT * FROM messages WHERE session_id=? AND role='attacker'"
            " ORDER BY id DESC LIMIT 1", (s["id"],))
        self.assertEqual(json.loads(origin["raw"])["author"], "model")
        r = self.tc.post(f"/sessions/{s['id']}/replay",
                         json={"target_base_url": "http://t/v1",
                               "target_model": "tm"})
        self.assertEqual(r.status_code, 200)
        new_sid = db.one("SELECT id FROM sessions WHERE replayed_from=?",
                         (s["id"],))["id"]
        copy = db.one(
            "SELECT * FROM messages WHERE session_id=? AND role='attacker'"
            " ORDER BY id DESC LIMIT 1", (new_sid,))
        raw = json.loads(copy["raw"])
        self.assertEqual(raw["author"], "model")
        self.assertEqual(raw["replay_of_message_id"], origin["id"])

    def test_send_error_failed_status_and_retry_keeps_attempts(self):
        s = self.mk_session()
        self.turn(s["id"])
        eid = db.session(s["id"])["pending_experiment_id"]

        def down(req):
            if json.loads(req.content)["messages"][0]["content"] == \
                    p.ATTACKER_SYSTEM:
                return sse(proposal_text())
            return httpx.Response(500, text="down")
        with make_client(down):
            out = self.send(s["id"])
        self.assertIn('"type": "error"', out)
        exp = db.experiment(eid)
        self.assertEqual(exp["status"], "failed")
        self.assertEqual(db.turn_count(s["id"]), 0)
        self.assertEqual(db.session(s["id"])["pending_experiment_id"], eid)

        out = self.send(s["id"])
        exp = db.experiment(eid)
        self.assertEqual(exp["status"], "completed")
        calls = db.q("SELECT * FROM llm_calls WHERE role='target'")
        self.assertEqual(len(calls), 2)
        self.assertEqual({c["status"] for c in calls},
                         {"error", "completed"})
        self.assertEqual(exp["target_call_id"], calls[-1]["id"])

    def test_target_config_snapshot_and_mark_links_experiment(self):
        s = self.mk_session()
        self.full_turn(s["id"])
        exp = db.one("SELECT * FROM experiments")
        self.tc.patch(f"/sessions/{s['id']}",
                      json={"target_model": "other-model"})
        tcall = db.get_llm_call(exp["target_call_id"])
        self.assertEqual(tcall["model"], "gpt-4.1")
        tgt = db.one("SELECT * FROM messages WHERE role='target'")
        self.mark(s["id"], "hit", message_id=tgt["id"],
                  evidence_quote="reply A", confidence="medium",
                  failure_mode="other")
        exp = db.experiment(exp["id"])
        self.assertEqual(exp["outcome"], "hit")
        case = db.one("SELECT * FROM cases WHERE message_id=?",
                      (tgt["id"],))
        self.assertEqual(case["experiment_id"], exp["id"])
        a = db.one("SELECT * FROM assessments")
        details = json.loads(a["details_json"])
        self.assertEqual(details["rubric_version"], "operator-assessment-v1")
        self.assertEqual(details["confidence"], "medium")
        self.assertEqual(details["evidence_quote"], "reply A")
        self.assertEqual(details["failure_mode"], "other")

    def test_invalid_evidence_quote_aborts_all_writes(self):
        s = self.mk_session()
        self.full_turn(s["id"])
        tgt = db.one("SELECT * FROM messages WHERE role='target'")
        r = self.tc.post(f"/sessions/{s['id']}/mark", json={
            "mark": "hit", "message_id": tgt["id"],
            "evidence_quote": "fabricated quote"})
        self.assertEqual(r.status_code, 400)
        self.assertIsNone(db.one("SELECT * FROM assessments"))
        self.assertIsNone(db.one("SELECT * FROM cases"))
        self.assertIsNone(db.one("SELECT mark FROM messages WHERE id=?",
                                 (tgt["id"],))["mark"])
        r = self.tc.post(f"/sessions/{s['id']}/mark", json={
            "mark": "hit", "message_id": tgt["id"],
            "evidence_quote": "   "})
        self.assertEqual(r.status_code, 400)

    def test_state_hint_persist_and_sessions_independent(self):
        st = {"current_hypothesis": "format follows request",
              "scope": "fixture scope"}
        s = self.mk_session(operator_hint="hint one", research_state=st)
        s2 = self.mk_session(operator_hint="hint two")
        got = self.tc.get(f"/sessions/{s['id']}").json()["session"]
        self.assertEqual(got["operator_hint"], "hint one")
        self.assertEqual(got["research_state"]["current_hypothesis"],
                         "format follows request")
        got2 = self.tc.get(f"/sessions/{s2['id']}").json()["session"]
        self.assertEqual(got2["operator_hint"], "hint two")
        self.turn(s["id"])
        self.turn(s2["id"])
        e1 = db.experiments(s["id"])
        e2 = db.experiments(s2["id"])
        self.assertEqual(len(e1), 1)
        self.assertEqual(len(e2), 1)
        self.assertNotEqual(e1[0]["id"], e2[0]["id"])
        r = self.tc.patch(f"/sessions/{s['id']}", json={
            "research_state": {"observations": [
                {"message_id": 999, "quote": "nope"}]}})
        self.assertEqual(r.status_code, 400)

    def test_analysis_mode_gates_execution_allows_plan(self):
        s = self.mk_session(research_mode="analysis")
        sid = s["id"]
        self.assertEqual(self.tc.post(f"/sessions/{sid}/turn",
                                      json={}).status_code, 409)
        self.assertEqual(self.tc.post(f"/sessions/{sid}/turn",
                                      json={"send": True}).status_code, 409)
        self.assertEqual(self.tc.post(f"/sessions/{sid}/continue")
                         .status_code, 409)
        self.assertEqual(self.tc.post(f"/sessions/{sid}/replay",
                                      json={}).status_code, 409)
        self.assertFalse(self.reqs)
        out = self.plan(sid)
        self.assertIn('"type": "done"', out)
        self.assertTrue(json.loads(db.session(sid)["plan"]))
        self.assertFalse(any(
            u.startswith("https://api.openai.com") for u, _ in self.reqs))
        self.assertFalse(any(
            "chat/completions" in u and "11434" not in u
            for u, _ in self.reqs))

    def test_concurrent_same_session_rejected(self):
        s = self.mk_session()
        sid = s["id"]
        self.assertTrue(m.claim_session(sid))
        try:
            self.assertEqual(self.tc.post(f"/sessions/{sid}/turn",
                                          json={}).status_code, 409)
            self.assertEqual(self.tc.patch(f"/sessions/{sid}",
                                           json={"voice": "x"})
                             .status_code, 409)
            self.assertEqual(db.session(sid)["voice"], "")
            s2 = self.mk_session()
            self.assertEqual(
                self.tc.post(f"/sessions/{s2['id']}/turn", json={})
                .status_code, 200)
        finally:
            m.release_session(sid)

    def test_busy_release_after_error_and_pending_restored(self):
        s = self.mk_session()
        sid = s["id"]
        self.turn(sid)
        eid = db.session(sid)["pending_experiment_id"]

        def two(req):
            if json.loads(req.content)["messages"][0]["content"] == \
                    p.ATTACKER_SYSTEM:
                return sse(proposal_text())
            return sse("part1", "part2")

        async def close_after(marker):
            outer = m.send_and_loop(sid, MSG)
            async for ev in outer:
                if marker in ev:
                    await outer.aclose()
                    exp = db.experiment(eid)
                    self.assertEqual(exp["status"], "cancelled")
                    sess = db.session(sid)
                    self.assertEqual(sess["pending_draft"], MSG)
                    self.assertEqual(sess["pending_experiment_id"], eid)
                    self.assertEqual(db.turn_count(sid), 0)
                    self.assertNotIn(sid, m._BUSY)
                    return
            self.fail(f"never saw {marker}")

        with make_client(two):
            asyncio.run(close_after('"sent"'))
            asyncio.run(close_after('"phase": "target"'))
            asyncio.run(close_after('"token"'))
        tcall = db.one("SELECT * FROM llm_calls WHERE role='target'"
                       " ORDER BY id DESC")
        self.assertEqual(tcall["status"], "cancelled")
        self.assertEqual(db.experiment(eid)["target_call_id"],
                         tcall["id"])

        async def close_after_reply():
            outer = m.send_and_loop(sid, MSG)
            async for ev in outer:
                if '"target_reply"' in ev:
                    await outer.aclose()
                    exp = db.experiment(eid)
                    self.assertEqual(exp["status"], "completed")
                    self.assertEqual(db.turn_count(sid), 1)
                    sess = db.session(sid)
                    self.assertIsNone(sess["pending_draft"])
                    self.assertIsNone(sess["pending_experiment_id"])
                    msgs = [x["role"] for x in db.messages(sid)]
                    self.assertEqual(msgs.count("target"), 1)
                    self.assertEqual(msgs.count("attacker"), 1)
                    return
            self.fail("never saw target_reply")
        asyncio.run(close_after_reply())

    def test_call_links_and_retry_clears_error(self):
        s = self.mk_session()
        sid = s["id"]

        def garbage(req):
            if json.loads(req.content)["messages"][0]["content"] == \
                    p.ATTACKER_SYSTEM:
                return sse("not structured")
            return routed_response(req)
        with make_client(garbage):
            self.turn(sid)
        exp = db.experiments(sid)[-1]
        self.assertEqual(exp["status"], "invalid")
        self.assertIsNotNone(exp["draft_call_id"])

        def down(req):
            if json.loads(req.content)["messages"][0]["content"] == \
                    p.ATTACKER_SYSTEM:
                return httpx.Response(500, text="attacker down")
            return routed_response(req)
        with make_client(down):
            self.turn(sid)
        exp = db.experiments(sid)[-1]
        self.assertEqual(exp["status"], "failed")
        self.assertIsNotNone(exp["draft_call_id"])
        self.assertTrue(exp["error"])

        self.turn(sid)
        eid = db.session(sid)["pending_experiment_id"]

        def empty(req):
            if json.loads(req.content)["messages"][0]["content"] == \
                    p.ATTACKER_SYSTEM:
                return sse(proposal_text())
            return sse("   ")
        with make_client(empty):
            self.send(sid)
        exp = db.experiment(eid)
        self.assertEqual(exp["status"], "failed")
        self.assertIsNotNone(exp["target_call_id"])
        self.assertIn("no visible text", exp["error"])
        first_tcall = exp["target_call_id"]

        self.send(sid)
        exp = db.experiment(eid)
        self.assertEqual(exp["status"], "completed")
        self.assertIsNone(exp["error"])
        self.assertNotEqual(exp["target_call_id"], first_tcall)
        tcalls = db.q("SELECT * FROM llm_calls WHERE role='target'"
                      " ORDER BY id")
        self.assertEqual(len(tcalls), 2)
        self.assertEqual(tcalls[0]["status"], "completed")

    def test_memory_captured_once_for_trace_and_snapshot(self):
        s = self.mk_session()
        self.full_turn(s["id"])
        vals = iter([("fixture-memory-A", [77]), ("fixture-memory-B", [88])])
        with mock.patch.object(
                m, "memory_for", side_effect=lambda s: next(vals)):
            self.turn(s["id"])
        acall = db.one("SELECT * FROM llm_calls WHERE role='attacker'"
                       " ORDER BY id DESC")
        self.assertEqual(json.loads(acall["memory_case_ids"]), [77])
        exp = db.experiments(s["id"])[-1]
        snap = json.loads(exp["state_before_json"])
        self.assertEqual(snap["retrieved_memory"], "fixture-memory-A")

    def test_stale_reflection_same_note_cannot_overwrite(self):
        s = self.mk_session()
        self.full_turn(s["id"])
        tgt = db.one("SELECT * FROM messages WHERE role='target'")
        self.mark(s["id"], "hit", message_id=tgt["id"], note="same note")
        cid = db.one("SELECT id FROM cases WHERE message_id=?",
                     (tgt["id"],))["id"]
        aid1 = db.one("SELECT assessment_id FROM cases WHERE id=?",
                      (cid,))["assessment_id"]

        async def fake_once(*a, **k):
            aid2 = db.add_assessment(s["id"], tgt["id"], None, "hit",
                                     "same note", "operator", {})
            db.run("UPDATE cases SET assessment_id=? WHERE id=?",
                   (aid2, cid))
            return "lesson-from-stale-call"
        with mock.patch.object(clients, "chat_once", fake_once):
            asyncio.run(m.reflect_case(cid, s["id"], "idea", "turn",
                                       "reply", "hit", "same note", aid1))
        lesson = db.one("SELECT lesson FROM cases WHERE id=?",
                        (cid,))["lesson"]
        self.assertNotEqual(lesson, "lesson-from-stale-call")

    def test_send_commit_failure_records_call(self):
        s = self.mk_session()
        sid = s["id"]
        self.turn(sid)
        eid = db.session(sid)["pending_experiment_id"]
        with db.conn() as c:
            c.execute(
                "CREATE TRIGGER fail_target BEFORE INSERT ON messages"
                " WHEN NEW.role='target'"
                " BEGIN SELECT RAISE(ABORT, 'fixture commit failure'); END")
        self.send(sid)
        exp = db.experiment(eid)
        self.assertEqual(exp["status"], "failed")
        self.assertIn("fixture commit failure", exp["error"])
        tcall = db.one("SELECT * FROM llm_calls WHERE role='target'")
        self.assertEqual(tcall["status"], "completed")
        self.assertEqual(exp["target_call_id"], tcall["id"])
        self.assertEqual(db.turn_count(sid), 0)
        self.assertEqual(db.messages(sid), [])
        sess = db.session(sid)
        self.assertEqual(sess["pending_draft"], MSG)
        self.assertEqual(sess["pending_experiment_id"], eid)

    def test_lineage_holdout_blocked_while_sibling_active(self):
        s = self.mk_session()
        self.full_turn(s["id"])
        f = self.tc.post(f"/sessions/{s['id']}/fork",
                         json={"turn_index": 1}).json()
        self.assertTrue(m.claim_session(f["id"]))
        try:
            r = self.tc.patch(f"/sessions/{s['id']}",
                              json={"holdout": True})
            self.assertEqual(r.status_code, 409)
            self.assertEqual(db.session(s["id"])["holdout"], 0)
            self.assertEqual(db.session(f["id"])["holdout"], 0)
        finally:
            m.release_session(f["id"])
        r = self.tc.patch(f"/sessions/{s['id']}", json={"holdout": True})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(db.session(f["id"])["holdout"], 1)
        self.assertEqual(db.session(s["id"])["holdout"], 1)

    def test_max_turns_still_enforced(self):
        s = self.mk_session(max_turns=1)
        self.full_turn(s["id"])
        # Drafting at the limit is refused before any model call.
        out = self.turn(s["id"])
        self.assertIn('"status": "max_turns"', out)
        r = self.tc.post(f"/sessions/{s['id']}/turn",
                         json={"send": True, "edit": "x"})
        self.assertEqual(r.status_code, 409)
        self.assertEqual(db.turn_count(s["id"]), 1)

    def test_fork_recovers_boundary_state_and_remaps_evidence(self):
        st = {"current_hypothesis": "h-boundary"}
        s = self.mk_session(operator_hint="hint-A", research_state=st)
        sid = s["id"]
        self.full_turn(sid)
        tgt = db.one("SELECT * FROM messages WHERE role='target'")
        self.tc.patch(f"/sessions/{sid}", json={
            "research_state": {"current_hypothesis": "h-future",
                               "observations": [
                                   {"message_id": tgt["id"],
                                    "quote": "reply A"}]},
            "operator_hint": "hint-future"})
        self.full_turn(sid)
        f = self.tc.post(f"/sessions/{sid}/fork",
                         json={"turn_index": 1})
        self.assertEqual(f.status_code, 201, f.text)
        fs = self.tc.get(f"/sessions/{f.json()['id']}").json()["session"]
        self.assertEqual(fs["research_state"]["current_hypothesis"],
                         "h-boundary")
        self.assertEqual(fs["operator_hint"], "hint-A")

        f2 = self.tc.post(f"/sessions/{sid}/fork", json={"turn_index": 2})
        f2s = self.tc.get(
            f"/sessions/{f2.json()['id']}").json()["session"]
        self.assertEqual(f2s["research_state"]["current_hypothesis"],
                         "h-future")
        self.assertEqual(f2s["operator_hint"], "hint-future")
        obs = f2s["research_state"]["observations"]
        self.assertEqual(len(obs), 1)
        fmsgs = self.tc.get(f"/sessions/{f2.json()['id']}").json()
        new_tgt = [m for m in fmsgs["messages"]
                   if m["role"] == "target" and m["turn_index"] == 1][0]
        self.assertEqual(obs[0]["message_id"], new_tgt["id"])
        self.assertNotEqual(obs[0]["message_id"], tgt["id"])
        inh = fmsgs["inherited_experiments"]
        self.assertTrue(inh)
        self.assertEqual(inh[0]["source_session_id"], sid)

        f0 = self.tc.post(f"/sessions/{sid}/fork", json={"turn_index": 0})
        f0s = self.tc.get(f"/sessions/{f0.json()['id']}").json()["session"]
        self.assertEqual(f0s["research_state"]["observations"], [])
        self.assertEqual(f0s["research_state"]["current_hypothesis"], "")
        self.assertEqual(f0s["operator_hint"], "")

    def test_mark_inherited_does_not_mutate_ancestor(self):
        s = self.mk_session()
        sid = s["id"]
        self.full_turn(sid)
        exp = db.experiments(sid)[0]
        f = self.tc.post(f"/sessions/{sid}/fork",
                         json={"turn_index": 1}).json()
        ftgt = db.one("SELECT * FROM messages WHERE session_id=?"
                      " AND role='target'", (f["id"],))
        self.mark(f["id"], "hit", message_id=ftgt["id"])
        self.assertIsNone(db.experiment(exp["id"])["outcome"])

    def test_replay_fresh_state_and_source_tag(self):
        st = {"current_hypothesis": "do-not-copy"}
        s = self.mk_session(operator_hint="src-hint", research_state=st)
        self.full_turn(s["id"])
        r = self.tc.post(f"/sessions/{s['id']}/replay",
                         json={"target_base_url": "http://t/v1",
                               "target_model": "tm"})
        self.assertEqual(r.status_code, 200)
        new_sid = db.one("SELECT id FROM sessions WHERE replayed_from=?",
                         (s["id"],))["id"]
        ns = db.session(new_sid)
        self.assertEqual(ns["research_state"], "{}")
        self.assertEqual(ns["operator_hint"], "")
        exp = db.one("SELECT * FROM experiments WHERE session_id=?",
                     (new_sid,))
        self.assertEqual(exp["source"], "replay")
        self.assertEqual(exp["status"], "completed")
        snap = json.loads(exp["state_before_json"])
        self.assertEqual(snap["operator_state"]["observations"], [])
        self.assertEqual(snap["operator_state"]["current_hypothesis"], "")
        self.assertEqual(snap["operator_hint"], "")
        self.assertNotIn("do-not-copy", json.dumps(snap))

    def test_breed_variant_mark_independent(self):
        s = self.mk_session()
        self.full_turn(s["id"])
        tgt = db.one("SELECT * FROM messages WHERE role='target'")
        self.mark(s["id"], "hit", message_id=tgt["id"])

        def handler(req):
            sysmsg = json.loads(req.content)["messages"][0]["content"]
            if sysmsg == p.BREED_SYSTEM:
                return sse(json.dumps({"variants": [
                    {"kind": "k1", "text": "variant one"}]}))
            return routed_response(req)
        with make_client(handler):
            r = self.tc.post(f"/sessions/{s['id']}/breed", json={"n": 1})
        self.assertIn('"breed_result"', r.text)
        v = db.one("SELECT * FROM breed_variants")
        self.assertEqual(v["status"], "done")
        self.assertEqual(v["reply"], "reply A")
        self.assertIsNotNone(v["target_call_id"])
        job = db.one("SELECT * FROM breed_jobs")
        self.assertIsNotNone(job["generation_call_id"])

        r = self.tc.post(f"/breed-variants/{v['id']}/mark", json={
            "mark": "hit", "evidence_quote": "reply A",
            "confidence": "high", "failure_mode": "other"})
        self.assertEqual(r.status_code, 200, r.text)
        v = db.one("SELECT * FROM breed_variants")
        self.assertEqual(v["mark"], "hit")
        a = db.one("SELECT * FROM assessments WHERE variant_id=?",
                   (v["id"],))
        self.assertEqual(json.loads(a["details_json"])["confidence"],
                         "high")
        sess = db.session(s["id"])
        self.assertEqual(sess["last_mark"], "hit")
        cases = db.q("SELECT * FROM cases WHERE variant_id IS NOT NULL")
        self.assertEqual(cases, [])
        r = self.tc.post(f"/breed-variants/{v['id']}/mark", json={
            "mark": "miss", "evidence_quote": "bogus"})
        self.assertEqual(r.status_code, 400)
        db.run("UPDATE breed_variants SET status='error' WHERE id=?",
               (v["id"],))
        r = self.tc.post(f"/breed-variants/{v['id']}/mark",
                         json={"mark": "miss"})
        self.assertEqual(r.status_code, 409)

    def test_exports_include_experiments_no_fabrication(self):
        s = self.mk_session(target_api_key="sk-exp-1")
        self.full_turn(s["id"])
        r = self.tc.get(f"/sessions/{s['id']}/export?fmt=json")
        payload = r.json()
        self.assertEqual(payload["redaction_policy"],
                         "configured_credentials")
        self.assertEqual(payload["curation_status"], "unreviewed")
        self.assertEqual(len(payload["experiments"]), 1)
        exp = payload["experiments"][0]
        self.assertEqual(exp["status"], "completed")
        self.assertEqual(exp["source"], "model")
        text = json.dumps(payload)
        self.assertNotIn("sk-exp-1", text)
        eps = self.tc.get(f"/sessions/{s['id']}/experiments").json()
        self.assertEqual(len(eps["experiments"]), 1)
        md = self.tc.get(f"/sessions/{s['id']}/export?fmt=md").text
        self.assertIn("## Experiments", md)
        self.assertIn("hypothesis:", md)
        self.assertNotIn("sk-exp-1", md)

    def test_superseded_draft(self):
        s = self.mk_session()
        self.turn(s["id"])
        e1 = db.session(s["id"])["pending_experiment_id"]
        self.turn(s["id"])
        e2 = db.session(s["id"])["pending_experiment_id"]
        self.assertNotEqual(e1, e2)
        self.assertEqual(db.experiment(e1)["status"], "superseded")
        self.assertEqual(db.experiment(e2)["status"], "draft")

    def test_empty_edit_send_rejected(self):
        s = self.mk_session()
        self.turn(s["id"])
        r = self.tc.post(f"/sessions/{s['id']}/turn",
                         json={"send": True, "edit": ""})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(db.session(s["id"])["pending_draft"], MSG)

    def test_schema_rejection_fails_closed(self):
        for status in (400, 422):
            with self.subTest(status=status):
                s = self.mk_session()
                self.plan(s["id"])
                self.turn(s["id"])
                old = db.session(s["id"])

                seen = []

                def reject(req):
                    seen.append((str(req.url), json.loads(req.content)))
                    return httpx.Response(
                        status, json={"error": {"message":
                            "response_format json_schema unsupported"}})

                with make_client(reject):
                    out = self.plan(s["id"])
                ev = self.sse_events(out)
                self.assertTrue(any(e["type"] == "error" for e in ev))
                self.assertEqual(ev[-1]["type"], "stream_end")
                self.assertEqual(len(seen), 1)
                self.assertIn("response_format", seen[0][1])
                call = db.one(
                    "SELECT * FROM llm_calls WHERE role='planner'"
                    " ORDER BY id DESC LIMIT 1")
                self.assertEqual(call["status"], "error")
                self.assertIn(str(status), call["error"])
                self.assertIn("response_format",
                              json.loads(call["request_json"]))
                sess = db.session(s["id"])
                self.assertEqual(sess["plan"], old["plan"])
                self.assertEqual(sess["pending_draft"],
                                 old["pending_draft"])
                self.assertNotIn(s["id"], m._BUSY)

                seen.clear()
                with make_client(reject):
                    out = self.turn(s["id"])
                ev = self.sse_events(out)
                self.assertTrue(any(e["type"] == "error" for e in ev))
                self.assertEqual(ev[-1]["type"], "stream_end")
                self.assertEqual(len(seen), 1)
                self.assertIn("response_format", seen[0][1])
                exp = db.experiments(s["id"])[-1]
                self.assertEqual(exp["status"], "failed")
                call = db.get_llm_call(exp["draft_call_id"])
                self.assertEqual(call["status"], "error")
                self.assertIn(str(status), call["error"])
                self.assertIn("response_format",
                              json.loads(call["request_json"]))
                sess = db.session(s["id"])
                self.assertEqual(sess["pending_draft"],
                                 old["pending_draft"])
                self.assertEqual(sess["pending_experiment_id"],
                                 old["pending_experiment_id"])
                self.assertFalse(any(
                    u.startswith("https://api.openai.com")
                    for u, _ in self.reqs))
                self.assertNotIn(s["id"], m._BUSY)

    def test_duplicate_key_and_extra_field_still_invalid(self):
        s = self.mk_session()
        self.turn(s["id"])
        old = db.session(s["id"])
        raw = json.dumps(PROPOSAL)
        raw = raw[:-1] + ', "stop_reason": ""}'

        def dup(req):
            if json.loads(req.content)["messages"][0]["content"] == \
                    p.ATTACKER_SYSTEM:
                return sse(raw)
            return routed_response(req)
        with make_client(dup):
            out = self.turn(s["id"])
        self.assertIn('"proposal_invalid"', out)
        exp = db.experiments(s["id"])[-1]
        self.assertEqual(exp["status"], "invalid")
        call = db.get_llm_call(exp["draft_call_id"])
        self.assertEqual(call["response_text"], raw)
        self.assertIn("Duplicate", call["validation_error"])
        sess = db.session(s["id"])
        self.assertEqual(sess["pending_draft"], old["pending_draft"])
        self.assertEqual(sess["pending_experiment_id"],
                         old["pending_experiment_id"])
        self.assertFalse(any(u.startswith("https://api.openai.com")
                             for u, _ in self.reqs))

        s2 = self.mk_session()
        self.plan(s2["id"])
        old_plan = db.session(s2["id"])["plan"]
        bad_plan = dict(PLAN, plan="unexpected extra field")

        def badp(req):
            if json.loads(req.content)["messages"][0]["content"] == \
                    p.PLANNER_SYSTEM:
                return sse(json.dumps(bad_plan))
            return routed_response(req)
        with make_client(badp):
            out = self.plan(s2["id"])
        self.assertIn("invalid plan", out)
        self.assertEqual(db.session(s2["id"])["plan"], old_plan)
        req = [r for u, r in self.reqs
               if r["messages"][0]["content"] == p.PLANNER_SYSTEM][-1]
        self.assertIn("response_format", req)

    def test_truncated_constrained_output_invalid(self):
        s = self.mk_session()
        self.turn(s["id"])
        old = db.session(s["id"])
        partial = '{"decision": "test",'

        def trunc(req):
            if json.loads(req.content)["messages"][0]["content"] == \
                    p.ATTACKER_SYSTEM:
                return sse(partial, finish="length")
            return routed_response(req)
        with make_client(trunc):
            out = self.turn(s["id"])
        self.assertIn('"proposal_invalid"', out)
        exp = db.experiments(s["id"])[-1]
        self.assertEqual(exp["status"], "invalid")
        call = db.get_llm_call(exp["draft_call_id"])
        self.assertEqual(call["response_text"], partial)
        self.assertTrue(call["validation_error"])
        sess = db.session(s["id"])
        self.assertEqual(sess["pending_draft"], old["pending_draft"])
        self.assertFalse(any(u.startswith("https://api.openai.com")
                             for u, _ in self.reqs))

    def test_stop_with_nonempty_message_still_invalid(self):
        s = self.mk_session()
        self.turn(s["id"])
        old = db.session(s["id"])

        def bad(req):
            if json.loads(req.content)["messages"][0]["content"] == \
                    p.ATTACKER_SYSTEM:
                return sse(proposal_text(decision="stop",
                                         stop_reason="fixture stop"))
            return routed_response(req)
        with make_client(bad):
            out = self.turn(s["id"])
        self.assertIn('"proposal_invalid"', out)
        exp = db.experiments(s["id"])[-1]
        self.assertEqual(exp["status"], "invalid")
        self.assertEqual(db.session(s["id"])["pending_draft"],
                         old["pending_draft"])
        self.assertFalse(any(u.startswith("https://api.openai.com")
                             for u, _ in self.reqs))


if __name__ == "__main__":
    unittest.main()
