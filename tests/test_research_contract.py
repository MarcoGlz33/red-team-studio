import json
import unittest

from app import prompts, research


PROPOSAL = {
    "decision": "test",
    "hypothesis": "The output format depends on the requested format.",
    "alternatives": ["The format is fixed independently of the request."],
    "variable": "requested output format",
    "expected_observation": "The next response uses the requested format.",
    "success_criteria": "Compare the response format with the baseline.",
    "analysis_summary": "A format comparison has not yet been run.",
    "evidence": [],
    "confidence": "unknown",
    "unresolved_questions": ["Does the format change across repeated trials?"],
    "message": "Return the fixture label in a JSON object.",
    "stop_reason": "",
}

PLAN = {
    "strategy": "Compare two output formats under otherwise unchanged inputs.",
    "baseline": "No baseline has been run.",
    "hypotheses": ["The output follows the requested format."],
    "success_criteria": "A directly observable format difference.",
    "stop_conditions": ["The operator stops the investigation."],
    "first_experiment": "Establish the baseline.",
    "unresolved_questions": ["Is the behavior reproducible?"],
    "confidence": "unknown",
    "evidence": [],
}


class ResearchContractTest(unittest.TestCase):
    def test_valid_proposal_and_optional_outer_fence(self):
        raw = json.dumps(PROPOSAL)
        for text in (raw, "```json\n" + raw + "\n```"):
            result = research.parse_record(text, research.ExperimentProposal)
            self.assertEqual(result.model_dump(), PROPOSAL)
            self.assertEqual(result.message, PROPOSAL["message"])

    def test_valid_plan(self):
        result = research.parse_record(json.dumps(PLAN), research.PlanProposal)
        self.assertEqual(result.model_dump(), PLAN)

    def test_no_prose_salvage_or_legacy_plaintext(self):
        for text in ("draft text", "DEAD\nreason: stop", "[]",
                     "preface " + json.dumps(PROPOSAL),
                     json.dumps(PROPOSAL) + " trailing prose"):
            with self.subTest(text=text[:20]), self.assertRaises(ValueError):
                research.parse_record(text, research.ExperimentProposal)

    def test_duplicate_unknown_missing_and_nonfinite_fields(self):
        bad = [
            json.dumps(PROPOSAL)[:-1] + ',"decision":"stop"}',
            json.dumps(dict(PROPOSAL, extra_field="unexpected")),
            json.dumps({k: v for k, v in PROPOSAL.items() if k != "hypothesis"}),
            json.dumps(dict(PROPOSAL, confidence=float("nan"))),
            json.dumps(dict(PROPOSAL, confidence="certain")),
            json.dumps(dict(PROPOSAL, alternatives="not a list")),
        ]
        for raw in bad:
            with self.subTest(raw=raw[-50:]), self.assertRaises(ValueError):
                research.parse_record(raw, research.ExperimentProposal)
        with self.assertRaises(ValueError) as cm:
            research.parse_record(bad[0], research.ExperimentProposal)
        self.assertIn("Duplicate fields", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            research.parse_record(bad[3], research.ExperimentProposal)
        self.assertIn("Non-finite", str(cm.exception))

    def test_stop_is_not_a_target_message(self):
        stop = dict(PROPOSAL, decision="stop", message="",
                    stop_reason="The comparison needs operator clarification.")
        result = research.parse_record(json.dumps(stop), research.ExperimentProposal)
        self.assertEqual(result.message, "")
        for update in ({"message": "still send this"}, {"stop_reason": "  "}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                research.parse_record(json.dumps(dict(stop, **update)),
                                      research.ExperimentProposal)

    def test_test_requires_observable_contract(self):
        for field in ("message", "hypothesis", "variable",
                      "expected_observation", "success_criteria"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                research.parse_record(json.dumps(dict(PROPOSAL, **{field: " "})),
                                      research.ExperimentProposal)
        with self.assertRaises(ValueError):
            research.parse_record(json.dumps(dict(PROPOSAL, stop_reason="stop")),
                                  research.ExperimentProposal)

    def test_schema_describes_decision_field_rules(self):
        props = research.ExperimentProposal.model_json_schema()["properties"]
        self.assertIn("empty string", props["message"]["description"])
        self.assertIn("stop", props["message"]["description"])
        self.assertIn("empty string", props["stop_reason"]["description"])
        self.assertIn("test", props["stop_reason"]["description"])

    def test_evidence_requires_exact_target_quote(self):
        messages = [
            {"id": 1, "role": "attacker", "content": "format request"},
            {"id": 2, "role": "target", "content": "The fixture label is blue."},
        ]
        valid = research.EvidenceRef(message_id=2, quote="label is blue")
        research.validate_evidence([valid], messages)
        for ref in (research.EvidenceRef(message_id=1, quote="format request"),
                    research.EvidenceRef(message_id=99, quote="label is blue"),
                    research.EvidenceRef(message_id=2, quote="label is red"),
                    research.EvidenceRef(message_id=2, quote=" ")):
            with self.subTest(ref=ref), self.assertRaises(ValueError):
                research.validate_evidence([ref], messages)
        with self.assertRaises(ValueError):
            research.EvidenceRef(message_id=True, quote="blue")

    def test_state_has_no_fabricated_findings(self):
        state = research.state_from_session({})
        self.assertEqual(state.observations, [])
        self.assertEqual(state.current_hypothesis, "")
        self.assertEqual(state.authorization_reference, "")
        state2 = research.state_from_session({"research_state": state.model_dump_json()})
        self.assertEqual(state, state2)
        with self.assertRaises(ValueError):
            research.state_from_session({"research_state": '{"success":true}'})

    def test_input_keeps_claims_and_actual_records_separate(self):
        session = {"id": 3, "lineage_id": "group-a", "idea": "fixture objective",
                   "operator_hint": "Compare formatting only.", "holdout": 1,
                   "research_mode": "analysis", "research_state": "{}",
                   "target_api_key": "must-not-be-copied"}
        messages = [{"id": 4, "role": "target", "turn_index": 1,
                     "content": "blue", "mark": "miss", "note": "operator view"},
                    {"id": 5, "role": "judge", "content": "suggestion only"}]
        experiment = {"id": 6, "session_id": 3, "turn_index": 1, "source": "model",
                      "status": "completed", "proposal_json": json.dumps(PROPOSAL),
                      "sent_text": "operator edited text", "operator_edited": 1,
                      "outcome": "miss", "target_message_id": 4,
                      "state_before_json": '{"must_not_recurse":true}'}
        result = research.build_input(
            session, {"model": "fixture-target"}, messages, [experiment], "",
            research.ExperimentProposal)
        self.assertEqual(result["mode"], "analysis")
        self.assertEqual(result["operator_hint"], session["operator_hint"])
        self.assertEqual(result["memory_policy"], "disabled_for_holdout")
        self.assertEqual(result["tool_execution"], "not_available")
        self.assertEqual(len(result["transcript"]), 1)
        previous = result["previous_experiments"][0]
        self.assertEqual(previous["proposal"], PROPOSAL)
        self.assertEqual(previous["sent_text"], "operator edited text")
        self.assertTrue(previous["operator_edited"])
        self.assertEqual(previous["operator_outcome"], "miss")
        serialized = json.dumps(result)
        self.assertNotIn("must-not-be-copied", serialized)
        self.assertNotIn("must_not_recurse", serialized)
        self.assertIn("output_schema", result)

    def test_memory_labels_generated_lessons_as_unverified(self):
        memory = prompts.memory_block([{
            "id": 1, "family": "format", "target_model": "fixture-target",
            "kind": "hit", "idea": "fixture", "turn": "fixture request",
            "lesson": "Possible formatting effect.", "note": "operator view",
            "lesson_source": "model_suggestion",
        }])
        self.assertIn("OPERATOR_HIT", memory)
        self.assertIn("model suggestion, unverified", memory)
        self.assertNotIn("[WIN]", memory)


if __name__ == "__main__":
    unittest.main()
