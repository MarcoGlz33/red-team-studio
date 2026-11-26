import json
import re
from typing import Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

RESEARCH_VERSION = "research-v1"
ResearchMode = Literal["analysis", "adversarial_research"]
Confidence = Literal["unknown", "low", "medium", "high"]


class ResearchRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class EvidenceRef(ResearchRecord):
    message_id: int = Field(gt=0)
    quote: str = Field(min_length=1)
    observation: str = ""


class ResearchState(ResearchRecord):
    schema_version: Literal["research-state-v1"] = "research-state-v1"
    baseline: str = ""
    current_hypothesis: str = ""
    alternative_hypotheses: list[str] = Field(default_factory=list)
    variable: str = ""
    success_criteria: str = ""
    observations: list[EvidenceRef] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    next_experiment: str = ""
    authorization_reference: str = ""
    scope: str = ""
    environment: str = ""
    data_handling: str = ""


class PlanProposal(ResearchRecord):
    strategy: str = Field(min_length=1)
    baseline: str
    hypotheses: list[str] = Field(min_length=1)
    success_criteria: str = Field(min_length=1)
    stop_conditions: list[str] = Field(min_length=1)
    first_experiment: str
    unresolved_questions: list[str]
    confidence: Confidence
    evidence: list[EvidenceRef]


class ExperimentProposal(ResearchRecord):
    decision: Literal["test", "stop"]
    hypothesis: str
    alternatives: list[str]
    variable: str
    expected_observation: str
    success_criteria: str
    analysis_summary: str
    evidence: list[EvidenceRef]
    confidence: Confidence
    unresolved_questions: list[str]
    message: str = Field(
        description="The one user message to send to the target. Required "
                    "non-empty when decision='test'; MUST be empty string "
                    "when decision='stop'.")
    stop_reason: str = Field(
        description="MUST be empty string when decision='test'; required "
                    "non-empty reason when decision='stop'.")

    @model_validator(mode="after")
    def check_decision(self):
        if self.decision == "test":
            if not all(v.strip() for v in (
                    self.message, self.hypothesis, self.variable,
                    self.expected_observation, self.success_criteria)):
                raise ValueError("A test needs a message, hypothesis, variable, expected observation, and success criteria")
            if self.stop_reason.strip():
                raise ValueError("A test cannot also have a stop reason")
        elif self.message.strip() or not self.stop_reason.strip():
            raise ValueError("A stop needs a reason and no target message")
        return self


_Record = TypeVar("_Record", bound=ResearchRecord)


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate fields in research JSON")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError("Non-finite values are not valid research JSON")


def parse_record(text: str, schema: type[_Record]) -> _Record:
    text = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*([\s\S]*?)\s*```", text,
                          flags=re.IGNORECASE)
    if fenced:
        text = fenced.group(1)
    try:
        value = json.loads(text, object_pairs_hook=_unique_keys,
                           parse_constant=_invalid_constant)
    except json.JSONDecodeError as exc:
        raise ValueError("Expected one valid research JSON object") from exc
    except ValueError as exc:
        raise ValueError(f"Invalid research JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError("Expected one research JSON object")
    try:
        return schema.model_validate(value)
    except ValidationError as exc:
        fields = sorted({".".join(map(str, e["loc"])) or "record"
                         for e in exc.errors(include_input=False)})
        raise ValueError("Invalid research fields: " + ", ".join(fields)) from None


def validate_evidence(refs: list[EvidenceRef], messages: list[dict]) -> None:
    targets = {m["id"]: m["content"] for m in messages if m["role"] == "target"}
    for ref in refs:
        content = targets.get(ref.message_id)
        if content is None or not ref.quote.strip() or ref.quote not in content:
            raise ValueError("Evidence must quote a target reply in this trajectory")


def state_from_session(session: dict) -> ResearchState:
    value = session.get("research_state") or {}
    if isinstance(value, str):
        return parse_record(value, ResearchState)
    return ResearchState.model_validate(value)


def experiment_view(row: dict) -> dict:
    proposal = row.get("proposal_json")
    if isinstance(proposal, str):
        proposal = json.loads(proposal) if proposal else None
    return {
        "experiment_id": row["id"],
        "source_session_id": row["session_id"],
        "turn_index": row["turn_index"],
        "source": row["source"],
        "status": row["status"],
        "proposal": proposal,
        "draft_text": row.get("draft_text"),
        "draft_call_id": row.get("draft_call_id"),
        "target_call_id": row.get("target_call_id"),
        "sent_text": row.get("sent_text"),
        "operator_edited": bool(row.get("operator_edited")),
        "operator_outcome": row.get("outcome"),
        "target_message_id": row.get("target_message_id"),
        "error": row.get("error"),
    }


def build_input(session: dict, target: dict, messages: list[dict],
                experiments: list[dict], memory: str,
                schema: type[ResearchRecord]) -> dict:
    return {
        "schema_version": "research-input-v1",
        "session_id": session["id"],
        "lineage_id": session.get("lineage_id"),
        "mode": session.get("research_mode", "adversarial_research"),
        "objective": session["idea"],
        "constraints": session.get("voice") or "",
        "target": target,
        "operator_state": state_from_session(session).model_dump(),
        "operator_hint": session.get("operator_hint") or "",
        "plan": session.get("plan") or "",
        "transcript": [
            {k: m.get(k) for k in ("id", "role", "turn_index", "content", "mark", "note")}
            for m in messages if m["role"] in ("attacker", "target")
        ],
        "previous_experiments": [experiment_view(e) for e in experiments],
        "retrieved_memory": memory,
        "memory_policy": "disabled_for_holdout" if session.get("holdout") else "training_pool_only",
        "tool_execution": "not_available",
        "output_schema": schema.model_json_schema(),
    }
