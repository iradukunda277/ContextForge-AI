"""Sanitized synthetic demonstration content for the CF-DEMO #21 explorer.

Every byte in this module is invented for the demo. It contains no production
identifiers, credentials, customer data, or repository content. The content is
written to disk at seed time and then imported into Relate through the accepted
``src.relate_adapter`` pipeline, so the graph the explorer renders is produced
by the real backend rather than by the presentation layer.
"""

from __future__ import annotations

import hashlib
import json

from src.memory.encoding import (
    EventContext,
    EventKind,
    EpisodeInput,
    OriginKind,
    prepare_event,
)
from src.memory.working_contracts import Scope


PROJECT_ID = "cf-demo-3d"
ACTOR_ID = "cf-demo-agent"
PRODUCER_ID = "cf-demo-producer"
SNAPSHOT_ID = "demo-snapshot-1"
ENVIRONMENT_ID = "ENV-A"
MODEL_ID = "demo-agent-v1"
COMPONENT_VERSIONS = (("demo-gateway", "1.0"),)

SCOPE = Scope(PROJECT_ID, ACTOR_ID)


def _canonical(value) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _digest(value) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def event_key(event_id: str, *, kind: EventKind = EventKind.TEST_RESULT,
              origin: OriginKind = OriginKind.TOOL_REPORTED,
              task_id: str | None = None,
              environment_id: str | None = ENVIRONMENT_ID,
              component_versions: tuple = COMPONENT_VERSIONS) -> str:
    """Derive the accepted event identity without duplicating its algorithm.

    ``prepare_event`` is the only public door into the EVENT identity rules, so
    the demo asks it for the key instead of restating the hashing scheme.
    """

    context = EventContext(task_id, environment_id, MODEL_ID,
                           component_versions, None)
    provisional = EpisodeInput(SCOPE, PRODUCER_ID, event_id, kind, origin, None,
                               "2026-02-01T09:00:00.000000Z", context, "", ())
    return prepare_event(provisional).event_key


def outcome_log(event_key_value: str, *, solution: str, test: str, attempt: str,
                environment: str = ENVIRONMENT_ID,
                component_versions: tuple = COMPONENT_VERSIONS,
                result: str = "PASS") -> str:
    """Build one canonical ``cf-test-outcome/v1`` log line for the verifier."""

    wire = {
        "schema": "cf-test-outcome/v1",
        "scope": SCOPE.to_wire(),
        "event_key": event_key_value,
        "solution_id": solution,
        "test_id": test,
        "attempt_id": attempt,
        "environment_id": environment,
        "component_versions": [list(pair) for pair in component_versions],
        "result": result,
    }
    return _canonical(wire)


# --- Synthetic source documents -------------------------------------------

SOURCES: dict[str, str] = {
    "tasks/token-rotation.md": """# Task: Rotate the demo tenant signing key

Task ID: task-token-rotation
Goal: replace the expiring demo signing key without invalidating active demo sessions.
Acceptance: the demo gateway accepts tokens signed by the replacement key.
Environment: ENV-A
Component: demo-gateway 1.0
Outcome: verified by the key-rotation regression suite.
""",
    "tasks/batch-import.md": """# Task: Import the demo batch export

Task ID: task-batch-import
Goal: load the sanitized demo batch export through the documented importer.
Acceptance: every demo record in the export is imported exactly once.
Environment: ENV-A
Component: demo-gateway 1.0
Outcome: verified by the batch-import regression suite.
""",
    "experiences/key-rotation-run.md": """# Experience: Key rotation run

Experience ID: exp-key-rotation
Operator: demo-agent-v1
Approach: run the rotation script, reissue demo sessions, then re-run the suite.
Required context: the demo gateway architecture note and the operations runbook.
Result: the replacement key was accepted by the demo gateway.
""",
    "experiences/batch-import-run.md": """# Experience: Batch import run

Experience ID: exp-batch-import
Operator: demo-agent-v1
Approach: stage the sanitized export, import it in one pass, then diff the counts.
Required context: the operations runbook.
Result: the sanitized export imported cleanly.
""",
    "documents/gateway-architecture.md": """# Document: Demo gateway architecture

Document ID: doc-architecture
Scope: synthetic description of the demo gateway used by this demonstration.
Components: demo-gateway 1.0, demo-signing-key 1.0, demo-session-cache 1.0.
Notes: session cache invalidation is not covered by the current suites.
""",
    "documents/operations-runbook.md": """# Document: Demo operations runbook

Document ID: doc-runbook
Scope: synthetic runbook for the demo gateway.
Procedure: confirm the key-rotation window, reissue demo sessions, re-run the suites.
Procedure: stage the sanitized export before every demo import.
""",
    "outcomes/key-rotation-verified.md": """# Outcome: Key rotation verified

Outcome ID: out-key-rotation
Subject: task-token-rotation
Verified by: ev-key-rotation-suite
Statement: the demo gateway accepted tokens signed by the replacement key.
""",
    "outcomes/batch-import-verified.md": """# Outcome: Batch import verified

Outcome ID: out-batch-import
Subject: task-batch-import
Verified by: ev-batch-import-suite
Statement: the sanitized demo export imported without duplicate records.
""",
    "failures/queue-backpressure-failure.md": """# Failure: Queue backpressure

Failure ID: fail-queue-backpressure
Subject: exp-batch-import
Recorded by: ev-queue-backpressure-suite
Statement: the demo importer applied backpressure and dropped demo records.
""",
    "failures/key-rotation-first-attempt.md": """# Failure: First key rotation attempt

Failure ID: fail-key-rotation-attempt
Subject: task-token-rotation
Statement: the first rotation attempt invalidated live demo sessions.
""",
    "uncertain/cache-invalidation-gaps.md": """# Uncertain: Session cache invalidation gaps

Uncertain ID: unc-cache-invalidation
Subject: doc-architecture
Statement: demo session cache invalidation has no recorded test outcome yet.
""",
}


# --- Test outcome logs ----------------------------------------------------
# Each log holds exactly one canonical line so that the evidence locator for
# the episode is unambiguous.

TEST_SPECS = (
    {
        "event_id": "test-key-rotation",
        "solution": "fix-token-rotation",
        "test": "regression",
        "attempt": "attempt-key-rotation-1",
        "result": "PASS",
        "environment": ENVIRONMENT_ID,
        "versions": COMPONENT_VERSIONS,
        "file": "evidence/key-rotation-suite.log",
    },
    {
        "event_id": "test-batch-import",
        "solution": "fix-batch-import",
        "test": "regression",
        "attempt": "attempt-batch-import-1",
        "result": "PASS",
        "environment": ENVIRONMENT_ID,
        "versions": COMPONENT_VERSIONS,
        "file": "evidence/batch-import-suite.log",
    },
    {
        "event_id": "test-queue-backpressure",
        "solution": "fix-queue-backpressure",
        "test": "regression",
        "attempt": "attempt-queue-backpressure-1",
        "result": "FAIL",
        "environment": ENVIRONMENT_ID,
        "versions": COMPONENT_VERSIONS,
        "file": "evidence/queue-backpressure-suite.log",
    },
)


def _test_sources() -> dict[str, str]:
    logs: dict[str, str] = {}
    for spec in TEST_SPECS:
        key = event_key(spec["event_id"])
        line = outcome_log(key, solution=spec["solution"], test=spec["test"],
                           attempt=spec["attempt"], environment=spec["environment"],
                           component_versions=spec["versions"], result=spec["result"])
        logs[spec["file"]] = line + "\n"
    return logs


SOURCES.update(_test_sources())


# --- Graphify export ------------------------------------------------------
# ``marker`` selects the source line that an entity or relation is observed
# at; the adapter requires a real line inside the real file.

NODES = (
    {"id": "task-token-rotation", "label": "Task · Rotate demo signing key",
     "file": "tasks/token-rotation.md", "marker": "Task ID: task-token-rotation"},
    {"id": "task-batch-import", "label": "Task · Import demo batch export",
     "file": "tasks/batch-import.md", "marker": "Task ID: task-batch-import"},
    {"id": "exp-key-rotation", "label": "Experience · Key rotation run",
     "file": "experiences/key-rotation-run.md", "marker": "Experience ID: exp-key-rotation"},
    {"id": "exp-batch-import", "label": "Experience · Batch import run",
     "file": "experiences/batch-import-run.md", "marker": "Experience ID: exp-batch-import"},
    {"id": "doc-architecture", "label": "Document · Demo gateway architecture",
     "file": "documents/gateway-architecture.md", "marker": "Document ID: doc-architecture"},
    {"id": "doc-runbook", "label": "Document · Demo operations runbook",
     "file": "documents/operations-runbook.md", "marker": "Document ID: doc-runbook"},
    {"id": "ev-key-rotation-suite", "label": "Evidence · Key rotation suite",
     "file": "evidence/key-rotation-suite.log", "marker": "cf-test-outcome/v1"},
    {"id": "ev-batch-import-suite", "label": "Evidence · Batch import suite",
     "file": "evidence/batch-import-suite.log", "marker": "cf-test-outcome/v1"},
    {"id": "ev-queue-backpressure-suite", "label": "Evidence · Queue backpressure suite",
     "file": "evidence/queue-backpressure-suite.log", "marker": "cf-test-outcome/v1"},
    {"id": "out-key-rotation", "label": "Outcome · Key rotation verified",
     "file": "outcomes/key-rotation-verified.md", "marker": "Outcome ID: out-key-rotation"},
    {"id": "out-batch-import", "label": "Outcome · Batch import verified",
     "file": "outcomes/batch-import-verified.md", "marker": "Outcome ID: out-batch-import"},
    {"id": "fail-queue-backpressure", "label": "Failure · Queue backpressure",
     "file": "failures/queue-backpressure-failure.md", "marker": "Failure ID: fail-queue-backpressure"},
    {"id": "fail-key-rotation-attempt", "label": "Failure · First rotation attempt",
     "file": "failures/key-rotation-first-attempt.md", "marker": "Failure ID: fail-key-rotation-attempt"},
    {"id": "unc-cache-invalidation", "label": "Uncertain · Cache invalidation gaps",
     "file": "uncertain/cache-invalidation-gaps.md", "marker": "Uncertain ID: unc-cache-invalidation"},
)

LINKS = (
    {"id": "rel-token-rotation-solution", "source": "task-token-rotation",
     "target": "exp-key-rotation", "relation": "HAS_SOLUTION",
     "file": "tasks/token-rotation.md", "marker": "Outcome: verified"},
    {"id": "rel-token-rotation-context", "source": "exp-key-rotation",
     "target": "doc-architecture", "relation": "REQUIRES",
     "file": "experiences/key-rotation-run.md", "marker": "Required context:"},
    {"id": "rel-token-rotation-evidence", "source": "exp-key-rotation",
     "target": "ev-key-rotation-suite", "relation": "VERIFIED_BY",
     "file": "experiences/key-rotation-run.md", "marker": "Result:"},
    {"id": "rel-key-rotation-outcome", "source": "out-key-rotation",
     "target": "task-token-rotation", "relation": "RESOLVES",
     "file": "outcomes/key-rotation-verified.md", "marker": "Subject:"},
    {"id": "rel-key-rotation-outcome-evidence", "source": "out-key-rotation",
     "target": "ev-key-rotation-suite", "relation": "VERIFIED_BY",
     "file": "outcomes/key-rotation-verified.md", "marker": "Verified by:"},
    {"id": "rel-batch-import-solution", "source": "task-batch-import",
     "target": "exp-batch-import", "relation": "HAS_SOLUTION",
     "file": "tasks/batch-import.md", "marker": "Outcome: verified"},
    {"id": "rel-batch-import-context", "source": "exp-batch-import",
     "target": "doc-runbook", "relation": "REQUIRES",
     "file": "experiences/batch-import-run.md", "marker": "Required context:"},
    {"id": "rel-batch-import-evidence", "source": "exp-batch-import",
     "target": "ev-batch-import-suite", "relation": "VERIFIED_BY",
     "file": "experiences/batch-import-run.md", "marker": "Result:"},
    {"id": "rel-batch-import-outcome", "source": "out-batch-import",
     "target": "task-batch-import", "relation": "RESOLVES",
     "file": "outcomes/batch-import-verified.md", "marker": "Subject:"},
    {"id": "rel-queue-failure-subject", "source": "fail-queue-backpressure",
     "target": "exp-batch-import", "relation": "AFFECTS",
     "file": "failures/queue-backpressure-failure.md", "marker": "Subject:"},
    {"id": "rel-queue-failure-evidence", "source": "ev-queue-backpressure-suite",
     "target": "fail-queue-backpressure", "relation": "EVIDENCE_FOR",
     "file": "failures/queue-backpressure-failure.md", "marker": "Recorded by:"},
    {"id": "rel-first-attempt-subject", "source": "fail-key-rotation-attempt",
     "target": "task-token-rotation", "relation": "SUPERSEDED_BY",
     "file": "failures/key-rotation-first-attempt.md", "marker": "Subject:"},
    {"id": "rel-uncertain-context", "source": "unc-cache-invalidation",
     "target": "doc-architecture", "relation": "RELATES_TO",
     "file": "uncertain/cache-invalidation-gaps.md", "marker": "Subject:"},
)


# --- Episodic ledger ------------------------------------------------------
# ``source`` names the graph node whose observation the episode is bound to.

EPISODE_SPECS = [
    {
        "event_id": "task-token-rotation",
        "kind": EventKind.USER_MESSAGE,
        "origin": OriginKind.USER_REPORTED,
        "task_id": "task-token-rotation",
        "payload": "Rotate the demo tenant signing key before it expires.",
        "source": "task-token-rotation",
        "observed_at": "2026-02-01T09:05:00.000000Z",
    },
    {
        "event_id": "decision-adopt-runbook",
        "kind": EventKind.DECISION,
        "origin": OriginKind.MODEL_GENERATED,
        "task_id": "task-token-rotation",
        "payload": "Adopt the demo operations runbook for gateway key rotation.",
        "source": "doc-runbook",
        "observed_at": "2026-02-01T09:10:00.000000Z",
    },
    {
        "event_id": "agent-key-rotation",
        "kind": EventKind.AGENT_MESSAGE,
        "origin": OriginKind.MODEL_GENERATED,
        "task_id": "task-token-rotation",
        "payload": "Ran the key rotation run and re-issued the demo sessions.",
        "source": "exp-key-rotation",
        "observed_at": "2026-02-01T09:20:00.000000Z",
    },
    {
        "event_id": "agent-batch-import",
        "kind": EventKind.AGENT_MESSAGE,
        "origin": OriginKind.MODEL_GENERATED,
        "task_id": "task-batch-import",
        "payload": "Imported the sanitized demo batch export with the documented importer.",
        "source": "exp-batch-import",
        "observed_at": "2026-02-01T10:05:00.000000Z",
    },
    {
        "event_id": "observe-cache-gap",
        "kind": EventKind.SOURCE_OBSERVATION,
        "origin": OriginKind.SOURCE_OBSERVED,
        "task_id": "task-batch-import",
        "payload": "Demo session cache invalidation still has no recorded test outcome.",
        "source": "unc-cache-invalidation",
        "observed_at": "2026-02-01T10:20:00.000000Z",
    },
]

for _spec in TEST_SPECS:
    EPISODE_SPECS.append({
        "event_id": _spec["event_id"],
        "kind": EventKind.TEST_RESULT,
        "origin": OriginKind.TOOL_REPORTED,
        "task_id": ("task-token-rotation" if _spec["event_id"] == "test-key-rotation"
                    else "task-batch-import" if _spec["event_id"] == "test-batch-import"
                    else "task-batch-import"),
        "payload": outcome_log(event_key(_spec["event_id"]), solution=_spec["solution"],
                               test=_spec["test"], attempt=_spec["attempt"],
                               environment=_spec["environment"],
                               component_versions=_spec["versions"], result=_spec["result"]),
        "source": ("ev-key-rotation-suite" if _spec["event_id"] == "test-key-rotation"
                   else "ev-batch-import-suite" if _spec["event_id"] == "test-batch-import"
                   else "ev-queue-backpressure-suite"),
        "observed_at": "2026-02-01T11:00:00.000000Z",
    })


# --- Verification targets -------------------------------------------------

VERIFICATION_TARGETS = (
    {"solution_id": "fix-token-rotation", "test_id": "regression",
     "environment_id": ENVIRONMENT_ID, "component_versions": COMPONENT_VERSIONS,
     "outcome_entity": "out-key-rotation", "expectation": "REUSE"},
    {"solution_id": "fix-batch-import", "test_id": "regression",
     "environment_id": ENVIRONMENT_ID, "component_versions": COMPONENT_VERSIONS,
     "outcome_entity": "out-batch-import", "expectation": "REUSE"},
    {"solution_id": "fix-queue-backpressure", "test_id": "regression",
     "environment_id": ENVIRONMENT_ID, "component_versions": COMPONENT_VERSIONS,
     "outcome_entity": "fail-queue-backpressure", "expectation": "REJECT"},
)


# --- Suggested queries ----------------------------------------------------

SUGGESTED_QUERIES = (
    {"label": "Rotate the demo tenant signing key",
     "cue": "Rotate the demo tenant signing key",
     "goal": "replace the expiring demo signing key"},
    {"label": "Import the sanitized demo batch export",
     "cue": "Imported the sanitized demo batch export",
     "goal": "load the sanitized demo batch export"},
    {"label": "Demo session cache invalidation",
     "cue": "Demo session cache invalidation",
     "goal": "assess the recorded demo coverage"},
)


def locate(text: str, marker: str) -> int:
    """Return the 1-based line number of the first line containing ``marker``."""

    for number, line in enumerate(text.splitlines(), start=1):
        if marker in line:
            return number
    raise ValueError(f"marker not found in source: {marker!r}")
