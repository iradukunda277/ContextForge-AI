"""Persistent checkpoint TDD: immutable agenda, exact retry and optimistic CAS."""

import tempfile
import unittest
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace

import relate
from unittest import mock

from src.evidence_archive import EvidenceArchive
from src.relate_adapter import import_graph
from src.snapshot_membership import snapshot_nodes
from src.memory.working_contracts import (
    Scope, TaskKey, ContextKey, BudgetSpec, BudgetUnit, CandidateKey,
    OccurrenceRef, OccurrenceKind, EvidenceKey, LocatorKind, PriorityTier,
    FocusState, Integrity, Applicability, ErrorCode, WorkingMemoryError,
)
from src.memory.encoding import EventSource, EpisodeInput, EventContext, EventKind, OriginKind
from src.memory.episode_store import capture_view, append_episode
from src.memory.context_budget import pack
from src.memory.verification import (
    Attribution, SourceCheck, SourceIntegrity, VerificationTarget,
)
from src.memory.verification_store import (
    CaptureBinding, CapturePolicy, verify_from_store,
)
from src.memory.checkpoint_contracts import (
    Agenda, CheckpointOp, CheckpointRequest, FocusBinding, FocusAdmission,
    CheckpointError, CheckpointErrorCode,
)
from src.memory.checkpoint_store import (
    CheckpointReceipt, ResumeResult, TaskCheckpoint, commit_checkpoint,
    get_checkpoint, resume, validate_current_pack,
)


class CheckpointStoreTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name).resolve()
        source = root / "source"
        self.source = source
        source.mkdir()
        (source / "a.txt").write_bytes(b"a\r\n")
        archive = root / "archive"
        archive.mkdir()
        self.archive = EvidenceArchive(archive)
        self.db_path = root / "db.rl"
        self.db = relate.connect(str(self.db_path))
        self.addCleanup(lambda: self.db.close())
        self.scope = Scope("project", "actor")
        import_graph(
            self.db,
            {"nodes": [{"id": "a", "label": "A", "source_file": "a.txt", "source_location": "L1"}],
             "links": []},
            project_id="project", snapshot_id="snapshot",
            source_root=source, archive=self.archive,
        )
        self.task = TaskKey(self.scope, "task")
        self.context = ContextKey(self.task, "goal-1", "snapshot", "epoch-1")
        self.view = capture_view(
            self.db, self.archive, scope=self.scope, expected_head="snapshot",
        )
        self.target = VerificationTarget(self.scope, "solution", "test", "prod", (("engine", "1"),))
        self.agenda = Agenda(
            self.context, self.view, self.target, "", "goal",
            0, "", "safe-boundary",
        )
        self.policy = CapturePolicy(self.scope, ())

    def request(self, version=0):
        return CheckpointRequest(
            self.task, version, CheckpointOp.START if version == 0 else CheckpointOp.ADVANCE,
            agenda=self.agenda if version == 0 else None,
            next_step="" if version else None,
            boundary_id="next-boundary" if version else None,
        )

    def checkpoint_key(self, version):
        wire = json.dumps(
            ["task-checkpoint/v1", self.task.to_wire(), version],
            ensure_ascii=True, sort_keys=True, separators=(",", ":"),
        )
        return hashlib.sha256(wire.encode("utf-8")).hexdigest()

    @staticmethod
    def canonical(value):
        return json.dumps(
            value, ensure_ascii=True, sort_keys=True,
            separators=(",", ":"), allow_nan=False,
        )

    def fingerprint(self):
        nodes = [dict(row) for row in self.db.execute(
            "MATCH (n) RETURN id(n) AS id,labels(n) AS labels,properties(n) AS props",
        ).fetchall()]
        edges = [dict(row) for row in self.db.execute(
            "MATCH (a)-[r]->(b) RETURN id(a) AS source,id(b) AS target,"
            "type(r) AS type,properties(r) AS props",
        ).fetchall()]
        archived = sorted(
            (
                str(path.relative_to(self.archive.root)),
                hashlib.sha256(path.read_bytes()).hexdigest(),
            )
            for path in self.archive.root.rglob("*")
            if path.is_file()
        )
        return hashlib.sha256(self.canonical([
            sorted(nodes, key=lambda row: row["id"]),
            sorted(edges, key=lambda row: (row["source"], row["target"], row["type"])),
            archived,
        ]).encode("utf-8")).hexdigest()

    def put_recorded_tests(self, event_ids, *, snapshot="verified", result="PASS",
                           source_ref_count=1):
        nodes = []
        test_logs = {}
        for event_id in event_ids:
            event_result = result.get(event_id, "PASS") if isinstance(result, dict) else result
            event_key = hashlib.sha256(self.canonical([
                "cf-event/v1", self.scope.to_wire(), "resume-agent", event_id,
            ]).encode("utf-8")).hexdigest()
            log = {
                "schema": "cf-test-outcome/v1",
                "scope": self.scope.to_wire(),
                "event_key": event_key,
                "solution_id": "solution",
                "test_id": "test",
                "attempt_id": event_id,
                "environment_id": "prod",
                "component_versions": [["engine", "1"]],
                "result": event_result,
            }
            filename = event_id + ".jsonl"
            raw = (self.canonical(log) + "\n").encode("utf-8")
            (self.source / filename).write_bytes(raw)
            nodes.extend({
                "id": f"{event_id}-{index}", "label": event_id,
                "source_file": filename, "source_location": "L1",
            } for index in range(source_ref_count))
            test_logs[event_id] = (event_key, raw)
        import_graph(
            self.db, {"nodes": nodes, "links": []},
            project_id=self.scope.project_id, snapshot_id=snapshot,
            source_root=self.source, archive=self.archive, mode="FULL",
        )
        members = {row["id"]: row for row in snapshot_nodes(
            self.db, self.scope.project_id, snapshot,
        )}
        records = []
        for event_id in event_ids:
            sources = []
            for index in range(source_ref_count):
                member = members[f"{event_id}-{index}"]
                sources.append(EventSource(snapshot, CandidateKey(
                    OccurrenceRef(self.scope.project_id, OccurrenceKind.SNAP_NODE,
                                  member["key"]),
                    EvidenceKey(
                        self.scope.project_id, member["source_revision_id"],
                        LocatorKind.LINE, "L1", 1, 1, member["sha256"],
                    ),
                )))
            request = EpisodeInput(
                self.scope, "resume-agent", event_id, EventKind.TEST_RESULT,
                OriginKind.TOOL_REPORTED, None,
                "2026-12-11T12:00:00.000000Z",
                EventContext("task", "prod", "model", (("engine", "1"),), None),
                "prior test evidence for the repair target", tuple(sources),
            )
            receipt = append_episode(
                self.db, self.archive,
                view=capture_view(
                    self.db, self.archive, scope=self.scope,
                    expected_head=snapshot,
                ),
                request=request,
            )
            records.extend(
                (receipt, source, test_logs[event_id][1])
                for source in sources
            )
        view = capture_view(
            self.db, self.archive, scope=self.scope, expected_head=snapshot,
        )
        policy = CapturePolicy(self.scope, tuple(
            CaptureBinding(self.scope, receipt.event_key, receipt.record_digest, source)
            for receipt, source, _raw in records
        ))
        return view, tuple(records), policy

    def test_c02_start_exact_retry_and_stale_version(self):
        request = self.request()
        receipt = commit_checkpoint(
            self.db, self.archive, request=request, capture_policy=self.policy,
        )
        self.assertEqual(receipt.task, self.task)
        self.assertEqual(receipt.version, 1)
        self.assertEqual(receipt.disposition, "NEW")
        self.assertEqual(
            receipt.checkpoint_digest,
            "1f02eab3393d8b0a4f89448cf18d6967a807e5b6f8219807a4d767a62bf18232",
        )
        self.assertEqual(
            get_checkpoint(self.db, self.archive, task=self.task).request_digest,
            "21a685004527c42edc89047caad0b993c6dfc691016ed3e388a167f0dc67d95f",
        )

        reused = commit_checkpoint(
            self.db, self.archive, request=request, capture_policy=self.policy,
        )
        self.assertEqual(reused.disposition, "REUSED")
        self.assertEqual(reused.task, receipt.task)
        self.assertEqual(reused.version, receipt.version)
        self.assertEqual(reused.checkpoint_digest, receipt.checkpoint_digest)

        conflicting_start = CheckpointRequest(
            self.task, 0, CheckpointOp.START,
            agenda=Agenda(
                self.context, self.view, self.target, "", "other goal",
                0, "", "other-boundary",
            ),
        )
        with self.assertRaises(CheckpointError) as conflict:
            commit_checkpoint(
                self.db, self.archive, request=conflicting_start,
                capture_policy=self.policy,
            )
        self.assertEqual(conflict.exception.code, CheckpointErrorCode.OPERATION_CONFLICT)

        checkpoint = get_checkpoint(self.db, self.archive, task=self.task)
        self.assertEqual(checkpoint.version, 1)
        self.assertEqual(checkpoint.task, self.task)

        advanced = CheckpointRequest(
            self.task, 1, CheckpointOp.ADVANCE,
            next_step="continue safely", boundary_id="after-step-one",
        )
        advanced_receipt = commit_checkpoint(
            self.db, self.archive, request=advanced,
            capture_policy=self.policy,
        )
        self.assertEqual(advanced_receipt.version, 2)
        self.assertEqual(get_checkpoint(
            self.db, self.archive, task=self.task, version=1,
        ).agenda.last_completed_step, 0)
        self.assertEqual(get_checkpoint(
            self.db, self.archive, task=self.task,
        ).agenda.last_completed_step, 1)

        with self.assertRaises(CheckpointError) as caught:
            commit_checkpoint(
                self.db, self.archive, request=request, capture_policy=self.policy,
            )
        self.assertEqual(caught.exception.code, CheckpointErrorCode.STALE_VERSION)

    def test_c10_recontext_is_explicit_and_preserves_step(self):
        started = commit_checkpoint(
            self.db, self.archive, request=self.request(),
            capture_policy=self.policy,
        )
        second = self.source.parent / "source-2"
        second.mkdir()
        (second / "a.txt").write_bytes(b"a\r\n")
        import_graph(
            self.db,
            {"nodes": [{"id": "a", "label": "A", "source_file": "a.txt", "source_location": "L1"}],
             "links": []},
            project_id="project", snapshot_id="snapshot-2",
            source_root=second, archive=self.archive,
        )
        view = capture_view(
            self.db, self.archive, scope=self.scope, expected_head="snapshot-2",
        )
        stale_advance = CheckpointRequest(
            self.task, started.version, CheckpointOp.ADVANCE,
            next_step="stale next", boundary_id="stale-boundary",
        )
        with self.assertRaises(CheckpointError) as stale:
            commit_checkpoint(
                self.db, self.archive, request=stale_advance,
                capture_policy=self.policy,
            )
        self.assertEqual(stale.exception.code, CheckpointErrorCode.STALE_CONTEXT)
        context = ContextKey(self.task, "goal-2", "snapshot-2", "epoch-2")
        agenda = Agenda(
            context, view, self.target, "", "revised goal",
            0, "next", "safe-boundary-2",
        )
        request = CheckpointRequest(
            self.task, started.version, CheckpointOp.RECONTEXT,
            agenda=agenda,
        )
        receipt = commit_checkpoint(
            self.db, self.archive, request=request,
            capture_policy=self.policy,
        )
        self.assertEqual(receipt.version, 2)
        self.assertEqual(
            get_checkpoint(self.db, self.archive, task=self.task).agenda.context,
            context,
        )

    def test_c11_record_digest_detects_mutated_history(self):
        receipt = commit_checkpoint(
            self.db, self.archive, request=self.request(),
            capture_policy=self.policy,
        )
        self.db.execute(
            "MATCH (n:CFTaskCheckpoint {key:$key}) SET n.intent_json=$intent",
            {"key": self.checkpoint_key(1),
             "intent": "{}"},
        )
        with self.assertRaises(CheckpointError) as caught:
            get_checkpoint(self.db, self.archive, task=self.task)
        self.assertEqual(caught.exception.code, CheckpointErrorCode.STORE_INTEGRITY)

    def test_c11_graph_edge_metadata_is_verified(self):
        commit_checkpoint(
            self.db, self.archive, request=self.request(),
            capture_policy=self.policy,
        )
        self.db.execute(
            "MATCH (n:CFTaskCheckpoint {key:$key})-[r:CF_CHECKPOINT_SNAPSHOT]->(s) "
            "SET r.task_id=$wrong",
            {"key": self.checkpoint_key(1), "wrong": "foreign-task"},
        )
        with self.assertRaises(CheckpointError) as caught:
            get_checkpoint(self.db, self.archive, task=self.task)
        self.assertEqual(caught.exception.code, CheckpointErrorCode.STORE_INTEGRITY)

    def test_c11_transition_replay_detects_tampering_with_recomputed_digest(self):
        view, records, policy = self.put_recorded_tests(("replay-source",))
        receipt0, source, _raw = records[0]
        agenda = Agenda(
            ContextKey(self.task, "goal-1", view.snapshot_id, "epoch-1"),
            view, self.target, "cue", "goal", 0, "next", "safe-1",
        )
        commit_checkpoint(
            self.db, self.archive,
            request=CheckpointRequest(
                self.task, 0, CheckpointOp.START, agenda=agenda,
                incoming=(FocusAdmission(
                    FocusBinding(receipt0.event_key, receipt0.record_digest, source),
                    PriorityTier.REQUIRED,
                ),),
            ),
            capture_policy=policy,
        )
        props = dict(self.db.execute(
            "MATCH (n:CFTaskCheckpoint {key:$key}) RETURN properties(n) AS p",
            {"key": self.checkpoint_key(1)},
        ).fetchone()["p"])
        record = {
            "schema": 1,
            "task": self.task.to_wire(),
            "version": props["version"],
            "previous_digest": props.get("previous_digest"),
            "request_digest": props["request_digest"],
            "agenda": json.loads(props["agenda_json"]),
            "focus": json.loads(props["focus_json"]),
            "bindings": json.loads(props["bindings_json"]),
            "intent": json.loads(props["intent_json"]),
            "transition": None,
        }
        recomputed_digest = hashlib.sha256(self.canonical([
            "checkpoint-record/v1", record,
        ]).encode("utf-8")).hexdigest()
        self.db.execute(
            "MATCH (n:CFTaskCheckpoint {key:$key}) "
            "SET n.transition_json=$transition,n.checkpoint_digest=$digest",
            {"key": self.checkpoint_key(1), "transition": "null",
             "digest": recomputed_digest},
        )
        with self.assertRaises(CheckpointError) as caught:
            get_checkpoint(self.db, self.archive, task=self.task)
        self.assertEqual(caught.exception.code, CheckpointErrorCode.STORE_INTEGRITY)

    def test_c11_duplicate_checkpoint_version_is_rejected(self):
        commit_checkpoint(
            self.db, self.archive, request=self.request(),
            capture_policy=self.policy,
        )
        props = dict(self.db.execute(
            "MATCH (n:CFTaskCheckpoint {key:$key}) RETURN properties(n) AS p",
            {"key": self.checkpoint_key(1)},
        ).fetchone()["p"])
        self.db.execute(
            "CREATE (n:CFTaskCheckpoint) SET n += $props",
            {"props": props},
        )
        with self.assertRaises(CheckpointError) as duplicate:
            get_checkpoint(self.db, self.archive, task=self.task)
        self.assertEqual(
            duplicate.exception.code, CheckpointErrorCode.STORE_INTEGRITY,
        )

    def test_c11_missing_snapshot_relationship_is_rejected(self):
        commit_checkpoint(
            self.db, self.archive, request=self.request(),
            capture_policy=self.policy,
        )
        self.db.execute(
            "MATCH (n:CFTaskCheckpoint {key:$key})"
            "-[r:CF_CHECKPOINT_SNAPSHOT]->() DELETE r",
            {"key": self.checkpoint_key(1)},
        )
        with self.assertRaises(CheckpointError) as caught:
            get_checkpoint(self.db, self.archive, task=self.task)
        self.assertEqual(caught.exception.code, CheckpointErrorCode.STORE_INTEGRITY)

    def test_c11_binding_catalog_mismatch_is_rejected_after_rehash(self):
        view, records, policy = self.put_recorded_tests(("binding-mismatch",))
        receipt0, source, _raw = records[0]
        agenda = Agenda(
            ContextKey(self.task, "goal-1", view.snapshot_id, "epoch-1"),
            view, self.target, "cue", "goal", 0, "next", "safe-1",
        )
        commit_checkpoint(
            self.db, self.archive,
            request=CheckpointRequest(
                self.task, 0, CheckpointOp.START, agenda=agenda,
                incoming=(FocusAdmission(
                    FocusBinding(receipt0.event_key, receipt0.record_digest, source),
                    PriorityTier.REQUIRED,
                ),),
            ),
            capture_policy=policy,
        )
        props = dict(self.db.execute(
            "MATCH (n:CFTaskCheckpoint {key:$key}) RETURN properties(n) AS p",
            {"key": self.checkpoint_key(1)},
        ).fetchone()["p"])
        intent = json.loads(props["intent_json"])
        record = {
            "schema": 1,
            "task": self.task.to_wire(),
            "version": props["version"],
            "previous_digest": props.get("previous_digest"),
            "request_digest": props["request_digest"],
            "agenda": json.loads(props["agenda_json"]),
            "focus": json.loads(props["focus_json"]),
            "bindings": [],
            "intent": intent,
            "transition": json.loads(props["transition_json"]),
        }
        recomputed_digest = hashlib.sha256(self.canonical([
            "checkpoint-record/v1", record,
        ]).encode("utf-8")).hexdigest()
        self.db.execute(
            "MATCH (n:CFTaskCheckpoint {key:$key}) "
            "SET n.bindings_json='[]',n.checkpoint_digest=$digest",
            {"key": self.checkpoint_key(1), "digest": recomputed_digest},
        )
        with self.assertRaises(CheckpointError) as caught:
            get_checkpoint(self.db, self.archive, task=self.task)
        self.assertEqual(caught.exception.code, CheckpointErrorCode.STORE_INTEGRITY)

    def test_c11_extra_foreign_checkpoint_endpoint_is_rejected(self):
        commit_checkpoint(
            self.db, self.archive, request=self.request(),
            capture_policy=self.policy,
        )
        self.db.execute(
            "CREATE (x:ForeignCheckpointEndpoint {key:'foreign-endpoint'})",
        )
        self.db.execute(
            "MATCH (n:CFTaskCheckpoint {key:$key}),"
            "(x:ForeignCheckpointEndpoint {key:'foreign-endpoint'}) "
            "CREATE (n)-[r:CF_CHECKPOINT_SNAPSHOT]->(x) SET r += $props",
            {
                "key": self.checkpoint_key(1),
                "props": {
                    "key": "foreign-edge",
                    "project_id": self.scope.project_id,
                    "actor_id": self.scope.actor_id,
                    "task_id": self.task.task_id,
                },
            },
        )
        with self.assertRaises(CheckpointError) as caught:
            get_checkpoint(self.db, self.archive, task=self.task)
        self.assertEqual(caught.exception.code, CheckpointErrorCode.STORE_INTEGRITY)

    def test_c07_unapproved_material_is_not_read_into_focus(self):
        from src.memory.checkpoint_store import _make_items

        evidence = EvidenceKey(
            "project", "revision", LocatorKind.LINE, "L1", 1, 1, "a" * 64,
        )
        admissions = []
        checks = []
        for occurrence_id in ("node-a", "node-b"):
            key = CandidateKey(
                OccurrenceRef("project", OccurrenceKind.SNAP_NODE, occurrence_id),
                evidence,
            )
            source = EventSource("snapshot", key)
            binding = FocusBinding("b" * 64, "c" * 64, source)
            admissions.append(FocusAdmission(binding, PriorityTier.RELEVANT))
            checks.append(SourceCheck(
                "b" * 64, source, SourceIntegrity.UNAVAILABLE,
                Attribution.MATCH, (), None, None,
            ))
        request = CheckpointRequest(
            self.task, 0, CheckpointOp.START, agenda=self.agenda,
            incoming=tuple(admissions),
        )
        verification = SimpleNamespace(
            decision=SimpleNamespace(checks=tuple(checks), outcomes=()),
        )
        with mock.patch(
            "src.memory.checkpoint_store.read_archived_source",
            side_effect=AssertionError("unapproved bytes must not be read"),
        ):
            items = _make_items(request, verification, None, None)
        self.assertEqual(len(items), 2)
        self.assertTrue(all(item.text == "" for item in items))
        self.assertTrue(all(item.integrity.value == "UNKNOWN" for item in items))
        self.assertTrue(all(item.applicability.value == "UNKNOWN" for item in items))

    def wrong_target_admission_cases(self, tier):
        view, records, policy = self.put_recorded_tests(("wrong-target",))
        receipt, source, _raw = records[0]
        binding = FocusBinding(receipt.event_key, receipt.record_digest, source)
        for field in ("test_id", "solution_id"):
            target = replace(self.target, **{field: "different"})
            for op in (CheckpointOp.START, CheckpointOp.FOCUS, CheckpointOp.RECONTEXT):
                task = TaskKey(self.scope, field + "-" + op.value)
                agenda = replace(
                    self.agenda,
                    context=ContextKey(task, "goal-1", view.snapshot_id, "epoch-1"),
                    view=view, target=target,
                )
                version = 0
                if op is not CheckpointOp.START:
                    initial = replace(agenda, target=self.target) if op is CheckpointOp.RECONTEXT else agenda
                    commit_checkpoint(
                        self.db, self.archive,
                        request=CheckpointRequest(
                            task, 0, CheckpointOp.START, agenda=initial,
                            incoming=(FocusAdmission(binding, tier),) if op is CheckpointOp.RECONTEXT else (),
                        ),
                        capture_policy=policy,
                    )
                    version = 1
                if op is CheckpointOp.RECONTEXT:
                    agenda = replace(agenda, context=replace(agenda.context, assessment_epoch="epoch-2"))
                request = CheckpointRequest(
                    task, version, op,
                    agenda=agenda if op is not CheckpointOp.FOCUS else None,
                    incoming=(FocusAdmission(binding, tier),),
                )
                yield field, op, request, policy, binding

    def test_r1_required_wrong_target_admissions_are_atomic(self):
        for field, op, request, policy, _binding in self.wrong_target_admission_cases(PriorityTier.REQUIRED):
            with self.subTest(field=field, op=op):
                before = self.fingerprint()
                try:
                    with self.assertRaises(WorkingMemoryError) as caught:
                        commit_checkpoint(self.db, self.archive, request=request, capture_policy=policy)
                    self.assertEqual(caught.exception.code, ErrorCode.REQUIRED_UNAVAILABLE)
                finally:
                    self.assertEqual(self.fingerprint(), before)

    def test_r1_optional_wrong_target_never_supports_pack(self):
        spec = BudgetSpec(BudgetUnit.UTF8_BYTE, 8192, 0, 0, "utf8")
        for field, op, request, policy, binding in self.wrong_target_admission_cases(PriorityTier.RELEVANT):
            with self.subTest(field=field, op=op):
                receipt = commit_checkpoint(self.db, self.archive, request=request, capture_policy=policy)
                result = resume(
                    self.db, self.archive, task=request.task, expected_version=receipt.version,
                    capture_policy=policy, spec=spec,
                )
                # M05's configuration MATCH is preserved; M01 additionally checks the target.
                self.assertEqual(result.verification.decision.verdict.value, "NO_EVIDENCE")
                self.assertEqual(result.verification.decision.outcomes[0].applicability.value, "MATCH")
                item, = result.checkpoint.focus.items
                self.assertEqual(item.integrity, Integrity.VERIFIED)
                self.assertEqual(item.applicability, Applicability.MISMATCH)
                self.assertNotIn(binding.key, result.pack.selected_keys)
                self.assertIn(binding.key, result.pack.omitted_keys)
                before = self.fingerprint()
                self.assertTrue(validate_current_pack(
                    self.db, self.archive, task=request.task, expected_version=receipt.version,
                    checkpoint_digest=receipt.checkpoint_digest, current=result.pack,
                    capture_policy=policy, spec=spec,
                ))
                with self.assertRaises(WorkingMemoryError) as ineligible:
                    commit_checkpoint(
                        self.db, self.archive,
                        request=CheckpointRequest(request.task, receipt.version, CheckpointOp.REFRESH,
                                                  refresh_keys=(binding.key,)),
                        capture_policy=policy,
                    )
                self.assertEqual(ineligible.exception.code, ErrorCode.SOURCE_INVALID)
                self.assertEqual(self.fingerprint(), before)

    def test_r1_legacy_wrong_target_match_requires_revalidation(self):
        view, records, policy = self.put_recorded_tests(("legacy-wrong-target",))
        record, source, _raw = records[0]
        binding = FocusBinding(record.event_key, record.record_digest, source)
        spec = BudgetSpec(BudgetUnit.UTF8_BYTE, 8192, 0, 0, "utf8")
        for field in ("test_id", "solution_id"):
            with self.subTest(field=field):
                task = TaskKey(self.scope, "legacy-" + field)
                agenda = replace(
                    self.agenda, view=view, target=replace(self.target, **{field: "different"}),
                    context=ContextKey(task, "goal-1", view.snapshot_id, "epoch-1"),
                )
                # Reproduce the old M01 mapping only. Native M05 still reads, parses,
                # admits and assesses the actual archived log and exact capture binding.
                with mock.patch("src.memory.checkpoint_store._applicability_for", return_value=Applicability.MATCH):
                    receipt = commit_checkpoint(
                        self.db, self.archive,
                        request=CheckpointRequest(task, 0, CheckpointOp.START, agenda=agenda,
                                                  incoming=(FocusAdmission(binding, PriorityTier.REQUIRED),)),
                        capture_policy=policy,
                    )
                historical = get_checkpoint(self.db, self.archive, task=task)
                old_pack = pack(historical.focus, agenda.context, historical.focus.revision, spec)
                before = self.fingerprint()
                operations = (
                    lambda: resume(self.db, self.archive, task=task, expected_version=1,
                                   capture_policy=policy, spec=spec),
                    lambda: validate_current_pack(
                        self.db, self.archive, task=task, expected_version=1,
                        checkpoint_digest=receipt.checkpoint_digest, current=old_pack,
                        capture_policy=policy, spec=spec),
                    lambda: commit_checkpoint(
                        self.db, self.archive,
                        request=CheckpointRequest(task, 1, CheckpointOp.FOCUS), capture_policy=policy),
                    lambda: commit_checkpoint(
                        self.db, self.archive,
                        request=CheckpointRequest(task, 1, CheckpointOp.ADVANCE,
                                                  next_step="inspect", boundary_id="next-boundary"),
                        capture_policy=policy),
                )
                for index, operation in enumerate(operations):
                    with self.assertRaises(CheckpointError, msg=str(index)) as stale:
                        operation()
                    self.assertEqual(stale.exception.code, CheckpointErrorCode.REVALIDATION_REQUIRED)
                    self.assertEqual(self.fingerprint(), before)
                refreshed = commit_checkpoint(
                    self.db, self.archive,
                    request=CheckpointRequest(task, 1, CheckpointOp.REFRESH, refresh_keys=(binding.key,)),
                    capture_policy=policy,
                )
                self.assertTrue(refreshed.blocked)
                blocked = get_checkpoint(self.db, self.archive, task=task)
                self.assertEqual(blocked.focus.items, historical.focus.items)
                self.assertEqual(blocked.focus.blocked_reasons, ((binding.key, ErrorCode.SOURCE_CHANGED),))
                recovered = commit_checkpoint(
                    self.db, self.archive,
                    request=CheckpointRequest(task, 2, CheckpointOp.RECOVER, refresh_keys=(binding.key,)),
                    capture_policy=policy,
                )
                self.assertTrue(recovered.blocked)
                self.assertEqual(get_checkpoint(self.db, self.archive, task=task, version=1), historical)

    def refresh_catalog_fixture(self):
        view, records, policy = self.put_recorded_tests(("catalog-known", "catalog-unfocused"))
        bindings = tuple(FocusBinding(record.event_key, record.record_digest, source)
                         for record, source, _raw in records)
        agenda = replace(self.agenda, view=view, context=replace(self.context, as_of_snapshot=view.snapshot_id))
        commit_checkpoint(
            self.db, self.archive,
            request=CheckpointRequest(self.task, 0, CheckpointOp.START, agenda=agenda,
                                      incoming=(FocusAdmission(bindings[0], PriorityTier.REQUIRED),)),
            capture_policy=policy,
        )
        absent = replace(bindings[1].key, occurrence=replace(bindings[1].key.occurrence,
                                                            occurrence_id="not-in-source-or-catalog"))
        return bindings[0].key, bindings[1].key, absent, policy

    def assert_unknown_refresh_is_atomic(self, keys, policy):
        before = self.fingerprint()
        checkpoint = get_checkpoint(self.db, self.archive, task=self.task)
        try:
            with self.assertRaises(WorkingMemoryError) as caught:
                commit_checkpoint(
                    self.db, self.archive,
                    request=CheckpointRequest(self.task, 1, CheckpointOp.REFRESH, refresh_keys=keys),
                    capture_policy=policy,
                )
            self.assertEqual(caught.exception.code, ErrorCode.UNKNOWN_REFERENCE)
        finally:
            self.assertEqual(self.fingerprint(), before)
            self.assertEqual(get_checkpoint(self.db, self.archive, task=self.task), checkpoint)

    def test_r2_refresh_admitted_but_unfocused_is_unknown(self):
        known, unfocused, _absent, policy = self.refresh_catalog_fixture()
        checkpoint = get_checkpoint(self.db, self.archive, task=self.task)
        self.assertEqual(tuple(item.key for item in checkpoint.focus.items), (known,))
        self.assertNotIn(unfocused, tuple(binding.key for binding in checkpoint.bindings))
        self.assert_unknown_refresh_is_atomic((unfocused,), policy)

    def test_r2_refresh_nonexistent_catalog_key_is_unknown(self):
        _known, _unfocused, absent, policy = self.refresh_catalog_fixture()
        self.assert_unknown_refresh_is_atomic((absent,), policy)

    def test_r2_refresh_mixed_selection_never_partially_commits(self):
        known, unfocused, absent, policy = self.refresh_catalog_fixture()
        for unknown in (unfocused, absent):
            with self.subTest(unknown=unknown):
                self.assert_unknown_refresh_is_atomic((known, unknown), policy)
        # A failed malformed request consumes no version slot; the known item
        # can still refresh, block on unavailable approval, and fully recover.
        refreshed = commit_checkpoint(
            self.db, self.archive,
            request=CheckpointRequest(self.task, 1, CheckpointOp.REFRESH, refresh_keys=(known,)),
            capture_policy=policy,
        )
        self.assertEqual(refreshed.version, 2)
        self.assertFalse(refreshed.blocked)
        blocked = commit_checkpoint(
            self.db, self.archive,
            request=CheckpointRequest(self.task, 2, CheckpointOp.REFRESH, refresh_keys=(known,)),
            capture_policy=CapturePolicy(self.scope, ()),
        )
        self.assertTrue(blocked.blocked)
        recovered = commit_checkpoint(
            self.db, self.archive,
            request=CheckpointRequest(self.task, 3, CheckpointOp.RECOVER, refresh_keys=(known,)),
            capture_policy=policy,
        )
        self.assertEqual(recovered.version, 4)
        self.assertFalse(recovered.blocked)
        result = resume(
            self.db, self.archive, task=self.task, expected_version=4,
            capture_policy=policy, spec=BudgetSpec(BudgetUnit.UTF8_BYTE, 8192, 0, 0, "utf8"),
        )
        self.assertEqual(result.pack.selected_keys, (known,))

    def test_r3_required_negative_evidence_keeps_valid_pack_and_reject_verdict(self):
        view, records, policy = self.put_recorded_tests(
            ("pinned-pass", "pinned-fail"), result={"pinned-pass": "PASS", "pinned-fail": "FAIL"},
        )
        spec = BudgetSpec(BudgetUnit.UTF8_BYTE, 20000, 0, 0, "utf8")
        for selected in ((0,), (1,), (0, 1)):
            with self.subTest(selected=selected):
                task = TaskKey(self.scope, "negative-" + "-".join(map(str, selected)))
                agenda = replace(self.agenda, view=view,
                                 context=ContextKey(task, "goal-1", view.snapshot_id, "epoch-1"))
                admissions = tuple(
                    FocusAdmission(FocusBinding(records[i][0].event_key, records[i][0].record_digest,
                                                records[i][1]), PriorityTier.REQUIRED)
                    for i in selected
                )
                receipt = commit_checkpoint(
                    self.db, self.archive,
                    request=CheckpointRequest(task, 0, CheckpointOp.START, agenda=agenda, incoming=admissions),
                    capture_policy=policy,
                )
                before = self.fingerprint()
                result = resume(self.db, self.archive, task=task, expected_version=1,
                                capture_policy=policy, spec=spec)
                self.assertEqual(set(result.pack.selected_keys), {records[i][1].candidate for i in selected})
                self.assertTrue(all(item.tier is PriorityTier.REQUIRED and
                                    item.applicability is Applicability.MATCH and
                                    item.integrity is Integrity.VERIFIED
                                    for item in result.checkpoint.focus.items))
                self.assertEqual(result.verification.decision.verdict.value, "REJECT")
                self.assertEqual(result.verification.decision.claim_status.value, "CONFLICTING")
                self.assertEqual({o.recorded.result.value for o in result.verification.decision.outcomes},
                                 {"PASS", "FAIL"})
                self.assertTrue(validate_current_pack(
                    self.db, self.archive, task=task, expected_version=1,
                    checkpoint_digest=receipt.checkpoint_digest, current=result.pack,
                    capture_policy=policy, spec=spec,
                ))
                self.assertEqual(self.fingerprint(), before)

    def test_c07_recorded_pass_and_fail_remain_conflicting_m05_evidence(self):
        view, records, policy = self.put_recorded_tests(
            ("recorded-pass", "recorded-fail"),
            result={"recorded-pass": "PASS", "recorded-fail": "FAIL"},
        )
        context = ContextKey(self.task, "goal-1", view.snapshot_id, "epoch-1")
        agenda = Agenda(
            context, view, self.target, "repair target",
            "Preserve both contradictory recorded outcomes.", 0,
            "inspect conflict", "conflict-boundary",
        )
        admissions = tuple(
            FocusAdmission(
                FocusBinding(receipt.event_key, receipt.record_digest, source),
                PriorityTier.RELEVANT,
            )
            for receipt, source, _raw in records
        )
        start = CheckpointRequest(
            self.task, 0, CheckpointOp.START, agenda=agenda,
            incoming=admissions,
        )
        commit_checkpoint(
            self.db, self.archive, request=start, capture_policy=policy,
        )
        verification = verify_from_store(
            self.db, self.archive, view=view, target=self.target,
            cue=agenda.cue, goal=agenda.goal, capture_policy=policy,
        )
        self.assertEqual(verification.decision.verdict.value, "REJECT")
        self.assertEqual(verification.decision.claim_status.value, "CONFLICTING")
        self.assertEqual(
            {outcome.recorded.result.value for outcome in verification.decision.outcomes},
            {"PASS", "FAIL"},
        )
        result = resume(
            self.db, self.archive, task=self.task, expected_version=1,
            capture_policy=policy,
            spec=BudgetSpec(BudgetUnit.UTF8_BYTE, 8192, 0, 0, "utf8"),
        )
        self.assertEqual(
            result.verification.decision.claim_status.value, "CONFLICTING",
        )
        self.assertEqual(
            {item.applicability.value for item in result.checkpoint.focus.items},
            {"MATCH"},
        )

    def test_c01_c02_c05_real_required_pin_focus_and_budget_oracle(self):
        view, records, policy = self.put_recorded_tests(
            ("required",), source_ref_count=3,
        )
        context = ContextKey(self.task, "goal-1", view.snapshot_id, "epoch-1")
        agenda = Agenda(
            context, view, self.target, "repair target",
            "Keep the verified required result available.", 0,
            "inspect next evidence", "recorded-test-boundary",
        )
        tiers = (PriorityTier.REQUIRED, PriorityTier.RELEVANT, PriorityTier.RELEVANT)
        admissions = tuple(
            FocusAdmission(
                FocusBinding(receipt.event_key, receipt.record_digest, source),
                tier,
            )
            for (receipt, source, _raw), tier in zip(records, tiers)
        )
        request = CheckpointRequest(
            self.task, 0, CheckpointOp.START, agenda=agenda,
            incoming=admissions,
        )
        receipt = commit_checkpoint(
            self.db, self.archive, request=request, capture_policy=policy,
        )
        checkpoint = get_checkpoint(self.db, self.archive, task=self.task)
        self.assertEqual(receipt.version, 1)
        self.assertEqual(len(checkpoint.focus.items), 3)
        required = next(item for item in checkpoint.focus.items
                        if item.tier is PriorityTier.REQUIRED)
        self.assertEqual(required.integrity.value, "VERIFIED")
        self.assertEqual(required.applicability.value, "MATCH")
        self.assertTrue(required.text.endswith("\n"))

        raw = self.db.execute(
            "MATCH (n:CFTaskCheckpoint {key:$key}) RETURN properties(n) AS p",
            {"key": self.checkpoint_key(1)},
        ).fetchone()["p"]
        intent = json.loads(raw["intent_json"])
        independent_request_digest = hashlib.sha256(self.canonical([
            "checkpoint-request/v1", intent,
        ]).encode("utf-8")).hexdigest()
        independent_record = {
            "schema": 1,
            "task": self.task.to_wire(),
            "version": 1,
            "previous_digest": None,
            "request_digest": independent_request_digest,
            "agenda": json.loads(raw["agenda_json"]),
            "focus": json.loads(raw["focus_json"]),
            "bindings": json.loads(raw["bindings_json"]),
            "intent": intent,
            "transition": json.loads(raw["transition_json"]),
        }
        independent_digest = hashlib.sha256(self.canonical([
            "checkpoint-record/v1", independent_record,
        ]).encode("utf-8")).hexdigest()
        self.assertEqual(raw["request_digest"], independent_request_digest)
        self.assertEqual(raw["checkpoint_digest"], independent_digest)

        required_only = FocusState(
            checkpoint.focus.context, checkpoint.focus.revision,
            checkpoint.focus.step, (required,), checkpoint.focus.blocked,
            checkpoint.focus.blocked_reasons, checkpoint.focus.last_receipt,
        )
        generous = BudgetSpec(BudgetUnit.UTF8_BYTE, 100000, 0, 0, "utf8")
        oracle = pack(
            required_only, context, required_only.revision, generous,
        )
        exact_budget = BudgetSpec(
            BudgetUnit.UTF8_BYTE, oracle.used, 0, 0, "utf8",
        )
        resumed = resume(
            self.db, self.archive, task=self.task, expected_version=1,
            capture_policy=policy, spec=exact_budget,
        )
        self.assertEqual(resumed.pack.selected_keys, (required.key,))
        self.assertEqual(
            {key for key, reason in resumed.pack.omitted},
            {item.key for item in checkpoint.focus.items if item.key != required.key},
        )
        self.assertTrue(validate_current_pack(
            self.db, self.archive, task=self.task, expected_version=1,
            checkpoint_digest=receipt.checkpoint_digest,
            current=resumed.pack, capture_policy=policy, spec=exact_budget,
        ))

        optional = next(item for item in checkpoint.focus.items
                        if item.tier is PriorityTier.RELEVANT)
        focus_request = CheckpointRequest(
            self.task, 1, CheckpointOp.FOCUS,
            priority_changes=((optional.key, PriorityTier.BACKGROUND),),
        )
        focused = commit_checkpoint(
            self.db, self.archive, request=focus_request,
            capture_policy=policy,
        )
        self.assertEqual(focused.version, 2)
        after_focus = get_checkpoint(
            self.db, self.archive, task=self.task,
        )
        self.assertEqual(
            next(item for item in after_focus.focus.items
                 if item.key == required.key).tier,
            PriorityTier.REQUIRED,
        )
        self.assertEqual(
            next(item for item in after_focus.focus.items
                 if item.key == optional.key).tier,
            PriorityTier.BACKGROUND,
        )

    def test_c08_refresh_blocks_and_complete_recover_revalidates(self):
        view, records, policy = self.put_recorded_tests(
            ("recoverable",), source_ref_count=2,
        )
        context = ContextKey(self.task, "goal-1", view.snapshot_id, "epoch-1")
        agenda = Agenda(
            context, view, self.target, "repair target",
            "Preserve the verified result.", 0, "resume", "safe-1",
        )
        bindings = tuple(
            FocusBinding(receipt.event_key, receipt.record_digest, source)
            for receipt, source, _raw in records
        )
        all_keys = tuple(sorted(
            (binding.key for binding in bindings),
            key=lambda key: key.as_tuple(),
        ))
        start = CheckpointRequest(
            self.task, 0, CheckpointOp.START, agenda=agenda,
            incoming=tuple(
                FocusAdmission(binding, PriorityTier.REQUIRED)
                for binding in bindings
            ),
        )
        first = commit_checkpoint(
            self.db, self.archive, request=start, capture_policy=policy,
        )
        before = get_checkpoint(self.db, self.archive, task=self.task)
        old_item = before.focus.items[0]

        refresh_request = CheckpointRequest(
            self.task, first.version, CheckpointOp.REFRESH,
            refresh_keys=all_keys,
        )
        blocked_receipt = commit_checkpoint(
            self.db, self.archive, request=refresh_request,
            capture_policy=CapturePolicy(self.scope, ()),
        )
        self.assertEqual(blocked_receipt.version, 2)
        blocked = get_checkpoint(self.db, self.archive, task=self.task)
        self.assertTrue(blocked.focus.blocked)
        self.assertEqual(blocked.focus.items[0].observed_step, old_item.observed_step)
        self.assertEqual(blocked.focus.items[0].text, old_item.text)
        retry = commit_checkpoint(
            self.db, self.archive, request=refresh_request,
            capture_policy=CapturePolicy(self.scope, ()),
        )
        self.assertEqual(retry.disposition, "REUSED")
        with self.assertRaises(CheckpointError) as blocked_resume:
            resume(
                self.db, self.archive, task=self.task, expected_version=2,
                capture_policy=policy,
                spec=BudgetSpec(BudgetUnit.UTF8_BYTE, 8192, 0, 0, "utf8"),
            )
        self.assertEqual(blocked_resume.exception.code, CheckpointErrorCode.BLOCKED_STATE)

        recovery_request = CheckpointRequest(
            self.task, 2, CheckpointOp.RECOVER,
            refresh_keys=all_keys[1:],
        )
        with self.assertRaises(CheckpointError) as incomplete_recovery:
            commit_checkpoint(
                self.db, self.archive, request=recovery_request,
                capture_policy=policy,
            )
        self.assertEqual(
            incomplete_recovery.exception.code,
            CheckpointErrorCode.INVALID_INPUT,
        )
        self.assertEqual(
            get_checkpoint(self.db, self.archive, task=self.task).version, 2,
        )
        recovery_request = CheckpointRequest(
            self.task, 2, CheckpointOp.RECOVER,
            refresh_keys=all_keys,
        )
        recovered_receipt = commit_checkpoint(
            self.db, self.archive, request=recovery_request,
            capture_policy=policy,
        )
        self.assertEqual(recovered_receipt.version, 3)
        recovered_retry = commit_checkpoint(
            self.db, self.archive, request=recovery_request,
            capture_policy=policy,
        )
        self.assertEqual(recovered_retry.disposition, "REUSED")
        recovered = get_checkpoint(self.db, self.archive, task=self.task)
        self.assertFalse(recovered.focus.blocked)
        self.assertEqual(recovered.focus.items[0].observed_step, old_item.observed_step)
        self.assertEqual(recovered.focus.items[0].text, old_item.text)
        self.assertEqual(recovered.focus.items[0].last_focused_step, agenda.last_completed_step)

    def test_c09_archive_corruption_fails_closed_without_losing_history(self):
        view, records, policy = self.put_recorded_tests(("archived",))
        receipt0, source, archived_bytes = records[0]
        context = ContextKey(self.task, "goal-1", view.snapshot_id, "epoch-1")
        agenda = Agenda(
            context, view, self.target, "repair target",
            "Keep the source evidence.", 0, "resume", "safe-1",
        )
        binding = FocusBinding(
            receipt0.event_key, receipt0.record_digest, source,
        )
        request = CheckpointRequest(
            self.task, 0, CheckpointOp.START, agenda=agenda,
            incoming=(FocusAdmission(binding, PriorityTier.REQUIRED),),
        )
        committed = commit_checkpoint(
            self.db, self.archive, request=request, capture_policy=policy,
        )
        object_path = self.archive.path_for(
            self.scope.project_id, source.candidate.evidence.source_sha256,
        )
        object_path.write_bytes(b"tampered archived evidence")
        with self.assertRaises(CheckpointError) as caught:
            resume(
                self.db, self.archive, task=self.task, expected_version=1,
                capture_policy=policy,
                spec=BudgetSpec(BudgetUnit.UTF8_BYTE, 8192, 0, 0, "utf8"),
            )
        self.assertIn(caught.exception.code, (
            CheckpointErrorCode.FOUNDATION_NOT_READY,
            CheckpointErrorCode.REVALIDATION_REQUIRED,
        ))
        object_path.write_bytes(archived_bytes)
        preserved = get_checkpoint(self.db, self.archive, task=self.task)
        self.assertEqual(preserved.checkpoint_digest, committed.checkpoint_digest)
        self.assertFalse(preserved.focus.blocked)

    def test_c09_missing_archive_and_unready_foundation_never_write_checkpoint(self):
        view, records, policy = self.put_recorded_tests(("missing-archive",))
        receipt0, source, archived_bytes = records[0]
        context = ContextKey(self.task, "goal-1", view.snapshot_id, "epoch-1")
        agenda = Agenda(
            context, view, self.target, "repair target",
            "Retain the archived evidence.", 0, "resume", "safe-1",
        )
        binding = FocusBinding(
            receipt0.event_key, receipt0.record_digest, source,
        )
        committed = commit_checkpoint(
            self.db, self.archive,
            request=CheckpointRequest(
                self.task, 0, CheckpointOp.START, agenda=agenda,
                incoming=(FocusAdmission(binding, PriorityTier.REQUIRED),),
            ),
            capture_policy=policy,
        )
        object_path = self.archive.path_for(
            self.scope.project_id, source.candidate.evidence.source_sha256,
        )
        object_path.unlink()
        with self.assertRaises(CheckpointError) as missing:
            resume(
                self.db, self.archive, task=self.task, expected_version=1,
                capture_policy=policy,
                spec=BudgetSpec(BudgetUnit.UTF8_BYTE, 8192, 0, 0, "utf8"),
            )
        self.assertIn(missing.exception.code, (
            CheckpointErrorCode.FOUNDATION_NOT_READY,
            CheckpointErrorCode.REVALIDATION_REQUIRED,
            CheckpointErrorCode.STORE_UNAVAILABLE,
        ))
        self.assertEqual(
            self.db.execute(
                "MATCH (n:CFTaskCheckpoint {project_id:$project,actor_id:$actor,task_id:$task}) "
                "RETURN count(n) AS count",
                {"project": self.scope.project_id, "actor": self.scope.actor_id,
                 "task": self.task.task_id},
            ).fetchone()["count"],
            1,
        )
        object_path.write_bytes(archived_bytes)

        self.db.execute(
            "MATCH (s:CFExtractionSnapshot {project_id:$project,current:true}) "
            "SET s.current=false",
            {"project": self.scope.project_id},
        )
        with self.assertRaises(CheckpointError) as foundation:
            resume(
                self.db, self.archive, task=self.task, expected_version=1,
                capture_policy=policy,
                spec=BudgetSpec(BudgetUnit.UTF8_BYTE, 8192, 0, 0, "utf8"),
            )
        self.assertEqual(
            foundation.exception.code, CheckpointErrorCode.FOUNDATION_NOT_READY,
        )
        with self.assertRaises(CheckpointError) as write:
            commit_checkpoint(
                self.db, self.archive,
                request=CheckpointRequest(
                    self.task, 1, CheckpointOp.ADVANCE,
                    next_step="must not persist", boundary_id="safe-2",
                ),
                capture_policy=policy,
            )
        self.assertEqual(
            write.exception.code, CheckpointErrorCode.FOUNDATION_NOT_READY,
        )
        self.assertEqual(
            self.db.execute(
                "MATCH (n:CFTaskCheckpoint {project_id:$project,actor_id:$actor,task_id:$task}) "
                "RETURN count(n) AS count",
                {"project": self.scope.project_id, "actor": self.scope.actor_id,
                 "task": self.task.task_id},
            ).fetchone()["count"],
            1,
        )
        self.db.execute(
            "MATCH (s:CFExtractionSnapshot {project_id:$project,snapshot_id:$snapshot}) "
            "SET s.current=true",
            {"project": self.scope.project_id, "snapshot": view.snapshot_id},
        )
        self.assertEqual(
            get_checkpoint(self.db, self.archive, task=self.task).checkpoint_digest,
            committed.checkpoint_digest,
        )

    def test_c10_recontext_preserves_required_pin_only_when_readmitted(self):
        view, records, policy = self.put_recorded_tests(("required-continuity",))
        receipt0, source, _raw = records[0]
        context = ContextKey(self.task, "goal-1", view.snapshot_id, "epoch-1")
        agenda = Agenda(
            context, view, self.target, "repair target",
            "Keep this exact required evidence.", 0, "continue", "safe-1",
        )
        binding = FocusBinding(
            receipt0.event_key, receipt0.record_digest, source,
        )
        start = commit_checkpoint(
            self.db, self.archive,
            request=CheckpointRequest(
                self.task, 0, CheckpointOp.START, agenda=agenda,
                incoming=(FocusAdmission(binding, PriorityTier.REQUIRED),),
            ),
            capture_policy=policy,
        )
        advanced = commit_checkpoint(
            self.db, self.archive,
            request=CheckpointRequest(
                self.task, start.version, CheckpointOp.ADVANCE,
                next_step="boundary two", boundary_id="safe-2",
            ),
            capture_policy=policy,
        )

        next_source = self.source.parent / "continuity-next"
        next_source.mkdir()
        (next_source / "config.txt").write_bytes(b"engine=1\n")
        import_graph(
            self.db,
            {"nodes": [{"id": "config", "label": "engine config",
                        "source_file": "config.txt", "source_location": "L1"}],
             "links": []},
            project_id=self.scope.project_id, snapshot_id="continuity-snapshot",
            source_root=next_source, archive=self.archive, mode="FULL",
        )
        current_view = capture_view(
            self.db, self.archive, scope=self.scope,
            expected_head="continuity-snapshot",
        )
        new_context = ContextKey(
            self.task, "goal-1", current_view.snapshot_id, "epoch-2",
        )
        new_agenda = Agenda(
            new_context, current_view, self.target, agenda.cue, agenda.goal,
            1, "revalidate before continuing", "safe-3",
        )
        with self.assertRaises(CheckpointError) as missing_pin:
            commit_checkpoint(
                self.db, self.archive,
                request=CheckpointRequest(
                    self.task, advanced.version, CheckpointOp.RECONTEXT,
                    agenda=new_agenda,
                ),
                capture_policy=policy,
            )
        self.assertEqual(
            missing_pin.exception.code, CheckpointErrorCode.REVALIDATION_REQUIRED,
        )
        readmitted = commit_checkpoint(
            self.db, self.archive,
            request=CheckpointRequest(
                self.task, advanced.version, CheckpointOp.RECONTEXT,
                agenda=new_agenda,
                incoming=(FocusAdmission(binding, PriorityTier.REQUIRED),),
            ),
            capture_policy=policy,
        )
        checkpoint = get_checkpoint(self.db, self.archive, task=self.task)
        self.assertEqual(readmitted.version, 3)
        self.assertEqual(checkpoint.agenda.last_completed_step, 1)
        self.assertEqual(len(checkpoint.focus.items), 1)
        self.assertEqual(checkpoint.focus.items[0].key, binding.key)
        self.assertEqual(checkpoint.focus.items[0].tier, PriorityTier.REQUIRED)
        self.assertEqual(checkpoint.focus.items[0].integrity, Integrity.VERIFIED)
        self.assertEqual(checkpoint.focus.items[0].applicability, Applicability.MATCH)

    def test_c06_checkpoint_identity_isolated_by_project_and_actor(self):
        base_task = TaskKey(self.scope, "shared-task")
        base_context = ContextKey(
            base_task, "goal-base", self.view.snapshot_id, "epoch-base",
        )
        base_agenda = Agenda(
            base_context, self.view, self.target,
            "", "base scope agenda", 0, "", "safe-base",
        )
        base_receipt = commit_checkpoint(
            self.db, self.archive,
            request=CheckpointRequest(
                base_task, 0, CheckpointOp.START, agenda=base_agenda,
            ),
            capture_policy=CapturePolicy(self.scope, ()),
        )
        project_actor = Scope("project", "actor-2")
        project_task = TaskKey(project_actor, "shared-task")
        project_view = capture_view(
            self.db, self.archive, scope=project_actor,
            expected_head="snapshot",
        )
        project_context = ContextKey(
            project_task, "goal-project-actor", project_view.snapshot_id,
            "epoch-project-actor",
        )
        project_agenda = Agenda(
            project_context, project_view,
            VerificationTarget(project_actor, "solution", "test", "prod", ()),
            "", "actor-isolated agenda", 0, "", "safe-project-actor",
        )
        project_request = CheckpointRequest(
            project_task, 0, CheckpointOp.START, agenda=project_agenda,
        )
        project_receipt = commit_checkpoint(
            self.db, self.archive, request=project_request,
            capture_policy=CapturePolicy(project_actor, ()),
        )

        other_root = self.source.parent / "other-project-source"
        other_root.mkdir()
        (other_root / "a.txt").write_bytes(b"a\r\n")
        import_graph(
            self.db,
            {"nodes": [{"id": "a", "label": "A", "source_file": "a.txt",
                        "source_location": "L1"}], "links": []},
            project_id="other-project", snapshot_id="snapshot",
            source_root=other_root, archive=self.archive, mode="FULL",
        )
        other_scope = Scope("other-project", "actor")
        other_task = TaskKey(other_scope, "shared-task")
        other_view = capture_view(
            self.db, self.archive, scope=other_scope,
            expected_head="snapshot",
        )
        other_context = ContextKey(
            other_task, "goal-other-project", other_view.snapshot_id,
            "epoch-other-project",
        )
        other_agenda = Agenda(
            other_context, other_view,
            VerificationTarget(other_scope, "solution", "test", "prod", ()),
            "", "project-isolated agenda", 0, "", "safe-other-project",
        )
        other_receipt = commit_checkpoint(
            self.db, self.archive,
            request=CheckpointRequest(
                other_task, 0, CheckpointOp.START, agenda=other_agenda,
            ),
            capture_policy=CapturePolicy(other_scope, ()),
        )
        self.assertNotEqual(
            project_receipt.checkpoint_digest, other_receipt.checkpoint_digest,
        )
        self.assertNotEqual(
            base_receipt.checkpoint_digest, project_receipt.checkpoint_digest,
        )
        self.assertNotEqual(
            base_receipt.checkpoint_digest, other_receipt.checkpoint_digest,
        )
        self.assertEqual(
            get_checkpoint(self.db, self.archive, task=base_task).agenda.goal,
            "base scope agenda",
        )
        self.assertEqual(
            get_checkpoint(self.db, self.archive, task=project_task).agenda.goal,
            "actor-isolated agenda",
        )
        self.assertEqual(
            get_checkpoint(self.db, self.archive, task=other_task).agenda.goal,
            "project-isolated agenda",
        )

    def test_c06_rejects_foreign_or_mismatched_event_source_bindings(self):
        view, records, policy = self.put_recorded_tests(("bound-event",))
        receipt, source, _raw = records[0]
        context = ContextKey(self.task, "goal-1", view.snapshot_id, "epoch-1")
        agenda = Agenda(
            context, view, self.target, "repair target",
            "Reject any non-exact source binding.", 0, "inspect", "binding-boundary",
        )
        candidate = source.candidate
        changed_digest = FocusBinding(
            receipt.event_key, "0" * 64, source,
        )
        changed_event = FocusBinding(
            "f" * 64, receipt.record_digest, source,
        )
        changed_snapshot = FocusBinding(
            receipt.event_key, receipt.record_digest,
            EventSource("other-snapshot", candidate),
        )
        original_evidence = candidate.evidence
        wrong_locator_key = CandidateKey(
            candidate.occurrence,
            EvidenceKey(
                original_evidence.project_id, original_evidence.revision_id,
                original_evidence.locator_kind, "L9", 9, 9,
                original_evidence.source_sha256,
            ),
        )
        changed_locator = FocusBinding(
            receipt.event_key, receipt.record_digest,
            EventSource(source.snapshot_id, wrong_locator_key),
        )
        for binding in (
            changed_digest, changed_event, changed_snapshot, changed_locator,
        ):
            request = CheckpointRequest(
                self.task, 0, CheckpointOp.START, agenda=agenda,
                incoming=(FocusAdmission(binding, PriorityTier.RELEVANT),),
            )
            with self.subTest(source=binding.source.snapshot_id,
                              event=binding.event_key):
                with self.assertRaises(CheckpointError) as caught:
                    commit_checkpoint(
                        self.db, self.archive, request=request,
                        capture_policy=policy,
                    )
                self.assertEqual(
                    caught.exception.code,
                    CheckpointErrorCode.SOURCE_BINDING_INVALID,
                )
                self.assertNotIn("bound-event", str(caught.exception))
        valid_request = CheckpointRequest(
            self.task, 0, CheckpointOp.START, agenda=agenda,
            incoming=(FocusAdmission(
                FocusBinding(receipt.event_key, receipt.record_digest, source),
                PriorityTier.RELEVANT,
            ),),
        )
        with self.assertRaises(CheckpointError) as actor_scope:
            commit_checkpoint(
                self.db, self.archive, request=valid_request,
                capture_policy=CapturePolicy(Scope("project", "foreign-actor"), ()),
            )
        self.assertEqual(
            actor_scope.exception.code, CheckpointErrorCode.SCOPE_MISMATCH,
        )
        foreign_project_candidate = CandidateKey(
            OccurrenceRef("foreign-project", candidate.occurrence.kind,
                          candidate.occurrence.occurrence_id),
            EvidenceKey(
                "foreign-project", original_evidence.revision_id,
                original_evidence.locator_kind, original_evidence.locator_literal,
                original_evidence.start, original_evidence.end,
                original_evidence.source_sha256,
            ),
        )
        with self.assertRaises(CheckpointError) as project_scope:
            CheckpointRequest(
                self.task, 0, CheckpointOp.START, agenda=agenda,
                incoming=(FocusAdmission(
                    FocusBinding(
                        receipt.event_key, receipt.record_digest,
                        EventSource(source.snapshot_id, foreign_project_candidate),
                    ),
                    PriorityTier.RELEVANT,
                ),
                ),
            )
        self.assertEqual(
            project_scope.exception.code, CheckpointErrorCode.SCOPE_MISMATCH,
        )
        self.assertEqual(
            self.db.execute(
                "MATCH (n:CFTaskCheckpoint {project_id:$project,actor_id:$actor,task_id:$task}) "
                "RETURN count(n) AS count",
                {"project": self.scope.project_id, "actor": self.scope.actor_id,
                 "task": self.task.task_id},
            ).fetchone()["count"],
            0,
        )

    def test_c15_evidence_checkpoint_reopens_resumes_and_rejects_changed_config(self):
        view, records, policy = self.put_recorded_tests(
            ("prior-test",), source_ref_count=2,
        )
        context = ContextKey(self.task, "goal-1", view.snapshot_id, "epoch-1")
        agenda = Agenda(
            context, view, self.target, "repair target",
            "Maintain the regression objective and verified pin.", 0,
            "inspect current regression", "test-boundary-0",
        )
        first_record, second_record = records
        first_receipt, first_source, _ = first_record
        second_receipt, second_source, _ = second_record
        required_binding = FocusBinding(
            first_receipt.event_key, first_receipt.record_digest, first_source,
        )
        relevant_binding = FocusBinding(
            second_receipt.event_key, second_receipt.record_digest, second_source,
        )
        start = commit_checkpoint(
            self.db, self.archive,
            request=CheckpointRequest(
                self.task, 0, CheckpointOp.START, agenda=agenda,
                incoming=(FocusAdmission(required_binding, PriorityTier.REQUIRED),),
            ),
            capture_policy=policy,
        )
        focused = commit_checkpoint(
            self.db, self.archive,
            request=CheckpointRequest(
                self.task, 1, CheckpointOp.FOCUS,
                incoming=(
                    FocusAdmission(required_binding, PriorityTier.REQUIRED),
                    FocusAdmission(relevant_binding, PriorityTier.RELEVANT),
                ),
            ),
            capture_policy=policy,
        )
        advanced = commit_checkpoint(
            self.db, self.archive,
            request=CheckpointRequest(
                self.task, 2, CheckpointOp.ADVANCE,
                next_step="resume the regression analysis",
                boundary_id="test-boundary-1",
            ),
            capture_policy=policy,
        )
        self.assertEqual((start.version, focused.version, advanced.version), (1, 2, 3))
        spec = BudgetSpec(BudgetUnit.UTF8_BYTE, 8192, 0, 0, "utf8")
        in_process = resume(
            self.db, self.archive, task=self.task, expected_version=3,
            capture_policy=policy, spec=spec,
        )
        self.assertEqual(in_process.checkpoint.agenda.last_completed_step, 1)
        self.assertIn(
            required_binding.key, in_process.pack.selected_keys,
        )

        policy_wire = json.dumps([
            {
                "event_key": binding.event_key,
                "record_digest": binding.record_digest,
                "source": {
                    "snapshot_id": binding.source.snapshot_id,
                    "candidate": binding.source.candidate.to_wire(),
                },
            }
            for binding in policy.bindings
        ])
        self.db.close()
        shutil.rmtree(self.source)
        child_code = """
import json
import relate
import sys
from src.evidence_archive import EvidenceArchive
from src.memory.working_contracts import (
    Scope, TaskKey, BudgetSpec, BudgetUnit, CandidateKey, OccurrenceRef,
    OccurrenceKind, EvidenceKey, LocatorKind,
)
from src.memory.encoding import EventSource
from src.memory.verification_store import CaptureBinding, CapturePolicy
from src.memory.checkpoint_store import resume

scope = Scope("project", "actor")
task = TaskKey(scope, "task")
def make_binding(wire):
    source = wire["source"]
    candidate = source["candidate"]
    occurrence = candidate["occurrence"]
    evidence = candidate["evidence"]
    source_ref = EventSource(
        source["snapshot_id"],
        CandidateKey(
            OccurrenceRef(
                occurrence["project_id"], OccurrenceKind(occurrence["kind"]),
                occurrence["occurrence_id"],
            ),
            EvidenceKey(
                evidence["project_id"], evidence["revision_id"],
                LocatorKind(evidence["locator_kind"]), evidence["locator_literal"],
                evidence["start"], evidence["end"], evidence["source_sha256"],
            ),
        ),
    )
    return CaptureBinding(
        scope, wire["event_key"], wire["record_digest"], source_ref,
    )

policy = CapturePolicy(
    scope, tuple(make_binding(item) for item in json.loads(sys.argv[3])),
)
db = relate.connect(sys.argv[1])
result = resume(
    db, EvidenceArchive(sys.argv[2]), task=task, expected_version=3,
    capture_policy=policy,
    spec=BudgetSpec(BudgetUnit.UTF8_BYTE, 8192, 0, 0, "utf8"),
)
print(json.dumps({
    "version": result.checkpoint.version,
    "step": result.checkpoint.agenda.last_completed_step,
    "selected": len(result.pack.selected_keys),
    "digest": result.pack.pack_digest,
}))
db.close()
"""
        env = os.environ.copy()
        env["PYTHONPATH"] = str(Path.cwd())
        child = subprocess.run(
            [sys.executable, "-c", child_code, str(self.db_path),
             str(self.archive.root), policy_wire],
            capture_output=True, text=True, env=env, timeout=60,
        )
        self.assertEqual(child.returncode, 0, child.stderr)
        resumed_wire = json.loads(child.stdout)
        self.assertEqual(resumed_wire["version"], 3)
        self.assertEqual(resumed_wire["step"], 1)
        self.assertEqual(resumed_wire["selected"], 2)
        self.assertEqual(resumed_wire["digest"], in_process.pack.pack_digest)

        self.db = relate.connect(str(self.db_path))
        changed_root = self.source.parent / "changed-config"
        changed_root.mkdir()
        (changed_root / "config.txt").write_bytes(b"engine=2\n")
        import_graph(
            self.db,
            {"nodes": [{"id": "config", "label": "changed config",
                        "source_file": "config.txt", "source_location": "L1"}],
             "links": []},
            project_id=self.scope.project_id, snapshot_id="changed-config",
            source_root=changed_root, archive=self.archive, mode="FULL",
        )
        with self.assertRaises(CheckpointError) as changed:
            resume(
                self.db, self.archive, task=self.task, expected_version=3,
                capture_policy=policy, spec=spec,
            )
        self.assertEqual(changed.exception.code, CheckpointErrorCode.STALE_CONTEXT)

    def test_c03_fresh_process_resume_and_c04_old_pack_rejected_after_advance(self):
        commit_checkpoint(
            self.db, self.archive, request=self.request(),
            capture_policy=self.policy,
        )
        spec = BudgetSpec(BudgetUnit.UTF8_BYTE, 8192, 0, 0, "utf8")
        result = resume(
            self.db, self.archive, task=self.task, expected_version=1,
            capture_policy=self.policy, spec=spec,
        )
        self.assertEqual(validate_current_pack(
            self.db, self.archive, task=self.task, expected_version=1,
            checkpoint_digest=result.checkpoint.checkpoint_digest,
            current=result.pack, capture_policy=self.policy, spec=spec,
        ), True)

        self.db.close()
        shutil.rmtree(self.source)
        script = (
            "import relate,sys;"
            "from src.evidence_archive import EvidenceArchive;"
            "from src.memory.working_contracts import Scope,TaskKey,BudgetSpec,BudgetUnit;"
            "from src.memory.verification_store import CapturePolicy;"
            "from src.memory.checkpoint_store import resume;"
            "db=relate.connect(sys.argv[1]);"
            "scope=Scope('project','actor');task=TaskKey(scope,'task');"
            "result=resume(db,EvidenceArchive(sys.argv[2]),task=task,expected_version=1,"
            "capture_policy=CapturePolicy(scope,()),"
            "spec=BudgetSpec(BudgetUnit.UTF8_BYTE,8192,0,0,'utf8'));"
            "print(result.checkpoint.version,result.pack.pack_digest);db.close()"
        )
        env = os.environ.copy()
        env["PYTHONPATH"] = str(Path.cwd())
        child = subprocess.run(
            [sys.executable, "-c", script, str(self.db_path),
             str(self.archive.root)],
            capture_output=True, text=True, env=env, timeout=30,
        )
        self.assertEqual(child.returncode, 0, child.stderr)
        self.assertTrue(child.stdout.strip().startswith("1 "))

        self.db = relate.connect(str(self.db_path))
        advanced = CheckpointRequest(
            self.task, 1, CheckpointOp.ADVANCE,
            next_step="next", boundary_id="after",
        )
        commit_checkpoint(
            self.db, self.archive, request=advanced,
            capture_policy=self.policy,
        )
        with self.assertRaises(CheckpointError) as caught:
            validate_current_pack(
                self.db, self.archive, task=self.task, expected_version=1,
                checkpoint_digest=result.checkpoint.checkpoint_digest,
                current=result.pack, capture_policy=self.policy, spec=spec,
            )
        self.assertEqual(caught.exception.code, CheckpointErrorCode.STALE_PACK)

    def test_c12_injected_precommit_failure_rolls_back(self):
        for fail_after in (1, 2):
            with self.subTest(fail_after=fail_after):
                with self.assertRaises(CheckpointError) as caught:
                    commit_checkpoint(
                        self.db, self.archive, request=self.request(),
                        capture_policy=self.policy, fail_after=fail_after,
                    )
                self.assertEqual(caught.exception.code, CheckpointErrorCode.STORE_UNAVAILABLE)
                self.assertTrue(self.db.autocommit)
                self.assertFalse(self.db._transaction_open())
                with self.assertRaises(CheckpointError) as missing:
                    get_checkpoint(self.db, self.archive, task=self.task)
                self.assertEqual(missing.exception.code, CheckpointErrorCode.NOT_FOUND)
        initial = commit_checkpoint(
            self.db, self.archive, request=self.request(),
            capture_policy=self.policy,
        )
        before = self.fingerprint()
        for fail_after in (1, 2, 3):
            with self.subTest(advance_fail_after=fail_after):
                request = CheckpointRequest(
                    self.task, initial.version, CheckpointOp.ADVANCE,
                    next_step="continue safely",
                    boundary_id=f"write-failure-{fail_after}",
                )
                with self.assertRaises(CheckpointError) as caught:
                    commit_checkpoint(
                        self.db, self.archive, request=request,
                        capture_policy=self.policy, fail_after=fail_after,
                    )
                self.assertEqual(
                    caught.exception.code, CheckpointErrorCode.STORE_UNAVAILABLE,
                )
                self.assertTrue(self.db.autocommit)
                self.assertFalse(self.db._transaction_open())
                self.assertEqual(self.fingerprint(), before)
                self.assertEqual(
                    get_checkpoint(self.db, self.archive, task=self.task).version,
                    initial.version,
                )

    def test_c12_uncertain_commit_is_resolved_by_fresh_exact_retry(self):
        connection_type = type(self.db)
        original_commit = connection_type.commit

        def commit_then_raise(connection):
            original_commit(connection)
            raise RuntimeError("native commit response lost")

        with mock.patch.object(connection_type, "commit", commit_then_raise):
            with self.assertRaises(CheckpointError) as caught:
                commit_checkpoint(
                    self.db, self.archive, request=self.request(),
                    capture_policy=self.policy,
                )
        self.assertEqual(caught.exception.code, CheckpointErrorCode.COMMIT_UNCERTAIN)
        self.db.close()
        self.db = relate.connect(str(self.db_path))
        recovered = commit_checkpoint(
            self.db, self.archive, request=self.request(),
            capture_policy=self.policy,
        )
        self.assertEqual(recovered.version, 1)
        self.assertEqual(recovered.disposition, "REUSED")

    def test_c12_uncommitted_uncertain_commit_is_retried_as_new_on_fresh_connection(self):
        connection_type = type(self.db)

        def fail_before_commit(_connection):
            raise RuntimeError("native commit result unavailable")

        with mock.patch.object(connection_type, "commit", fail_before_commit):
            with self.assertRaises(CheckpointError) as caught:
                commit_checkpoint(
                    self.db, self.archive, request=self.request(),
                    capture_policy=self.policy,
                )
        self.assertEqual(caught.exception.code, CheckpointErrorCode.COMMIT_UNCERTAIN)
        self.assertFalse(self.db.autocommit)
        self.db.close()
        self.db = relate.connect(str(self.db_path))
        recovered = commit_checkpoint(
            self.db, self.archive, request=self.request(),
            capture_policy=self.policy,
        )
        self.assertEqual(recovered.version, 1)
        self.assertEqual(recovered.disposition, "NEW")

    def test_c13_read_only_fingerprints_and_strict_resume_arguments(self):
        receipt = commit_checkpoint(
            self.db, self.archive, request=self.request(),
            capture_policy=self.policy,
        )
        spec = BudgetSpec(BudgetUnit.UTF8_BYTE, 8192, 0, 0, "utf8")
        result = resume(
            self.db, self.archive, task=self.task, expected_version=1,
            capture_policy=self.policy, spec=spec,
        )
        with self.assertRaises(CheckpointError) as bad_checkpoint:
            TaskCheckpoint(
                result.checkpoint.task, True, result.checkpoint.agenda,
                result.checkpoint.focus, result.checkpoint.bindings,
                result.checkpoint.previous_digest, result.checkpoint.request_digest,
                result.checkpoint.checkpoint_digest,
            )
        self.assertEqual(
            bad_checkpoint.exception.code, CheckpointErrorCode.INVALID_INPUT,
        )
        receipt = commit_checkpoint(
            self.db, self.archive, request=self.request(),
            capture_policy=self.policy,
        )
        with self.assertRaises(CheckpointError) as bad_receipt:
            CheckpointReceipt(
                receipt.task, receipt.version, receipt.checkpoint_digest,
                receipt.disposition, 1,
            )
        self.assertEqual(
            bad_receipt.exception.code, CheckpointErrorCode.INVALID_INPUT,
        )
        with self.assertRaises(CheckpointError) as bad_resume:
            ResumeResult(result.checkpoint, result.pack, None)
        self.assertEqual(
            bad_resume.exception.code, CheckpointErrorCode.INVALID_INPUT,
        )
        before = self.fingerprint()
        self.assertEqual(
            get_checkpoint(self.db, self.archive, task=self.task),
            result.checkpoint,
        )
        self.assertTrue(validate_current_pack(
            self.db, self.archive, task=self.task, expected_version=1,
            checkpoint_digest=receipt.checkpoint_digest, current=result.pack,
            capture_policy=self.policy, spec=spec,
        ))
        with self.assertRaises(CheckpointError) as stale_pack:
            validate_current_pack(
                self.db, self.archive, task=self.task, expected_version=1,
                checkpoint_digest="0" * 64, current=result.pack,
                capture_policy=self.policy, spec=spec,
            )
        self.assertEqual(stale_pack.exception.code, CheckpointErrorCode.STALE_PACK)
        with self.assertRaises(CheckpointError) as changed_spec:
            validate_current_pack(
                self.db, self.archive, task=self.task, expected_version=1,
                checkpoint_digest=receipt.checkpoint_digest, current=result.pack,
                capture_policy=self.policy,
                spec=BudgetSpec(BudgetUnit.UTF8_BYTE, 8193, 0, 0, "utf8"),
            )
        self.assertEqual(
            changed_spec.exception.code, CheckpointErrorCode.STALE_PACK,
        )
        with self.assertRaises(CheckpointError) as bool_version:
            resume(
                self.db, self.archive, task=self.task, expected_version=True,
                capture_policy=self.policy, spec=spec,
            )
        self.assertEqual(bool_version.exception.code, CheckpointErrorCode.INVALID_INPUT)
        with self.assertRaises(CheckpointError) as invalid_task:
            resume(
                self.db, self.archive, task="foreign-task", expected_version=1,
                capture_policy=self.policy, spec=spec,
            )
        self.assertEqual(invalid_task.exception.code, CheckpointErrorCode.INVALID_INPUT)
        with self.assertRaises(CheckpointError) as foreign_policy:
            resume(
                self.db, self.archive, task=self.task, expected_version=1,
                capture_policy=CapturePolicy(Scope("project", "foreign-actor"), ()),
                spec=spec,
            )
        self.assertEqual(
            foreign_policy.exception.code, CheckpointErrorCode.SCOPE_MISMATCH,
        )

        def broken_counter(_rendered):
            raise RuntimeError("counter secret")

        broken_counter.counter_id = "synthetic-token-counter"
        token_spec = BudgetSpec(
            BudgetUnit.TOKEN, 8192, 0, 0, broken_counter.counter_id,
        )
        with self.assertRaises(WorkingMemoryError) as counter_error:
            resume(
                self.db, self.archive, task=self.task, expected_version=1,
                capture_policy=self.policy, spec=token_spec,
                counter=broken_counter,
            )
        self.assertEqual(counter_error.exception.code.value, "COUNTER_ERROR")
        self.assertEqual(self.fingerprint(), before)

        self.db.autocommit = False
        self.db.execute("CREATE (n:UncommittedCheckpointProbe {value:'do-not-touch'})")
        self.assertTrue(self.db._transaction_open())
        before_transaction = self.fingerprint()
        with mock.patch.object(self.db, "commit", wraps=self.db.commit) as commit, \
             mock.patch.object(self.db, "rollback", wraps=self.db.rollback) as rollback:
            with self.assertRaises(CheckpointError) as dirty:
                get_checkpoint(self.db, self.archive, task=self.task)
            self.assertEqual(dirty.exception.code, CheckpointErrorCode.STORE_UNAVAILABLE)
            commit.assert_not_called()
            rollback.assert_not_called()
            self.assertFalse(self.db.autocommit)
            self.assertTrue(self.db._transaction_open())
            self.assertEqual(self.fingerprint(), before_transaction)
        self.db.close()
        self.db = relate.connect(str(self.db_path))
        self.assertEqual(
            self.db.execute(
                "MATCH (n:UncommittedCheckpointProbe) RETURN count(n) AS count",
            ).fetchone()["count"],
            0,
        )

    def test_commit_maps_matching_working_memory_error_code(self):
        error = WorkingMemoryError(ErrorCode.INVALID_INPUT)
        with mock.patch(
            "src.memory.checkpoint_store._current_view",
            side_effect=error,
        ):
            with self.assertRaises(CheckpointError) as caught:
                commit_checkpoint(
                    self.db, self.archive, request=self.request(),
                    capture_policy=self.policy,
                )
        self.assertEqual(caught.exception.code, CheckpointErrorCode.INVALID_INPUT)

    def test_commit_preserves_unmapped_working_memory_error_code(self):
        error = WorkingMemoryError(ErrorCode.REQUIRED_OVER_BUDGET)
        with mock.patch(
            "src.memory.checkpoint_store._current_view",
            side_effect=error,
        ):
            with self.assertRaises(WorkingMemoryError) as caught:
                commit_checkpoint(
                    self.db, self.archive, request=self.request(),
                    capture_policy=self.policy,
                )
        self.assertEqual(caught.exception.code, ErrorCode.REQUIRED_OVER_BUDGET)

    def test_c14_exact_128_checkpoint_cap_retry_and_129th_rejection(self):
        initial = commit_checkpoint(
            self.db, self.archive, request=self.request(),
            capture_policy=self.policy,
        )
        self.assertEqual(initial.version, 1)
        last_request = None
        last_receipt = initial
        for expected_version in range(1, 128):
            last_request = CheckpointRequest(
                self.task, expected_version, CheckpointOp.ADVANCE,
                next_step=f"safe step {expected_version + 1}",
                boundary_id=f"safe-boundary-{expected_version + 1}",
            )
            last_receipt = commit_checkpoint(
                self.db, self.archive, request=last_request,
                capture_policy=self.policy,
            )
        self.assertEqual(last_receipt.version, 128)
        exact_retry = commit_checkpoint(
            self.db, self.archive, request=last_request,
            capture_policy=self.policy,
        )
        self.assertEqual(exact_retry.disposition, "REUSED")
        before = self.fingerprint()
        with self.assertRaises(CheckpointError) as capped:
            commit_checkpoint(
                self.db, self.archive,
                request=CheckpointRequest(
                    self.task, 128, CheckpointOp.ADVANCE,
                    next_step="must not persist", boundary_id="safe-boundary-129",
                ),
                capture_policy=self.policy,
            )
        self.assertEqual(capped.exception.code, CheckpointErrorCode.LIMIT_EXCEEDED)
        self.assertEqual(self.fingerprint(), before)
        self.assertEqual(
            get_checkpoint(self.db, self.archive, task=self.task).version, 128,
        )

    def test_c14_escaped_per_record_and_aggregate_byte_limits(self):
        commit_checkpoint(
            self.db, self.archive, request=self.request(),
            capture_policy=self.policy,
        )
        oversized_record = '{"padding":"' + ("\\u0061" * (350 * 1024)) + '"}'
        self.db.execute(
            "MATCH (n:CFTaskCheckpoint {key:$key}) SET n.focus_json=$value",
            {"key": self.checkpoint_key(1), "value": oversized_record},
        )
        with self.assertRaises(CheckpointError) as per_record:
            get_checkpoint(self.db, self.archive, task=self.task)
        self.assertEqual(per_record.exception.code, CheckpointErrorCode.LIMIT_EXCEEDED)

        self.db.execute(
            "MATCH (n:CFTaskCheckpoint {key:$key}) SET n.intent_json=$value",
            {
                "key": self.checkpoint_key(1),
                "value": '{"padding":"' + ("a" * (33 * 1024 * 1024)) + '"}',
            },
        )
        original_execute = self.db.execute
        fetched_rows = []

        def watch_history_fetch(query, *args, **kwargs):
            if "RETURN properties(n) AS p,id(n) AS node_id LIMIT 129" in query:
                fetched_rows.append(query)
            return original_execute(query, *args, **kwargs)

        with mock.patch.object(self.db, "execute", side_effect=watch_history_fetch):
            with self.assertRaises(CheckpointError) as aggregate:
                get_checkpoint(self.db, self.archive, task=self.task)
        self.assertEqual(aggregate.exception.code, CheckpointErrorCode.LIMIT_EXCEEDED)
        self.assertEqual(fetched_rows, [])
