"""Persistent VERIFY acceptance against disposable Relate graphs and archives."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import relate

from src.evidence_archive import ArchiveError, EvidenceArchive
from src.relate_adapter import import_graph
from src.snapshot_membership import snapshot_nodes
from src.memory.encoding import EpisodeInput, EventContext, EventKind, EventSource, OriginKind
from src.memory.episode_store import EpisodeView, append_episode, capture_view
from src.memory.recognition import RecallLimits
from src.memory.recall import RecallStatus
from src.memory.working_contracts import (
    CandidateKey, EvidenceKey, LocatorKind, OccurrenceKind, OccurrenceRef, Scope,
)
from src.memory.verification import (
    Attribution, ClaimStatus, ContextApplicability, SourceIntegrity, VerificationTarget,
    VerificationVerdict,
)
from src.memory.verification_store import (
    CaptureBinding, CapturePolicy, VerificationStoreError,
    VerificationStoreErrorCode as Code, verify_from_store,
)
import src.memory.verification_store as verification_store_module


def C(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def H(value):
    return hashlib.sha256(C(value).encode("utf-8")).hexdigest()


def source_wire(source):
    return {"candidate": source.candidate.to_wire(), "snapshot_id": source.snapshot_id}


class VerificationStoreAcceptance(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.source_root = self.root / "sources"
        self.source_root.mkdir()
        self.archive_root = self.root / "archive"
        self.archive_root.mkdir()
        self.archive = EvidenceArchive(self.archive_root)
        self.db_path = self.root / "db.rl"
        self.db = relate.connect(str(self.db_path))
        self.addCleanup(lambda: self.db.close())
        self.scope = Scope("p", "actor")
        self.records = {}

    def spec(self, event_id, *, result="PASS", environment="ENV-A",
             versions=(("parser", "1.0"),), attempt=None, solution="fix-1",
             test="regression", payload=None, origin=OriginKind.TOOL_REPORTED,
             kind=EventKind.TEST_RESULT, raw=None):
        return dict(event_id=event_id, result=result, environment=environment,
                    versions=versions, attempt=attempt or event_id,
                    solution=solution, test=test, payload=payload or event_id,
                    origin=origin, kind=kind, raw=raw)

    def sized_spec(self, event_id, size):
        key = H(["cf-event/v1", self.scope.to_wire(), "producer", event_id])
        wire = dict(schema="cf-test-outcome/v1", scope=self.scope.to_wire(),
                    event_key=key, solution_id="fix-1", test_id="regression",
                    attempt_id=event_id, environment_id="ENV-A",
                    component_versions=[["parser", "1.0"]], result="PASS")
        first = (C(wire) + "\n").encode()
        self.assertLess(len(first), size)
        return self.spec(event_id, raw=first + b"X" * (size - len(first)))

    def put(self, specs, *, sid="s1", mode="FULL"):
        nodes = []
        for spec in specs:
            eid = spec["event_id"]
            key = H(["cf-event/v1", self.scope.to_wire(), "producer", eid])
            wire = dict(schema="cf-test-outcome/v1", scope=self.scope.to_wire(),
                        event_key=key, solution_id=spec["solution"],
                        test_id=spec["test"], attempt_id=spec["attempt"],
                        environment_id=spec["environment"],
                        component_versions=[list(pair) for pair in spec["versions"]],
                        result=spec["result"])
            raw = spec["raw"] if spec["raw"] is not None else (C(wire) + "\n").encode()
            (self.source_root / f"{eid}.txt").write_bytes(raw)
            nodes.append(dict(id=eid, label=eid, source_file=f"{eid}.txt",
                              source_location="L1"))
        import_graph(self.db, {"nodes": nodes, "links": []},
                     project_id=self.scope.project_id, snapshot_id=sid,
                     source_root=self.source_root, archive=self.archive, mode=mode)
        members = {row["id"]: row for row in snapshot_nodes(
            self.db, self.scope.project_id, sid)}
        for spec in specs:
            eid = spec["event_id"]
            member = members[eid]
            ref = EventSource(sid, CandidateKey(
                OccurrenceRef(self.scope.project_id, OccurrenceKind.SNAP_NODE,
                              member["key"]),
                EvidenceKey(self.scope.project_id, member["source_revision_id"],
                            LocatorKind.LINE, "L1", 1, 1, member["sha256"]),
            ))
            request = EpisodeInput(
                self.scope, "producer", eid, spec["kind"], spec["origin"], None,
                "2026-01-02T03:04:05.000000Z",
                EventContext("task", spec["environment"], "model",
                             spec["versions"], None), spec["payload"], (ref,),
            )
            receipt = append_episode(self.db, self.archive,
                                     view=capture_view(self.db, self.archive,
                                                       scope=self.scope, expected_head=sid),
                                     request=request)
            self.records[eid] = (request, receipt, ref)

    def put_ref_matrix(self, counts, *, sid="s1"):
        nodes = []
        for eid, count in counts:
            key = H(["cf-event/v1", self.scope.to_wire(), "producer", eid])
            wire = dict(schema="cf-test-outcome/v1", scope=self.scope.to_wire(),
                        event_key=key, solution_id="fix-1", test_id="regression",
                        attempt_id=eid, environment_id="ENV-A",
                        component_versions=[["parser", "1.0"]], result="PASS")
            (self.source_root / f"{eid}.txt").write_bytes((C(wire) + "\n").encode())
            nodes.extend(dict(id=f"{eid}-{i}", label=eid,
                              source_file=f"{eid}.txt", source_location="L1")
                         for i in range(count))
        import_graph(self.db, {"nodes": nodes, "links": []},
                     project_id="p", snapshot_id=sid, source_root=self.source_root,
                     archive=self.archive, mode="FULL")
        members = {row["id"]: row for row in snapshot_nodes(self.db, "p", sid)}
        for eid, count in counts:
            refs = []
            for i in range(count):
                member = members[f"{eid}-{i}"]
                refs.append(EventSource(sid, CandidateKey(
                    OccurrenceRef("p", OccurrenceKind.SNAP_NODE, member["key"]),
                    EvidenceKey("p", member["source_revision_id"], LocatorKind.LINE,
                                "L1", 1, 1, member["sha256"]))))
            request = EpisodeInput(self.scope, "producer", eid, EventKind.TEST_RESULT,
                                   OriginKind.TOOL_REPORTED, None,
                                   "2026-01-02T03:04:05.000000Z",
                                   EventContext("task", "ENV-A", "model",
                                                (("parser", "1.0"),), None),
                                   eid, tuple(refs))
            receipt = append_episode(self.db, self.archive,
                                     view=capture_view(self.db, self.archive,
                                                       scope=self.scope, expected_head=sid),
                                     request=request)
            self.records[eid] = (request, receipt, tuple(refs))

    def view(self, sid="s1"):
        return capture_view(self.db, self.archive, scope=self.scope, expected_head=sid)

    def target(self, *, environment="ENV-A", versions=(("parser", "1.0"),),
               solution="fix-1", test="regression"):
        return VerificationTarget(self.scope, solution, test, environment, versions)

    def policy(self, *event_ids):
        return CapturePolicy(self.scope, tuple(
            CaptureBinding(self.scope, self.records[eid][1].event_key,
                           self.records[eid][1].record_digest, self.records[eid][2])
            for eid in event_ids))

    def verify(self, *, view=None, target=None, cue="", policy=None, limits=None):
        args = dict(view=view or self.view(), target=target or self.target(),
                    cue=cue, goal="", capture_policy=policy or CapturePolicy(self.scope, ()))
        if limits is not None:
            args["limits"] = limits
        return verify_from_store(self.db, self.archive, **args)

    def test_s01_real_archive_trusted_pass_and_independent_coverage_digest(self):
        spec = self.spec("seed", payload="compressor alarm")
        self.put((spec,))
        view = self.view()
        output = self.verify(view=view, cue="compressor alarm", policy=self.policy("seed"))
        request, receipt, ref = self.records["seed"]
        self.assertEqual(output.decision.verdict, VerificationVerdict.REUSE)
        self.assertEqual(output.decision.claim_status,
                         ClaimStatus.SUPPORTED_RECORDED_PASS)
        self.assertEqual(output.assessed_event_keys, (receipt.event_key,))
        self.assertEqual(output.capture_gaps, ())
        self.assertEqual(output.recall.result.recalled[0].episode.episode.input, request)
        self.assertEqual(output.decision.checks[0].source, ref)
        self.assertEqual(output.decision.checks[0].integrity,
                         SourceIntegrity.VERIFIED_BYTES)
        self.assertEqual(output.decision.checks[0].attribution, Attribution.MATCH)
        expected_projection = H(["rtar-projection/v1", dict(
            scope=self.scope.to_wire(), snapshot_id="s1", max_sequence=1,
            snapshot_sequence=1, episodes=[dict(
                event_key=receipt.event_key, record_digest=receipt.record_digest,
                sequence=1, admitted_snapshot_id="s1", admitted_snapshot_sequence=1,
                context_key=H(["cf-event-context/v1", self.scope.to_wire(),
                               request.to_wire()["context"]]),
                source_refs=[source_wire(ref)],
            )],
        )])
        self.assertEqual(output.recall.projection_digest, expected_projection)
        coverage = dict(
            scope=self.scope.to_wire(), snapshot_id="s1", max_sequence=1,
            projection_digest=expected_projection,
            target=dict(scope=self.scope.to_wire(), solution_id="fix-1",
                        test_id="regression", environment_id="ENV-A",
                        component_versions=[["parser", "1.0"]]),
            assessed_events=[dict(event_key=receipt.event_key,
                                  record_digest=receipt.record_digest, sequence=1,
                                  admitted_snapshot_id="s1",
                                  admitted_snapshot_sequence=1,
                                  source_refs=[source_wire(ref)],
                                  approved_refs=[source_wire(ref)])],
            recall_status=output.recall.result.status.value,
            verdict="REUSE", policy_version="verify-store/v1",
        )
        self.assertEqual(output.coverage_digest,
                         H(["verify-store-coverage/v1", coverage]))

    def test_s02_versions_pass_fail_unknown_and_historical_bytes(self):
        specs = (self.spec("v1", environment="ENV-A", versions=(("parser", "1.0"),)),
                 self.spec("v2", environment="ENV-A", versions=(("parser", "2.0"),),
                           result="FAIL"))
        self.put(specs)
        policy = self.policy("v1", "v2")
        view = self.view()
        self.assertEqual(self.verify(view=view, target=self.target(), policy=policy)
                         .decision.verdict, VerificationVerdict.REUSE)
        self.assertEqual(self.verify(view=view, target=self.target(
            versions=(("parser", "2.0"),)), policy=policy).decision.verdict,
                         VerificationVerdict.REJECT)
        self.assertEqual(self.verify(view=view, target=self.target(
            environment="ENV-C", versions=()), policy=policy).decision.verdict,
                         VerificationVerdict.RETEST)
        for path in self.source_root.iterdir():
            path.unlink()
        self.db.close()
        self.db = relate.connect(str(self.db_path), read_only=True)
        self.assertEqual(self.verify(view=view, target=self.target(), policy=policy)
                         .decision.verdict, VerificationVerdict.REUSE)

    def test_s03_unrelated_cue_cannot_hide_eligible_failure(self):
        self.put((self.spec("pass", payload="compressor alarm"),
                  self.spec("fail", result="FAIL", payload="quiet unrelated result")))
        output = self.verify(cue="compressor alarm", policy=self.policy("pass", "fail"))
        self.assertEqual(output.decision.verdict, VerificationVerdict.REJECT)
        self.assertEqual(output.decision.claim_status, ClaimStatus.CONFLICTING)
        self.assertEqual(len(output.assessed_event_keys), 2)
        self.assertNotIn(self.records["fail"][1].event_key,
                         tuple(item.episode.episode.event_key
                               for item in output.recall.result.recalled))

    def test_s04_historical_cutoff_and_future_binding(self):
        self.put((self.spec("old"),))
        old = self.view()
        old_policy = self.policy("old")
        self.put((self.spec("new", result="FAIL"),), sid="s2")
        newer = self.view("s2")
        self.assertEqual(self.verify(view=old, policy=old_policy).decision.verdict,
                         VerificationVerdict.REUSE)
        self.assertEqual(self.verify(view=newer, policy=self.policy("old", "new"))
                         .decision.verdict, VerificationVerdict.REJECT)
        with self.assertRaises(VerificationStoreError) as caught:
            self.verify(view=old, policy=self.policy("old", "new"))
        self.assertEqual(caught.exception.code, Code.CAPTURE_BINDING_INVALID)
        self.assertEqual(len(self.verify(view=old, policy=old_policy).assessed_event_keys), 1)

    def test_s05_unapproved_and_non_tool_origins_cannot_reuse(self):
        self.put((self.spec("tool"),))
        unapproved = self.verify()
        self.assertNotEqual(unapproved.decision.verdict, VerificationVerdict.REUSE)
        self.assertEqual(len(unapproved.capture_gaps), 1)
        self.assertEqual(unapproved.capture_gaps[0].source, self.records["tool"][2])
        self.put((self.spec("model", origin=OriginKind.MODEL_GENERATED,
                            solution="model-fix"),), sid="s2")
        self.assertNotEqual(self.verify(view=self.view("s2"),
                                        target=self.target(solution="model-fix"),
                                        policy=self.policy("tool"))
                            .decision.verdict, VerificationVerdict.REUSE)
        self.put((self.spec("user", origin=OriginKind.USER_REPORTED,
                            solution="user-fix"),), sid="s3")
        self.assertNotEqual(self.verify(view=self.view("s3"),
                                        target=self.target(solution="user-fix"),
                                        policy=self.policy("tool"))
                            .decision.verdict, VerificationVerdict.REUSE)
        with self.assertRaises(TypeError):
            verify_from_store(self.db, self.archive, view=self.view("s3"),
                              target=self.target(), cue="", goal="",
                              capture_policy=self.policy("tool"), raw_material=b"fake")
        with self.assertRaises(TypeError):
            verify_from_store(self.db, self.archive, view=self.view("s3"),
                              target=self.target(), cue="", goal="",
                              capture_policy=self.policy("tool"), recall=object())

    def test_s06_invalid_capture_bindings(self):
        self.put((self.spec("tool"),))
        request, receipt, ref = self.records["tool"]
        bad_digest = CaptureBinding(self.scope, receipt.event_key, "0" * 64, ref)
        wrong_source = EventSource("other-snapshot", ref.candidate)
        wrong_locator = EventSource(ref.snapshot_id, replace(
            ref.candidate, evidence=replace(ref.candidate.evidence,
                                            locator_literal="L2", start=2, end=2)))
        foreign = Scope("p", "other-actor")
        cases = (
            CapturePolicy(self.scope, (bad_digest,)),
            CapturePolicy(self.scope, (CaptureBinding(self.scope, receipt.event_key,
                                                     receipt.record_digest, wrong_source),)),
            CapturePolicy(self.scope, (CaptureBinding(self.scope, receipt.event_key,
                                                     receipt.record_digest, wrong_locator),)),
            CapturePolicy(self.scope, (CaptureBinding(self.scope, "1" * 64,
                                                     receipt.record_digest, ref),)),
            CapturePolicy(foreign, (CaptureBinding(foreign, receipt.event_key,
                                                   receipt.record_digest, ref),)),
        )
        for policy in cases:
            with self.subTest(policy=policy):
                with self.assertRaises(VerificationStoreError) as caught:
                    self.verify(policy=policy)
                self.assertIn(caught.exception.code,
                              (Code.CAPTURE_BINDING_INVALID, Code.INVALID_INPUT))
                self.assertNotIn(receipt.event_key, str(caught.exception))
        with self.assertRaises(VerificationStoreError) as caught:
            CapturePolicy(self.scope, (CaptureBinding(self.scope, receipt.event_key,
                                                     receipt.record_digest, ref), bad_digest))
        self.assertEqual(caught.exception.code, Code.CAPTURE_BINDING_INVALID)
        exact = CaptureBinding(self.scope, receipt.event_key, receipt.record_digest, ref)
        self.assertEqual(CapturePolicy(self.scope, (exact, exact)).bindings, (exact,))
        with self.assertRaises(VerificationStoreError) as caught:
            CapturePolicy(self.scope, (exact,) * 129)
        self.assertEqual(caught.exception.code, Code.LIMIT_EXCEEDED)
        with self.assertRaises(VerificationStoreError) as caught:
            CaptureBinding(Scope("foreign", "actor"), receipt.event_key,
                           receipt.record_digest, ref)
        self.assertEqual(caught.exception.code, Code.CAPTURE_BINDING_INVALID)
        self.put((self.spec("non-test", kind=EventKind.SOURCE_OBSERVATION),), sid="s2")
        with self.assertRaises(VerificationStoreError) as caught:
            self.verify(view=self.view("s2"), policy=self.policy("non-test"))
        self.assertEqual(caught.exception.code, Code.CAPTURE_BINDING_INVALID)

    def test_s07_archive_and_graph_fail_closed(self):
        self.put((self.spec("seed"),))
        policy = self.policy("seed")
        view = self.view()
        self.assertEqual(self.verify(policy=policy).decision.verdict,
                         VerificationVerdict.REUSE)
        with patch("src.memory.verification_store.read_archived_source",
                   side_effect=ArchiveError("private path", "MISSING")):
            with self.assertRaises(VerificationStoreError) as caught:
                self.verify(policy=policy)
        self.assertEqual(caught.exception.code, Code.STORE_NOT_READY)
        self.assertEqual(str(caught.exception), "STORE_NOT_READY")
        with patch("src.memory.verification_store.read_archived_source",
                   side_effect=OSError("private path")):
            with self.assertRaises(VerificationStoreError) as caught:
                self.verify(policy=policy)
        self.assertEqual(caught.exception.code, Code.STORE_UNAVAILABLE)
        for path in self.archive_root.rglob("*"):
            if path.is_file():
                path.write_bytes(b"corrupt")
                break
        with self.assertRaises(VerificationStoreError):
            self.verify(view=view, policy=policy)

    def test_s07_persisted_episode_corruption_is_rejected(self):
        self.put((self.spec("seed"),))
        view = self.view()
        self.db.execute("MATCH (e:CFEpisode {key:$key}) SET e.record_digest='wrong'",
                        {"key": self.records["seed"][1].event_key})
        with self.assertRaises(VerificationStoreError) as caught:
            self.verify(view=view, policy=self.policy("seed"))
        self.assertIn(caught.exception.code,
                      (Code.PROJECTION_INTEGRITY, Code.STORE_NOT_READY))

    def test_s08_repeated_attempts_and_source_alias_lineage(self):
        self.put((self.spec("first", attempt="same"),
                  self.spec("second", attempt="same")))
        output = self.verify(policy=self.policy("first", "second"))
        self.assertEqual(output.decision.verdict, VerificationVerdict.REUSE)
        self.assertEqual(len(output.assessed_event_keys), 2)
        self.assertEqual(len(set(output.assessed_event_keys)), 2)
        self.assertEqual(len(output.decision.outcomes), 2)
        self.assertEqual(output.decision.independent_lineages, 1)

    def test_s08_two_persisted_occurrence_aliases_one_source_revision(self):
        self.put_ref_matrix((("aliased", 2),))
        request, receipt, refs = self.records["aliased"]
        self.assertNotEqual(refs[0].candidate.occurrence, refs[1].candidate.occurrence)
        self.assertEqual(refs[0].candidate.evidence, refs[1].candidate.evidence)
        policy = CapturePolicy(self.scope, tuple(
            CaptureBinding(self.scope, receipt.event_key, receipt.record_digest, ref)
            for ref in refs))
        output = self.verify(policy=policy)
        self.assertEqual(output.decision.verdict, VerificationVerdict.REUSE)
        self.assertEqual(len(output.decision.checks), 2)
        self.assertEqual(output.decision.independent_lineages, 1)
        self.assertEqual(len(output.decision.outcomes), 1)
        self.assertEqual(len(output.decision.outcomes[0].sources), 2)

    def test_s09_incomplete_recall_cannot_authorize_reuse(self):
        self.put((self.spec("pass", payload="unique cue"),
                  self.spec("other", payload="unrelated")))
        policy = self.policy("pass", "other")
        limited = RecallLimits(seeds=1, max_edges_scanned=1)
        with self.assertRaises(VerificationStoreError) as caught:
            self.verify(cue="unique cue", policy=policy, limits=limited)
        self.assertEqual(caught.exception.code, Code.RECALL_INCOMPLETE)
        self.put((self.spec("fail", result="FAIL"),), sid="s2")
        rejected = self.verify(view=self.view("s2"), cue="unique cue",
                               policy=self.policy("pass", "other", "fail"),
                               limits=limited)
        self.assertEqual(rejected.decision.verdict, VerificationVerdict.REJECT)
        self.assertEqual(rejected.recall.result.status, RecallStatus.BUDGET_EXHAUSTED)

    def test_s09_ambiguous_recall_does_not_authorize_reuse(self):
        self.put((self.spec("first", payload="same cue"),
                  self.spec("second", payload="same cue")))
        with self.assertRaises(VerificationStoreError) as caught:
            self.verify(cue="same cue", policy=self.policy("first", "second"))
        self.assertEqual(caught.exception.code, Code.RECALL_INCOMPLETE)

    def test_s10_candidate_50_51_boundary(self):
        self.put(tuple(self.spec(f"case-{i:02d}") for i in range(50)))
        view50 = self.view()
        accepted = self.verify(view=view50)
        self.assertEqual(len(accepted.assessed_event_keys), 50)
        self.assertEqual(len(accepted.capture_gaps), 50)
        self.put((self.spec("case-50"),), sid="s2")
        with self.assertRaises(VerificationStoreError) as caught:
            self.verify(view=self.view("s2"))
        self.assertEqual(caught.exception.code, Code.LIMIT_EXCEEDED)

    def test_s10_distinct_reference_128_129_boundary(self):
        self.put_ref_matrix((("large", 128),))
        accepted = self.verify()
        self.assertEqual(len(accepted.capture_gaps), 128)
        self.put_ref_matrix((("extra", 1),), sid="s2")
        with self.assertRaises(VerificationStoreError) as caught:
            self.verify(view=self.view("s2"))
        self.assertEqual(caught.exception.code, Code.LIMIT_EXCEEDED)

    def test_s10_raw_byte_caps_and_aggregate_boundary(self):
        one_mib = 1024 * 1024
        self.put(tuple(self.sized_spec(f"big-{i}", one_mib) for i in range(8)))
        output = self.verify(policy=self.policy(*(f"big-{i}" for i in range(8))))
        self.assertEqual(output.decision.verdict, VerificationVerdict.REUSE)
        self.assertEqual(len(output.decision.checks), 8)
        self.put((self.sized_spec("big-8", one_mib),), sid="s2")
        with self.assertRaises(VerificationStoreError) as caught:
            self.verify(view=self.view("s2"),
                        policy=self.policy(*(f"big-{i}" for i in range(9))))
        self.assertEqual(caught.exception.code, Code.LIMIT_EXCEEDED)

    def test_s10_single_material_mib_plus_one(self):
        self.put((self.sized_spec("oversized", 1024 * 1024 + 1),))
        with patch("src.memory.verification_store.read_archived_source",
                   side_effect=AssertionError("adapter must preflight metadata")):
            with self.assertRaises(VerificationStoreError) as caught:
                self.verify(policy=self.policy("oversized"))
        self.assertEqual(caught.exception.code, Code.LIMIT_EXCEEDED)

    def test_s10_corrupt_persisted_source_size_rejected(self):
        self.put((self.spec("seed"),))
        view = self.view()
        self.db.execute("MATCH (s:CFSourceRevision {project_id:$project}) "
                        "SET s.archive_size=1", {"project": "p"})
        with self.assertRaises(VerificationStoreError) as caught:
            self.verify(view=view, policy=self.policy("seed"))
        self.assertIn(caught.exception.code,
                      (Code.PROJECTION_INTEGRITY, Code.STORE_NOT_READY))

    def test_s11_forged_returned_projection_episode_cutoff_and_ref(self):
        self.put((self.spec("seed", payload="known cue"),))
        view = self.view()
        policy = self.policy("seed")
        original = verification_store_module.recall_from_store

        def altered(kind):
            def call(*args, **kwargs):
                result = original(*args, **kwargs)
                first = result.result.recalled[0]
                if kind == "projection":
                    return replace(result, projection_digest="0" * 64)
                if kind == "cutoff":
                    return replace(result, view=replace(view, max_sequence=0))
                if kind == "episode":
                    bad = replace(first, episode=replace(first.episode, sequence=99))
                else:
                    input_bad = replace(first.episode.episode.input, source_refs=())
                    prepared_bad = replace(first.episode.episode, input=input_bad)
                    bad = replace(first, episode=replace(first.episode, episode=prepared_bad))
                return replace(result, result=replace(result.result,
                                                      recalled=(bad,) + result.result.recalled[1:]))
            return call

        for kind in ("projection", "cutoff", "episode", "ref"):
            with self.subTest(kind=kind), patch(
                    "src.memory.verification_store.recall_from_store", side_effect=altered(kind)):
                with self.assertRaises(VerificationStoreError) as caught:
                    self.verify(view=view, policy=policy, cue="known cue")
                self.assertEqual(caught.exception.code, Code.PROJECTION_INTEGRITY)

    def test_s11_malformed_fresh_ledger_is_projection_error(self):
        self.put((self.spec("seed"),))
        view = self.view()
        with patch("src.memory.verification_store.read_episodes", return_value=(object(),)):
            with self.assertRaises(VerificationStoreError) as caught:
                self.verify(view=view, policy=self.policy("seed"))
        self.assertEqual(caught.exception.code, Code.PROJECTION_INTEGRITY)

    def test_s11_forged_reuse_cannot_omit_exact_fail_outcome(self):
        self.put((self.spec("pass", attempt="same"),
                  self.spec("fail", result="FAIL", attempt="same")))
        original = verification_store_module.assess

        def forged(*args):
            decision = original(*args)
            self.assertEqual(decision.verdict, VerificationVerdict.REJECT)
            self.assertEqual(len(decision.checks), 2)
            return replace(decision, outcomes=tuple(outcome for outcome in decision.outcomes
                                                    if outcome.recorded.result.value == "PASS"),
                           verdict=VerificationVerdict.REUSE,
                           claim_status=ClaimStatus.SUPPORTED_RECORDED_PASS)

        with patch("src.memory.verification_store.assess", side_effect=forged):
            with self.assertRaises(VerificationStoreError) as caught:
                self.verify(policy=self.policy("pass", "fail"))
        self.assertEqual(caught.exception.code, Code.PROJECTION_INTEGRITY)

    def test_s11_forged_applicability_cannot_match_incompatible_log(self):
        self.put((self.spec("other-version", versions=(("parser", "2.0"),)),))
        original = verification_store_module.assess

        def forged(*args):
            decision = original(*args)
            self.assertEqual(decision.verdict, VerificationVerdict.RETEST)
            wrong = replace(decision.outcomes[0],
                            applicability=ContextApplicability.MATCH)
            return replace(decision, outcomes=(wrong,), verdict=VerificationVerdict.REUSE,
                           claim_status=ClaimStatus.SUPPORTED_RECORDED_PASS)

        with patch("src.memory.verification_store.assess", side_effect=forged):
            with self.assertRaises(VerificationStoreError) as caught:
                self.verify(policy=self.policy("other-version"))
        self.assertEqual(caught.exception.code, Code.PROJECTION_INTEGRITY)

    def test_s11_forged_outcome_cannot_add_unsupported_source(self):
        self.put((self.spec("pass"),))
        original = verification_store_module.assess
        unsupported = EventSource("other-snapshot", self.records["pass"][2].candidate)

        def forged(*args):
            decision = original(*args)
            wrong = replace(decision.outcomes[0],
                            sources=decision.outcomes[0].sources + (unsupported,))
            return replace(decision, outcomes=(wrong,))

        with patch("src.memory.verification_store.assess", side_effect=forged):
            with self.assertRaises(VerificationStoreError) as caught:
                self.verify(policy=self.policy("pass"))
        self.assertEqual(caught.exception.code, Code.PROJECTION_INTEGRITY)

    def test_s11_source_free_recalled_episode_prevents_forged_reuse(self):
        self.put((self.spec("pass"),))
        no_source = EpisodeInput(
            self.scope, "producer", "source-free", EventKind.AGENT_MESSAGE,
            OriginKind.MODEL_GENERATED, None, "2026-01-02T03:04:06.000000Z",
            EventContext("task", "ENV-A", "model", (("parser", "1.0"),), None),
            "source free unique cue", (),
        )
        receipt = append_episode(self.db, self.archive,
                                 view=self.view(), request=no_source)
        policy = self.policy("pass")
        real = self.verify(cue="source free unique cue", policy=policy)
        self.assertIn(receipt.event_key, real.assessed_event_keys)
        self.assertEqual(real.decision.verdict, VerificationVerdict.RETEST)
        original = verification_store_module.assess

        def forged(*args):
            decision = original(*args)
            return replace(decision, verdict=VerificationVerdict.REUSE,
                           claim_status=ClaimStatus.SUPPORTED_RECORDED_PASS)

        with patch("src.memory.verification_store.assess", side_effect=forged):
            with self.assertRaises(VerificationStoreError) as caught:
                self.verify(cue="source free unique cue", policy=policy)
        self.assertEqual(caught.exception.code, Code.PROJECTION_INTEGRITY)

    def test_s11_same_attempt_configuration_conflict_cannot_be_omitted(self):
        self.put((self.spec("v1", attempt="same"),
                  self.spec("v2", attempt="same", versions=(("parser", "2.0"),))))
        original = verification_store_module.assess

        def forged(*args):
            decision = original(*args)
            self.assertEqual(decision.verdict, VerificationVerdict.REJECT)
            return replace(decision, outcomes=tuple(outcome for outcome in decision.outcomes
                                                    if outcome.applicability is
                                                    ContextApplicability.MATCH),
                           verdict=VerificationVerdict.REUSE,
                           claim_status=ClaimStatus.SUPPORTED_RECORDED_PASS)

        with patch("src.memory.verification_store.assess", side_effect=forged):
            with self.assertRaises(VerificationStoreError) as caught:
                self.verify(policy=self.policy("v1", "v2"))
        self.assertEqual(caught.exception.code, Code.PROJECTION_INTEGRITY)

    def test_s11_forged_lineage_and_verdict_rejected(self):
        self.put((self.spec("pass"),))
        original = verification_store_module.assess

        for mutation in (
            lambda decision: replace(decision, outcomes=(replace(
                decision.outcomes[0], lineage_key="0" * 64),)),
            lambda decision: replace(decision, verdict=VerificationVerdict.REJECT),
        ):
            with self.subTest(mutation=mutation), patch(
                    "src.memory.verification_store.assess",
                    side_effect=lambda *args: mutation(original(*args))):
                with self.assertRaises(VerificationStoreError) as caught:
                    self.verify(policy=self.policy("pass"))
                self.assertEqual(caught.exception.code, Code.PROJECTION_INTEGRITY)

    def test_s12_read_only_fingerprint_transaction_and_identity(self):
        self.put((self.spec("seed"),))
        view, target, policy = self.view(), self.target(), self.policy("seed")
        def graph_fingerprint():
            def rows(query):
                return sorted(C(dict(row)) for row in self.db.execute(query).fetchall())
            return (rows("MATCH (n) RETURN labels(n) AS l,properties(n) AS p"),
                    rows("MATCH (a)-[r]->(b) RETURN properties(a) AS a,type(r) AS t,"
                         "properties(r) AS r,properties(b) AS b"))
        before_db = graph_fingerprint()
        before_archive = sorted((str(path.relative_to(self.archive_root)),
                                 hashlib.sha256(path.read_bytes()).hexdigest())
                                for path in self.archive_root.rglob("*") if path.is_file())
        args = dict(view=view, target=target, policy=policy)
        first = self.verify(**args)
        self.assertEqual(first, self.verify(**args))
        with self.assertRaises(VerificationStoreError):
            self.verify(view=view, target=target,
                        policy=CapturePolicy(self.scope, (
                            CaptureBinding(self.scope, "0" * 64,
                                           self.records["seed"][1].record_digest,
                                           self.records["seed"][2]),)))
        self.assertIs(args["view"], view)
        self.assertIs(args["target"], target)
        self.assertIs(args["policy"], policy)
        self.assertEqual(graph_fingerprint(), before_db)
        self.assertEqual(sorted((str(path.relative_to(self.archive_root)),
                                 hashlib.sha256(path.read_bytes()).hexdigest())
                                for path in self.archive_root.rglob("*") if path.is_file()),
                         before_archive)
        self.db.autocommit = False
        self.db.execute("CREATE (:CallerPending {private:'must-not-commit'})")
        with self.assertRaises(VerificationStoreError) as caught:
            self.verify(**args)
        self.assertEqual(caught.exception.code, Code.STORE_UNAVAILABLE)
        self.assertFalse(self.db.autocommit)
        self.db.rollback()
        self.db.autocommit = True
        self.db.close()
        self.db = relate.connect(str(self.db_path), read_only=True)
        self.assertEqual(self.verify(**args), first)
        script = """
import relate, sys
from pathlib import Path
from src.evidence_archive import EvidenceArchive
from src.memory.episode_store import EpisodeView, read_episodes
from src.memory.verification import VerificationTarget
from src.memory.verification_store import CaptureBinding, CapturePolicy, verify_from_store
from src.memory.working_contracts import Scope
scope = Scope('p', 'actor')
view = EpisodeView(scope, 's1', 1)
with relate.connect(sys.argv[1], read_only=True) as db:
    archive = EvidenceArchive(Path(sys.argv[2]))
    item = read_episodes(db, archive, view=view)[0].episode
    policy = CapturePolicy(scope, (CaptureBinding(scope, item.event_key,
                            item.record_digest, item.input.source_refs[0]),))
    result = verify_from_store(db, archive, view=view,
               target=VerificationTarget(scope, 'fix-1', 'regression',
                                         'ENV-A', (('parser', '1.0'),)),
               cue='', goal='', capture_policy=policy)
    print(result.coverage_digest)
"""
        completed = subprocess.run((sys.executable, "-c", script,
                                    str(self.db_path), str(self.archive_root)),
                                   check=True, capture_output=True, text=True)
        self.assertEqual(completed.stdout.strip(), first.coverage_digest)

    def test_s13_nested_malformed_and_other_target_logs(self):
        malformed = self.spec("malformed", raw=(b"[" * 1500 + b"0" + b"]" * 1500))
        self.put((malformed,))
        malformed_only = self.verify(policy=self.policy("malformed"))
        self.assertEqual(malformed_only.decision.verdict, VerificationVerdict.NO_EVIDENCE)
        self.assertIsNone(malformed_only.decision.checks[0].parsed_outcome)
        self.put((self.spec("pass"),), sid="s2")
        combined = self.verify(view=self.view("s2"), policy=self.policy("malformed", "pass"))
        self.assertEqual(combined.decision.verdict, VerificationVerdict.RETEST)
        self.put((self.spec("fail", result="FAIL"),), sid="s3")
        failed = self.verify(view=self.view("s3"),
                             policy=self.policy("malformed", "pass", "fail"))
        self.assertEqual(failed.decision.verdict, VerificationVerdict.REJECT)
        other = self.verify(view=self.view("s3"),
                            target=self.target(solution="different"),
                            policy=self.policy("malformed", "pass", "fail"))
        self.assertNotEqual(other.decision.verdict, VerificationVerdict.REUSE)


if __name__ == "__main__":
    unittest.main()
