"""Independent primitive oracles for the pure, provisional M06 claim layer."""

import hashlib
import json
import subprocess
import sys
import unittest
from dataclasses import replace
from unittest.mock import patch

from src.memory.claim_contracts import (
    ClaimEntry, ClaimError, ClaimErrorCode, ClaimGroupStatus, ClaimKey, ClaimOrigin,
    ConceptKey, ConceptKind, EvidenceRef, Predicate, ValidityKind, ValidityWindow,
    ReplacementProposal, claim_id, concept_id, decode_entry, encode_entry,
    entry_id, project_claims, replacement_id, slot_id,
)
from src.memory.encoding import EventSource
from src.memory.verification import RecordedTest, TestResult, VerificationTarget
from src.memory.working_contracts import (
    CandidateKey, EvidenceKey, LocatorKind, OccurrenceKind, OccurrenceRef, Scope,
)


def C(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def H(value):
    return hashlib.sha256(C(value).encode("utf-8")).hexdigest()


class ClaimContractsAcceptance(unittest.TestCase):
    def setUp(self):
        self.scope = Scope("project", "actor")
        self.solution = ConceptKey(self.scope, ConceptKind.SOLUTION,
                                   "engineering", "fix-1")
        self.target = VerificationTarget(self.scope, "fix-1", "regression",
                                         "prod", (("parser", "1.0"),))

    def test_k01_exact_scoped_concept_ids_and_literal_oracle(self):
        key = self.solution
        wire = {"scope": {"actor_id": "actor", "project_id": "project"},
                "kind": "SOLUTION", "namespace": "engineering", "external_id": "fix-1"}
        self.assertEqual(concept_id(key), H(["concept/v1", wire["scope"],
                                              "SOLUTION", "engineering", "fix-1"]))
        self.assertEqual(key.to_wire(), wire)
        self.assertEqual(concept_id(key), concept_id(ConceptKey(
            self.scope, ConceptKind.SOLUTION, "engineering", "fix-1")))
        adversaries = (
            ConceptKey(self.scope, ConceptKind.TEST, "engineering", "fix-1"),
            ConceptKey(self.scope, ConceptKind.SOLUTION, "Engineering", "fix-1"),
            ConceptKey(self.scope, ConceptKind.SOLUTION, "engineering", "Fix-1"),
            ConceptKey(self.scope, ConceptKind.SOLUTION, "engineering|fix", "1"),
            ConceptKey(Scope("project", "other"), ConceptKind.SOLUTION,
                       "engineering", "fix-1"),
            ConceptKey(Scope("other", "actor"), ConceptKind.SOLUTION,
                       "engineering", "fix-1"),
        )
        self.assertEqual(len({concept_id(key), *(concept_id(x) for x in adversaries)}), 7)

    def test_k02_typed_directed_symmetric_relations(self):
        category = ConceptKey(self.scope, ConceptKind.CATEGORY, "engineering", "parser")
        test = ConceptKey(self.scope, ConceptKind.TEST, "engineering", "regression")
        isa = ClaimKey(self.solution, Predicate.IS_A, category, None)
        reversed_isa = ClaimKey(category, Predicate.IS_A, self.solution, None)
        related = ClaimKey(self.solution, Predicate.RELATED_TO, test, None)
        reversed_related = ClaimKey(test, Predicate.RELATED_TO, self.solution, None)
        self.assertNotEqual(claim_id(isa), claim_id(reversed_isa))
        self.assertEqual(claim_id(related), claim_id(reversed_related))
        self.assertNotEqual(slot_id(isa), slot_id(related))
        self.assertNotEqual(claim_id(isa), claim_id(related))
        for args in ((self.solution, Predicate.IS_A, self.solution, None),
                     (self.solution, Predicate.RELATED_TO, ConceptKey(
                         Scope("other", "actor"), ConceptKind.TEST, "engineering", "t"), None),
                     (self.solution, Predicate.IS_A, "parser", None),
                     (self.solution, Predicate.IS_A, category, self.target)):
            with self.subTest(args=args), self.assertRaises(ClaimError):
                ClaimKey(*args)

    def test_k03_outcomes_share_slot_but_not_claim_identity(self):
        passed = ClaimKey(self.solution, Predicate.TEST_OUTCOME, TestResult.PASS,
                          self.target)
        failed = ClaimKey(self.solution, Predicate.TEST_OUTCOME, TestResult.FAIL,
                          self.target)
        target_wire = {"scope": self.scope.to_wire(), "solution_id": "fix-1",
                       "test_id": "regression", "environment_id": "prod",
                       "component_versions": [["parser", "1.0"]]}
        slot = H(["claim-slot/v1", self.solution.to_wire(), "TEST_OUTCOME",
                  target_wire, None])
        self.assertEqual(slot_id(passed), slot_id(failed))
        self.assertEqual(slot_id(passed), slot)
        self.assertEqual(claim_id(passed), H(["claim/v1", slot, "PASS"]))
        self.assertEqual(claim_id(failed), H(["claim/v1", slot, "FAIL"]))
        for target in (VerificationTarget(self.scope, "fix-1", "regression", "prod",
                                          (("parser", "2.0"),)),
                       VerificationTarget(self.scope, "fix-1", "regression", "staging",
                                          (("parser", "1.0"),)),
                       VerificationTarget(self.scope, "fix-1", "regression", None, ())):
            self.assertNotEqual(slot_id(passed), slot_id(ClaimKey(
                self.solution, Predicate.TEST_OUTCOME, TestResult.PASS, target)))
        with self.assertRaises(ClaimError):
            ClaimKey(ConceptKey(self.scope, ConceptKind.TEST, "engineering", "fix-1"),
                     Predicate.TEST_OUTCOME, TestResult.PASS, self.target)

    def ref(self, event, occurrence=None, snapshot="s1", digest="a" * 64):
        source = EventSource(snapshot, CandidateKey(
            OccurrenceRef(self.scope.project_id, OccurrenceKind.SNAP_NODE,
                          occurrence or event),
            EvidenceKey(self.scope.project_id, "revision", LocatorKind.LINE,
                        "L1", 1, 1, "b" * 64)))
        return EvidenceRef(self.scope, H(["event", event]), digest, source)

    def entry(self, event, *, result=TestResult.PASS, target=None, sequence=1,
              occurred="2026-01-01T00:00:00.000000Z",
              observed="2026-01-03T00:00:00.000000Z", origin=ClaimOrigin.REPORTED_TEST,
              refs=None, validity=None):
        target = target or self.target
        key = ClaimKey(ConceptKey(self.scope, ConceptKind.SOLUTION, "engineering",
                                  target.solution_id), Predicate.TEST_OUTCOME,
                       result, target)
        refs = (self.ref(event),) if refs is None else refs
        recorded = (RecordedTest(self.scope, H(["event", event]), target.solution_id,
                                 target.test_id, event, target.environment_id,
                                 target.component_versions, result)
                    if origin is ClaimOrigin.REPORTED_TEST else None)
        return ClaimEntry(key, origin, H(["event", event]), "a" * 64,
                          sequence, occurred, observed, refs, recorded,
                          validity or ValidityWindow(ValidityKind.UNKNOWN, None, None))

    def test_k04_evidence_occurrence_identity_and_reported_structure(self):
        a = self.ref("event", occurrence="node-a")
        b = self.ref("event", occurrence="node-b")
        self.assertNotEqual(a, b)
        self.assertEqual(a.source.candidate.evidence, b.source.candidate.evidence)
        self.assertNotEqual(self.ref("event", snapshot="s2"), self.ref("event"))
        reported = self.entry("event", refs=(b, a))
        self.assertEqual(reported.refs, tuple(sorted((a, b), key=lambda r: C(r.to_wire()))))
        self.assertEqual(entry_id(reported), H(["claim-entry/v1", claim_id(reported.claim),
            "REPORTED_TEST", reported.event_key, reported.record_digest, 1,
            reported.occurred_at, reported.observed_at,
            [ref.to_wire() for ref in reported.refs], reported.recorded_test.to_wire(),
            {"kind": "UNKNOWN", "start": None, "end": None}]))
        with self.assertRaises(ClaimError):
            ClaimEntry(reported.claim, ClaimOrigin.PROPOSAL, reported.event_key,
                       reported.record_digest, 1, reported.occurred_at,
                       reported.observed_at, (a,), reported.recorded_test, reported.validity)
        with self.assertRaises(ClaimError):
            ClaimEntry(reported.claim, ClaimOrigin.REPORTED_TEST, reported.event_key,
                       reported.record_digest, 1, reported.occurred_at,
                       reported.observed_at, (a,), None, reported.validity)
        conflicting = self.entry("event", sequence=2)
        with self.assertRaises(ClaimError) as caught:
            project_claims(self.scope, (reported, conflicting), known_through=2,
                           effective_at="2026-01-02T00:00:00.000000Z")
        self.assertEqual(caught.exception.code, ClaimErrorCode.CONFLICTING_REFERENCE)

    def test_k04_mismatched_recorded_test_and_foreign_pointer_rejected(self):
        reported = self.entry("seed")
        with self.assertRaises(ClaimError):
            replace(reported, recorded_test=replace(reported.recorded_test,
                                                    result=TestResult.FAIL))
        with self.assertRaises(ClaimError):
            replace(reported, refs=(replace(reported.refs[0], record_digest="d" * 64),))
        with self.assertRaises(ClaimError) as caught:
            replace(reported, refs=(replace(reported.refs[0], scope=Scope("foreign", "actor")),))
        self.assertEqual(caught.exception.code, ClaimErrorCode.SCOPE_MISMATCH)

    def test_k05_incremental_grouping_preserves_conflict(self):
        v1 = self.entry("v1", sequence=1)
        v2_target = VerificationTarget(self.scope, "fix-1", "regression", "prod",
                                       (("parser", "2.0"),))
        v2 = self.entry("v2", target=v2_target, result=TestResult.FAIL, sequence=2)
        same_target_fail = self.entry("fail", result=TestResult.FAIL, sequence=3)
        extra_pass = self.entry("more", sequence=4)
        moment = "2026-01-02T00:00:00.000000Z"
        preview = project_claims(self.scope, (v1, v2, same_target_fail, extra_pass),
                                 known_through=4, effective_at=moment)
        self.assertEqual({group.slot_id: group.status for group in preview.groups},
                         {slot_id(v1.claim): ClaimGroupStatus.REPORTED_CONFLICT,
                          slot_id(v2.claim): ClaimGroupStatus.REPORTED_FAIL})
        self.assertEqual(tuple(entry_id(e) for e in preview.groups[0].entries),
                         tuple(entry_id(e) for e in sorted(preview.groups[0].entries,
                                                            key=lambda e: (e.known_sequence, entry_id(e)))))
        self.assertEqual(sum(len(group.entries) for group in preview.groups), 4)
        self.assertEqual(preview.authority, "NOT_AUTHORITY")

    def test_k05_proposal_and_unknown_configuration_are_not_reported_support(self):
        proposal = self.entry("proposal", origin=ClaimOrigin.PROPOSAL,
                              occurred=None, refs=())
        moment = "2026-01-02T00:00:00.000000Z"
        preview = project_claims(self.scope, (proposal,), known_through=1,
                                 effective_at=moment)
        self.assertEqual(preview.groups[0].status, ClaimGroupStatus.PROPOSAL_ONLY)
        self.assertEqual(preview.groups[0].unknown_time_entries, (entry_id(proposal),))
        unknown_target = VerificationTarget(self.scope, "fix-1", "regression", None, ())
        unknown = self.entry("unknown-config", target=unknown_target)
        preview = project_claims(self.scope, (unknown,), known_through=1,
                                 effective_at=moment, target=unknown_target)
        self.assertEqual(preview.groups[0].status, ClaimGroupStatus.UNKNOWN_CONTEXT)
        self.assertEqual(project_claims(self.scope, (), known_through=0,
                                        effective_at=moment).groups, ())

    def test_k06_known_and_effective_time_are_independent(self):
        late = self.entry("late", sequence=2,
                          occurred="2026-01-01T00:00:00.000000Z",
                          observed="2026-01-10T00:00:00.000000Z")
        unknown = self.entry("unknown", sequence=3, occurred=None)
        relation = ClaimKey(self.solution, Predicate.IS_A,
                            ConceptKey(self.scope, ConceptKind.CATEGORY,
                                       "engineering", "parser"), None)
        interval = ClaimEntry(relation, ClaimOrigin.PROPOSAL, H(["event", "interval"]),
                              "a" * 64, 1, None, "2026-01-10T00:00:00.000000Z", (), None,
                              ValidityWindow(ValidityKind.INTERVAL,
                                             "2026-01-01T00:00:00.000000Z",
                                             "2026-01-05T00:00:00.000000Z"))
        entries = (late, unknown, interval)
        before = project_claims(self.scope, entries, known_through=1,
                                effective_at="2026-01-01T00:00:00.000000Z")
        self.assertEqual([group.status for group in before.groups],
                         [ClaimGroupStatus.PROPOSAL_ONLY])
        middle = project_claims(self.scope, entries, known_through=3,
                                effective_at="2026-01-01T00:00:00.000000Z")
        self.assertEqual(sum(len(group.entries) for group in middle.groups), 3)
        outcome = next(group for group in middle.groups if group.slot_id == slot_id(late.claim))
        self.assertEqual(outcome.status, ClaimGroupStatus.REPORTED_PASS)
        self.assertEqual(outcome.unknown_time_entries, (entry_id(unknown),))
        end = project_claims(self.scope, entries, known_through=3,
                             effective_at="2026-01-05T00:00:00.000000Z")
        self.assertEqual(len(end.groups), 1)

    def test_k07_replacement_proposals_remain_pending(self):
        old = self.entry("old", sequence=1)
        new = self.entry("new", result=TestResult.FAIL, sequence=2)
        correction = self.ref("correction")
        first = ReplacementProposal(claim_id(old.claim), claim_id(new.claim),
                                    correction, 3, "2026-01-03T00:00:00.000000Z",
                                    "2026-01-04T00:00:00.000000Z")
        second = ReplacementProposal(claim_id(old.claim), claim_id(new.claim),
                                     self.ref("other-correction"), 4,
                                     "2026-01-04T00:00:00.000000Z",
                                     "2026-01-05T00:00:00.000000Z")
        self.assertEqual(replacement_id(first), H(["claim-replacement/v1",
            claim_id(old.claim), claim_id(new.claim), correction.to_wire(), 3,
            "2026-01-03T00:00:00.000000Z", "2026-01-04T00:00:00.000000Z"]))
        early = project_claims(self.scope, (old, new), known_through=2,
                               effective_at="2026-01-04T00:00:00.000000Z",
                               replacements=(first, second))
        self.assertEqual(early.pending_replacements, ())
        later = project_claims(self.scope, (old, new), known_through=4,
                               effective_at="2026-01-04T00:00:00.000000Z",
                               replacements=(second, first, first))
        self.assertEqual(tuple(replacement_id(p) for p in later.pending_replacements),
                         tuple(sorted((replacement_id(first), replacement_id(second)))))
        self.assertEqual(later.groups[0].status, ClaimGroupStatus.REPORTED_CONFLICT)
        invalid = (
            ReplacementProposal(claim_id(old.claim), claim_id(old.claim), correction, 3,
                                first.effective_at, first.observed_at),
            ReplacementProposal("0" * 64, claim_id(new.claim), correction, 3,
                                first.effective_at, first.observed_at),
            ReplacementProposal(claim_id(new.claim), claim_id(old.claim), correction, 3,
                                first.effective_at, first.observed_at),
        )
        for proposal in invalid[:2]:
            with self.subTest(proposal=proposal), self.assertRaises(ClaimError):
                project_claims(self.scope, (old, new), known_through=4,
                               effective_at=first.effective_at, replacements=(proposal,))
        with self.assertRaises(ClaimError):
            project_claims(self.scope, (old, new), known_through=4,
                           effective_at=first.effective_at,
                           replacements=(first, invalid[2]))
        unrelated = self.entry("different", target=VerificationTarget(
            self.scope, "fix-1", "regression", "staging", (("parser", "1.0"),)),
            sequence=2)
        with self.assertRaises(ClaimError):
            project_claims(self.scope, (old, unrelated), known_through=4,
                           effective_at=first.effective_at,
                           replacements=(ReplacementProposal(
                               claim_id(old.claim), claim_id(unrelated.claim), correction,
                               3, first.effective_at, first.observed_at),))

    def test_k07_target_filtered_replacements_remain_pending_and_preserve_conflict(self):
        old = self.entry("old", sequence=1)
        new = self.entry("new", result=TestResult.FAIL, sequence=2)
        moment = "2026-01-03T00:00:00.000000Z"
        proposal = ReplacementProposal(
            claim_id(old.claim), claim_id(new.claim), self.ref("correction"),
            3, moment, moment)
        other_target = replace(self.target, environment_id="staging")
        unrelated = self.entry("unrelated", target=other_target, sequence=2)
        absent_target = replace(self.target, environment_id="development")
        for target, expected_entries, expected_pending, expected_status in (
                (self.target, (old, new), (proposal,), ClaimGroupStatus.REPORTED_CONFLICT),
                (other_target, (unrelated,), (), ClaimGroupStatus.REPORTED_PASS),
                (absent_target, (), (), None)):
            with self.subTest(target=target):
                preview = project_claims(
                    self.scope, (old, new, unrelated), known_through=3,
                    effective_at=moment, target=target, replacements=(proposal,))
                self.assertEqual(preview.pending_replacements, expected_pending)
                self.assertEqual(preview.authority, "NOT_AUTHORITY")
                self.assertEqual(tuple(entry for group in preview.groups
                                       for entry in group.entries), expected_entries)
                self.assertEqual(tuple(group.status for group in preview.groups),
                                 () if expected_status is None else (expected_status,))
                if target == self.target:
                    self.assertEqual(set(preview.groups[0].claims),
                                     {old.claim, new.claim})

    def test_k07_target_filtered_replacements_respect_historical_cutoffs(self):
        old = self.entry("old", sequence=1)
        new = self.entry("new", result=TestResult.FAIL, sequence=2)
        moment = "2026-01-03T00:00:00.000000Z"
        proposal = ReplacementProposal(
            claim_id(old.claim), claim_id(new.claim), self.ref("correction"),
            3, moment, moment)
        for known_through, effective_at, expected_entries, expected_pending in (
                (1, moment, (old,), ()),
                (2, moment, (old, new), ()),
                (3, "2026-01-02T00:00:00.000000Z", (old, new), ()),
                (3, moment, (old, new), (proposal,))):
            with self.subTest(known_through=known_through, effective_at=effective_at):
                preview = project_claims(
                    self.scope, (old, new), known_through=known_through,
                    effective_at=effective_at, target=self.target,
                    replacements=(proposal,))
                self.assertEqual(preview.pending_replacements, expected_pending)
                self.assertEqual(preview.groups[0].entries, expected_entries)
                self.assertEqual(preview.groups[0].status,
                                 ClaimGroupStatus.REPORTED_PASS if known_through == 1
                                 else ClaimGroupStatus.REPORTED_CONFLICT)
                self.assertEqual(preview.authority, "NOT_AUTHORITY")

    def test_k07_foreign_replacement_evidence_and_early_sequence_rejected(self):
        old = self.entry("old", sequence=1)
        new = self.entry("new", result=TestResult.FAIL, sequence=2)
        first = ReplacementProposal(claim_id(old.claim), claim_id(new.claim),
                                    self.ref("correction"), 3,
                                    "2026-01-03T00:00:00.000000Z",
                                    "2026-01-04T00:00:00.000000Z")
        foreign = replace(first, evidence=replace(
            first.evidence, scope=Scope("other", "actor"),
            source=replace(first.evidence.source, candidate=replace(
                first.evidence.source.candidate,
                occurrence=replace(first.evidence.source.candidate.occurrence,
                                   project_id="other"),
                evidence=replace(first.evidence.source.candidate.evidence,
                                 project_id="other")))))
        for proposal in (foreign, replace(first, known_sequence=2)):
            with self.subTest(proposal=proposal), self.assertRaises(ClaimError):
                project_claims(self.scope, (old, new), known_through=3,
                               effective_at=first.effective_at,
                               replacements=(proposal,))

    def test_k07_replacement_event_digest_mismatch_rejected(self):
        old = self.entry("old", sequence=1)
        new = self.entry("new", result=TestResult.FAIL, sequence=2)
        conflicting_evidence = replace(
            self.ref("old"),
            record_digest="d" * 64,
        )
        proposal = ReplacementProposal(
            claim_id(old.claim), claim_id(new.claim), conflicting_evidence, 3,
            "2026-01-03T00:00:00.000000Z",
            "2026-01-04T00:00:00.000000Z",
        )
        with self.assertRaises(ClaimError) as caught:
            project_claims(self.scope, (old, new), known_through=3,
                           effective_at=proposal.effective_at,
                           replacements=(proposal,))
        self.assertEqual(caught.exception.code, ClaimErrorCode.CONFLICTING_REFERENCE)

    def test_k07_replacement_event_sequence_mismatch_rejected(self):
        old = self.entry("old", sequence=1)
        new = self.entry("new", result=TestResult.FAIL, sequence=2)
        proposal = ReplacementProposal(
            claim_id(old.claim), claim_id(new.claim), self.ref("old"), 3,
            "2026-01-03T00:00:00.000000Z",
            "2026-01-04T00:00:00.000000Z",
        )
        with self.assertRaises(ClaimError) as caught:
            project_claims(self.scope, (old, new), known_through=3,
                           effective_at=proposal.effective_at,
                           replacements=(proposal,))
        self.assertEqual(caught.exception.code, ClaimErrorCode.CONFLICTING_REFERENCE)

    def test_k08_strict_canonical_entry_codec(self):
        entry = self.entry("codec")
        raw = encode_entry(entry)
        self.assertEqual(raw, C(entry.to_wire()))
        self.assertEqual(decode_entry(raw), entry)
        wire = json.loads(raw)
        malformed = []
        malformed.append(raw.replace('"claim":', '"unexpected":1,"claim":', 1))
        malformed.append(raw.replace('"claim":', '"claim":{},"claim":', 1))
        malformed.append(raw.replace('"event_key":', '"missing_event_key":', 1))
        malformed.append(json.dumps(wire, indent=2))
        malformed.append(raw.replace('"known_sequence":1', '"known_sequence":true'))
        malformed.append(raw.replace('"result":"PASS"', '"result":"UNKNOWN"'))
        malformed.append(raw.replace('"locator_literal":"L1"',
                                     '"locator_literal":"L2"'))
        malformed.append(raw.replace('"codec"', '"\\ud800"'))
        malformed.append("[" * 1200 + "0" + "]" * 1200)
        for candidate in malformed:
            with self.subTest(candidate=candidate[:60]), self.assertRaises(ClaimError) as caught:
                decode_entry(candidate)
            self.assertEqual(caught.exception.code, ClaimErrorCode.INVALID_INPUT)

    def test_k09_raw_entry_replacement_and_ref_count_boundaries(self):
        moment = "2026-01-02T00:00:00.000000Z"
        entries = tuple(self.entry(f"event-{i:03d}", sequence=i + 1)
                        for i in range(128))
        self.assertEqual(sum(len(group.entries) for group in project_claims(
            self.scope, entries, known_through=128, effective_at=moment).groups), 128)
        with self.assertRaises(ClaimError) as caught:
            project_claims(self.scope, entries + (self.entry("extra", sequence=129),),
                           known_through=128, effective_at=moment)
        self.assertEqual(caught.exception.code, ClaimErrorCode.LIMIT_EXCEEDED)
        first = entries[0]
        refs128 = tuple(self.ref("event-000", occurrence=f"occ-{i:03d}")
                        for i in range(128))
        self.assertEqual(len(replace(first, refs=refs128).refs), 128)
        with self.assertRaises(ClaimError) as caught:
            replace(first, refs=refs128 + (refs128[0],))
        self.assertEqual(caught.exception.code, ClaimErrorCode.LIMIT_EXCEEDED)
        old, new = self.entry("old", sequence=1), self.entry(
            "new", sequence=2, result=TestResult.FAIL)
        replacements = tuple(ReplacementProposal(
            claim_id(old.claim), claim_id(new.claim), self.ref(f"correction-{i}"),
            i + 3, moment, moment) for i in range(128))
        self.assertEqual(len(project_claims(
            self.scope, (old, new), known_through=130, effective_at=moment,
            replacements=replacements).pending_replacements), 128)
        with self.assertRaises(ClaimError) as caught:
            project_claims(self.scope, (old, new), known_through=130,
                           effective_at=moment, replacements=replacements + (replacements[0],))
        self.assertEqual(caught.exception.code, ClaimErrorCode.LIMIT_EXCEEDED)

    def test_k09_raw_total_refs_512_513_before_dedup(self):
        def wide(event, sequence, count):
            return self.entry(event, sequence=sequence, refs=tuple(
                self.ref(event, occurrence=f"{event}-{i:03d}") for i in range(count)))
        entries = tuple(wide(f"e{i}", i + 1, 128) for i in range(4))
        moment = "2026-01-02T00:00:00.000000Z"
        self.assertEqual(sum(len(group.entries) for group in project_claims(
            self.scope, entries, known_through=4, effective_at=moment).groups), 4)
        with self.assertRaises(ClaimError) as caught:
            project_claims(self.scope, entries + (wide("e4", 5, 1),),
                           known_through=5, effective_at=moment)
        self.assertEqual(caught.exception.code, ClaimErrorCode.LIMIT_EXCEEDED)

    def test_k09_duplicate_raw_refs_count_before_collapse(self):
        entries = tuple(self.entry(f"duplicate-{i}", sequence=i + 1,
                                   refs=(self.ref(f"duplicate-{i}"),) * 128)
                        for i in range(4))
        self.assertEqual([len(entry.refs) for entry in entries], [1] * 4)
        moment = "2026-01-02T00:00:00.000000Z"
        self.assertEqual(len(project_claims(self.scope, entries, known_through=4,
                                            effective_at=moment).groups), 1)
        with self.assertRaises(ClaimError) as caught:
            project_claims(self.scope, entries + (self.entry("extra", sequence=5),),
                           known_through=5, effective_at=moment)
        self.assertEqual(caught.exception.code, ClaimErrorCode.LIMIT_EXCEEDED)

    def test_k09_real_two_and_eight_mib_serialized_boundaries(self):
        cap = 2 * 1024 * 1024
        control = "\x01" * 256
        scope = Scope(control, control)
        versions = tuple(("\x01" * 253 + f"{i:03d}", control) for i in range(72))
        target = VerificationTarget(scope, control, control, control, versions)

        def sized_entry(event, sequence):
            event_key = H(["large", event])
            claim = ClaimKey(ConceptKey(scope, ConceptKind.SOLUTION, "engineering",
                                        control), Predicate.TEST_OUTCOME, TestResult.PASS,
                             target)
            refs = []
            for i in range(128):
                source = EventSource(control, CandidateKey(
                    OccurrenceRef(control, OccurrenceKind.SNAP_NODE,
                                  "\x01" * 253 + f"{i:03d}"),
                    EvidenceKey(control, control, LocatorKind.LINE,
                                "L1:" + "\x01" * 253, 1, 1, "b" * 64)))
                refs.append(EvidenceRef(scope, event_key, "c" * 64, source))
            recorded = RecordedTest(scope, event_key, control, control, control,
                                    control, versions, TestResult.PASS)
            base = ClaimEntry(claim, ClaimOrigin.REPORTED_TEST, event_key, "c" * 64,
                              sequence, "2026-01-01T00:00:00.000000Z",
                              "2026-01-01T00:00:00.000000Z", (refs[0],), recorded,
                              ValidityWindow(ValidityKind.UNKNOWN, None, None))
            wire = base.to_wire()
            wire["refs"] = [ref.to_wire() for ref in refs]
            excess = len(C(wire).encode("utf-8")) - cap
            self.assertGreater(excess, 6)
            self.assertLess(excess, 253 * 6)
            remove, remainder = divmod(excess, 6)
            first = refs[0]
            # Each escaped U+0001 consumes six bytes. The ASCII tail resolves
            # the residual one-to-five bytes while staying within 256 chars.
            tail = "\x01" * (253 - remove)
            if remainder:
                tail = tail[:-1] + "X" * (6 - remainder)
            evidence = replace(first.source.candidate.evidence,
                               locator_literal="L1:" + tail)
            refs[0] = replace(first, source=replace(
                first.source, candidate=replace(first.source.candidate,
                                                evidence=evidence)))
            result = replace(base, refs=tuple(refs))
            self.assertEqual(len(C(result.to_wire()).encode("utf-8")), cap)
            return result

        one = sized_entry("large-0", 1)
        self.assertEqual(len(encode_entry(one).encode("utf-8")), cap)
        self.assertEqual(decode_entry(encode_entry(one)), one)
        oversized = encode_entry(one) + " "
        with patch("src.memory.claim_contracts.json.loads",
                   side_effect=AssertionError("must reject before parsing")):
            with self.assertRaises(ClaimError) as caught:
                decode_entry(oversized)
        self.assertEqual(caught.exception.code, ClaimErrorCode.LIMIT_EXCEEDED)
        with self.assertRaises(ClaimError) as caught:
            ref = min(one.refs, key=lambda item:
                      len(item.source.candidate.evidence.locator_literal))
            evidence = replace(ref.source.candidate.evidence,
                               locator_literal=ref.source.candidate.evidence.locator_literal + "X")
            longer = replace(ref, source=replace(ref.source,
                                                candidate=replace(ref.source.candidate,
                                                                  evidence=evidence)))
            replace(one, refs=tuple(longer if item == ref else item for item in one.refs))
        self.assertEqual(caught.exception.code, ClaimErrorCode.LIMIT_EXCEEDED)
        entries = (one,) + tuple(sized_entry(f"large-{i}", i + 1) for i in range(1, 4))
        self.assertEqual(sum(len(C(entry.to_wire()).encode("utf-8")) for entry in entries),
                         8 * 1024 * 1024)
        moment = "2026-01-02T00:00:00.000000Z"
        self.assertEqual(sum(len(group.entries) for group in project_claims(
            scope, entries, known_through=4, effective_at=moment).groups), 4)
        extra = ClaimEntry(one.claim, ClaimOrigin.PROPOSAL, H(["large", "extra"]),
                           "c" * 64, 5, None, moment, (), None,
                           ValidityWindow(ValidityKind.UNKNOWN, None, None))
        with self.assertRaises(ClaimError) as caught:
            project_claims(scope, entries + (extra,),
                           known_through=5, effective_at=moment)
        self.assertEqual(caught.exception.code, ClaimErrorCode.LIMIT_EXCEEDED)

    def test_k10_permutation_immutability_no_io_and_fresh_import(self):
        entries = (self.entry("first", sequence=1),
                   self.entry("second", sequence=2, result=TestResult.FAIL))
        before = tuple(id(entry) for entry in entries)
        moment = "2026-01-02T00:00:00.000000Z"
        first = project_claims(self.scope, entries, known_through=2,
                               effective_at=moment)
        self.assertEqual(first, project_claims(self.scope, entries[::-1],
                                               known_through=2, effective_at=moment))
        self.assertEqual(before, tuple(id(entry) for entry in entries))
        with patch("builtins.open", side_effect=AssertionError("file I/O")), \
             patch("socket.socket", side_effect=AssertionError("network I/O")), \
             patch("time.time", side_effect=AssertionError("clock")), \
             patch("random.random", side_effect=AssertionError("random")):
            self.assertEqual(project_claims(self.scope, entries, known_through=2,
                                            effective_at=moment), first)
            self.assertEqual(decode_entry(encode_entry(entries[0])), entries[0])
        script = """
import sys
from src.memory.claim_contracts import ConceptKey, ConceptKind, concept_id
from src.memory.working_contracts import Scope
key = ConceptKey(Scope('project', 'actor'), ConceptKind.SOLUTION, 'engineering', 'fix-1')
assert not any(name in sys.modules for name in (
    'relate', 'src.memory.verification_store', 'src.memory.checkpoint_store'))
print(concept_id(key))
"""
        completed = subprocess.run((sys.executable, "-c", script), check=True,
                                   capture_output=True, text=True)
        self.assertEqual(completed.stdout.strip(), concept_id(self.solution))


if __name__ == "__main__":
    unittest.main()