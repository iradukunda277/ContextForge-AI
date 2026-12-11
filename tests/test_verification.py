"""Independent literal evidence and decision oracles for pure M05 VERIFY."""

import hashlib
import json
import os
import subprocess
import sys
import unittest

from src.memory.encoding import (
    EpisodeInput, EventContext, EventKind, EventSource, OriginKind, prepare_event,
)
from src.memory.verification import (
    Attribution, ClaimStatus, ContextApplicability, MaterialAvailability, Reason,
    SourceIntegrity, SourceMaterial, VerificationTarget, VerificationVerdict,
    VerificationError, VerificationErrorCode, assess, verify_source,
)
from src.memory.working_contracts import (
    CandidateKey, EvidenceKey, LocatorKind, OccurrenceKind, OccurrenceRef, Scope,
)


SCOPE = Scope("p", "agent-a")
VERSIONS = (("parser", "1.0"),)


def canonical(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def event_key(event_id, scope=SCOPE):
    return hashlib.sha256(canonical([
        "cf-event/v1", scope.to_wire(), "producer", event_id,
    ])).hexdigest()


def source(raw, revision, *, start=1, end=None, locator=None, snapshot="snap",
           occurrence=None, scope=SCOPE):
    end = start if end is None else end
    literal = locator or (f"L{start}" if start == end else f"L{start}-L{end}")
    candidate = CandidateKey(
        OccurrenceRef(scope.project_id, OccurrenceKind.SNAP_NODE,
                      occurrence or f"occ-{revision}"),
        EvidenceKey(scope.project_id, revision, LocatorKind.LINE,
                    literal, start, end, hashlib.sha256(raw).hexdigest()),
    )
    return EventSource(snapshot, candidate)


def episode(event_id, refs=(), *, environment="ENV-A", versions=VERSIONS,
            kind=EventKind.TEST_RESULT, origin=OriginKind.TOOL_REPORTED,
            payload="all tests passed", scope=SCOPE):
    return prepare_event(EpisodeInput(
        scope, "producer", event_id, kind, origin, None,
        "2026-01-02T03:04:05.000000Z",
        EventContext("task", environment, "model", versions, None),
        payload, tuple(refs),
    ))


def log_wire(event_id, *, environment="ENV-A", versions=VERSIONS,
             result="PASS", attempt="attempt-1", solution="fix-1",
             test="regression", scope=SCOPE):
    return {
        "schema": "cf-test-outcome/v1", "scope": scope.to_wire(),
        "event_key": event_key(event_id, scope), "solution_id": solution,
        "test_id": test, "attempt_id": attempt,
        "environment_id": environment,
        "component_versions": [list(pair) for pair in versions], "result": result,
    }


def logged(event_id, revision, *, environment="ENV-A", versions=VERSIONS,
           result="PASS", attempt="attempt-1", solution="fix-1",
           test="regression", prefix=b"header\r\n", suffix=b"\n"):
    line = canonical(log_wire(event_id, environment=environment, versions=versions,
                              result=result, attempt=attempt, solution=solution,
                              test=test))
    raw = prefix + line + suffix
    line_number = 2 if prefix else 1
    ref = source(raw, revision, start=line_number)
    item = episode(event_id, (ref,), environment=environment, versions=versions)
    material = SourceMaterial(SCOPE, item.event_key, ref, MaterialAvailability.PRESENT, raw)
    return item, material


def target(*, environment="ENV-A", versions=VERSIONS, solution="fix-1",
           test="regression", scope=SCOPE):
    return VerificationTarget(scope, solution, test, environment, versions)


class VerificationAcceptance(unittest.TestCase):
    def test_v01_exact_archive_bytes_and_physical_line_excerpt_hash(self):
        raw = b"alpha\r\nbeta\n"
        first = source(raw, "r-first", locator="L1:segment")
        second = source(raw, "r-second", start=2)
        item = episode("bytes", (first, second), kind=EventKind.SOURCE_OBSERVATION,
                       origin=OriginKind.SOURCE_OBSERVED)
        for ref, excerpt in ((first, b"alpha\r\n"), (second, b"beta\n")):
            check = verify_source(item, SourceMaterial(
                SCOPE, item.event_key, ref, MaterialAvailability.PRESENT, raw))
            self.assertEqual(check.integrity, SourceIntegrity.VERIFIED_BYTES)
            self.assertEqual(check.attribution, Attribution.UNASSESSED)
            self.assertEqual(check.excerpt_sha256, hashlib.sha256(excerpt).hexdigest())
            self.assertIsNone(check.parsed_outcome)

    def test_v02_canonical_recorded_pass_conditionally_reuses(self):
        item, material = logged("pass", "rev-pass")
        decision = assess(target(), (item,), (material,))
        self.assertEqual(decision.verdict, VerificationVerdict.REUSE)
        self.assertEqual(decision.claim_status, ClaimStatus.SUPPORTED_RECORDED_PASS)
        self.assertEqual(decision.checks[0].integrity, SourceIntegrity.VERIFIED_BYTES)
        self.assertEqual(decision.checks[0].attribution, Attribution.MATCH)
        self.assertEqual(decision.outcomes[0].applicability, ContextApplicability.MATCH)
        self.assertEqual(decision.independent_lineages, 1)
        self.assertEqual(decision.reasons, (Reason.EXACT_PASS,))
        self.assertFalse(hasattr(decision, "execute"))

    def test_v03_version_specific_pass_fail_and_unknown_retest(self):
        v1 = logged("v1", "r1", versions=(("parser", "1.0"),), attempt="a1")
        v2 = logged("v2", "r2", versions=(("parser", "2.0"),),
                    result="FAIL", attempt="a2")
        items = (v1[0], v2[0])
        materials = (v1[1], v2[1])
        pass_decision = assess(target(versions=(("parser", "1.0"),)), items, materials)
        fail_decision = assess(target(versions=(("parser", "2.0"),)), items, materials)
        unknown = assess(target(environment="ENV-C", versions=()), items, materials)
        self.assertEqual(pass_decision.verdict, VerificationVerdict.REUSE)
        self.assertEqual(fail_decision.verdict, VerificationVerdict.REJECT)
        self.assertEqual(fail_decision.claim_status,
                         ClaimStatus.SUPPORTED_RECORDED_FAIL)
        self.assertEqual(unknown.verdict, VerificationVerdict.RETEST)
        self.assertEqual(len(pass_decision.outcomes), 2)
        self.assertEqual(len(fail_decision.outcomes), 2)
        self.assertEqual(len(unknown.outcomes), 2)

    def test_v04_missing_partial_and_conflicting_configurations(self):
        item, material = logged("config", "r-config")
        expected = (
            (target(environment=None), ContextApplicability.UNKNOWN),
            (target(versions=()), ContextApplicability.UNKNOWN),
            (target(versions=(("other", "7"),)), ContextApplicability.UNKNOWN),
            (target(environment="ENV-B"), ContextApplicability.MISMATCH),
            (target(versions=(("parser", "2.0"),)), ContextApplicability.MISMATCH),
        )
        for requested, applicability in expected:
            with self.subTest(target=requested):
                decision = assess(requested, (item,), (material,))
                self.assertEqual(decision.outcomes[0].applicability, applicability)
                self.assertEqual(decision.verdict, VerificationVerdict.RETEST)

    def test_v05_absent_tampered_invalid_and_empty_source_bytes(self):
        original = b"valid\n"
        ref = source(original, "r-original")
        item = episode("bad-material", (ref,))
        cases = (
            (MaterialAvailability.MISSING, None, SourceIntegrity.MISSING),
            (MaterialAvailability.UNAVAILABLE, None, SourceIntegrity.UNAVAILABLE),
            (MaterialAvailability.PRESENT, b"other\n", SourceIntegrity.HASH_MISMATCH),
        )
        for availability, raw, expected in cases:
            with self.subTest(expected=expected):
                material = SourceMaterial(SCOPE, item.event_key, ref, availability, raw)
                self.assertEqual(verify_source(item, material).integrity, expected)
                self.assertNotEqual(assess(target(), (item,), (material,)).verdict,
                                    VerificationVerdict.REUSE)
        for name, raw, line, expected in (
            ("utf8", b"\xff\n", 1, SourceIntegrity.INVALID_ENCODING),
            ("cr", b"a\rb\n", 1, SourceIntegrity.INVALID_ENCODING),
            ("range", b"one\n", 2, SourceIntegrity.INVALID_LOCATOR),
            ("empty", b"", 1, SourceIntegrity.INVALID_LOCATOR),
        ):
            with self.subTest(name=name):
                bound = source(raw, name, start=line)
                candidate = episode(name, (bound,))
                material = SourceMaterial(SCOPE, candidate.event_key, bound,
                                          MaterialAvailability.PRESENT, raw)
                self.assertEqual(verify_source(candidate, material).integrity, expected)
                decision = assess(target(), (candidate,), (material,))
                self.assertNotEqual(decision.verdict, VerificationVerdict.REUSE)
                self.assertIn(Reason.SOURCE_INVALID, decision.reasons)

    def test_v06_model_user_and_wrong_kind_never_promote_claim(self):
        for kind, origin in (
            (EventKind.TEST_RESULT, OriginKind.MODEL_GENERATED),
            (EventKind.TEST_RESULT, OriginKind.USER_REPORTED),
            (EventKind.USER_MESSAGE, OriginKind.TOOL_REPORTED),
        ):
            with self.subTest(kind=kind, origin=origin):
                raw = canonical(log_wire("unsupported")) + b"\n"
                ref = source(raw, f"{kind.value}-{origin.value}")
                item = episode("unsupported", (ref,), kind=kind, origin=origin)
                material = SourceMaterial(SCOPE, item.event_key, ref,
                                          MaterialAvailability.PRESENT, raw)
                decision = assess(target(), (item,), (material,))
                self.assertEqual(decision.verdict, VerificationVerdict.NO_EVIDENCE)
                self.assertEqual(decision.claim_status, ClaimStatus.UNASSESSED)
                self.assertEqual(decision.checks[0].integrity, SourceIntegrity.VERIFIED_BYTES)
                self.assertEqual(decision.checks[0].attribution, Attribution.UNASSESSED)
                self.assertIn(Reason.NON_TEST_ORIGIN, decision.reasons)

    def test_v07_exact_binding_scope_and_log_attribution(self):
        item, material = logged("bound", "r-bound")
        foreign = Scope("other", "agent-a")
        foreign_ref = source(material.raw, "foreign", scope=foreign)
        with self.assertRaises(VerificationError) as caught:
            verify_source(item, SourceMaterial(
                foreign, item.event_key, foreign_ref,
                MaterialAvailability.PRESENT, material.raw))
        self.assertEqual(caught.exception.code, VerificationErrorCode.SCOPE_MISMATCH)
        extra_ref = source(material.raw, "extra")
        for invalid in (
            SourceMaterial(SCOPE, item.event_key, extra_ref,
                           MaterialAvailability.PRESENT, material.raw),
            SourceMaterial(SCOPE, "0" * 64, material.source,
                           MaterialAvailability.PRESENT, material.raw),
            SourceMaterial(SCOPE, item.event_key,
                           EventSource("other-snapshot", material.source.candidate),
                           MaterialAvailability.PRESENT, material.raw),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(VerificationError) as caught:
                verify_source(item, invalid)
            self.assertEqual(caught.exception.code,
                             VerificationErrorCode.CONFLICTING_REFERENCE)
        for changed in (
            {"environment_id": "ENV-B"},
            {"event_key": "0" * 64},
            {"scope": {"actor_id": "foreign", "project_id": "p"}},
        ):
            with self.subTest(changed=changed):
                wire = log_wire("misattributed") | changed
                raw = canonical(wire) + b"\n"
                ref = source(raw, "r-" + next(iter(changed)))
                episode_value = episode("misattributed", (ref,))
                supplied = SourceMaterial(SCOPE, episode_value.event_key, ref,
                                          MaterialAvailability.PRESENT, raw)
                check = verify_source(episode_value, supplied)
                self.assertEqual(check.integrity, SourceIntegrity.VERIFIED_BYTES)
                self.assertEqual(check.attribution, Attribution.MISMATCH)
                self.assertIsNone(check.parsed_outcome)
                self.assertNotEqual(assess(target(), (episode_value,), (supplied,)).verdict,
                                    VerificationVerdict.REUSE)

    def test_v08_only_single_canonical_exact_schema_log_is_recognized(self):
        base = canonical(log_wire("schema"))
        malformed = (
            b"not-json", base[:-1] + b',"result":"FAIL"}',
            base.replace(b'"result":"PASS"', b'"result":NaN'),
            base.replace(b'"result":"PASS"', b'"result":true'),
            base[:-1] + b',"extra":1}',
            b" " + base,
            base.replace(b'"schema":"cf-test-outcome/v1"',
                         b'"schema":"other"'),
        )
        for index, line in enumerate(malformed):
            with self.subTest(index=index):
                raw = line + b"\n"
                ref = source(raw, f"bad-{index}")
                item = episode("schema", (ref,))
                material = SourceMaterial(SCOPE, item.event_key, ref,
                                          MaterialAvailability.PRESENT, raw)
                check = verify_source(item, material)
                self.assertEqual(check.integrity, SourceIntegrity.VERIFIED_BYTES)
                self.assertEqual(check.attribution, Attribution.UNASSESSED)
                self.assertIsNone(check.parsed_outcome)
                self.assertEqual(assess(target(), (item,), (material,)).verdict,
                                 VerificationVerdict.NO_EVIDENCE)
        raw = base + b"\nother\n"
        ref = source(raw, "multi", start=1, end=2)
        item = episode("schema", (ref,))
        check = verify_source(item, SourceMaterial(
            SCOPE, item.event_key, ref, MaterialAvailability.PRESENT, raw))
        self.assertEqual(check.integrity, SourceIntegrity.VERIFIED_BYTES)
        self.assertIsNone(check.parsed_outcome)
        self.assertEqual(assess(target(), (item,), (SourceMaterial(
            SCOPE, item.event_key, ref, MaterialAvailability.PRESENT, raw),)).verdict,
                         VerificationVerdict.NO_EVIDENCE)

    def test_v08_v13_deep_json_is_unrecognized_without_escaping_parser_error(self):
        raw = b"[" * 2000 + b"0" + b"]" * 2000 + b"\n"
        self.assertLessEqual(len(raw), 1024 * 1024)
        ref = source(raw, "r-deep")
        malformed = episode("deep", (ref,))
        material = SourceMaterial(SCOPE, malformed.event_key, ref,
                                  MaterialAvailability.PRESENT, raw)
        check = verify_source(malformed, material)
        self.assertEqual(check.integrity, SourceIntegrity.VERIFIED_BYTES)
        self.assertEqual(check.attribution, Attribution.UNASSESSED)
        self.assertIsNone(check.parsed_outcome)
        self.assertEqual(check.reasons, (Reason.UNRECOGNIZED_LOG,))
        alone = assess(target(), (malformed,), (material,))
        self.assertEqual(alone.verdict, VerificationVerdict.NO_EVIDENCE)

        passed, pass_material = logged("exact-deep", "r-exact-deep")
        mixed = assess(target(), (passed, malformed), (pass_material, material))
        self.assertEqual(mixed.verdict, VerificationVerdict.RETEST)
        self.assertEqual(mixed.claim_status, ClaimStatus.UNASSESSED)
        self.assertIn(Reason.INCOMPLETE_EVIDENCE, mixed.reasons)

    def test_v09_pass_fail_and_conflicting_attempts_reject_in_any_order(self):
        passed = logged("pass-conflict", "r-pass", attempt="a1")
        failed = logged("fail-conflict", "r-fail", result="FAIL", attempt="a2")
        for items, materials in (
            ((passed[0], failed[0]), (passed[1], failed[1])),
            ((failed[0], passed[0]), (failed[1], passed[1])),
        ):
            decision = assess(target(), items, materials)
            self.assertEqual(decision.verdict, VerificationVerdict.REJECT)
            self.assertEqual(decision.claim_status, ClaimStatus.CONFLICTING)
            self.assertIn(Reason.EXACT_CONFLICT, decision.reasons)
            self.assertEqual(decision.reasons, (Reason.EXACT_CONFLICT,
                                                Reason.EXACT_FAIL, Reason.EXACT_PASS))
            self.assertEqual({item.recorded.result.value for item in decision.outcomes},
                             {"PASS", "FAIL"})
        same_attempt = logged("same-attempt", "r-v2", versions=(("parser", "2.0"),),
                              attempt="a1")
        decision = assess(target(), (passed[0], same_attempt[0]),
                          (passed[1], same_attempt[1]))
        self.assertEqual(decision.verdict, VerificationVerdict.REJECT)
        self.assertEqual(decision.claim_status, ClaimStatus.CONFLICTING)

    def test_v10_copied_refs_and_same_attempt_count_one_lineage(self):
        wire = canonical(log_wire("copies")) + b"\n"
        first = source(wire, "r-one", snapshot="snap-one", occurrence="obs-one")
        second = source(wire, "r-two", snapshot="snap-two", occurrence="obs-two")
        altered_archive = b"header\n" + wire
        third = source(altered_archive, "r-three", start=2)
        item = episode("copies", (first, second, third))
        materials = tuple(SourceMaterial(SCOPE, item.event_key, ref,
                                         MaterialAvailability.PRESENT, raw)
                          for ref, raw in ((first, wire), (second, wire),
                                           (third, altered_archive)))
        expected_lineage = hashlib.sha256(canonical([
            "verify-lineage/v1", SCOPE.to_wire(), hashlib.sha256(wire).hexdigest(),
            1, 1,
        ])).hexdigest()
        third_lineage = hashlib.sha256(canonical([
            "verify-lineage/v1", SCOPE.to_wire(),
            hashlib.sha256(altered_archive).hexdigest(), 2, 2,
        ])).hexdigest()
        forward = assess(target(), (item,), materials)
        reverse = assess(target(), (item,), tuple(reversed(materials)))
        self.assertEqual(forward, reverse)
        self.assertEqual(forward.verdict, VerificationVerdict.REUSE)
        self.assertEqual(forward.independent_lineages, 1)
        self.assertEqual(len(forward.outcomes), 2)
        self.assertEqual({entry.lineage_key for entry in forward.outcomes},
                         {expected_lineage, third_lineage})
        copied = next(entry for entry in forward.outcomes
                      if entry.lineage_key == expected_lineage)
        self.assertEqual(set(copied.sources), {first, second})

    def test_v11_incomplete_pass_retests_and_exact_fail_rejects(self):
        passed = logged("pass-incomplete", "r-pass", attempt="pass")
        failed = logged("fail-incomplete", "r-fail", result="FAIL", attempt="fail")
        missing_raw = b"missing\n"
        missing_ref = source(missing_raw, "r-missing")
        missing_item = episode("missing", (missing_ref,))
        passing = assess(target(), (passed[0], missing_item), (passed[1],))
        failing = assess(target(), (failed[0], missing_item), (failed[1],))
        self.assertEqual(passing.verdict, VerificationVerdict.RETEST)
        self.assertEqual(passing.claim_status, ClaimStatus.UNASSESSED)
        self.assertIn(Reason.INCOMPLETE_EVIDENCE, passing.reasons)
        self.assertIn(Reason.SOURCE_MISSING, passing.reasons)
        self.assertEqual(failing.verdict, VerificationVerdict.REJECT)
        self.assertEqual(failing.claim_status, ClaimStatus.SUPPORTED_RECORDED_FAIL)

        other = logged("other-test", "r-other", test="unrelated", attempt="other")
        resolved = assess(target(), (passed[0], other[0]), (passed[1], other[1]))
        self.assertEqual(resolved.verdict, VerificationVerdict.REUSE)
        self.assertIn(Reason.TARGET_MISMATCH, resolved.reasons)
        tampered = SourceMaterial(SCOPE, missing_item.event_key, missing_ref,
                                  MaterialAvailability.PRESENT, b"tampered\n")
        self.assertEqual(assess(target(), (passed[0], missing_item),
                                (passed[1], tampered)).verdict, VerificationVerdict.RETEST)
        untrusted_wire = canonical(log_wire("untrusted")) + b"\n"
        untrusted_ref = source(untrusted_wire, "r-untrusted")
        untrusted_item = episode("untrusted", (untrusted_ref,),
                                 origin=OriginKind.MODEL_GENERATED)
        untrusted_material = SourceMaterial(SCOPE, untrusted_item.event_key,
                                            untrusted_ref,
                                            MaterialAvailability.PRESENT, untrusted_wire)
        unsupported = assess(target(), (passed[0], untrusted_item),
                             (passed[1], untrusted_material))
        self.assertEqual(unsupported.verdict, VerificationVerdict.RETEST)
        self.assertIn(Reason.NON_TEST_ORIGIN, unsupported.reasons)

    def test_v12_empty_and_unrelated_evidence_never_authorize(self):
        empty = assess(target(), (), ())
        self.assertEqual(empty.verdict, VerificationVerdict.NO_EVIDENCE)
        self.assertEqual(empty.reasons, (Reason.NO_CANDIDATE,))
        unrelated = logged("unrelated", "r-unrelated", solution="other-fix")
        decision = assess(target(), (unrelated[0],), (unrelated[1],))
        self.assertEqual(decision.verdict, VerificationVerdict.NO_EVIDENCE)
        self.assertEqual(decision.claim_status, ClaimStatus.UNASSESSED)
        self.assertEqual(decision.independent_lineages, 0)
        self.assertIn(Reason.TARGET_MISMATCH, decision.reasons)
        self.assertIn(Reason.NO_RECORDED_OUTCOME, decision.reasons)
        self.assertFalse(hasattr(decision, "execute"))

    def test_v13_material_and_reference_boundaries(self):
        megabyte = b"x" * (1024 * 1024)
        too_large = megabyte + b"x"
        for raw, expected in ((megabyte, False), (too_large, True)):
            ref = source(raw, f"one-{len(raw)}")
            item = episode(f"one-{len(raw)}", (ref,))
            if expected:
                with self.assertRaises(VerificationError) as caught:
                    SourceMaterial(SCOPE, item.event_key, ref,
                                   MaterialAvailability.PRESENT, raw)
                self.assertEqual(caught.exception.code,
                                 VerificationErrorCode.LIMIT_EXCEEDED)
            else:
                SourceMaterial(SCOPE, item.event_key, ref,
                               MaterialAvailability.PRESENT, raw)
        refs = tuple(source(megabyte, f"raw-{i}") for i in range(9))
        item = episode("raw-total", refs)
        materials = tuple(SourceMaterial(SCOPE, item.event_key, ref,
                                         MaterialAvailability.PRESENT, megabyte)
                          for ref in refs)
        self.assertEqual(assess(target(), (item,), materials[:8]).verdict,
                         VerificationVerdict.NO_EVIDENCE)
        with self.assertRaises(VerificationError) as caught:
            assess(target(), (item,), materials)
        self.assertEqual(caught.exception.code, VerificationErrorCode.LIMIT_EXCEEDED)

        one = SourceMaterial(SCOPE, item.event_key, refs[0],
                             MaterialAvailability.MISSING, None)
        self.assertEqual(assess(target(), (item,), (one,) * 128).verdict,
                         VerificationVerdict.NO_EVIDENCE)
        with self.assertRaises(VerificationError) as caught:
            assess(target(), (item,), (one,) * 129)
        self.assertEqual(caught.exception.code, VerificationErrorCode.LIMIT_EXCEEDED)
        many_refs = tuple(source(b"x", f"count-{i}") for i in range(128))
        many = episode("many-refs", many_refs)
        self.assertEqual(len(assess(target(), (many,), ()).checks), 128)
        extra = episode("extra-ref", (source(b"x", "count-128"),))
        with self.assertRaises(VerificationError) as caught:
            assess(target(), (many, extra), ())
        self.assertEqual(caught.exception.code, VerificationErrorCode.LIMIT_EXCEEDED)

    def test_v13_candidate_aggregate_strict_types_and_no_mutation(self):
        old, material = logged("immutable", "immutable-source")
        requested = target(versions=(("parser", "1.0"), ("parser", "1.0")))
        self.assertEqual(requested.component_versions, VERSIONS)
        target_versions = requested.component_versions
        raw = material.raw
        self.assertEqual(assess(requested, (old,), (material,)).verdict,
                         VerificationVerdict.REUSE)
        self.assertIs(requested.component_versions, target_versions)
        self.assertIs(material.raw, raw)
        with self.assertRaises(VerificationError) as caught:
            target(versions=(("parser", "1.0"), ("parser", "2.0")))
        self.assertEqual(caught.exception.code, VerificationErrorCode.INVALID_INPUT)
        for invalid in ("x\x00", "x\x1f", " " + "x"):
            with self.assertRaises(VerificationError):
                VerificationTarget(SCOPE, invalid, "test", "env", ())
        self.assertEqual(assess(target(), (old,) * 50, (material,)).verdict,
                         VerificationVerdict.REUSE)
        with self.assertRaises(VerificationError) as caught:
            assess(target(), (old,) * 51, (material,))
        self.assertEqual(caught.exception.code, VerificationErrorCode.LIMIT_EXCEEDED)

        long_refs = tuple(source(b"x", f"{i:03d}" + "\x01" * 253,
                                 occurrence=f"obs-{i}") for i in range(128))
        large = episode("aggregate", long_refs)
        record_size = len(canonical(large.input.to_wire()))
        self.assertGreater(record_size * 50, 8 * 1024 * 1024)
        allowed_copies = (8 * 1024 * 1024) // record_size
        self.assertLessEqual(allowed_copies, 50)
        self.assertEqual(len(assess(target(), (large,) * allowed_copies, ()).checks), 128)
        with self.assertRaises(VerificationError) as caught:
            assess(target(), (large,) * (allowed_copies + 1), ())
        self.assertEqual(caught.exception.code, VerificationErrorCode.LIMIT_EXCEEDED)

        for field, invalid in (("source_status", "UNASSESSED"),
                               ("features_truncated", 0)):
            with self.subTest(field=field):
                forged = logged("forged", "r-forged")[0]
                object.__setattr__(forged, field, invalid)
                with self.assertRaises(VerificationError) as caught:
                    assess(target(), (forged,), ())
                self.assertEqual(caught.exception.code,
                                 VerificationErrorCode.EXISTING_INTEGRITY)

    def test_v13_fresh_process_hash_seed_is_deterministic(self):
        script = """import json
from tests.test_verification import logged, target
from src.memory.verification import assess
a,b = logged('a','ra',attempt='aa'),logged('b','rb',attempt='bb')
d = assess(target(),(b[0],a[0]),(b[1],a[1]))
print(json.dumps([d.verdict.value,d.independent_lineages,
                  [c.event_key for c in d.checks],
                  [o.lineage_key for o in d.outcomes],
                  [r.value for r in d.reasons]]))
"""
        outputs = []
        for seed in ("1", "54321"):
            result = subprocess.run((sys.executable, "-c", script), check=True,
                                    capture_output=True, text=True,
                                    env={**os.environ, "PYTHONHASHSEED": seed})
            outputs.append(result.stdout)
        self.assertEqual(outputs[0], outputs[1])

    def test_v13_conflicting_duplicates_and_extra_material_fail_atomically(self):
        first = episode("same-id", payload="first")
        changed = episode("same-id", payload="second")
        with self.assertRaises(VerificationError) as caught:
            assess(target(), (first, changed), ())
        self.assertEqual(caught.exception.code,
                         VerificationErrorCode.CONFLICTING_REFERENCE)
        bound, present = logged("bound-duplicate", "r-duplicate")
        unavailable = SourceMaterial(SCOPE, bound.event_key, present.source,
                                     MaterialAvailability.UNAVAILABLE, None)
        with self.assertRaises(VerificationError) as caught:
            assess(target(), (bound,), (present, unavailable))
        self.assertEqual(caught.exception.code,
                         VerificationErrorCode.CONFLICTING_REFERENCE)
        extra = source(b"other", "r-extra")
        extra_material = SourceMaterial(SCOPE, bound.event_key, extra,
                                        MaterialAvailability.PRESENT, b"other")
        with self.assertRaises(VerificationError) as caught:
            assess(target(), (bound,), (present, extra_material))
        self.assertEqual(caught.exception.code,
                         VerificationErrorCode.CONFLICTING_REFERENCE)


if __name__ == "__main__":
    unittest.main()
