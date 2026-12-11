"""Independent acceptance tests for the pure EVENT encoder."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import unittest
from dataclasses import replace
from unittest.mock import patch

from src.memory.encoding import (
    EncodeDisposition,
    EventContext,
    EpisodeInput,
    EventError,
    EventKind,
    EventSource,
    OriginKind,
    encode,
    prepare_event,
)
from src.memory.working_contracts import CandidateKey, EvidenceKey, LocatorKind, OccurrenceKind, OccurrenceRef, Scope


def canonical(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


def request(**changes):
    values = dict(
        scope=Scope("project-a", "actor-a"),
        producer_id="agent-a",
        event_id="event-a",
        kind=EventKind.USER_MESSAGE,
        origin=OriginKind.USER_REPORTED,
        occurred_at="2026-01-02T03:04:05.123456Z",
        observed_at="2026-01-02T03:04:06.000001Z",
        context=EventContext("task-a", "env-a", None, (("app", "1.0"),), None),
        payload="  Café\r\nline  ",
        source_refs=(),
    )
    values.update(changes)
    return EpisodeInput(**values)


def source(occurrence_id="node-a", snapshot_id="snapshot-a"):
    evidence = EvidenceKey("project-a", "rev-a", LocatorKind.LINE, "L1-L2", 1, 2, "a" * 64)
    key = CandidateKey(OccurrenceRef("project-a", OccurrenceKind.SNAP_NODE, occurrence_id), evidence)
    return EventSource(snapshot_id, key)


def malformed_source_digest():
    candidate = source().candidate
    object.__setattr__(candidate.evidence, "source_sha256", "bad-sha")
    return EventSource("snapshot-a", candidate)


def malformed_source_field(name, value):
    candidate = source().candidate
    object.__setattr__(candidate.evidence, name, value)
    return EventSource("snapshot-a", candidate)


class EpisodeEncodingIdentityTests(unittest.TestCase):
    def test_e01_literal_wire_and_independent_digest_fixture(self):
        prepared = prepare_event(request())
        scope = {"actor_id": "actor-a", "project_id": "project-a"}
        context = {
            "component_versions": [["app", "1.0"]],
            "environment_id": "env-a",
            "model_id": None,
            "prior_snapshot_id": None,
            "task_id": "task-a",
        }
        wire = {
            "context": context,
            "kind": "USER_MESSAGE",
            "observed_at": "2026-01-02T03:04:06.000001Z",
            "occurred_at": "2026-01-02T03:04:05.123456Z",
            "origin": "USER_REPORTED",
            "payload": "  Café\r\nline  ",
            "producer_id": "agent-a",
            "schema": 1,
            "scope": scope,
            "source_refs": [],
            "event_id": "event-a",
        }
        self.assertEqual(prepared.input.to_wire(), wire)
        self.assertEqual(prepared.event_key, "d7842532cf75e56b544e45d13261efa1d778912a4840745b8b186077c215640d")
        self.assertEqual(prepared.content_hash, "61718777aa2972065e1850a1b8b69200768472d690dcad297589938fd9ef3432")
        self.assertEqual(prepared.context_key, "7751542406fd5ef471007791d6cc0e3ca14afb0932be478c01a24f76a83ac2ae")
        self.assertEqual(prepared.record_digest, "9d06759b2c9f14bf86e25c75c4c2ba5199a0deb90d9dcf776208775403e4c2a5")
        # Keep the oracle implementation independent from production canonicalization.
        self.assertEqual(hashlib.sha256(canonical(["cf-event/v1", scope, "agent-a", "event-a"]).encode()).hexdigest(), prepared.event_key)
        self.assertEqual(hashlib.sha256("  Café\r\nline  ".encode("utf-8")).hexdigest(), prepared.content_hash)
        self.assertEqual(hashlib.sha256(canonical(["cf-event-context/v1", scope, context]).encode()).hexdigest(), prepared.context_key)
        self.assertEqual(hashlib.sha256(canonical(["cf-event-record/v1", wire]).encode()).hexdigest(), prepared.record_digest)

    def test_e02_content_reuse_does_not_collapse_occurrences_or_scope(self):
        first = prepare_event(request())
        other_event = prepare_event(request(event_id="event-b"))
        other_producer = prepare_event(request(producer_id="agent-b"))
        other_scope = prepare_event(request(scope=Scope("project-b", "actor-a")))
        self.assertEqual(first.content_hash, other_event.content_hash)
        self.assertNotEqual(first.event_key, other_event.event_key)
        self.assertNotEqual(first.event_key, other_producer.event_key)
        self.assertNotEqual(first.event_key, other_scope.event_key)
        self.assertEqual(first.input.payload, "  Café\r\nline  ")

    def test_e03_identical_retry_reuses_original_and_changes_conflict(self):
        existing = prepare_event(request())
        retry = encode(request(), existing)
        self.assertIs(retry.disposition, EncodeDisposition.REUSED)
        self.assertIs(retry.episode, existing)
        for changed in (
            request(payload="different"),
            request(context=EventContext("task-b", "env-a", None, (("app", "1.0"),), None)),
            request(observed_at="2026-01-02T03:04:07.000001Z"),
            request(kind=EventKind.AGENT_MESSAGE),
            request(origin=OriginKind.MODEL_GENERATED),
            request(source_refs=(source("node-other"),)),
        ):
            with self.subTest(changed=changed):
                with self.assertRaises(EventError) as caught:
                    encode(changed, existing)
                self.assertEqual(caught.exception.code.value, "EVENT_CONFLICT")
        self.assertEqual(existing, prepare_event(request()))

    def test_e04_component_versions_bind_context_but_not_payload(self):
        one = prepare_event(request(context=EventContext("task-a", "env-a", None, (("app", "1.0"),), None)))
        two = prepare_event(request(context=EventContext("task-a", "env-a", None, (("app", "2.0"),), None)))
        unknown = prepare_event(request(context=EventContext("task-a", "env-a", None, (), None)))
        self.assertEqual(one.content_hash, two.content_hash)
        self.assertNotEqual(one.context_key, two.context_key)
        # E4's prose says event keys differ, but E4's normative event_key
        # formula depends only on scope + producer + event ID. The exact
        # contract formula takes precedence: context and record identities
        # differ while the scoped occurrence key remains stable.
        self.assertEqual(one.event_key, two.event_key)
        self.assertNotEqual(one.record_digest, two.record_digest)
        self.assertNotEqual(one.context_key, unknown.context_key)

    def test_e04_same_event_id_changed_configuration_conflicts_new_id_is_distinct(self):
        original = request(context=EventContext("task-a", "env-a", None, (("app", "1.0"),), None))
        changed_configuration = request(context=EventContext("task-a", "env-a", None, (("app", "2.0"),), None))
        distinct_occurrence = request(event_id="event-b", context=changed_configuration.context)
        existing = prepare_event(original)
        changed = prepare_event(changed_configuration)
        distinct = prepare_event(distinct_occurrence)

        self.assertEqual(existing.event_key, changed.event_key)
        self.assertNotEqual(existing.context_key, changed.context_key)
        self.assertNotEqual(existing.record_digest, changed.record_digest)
        with self.assertRaises(EventError) as caught:
            encode(changed_configuration, existing)
        self.assertEqual(caught.exception.code.value, "EVENT_CONFLICT")
        self.assertEqual(existing, prepare_event(original))

        self.assertNotEqual(distinct.event_key, existing.event_key)
        expected_distinct_key = hashlib.sha256(canonical([
            "cf-event/v1", {"actor_id": "actor-a", "project_id": "project-a"},
            "agent-a", "event-b",
        ]).encode("utf-8")).hexdigest()
        self.assertEqual(distinct.event_key, expected_distinct_key)
        self.assertEqual(distinct.content_hash, existing.content_hash)
        self.assertIs(encode(distinct_occurrence).disposition, EncodeDisposition.NEW)

    def test_e05_distinct_observations_and_memberships_are_not_deduplicated(self):
        first = prepare_event(request(source_refs=(source("node-a", "snapshot-a"),)))
        second = prepare_event(request(source_refs=(source("node-b", "snapshot-a"),)))
        another_snapshot = prepare_event(request(source_refs=(source("node-a", "snapshot-b"),)))
        self.assertEqual(len(first.input.source_refs), 1)
        self.assertNotEqual(first.record_digest, second.record_digest)
        self.assertNotEqual(first.record_digest, another_snapshot.record_digest)

    def test_e06_permutations_and_exact_duplicates_normalize(self):
        a = source("node-a", "snapshot-a")
        b = source("node-b", "snapshot-b")
        first = prepare_event(request(source_refs=(a, b, a), context=EventContext("task-a", "env-a", None, (("z", "2"), ("a", "1")), None)))
        second = prepare_event(request(source_refs=(b, a), context=EventContext("task-a", "env-a", None, (("a", "1"), ("z", "2")), None)))
        self.assertEqual(first.input.to_wire(), second.input.to_wire())
        self.assertEqual(first.record_digest, second.record_digest)
        self.assertEqual(first.input.context.component_versions, (("a", "1"), ("z", "2")))
        with self.assertRaises(EventError) as caught:
            prepare_event(request(context=EventContext("task-a", "env-a", None, (("a", "1"), ("a", "2")), None)))
        self.assertEqual(caught.exception.code.value, "INVALID_INPUT")

    def test_e07_foreign_evidence_and_existing_scope_are_rejected(self):
        evidence = EvidenceKey("project-b", "rev-a", LocatorKind.LINE, "L1", 1, 1, "b" * 64)
        candidate = CandidateKey(OccurrenceRef("project-b", OccurrenceKind.SNAP_NODE, "node-a"), evidence)
        with self.assertRaises(EventError) as caught:
            prepare_event(request(source_refs=(EventSource("snapshot-a", candidate),)))
        self.assertEqual(caught.exception.code.value, "SCOPE_MISMATCH")
        existing = prepare_event(request(scope=Scope("project-b", "actor-a")))
        with self.assertRaises(EventError) as caught:
            encode(request(), existing)
        self.assertEqual(caught.exception.code.value, "SCOPE_MISMATCH")

    def test_e08_invalid_values_and_invalid_retry_are_typed(self):
        invalid_factories = (
            lambda: request(producer_id=" event "),
            lambda: request(event_id="a\x1fb"),
            lambda: request(event_id="\x00"),
            lambda: request(payload="\ud800"),
            lambda: request(kind="USER_MESSAGE"),
            lambda: request(source_refs=[]),
            lambda: EventContext("task-a", "env-a", None, [("app", "1")], None),
            lambda: EventSource("snapshot-a", CandidateKey(
                OccurrenceRef("project-a", OccurrenceKind.EVENT, "event-a"),
                EvidenceKey("project-a", "rev-a", LocatorKind.LINE, "L1", 1, 1, "c" * 64),
            )),
            lambda: EventSource("snapshot-a", CandidateKey(
                OccurrenceRef("project-a", OccurrenceKind.SYNTHETIC, "synthetic-a"),
                EvidenceKey("project-a", "rev-a", LocatorKind.LINE, "L1", 1, 1, "c" * 64),
            )),
            malformed_source_digest,
            lambda: malformed_source_field("locator_literal", "not-a-line"),
            lambda: malformed_source_field("locator_kind", LocatorKind.PAGE),
            lambda: malformed_source_field("end", True),
            lambda: request(producer_id="x" * 257),
        )
        for invalid in invalid_factories:
            with self.subTest(invalid=invalid):
                with self.assertRaises(EventError):
                    invalid()
        existing = prepare_event(request())
        with self.assertRaises(EventError) as caught:
            encode(request(kind="USER_MESSAGE"), existing)
        self.assertEqual(caught.exception.code.value, "INVALID_INPUT")

    def test_e08_nested_identity_ids_reject_nul_and_u001f(self):
        for control in ("\x00", "\x1f"):
            with self.subTest(control=ord(control), field="occurrence_id"):
                candidate = source().candidate
                changed = CandidateKey(
                    replace(candidate.occurrence, occurrence_id=f"node{control}a"),
                    candidate.evidence,
                )
                with self.assertRaises(EventError) as caught:
                    EventSource("snapshot-a", changed)
                self.assertEqual(caught.exception.code.value, "INVALID_INPUT")
            with self.subTest(control=ord(control), field="revision_id"):
                candidate = source().candidate
                changed = CandidateKey(
                    candidate.occurrence,
                    replace(candidate.evidence, revision_id=f"rev{control}a"),
                )
                with self.assertRaises(EventError) as caught:
                    EventSource("snapshot-a", changed)
                self.assertEqual(caught.exception.code.value, "INVALID_INPUT")
            with self.subTest(control=ord(control), field="project_id"):
                candidate = source().candidate
                project_id = f"project{control}a"
                changed = CandidateKey(
                    replace(candidate.occurrence, project_id=project_id),
                    replace(candidate.evidence, project_id=project_id),
                )
                with self.assertRaises(EventError) as caught:
                    EventSource("snapshot-a", changed)
                self.assertEqual(caught.exception.code.value, "INVALID_INPUT")
        candidate = source().candidate
        permitted = CandidateKey(
            replace(candidate.occurrence, occurrence_id="node\x01a"),
            replace(candidate.evidence, revision_id="rev\x01a"),
        )
        self.assertEqual(EventSource("snapshot-a", permitted).candidate, permitted)

    def test_e09_timestamp_precision_unknown_and_chronology(self):
        first = prepare_event(request(occurred_at=None))
        precise = prepare_event(request(occurred_at="2026-01-02T03:04:05.123457Z"))
        self.assertIsNone(first.input.occurred_at)
        self.assertNotEqual(first.record_digest, precise.record_digest)
        for stamp in ("2026-02-30T03:04:05.000000Z", "2026-01-02T03:04:05Z", "2026-01-02T03:04:05.000000+00:00", "2026-01-02T03:04:05.000000z"):
            with self.subTest(stamp=stamp):
                with self.assertRaises(EventError):
                    request(observed_at=stamp)
        with self.assertRaises(EventError):
            request(occurred_at="2026-01-02T03:04:06.000002Z")

    def test_e10_payload_is_verbatim_including_empty_and_line_endings(self):
        empty = prepare_event(request(payload=""))
        crlf = prepare_event(request(payload="a\r\nb"))
        lf = prepare_event(request(payload="a\nb"))
        spaced = prepare_event(request(payload=" a\nb "))
        decomposed = prepare_event(request(payload="e\u0301"))
        composed = prepare_event(request(payload="é"))
        self.assertEqual(empty.content_hash, hashlib.sha256(b"").hexdigest())
        self.assertNotEqual(crlf.content_hash, lf.content_hash)
        self.assertNotEqual(lf.content_hash, spaced.content_hash)
        self.assertNotEqual(decomposed.content_hash, composed.content_hash)
        self.assertEqual(crlf.input.payload, "a\r\nb")

    def test_e11_payload_version_and_source_limits_are_exact_and_pre_dedup(self):
        self.assertEqual(len(prepare_event(request(payload="x" * 16_384)).input.payload.encode()), 16_384)
        with self.assertRaises(EventError) as caught:
            request(payload="x" * 16_385)
        self.assertEqual(caught.exception.code.value, "LIMIT_EXCEEDED")
        versions = tuple((f"c{i:03}", "v1") for i in range(128))
        self.assertEqual(len(prepare_event(request(context=EventContext(None, None, None, versions, None))).input.context.component_versions), 128)
        with self.assertRaises(EventError) as caught:
            EventContext(None, None, None, versions + (versions[0],), None)
        self.assertEqual(caught.exception.code.value, "LIMIT_EXCEEDED")
        repeated_source = source()
        self.assertEqual(len(prepare_event(request(source_refs=(repeated_source,) * 128)).input.source_refs), 1)
        with self.assertRaises(EventError) as caught:
            request(source_refs=(repeated_source,) * 129)
        self.assertEqual(caught.exception.code.value, "LIMIT_EXCEEDED")

    def test_e11_valid_control_character_ids_can_exceed_canonical_request_limit(self):
        control = "\x01"
        project_id = "p" + control * 255
        snapshot_id = "s" + control * 255
        revision_id = "r" + control * 255
        locator = "L1:" + control * 253
        source_digest = "a" * 64
        self.assertEqual(tuple(len(value.encode("utf-8")) for value in
                               (project_id, snapshot_id, revision_id, locator)), (256,) * 4)

        sources = []
        primitive_sources = []
        for number in range(128):
            occurrence_id = f"{number:03d}" + control * 253
            self.assertEqual(len(occurrence_id.encode("utf-8")), 256)
            evidence = EvidenceKey(project_id, revision_id, LocatorKind.LINE,
                                   locator, 1, 1, source_digest)
            candidate = CandidateKey(
                OccurrenceRef(project_id, OccurrenceKind.SNAP_NODE, occurrence_id), evidence,
            )
            sources.append(EventSource(snapshot_id, candidate))
            primitive_sources.append({
                "snapshot_id": snapshot_id,
                "candidate": {
                    "occurrence": {"project_id": project_id, "kind": "SNAP_NODE",
                                   "occurrence_id": occurrence_id},
                    "evidence": {"project_id": project_id, "revision_id": revision_id,
                                 "locator_kind": "LINE", "locator_literal": locator,
                                 "start": 1, "end": 1, "source_sha256": source_digest},
                },
            })

        oversized = request(scope=Scope(project_id, "actor-a"),
                            context=EventContext(None, None, None, (), None),
                            payload="", source_refs=tuple(sources))
        self.assertEqual(len(oversized.source_refs), 128)
        self.assertEqual(len({entry.candidate for entry in oversized.source_refs}), 128)
        primitive_wire = {
            "schema": 1,
            "scope": {"actor_id": "actor-a", "project_id": project_id},
            "producer_id": "agent-a", "event_id": "event-a",
            "kind": "USER_MESSAGE", "origin": "USER_REPORTED",
            "occurred_at": "2026-01-02T03:04:05.123456Z",
            "observed_at": "2026-01-02T03:04:06.000001Z",
            "context": {"task_id": None, "environment_id": None, "model_id": None,
                        "component_versions": [], "prior_snapshot_id": None},
            "payload": "", "source_refs": primitive_sources,
        }
        self.assertEqual(primitive_wire, oversized.to_wire())
        serialized_bytes = len(json.dumps(
            primitive_wire, ensure_ascii=True, sort_keys=True,
            separators=(",", ":"), allow_nan=False,
        ).encode("utf-8"))
        self.assertEqual(serialized_bytes, 1_212_537)
        self.assertGreater(serialized_bytes, 1_048_576)
        with self.assertRaises(EventError) as caught:
            prepare_event(oversized)
        self.assertEqual(caught.exception.code.value, "LIMIT_EXCEEDED")

    def test_e12_features_are_sorted_unique_unicode_words_with_bounded_truncation(self):
        prepared = prepare_event(request(payload="Été été foo_bar Foo-bar don’t"))
        self.assertEqual(prepared.features, ("bar", "don", "foo", "t", "été"))
        words = " ".join(f"w{i:03}" for i in range(130))
        many = prepare_event(request(payload=words))
        expected = tuple(sorted(words.split())[:128])
        self.assertEqual(many.features, expected)
        self.assertTrue(many.features_truncated)
        self.assertFalse(prepare_event(request(payload=" ")).features_truncated)
        self.assertEqual(prepare_event(request(payload="")).features, ())

    def test_e13_all_origins_remain_unassessed(self):
        for origin in OriginKind:
            with self.subTest(origin=origin):
                encoded = prepare_event(request(origin=origin))
                self.assertEqual(encoded.source_status.value, "UNASSESSED")

    def test_e14_existing_derived_state_corruption_is_detected_and_retry_is_immutable(self):
        existing = prepare_event(request())
        before = (existing.input, existing.event_key, existing.content_hash, existing.context_key,
                  existing.record_digest, existing.features, existing.features_truncated, existing.source_status)
        result = encode(request(), existing)
        self.assertIs(result.episode, existing)
        self.assertEqual(before, (existing.input, existing.event_key, existing.content_hash, existing.context_key,
                                  existing.record_digest, existing.features, existing.features_truncated, existing.source_status))
        corrupted = (
            replace(existing, content_hash="0" * 64),
            replace(existing, context_key="0" * 64),
            replace(existing, record_digest="0" * 64),
            replace(existing, event_key="0" * 64),
            replace(existing, features=("not-derived",)),
            replace(existing, features_truncated=True),
            replace(existing, input=request(payload="tampered")),
        )
        for candidate in corrupted:
            with self.subTest(candidate=candidate):
                with self.assertRaises(EventError) as caught:
                    encode(request(), candidate)
                self.assertEqual(caught.exception.code.value, "EXISTING_INTEGRITY")
        invalid_status = prepare_event(request())
        object.__setattr__(invalid_status, "source_status", "VERIFIED")
        with self.assertRaises(EventError) as caught:
            encode(request(), invalid_status)
        self.assertEqual(caught.exception.code.value, "EXISTING_INTEGRITY")

    def test_e14_equal_but_wrong_typed_existing_fields_fail_integrity(self):
        valid = prepare_event(request())
        for field, value in (("source_status", "UNASSESSED"),
                             ("features_truncated", 0)):
            with self.subTest(field=field):
                forged = prepare_event(request())
                object.__setattr__(forged, field, value)
                self.assertEqual(forged, valid)  # str Enum and bool/int equality can mask types.
                with self.assertRaises(EventError) as caught:
                    encode(request(), forged)
                self.assertEqual(caught.exception.code.value, "EXISTING_INTEGRITY")

    def test_e15_pure_frozen_and_repeatable_across_fresh_processes(self):
        with patch("builtins.open", side_effect=AssertionError("filesystem access")), \
             patch("socket.create_connection", side_effect=AssertionError("network access")), \
             patch("time.time", side_effect=AssertionError("wall clock")), \
             patch("random.random", side_effect=AssertionError("randomness")):
            prepared = prepare_event(request())
        with self.assertRaises((AttributeError, TypeError)):
            prepared.input.event_id = "changed"
        script = (
            "import json; from src.memory.encoding import prepare_event; "
            "from tests.test_episode_encoding import request; "
            "p=prepare_event(request()); print(json.dumps([p.input.to_wire(),p.event_key,p.content_hash,p.context_key,p.record_digest,p.features,p.features_truncated],ensure_ascii=True,separators=(',',':')))"
        )
        env = os.environ.copy()
        outputs = [subprocess.check_output([sys.executable, "-c", script], text=True, env=env) for _ in range(2)]
        self.assertEqual(outputs[0], outputs[1])

    def test_e16_public_records_are_immutable_and_have_no_commit_receipt(self):
        prepared = prepare_event(request())
        result = encode(request())
        for value in (prepared.input, prepared.input.context, prepared, result):
            self.assertTrue(hasattr(type(value), "__slots__"))
            with self.assertRaises((AttributeError, TypeError)):
                value.extra = "mutable"
        self.assertFalse(hasattr(result, "committed"))
        self.assertFalse(hasattr(result, "receipt"))


if __name__ == "__main__":
    unittest.main()
