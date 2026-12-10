"""Independent acceptance fixtures for M01 v1.1 R01–R16."""

import hashlib
import itertools
import json
import unittest
from dataclasses import replace

from src.memory.context_budget import pack, validate_pack_current
from src.memory.focus import ordered_view, update_focus
from src.memory.refresh import refresh
from src.memory.working_contracts import (
    Applicability, BudgetSpec, BudgetUnit, CandidateKey, ContextKey, ErrorCode,
    EvidenceKey, FocusItem, FocusState, Integrity, LocatorKind, OccurrenceKind,
    OccurrenceRef, OperationKind, Outcome, PriorityTier, RefreshRequest,
    ResolveResult, ResolveStatus, Scope, TaskKey, WorkingMemoryError,
)


class RefreshAcceptance(unittest.TestCase):
    def setUp(self):
        self.context = ContextKey(TaskKey(Scope("project", "actor"), "task"), "goal", "snapshot", "epoch")
        self.initial = FocusState.initial(self.context)

    def item(self, name, *, text=None, tier=PriorityTier.RELEVANT,
             integrity=Integrity.VERIFIED, applicability=Applicability.MATCH,
             observed=0, revision="revision"):
        text = name if text is None else text
        evidence = EvidenceKey("project", revision, LocatorKind.LINE, "L01:note", 1, 1, "a" * 64)
        key = CandidateKey(OccurrenceRef("project", OccurrenceKind.EVENT, name), evidence)
        return FocusItem(self.context, key, text, hashlib.sha256(text.encode()).hexdigest(),
                         tier, integrity, applicability, observed, observed)

    def state(self, *items, step=0):
        return update_focus(self.initial, tuple(items), step=step).state

    def found(self, item, *, text=None, integrity=None, applicability=None):
        text = item.text if text is None else text
        return ResolveResult(self.context, item.key, ResolveStatus.FOUND, text,
                             hashlib.sha256(text.encode()).hexdigest(),
                             item.integrity if integrity is None else integrity,
                             item.applicability if applicability is None else applicability)

    def result(self, item, status):
        return ResolveResult(self.context, item.key, status, None, None, None, None)

    def request(self, state, keys=(), resolutions=(), *, step=None, kind=OperationKind.REFRESH,
                base_revision=None, context=None):
        return RefreshRequest(context or state.context,
                              state.revision if base_revision is None else base_revision,
                              state.step if step is None else step, kind,
                              tuple(keys), tuple(resolutions))

    def error(self, code, fn):
        with self.assertRaises(WorkingMemoryError) as caught:
            fn()
        self.assertEqual(caught.exception.code, code)
        self.assertNotIn("project", str(caught.exception))

    def blocked(self, state, item, *, status=ResolveStatus.MISSING, step=None):
        req = self.request(state, (item.key,), (self.result(item, status),), step=step)
        return refresh(state, req)

    def test_r01_reactivation_changes_only_requested_focus_step(self):
        old = self.item("old", observed=0)
        recent = self.item("recent", observed=1)
        state = self.state(old, recent, step=1)
        self.assertEqual(tuple(i.key for i in ordered_view(state)), (recent.key, old.key))
        result = refresh(state, self.request(state, (old.key,), (self.found(old),), step=2))
        self.assertEqual(tuple(i.key for i in ordered_view(result.state)), (old.key, recent.key))
        self.assertEqual(result.state.step, 2)
        self.assertEqual(result.state.revision, 2)
        self.assertEqual({i.key:i.last_focused_step for i in result.state.items},
                         {old.key:2, recent.key:1})

    def test_r02_required_pin_and_status_unchanged(self):
        required = self.item("required", tier=PriorityTier.REQUIRED)
        state = self.state(required)
        result = refresh(state, self.request(state, (required.key,), (self.found(required),), step=3))
        item = result.state.items[0]
        self.assertEqual((item.tier, item.integrity, item.applicability),
                         (PriorityTier.REQUIRED, Integrity.VERIFIED, Applicability.MATCH))
        self.assertEqual(item.last_focused_step, 3)

    def test_r03_original_identity_excerpt_and_observation_are_preserved(self):
        item = self.item("event", text="archived bytes", observed=2)
        state = self.state(item, step=2)
        result = refresh(state, self.request(state, (item.key,), (self.found(item),), step=4))
        new = result.state.items[0]
        self.assertEqual((new.key, new.text, new.excerpt_sha256, new.observed_step),
                         (item.key, item.text, item.excerpt_sha256, 2))
        self.assertEqual(len(result.state.items), 1)

    def test_r04_revision_slot_retry_conflict_and_older_stale(self):
        item = self.item("event")
        state = self.state(item)
        req = self.request(state, (item.key,), (self.found(item),), step=1)
        first = refresh(state, req)
        self.assertEqual(refresh(first.state, req), first)
        changed = self.request(state, (item.key,), (self.found(item),), step=2)
        self.error(ErrorCode.OPERATION_CONFLICT, lambda: refresh(first.state, changed))
        second = refresh(first.state, self.request(first.state, (), (), step=1))
        self.error(ErrorCode.STALE_STATE, lambda: refresh(second.state, req))

    def test_r05_unknown_and_ineligible_keys_are_rejected_without_transition(self):
        known = self.item("known")
        invalid = self.item("invalid", integrity=Integrity.INVALID)
        mismatch = self.item("mismatch", applicability=Applicability.MISMATCH)
        state = self.state(known, invalid, mismatch)
        unknown = self.item("unknown")
        self.error(ErrorCode.UNKNOWN_REFERENCE,
                   lambda: refresh(state, self.request(state, (unknown.key,), (self.found(unknown),))))
        for item in (invalid, mismatch):
            self.error(ErrorCode.SOURCE_INVALID,
                       lambda i=item: refresh(state, self.request(state, (i.key,), (self.found(i),))))
        self.assertEqual(state.revision, 1)
        self.assertEqual(len(state.items), 3)

    def test_r06_missing_invalid_unavailable_block_atomically(self):
        item = self.item("event")
        state = self.state(item)
        for status, reason in ((ResolveStatus.MISSING, ErrorCode.MISSING_REFERENCE),
                               (ResolveStatus.INVALID, ErrorCode.SOURCE_INVALID),
                               (ResolveStatus.UNAVAILABLE, ErrorCode.RESOLUTION_UNAVAILABLE)):
            with self.subTest(status=status):
                result = self.blocked(state, item, status=status, step=3)
                self.assertEqual(result.receipt.outcome, Outcome.BLOCKED)
                self.assertEqual(result.state.blocked_reasons, ((item.key, reason),))
                self.assertEqual(result.state.items, state.items)
                self.assertEqual(result.state.revision, 2)
                self.error(ErrorCode.BLOCKED_STATE,
                           lambda: pack(result.state, self.context, 2,
                                        BudgetSpec(BudgetUnit.UTF8_BYTE, 100000, 0, 0, "bytes")))

    def test_r07_changed_content_or_assessment_blocks_without_fallback(self):
        item = self.item("event", text="original")
        state = self.state(item)
        for resolution in (self.found(item, text="changed"),
                           self.found(item, integrity=Integrity.UNKNOWN),
                           self.found(item, applicability=Applicability.UNKNOWN)):
            with self.subTest(resolution=resolution):
                result = refresh(state, self.request(state, (item.key,), (resolution,), step=4))
                self.assertEqual(result.state.blocked_reasons,
                                 ((item.key, ErrorCode.SOURCE_CHANGED),))
                self.assertEqual(result.state.items, state.items)
        self.error(ErrorCode.INVALID_INPUT,
                   lambda: replace(self.found(item), excerpt_sha256="X" * 64))
        self.error(ErrorCode.INVALID_INPUT,
                   lambda: replace(item, excerpt_sha256="0" * 64))

    def test_r07_invalid_found_digest_blocks_and_cannot_recover(self):
        item = self.item("event", text="original", observed=2)
        state = self.state(item, step=2)
        spec = BudgetSpec(BudgetUnit.UTF8_BYTE, 100000, 0, 0, "bytes")
        old_pack = pack(state, self.context, state.revision, spec)

        # A canonical but incorrect digest is structurally valid resolver input.
        bad = ResolveResult(self.context, item.key, ResolveStatus.FOUND, item.text,
                            "0" * 64, item.integrity, item.applicability)
        req = self.request(state, (item.key,), (bad,), step=3)
        blocked = refresh(state, req)
        self.assertEqual(blocked.receipt.outcome, Outcome.BLOCKED)
        self.assertEqual(blocked.state.blocked_reasons,
                         ((item.key, ErrorCode.SOURCE_INVALID),))
        self.assertEqual(blocked.state.items, state.items)
        self.assertEqual(blocked.state.items[0].last_focused_step, 2)
        self.assertEqual(blocked.state.revision, state.revision + 1)
        self.error(ErrorCode.STALE_PACK,
                   lambda: validate_pack_current(old_pack, blocked.state, self.context, spec))
        self.assertEqual(refresh(blocked.state, req), blocked)

        recovery_request = self.request(blocked.state, (item.key,), (bad,),
                                        step=4, kind=OperationKind.RECOVER)
        recovery = refresh(blocked.state, recovery_request)
        self.assertTrue(recovery.state.blocked)
        self.assertEqual(recovery.state.blocked_reasons,
                         ((item.key, ErrorCode.SOURCE_INVALID),))
        self.assertEqual(recovery.state.items, state.items)
        self.assertEqual(recovery.state.revision, state.revision + 2)
        self.assertEqual(refresh(recovery.state, recovery_request), recovery)

    def test_r07_found_resolution_keeps_structural_guards(self):
        item = self.item("event")
        found = self.found(item)
        self.error(ErrorCode.INVALID_INPUT,
                   lambda: replace(found, text="\ud800"))
        self.error(ErrorCode.INVALID_INPUT,
                   lambda: replace(found, excerpt_sha256="A" * 64))
        self.error(ErrorCode.INVALID_INPUT,
                   lambda: replace(found, excerpt_sha256="0" * 63))
        self.error(ErrorCode.LIMIT_EXCEEDED,
                   lambda: replace(found, text="x" * (16 * 1024 + 1)))
        self.error(ErrorCode.INVALID_INPUT,
                   lambda: replace(self.result(item, ResolveStatus.MISSING), text="payload"))

    def test_r07_changed_source_locator_or_occurrence_is_malformed(self):
        item = self.item("event")
        state = self.state(item)
        changed_keys = (
            replace(item.key, evidence=replace(item.key.evidence, source_sha256="b" * 64)),
            replace(item.key, evidence=replace(item.key.evidence,
                                               locator_literal="L02:note", start=2, end=2)),
            replace(item.key, occurrence=replace(item.key.occurrence, occurrence_id="other")),
        )
        for key in changed_keys:
            with self.subTest(key=key):
                self.error(ErrorCode.RESOLUTION_SET_MISMATCH,
                           lambda k=key: refresh(state, self.request(state, (item.key,),
                                                 (replace(self.found(item), key=k),))))
        self.assertEqual(state.items, (item,))

    def test_r09_empty_refresh_advances_revision_without_catalog_change(self):
        item = self.item("event")
        state = self.state(item)
        result = refresh(state, self.request(state, (), (), step=0))
        self.assertEqual(result.state.revision, 2)
        self.assertEqual(result.state.items, state.items)
        self.assertFalse(result.state.blocked)
        self.assertEqual(result.receipt.outcome, Outcome.APPLIED)

    def test_r08_every_context_dimension_is_isolated(self):
        item = self.item("event")
        state = self.state(item)
        fields = (
            ("project", ContextKey(TaskKey(Scope("foreign", "actor"), "task"), "goal", "snapshot", "epoch")),
            ("actor", ContextKey(TaskKey(Scope("project", "other"), "task"), "goal", "snapshot", "epoch")),
            ("task", ContextKey(TaskKey(Scope("project", "actor"), "other"), "goal", "snapshot", "epoch")),
            ("goal", replace(self.context, goal_revision="other")),
            ("snapshot", replace(self.context, as_of_snapshot="other")),
            ("epoch", replace(self.context, assessment_epoch="other")),
        )
        for label, foreign in fields:
            with self.subTest(label=label):
                self.error(ErrorCode.SCOPE_MISMATCH,
                           lambda c=foreign: refresh(state, self.request(state, (item.key,),
                                   (replace(self.found(item), context=c),))))
        self.assertEqual(state.revision, 1)

    def test_r09_stale_step_revision_and_invalid_counters(self):
        item = self.item("event", observed=2)
        state = self.state(item, step=2)
        self.error(ErrorCode.INVALID_INPUT,
                   lambda: self.request(state, (item.key,), (self.found(item),), step=True))
        self.error(ErrorCode.INVALID_INPUT,
                   lambda: self.request(state, (item.key,), (self.found(item),), step=-1))
        self.error(ErrorCode.STALE_STEP,
                   lambda: refresh(state, self.request(state, (item.key,), (self.found(item),), step=1)))
        advanced = refresh(state, self.request(state, (item.key,), (self.found(item),), step=2)).state
        self.error(ErrorCode.STALE_STATE,
                   lambda: refresh(advanced, self.request(advanced, (item.key,),
                                    (self.found(item),), base_revision=0)))

    def test_r10_duplicate_normalization_missing_digest_and_extras(self):
        item = self.item("event")
        state = self.state(item)
        missing = self.result(item, ResolveStatus.MISSING)
        omitted = self.request(state, (item.key, item.key), ())
        explicit = self.request(state, (item.key,), (missing, missing))
        blocked = refresh(state, omitted)
        self.assertEqual(refresh(blocked.state, explicit), blocked)
        self.assertEqual(blocked.state.blocked_reasons, ((item.key, ErrorCode.MISSING_REFERENCE),))
        other = self.item("other")
        extra = self.request(state, (item.key,), (self.found(item), self.found(other)))
        self.error(ErrorCode.RESOLUTION_SET_MISMATCH, lambda: refresh(blocked.state, extra))
        self.error(ErrorCode.CONFLICTING_REFERENCE,
                   lambda: refresh(state, self.request(state, (item.key,),
                                                       (missing, self.found(item)))))
        context = self.context.to_wire()
        key_wire = item.key.to_wire()
        body = {"keys":[key_wire], "resolutions":[{
            "applicability":None, "context":context, "excerpt_sha256":None,
            "integrity":None, "key":key_wire, "status":"MISSING", "text":None,
        }]}
        material = ["wm-operation/v1.1", context, "REFRESH", 1, 0, body]
        expected = hashlib.sha256(json.dumps(material, ensure_ascii=True,
                                 sort_keys=True, separators=(",", ":"),
                                 allow_nan=False).encode()).hexdigest()
        self.assertEqual(blocked.receipt.request_digest, expected)

    def test_r11_one_failed_resolution_changes_no_focus_timestamps(self):
        a = self.item("a", observed=1)
        b = self.item("b", observed=1)
        state = self.state(a, b, step=1)
        result = refresh(state, self.request(state, (a.key, b.key),
                         (self.found(a), self.result(b, ResolveStatus.MISSING)), step=9))
        self.assertEqual(result.state.items, state.items)
        self.assertEqual(result.state.revision, 2)
        self.assertEqual(result.state.step, 9)
        self.assertEqual(result.state.blocked_reasons, ((b.key, ErrorCode.MISSING_REFERENCE),))

    def test_r12_same_evidence_two_occurrences_never_create_new_history(self):
        a = self.item("monday", text="same error")
        b = self.item("wednesday", text="same error")
        state = self.state(a, b)
        self.assertEqual(a.key.evidence, b.key.evidence)
        result = refresh(state, self.request(state, (a.key, b.key),
                         (self.found(a), self.found(b)), step=4))
        self.assertEqual({i.key for i in result.state.items}, {a.key, b.key})
        self.assertEqual(tuple(i.observed_step for i in result.state.items), (0, 0))
        self.assertEqual(tuple(i.integrity for i in result.state.items),
                         (Integrity.VERIFIED, Integrity.VERIFIED))

    def test_r13_permutations_have_identical_state_receipt_and_digest(self):
        items = (self.item("a"), self.item("b"), self.item("c"))
        state = self.state(*items)
        outcomes = []
        for keys in itertools.permutations(tuple(item.key for item in items)):
            resolutions = tuple(self.found(next(item for item in items if item.key == key)) for key in keys)
            req = self.request(state, keys, tuple(reversed(resolutions)), step=5)
            result = refresh(state, req)
            outcomes.append((result.state, result.receipt, result.receipt.request_digest))
        self.assertTrue(all(outcome == outcomes[0] for outcome in outcomes))

    def test_r14_blocked_state_refuses_focus_budget_and_old_pack(self):
        item = self.item("event")
        state = self.state(item)
        spec = BudgetSpec(BudgetUnit.UTF8_BYTE, 100000, 0, 0, "bytes")
        old_pack = pack(state, self.context, state.revision, spec)
        blocked = self.blocked(state, item).state
        self.error(ErrorCode.BLOCKED_STATE, lambda: update_focus(blocked, (), step=blocked.step))
        self.error(ErrorCode.BLOCKED_STATE,
                   lambda: pack(blocked, self.context, blocked.revision, spec))
        self.error(ErrorCode.STALE_PACK,
                   lambda: validate_pack_current(old_pack, blocked, self.context, spec))

    def test_r15_recovery_requires_all_eligible_refs_and_clears_block(self):
        a = self.item("a")
        b = self.item("b", integrity=Integrity.UNKNOWN)
        invalid = self.item("invalid", integrity=Integrity.INVALID)
        state = self.state(a, b, invalid)
        blocked = self.blocked(state, a).state
        self.error(ErrorCode.RECOVERY_REQUIRED,
                   lambda: refresh(blocked, self.request(blocked, (a.key,),
                                                          (self.found(a),), kind=OperationKind.RECOVER)))
        self.error(ErrorCode.BLOCKED_STATE,
                   lambda: refresh(blocked, self.request(blocked, (a.key,),
                                                          (self.found(a),), kind=OperationKind.REFRESH)))
        failed = refresh(blocked, self.request(blocked, (a.key, b.key),
                         (self.found(a), self.result(b, ResolveStatus.UNAVAILABLE)),
                         kind=OperationKind.RECOVER, step=3))
        self.assertTrue(failed.state.blocked)
        self.assertEqual(failed.state.revision, 3)
        self.assertEqual(failed.state.items, blocked.items)
        recovered = refresh(failed.state, self.request(failed.state, (b.key, a.key),
                            (self.found(b), self.found(a)), kind=OperationKind.RECOVER,
                            step=4))
        self.assertFalse(recovered.state.blocked)
        self.assertEqual(recovered.state.blocked_reasons, ())
        self.assertEqual(recovered.receipt.outcome, Outcome.APPLIED)
        self.assertEqual({i.key:i.last_focused_step for i in recovered.state.items},
                         {a.key:4, b.key:4, invalid.key:0})
        spec = BudgetSpec(BudgetUnit.UTF8_BYTE, 100000, 0, 0, "bytes")
        current_pack = pack(recovered.state, self.context, recovered.state.revision, spec)
        self.assertTrue(validate_pack_current(current_pack, recovered.state, self.context, spec))
        self.assertEqual(current_pack.selected_keys, (a.key, b.key))
        self.error(ErrorCode.RECOVERY_REQUIRED,
                   lambda: refresh(recovered.state, self.request(recovered.state,
                          (a.key,b.key), (self.found(a),self.found(b)), kind=OperationKind.RECOVER)))

    def test_r16_changed_assessment_requires_new_context(self):
        item = self.item("event")
        state = self.state(item)
        changed = self.found(item, integrity=Integrity.UNKNOWN)
        blocked = refresh(state, self.request(state, (item.key,), (changed,))).state
        retried = refresh(blocked, self.request(blocked, (item.key,), (changed,),
                                               kind=OperationKind.RECOVER))
        self.assertTrue(retried.state.blocked)
        self.assertEqual(retried.state.blocked_reasons, ((item.key, ErrorCode.SOURCE_CHANGED),))
        self.assertEqual(retried.state.items, state.items)
        new_context = replace(self.context, assessment_epoch="new-epoch")
        self.error(ErrorCode.SCOPE_MISMATCH,
                   lambda: refresh(retried.state, self.request(retried.state,
                                  (item.key,), (self.found(item),),
                                  kind=OperationKind.RECOVER, context=new_context)))
        self.assertEqual(retried.state.items[0].integrity, Integrity.VERIFIED)


if __name__ == "__main__":
    unittest.main()
