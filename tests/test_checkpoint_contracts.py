"""Pure checkpoint codec acceptance; literal wires and accepted transition fixtures."""
import hashlib
import json
import subprocess
import sys
import unittest
from dataclasses import replace, FrozenInstanceError
from unittest import mock

from src.memory.working_contracts import (
    Scope, TaskKey, ContextKey, CandidateKey, OccurrenceRef, OccurrenceKind, EvidenceKey, LocatorKind,
    FocusState, FocusItem, FocusRequest, RefreshRequest, ResolveResult, ResolveStatus, PriorityTier,
    Integrity, Applicability, OperationKind, TransitionReceipt, Outcome, ErrorCode, WorkingMemoryError,
    canonical_json, request_digest,
)
from src.memory.encoding import EventSource
from src.memory.episode_store import EpisodeView
from src.memory.verification import VerificationTarget
from src.memory.focus import update_focus
from src.memory.refresh import refresh
from src.memory.checkpoint_contracts import (
    Agenda, FocusBinding, FocusAdmission, CheckpointOp, CheckpointRequest,
    CheckpointError, CheckpointErrorCode, encode_agenda, decode_agenda, encode_bindings, decode_bindings,
    encode_request, decode_request,
)


def C(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


class CheckpointCodecTest(unittest.TestCase):
    def setUp(self):
        self.scope = Scope("project", "actor")
        self.task = TaskKey(self.scope, "task")
        self.context = ContextKey(self.task, "goal-1", "snapshot", "epoch-1")
        self.view = EpisodeView(self.scope, "snapshot", 3)
        self.target = VerificationTarget(self.scope, "solution", "test", "prod", (("engine", "1.0"),))

    def key(self, ident="node"):
        return CandidateKey(OccurrenceRef("project", OccurrenceKind.SNAP_NODE, ident),
                            EvidenceKey("project", "revision", LocatorKind.LINE, "L01:note", 1, 1, "a" * 64))

    def binding(self, ident="node"):
        return FocusBinding("b" * 64, "c" * 64, EventSource("snapshot", self.key(ident)))

    def agenda(self, **changes):
        fields = dict(context=self.context, view=self.view, target=self.target, cue="", goal="  Café\r\ngoal  ",
                      last_completed_step=0, next_step="", boundary_id="safe-boundary")
        fields.update(changes)
        return Agenda(**fields)

    def item(self, ident="node", text="archived\r\ntext", **changes):
        fields = dict(context=self.context, key=self.key(ident), text=text,
                      excerpt_sha256=hashlib.sha256(text.encode()).hexdigest(), tier=PriorityTier.REQUIRED,
                      integrity=Integrity.VERIFIED, applicability=Applicability.MATCH, observed_step=0, last_focused_step=0)
        fields.update(changes)
        return FocusItem(**fields)

    def expect(self, code, function, *args, **kwargs):
        with self.assertRaises((CheckpointError, WorkingMemoryError)) as caught:
            function(*args, **kwargs)
        self.assertEqual(caught.exception.code.value, code)
        self.assertEqual(str(caught.exception), code)

    def test_p01_literal_agenda_and_binding_wires(self):
        scope = dict(project_id="project", actor_id="actor")
        context = dict(task=dict(scope=scope,task_id="task"),goal_revision="goal-1",as_of_snapshot="snapshot",assessment_epoch="epoch-1")
        agenda = dict(context=context,view=dict(scope=scope,snapshot_id="snapshot",max_sequence=3),
            target=dict(scope=scope,solution_id="solution",test_id="test",environment_id="prod",component_versions=[["engine","1.0"]]),
            cue="",goal="  Café\r\ngoal  ",last_completed_step=0,next_step="",boundary_id="safe-boundary")
        binding = dict(event_key="b"*64,record_digest="c"*64,source=dict(snapshot_id="snapshot",candidate=dict(
            occurrence=dict(project_id="project",kind="SNAP_NODE",occurrence_id="node"),
            evidence=dict(project_id="project",revision_id="revision",locator_kind="LINE",locator_literal="L01:note",start=1,end=1,source_sha256="a"*64))))
        self.assertEqual(encode_agenda(self.agenda()), C(agenda))
        self.assertEqual(decode_agenda(C(agenda)), self.agenda())
        self.assertEqual(encode_bindings((self.binding(), self.binding())), C([binding]))
        self.assertEqual(decode_bindings(C([binding])), (self.binding(),))
        with self.assertRaises(FrozenInstanceError):
            self.agenda().goal = "changed"
        self.assertFalse(hasattr(self.agenda(), "__dict__"))

    def test_p04_six_operation_shapes_and_permutation_normalization(self):
        admissions = (FocusAdmission(self.binding("z"), PriorityTier.RELEVANT), FocusAdmission(self.binding("a"), PriorityTier.REQUIRED))
        for op in CheckpointOp:
            fields = dict(task=self.task, expected_version=0 if op is CheckpointOp.START else 2, op=op)
            if op in (CheckpointOp.START, CheckpointOp.RECONTEXT):
                fields.update(agenda=self.agenda(), incoming=admissions)
            elif op is CheckpointOp.FOCUS:
                fields.update(incoming=admissions, priority_changes=((self.key("z"),PriorityTier.BACKGROUND),(self.key("a"),PriorityTier.RELEVANT)))
            elif op in (CheckpointOp.REFRESH, CheckpointOp.RECOVER):
                fields.update(refresh_keys=(self.key("z"),self.key("a"),self.key("z")))
            else:
                fields.update(next_step="", boundary_id="next-boundary")
            request = CheckpointRequest(**fields)
            raw = encode_request(request)
            self.assertEqual(decode_request(raw), request)
            self.assertEqual(json.loads(raw)["op"], op.value)
            self.assertEqual(set(json.loads(raw)), {"task","expected_version","op","agenda","incoming","priority_changes","refresh_keys","next_step","boundary_id"})
        first = CheckpointRequest(self.task,0,CheckpointOp.START,self.agenda(),admissions)
        second = CheckpointRequest(self.task,0,CheckpointOp.START,self.agenda(),tuple(reversed(admissions))*2)
        self.assertEqual(encode_request(first), encode_request(second))
        self.assertEqual([x.binding.key.occurrence.occurrence_id for x in first.incoming], ["a","z"])

    def test_p01_strict_nested_ids_scope_hash_and_locator(self):
        for invalid in ("", " x", "x ", "x\x00", "x\x1f", "\ud800", True):
            self.expect("INVALID_INPUT", self.agenda, boundary_id=invalid)
        self.expect("LIMIT_EXCEEDED", self.agenda, boundary_id="é"*129)
        self.expect("SCOPE_MISMATCH", self.agenda, view=EpisodeView(Scope("project","foreign"),"snapshot",3))
        self.expect("STALE_CONTEXT", self.agenda, view=EpisodeView(self.scope,"other",3))
        self.expect("INVALID_INPUT", self.agenda, goal="")
        self.expect("INVALID_INPUT", self.agenda, last_completed_step=True)
        self.expect("INVALID_INPUT", FocusBinding, "B"*64, "c"*64, self.binding().source)
        source = self.binding().source
        object.__setattr__(source.candidate.evidence,"start",True)
        self.expect("INVALID_INPUT", FocusBinding, "b"*64,"c"*64,source)

    def test_p02_accepted_initial_applied_blocked_recovered_focus_roundtrips(self):
        from src.memory.checkpoint_contracts import encode_focus, decode_focus
        initial = FocusState.initial(self.context)
        item = self.item()
        applied = update_focus(initial, (item,), step=0).state
        missing = ResolveResult(self.context,item.key,ResolveStatus.MISSING,None,None,None,None)
        blocked = refresh(applied, RefreshRequest(self.context,1,1,OperationKind.REFRESH,(item.key,),(missing,))).state
        found = ResolveResult(self.context,item.key,ResolveStatus.FOUND,item.text,item.excerpt_sha256,item.integrity,item.applicability)
        recovered = refresh(blocked, RefreshRequest(self.context,2,2,OperationKind.RECOVER,(item.key,),(found,))).state
        for state in (initial, applied, blocked, recovered):
            raw = encode_focus(state)
            self.assertEqual(raw, canonical_json(state))
            decoded = decode_focus(raw)
            self.assertEqual(decoded, state)
            self.assertEqual(decoded.last_receipt, state.last_receipt)
            if decoded.items:
                self.assertEqual(decoded.items[0].observed_step, 0)
                self.assertEqual(decoded.items[0].tier, PriorityTier.REQUIRED)
        self.assertTrue(blocked.blocked)
        self.assertFalse(recovered.blocked)
        literal_initial = dict(blocked=False,blocked_reasons=[],context=json.loads(canonical_json(self.context)),
                               items=[],last_receipt=None,policy_version="wm/v1.1",revision=0,step=0)
        self.assertEqual(encode_focus(initial), C(literal_initial))

    def test_p03_exact_accepted_transition_wires_and_identity(self):
        from src.memory.checkpoint_contracts import encode_transition, decode_transition
        item = self.item()
        focus = FocusRequest(self.context,0,0,(item,),((item.key,PriorityTier.REQUIRED),))
        found = ResolveResult(self.context,item.key,ResolveStatus.FOUND,item.text,item.excerpt_sha256,item.integrity,item.applicability)
        requests = (focus, RefreshRequest(self.context,1,1,OperationKind.REFRESH,(item.key,),(found,)),
                    RefreshRequest(self.context,2,2,OperationKind.RECOVER,(item.key,),(found,)), None)
        for request in requests:
            raw = encode_transition(request)
            self.assertEqual(raw, canonical_json(request))
            rebuilt = decode_transition(raw)
            self.assertEqual(rebuilt, request)
            if request is not None:
                self.assertEqual(request_digest(rebuilt), request_digest(request))
        # A FOUND resolution may intentionally carry a mismatching digest: the
        # accepted refresh algorithm, not serialization, must assess that input.
        mismatched = replace(found, excerpt_sha256="f"*64)
        invalid_evidence = RefreshRequest(self.context,1,1,OperationKind.REFRESH,(item.key,),(mismatched,))
        self.assertEqual(decode_transition(encode_transition(invalid_evidence)), invalid_evidence)

    def test_p04_invalid_unused_fields_versions_scopes_and_conflicting_duplicates(self):
        agenda, admission = self.agenda(), FocusAdmission(self.binding(),PriorityTier.REQUIRED)
        for op in CheckpointOp:
            fields = dict(task=self.task,expected_version=0 if op is CheckpointOp.START else 1,op=op)
            if op in (CheckpointOp.START,CheckpointOp.RECONTEXT):
                fields.update(agenda=agenda)
                invalid = dict(priority_changes=((self.key(),PriorityTier.REQUIRED),))
            elif op is CheckpointOp.FOCUS:
                invalid = dict(refresh_keys=(self.key(),))
            elif op in (CheckpointOp.REFRESH,CheckpointOp.RECOVER):
                invalid = dict(incoming=(admission,))
            else:
                fields.update(next_step="",boundary_id="next")
                invalid = dict(agenda=agenda)
            self.expect("INVALID_INPUT",CheckpointRequest,**dict(fields,**invalid))
        self.expect("INVALID_INPUT",CheckpointRequest,self.task,1,CheckpointOp.START,agenda)
        self.expect("INVALID_INPUT",CheckpointRequest,self.task,0,CheckpointOp.FOCUS)
        self.expect("INVALID_INPUT",CheckpointRequest,self.task,True,CheckpointOp.FOCUS)
        self.expect("INVALID_INPUT",CheckpointRequest,self.task,0,CheckpointOp.START,self.agenda(last_completed_step=1))
        self.expect("SCOPE_MISMATCH",CheckpointRequest,TaskKey(self.scope,"other"),0,CheckpointOp.START,agenda)
        self.expect("INVALID_INPUT",CheckpointRequest,self.task,1,CheckpointOp.ADVANCE,next_step="",boundary_id=None)
        self.expect("INVALID_INPUT",CheckpointRequest,self.task,1,"FOCUS")
        conflict = FocusAdmission(replace(self.binding(),record_digest="d"*64),PriorityTier.REQUIRED)
        self.expect("SOURCE_BINDING_INVALID",CheckpointRequest,self.task,1,CheckpointOp.FOCUS,incoming=(admission,conflict))
        self.expect("INVALID_INPUT",CheckpointRequest,self.task,1,CheckpointOp.FOCUS,
                    incoming=(admission,replace(admission,tier=PriorityTier.RELEVANT)))
        self.expect("INVALID_INPUT",CheckpointRequest,self.task,1,CheckpointOp.FOCUS,
                    priority_changes=((self.key(),PriorityTier.REQUIRED),(self.key(),PriorityTier.RELEVANT)))
        self.expect("SOURCE_BINDING_INVALID",encode_bindings,(self.binding(),replace(self.binding(),event_key="d"*64)))

    def codec_documents(self):
        from src.memory.checkpoint_contracts import encode_focus, decode_focus, encode_transition, decode_transition
        item = self.item(text="Café\r\n")
        state = update_focus(FocusState.initial(self.context),(item,),step=0).state
        transition = FocusRequest(self.context,0,0,(item,),())
        request = CheckpointRequest(self.task,0,CheckpointOp.START,self.agenda(),(FocusAdmission(self.binding(),PriorityTier.REQUIRED),))
        return ((encode_agenda,decode_agenda,self.agenda()),(encode_bindings,decode_bindings,(self.binding(),)),
                (encode_request,decode_request,request),(encode_focus,decode_focus,state),
                (encode_transition,decode_transition,transition))

    def test_p05_strict_json_all_documents_and_deep_malformed_input(self):
        for encode, decode, value in self.codec_documents():
            raw = encode(value)
            data = json.loads(raw)
            malformed = (" "+raw, raw+"\n", json.dumps(data,indent=2), C(data).replace('"scope":','"scope":null,"scope":',1),
                         '{"unknown":NaN}', '{"unknown":Infinity}', '{"unknown":-Infinity}', '1e999',
                         '['*4000+'0'+']'*4000, '"\\ud800"', raw[:-1], b"{}", None, True)
            for bad in malformed:
                if bad == raw:  # scope may be absent from an isolated binding
                    continue
                with self.subTest(codec=decode.__name__,bad=repr(bad)[:70]):
                    self.expect("INVALID_INPUT",decode,bad)
            extra = json.loads(raw)
            if isinstance(extra,dict):
                extra["unexpected"] = None
            else:
                extra[0]["unexpected"] = None
            self.expect("INVALID_INPUT",decode,C(extra))
            missing = json.loads(raw)
            if isinstance(missing,dict):
                missing.pop(next(iter(missing)))
            else:
                missing[0].pop("record_digest")
            self.expect("INVALID_INPUT",decode,C(missing))

    def test_p05_nested_scalar_enum_and_constructor_validation(self):
        from src.memory.checkpoint_contracts import encode_focus, decode_focus, encode_transition, decode_transition
        state = update_focus(FocusState.initial(self.context),(self.item(),),step=0).state
        mutations = (
            lambda w:w.update(blocked=0), lambda w:w.update(revision=True),
            lambda w:w.update(policy_version="wm/unknown"), lambda w:w["items"][0].update(tier=True),
            lambda w:w["items"][0].update(integrity="VERIFIED_BYTES"),
            lambda w:w["items"][0].update(excerpt_sha256="f"*64),
            lambda w:w["items"][0]["context"]["task"]["scope"].update(actor_id="foreign"),
            lambda w:w["last_receipt"].update(base_revision=True),
            lambda w:w["last_receipt"].update(outcome="REUSE"),
            lambda w:w["items"][0]["key"]["evidence"].update(end=True),
            lambda w:w["items"][0]["key"]["evidence"].update(locator_literal="L0"),
        )
        for mutate in mutations:
            wire = json.loads(encode_focus(state))
            mutate(wire)
            with self.assertRaises((CheckpointError,WorkingMemoryError)):
                decode_focus(C(wire))
        request = FocusRequest(self.context,0,0,(self.item(),),())
        tampered = replace(request)
        object.__setattr__(tampered.incoming[0],"integrity","VERIFIED")
        self.expect("INVALID_INPUT",encode_transition,tampered)
        key = self.key()
        object.__setattr__(key.evidence,"source_sha256","bad")
        self.expect("INVALID_INPUT",encode_transition,RefreshRequest(self.context,0,0,OperationKind.REFRESH,(key,),()))
        for field in ("event_key","record_digest"):
            wire = json.loads(encode_bindings((self.binding(),)))
            wire[0][field] = "A"*64
            self.expect("INVALID_INPUT",decode_bindings,C(wire))

    def test_p06_raw_collection_limits_before_dedup_and_scalar_boundaries(self):
        from src.memory.checkpoint_contracts import encode_focus, decode_focus, encode_transition
        binding = self.binding()
        admission = FocusAdmission(binding,PriorityTier.REQUIRED)
        self.assertEqual(decode_bindings(encode_bindings((binding,)*128)), (binding,))
        self.expect("LIMIT_EXCEEDED",encode_bindings,(binding,)*129)
        for fields in (dict(op=CheckpointOp.FOCUS,incoming=(admission,)*129),
                       dict(op=CheckpointOp.FOCUS,priority_changes=((self.key(),PriorityTier.RELEVANT),)*129),
                       dict(op=CheckpointOp.REFRESH,refresh_keys=(self.key(),)*129)):
            self.expect("LIMIT_EXCEEDED",CheckpointRequest,task=self.task,expected_version=1,**fields)
        for fields in (dict(op=CheckpointOp.FOCUS,incoming=(admission,)*128),
                       dict(op=CheckpointOp.FOCUS,priority_changes=((self.key(),PriorityTier.RELEVANT),)*128),
                       dict(op=CheckpointOp.RECOVER,refresh_keys=(self.key(),)*128)):
            request = CheckpointRequest(task=self.task,expected_version=2**63-1,**fields)
            self.assertEqual(decode_request(encode_request(request)),request)
        boundary = self.agenda(cue="é"*8192,goal="x"*16384,next_step="x"*16384,last_completed_step=2**63-1,
                               boundary_id="é"*128)
        self.assertEqual(decode_agenda(encode_agenda(boundary)),boundary)
        self.expect("LIMIT_EXCEEDED",self.agenda,cue="é"*8193)
        self.expect("LIMIT_EXCEEDED",self.agenda,next_step="x"*16385)
        self.expect("INVALID_INPUT",self.agenda,last_completed_step=2**63)
        # A low-level mutated accepted type must not bypass its raw limits.
        req = FocusRequest(self.context,0,0,(),())
        object.__setattr__(req,"incoming",(self.item(),)*129)
        self.expect("LIMIT_EXCEEDED",encode_transition,req)

    def test_p06_actual_two_mib_legal_document_and_one_byte_over(self):
        from src.memory.checkpoint_contracts import encode_focus, decode_focus
        scope = Scope("\x01"*256,"\x02"*256)
        context = ContextKey(TaskKey(scope,"\x03"*256),"\x04"*256,"\x05"*256,"\x06"*256)
        keys = tuple(CandidateKey(OccurrenceRef(scope.project_id,OccurrenceKind.EVENT,f"node-{i:03d}"+"\x0f"*240),
            EvidenceKey(scope.project_id,"\x0e"*256,LocatorKind.LINE,"L1:"+"\x07"*240,1,1,"f"*64)) for i in range(64))
        receipt = TransitionReceipt(0,1,"a"*64,OperationKind.FOCUS,Outcome.APPLIED,())
        def build(n, extra=0):
            items = []
            for i,key in enumerate(keys):
                text = "\x00"*min(4096,max(0,n-i*4096)) + ("x"*extra if i==63 else "")
                items.append(FocusItem(context,key,text,hashlib.sha256(text.encode()).hexdigest(),PriorityTier.RELEVANT,
                                       Integrity.VERIFIED,Applicability.MATCH,0,0))
            return FocusState(context,1,0,tuple(items),False,(),receipt)
        # All states here satisfy actual M01 catalog and per-item bounds.
        cap = 2*1024*1024
        self.assertLess(len(canonical_json(build(0)).encode()),cap)
        self.assertGreater(len(canonical_json(build(262144)).encode()),cap)
        low, high = 0, 262144
        while low < high:
            middle = (low+high+1)//2
            if len(canonical_json(build(middle)).encode()) <= cap:
                low = middle
            else:
                high = middle-1
        gap = cap-len(canonical_json(build(low)).encode())
        legal, oversized = build(low,gap), build(low,gap+1)
        literal = canonical_json(legal)
        self.assertEqual(len(literal.encode()),cap)
        self.assertEqual(encode_focus(legal),literal)
        self.assertEqual(decode_focus(literal),legal)
        self.assertEqual(len(canonical_json(oversized).encode()),cap+1)
        self.expect("LIMIT_EXCEEDED",encode_focus,oversized)
        with mock.patch("src.memory.checkpoint_contracts.json.loads",side_effect=AssertionError("oversize parsed")):
            self.expect("LIMIT_EXCEEDED",decode_focus,canonical_json(oversized))
        transition = FocusRequest(context,0,0,(),())
        object.__setattr__(transition,"incoming",legal.items)
        from src.memory.checkpoint_contracts import encode_transition
        self.expect("LIMIT_EXCEEDED",encode_transition,transition)  # real accepted 1 MiB request cap

    def test_p03_p06_nested_raw_limits_and_exact_transition_representation(self):
        from src.memory.checkpoint_contracts import encode_focus, decode_focus, encode_transition, decode_transition
        a, z = self.item("a"), self.item("z")
        incoming = (z,a,z)
        priorities = ((z.key,PriorityTier.REQUIRED),(a.key,PriorityTier.REQUIRED))
        request = FocusRequest(self.context,0,0,incoming,priorities)
        before = canonical_json(request)
        incoming_identity = id(request.incoming)
        decoded = decode_transition(encode_transition(request))
        self.assertEqual(encode_transition(request),before)
        self.assertEqual(decoded,request)
        self.assertEqual(decoded.incoming,incoming)
        self.assertEqual(id(request.incoming),incoming_identity)
        self.assertEqual(canonical_json(request),before)
        found = ResolveResult(self.context,a.key,ResolveStatus.FOUND,a.text,a.excerpt_sha256,a.integrity,a.applicability)
        raw_refresh = RefreshRequest(self.context,1,1,OperationKind.RECOVER,(a.key,)*128,(found,)*128)
        self.assertEqual(decode_transition(encode_transition(raw_refresh)),raw_refresh)
        broken = replace(raw_refresh)
        object.__setattr__(broken,"keys",(a.key,)*129)
        self.expect("LIMIT_EXCEEDED",encode_transition,broken)
        items = tuple(self.item(f"item-{i:03d}") for i in range(128))
        state = update_focus(FocusState.initial(self.context),items,step=0).state
        self.assertEqual(decode_focus(encode_focus(state)),state)
        object.__setattr__(state,"items",items+(items[0],))
        self.expect("LIMIT_EXCEEDED",encode_focus,state)
        target = VerificationTarget(self.scope,"solution","test",None,tuple((f"c{i:03d}","v") for i in range(128)))
        agenda = self.agenda(target=target)
        self.assertEqual(decode_agenda(encode_agenda(agenda)),agenda)
        object.__setattr__(target,"component_versions",(("c","v"),)*129)
        self.expect("LIMIT_EXCEEDED",self.agenda,target=target)

    def test_p06_p07_pure_no_io_immutable_inputs_and_fresh_process(self):
        import builtins
        import io
        import socket
        import time
        import random
        import relate
        from pathlib import Path
        documents = self.codec_documents()
        before = [(value,encode(value)) for encode,decode,value in documents]
        with mock.patch.object(builtins,"open",side_effect=AssertionError("filesystem")), \
             mock.patch.object(io,"open",side_effect=AssertionError("filesystem")), \
             mock.patch.object(Path,"open",side_effect=AssertionError("filesystem")), \
             mock.patch.object(socket,"socket",side_effect=AssertionError("network")), \
             mock.patch.object(time,"time",side_effect=AssertionError("clock")), \
             mock.patch.object(random,"random",side_effect=AssertionError("random")), \
             mock.patch.object(relate,"connect",side_effect=AssertionError("database")):
            for (encode,decode,value),(original,raw) in zip(documents,before):
                self.assertIs(value,original)
                self.assertEqual(encode(value),raw)
                self.assertEqual(decode(raw),value)
        raw = encode_agenda(self.agenda())
        # Discovery may have imported verification_store for unrelated tests.
        # Check this codec's import isolation in its own fresh interpreter.
        code = (
            "import sys\n"
            "from src.memory.checkpoint_contracts import decode_agenda,encode_agenda\n"
            "encoded = encode_agenda(decode_agenda(sys.argv[1]))\n"
            "if 'src.memory.verification_store' in sys.modules:\n"
            "    raise AssertionError('checkpoint codec imported verification_store')\n"
            "print(encoded)\n"
        )
        result = subprocess.run([sys.executable,"-c",code,raw],capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(result.stdout.strip(),raw)

    def test_p01_all_supported_source_kinds_preserve_exact_pointer_identity(self):
        bindings = []
        for kind in (OccurrenceKind.SNAP_NODE,OccurrenceKind.SNAP_LINK,OccurrenceKind.SOURCE_REF):
            key = self.key("revision" if kind is OccurrenceKind.SOURCE_REF else "node")
            key = replace(key,occurrence=replace(key.occurrence,kind=kind))
            bindings.append(FocusBinding("b"*64,"c"*64,EventSource("historical-snapshot",key)))
        decoded = decode_bindings(encode_bindings(tuple(bindings)))
        self.assertEqual({b.key.occurrence.kind for b in decoded},
                         {OccurrenceKind.SNAP_NODE,OccurrenceKind.SNAP_LINK,OccurrenceKind.SOURCE_REF})
        self.assertEqual({b.source.snapshot_id for b in decoded},{"historical-snapshot"})
        self.assertEqual({b.key.evidence.locator_literal for b in decoded},{"L01:note"})
        for kind in (OccurrenceKind.EVENT,OccurrenceKind.SYNTHETIC):
            source = self.binding().source
            object.__setattr__(source.candidate.occurrence,"kind",kind)
            self.expect("INVALID_INPUT",FocusBinding,"b"*64,"c"*64,source)

    def test_p04_canonical_collections_and_no_caller_mutation(self):
        a,z = self.binding("a"),self.binding("z")
        raw = encode_bindings((z,a,z))
        self.expect("INVALID_INPUT",decode_bindings,C([json.loads(encode_bindings((z,)))[0],json.loads(encode_bindings((a,)))[0]]))
        self.expect("INVALID_INPUT",decode_bindings,C([json.loads(encode_bindings((a,)))[0]]*2))
        incoming = (FocusAdmission(z,PriorityTier.RELEVANT),FocusAdmission(a,PriorityTier.REQUIRED))
        original_wire = canonical_json(incoming)
        request = CheckpointRequest(self.task,0,CheckpointOp.START,self.agenda(),incoming)
        before = (id(request.task),id(request.agenda),id(request.incoming),encode_request(request))
        for _ in range(3):
            self.assertEqual(decode_request(encode_request(request)),request)
        self.assertEqual(before,(id(request.task),id(request.agenda),id(request.incoming),encode_request(request)))
        self.assertEqual(canonical_json(incoming),original_wire)
        self.assertEqual(encode_bindings((a,z)),raw)
        wire = json.loads(encode_request(request))
        wire["incoming"].reverse()
        self.expect("INVALID_INPUT",decode_request,C(wire))

    def test_p02_p03_nested_scope_alignment_and_accepted_failure_codes(self):
        from src.memory.checkpoint_contracts import encode_transition, encode_focus
        foreign_context = replace(self.context,task=TaskKey(Scope("project","foreign"),"task"))
        foreign_item = replace(self.item(),context=foreign_context)
        request = FocusRequest(self.context,0,0,(foreign_item,),())
        self.expect("SCOPE_MISMATCH",encode_transition,request)
        key = self.key()
        context = self.context
        incoming = self.item(tier=PriorityTier.REQUIRED,integrity=Integrity.UNKNOWN,applicability=Applicability.UNKNOWN)
        # Preserve the accepted REQUIRED_UNAVAILABLE family without inventing
        # a checkpoint-level authority or changing a historical status.
        state = FocusState.initial(context)
        object.__setattr__(state,"revision",1)
        object.__setattr__(state,"items",(incoming,))
        object.__setattr__(state,"last_receipt",TransitionReceipt(0,1,"d"*64,OperationKind.FOCUS,Outcome.APPLIED,()))
        self.expect("REQUIRED_UNAVAILABLE",encode_focus,state)
        bad_priorities = FocusRequest(context,0,0,(),((key,PriorityTier.REQUIRED),(key,PriorityTier.RELEVANT)))
        self.expect("CONFLICTING_REFERENCE",encode_transition,bad_priorities)

    def test_p03_structural_codec_does_not_apply_transition_eligibility(self):
        from src.memory.checkpoint_contracts import encode_transition, decode_transition
        item = self.item(observed_step=5,last_focused_step=5)
        request = FocusRequest(self.context,0,0,(item,),())
        # Accepted constructors permit this record; application owns STALE_STEP.
        self.assertEqual(decode_transition(encode_transition(request)),request)
        with self.assertRaises(WorkingMemoryError) as caught:
            update_focus(FocusState.initial(self.context),request)
        self.assertEqual(caught.exception.code,ErrorCode.STALE_STEP)
