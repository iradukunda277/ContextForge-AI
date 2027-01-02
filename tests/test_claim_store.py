"""Persistent M06 contract fixtures. Synthetic logs never prove external execution."""
import dataclasses
import importlib
import hashlib
import json
import os
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest

import relate
from src.evidence_archive import EvidenceArchive
from src.relate_adapter import import_graph
from src.snapshot_membership import snapshot_nodes
from src.memory.encoding import EventSource, EpisodeInput, EventContext, EventKind, OriginKind
from src.memory.episode_store import capture_view, append_episode
from src.memory.working_contracts import CandidateKey, OccurrenceRef, OccurrenceKind, EvidenceKey, LocatorKind
from src.memory.claim_contracts import ConceptKey, ConceptKind, ClaimKey, Predicate, ValidityWindow, ValidityKind, claim_id
from src.memory.verification_store import CapturePolicy, CaptureBinding, verify_from_store
from src.memory.verification import VerificationTarget, TestResult

from src.memory.working_contracts import Scope
from src.memory.episode_store import EpisodeView


class ClaimTypesTest(unittest.TestCase):
    def test_strict_version_and_view(self):
        m = importlib.import_module('src.memory.claim_store')
        scope = Scope('p', 'a')
        for value in (True, -1, 2**63, 1.0):
            with self.subTest(value=value), self.assertRaises(m.ClaimStoreError) as cm:
                m.ClaimLedgerView(scope, value, EpisodeView(scope, 's', 0))
            self.assertEqual(cm.exception.code.value, 'INVALID_INPUT')
        with self.assertRaises(m.ClaimStoreError) as cm:
            m.ClaimLedgerView(scope, 0, EpisodeView(Scope('p','other'), 's',0))
        self.assertEqual(str(cm.exception), 'SCOPE_MISMATCH')

    def test_receipt_exact_wire_and_frozen(self):
        m = importlib.import_module('src.memory.claim_store')
        scope = Scope('p','a')
        r = m.ClaimBatchReceipt(scope,1,'b'*64,'c'*64,m.ClaimBatchDisposition.NOOP,(),())
        self.assertEqual(r.to_wire(), dict(scope={'project_id':'p','actor_id':'a'},
            version=1,batch_digest='b'*64,request_digest='c'*64,disposition='NOOP',
            entry_ids=[],replacement_ids=[]))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            r.version = 2
        with self.assertRaises(m.ClaimStoreError):
            m.ClaimBatchReceipt(scope,0,'b'*64,'c'*64,m.ClaimBatchDisposition.NOOP,(),())

    def test_request_empty_and_raw_count_rejected(self):
        m = importlib.import_module('src.memory.claim_store')
        v = EpisodeView(Scope('p','a'),'s',0)
        with self.assertRaises(m.ClaimStoreError) as cm:
            m.ClaimBatchRequest(v,0,None,'','goal',(),())
        self.assertEqual(str(cm.exception),'INVALID_INPUT')
        with self.assertRaises(m.ClaimStoreError) as cm:
            m.ClaimBatchRequest(v,0,None,'','goal',(None,)*129,())
        self.assertEqual(str(cm.exception),'LIMIT_EXCEEDED')


def canonical(v):
    return json.dumps(v,ensure_ascii=True,sort_keys=True,separators=(',',':'),allow_nan=False)


def digest(v):
    return hashlib.sha256(canonical(v).encode()).hexdigest()


class ClaimStoreTest(unittest.TestCase):
    def setUp(self):
        self.m = importlib.import_module('src.memory.claim_store')
        # Standard tempfile honors the dispatcher-pinned TEMP/TMP outside worktree.
        self.tmp = tempfile.TemporaryDirectory(prefix='m06-')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root/'source'; self.source.mkdir()
        (self.root/'archive').mkdir()
        self.archive = EvidenceArchive(self.root/'archive')
        self.db_path = self.root/'db.rl'
        self.db = relate.connect(str(self.db_path))
        self.addCleanup(lambda:self.db.close())
        self.scope = Scope('p','a')
        self.head = 's1'
        self.events = []
        self.add_event('e1')

    def add_event(self, ident, result=None, environment='prod', versions=(('engine','1'),), head=None,
                  occurred='2027-01-01T00:00:10.000000Z'):
        if head is not None: self.head=head
        key=digest(['cf-event/v1',self.scope.to_wire(),'fixture',ident])
        raw=(canonical(dict(schema='cf-test-outcome/v1',scope=self.scope.to_wire(),event_key=key,
            solution_id='solution',test_id='test',attempt_id=ident,environment_id=environment,
            component_versions=[list(p) for p in versions],result=result))+'\n').encode() if result else b'relation fixture evidence\n'
        filename=ident+'.txt';(self.source/filename).write_bytes(raw)
        import_graph(self.db,{'nodes':[dict(id=ident,label='fixture',source_file=filename,source_location='L1')],'links':[]},
            project_id=self.scope.project_id,snapshot_id=self.head,source_root=self.source,archive=self.archive,mode='FULL')
        row=snapshot_nodes(self.db,self.scope.project_id,self.head)[0]
        source=EventSource(self.head,CandidateKey(OccurrenceRef(self.scope.project_id,OccurrenceKind.SNAP_NODE,row['key']),
            EvidenceKey(self.scope.project_id,row['source_revision_id'],LocatorKind.LINE,'L1',1,1,row['sha256'])))
        request=EpisodeInput(self.scope,'fixture',ident,EventKind.TEST_RESULT if result else EventKind.USER_MESSAGE,
            OriginKind.TOOL_REPORTED if result else OriginKind.USER_REPORTED,
            occurred,'2027-01-01T00:00:25.000000Z',
            EventContext('task',environment,None,versions,None),'synthetic evidence',(source,))
        receipt=append_episode(self.db,self.archive,view=self.ev(),request=request)
        self.events.append((receipt,source,raw))
        return receipt,source

    def ev(self):
        return capture_view(self.db,self.archive,scope=self.scope,expected_head=self.head)

    def admission(self,index=0,object_id='category'):
        r,s,_=self.events[index]
        c=ClaimKey(ConceptKey(self.scope,ConceptKind.OTHER,'fixture','subject'),Predicate.IS_A,
            ConceptKey(self.scope,ConceptKind.CATEGORY,'fixture',object_id),None)
        return self.m.ClaimAdmission(c,r.event_key,r.record_digest,(s,),ValidityWindow(ValidityKind.UNKNOWN,None,None))

    def request(self,version=0,admissions=None):
        return self.m.ClaimBatchRequest(self.ev(),version,None,'','goal',
            (self.admission(),) if admissions is None else admissions,())

    def commit(self,req):
        return self.m.commit_claims(self.db,self.archive,request=req,capture_policy=CapturePolicy(self.scope))

    def read(self,version=None):
        v=self.m.capture_claim_view(self.db,self.archive,scope=self.scope,expected_head=self.head)
        if version is not None: v=dataclasses.replace(v,version=version)
        return self.m.read_claims(self.db,self.archive,view=v,effective_at='2027-01-01T00:00:30.000000Z')

    def fingerprint(self):
        nodes=[dict(r) for r in self.db.execute('MATCH (n) RETURN id(n) AS id,labels(n) AS labels,properties(n) AS p').fetchall()]
        edges=[dict(r) for r in self.db.execute('MATCH (a)-[r]->(b) RETURN id(a) AS a,id(b) AS b,type(r) AS type,properties(r) AS p').fetchall()]
        archive=sorted((str(p.relative_to(self.archive.root)),hashlib.sha256(p.read_bytes()).hexdigest())
            for p in self.archive.root.rglob('*') if p.is_file())
        return digest([sorted(nodes,key=canonical),sorted(edges,key=canonical),archive])

    def test_empty_historical_view_read_only(self):
        before=self.fingerprint();r=self.read()
        self.assertEqual(r.view.version,0);self.assertEqual(r.preview.groups,())
        self.assertIsNone(r.verification);self.assertEqual(r.preview.authority,'NOT_AUTHORITY')
        self.assertEqual(self.fingerprint(),before)

    def test_relation_new_exact_graph_and_history(self):
        req=self.request();receipt=self.commit(req)
        self.assertEqual((receipt.version,receipt.disposition.value),(1,'NEW'))
        rows=self.db.execute('MATCH (b:CFClaimBatch) RETURN properties(b) AS p').fetchall()
        self.assertEqual(len(rows),1);p=rows[0]['p']
        expected_key=digest(['claim-batch/v1',{'project_id':'p','actor_id':'a'},1])
        self.assertEqual(p['key'],expected_key)
        intent=json.loads(p['intent_json'])
        self.assertEqual(receipt.request_digest,digest(['claim-batch-request/v1',intent]))
        self.assertEqual(receipt.batch_digest,digest(['claim-batch-record/v1',self.scope.to_wire(),1,None,
            receipt.request_digest,dict(scope=self.scope.to_wire(),snapshot_id=self.head,max_sequence=1),
            list(receipt.entry_ids),[]]))
        before=self.fingerprint();r=self.read()
        self.assertEqual(r.preview.groups[0].status.value,'PROPOSAL_ONLY')
        self.assertEqual(self.read(0).preview.groups,())
        self.assertEqual(self.fingerprint(),before)

    def test_retry_noop_and_changed_intent(self):
        req=self.request();new=self.commit(req);before=self.fingerprint()
        retry=self.commit(req)
        self.assertEqual(retry.disposition.value,'RETRY');self.assertEqual(retry.entry_ids,new.entry_ids)
        noop=self.commit(dataclasses.replace(req,expected_version=1,cue='new intent'))
        self.assertEqual(noop.disposition.value,'NOOP');self.assertEqual(noop.entry_ids,())
        self.assertNotEqual(noop.request_digest,new.request_digest)
        self.assertEqual(self.commit(req).disposition.value,'RETRY')
        with self.assertRaises(self.m.ClaimStoreError) as cm:self.commit(dataclasses.replace(req,goal='other'))
        self.assertEqual(str(cm.exception),'OPERATION_CONFLICT')
        self.assertEqual(before,self.fingerprint())

    def test_null01_logical_hash_and_native_readback_reopen(self):
        req=self.request();r=self.commit(req)
        a=req.admissions[0];s=a.sources[0]
        intent=dict(schema=1,view=dict(scope=self.scope.to_wire(),snapshot_id='s1',max_sequence=1),
            expected_version=0,target=None,cue='',goal='goal',replacements=[],capture_bindings=[],
            admissions=[dict(claim=a.claim.to_wire(),event_key=a.event_key,record_digest=a.record_digest,
                sources=[dict(snapshot_id=s.snapshot_id,candidate=s.candidate.to_wire())],
                validity=dict(kind='UNKNOWN',start=None,end=None))])
        eid='d3ff69a7e00bf46c8ecc2b7573da78e9040c04eb110f0df09a710a7ef61a6a1b'
        self.assertEqual(r.entry_ids,(eid,))
        self.assertEqual(r.request_digest,digest(['claim-batch-request/v1',intent]))
        self.assertEqual(r.batch_digest,digest(['claim-batch-record/v1',self.scope.to_wire(),1,None,
            digest(['claim-batch-request/v1',intent]),intent['view'],[eid],[]]))
        p=self.db.execute('MATCH (n:CFClaimBatch) RETURN properties(n) AS p').fetchall()[0]['p']
        self.assertNotIn('previous_digest',p)
        before=self.fingerprint();self.assertEqual(self.commit(req).disposition.value,'RETRY')
        self.db.close();self.db=relate.connect(str(self.db_path))
        self.assertEqual(self.read().view.version,1);self.assertEqual(self.fingerprint(),before)

    def test_null02_later_previous_digest_strict(self):
        first=self.commit(self.request())
        second=self.commit(self.request(1,(self.admission(object_id='second'),)))
        p=self.db.execute('MATCH (n:CFClaimBatch {version:2}) RETURN properties(n) AS p').fetchall()[0]['p']
        self.assertEqual(p['previous_digest'],first.batch_digest)
        for value in (None,'','A'*64,'f'*64,True):
            with self.subTest(value=value):
                self.db.execute('MATCH (n:CFClaimBatch {version:2}) SET n.previous_digest=$value',dict(value=value))
                before=self.fingerprint()
                with self.assertRaises(self.m.ClaimStoreError) as cm:self.read()
                self.assertEqual(str(cm.exception),'STORE_INTEGRITY')
                self.assertEqual(before,self.fingerprint())
                self.db.execute('MATCH (n:CFClaimBatch {version:2}) SET n.previous_digest=$value',dict(value=first.batch_digest))
        self.assertEqual(self.read().view.version,second.version)

    def test_null03_no_other_schema_or_topology_tolerance(self):
        self.commit(self.request())
        for field,value,restore in (('extra',1,None),('view_json',None,canonical(dict(scope=self.scope.to_wire(),snapshot_id='s1',max_sequence=1))),
                ('previous_digest','a'*64,None),('version',True,1)):
            with self.subTest(field=field):
                self.db.execute('MATCH (n:CFClaimBatch) SET n.'+field+'=$value',dict(value=value))
                before=self.fingerprint()
                with self.assertRaises(self.m.ClaimStoreError) as cm:self.read()
                self.assertEqual(str(cm.exception),'STORE_INTEGRITY');self.assertEqual(before,self.fingerprint())
                self.db.execute('MATCH (n:CFClaimBatch) SET n.'+field+'=$value',dict(value=restore))
        self.db.execute('MATCH (n:CFClaimBatch) CREATE (n)-[r:CF_CLAIM_BATCH_PREVIOUS]->(n) SET r.key=$key',dict(key='a'*64))
        before=self.fingerprint()
        with self.assertRaises(self.m.ClaimStoreError) as cm:self.read()
        self.assertEqual(str(cm.exception),'STORE_INTEGRITY');self.assertEqual(before,self.fingerprint())

    def outcome(self,index,value='PASS',environment='prod',versions=(('engine','1'),)):
        r,s,_=self.events[index]
        target=VerificationTarget(self.scope,'solution','test',environment,versions)
        claim=ClaimKey(ConceptKey(self.scope,ConceptKind.SOLUTION,'engineering','solution'),
            Predicate.TEST_OUTCOME,TestResult(value),target)
        return self.m.ClaimAdmission(claim,r.event_key,r.record_digest,(s,),ValidityWindow(ValidityKind.UNKNOWN,None,None))

    def policy(self,indices):
        return CapturePolicy(self.scope,tuple(CaptureBinding(self.scope,self.events[i][0].event_key,
            self.events[i][0].record_digest,self.events[i][1]) for i in indices))

    def outcome_request(self,admissions,version=0):
        return self.m.ClaimBatchRequest(self.ev(),version,admissions[0].claim.target,'unrelated cue','goal',admissions,())

    def test_reported_pass_fail_and_full_fresh_current_decision(self):
        self.add_event('pass','PASS',head='s2')
        self.add_event('fail','FAIL',head='s3')
        req=self.outcome_request((self.outcome(1),));policy=self.policy((1,2))
        r=self.m.commit_claims(self.db,self.archive,request=req,capture_policy=policy)
        self.assertEqual(r.disposition.value,'NEW')
        view=self.m.capture_claim_view(self.db,self.archive,scope=self.scope,expected_head=self.head)
        before=self.fingerprint()
        current=self.m.project_current_claims(self.db,self.archive,view=view,effective_at='2027-01-01T00:00:30.000000Z',
            target=req.target,cue='unrelated cue',goal='goal',capture_policy=policy)
        self.assertEqual(current.preview.groups[0].status.value,'REPORTED_PASS')
        self.assertEqual(current.verification.decision.verdict.value,'REJECT')
        self.assertIn(self.events[2][0].event_key,current.verification.assessed_event_keys)
        self.assertEqual(self.fingerprint(),before)
        self.m.commit_claims(self.db,self.archive,request=self.outcome_request((self.outcome(2,'FAIL'),),1),capture_policy=policy)
        self.assertEqual(self.read().preview.groups[0].status.value,'REPORTED_CONFLICT')

    def test_unknown_context_atomic_rejection_and_separate_diagnostics(self):
        self.add_event('unknown','PASS',environment=None,head='s2')
        unknown=self.outcome(1,environment=None)
        req=self.outcome_request((unknown,self.admission()))
        before=self.fingerprint()
        with self.assertRaises(self.m.ClaimStoreError) as cm:
            self.m.commit_claims(self.db,self.archive,request=req,capture_policy=self.policy((1,)))
        self.assertEqual(str(cm.exception),'SOURCE_BINDING_INVALID')
        diag=verify_from_store(self.db,self.archive,view=self.ev(),target=req.target,cue='',goal='goal',capture_policy=self.policy((1,)))
        self.assertTrue(any(o.applicability.value=='UNKNOWN' for o in diag.decision.outcomes))
        self.assertEqual(self.fingerprint(),before);self.assertEqual(self.read().view.version,0)

    def test_exact_test_retry_after_event_advance_and_policy_conflict(self):
        self.add_event('pass','PASS',head='s2')
        req=self.outcome_request((self.outcome(1),));policy=self.policy((1,))
        original=self.m.commit_claims(self.db,self.archive,request=req,capture_policy=policy)
        self.add_event('fail','FAIL',head='s3')
        before=self.fingerprint()
        retry=self.m.commit_claims(self.db,self.archive,request=req,capture_policy=policy)
        self.assertEqual((retry.disposition.value,retry.batch_digest,retry.entry_ids),('RETRY',original.batch_digest,original.entry_ids))
        with self.assertRaises(self.m.ClaimStoreError) as cm:
            self.m.commit_claims(self.db,self.archive,request=req,capture_policy=self.policy((1,2)))
        self.assertEqual(str(cm.exception),'OPERATION_CONFLICT')
        with self.assertRaises(self.m.ClaimStoreError) as cm:
            self.m.commit_claims(self.db,self.archive,request=dataclasses.replace(req,expected_version=1),capture_policy=policy)
        self.assertEqual(str(cm.exception),'STALE_VIEW');self.assertEqual(self.fingerprint(),before)

    def test_literal_cutoff_table_and_pending_replacement(self):
        # Exact CUT01-20 fixture from frozen v4; separate native DB/archive.
        self.db.close();self.db_path=self.root/'temporal.rl';self.db=relate.connect(str(self.db_path))
        self.source=self.root/'temporal-source';self.source.mkdir()
        ar=self.root/'temporal-archive';ar.mkdir();self.archive=EvidenceArchive(ar)
        self.events=[];self.head='S1';self.add_event('e1','PASS');s1=self.ev()
        self.add_event('e2','FAIL',head='S2',occurred='2027-01-01T00:00:20.000000Z');s2=self.ev()
        a=self.outcome(0);f=self.outcome(1,'FAIL');policy=self.policy((0,1))
        self.m.commit_claims(self.db,self.archive,request=self.outcome_request((a,)),capture_policy=policy)
        q=dataclasses.replace(self.admission(0),validity=ValidityWindow(ValidityKind.INTERVAL,
            '2027-01-01T00:00:10.000000Z','2027-01-01T00:00:20.000000Z'))
        self.commit(self.request(1,(q,)))
        self.m.commit_claims(self.db,self.archive,request=self.outcome_request((f,),2),capture_policy=policy)
        self.add_event('e3',head='S3');r,s,_=self.events[2]
        replacement=self.m.ReplacementAdmission(claim_id(a.claim),claim_id(f.claim),r.event_key,r.record_digest,s,
            '2027-01-01T00:00:30.000000Z')
        self.commit(self.m.ClaimBatchRequest(self.ev(),3,None,'','goal',(),(replacement,)))
        cases=[(0,'S1',0,'30.000000',0,0,None),(0,'S3',3,'30.000000',0,0,None),
            (1,'S1',1,'10.000000',1,0,None),(1,'S3',3,'30.000000',1,0,None),
            (2,'S1',1,'10.000000',2,0,None),(2,'S1',0,'30.000000',0,0,'STALE_VIEW'),
            (3,'S1',2,'30.000000',0,0,'STALE_VIEW'),(3,'S2',1,'30.000000',0,0,'STALE_VIEW'),
            (3,'S2',2,'20.000000',2,0,None),(4,'S2',3,'30.000000',0,0,'STALE_VIEW'),
            (4,'S3',2,'30.000000',0,0,'STALE_VIEW'),(4,'S3',3,'09.999999',0,0,None),
            (4,'S3',3,'10.000000',2,0,None),(4,'S3',3,'19.999999',2,0,None),
            (4,'S3',3,'20.000000',2,0,None),(4,'S3',3,'29.999999',2,0,None),
            (4,'S3',3,'30.000000',2,1,None),(5,'S3',3,'30.000000',0,0,'STALE_VERSION'),
            (0,'absent',0,'30.000000',0,0,'STALE_VIEW'),(0,'S3',4,'30.000000',0,0,'STALE_VIEW')]
        before=self.fingerprint()
        for i,(version,snapshot,n,seconds,count,pending,error) in enumerate(cases,1):
            with self.subTest(case='CUT%02d'%i):
                view=self.m.ClaimLedgerView(self.scope,version,EpisodeView(self.scope,snapshot,n))
                if error:
                    with self.assertRaises(self.m.ClaimStoreError) as cm:
                        self.m.read_claims(self.db,self.archive,view=view,effective_at='2027-01-01T00:00:'+seconds+'Z')
                    self.assertEqual(str(cm.exception),error)
                else:
                    out=self.m.read_claims(self.db,self.archive,view=view,effective_at='2027-01-01T00:00:'+seconds+'Z')
                    self.assertEqual(sum(len(g.entries) for g in out.preview.groups),count)
                    self.assertEqual(len(out.preview.pending_replacements),pending);self.assertIsNone(out.verification)
                    if version>=3 and count and seconds>='20.000000':
                        self.assertEqual(out.preview.groups[0].status.value,'REPORTED_CONFLICT')
        self.assertEqual(before,self.fingerprint())

    def test_replacement_chronology_scope_and_cycles_no_mutation(self):
        self.add_event('pass','PASS',head='s2');self.add_event('fail','FAIL',head='s3')
        a,f=self.outcome(1),self.outcome(2,'FAIL');policy=self.policy((1,2))
        self.m.commit_claims(self.db,self.archive,request=self.outcome_request((a,f)),capture_policy=policy)
        self.add_event('proposal',head='s4');r,s,_=self.events[3]
        p=self.m.ReplacementAdmission(claim_id(a.claim),claim_id(f.claim),r.event_key,r.record_digest,s,'2027-01-01T00:00:30.000000Z')
        self.commit(self.m.ClaimBatchRequest(self.ev(),1,None,'','goal',(),(p,)))
        before=self.fingerprint()
        reverse=dataclasses.replace(p,old_claim_id=p.new_claim_id,new_claim_id=p.old_claim_id)
        with self.assertRaises(self.m.ClaimStoreError) as cm:
            self.commit(self.m.ClaimBatchRequest(self.ev(),2,None,'','goal',(),(reverse,)))
        self.assertEqual(str(cm.exception),'INVALID_INPUT');self.assertEqual(before,self.fingerprint())
        out=self.read();self.assertEqual(len(out.preview.pending_replacements),1)
        self.assertEqual(out.preview.groups[0].status.value,'REPORTED_CONFLICT')

    def test_m01_public_handoff_fresh_negative_pack_no_authority(self):
        from src.memory.working_contracts import TaskKey,ContextKey,PriorityTier,BudgetSpec,BudgetUnit
        from src.memory.checkpoint_contracts import Agenda,CheckpointRequest,CheckpointOp,FocusBinding,FocusAdmission
        from src.memory.checkpoint_store import commit_checkpoint,resume,validate_current_pack
        self.add_event('pass','PASS',head='s2');self.add_event('fail','FAIL',head='s3')
        req=self.outcome_request((self.outcome(1),self.outcome(2,'FAIL')));policy=self.policy((1,2))
        self.m.commit_claims(self.db,self.archive,request=req,capture_policy=policy)
        entries=self.read().preview.groups[0].entries
        incoming=tuple(FocusAdmission(FocusBinding(ref.event_key,ref.record_digest,ref.source),PriorityTier.REQUIRED)
            for entry in entries for ref in entry.refs)
        task=TaskKey(self.scope,'handoff');context=ContextKey(task,'goal1',self.head,'epoch1')
        agenda=Agenda(context,self.ev(),req.target,'','goal',0,'review evidence','boundary1')
        receipt=commit_checkpoint(self.db,self.archive,request=CheckpointRequest(task,0,CheckpointOp.START,
            agenda=agenda,incoming=incoming[:1]),capture_policy=policy)
        receipt=commit_checkpoint(self.db,self.archive,request=CheckpointRequest(task,receipt.version,CheckpointOp.FOCUS,
            incoming=incoming[1:]),capture_policy=policy)
        spec=BudgetSpec(BudgetUnit.UTF8_BYTE,16384,1024,512,'utf8')
        before=self.fingerprint()
        out=resume(self.db,self.archive,task=task,expected_version=receipt.version,capture_policy=policy,spec=spec)
        self.assertEqual(out.verification.decision.verdict.value,'REJECT')
        self.assertEqual(set(out.pack.selected_keys),{a.binding.key for a in incoming})
        self.assertTrue(validate_current_pack(self.db,self.archive,task=task,expected_version=receipt.version,
            checkpoint_digest=receipt.checkpoint_digest,current=out.pack,capture_policy=policy,spec=spec))
        self.assertEqual(before,self.fingerprint())

    def test_graph_schema_codec_and_global_edge_collision(self):
        self.commit(self.request())
        # A foreign unrelated edge must not reuse an owned edge key globally.
        key=self.db.execute('MATCH ()-[r:CF_CLAIM_EVIDENCE]->() RETURN r.key AS key').fetchall()[0]['key']
        self.db.execute('CREATE (a:Fixture {project_id:"foreign"}),(b:Fixture {project_id:"foreign"}) CREATE (a)-[r:CF_CLAIM_EVIDENCE]->(b) SET r += $p',
            dict(p=dict(schema=1,key=key,project_id='foreign',actor_id='other',source_json='{}')))
        before=self.fingerprint()
        with self.assertRaises(self.m.ClaimStoreError) as cm:self.read()
        self.assertEqual(str(cm.exception),'STORE_INTEGRITY');self.assertEqual(before,self.fingerprint())

    def test_raw_limits_and_noncanonical_intent_reject_before_mutation(self):
        a=self.admission();source=a.sources[0]
        with self.assertRaises(self.m.ClaimStoreError) as cm:
            self.m.ClaimAdmission(a.claim,a.event_key,a.record_digest,(source,)*129,a.validity)
        self.assertEqual(str(cm.exception),'LIMIT_EXCEEDED')
        full=dataclasses.replace(a,sources=(source,)*128)
        # Raw duplicate refs count before normalization: 512 accepted,640 rejected.
        self.request(admissions=(full,)*4)
        with self.assertRaises(self.m.ClaimStoreError) as cm:self.request(admissions=(full,)*5)
        self.assertEqual(str(cm.exception),'LIMIT_EXCEEDED')
        with self.assertRaises(self.m.ClaimStoreError) as cm:dataclasses.replace(self.request(),cue='x'*16385)
        self.assertEqual(str(cm.exception),'LIMIT_EXCEEDED')
        self.commit(self.request())
        row=self.db.execute('MATCH (n:CFClaimBatch) RETURN n.intent_json AS raw').fetchall()[0]['raw']
        bad='{ "schema":1,'+row[1:]
        self.db.execute('MATCH (n:CFClaimBatch) SET n.intent_json=$raw',dict(raw=bad))
        before=self.fingerprint()
        with self.assertRaises(self.m.ClaimStoreError) as cm:self.read()
        self.assertEqual(str(cm.exception),'STORE_INTEGRITY');self.assertEqual(before,self.fingerprint())

    def test_each_native_write_rollback_uncertain_commit_and_caller_transaction(self):
        req=self.request();before=self.fingerprint()
        for n in range(1,11):  # literal relation batch:5nodes+5edges
            with self.subTest(write=n),self.assertRaises(self.m.ClaimStoreError) as cm:
                self.m.commit_claims(self.db,self.archive,request=req,capture_policy=CapturePolicy(self.scope),fail_after=n)
            self.assertEqual(str(cm.exception),'STORE_UNAVAILABLE');self.assertEqual(before,self.fingerprint())
            self.assertTrue(self.db.autocommit);self.assertFalse(self.db._transaction_open())
        self.db.autocommit=False
        self.db.execute('MATCH (n) RETURN count(n) AS count')
        with self.assertRaises(self.m.ClaimStoreError) as cm:self.commit(req)
        self.assertEqual(str(cm.exception),'STORE_UNAVAILABLE');self.assertTrue(self.db._transaction_open())
        self.db.rollback();self.db.autocommit=True
        class CommitAfterProxy:
            def __init__(proxy,db):object.__setattr__(proxy,'wrapped',db)
            def __getattr__(proxy,name):return getattr(proxy.wrapped,name)
            def __setattr__(proxy,name,value):setattr(proxy.wrapped,name,value)
            def commit(proxy):proxy.wrapped.commit();raise RuntimeError('synthetic ambiguous acknowledgement')
        with self.assertRaises(self.m.ClaimStoreError) as cm:
            self.m.commit_claims(CommitAfterProxy(self.db),self.archive,request=req,capture_policy=CapturePolicy(self.scope))
        self.assertEqual(str(cm.exception),'COMMIT_UNCERTAIN')
        self.db.close();self.db=relate.connect(str(self.db_path))
        self.assertEqual(self.commit(req).disposition.value,'RETRY');self.assertEqual(self.read().view.version,1)

    def test_persisted_fabricated_view_is_integrity_not_caller_staleness(self):
        self.commit(self.request())
        raw=self.db.execute('MATCH (n:CFClaimBatch) RETURN n.intent_json AS raw').fetchall()[0]['raw']
        w=json.loads(raw);w['view']['max_sequence']=99
        self.db.execute('MATCH (n:CFClaimBatch) SET n.intent_json=$raw',dict(raw=canonical(w)))
        before=self.fingerprint()
        with self.assertRaises(self.m.ClaimStoreError) as cm:self.read()
        self.assertEqual(str(cm.exception),'STORE_INTEGRITY');self.assertEqual(before,self.fingerprint())

    def test_public_upstream_error_mapping_and_no_mutation(self):
        from unittest.mock import patch
        from src.memory.verification_store import VerificationStoreError,VerificationStoreErrorCode
        from src.memory.episode_store import EpisodeStoreError,EpisodeStoreErrorCode
        self.add_event('pass','PASS',head='s2');req=self.outcome_request((self.outcome(1),));policy=self.policy((1,))
        before=self.fingerprint()
        m05={'INVALID_INPUT':'INVALID_INPUT','LIMIT_EXCEEDED':'LIMIT_EXCEEDED','STORE_NOT_READY':'FOUNDATION_NOT_READY',
            'STORE_UNAVAILABLE':'STORE_UNAVAILABLE','PROJECTION_INTEGRITY':'STORE_INTEGRITY',
            'CAPTURE_BINDING_INVALID':'SOURCE_BINDING_INVALID','RECALL_INCOMPLETE':'SOURCE_BINDING_INVALID'}
        for source,expected in m05.items():
            with self.subTest(source=source),patch.object(self.m,'verify_from_store',side_effect=VerificationStoreError(VerificationStoreErrorCode(source))):
                with self.assertRaises(self.m.ClaimStoreError) as cm:
                    self.m.commit_claims(self.db,self.archive,request=req,capture_policy=policy)
                self.assertEqual(str(cm.exception),expected)
        event={'FOUNDATION_NOT_READY':'FOUNDATION_NOT_READY','SOURCE_UNAVAILABLE':'STORE_INTEGRITY',
            'STALE_VIEW':'STALE_VIEW','STORE_UNAVAILABLE':'STORE_UNAVAILABLE','STORE_INTEGRITY':'STORE_INTEGRITY',
            'SOURCE_BINDING_INVALID':'SOURCE_BINDING_INVALID','LIMIT_EXCEEDED':'LIMIT_EXCEEDED'}
        for source,expected in event.items():
            with self.subTest(event=source),patch.object(self.m,'read_episodes',side_effect=EpisodeStoreError(EpisodeStoreErrorCode(source))):
                with self.assertRaises(self.m.ClaimStoreError) as cm:
                    self.m.commit_claims(self.db,self.archive,request=req,capture_policy=policy)
                self.assertEqual(str(cm.exception),expected)
        self.assertEqual(before,self.fingerprint())

    def test_scope_and_exact_source_binding_fail_closed(self):
        a=self.admission()
        for bad in (dataclasses.replace(a,record_digest='a'*64),dataclasses.replace(a,event_key='b'*64),
                    dataclasses.replace(a,sources=(dataclasses.replace(a.sources[0],snapshot_id='absent'),))):
            with self.subTest(admission=bad),self.assertRaises(self.m.ClaimStoreError) as cm:
                self.commit(self.request(admissions=(bad,)))
            self.assertEqual(str(cm.exception),'SOURCE_BINDING_INVALID')
        before=self.fingerprint()
        foreign=Scope('p','other')
        with self.assertRaises(self.m.ClaimStoreError) as cm:
            self.m.commit_claims(self.db,self.archive,request=self.request(),capture_policy=CapturePolicy(foreign))
        self.assertEqual(str(cm.exception),'SCOPE_MISMATCH');self.assertEqual(before,self.fingerprint())
        # A foreign actor's empty ledger is a distinct valid scoped view.
        view=self.m.capture_claim_view(self.db,self.archive,scope=foreign,expected_head=self.head)
        self.assertEqual(view.version,0)

    def test_native_128_batches_entries_retry_noop_and_129_rejection(self):
        last=None;request=None
        for i in range(128):
            request=self.request(i,(self.admission(object_id='category-%03d'%i),))
            last=self.commit(request)
            self.assertEqual(last.version,i+1)
        before=self.fingerprint()
        self.assertEqual(self.commit(request).disposition.value,'RETRY')
        noop=self.commit(dataclasses.replace(request,expected_version=128))
        self.assertEqual((noop.version,noop.disposition.value,noop.entry_ids),(128,'NOOP',()))
        with self.assertRaises(self.m.ClaimStoreError) as cm:
            self.commit(self.request(128,(self.admission(object_id='category-overflow'),)))
        self.assertEqual(str(cm.exception),'LIMIT_EXCEEDED')
        self.assertEqual(before,self.fingerprint())
        self.assertEqual(len(self.read().preview.groups),128)

    def test_utf8_request_boundary_and_history_preparse_cap(self):
        from unittest.mock import patch
        req=dataclasses.replace(self.request(),cue='é'*8192)
        self.assertEqual(len(req.cue.encode()),16384)
        self.commit(req)
        with self.assertRaises(self.m.ClaimStoreError) as cm:dataclasses.replace(req,cue=req.cue+'é')
        self.assertEqual(str(cm.exception),'LIMIT_EXCEEDED')
        # Actual stored bytes, no patched caps: aggregate overflow precedes parsing.
        huge='x'*(32*1024*1024+1)
        self.db.execute('MATCH (n:CFClaimBatch) SET n.intent_json=$raw',dict(raw=huge))
        with patch.object(self.m,'_json',side_effect=AssertionError('oversize parsed')):
            with self.assertRaises(self.m.ClaimStoreError) as cm:self.read()
        self.assertEqual(str(cm.exception),'LIMIT_EXCEEDED')

    def test_fresh_readonly_subprocess_after_live_source_deleted(self):
        self.commit(self.request());before=self.fingerprint()
        for p in self.source.iterdir():p.unlink()
        self.db.close()
        script='''import json,sys,relate
from src.evidence_archive import EvidenceArchive
from src.memory.working_contracts import Scope
from src.memory.claim_store import capture_claim_view,read_claims
with relate.connect(sys.argv[1],read_only=True) as db:
 ar=EvidenceArchive(sys.argv[2]);v=capture_claim_view(db,ar,scope=Scope('p','a'),expected_head='s1')
 r=read_claims(db,ar,view=v,effective_at='2027-01-01T00:00:30.000000Z')
 print(json.dumps([v.version,r.preview.authority,r.preview.groups[0].status.value,r.verification]))
'''
        result=subprocess.run([sys.executable,'-B','-c',script,str(self.db_path),str(self.archive.root)],capture_output=True,
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1'),check=False)
        self.assertEqual(result.returncode,0,result.stderr.decode())
        self.assertEqual(json.loads(result.stdout),[1,'NOT_AUTHORITY','PROPOSAL_ONLY',None])
        self.db=relate.connect(str(self.db_path));self.assertEqual(before,self.fingerprint())

    def test_uncertain_initial_autocommit_transition_is_sanitized(self):
        class TransitionProxy:
            def __init__(proxy,db):object.__setattr__(proxy,'wrapped',db)
            def __getattr__(proxy,name):return getattr(proxy.wrapped,name)
            def __setattr__(proxy,name,value):
                setattr(proxy.wrapped,name,value)
                if name=='autocommit' and value is False:raise RuntimeError('synthetic transition ambiguity')
        before=self.fingerprint()
        with self.assertRaises(self.m.ClaimStoreError) as cm:
            self.m.commit_claims(TransitionProxy(self.db),self.archive,request=self.request(),capture_policy=CapturePolicy(self.scope))
        self.assertEqual(str(cm.exception),'COMMIT_UNCERTAIN')
        self.db.close();self.db=relate.connect(str(self.db_path));self.assertEqual(before,self.fingerprint())

    def test_identical_source_bytes_distinct_occurrences_preserved(self):
        first=self.commit(self.request());old=self.m.capture_claim_view(self.db,self.archive,scope=self.scope,expected_head=self.head)
        self.add_event('e2',head='s2')
        self.assertEqual(self.events[0][2],self.events[1][2])
        second=self.commit(self.request(1,(self.admission(1),)))
        self.assertNotEqual(first.entry_ids,second.entry_ids)
        current=self.read();self.assertEqual(len(current.preview.groups),1)
        self.assertEqual(len(current.preview.groups[0].entries),2)
        historical=self.m.read_claims(self.db,self.archive,view=old,effective_at='2027-01-01T00:00:30.000000Z')
        self.assertEqual(len(historical.preview.groups[0].entries),1)

    def test_persisted_entry_bytes_bounded_and_codec_strict(self):
        self.commit(self.request())
        raw=self.db.execute('MATCH (n:CFClaimEntry) RETURN n.entry_json AS raw').fetchall()[0]['raw']
        for bad in (' '+raw,raw[:-1]+',"origin":"PROPOSAL"}',canonical(dict(json.loads(raw),extra=True))):
            with self.subTest(case=bad[:40]):
                self.db.execute('MATCH (n:CFClaimEntry) SET n.entry_json=$raw',dict(raw=bad))
                before=self.fingerprint()
                with self.assertRaises(self.m.ClaimStoreError) as cm:self.read()
                self.assertEqual(str(cm.exception),'STORE_INTEGRITY');self.assertEqual(before,self.fingerprint())
        self.db.execute('MATCH (n:CFClaimEntry) SET n.entry_json=$raw',dict(raw='x'*(2*1024*1024+1)))
        with self.assertRaises(self.m.ClaimStoreError) as cm:self.read()
        self.assertEqual(str(cm.exception),'LIMIT_EXCEEDED')

    def test_native_128_pending_replacements_and_129_rejection(self):
        self.add_event('pass','PASS',head='s2');self.add_event('fail','FAIL',head='s3')
        a,f=self.outcome(1),self.outcome(2,'FAIL')
        self.m.commit_claims(self.db,self.archive,request=self.outcome_request((a,f)),capture_policy=self.policy((1,2)))
        self.add_event('proposal',head='s4');r,s,_=self.events[3]
        replacements=tuple(self.m.ReplacementAdmission(claim_id(a.claim),claim_id(f.claim),r.event_key,r.record_digest,s,
            '2027-01-01T00:00:30.%06dZ'%i) for i in range(128))
        req=self.m.ClaimBatchRequest(self.ev(),1,None,'','goal',(),replacements)
        self.commit(req)
        view=self.m.capture_claim_view(self.db,self.archive,scope=self.scope,expected_head=self.head)
        out=self.m.read_claims(self.db,self.archive,view=view,effective_at='2027-01-01T00:00:31.000000Z')
        self.assertEqual(len(out.preview.pending_replacements),128)
        self.assertEqual(out.preview.groups[0].status.value,'REPORTED_CONFLICT')
        before=self.fingerprint();self.assertEqual(self.commit(req).disposition.value,'RETRY')
        self.assertEqual(self.commit(dataclasses.replace(req,expected_version=2)).disposition.value,'NOOP')
        overflow=dataclasses.replace(replacements[0],effective_at='2027-01-01T00:00:30.000128Z')
        with self.assertRaises(self.m.ClaimStoreError) as cm:
            self.commit(self.m.ClaimBatchRequest(self.ev(),2,None,'','goal',(),(overflow,)))
        self.assertEqual(str(cm.exception),'LIMIT_EXCEEDED');self.assertEqual(before,self.fingerprint())

    def test_m01_unsupported_required_and_foreign_pointer_rejected(self):
        from src.memory.working_contracts import TaskKey,ContextKey,PriorityTier,WorkingMemoryError
        from src.memory.checkpoint_contracts import Agenda,CheckpointRequest,CheckpointOp,FocusBinding,FocusAdmission,CheckpointError
        from src.memory.checkpoint_store import commit_checkpoint
        self.commit(self.request());ref=self.read().preview.groups[0].entries[0].refs[0]
        target=VerificationTarget(self.scope,'solution','test','prod',(('engine','1'),))
        diag=verify_from_store(self.db,self.archive,view=self.ev(),target=target,cue='synthetic evidence',goal='goal',capture_policy=CapturePolicy(self.scope))
        self.assertTrue(any(c.event_key==ref.event_key and c.source==ref.source for c in diag.decision.checks))
        task=TaskKey(self.scope,'unsupported');context=ContextKey(task,'g',self.head,'e')
        agenda=Agenda(context,self.ev(),target,'synthetic evidence','goal',0,'','boundary')
        pin=FocusAdmission(FocusBinding(ref.event_key,ref.record_digest,ref.source),PriorityTier.REQUIRED)
        before=self.fingerprint()
        with self.assertRaises(WorkingMemoryError) as cm:
            commit_checkpoint(self.db,self.archive,request=CheckpointRequest(task,0,CheckpointOp.START,agenda=agenda,incoming=(pin,)),capture_policy=CapturePolicy(self.scope))
        self.assertEqual(cm.exception.code.value,'REQUIRED_UNAVAILABLE');self.assertEqual(before,self.fingerprint())
        foreign=Scope('p','other');task=TaskKey(foreign,'foreign');view=capture_view(self.db,self.archive,scope=foreign,expected_head=self.head)
        agenda=Agenda(ContextKey(task,'g',self.head,'e'),view,dataclasses.replace(target,scope=foreign),'synthetic evidence','goal',0,'','boundary')
        with self.assertRaises(CheckpointError) as cm:
            commit_checkpoint(self.db,self.archive,request=CheckpointRequest(task,0,CheckpointOp.START,agenda=agenda,incoming=(pin,)),capture_policy=CapturePolicy(foreign))
        self.assertEqual(cm.exception.code.value,'SOURCE_BINDING_INVALID');self.assertEqual(before,self.fingerprint())

    def test_m01_current_gate_budget_revoked_capture_and_stale_view(self):
        from src.memory.working_contracts import TaskKey,ContextKey,PriorityTier,BudgetSpec,BudgetUnit,WorkingMemoryError
        from src.memory.checkpoint_contracts import Agenda,CheckpointRequest,CheckpointOp,FocusBinding,FocusAdmission,CheckpointError
        from src.memory.checkpoint_store import commit_checkpoint,resume
        self.add_event('pass','PASS',head='s2');req=self.outcome_request((self.outcome(1),));policy=self.policy((1,))
        self.m.commit_claims(self.db,self.archive,request=req,capture_policy=policy)
        view=self.m.capture_claim_view(self.db,self.archive,scope=self.scope,expected_head=self.head)
        ref=self.read().preview.groups[0].entries[0].refs[0]
        task=TaskKey(self.scope,'current');context=ContextKey(task,'g',self.head,'e')
        agenda=Agenda(context,self.ev(),req.target,'','goal',0,'','boundary')
        pin=FocusAdmission(FocusBinding(ref.event_key,ref.record_digest,ref.source),PriorityTier.REQUIRED)
        r=commit_checkpoint(self.db,self.archive,request=CheckpointRequest(task,0,CheckpointOp.START,agenda=agenda,incoming=(pin,)),capture_policy=policy)
        spec=BudgetSpec(BudgetUnit.UTF8_BYTE,16384,0,0,'utf8')
        pack=resume(self.db,self.archive,task=task,expected_version=r.version,capture_policy=policy,spec=spec).pack
        before=self.fingerprint()
        with self.assertRaises(WorkingMemoryError) as cm:
            resume(self.db,self.archive,task=task,expected_version=r.version,capture_policy=policy,spec=dataclasses.replace(spec,budget=pack.used-1))
        self.assertEqual(cm.exception.code.value,'REQUIRED_OVER_BUDGET')
        with self.assertRaises(CheckpointError) as cm:
            resume(self.db,self.archive,task=task,expected_version=r.version,capture_policy=CapturePolicy(self.scope),spec=spec)
        self.assertEqual(cm.exception.code.value,'REVALIDATION_REQUIRED');self.assertEqual(before,self.fingerprint())
        self.add_event('new',head='s3');before=self.fingerprint()
        with self.assertRaises(self.m.ClaimStoreError) as cm:
            self.m.project_current_claims(self.db,self.archive,view=view,effective_at='2027-01-01T00:00:30.000000Z',
                target=req.target,cue='',goal='goal',capture_policy=policy)
        self.assertEqual(str(cm.exception),'STALE_VIEW')
        with self.assertRaises(CheckpointError) as cm:
            resume(self.db,self.archive,task=task,expected_version=r.version,capture_policy=policy,spec=spec)
        self.assertEqual(cm.exception.code.value,'STALE_CONTEXT');self.assertEqual(before,self.fingerprint())

    def raw_aggregate_fixture(self):
        # Public reviewer reproducer M06-R1-001: legal escaped component values
        # make canonical entry bytes large while individual/count/ref caps pass.
        versions=tuple(('component-%03d'%i,'v'+'\x01'*250+'z') for i in range(64))
        self.add_event('wide','PASS',versions=versions,head='s2')
        a=self.outcome(1,versions=versions);r,s,raw=self.events[1]
        primitive=dict(claim=a.claim.to_wire(),origin='REPORTED_TEST',
            event_key=r.event_key,record_digest=r.record_digest,known_sequence=2,
            occurred_at='2027-01-01T00:00:10.000000Z',observed_at='2027-01-01T00:00:25.000000Z',
            refs=[dict(scope=dict(project_id='p',actor_id='a'),event_key=r.event_key,
                record_digest=r.record_digest,source=dict(snapshot_id='s2',candidate=s.candidate.to_wire()))],
            recorded_test=json.loads(raw),validity=dict(kind='UNKNOWN',start=None,end=None))
        # Independent primitive JSON measurement, not a product planning helper.
        unit=len(canonical(primitive).encode('utf-8'));cap=8*1024*1024
        self.assertEqual(unit,196561);self.assertLess(unit,2*1024*1024)
        allowed=cap//unit
        self.assertEqual(allowed,42);self.assertLessEqual(allowed*unit,cap)
        self.assertGreater((allowed+1)*unit,cap);self.assertEqual(unit*64,12579904)
        print('M06-R1-001 unit_bytes=%d under_count=%d under_bytes=%d over_count=64 over_bytes=%d cap=%d'%
            (unit,allowed,allowed*unit,unit*64,cap),flush=True)
        return self.outcome_request((a,)),self.policy((1,)),a,allowed

    def reject_raw_aggregate(self,request,policy):
        before=self.fingerprint()
        try:
            with self.assertRaises(self.m.ClaimStoreError) as cm:
                self.m.commit_claims(self.db,self.archive,request=request,capture_policy=policy)
            self.assertEqual(cm.exception.code.value,'LIMIT_EXCEEDED')
            self.assertEqual(str(cm.exception),'LIMIT_EXCEEDED')
        finally:
            # Retain this assertion even if a buggy NEW succeeds and mutates.
            self.assertEqual(before,self.fingerprint())

    def test_raw_aggregate_new_before_dedup_and_attainable_under_limit(self):
        small,policy,a,allowed=self.raw_aggregate_fixture()
        self.reject_raw_aggregate(dataclasses.replace(small,admissions=(a,)*64),policy)
        receipt=self.m.commit_claims(self.db,self.archive,
            request=dataclasses.replace(small,admissions=(a,)*allowed),capture_policy=policy)
        self.assertEqual((receipt.disposition.value,receipt.version,len(receipt.entry_ids)),('NEW',1,1))

    def test_raw_aggregate_retry_before_success_and_under_limit_unchanged(self):
        small,policy,a,allowed=self.raw_aggregate_fixture()
        first=self.m.commit_claims(self.db,self.archive,request=small,capture_policy=policy)
        before=self.fingerprint()
        retry=self.m.commit_claims(self.db,self.archive,
            request=dataclasses.replace(small,admissions=(a,)*allowed),capture_policy=policy)
        self.assertEqual((retry.disposition.value,retry.batch_digest,retry.entry_ids),
            ('RETRY',first.batch_digest,first.entry_ids));self.assertEqual(before,self.fingerprint())
        self.reject_raw_aggregate(dataclasses.replace(small,admissions=(a,)*64),policy)

    def test_raw_aggregate_noop_before_success_and_under_limit_unchanged(self):
        small,policy,a,allowed=self.raw_aggregate_fixture()
        first=self.m.commit_claims(self.db,self.archive,request=small,capture_policy=policy)
        before=self.fingerprint()
        noop=self.m.commit_claims(self.db,self.archive,
            request=dataclasses.replace(small,expected_version=1,admissions=(a,)*allowed),capture_policy=policy)
        self.assertEqual((noop.disposition.value,noop.batch_digest,noop.entry_ids),('NOOP',first.batch_digest,()))
        self.assertEqual(before,self.fingerprint())
        self.reject_raw_aggregate(dataclasses.replace(small,expected_version=1,admissions=(a,)*64),policy)
