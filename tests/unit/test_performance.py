"""Engineering regressions for the no-rerank production path, with real Z3."""
from pathlib import Path

import numpy as np
import z3

from policy_comparison.canonicalize.candidates import CandidateGenerator
from policy_comparison.canonicalize.embedding import GlobalEmbedding
from policy_comparison.config import EncoderSettings
from policy_comparison.core.records import CanonicalConcept, KnowledgeSnapshot, LocalConcept, alignment_basis
from policy_comparison.core.types import ConceptKind
from policy_comparison.io.run_store import Fingerprint, RunStore
from policy_comparison.verify.solver import Z3Solver


class ControlledVectors(GlobalEmbedding):
    dimensions = 2

    def __init__(self, settings, root):
        super().__init__(settings, root, "fixed-engineering-inputs")
        self.encoded = []

    def _encode(self, texts):
        self.encoded.extend(texts)
        return np.array([[0, 1] if text.startswith("other") else [1, 0] for text in texts], dtype=np.float32)


def concept(local_id, text, definition=""):
    return LocalConcept(local_id=local_id, item_id=local_id, role="A",
                        kind=ConceptKind.PREDICATE, name=text, definition=definition)


def test_global_candidates_rank_across_pool_and_cache_vectors_and_indices(tmp_path):
    store = RunStore(tmp_path / "run", fingerprint=Fingerprint(), run_id="perf-01")
    settings = EncoderSettings(max_queries=1, max_pool=1)
    model = ControlledVectors(settings, tmp_path / "vectors")
    generator = CandidateGenerator(semantic_client=model, semantic_top_k=1, store=store)
    first = concept("1", "approval", "authorization")
    distractor = concept("2", "other term", "other definition")
    synonym = concept("3", "authorization", "approval")
    rows = [first, distractor, synonym]
    out = generator.build(rows)
    assert [(c.target_local_id, c.scores["semantic_name"]) for c in out.candidates["1"]] == [("3", 1.0)]
    assert len(model.encoded) == len(set(model.encoded)) == 4
    assert out.stats["channels"]["semantic_name"]["calls"] == 0
    restarted = ControlledVectors(settings, tmp_path / "vectors")
    second = CandidateGenerator(semantic_client=restarted, semantic_top_k=1, store=store)
    assert second.build(rows).stats["reused"]
    assert restarted.encoded == []
    changed = first.model_copy(update={"definition": "new scope definition"})
    out = second.build([changed, distractor, synonym])
    assert out.stats["identity"] != second.build(rows).stats["identity"]
    assert restarted.encoded == ["new scope definition"]


def test_global_alignment_generates_candidate_rows_only_for_b(tmp_path):
    model = ControlledVectors(EncoderSettings(), tmp_path)
    gen = CandidateGenerator(semantic_client=model, semantic_top_k=16)
    target = concept("K:a", "approval", "authorization")
    source = concept("B:a", "approval", "decision")
    b_only = concept("B:b", "approval", "other scope")
    result = gen.build([source, target, b_only], queries=[source, b_only], documents=[target])
    assert set(result.candidates) == {"B:a", "B:b"}
    assert [c.target_local_id for c in result.candidates["B:a"]] == ["K:a"]
    assert result.stats["channels"]["semantic_name"]["queries"] == 1
    assert result.stats["documents"] == 1


def test_binding_identity_changes_for_same_id_semantics_and_ignores_revision():
    c = CanonicalConcept(id="K:a", kind=ConceptKind.PREDICATE, name="approval", definition="original")
    snapshot = KnowledgeSnapshot(canonical_symbols=(c,))
    new_metadata = snapshot.model_copy(update={"revision": 1, "parent_hash": snapshot.hash()})
    changed = snapshot.model_copy(update={"canonical_symbols": (c.model_copy(update={"scope": "new scope"}),)})
    assert alignment_basis(snapshot) == alignment_basis(new_metadata)
    assert alignment_basis(snapshot) != alignment_basis(changed)


def test_identical_solver_query_reuses_evidence_but_constraints_and_observations_invalidate(tmp_path):
    solver = Z3Solver(artifact_dir=tmp_path)
    x, y = z3.Bools("x y")
    first = solver.session([("context", x)]).check("target", goal=x, terms={"value": x})
    assert first.status == "sat" and first.replayed and Path(first.smt2_path).is_file()
    again = solver.session([("context", x)]).check("target", goal=x, terms={"value": x})
    assert again == first and solver.calls == 1 and solver.reuses == 1
    changed = solver.session([("context", z3.Not(x))]).check("target", goal=x, terms={"value": x})
    assert changed.status == "unsat" and changed.smt2_path != first.smt2_path
    solver.session([("context", x)]).check("target", goal=x, terms={"value": y})
    assert solver.calls == 3


def test_trial_alignment_uses_changed_scope_without_publishing(tmp_path):
    from policy_comparison.canonicalize.judge import RelationJudge
    from policy_comparison.canonicalize.reconcile import Reconciler
    from policy_comparison.canonicalize.service import Canonicalizer

    class NoGatewayJudge(RelationJudge):
        def __init__(self):
            self.count = 0

        def judge(self, clusters, concepts, texts):
            self.count += 1
            return []

    store = RunStore(tmp_path / "run", fingerprint=Fingerprint(), run_id="perf-04")
    model = ControlledVectors(EncoderSettings(), tmp_path / "vectors")
    judge = NoGatewayJudge()
    m2 = Canonicalizer(generator=CandidateGenerator(semantic_client=model, store=store),
                       judge=judge, reconciler=Reconciler(), store=store)
    c = CanonicalConcept(id="K:a", kind=ConceptKind.PREDICATE, name="approval", definition="original")
    k0 = KnowledgeSnapshot(canonical_symbols=(c,))
    m2.extend_readonly(k0, [])
    unchanged = k0.model_copy(update={"revision": 1, "parent_hash": k0.hash()})
    reused = m2.extend_readonly(unchanged, [], publish=False)
    assert reused.stats["reused"] and reused.snapshot_hash == unchanged.hash()
    k1 = k0.model_copy(update={"canonical_symbols": (c.model_copy(update={"scope": "restricted"}),)})
    trial = m2.extend_readonly(k1, [], publish=False)
    assert not trial.stats.get("reused") and judge.count == 2
    assert store.read_artifact("alignment", "alignment.json")["snapshot_hash"] == k0.hash()



def test_content_changed_on_disk_is_not_reused(tmp_path):
    store = RunStore(tmp_path / "run", fingerprint=Fingerprint(), run_id="perf-identity")
    path = Path(store.write_artifact("candidates", "key.json", {"rank": 1}))
    assert store.read_artifact("candidates", "key.json") == {"rank": 1}
    path.write_text('{"rank":2}', encoding="utf-8")
    assert store.read_artifact("candidates", "key.json") is None


def test_group_judgement_deduplicates_inputs_but_preserves_local_candidates():
    import json

    from policy_comparison.canonicalize.judge import DEFERRED, RelationJudge
    from policy_comparison.canonicalize.reconcile import Reconciler
    from policy_comparison.core.types import SourceRef

    quote = "the purchasing authority approves the application"
    source = SourceRef(doc_id="d", item_id="1", quote=quote)
    first = concept("1", "approval").model_copy(update={"source_refs": (source,)})
    copy = first.model_copy(update={"local_id": "2"})
    other = first.model_copy(update={"local_id": "3", "scope": "external"})
    choices = {c.local_id: c for c in (first, copy, other)}

    class GroupReply:
        def chat(self, messages, **kwargs):
            payload = json.loads(messages[1]["content"])
            assert {row["local_id"] for row in payload["concepts"]} == {"1", "3"}
            assert payload["candidate_pairs"] == [["1", "3"]]
            return {"parsed": {
                "groups": [{"representative": "3", "members": [
                    {"id": "1", "evidence_quote": quote + " and some invented text"}
                ]}],
                "conflicts": {"invalid": True},
            }}

    judge = RelationJudge(GroupReply())
    judge.grouped = True
    pairs = [("1", "2"), ("1", "3"), ("2", "3")]
    out = judge.judge([pairs], choices, {})
    assert {(row.a, row.b) for row in out} == set(pairs)
    assert [row.reason for row in out if row.relation == "unknown"] == [DEFERRED]
    assert not any(row.evidence_verified for row in out)
    result = Reconciler().reconcile(out, choices)
    assert all(len(merge.members) == 1 for merge in result.merges)
    assert len(result.pending) == 3


def test_normalized_vector_modified_in_cache_is_rejected(tmp_path):
    import pytest

    from policy_comparison.core.records import content_hash
    from policy_comparison.io.clients import SemanticServiceUnavailable

    model = ControlledVectors(EncoderSettings(), tmp_path / "vectors")
    model.rank(["approval"], ["approval"], 1)
    path = model.cache_root / (content_hash("approval") + ".npz")
    with np.load(path, allow_pickle=False) as cached:
        digest = cached["digest"].item()
    np.savez(path, vector=np.array([0, 1], dtype=np.float32), digest=digest)

    restarted = ControlledVectors(EncoderSettings(), tmp_path / "vectors")
    with pytest.raises(SemanticServiceUnavailable, match="invalid cached vector"):
        restarted.rank(["approval"], ["approval"], 1)
    assert restarted.encoded == []


def test_global_candidate_cache_distinguishes_k0_and_alignment_limits(tmp_path):
    model = ControlledVectors(EncoderSettings(), tmp_path)
    generator = CandidateGenerator(semantic_client=model, top_k=1, semantic_top_k=3)
    symbols = [concept("1", "approval"), concept("2", "purchase"), concept("3", "authorization")]
    build = generator.build(symbols)
    align = generator.build(symbols, queries=list(symbols), documents=symbols)
    assert len(build.candidates["1"]) == 2
    assert len(align.candidates["1"]) == 1
    assert build.stats["identity"] != align.stats["identity"]


def test_grouped_binding_restarts_from_disk_and_scope_change_invalidates(tmp_path):
    from policy_comparison.canonicalize.judge import RelationJudge
    from policy_comparison.canonicalize.reconcile import Reconciler
    from policy_comparison.canonicalize.service import Canonicalizer
    from policy_comparison.core.records import LocalBundle
    from policy_comparison.core.types import BOOL_TYPE, ParamSpec, Side, Signature, SourceRef

    quote = "the authority approves the application"
    source = SourceRef(doc_id="fixture", item_id="b", quote=quote)
    b = concept("b", "approval").model_copy(update={
        "role": "B", "scope": "internal",
        "signature": Signature(params=(ParamSpec(name="file", type=BOOL_TYPE),
                                       ParamSpec(name="authority", type=BOOL_TYPE))),
        "source_refs": (source,),
    })
    a = CanonicalConcept(
        id="K:a", kind=ConceptKind.PREDICATE, name="approval", scope="internal",
        signature=Signature(params=(ParamSpec(name="purchaser", type=BOOL_TYPE),
                                    ParamSpec(name="application", type=BOOL_TYPE))),
        source_refs=(source,),
    )
    snapshot = KnowledgeSnapshot(canonical_symbols=(a,))
    bundle = LocalBundle(item_id="b", role="B", side=Side.INTERNAL, status="complete", concepts=(b,))
    expected = {"file": "application", "authority": "purchaser"}

    class GroupReply:
        calls = 0

        def chat(self, messages, **kwargs):
            self.calls += 1
            return {"parsed": {"groups": [{"representative": "K:a", "members": [
                {"id": "b", "evidence_quote": quote, "argument_mapping": expected}
            ]}]}}

    reply = GroupReply()

    def canonicalizer(store):
        judge = RelationJudge(reply)
        judge.grouped = True
        model = ControlledVectors(EncoderSettings(), tmp_path / "vectors")
        return Canonicalizer(generator=CandidateGenerator(semantic_client=model, store=store),
                             judge=judge, reconciler=Reconciler(), store=store)

    directory = tmp_path / "run"
    store = RunStore(directory, fingerprint=Fingerprint(), run_id="perf-bindings")
    alignment = canonicalizer(store).extend_readonly(snapshot, [bundle])
    assert alignment.mapping == {"b": "K:a"}
    assert alignment.argument_mappings == {"b": expected}
    assert alignment.evidence["b"][0]["quote"] == quote
    store.close()

    restarted = RunStore(directory, create=False)
    service = canonicalizer(restarted)
    again = service.extend_readonly(snapshot, [bundle], publish=False)
    assert again.stats["reused"] and again.argument_mappings == alignment.argument_mappings
    assert reply.calls == 1
    changed = snapshot.model_copy(update={"canonical_symbols": (a.model_copy(update={"scope": "other"}),)})
    invalidated = service.extend_readonly(changed, [bundle], publish=False)
    assert invalidated.mapping == {"b": None} and reply.calls == 2
    assert restarted.read_artifact("alignment", "alignment.json")["snapshot_hash"] == snapshot.hash()
    restarted.close()


def test_grouped_distinct_meanings_block_transitive_merge_without_asserting_disjoint():
    from policy_comparison.canonicalize.judge import RelationJudge
    from policy_comparison.canonicalize.reconcile import Reconciler
    from policy_comparison.core.types import SourceRef

    quote = "the two duties are defined separately"
    choices = {key: concept(key, "authority").model_copy(update={
        "source_refs": (SourceRef(doc_id="fixture", item_id=key, quote=quote),)
    }) for key in ("a", "b", "c")}

    class GroupReply:
        def chat(self, messages, **kwargs):
            return {"parsed": {
                "groups": [{"representative": "b", "members": [
                    {"id": "a", "evidence_quote": quote}, {"id": "c", "evidence_quote": quote},
                ]}],
                "conflicts": [{"a": "a", "b": "c", "kind": "distinct", "evidence_quote": quote}],
            }}

    judge = RelationJudge(GroupReply())
    judge.grouped = True
    out = judge.judge([[("a", "b"), ("b", "c")], [("a", "c")]], choices, {})
    assert {row.relation for row in out} == {"equivalent", "distinct"}
    result = Reconciler().reconcile(out, choices)
    assert len(result.merges) == 3
    assert all(relation.kind.value != "disjoint" for relation in result.relations)


def test_primary_cluster_is_sent_once_without_covering_each_candidate():
    import json

    from policy_comparison.canonicalize.candidates import Candidate, CandidateSet
    from policy_comparison.canonicalize.judge import RelationJudge
    from policy_comparison.canonicalize.reconcile import Reconciler
    from policy_comparison.core.types import SourceRef

    quote = "same evidenced duty"
    concepts = {key: concept(key, key).model_copy(update={
        "source_refs": (SourceRef(doc_id="d", item_id=key, quote=quote),),
    }) for key in "abcde"}
    raw = [("a", "b"), *((source,target) for source in "ab" for target in "cde")]
    candidates = CandidateSet(candidates={key:[] for key in concepts}, symbols=list(concepts.values()))
    for a,b in raw:
        candidates.candidates[a].append(Candidate(a,b,scores={"semantic_name":1.0},same_name=True))

    class Client:
        requests = []

        def chat(self, messages, **kwargs):
            payload = json.loads(messages[-1]["content"])
            self.requests.append(payload)
            ids = {row["name"]:row["id"] for row in payload["concepts"]}
            return {"parsed":{"groups":[{"representative":ids["b"],"members":[
                {"id":ids["a"],"e":"e1"},{"id":ids["c"],"e":"absent"},
            ]}]}}

    reconciler = Reconciler()
    reconciler.begin(concepts)
    client = Client()
    _, stats = RelationJudge(client).iterate(candidates,concepts,{},reconciler)
    assert len(client.requests) == 1 and "candidate_pairs" not in client.requests[0]
    assert client.requests[0]["evidence"] == {"e1":quote}
    assert reconciler.union.find("a") == reconciler.union.find("b")
    assert reconciler.union.find("c") != reconciler.union.find("a")
    assert stats["duplicate_judgements_eliminated"] == 3
    assert sum(map(len,candidates.candidates.values())) == stats["original_edges"] == 7


def test_assignment_plan_replays_chained_historical_contractions():
    from policy_comparison.canonicalize.candidates import Candidate, CandidateSet
    from policy_comparison.canonicalize.judge import Judgement, RelationJudge
    from policy_comparison.canonicalize.reconcile import Reconciler

    concepts = {key: concept(key, key) for key in "abcd"}
    edges = {"a": [Candidate("a", "d", scores={"semantic_name": 1.0})]}
    candidates = CandidateSet(candidates=edges, symbols=list(concepts.values()))
    reconciler = Reconciler()
    reconciler.begin(concepts)
    history = [Judgement(a, b, "equivalent", evidence_verified=True) for a, b in (("a", "b"), ("b", "c"))]
    _, plan = RelationJudge(object()).iterate(candidates, concepts, {}, reconciler, inherited=history, plan_only=True)
    assert reconciler.union.find("a") == "c"
    assert plan["initial_representatives"] == 2
    assert plan["preserved_candidate_edges"] == 1
    assert plan["cross_anchors_if_no_new_merges"] == 1


def test_representative_parameter_paths_compose_and_reject_conflicting_cycle():
    from policy_comparison.canonicalize.judge import Judgement
    from policy_comparison.canonicalize.reconcile import Reconciler
    from policy_comparison.core.types import BOOL_TYPE, ParamSpec, Signature

    params = {"a":("x","y"),"b":("u","v"),"c":("i","j")}
    concepts = {local:concept(local,local).model_copy(update={"signature":Signature(
        params=tuple(ParamSpec(name=p,type=BOOL_TYPE) for p in pair))})
        for local,pair in params.items()}
    def proposal(a,b,mapping):
        return Judgement(a,b,"equivalent",argument_mapping=mapping,evidence_verified=True)

    reconciler = Reconciler()
    reconciler.begin(concepts)
    assert len(reconciler.apply([proposal("a","b",{"x":"v","y":"u"})])) == 1
    assert len(reconciler.apply([proposal("b","c",{"u":"i","v":"j"})])) == 1
    assert reconciler.apply([proposal("a","c",{"x":"i","y":"j"})]) == []
    result = reconciler.finish()
    assert len(result.merges) == 1
    assert result.merges[0].argument_mappings["a"] == {"x":"j","y":"i"}
    assert "existing equivalence path" in result.rejected[-1]["reason"]


def test_iterative_alignment_keeps_two_accepted_competitors_unbound(tmp_path):
    from policy_comparison.canonicalize.judge import RelationJudge
    from policy_comparison.canonicalize.reconcile import Reconciler
    from policy_comparison.canonicalize.service import Canonicalizer
    from policy_comparison.core.records import LocalBundle
    from policy_comparison.core.types import Side, SourceRef

    ref = SourceRef(doc_id="fixture",item_id="b", quote="same evidenced duty")
    local = concept("b","approval").model_copy(update={"role":"B","source_refs":(ref,)})
    snapshot = KnowledgeSnapshot(canonical_symbols=tuple(
        CanonicalConcept(id=key,kind=ConceptKind.PREDICATE,name="approval",source_refs=(ref,))
        for key in ("K:one","K:two")
    ))
    bundle = LocalBundle(item_id="b",role="B",side=Side.INTERNAL,status="complete",concepts=(local,))

    class Client:
        def chat(self, messages, **kwargs):
            import json
            payload=json.loads(messages[-1]["content"])
            source, options=next(iter(payload["targets"].items()))
            return {"parsed":{"groups":[{"representative":source,"members":[{"id":key,"e":"e1"}
                         for key in options]}]}}

    judge = RelationJudge(Client())
    judge.iterative = True
    model = ControlledVectors(EncoderSettings(),tmp_path)
    service = Canonicalizer(generator=CandidateGenerator(semantic_client=model),
                            judge=judge,reconciler=Reconciler())
    alignment = service.extend_readonly(snapshot,[bundle])
    assert alignment.mapping == {"b":None}
    assert {value["canonical_id"] for value in alignment.pending[0].candidate_interpretations} == {"K:one","K:two"}
    assert len(snapshot.canonical_symbols) == 2


def test_cross_assignment_expands_only_after_explicit_ambiguity():
    import json

    from policy_comparison.canonicalize.candidates import Candidate, CandidateSet
    from policy_comparison.canonicalize.judge import RelationJudge

    concepts={"b":concept("b","query").model_copy(update={"role":"B"}),
              **{str(i):concept(str(i),str(i)) for i in range(8)}}
    candidates=CandidateSet(symbols=list(concepts.values()),candidates={"b":[
        Candidate("b",str(i),scores={"semantic_name":1.0-i/10},same_name=True)
        for i in range(8)
    ]})

    class Client:
        sizes=[]

        def chat(self,messages,**kwargs):
            body=json.loads(messages[-1]["content"])
            source,options=next(iter(body["targets"].items()))
            self.sizes.append(len(options))
            return {"parsed":{"ambiguous":[source]} if len(self.sizes)==1 else {"independent":[source]}}

    client=Client()
    _,stats=RelationJudge(client).iterate(candidates,concepts,{},None,sources={"b"})
    assert client.sizes == [5,3]
    assert stats["expanded_anchors"]==1
    assert len(candidates.candidates["b"])==8
