"""Policy-Comparison: external-regulation internalisation compiler and verifier.

Modules:

* ``schemas``  - the shared typed contract (Item / Concept / Mention / Relation /
  Fact / Expr / Norm / CheckResult).
* ``validation`` - static type / signature / unit / provenance checking.
* ``storage`` - SQLite store and JSONL exchange format.
* ``ingestion`` - adapters for existing Item Lists and the atoms-glm artefacts.
* ``ontology`` - concept registry, candidate recall, relation classification,
  reconciliation and incremental maintenance (M1).
* ``compiler`` - LLM driven compilation to typed norms with an independent
  fidelity reviewer (M2).
* ``indexing`` - dependency closure, applicability and incremental invalidation
  (M3).
* ``solver`` - Z3 and Lean backends and the check protocol (M4).
* ``evaluation`` - runners, metrics and artefacts (M5).
"""

__version__ = "0.1.0"
