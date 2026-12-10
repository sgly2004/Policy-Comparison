# Policy-Comparison

External-regulation internalisation: compile internal and external regulations into
a shared, typed semantic IR and check them with a deterministic solver.

The project answers one question per regulation clause:
**does the internal rule set cover the external obligation, and where exactly
does it fail?** It replaces top-k clause retrieval with a dependency closure over
symbols and a solver-backed proof or counterexample.

Design documents (the execution contract):

- [`Doc/README.md`](Doc/README.md) - architecture, mathematical core, module order
- [`Doc/01-ontology.md`](Doc/01-ontology.md) - business concept registry (M1)
- [`Doc/02-formal-contract.md`](Doc/02-formal-contract.md) - typed IR and solver contract (M0/M2/M4)
- [`Doc/03-validation.md`](Doc/03-validation.md) - engineering and experiment plan (M3/M5)
- [`Doc/04-references.md`](Doc/04-references.md) - upstream projects actually read

## Status

| Module | Issue | State |
|---|---|---|
| M0 shared contract, typed IR, adapters | [#1](https://github.com/sgly2004/Policy-Comparison/issues/1) | implemented, 27 tests green |
| M1 concept registry and incremental maintenance | [#2](https://github.com/sgly2004/Policy-Comparison/issues/2) | in progress |
| M2 automatic formalisation and fidelity review | [#3](https://github.com/sgly2004/Policy-Comparison/issues/3) | pending |
| M3 dependency closure and incremental index | [#4](https://github.com/sgly2004/Policy-Comparison/issues/4) | pending |
| M4 Z3 and Lean verification backends | [#5](https://github.com/sgly2004/Policy-Comparison/issues/5) | pending |
| M5 end-to-end evaluation and ablation | [#6](https://github.com/sgly2004/Policy-Comparison/issues/6) | pending |

## Install

Python 3.11 or newer.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e ".[dev]"
```

Locked versions are in [`requirements.lock`](requirements.lock). The Lean 4
backend needs a `leanprover/lean4:v4.36.0` toolchain (`elan toolchain install
leanprover/lean4:v4.36.0`); the Z3 backend needs `z3-solver` from the lock file.

No API key is needed for the deterministic paths (import, validation, solver,
tests). Model-backed paths read `PIPELINE_GLM_PRO_API_KEY` and
`PIPELINE_DEEPSEEK_API_KEY` from the environment.

## Shared contract

Every module reads and writes the types in
[`src/policy_comparison/schemas.py`](src/policy_comparison/schemas.py) and nothing
else:

| Type | Meaning |
|---|---|
| `Item` | an atomic clause with its side, document version, article path, text and source anchor |
| `Concept` | a shared business concept with kind, definition, signature and stable id |
| `Mention` | a surface form in an item, bound to a concept or to candidates |
| `Relation` | `equivalent` / `subclass` / `implies` / `disjoint` / `related` / `unknown` between two concepts |
| `Fact` | an enterprise background fact (absence of evidence is not evidence of absence) |
| `Expr` | the typed expression AST: `literal`, `var`, `apply`, `not`, `and`, `or`, `implies`, `eq`, `lt`, `le`, `gt`, `ge`, `add`, `sub`, `mul_const` |
| `Norm` | one executable rule: modality, scope, condition, consequent, exceptions, carrier, unresolved items |
| `CheckResult` | the multi-dimensional verdict for one external target |

`source_span` is a half-open Unicode codepoint interval into the **source
document** named by `(doc_id, doc_version)`; `Item.verify_backlink()` re-checks
that the item really comes from that text.

### Module interfaces

```python
# ingestion
load_items_jsonl(path) -> tuple[list[Item], ValidationReport]
AtomsGlmAdapter(root).import_items() -> ImportReport      # full import, no cap

# validation
validate_norm(norm, snapshot, known_item_ids=None) -> ValidationReport
validate_snapshot(snapshot) -> ValidationReport
check_rule_set(norms, snapshot) -> ValidationReport       # e.g. OR mis-split

# storage
Store(path).put_items(...) / .put_snapshot(...) / .load_snapshot()
write_jsonl(path, models) / read_jsonl(path, model)
```

`ValidationIssue.code` is a stable machine-readable error code
(`UNKNOWN_SYMBOL`, `UNBOUND_VARIABLE`, `ARITY_MISMATCH`, `TYPE_MISMATCH`,
`UNIT_CONFLICT`, `MISSING_SOURCE`, `OR_MIS_SPLIT`, `MISSING_ANCHOR`,
`DUPLICATE_ID`, `MISSING_VERSION`, ...). Nothing is ever silently repaired.

## CLI

```bash
# validate an Item List, verify every backlink, store it
.venv/bin/python -m policy_comparison.cli validate-items \
    --atoms-root 'data/<extraction-root>' \
    --store artifacts/local/items.sqlite \
    --out artifacts/local/items.jsonl

# export the JSON Schema of the shared contract
.venv/bin/python -m policy_comparison.cli export-schema --out artifacts/local/schema.json
```

`validate-items` reports documents seen, items accepted, items failed, issue
codes and the backlink success rate. `--scope <doc-id> ...` restricts the import
to an explicit document set; the import is never silently truncated.

## Tests

```bash
.venv/bin/python -m pytest tests/ -q
```

The suite needs no API key and no network access. Gold IR fixtures live in
[`tests/fixtures/`](tests/fixtures) and are hand-written, so they can fail the
implementation instead of merely describing it.

## Data boundaries

The repository is public. Only synthetic and openly licensed data may be
committed. Real regulations, review tables, organisation facts, credentials and
raw model request logs stay in the authorised local environment under
`data/` and `artifacts/local/`, both of which are git-ignored.
