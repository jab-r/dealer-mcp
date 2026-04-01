# CLAUDE.md

## Project

dealer-mcp is an MCP (Model Context Protocol) server that exposes the DEALER clinical reasoning engine to Claude Code. It loads a pre-classified SNOMED CT TBox snapshot and optional SapBERT concept linker at startup, then serves tools over stdin/stdout JSON-RPC for clinical term linking, patient finding assertion, and Bayesian differential diagnosis.

## Build

```bash
cargo build --release
```

Depends on sibling repos via path dependencies:
- `../dealer` — DEALER reasoning engine crates
- `../qdrant` — vector index (via dealer-vector)

## Run

```bash
./target/release/dealer-mcp \
    --tbox ../dealer/snomed_tbox.bin \
    --model ../dealer/sapbert/onnx/model_quantized.onnx \
    --tokenizer ../dealer/sapbert/tokenizer.json \
    --index ../dealer/snomed_index/ \
    --dimension 768
```

## Clinical Workflow

The primary diagnostic flow is: `reset_patient` → `link_terms` → `add_findings` → `get_associations` → `get_labels`

1. `reset_patient` — clear previous encounter
2. `link_terms` — map free-text clinical terms to SNOMED IRIs
3. `add_findings` — assert findings into the EL++ reasoner (triggers re-saturation)
4. **`get_associations`** — **THIS IS THE KEY TOOL.** Returns diseases/conditions linked to the patient's findings via UMLS relationship edges (manifestation_of, disease_has_finding, clinically_associated_with, etc.). This is how symptoms get linked to diagnoses. Always call this after add_findings.
5. `get_labels` — returns the inferred SNOMED hierarchy (IS-A parents of findings, useful for understanding categorization but NOT for diagnosis)

## MCP Tools

- `link_terms` — free text clinical terms → SNOMED IRIs via SapBERT embedding
- `add_findings` — assert findings (IRI + degree) into reasoner for a patient
- `add_relationship` — assert property relationships between individuals
- `add_role` — assert a SNOMED role on a patient's finding (findingSite, etc.)
- `get_associations` — **diseases/conditions associated with findings via UMLS edges** (manifestation_of, disease_has_finding, etc.). This is the differential diagnosis tool. Supports `role_filter` and `min_degree`.
- `get_labels` — raw fuzzy inferred labels (SNOMED IS-A hierarchy, not diagnoses)
- `diagnose` — Bayesian differential (experimental, high entropy on large ontologies)
- `update_evidence` — add/rule-out evidence for Bayesian diagnosis
- `reset_patient` — reset ABox for next encounter
