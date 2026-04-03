# CLAUDE.md

## Project

dealer-mcp is an MCP (Model Context Protocol) server that exposes the DEALER clinical reasoning engine to Claude Code. It loads a pre-classified SNOMED CT TBox snapshot and optional SapBERT concept linker at startup, then serves tools over stdin/stdout JSON-RPC for clinical term linking, patient finding assertion, and differential diagnosis.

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
    --tbox ../dealer/snomed_umls_tbox.bin \
    --model ../dealer/sapbert/onnx/model_quantized.onnx \
    --tokenizer ../dealer/sapbert/tokenizer.json \
    --index ../dealer/snomed_index/ \
    --labels ../dealer/concept_labels.tsv \
    --prevalence ../dealer/prevalence.tsv \
    --dimension 768
```

## Clinical Diagnostic Workflow

The LLM-augmented diagnostic pipeline uses DEALER for concept grounding and prevalence calibration, with the LLM providing medical knowledge about which findings suggest which diagnoses.

### Steps

1. **`reset_patient`** — clear previous encounter
2. **`link_terms`** — map free-text clinical findings to SNOMED IRIs (e.g., "numbness in feet" → Paresthesia http://snomed.info/id/91019004)
3. **`add_findings`** — assert grounded findings into the EL++ reasoner with fuzzy degrees
4. **LLM generates candidate diagnoses** — given the linked findings (text + IRI + label), the LLM uses its medical knowledge to propose candidate diagnoses with likelihood estimates (0-1). This is where the disease↔finding association knowledge comes from.
5. **`link_terms`** — ground each candidate diagnosis text to a SNOMED IRI
6. **`lookup_prevalence`** — get disease prevalence (per 100K population) for each grounded diagnosis IRI
7. **LLM computes ranked differential** — `posterior ∝ likelihood × prevalence` for each candidate, sorted descending
8. **`pubmed_search`** — generate PubMed search URLs for key finding↔diagnosis pairs so the clinician can review the evidence

### Why the LLM provides the medical knowledge

SNOMED OWL provides structural attributes (finding site, morphology) but not "this finding suggests this diagnosis." UMLS MRREL has_manifestation is sparse (OMIM genetics only). MEDLINE co-occurrence is noisy (connects findings to procedures and demographics). The LLM already has comprehensive medical knowledge from training data — it knows that paresthesia + proximal weakness suggests polyneuropathy.

## MCP Tools

- **`link_terms`** — free text clinical terms → SNOMED IRIs via SapBERT embedding similarity
- **`add_findings`** — assert findings (IRI + degree) into reasoner for a patient
- **`add_relationship`** — assert property relationships between individuals
- **`add_role`** — assert a SNOMED role on a patient's finding (findingSite, etc.)
- **`lookup_prevalence`** — look up disease prevalence (per 100K) for SNOMED IRIs. Use for Bayesian prior estimation after LLM generates candidate diagnoses.
- **`pubmed_search`** — generate PubMed search URLs for finding↔diagnosis pairs. Provide evidence links the clinician can click to review the literature supporting each diagnostic association.
- **`diagnose`** — Bayesian differential via pre-built Bayes network (requires `--bayes` flag, optional/deprecated in favor of LLM pipeline)
- **`get_labels`** — raw fuzzy inferred labels (SNOMED IS-A hierarchy, not diagnoses)
- **`reset_patient`** — reset ABox for next encounter
