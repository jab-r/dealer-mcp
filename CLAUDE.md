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

## MCP Tools

- `link_terms` — free text clinical terms → SNOMED IRIs via SapBERT embedding
- `add_findings` — assert findings (IRI + degree) into reasoner for a patient
- `add_relationship` — assert property relationships between individuals
- `diagnose` — Bayesian differential diagnosis with posteriors + value of information
- `get_labels` — raw fuzzy inferred labels (no Bayes)
- `update_evidence` — add/rule-out evidence for iterative diagnosis
- `reset_patient` — reset ABox for next encounter
