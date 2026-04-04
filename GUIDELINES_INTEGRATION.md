# Guidelines Integration Plan for dealer-mcp

Implementation plan for integrating the `dealer-guidelines` retrieval layer into the dealer-mcp diagnostic pipeline.

## Prerequisites

The `dealer-guidelines` crate (in `../dealer/crates/dealer-guidelines/`) provides:
- `GuidelineStore::load(index_dir, embedder)` — loads a pre-built guideline index
- `GuidelineStore::retrieve_for_differential(posteriors, clinical_context, max_results)` — two-pass retrieval (IRI lookup + semantic search)
- `RankedGuideline { chunk, score, match_type }` — ranked results with recommendation class, evidence level, source, section

The guideline index is built separately via `dealer build-guidelines` (see `../dealer/CLAUDE.md`). The MCP server consumes the pre-built index at startup, same pattern as the TBox snapshot and concept index.

## Changes Required

### 1. Add dependency and CLI args

**File: `Cargo.toml`**

```toml
dealer-guidelines = { path = "../dealer/crates/dealer-guidelines", features = ["embed"] }
```

**File: `src/main.rs`**

Add three CLI arguments:

```rust
/// Path to pre-built guideline index directory
#[arg(long)]
guideline_index: Option<String>,

/// Path to BioLORD ONNX model for guideline semantic search
#[arg(long)]
guideline_model: Option<String>,

/// Path to BioLORD tokenizer.json
#[arg(long)]
guideline_tokenizer: Option<String>,
```

All three are required together. If any is provided, all must be present.

### 2. Load guideline store at startup

**File: `src/state.rs`**

Add `GuidelineStore` to `SharedState`:

```rust
pub struct SharedState {
    // ... existing fields ...
    pub guidelines: Option<dealer_guidelines::GuidelineStore>,
}
```

In `SharedState::load()`, after loading the concept linker:

```rust
let guidelines = if let (Some(index_dir), Some(model), Some(tokenizer)) =
    (&args.guideline_index, &args.guideline_model, &args.guideline_tokenizer)
{
    let embedder = dealer_embed::Embedder::from_files(
        model, tokenizer, dealer_embed::PoolingStrategy::MeanTokens,
    )?;
    Some(dealer_guidelines::GuidelineStore::load(
        Path::new(index_dir), embedder,
    )?)
} else {
    None
};
```

### 3. Add `retrieve_guidelines` tool

**File: `src/tools.rs`**

Add the tool definition to `tool_definitions()`:

```json
{
    "name": "retrieve_guidelines",
    "description": "Retrieve clinical guideline passages relevant to a differential diagnosis. Returns ranked guideline chunks with source, section, recommendation class (I/IIa/IIb/III), and evidence level. Call this AFTER computing the differential to surface evidence-based treatment recommendations.",
    "inputSchema": {
        "type": "object",
        "properties": {
            "concept_iris": {
                "type": "array",
                "items": { "type": "string" },
                "description": "SNOMED IRIs of top posterior diagnoses from the differential"
            },
            "posteriors": {
                "type": "array",
                "items": { "type": "number" },
                "description": "Posterior probabilities, parallel to concept_iris"
            },
            "clinical_context": {
                "type": "string",
                "description": "Free-text clinical summary (demographics, key findings, top diagnoses) for semantic search"
            },
            "max_results": {
                "type": "integer",
                "default": 10
            }
        },
        "required": ["concept_iris", "posteriors"]
    }
}
```

Add the handler in `call_tool()`:

```rust
"retrieve_guidelines" => handle_retrieve_guidelines(session, arguments).await,
```

### 4. Implement the handler

**File: `src/tools.rs`** (new function)

```rust
fn handle_retrieve_guidelines(
    session: &DealerSession,
    args: &serde_json::Value,
) -> Result<serde_json::Value, String> {
    let store = session.shared.guidelines.as_ref()
        .ok_or("Guidelines not loaded — provide --guideline-index, --guideline-model, --guideline-tokenizer")?;

    let iris: Vec<String> = serde_json::from_value(
        args.get("concept_iris").cloned().unwrap_or_default()
    ).map_err(|e| e.to_string())?;

    let posteriors: Vec<f64> = serde_json::from_value(
        args.get("posteriors").cloned().unwrap_or_default()
    ).map_err(|e| e.to_string())?;

    if iris.len() != posteriors.len() {
        return Err("concept_iris and posteriors must have the same length".into());
    }

    let context = args.get("clinical_context")
        .and_then(|v| v.as_str())
        .unwrap_or("");

    let max_results = args.get("max_results")
        .and_then(|v| v.as_u64())
        .unwrap_or(10) as usize;

    let pairs: Vec<(String, f64)> = iris.into_iter().zip(posteriors).collect();

    let results = store.retrieve_for_differential(&pairs, context, max_results)
        .map_err(|e| e.to_string())?;

    // Serialize — RankedGuideline implements Serialize
    serde_json::to_value(&results).map_err(|e| e.to_string())
}
```

### 5. Update diagnostic instructions

**File: `src/mcp.rs`**

Add step 8.5 to `DIAGNOSTIC_INSTRUCTIONS` (after differential, before expression):

```
8. Call `pubmed_search` for the top finding↔diagnosis pairs.

8.5. If guidelines are available, call `retrieve_guidelines` with the top 5-10
     posterior IRIs and a clinical summary. Use the returned guideline passages
     to inform treatment recommendations. Cite specific sections and
     recommendation classes (e.g., "Per AHA 2022, Class I-A: ...").
     Distinguish published guidelines from institutional protocols ([INSTITUTION] prefix).

9. Present the ranked differential with:
```

### 6. Update `.mcp.json` configuration

**File: `.mcp.json`**

Add guideline args to the server configuration:

```json
{
  "mcpServers": {
    "dealer-mcp": {
      "command": "./target/release/dealer-mcp",
      "args": [
        "--tbox", "../dealer/snomed_umls_tbox.bin",
        "--model", "../dealer/sapbert/onnx/model_quantized.onnx",
        "--tokenizer", "../dealer/sapbert/tokenizer.json",
        "--index", "../dealer/snomed_index/",
        "--labels", "../dealer/concept_labels.tsv",
        "--prevalence", "../dealer/prevalence.tsv",
        "--guideline-index", "../dealer/guideline_index/",
        "--guideline-model", "../dealer/biolord/model_quantized.onnx",
        "--guideline-tokenizer", "../dealer/biolord/tokenizer.json"
      ]
    }
  }
}
```

## Pipeline Position

Guidelines are retrieved in the verification layer, after the differential is computed but before the LLM generates the final expression:

```
Patient Text
  → [Step 1-3] LLM Extraction → Concept Linking → ABox Assertion
  → [Step 4-7] Saturation → LLM Diagnosis → Prevalence → Differential
  → [Step 8]   PubMed evidence URLs
  → [Step 8.5] retrieve_guidelines ← NEW
  → [Step 9]   LLM Expression with guideline context
  → Clinician sees: Differential + Evidence + Guidelines + Next Test
```

This means:
- Guidelines are grounded to actual inferred concepts (post-saturation), not LLM guesses
- Each guideline citation traces to a posterior probability
- Guidelines can contradict the LLM without crashing the pipeline
- Single pass over posteriors, minimal latency impact

## Expected LLM Output Format

With guidelines injected into the expression step, the LLM should produce output like:

```
## Differential Diagnosis
| # | Diagnosis | Posterior | Prior |
|---|-----------|-----------|-------|
| 1 | Heart failure with reduced ejection fraction | 0.92 | 0.018 |
| 2 | Hypertensive heart disease | 0.06 | 0.032 |

## Treatment Recommendations
Per AHA/ACC 2022 (Class I, LOE A), initiate all four pillars of GDMT simultaneously:
1. **ARNI** — switch lisinopril to sacubitril/valsartan (Section 7.3.1)
2. **Beta-blocker** — start carvedilol or bisoprolol (Section 7.3.2)
3. **SGLT2 inhibitor** — start dapagliflozin or empagliflozin (Section 7.3.4)
4. **MRA** — start spironolactone if K+ < 5.0 and eGFR > 30 (Section 7.3.3)

[INSTITUTION] Before initiating SGLT2i: confirm eGFR > 20, check for active UTI.
```

## Graceful Degradation

The guideline store is optional. If `--guideline-index` is not provided:
- `SharedState.guidelines` is `None`
- `retrieve_guidelines` returns an error message ("Guidelines not loaded")
- The diagnostic pipeline works exactly as before
- No other tools are affected

## Testing

1. **Unit test**: Load a test guideline index, call `retrieve_for_differential` with known IRIs, verify chunks returned.
2. **Integration test**: Add `retrieve_guidelines` to the existing MCP integration test flow — after `diagnose`, call `retrieve_guidelines` with the top posterior IRIs.
3. **End-to-end**: Run the full diagnostic workflow on the HFrEF patient scenario from the proposal. Verify that AHA/ACC SGLT2i and ARNI recommendations surface.

## Asset Locations

Built by `dealer build-guidelines` on the w2245 machine:

| Asset | Path | Size |
|-------|------|------|
| Guideline index | `guideline_index/` | ~5 MB |
| BioLORD model | `biolord/model_quantized.onnx` | 105 MB |
| BioLORD tokenizer | `biolord/tokenizer.json` | 695 KB |
| Guideline markdown | `guidelines/aha_hf_2022.md` | ~30 KB |

The guideline index directory (`manifest.json` + `vectors/`) is portable — build once, deploy anywhere. The BioLORD model is loaded at runtime for semantic search queries.
