# DEALER macOS App — Swift Integration Plan

## Context

DEALER is a fuzzy EL++ clinical reasoning engine written in Rust. It currently runs as an MCP server for Claude Code. We want to build a native macOS Swift app that provides a structured patient encounter workflow with a conversational Apple Intelligence interface. The Rust engine already has a `dealer-ffi` crate that exports a C ABI (staticlib + cdylib) with cbindgen-generated headers — purpose-built for native integration.

## Architecture

```
┌─────────────────────────────────────────────────┐
│  Swift macOS App                                │
│                                                 │
│  ┌──────────────┐    ┌───────────────────────┐  │
│  │ SwiftUI      │    │ Apple Intelligence    │  │
│  │ Encounter UI │◄──►│ (Foundation Models)   │  │
│  │              │    │ - Chat interface       │  │
│  │ - Findings   │    │ - Term extraction      │  │
│  │ - Roles/Sites│    │ - Result explanation   │  │
│  │ - Diff Dx    │    │ - Follow-up questions  │  │
│  │ - Patients   │    └───────────┬───────────┘  │
│  └──────┬───────┘                │              │
│         │                        │              │
│  ┌──────▼────────────────────────▼───────────┐  │
│  │  DealerBridge (Swift ↔ C FFI wrapper)     │  │
│  └──────┬────────────────────────────────────┘  │
│         │                                       │
│  ┌──────▼────────────────────────────────────┐  │
│  │  dealer-ffi.a (Rust staticlib)            │  │
│  │  + snomed_umls_tbox.bin (1.2 GB)          │  │
│  │  + sapbert model + tokenizer + index      │  │
│  │  + concept_labels.tsv                     │  │
│  └───────────────────────────────────────────┘  │
└─────────────────────────────────────────────────┘
```

## Key Files

### Rust FFI (already exists)
- `dealer/crates/dealer-ffi/src/dealer_api.rs` — reasoner + embedding FFI
- `dealer/crates/dealer-ffi/src/bayes_api.rs` — Bayesian diagnosis FFI
- `dealer/crates/dealer-ffi/include/dealer_kuzu.h` — generated C header
- `dealer/crates/dealer-ffi/Cargo.toml` — build with `features = ["embed"]`

### Data files (ship in app bundle)
- `snomed_umls_tbox.bin` (1.2 GB) — pre-classified SNOMED+UMLS TBox
- `sapbert/onnx/model_quantized.onnx` (105 MB) — SapBERT embedding model
- `sapbert/tokenizer.json` (689 KB) — HuggingFace tokenizer
- `snomed_index/` (1.2 GB) — Qdrant vector index
- `concept_labels.tsv` (99 MB) — IRI → human-readable label mapping

## FFI API Surface

### Always available

| Function | Purpose |
|----------|---------|
| `dealer_reasoner_create_from_snapshot(path)` | Load pre-classified TBox |
| `dealer_reasoner_add_class_assertion(r, concept_iri, individual_iri, degree)` | Assert a finding (incremental, ~50x faster than full classify) |
| `dealer_reasoner_add_property_assertion(r, property_iri, src, tgt, degree)` | Assert a role relationship |
| `dealer_reasoner_individual_labels(r, individual_iri)` | Get inferred IS-A parents |
| `dealer_reasoner_individual_labels_above(r, individual_iri, threshold)` | Get labels above degree threshold |
| `dealer_reasoner_individual_role_targets(r, individual_iri, role_iri)` | Get role targets for an individual |
| `dealer_reasoner_concept_individuals(r, concept_iri)` | Reverse query: which individuals are under a concept |
| `dealer_reasoner_subsumption_degree(r, sub_iri, sup_iri)` | Query subsumption degree between concepts |
| `dealer_reasoner_reset_abox(r)` | Clear ABox, keep TBox (new encounter) |
| `dealer_reasoner_destroy(r)` | Free reasoner |

### Requires `embed` feature (`-DDEALER_EMBED`)

| Function | Purpose |
|----------|---------|
| `dealer_concept_linker_create(model, tokenizer, index, dim)` | Load SapBERT + vector index |
| `dealer_concept_linker_set_threshold(cl, threshold)` | Set similarity threshold (default 0.85) |
| `dealer_concept_link(cl, term)` | Map free text → SNOMED IRI (NULL if no match) |
| `dealer_concept_link_iri(link)` / `_similarity(link)` | Access linked result |
| `dealer_concept_linker_embed(cl, text, out, dim)` | Raw embedding vector |
| `dealer_concept_linker_destroy(cl)` | Free linker |

### Bayesian diagnosis

| Function | Purpose |
|----------|---------|
| `dealer_bayes_build(r, config_path, cpt_strategy)` | Build Bayes network from reasoner |
| `dealer_evidence_create_empty(r)` | Create empty evidence set |
| `dealer_evidence_add_positive(ev, concept_iri, degree)` | Add finding to evidence |
| `dealer_evidence_rule_out(ev, concept_iri)` | Rule out a condition |
| `dealer_bayes_differential_voi(net, ev)` | Differential with value-of-information |
| `dealer_differential_posterior_count/iri/prob(r, idx)` | Access ranked diagnoses |
| `dealer_differential_voi_count/iri/value(r, idx)` | Access next-best-question suggestions |
| `dealer_differential_entropy(r)` | Current diagnostic entropy |

### Memory management

All opaque types (`DealerReasoner`, `DealerLabelArray`, `DealerConceptLinker`, etc.) must be freed with their corresponding `*_destroy()` function. Returned `const char*` pointers are valid only while the parent struct lives.

## Implementation Steps

### 1. Build dealer-ffi as a universal static library

```bash
# Build for both architectures
cargo build --release -p dealer-ffi --features embed \
  --target aarch64-apple-darwin
cargo build --release -p dealer-ffi --features embed \
  --target x86_64-apple-darwin

# Create universal binary
lipo -create \
  target/aarch64-apple-darwin/release/libdealer_ffi.a \
  target/x86_64-apple-darwin/release/libdealer_ffi.a \
  -output libdealer_ffi_universal.a
```

The cbindgen header is auto-generated at build time. Compile with `-DDEALER_EMBED` to include concept linking APIs.

### 2. Create Xcode project

- New macOS App → SwiftUI → App Lifecycle
- Add `libdealer_ffi_universal.a` to linked frameworks
- Create a bridging header that imports `dealer_kuzu.h`
- Add data files to app bundle as resources (or download on first launch given ~2.6 GB size)

### 3. Swift FFI wrapper — `DealerBridge.swift`

Wrap the C FFI in a safe Swift class:

```swift
class DealerEngine {
    // Lifecycle
    init(snapshotPath: String)                    // dealer_reasoner_create_from_snapshot
    func reset()                                   // dealer_reasoner_reset_abox

    // Concept linking (requires embed feature)
    func linkTerm(_ text: String) -> ConceptLink?  // dealer_concept_link
    
    // Findings
    func addFinding(iri: String, patientId: String, degree: Double) -> Bool
                                                   // dealer_reasoner_add_class_assertion
    func addRole(propertyIri: String, source: String, target: String, degree: Double) -> Bool
                                                   // dealer_reasoner_add_property_assertion
    
    // Results
    func getLabels(patientId: String, threshold: Double) -> [(iri: String, degree: Double)]
                                                   // dealer_reasoner_individual_labels_above
    func getRoleTargets(patientId: String, roleIri: String) -> [(iri: String, degree: Double)]
                                                   // dealer_reasoner_individual_role_targets
    
    // Bayesian diagnosis
    func buildBayesNet(configPath: String) -> BayesNet
                                                   // dealer_bayes_build
    func differential(evidence: EvidenceSet) -> DifferentialResult
                                                   // dealer_bayes_differential_voi
}
```

Memory management: each `*_destroy()` call maps to a Swift `deinit` or explicit cleanup.

### 4. Apple Intelligence integration

Use the Foundation Models framework (macOS 26+):

**Term extraction** — prompt the on-device model to parse clinical text into structured findings:
```swift
let session = LanguageModelSession()
let response = try await session.respond(to: clinicalText, generating: ClinicalFindings.self)
// Pass extracted terms through DealerEngine.linkTerm()
```

**Conversational UI** — chat-style interface where Foundation Models:
- Ask follow-up questions based on current findings
- Explain differential diagnosis results in plain language
- Suggest next findings to add (guided by Bayes VOI — value of information)

**Result explanation** — pass DEALER's differential results to Foundation Models to generate natural-language clinical reasoning summaries.

### 5. SwiftUI encounter workflow

**Views:**
- `PatientListView` — manage multiple encounters
- `EncounterView` — main workspace with tabs/sections:
  - **Chat** — conversational Apple Intelligence interface
  - **Findings** — structured list of asserted findings with degrees
  - **Roles** — finding sites, causative agents, laterality
  - **Differential** — ranked diagnosis list from Bayes with confidence bars
  - **Classification** — inferred SNOMED hierarchy (IS-A labels)

**Data flow:**
1. User types free text in chat → Apple Intelligence extracts terms
2. Terms → `DealerEngine.linkTerm()` → SNOMED IRIs
3. IRIs presented for confirmation → `addFinding()` → reasoner re-saturates
4. Results auto-update: `getLabels()` + `differential()` refresh views
5. Apple Intelligence explains results + suggests VOI-guided next questions

### 6. Data file strategy

At ~2.6 GB, bundling data files in the app is possible but large. Options:
- **Bundle in app** — simplest, fully offline, but large download
- **Download on first launch** — app is small, downloads from `storage.loxation.com` on first run, caches in Application Support
- **Hybrid** — bundle the binary + labels (137 MB), download TBox + model + index on first launch

## Verification

1. Build `libdealer_ffi.a` with embed feature, verify the header exports concept linking functions
2. Create minimal Swift test: load snapshot → link a term → add finding → get labels
3. Verify Apple Intelligence Foundation Models availability on target macOS version
4. Test full encounter flow: reset → chat input → term extraction → linking → findings → differential
5. Memory profile: TBox snapshot loads ~1.2 GB resident, ensure acceptable for desktop
