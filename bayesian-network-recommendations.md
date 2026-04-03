# Bayesian Network Integration Recommendations

## The Problem with IDF Scoring

The current `DiagnosticIndex` uses IDF-weighted structural attribute matching with `sqrt(prevalence)` as a heuristic multiplier. This approach has fundamental limitations:

**IDF is an information-retrieval metric, not a diagnostic one.** It answers "how discriminating is this attribute?" but not "how likely is this disease given these findings?" The difference matters:

- A finding shared by 2 diseases gets high IDF but tells you nothing about *which* of those 2 it is. IDF treats all diseases in a bucket as equally likely.
- A finding shared by 1000 diseases gets low IDF, but if the patient has 5 such findings and only one disease matches all 5, the combined evidence is strong. IDF underweights this because each individual finding scores low.
- `sqrt(prevalence)` as a multiplier has no probabilistic interpretation. It was chosen for "reasonable separation" but the scaling is arbitrary — why sqrt and not log? Why multiply rather than use as a prior?

**No explaining-away.** If finding F is explained by disease D1, observing F should *reduce* the posterior for D2 (which also causes F). The current system can't do this — it scores D1 and D2 independently.

**No value of information.** The system can't answer "which test should I order next?" because it has no model of how each unobserved finding would change the differential.

## What dealer-bayes Provides

The `dealer-bayes` crate (in the sibling `dealer` repo) implements exact Bayesian inference via variable elimination:

- **Structured BN from taxonomy**: `TaxonomyBayesBuilder` converts the SNOMED taxonomy into a Bayesian network where diseases are diagnostic (root) nodes, symptoms are observable (leaf) nodes, and the DAG edges come from the subsumption hierarchy. CPT weights derive from subsumption degrees.
- **Noisy-OR CPTs**: Symptoms with multiple disease parents use Noisy-OR, which naturally handles the "multiple causes" pattern without exponential table sizes.
- **Prevalence as proper priors**: Disease priors are `P(D)` not `sqrt(something)`. Bayes' theorem does the rest.
- **Explaining-away**: Falls out automatically from the joint probability model.
- **Value of information**: `differential_with_voi()` computes expected entropy reduction for each unobserved test.
- **Soft evidence via likelihood ratios**: Fuzzy degrees convert to likelihood ratios through a configurable bridge (`LinearLR` or `CalibratedLR`), then feed into VE as soft evidence. This is the principled version of what the `degree * weight` heuristic approximates.

### Active Subgraph Optimization (just landed)

Full VE on a 94K-node SNOMED BN would be O(N^2) in partition work. The new active-subgraph optimization (`VariableEliminator::for_subgraph()`) computes the d-separation boundary from evidence and runs VE only on the ~1K connected nodes. This makes SNOMED-scale Bayesian inference practical:

- `BayesNet::active_subgraph()` identifies nodes connected to evidence via BFS
- `min_fill_ordering` runs on the subgraph only (~1K nodes, not 94K)
- Disconnected diagnostics return their prevalence prior directly
- VOI computation filters to active-subgraph observables only

## Recommended Integration Path

### Phase 1: Add dealer-bayes dependency, build BN at startup

Add to `Cargo.toml`:
```toml
dealer-bayes = { path = "../dealer/crates/dealer-bayes" }
```

At startup, after loading the TBox snapshot and reasoner:

1. Extract the taxonomy (you already have the reasoner)
2. Build a `BayesConfig` with prevalence priors loaded from `prevalence.tsv` (map each IRI's `prevalence_per_100k / 100_000` to get P(D))
3. Call `TaxonomyBayesBuilder::build()` with `NoisyOrFromDegrees` strategy
4. Or: pre-build a `BayesNetSnapshot` during `dealer build-assets` and load the `.bin` file at startup (faster, portable)
5. Construct `BayesDiagnostics::new(net, bridge)`

Store the `BayesDiagnostics` in `DealerState` alongside the existing `DiagnosticIndex`.

### Phase 2: Add a `diagnose_bayes` tool

Don't replace `diagnose` yet. Add a parallel tool that:

1. Takes the same input (findings as IRIs + degrees)
2. Resolves IRIs to ConceptIds (same as today)
3. Builds an `EvidenceSet::from_labels()` from the resolved findings
4. Calls `diagnostics.differential(&evidence)` — returns ranked posteriors
5. Returns results in the same JSON shape but with `posterior` instead of `score`

This lets you compare Bayes vs IDF side-by-side on real queries.

### Phase 3: Add VOI support

Once `diagnose_bayes` works, expose `differential_with_voi()`:

```json
{
  "diagnoses": [...],
  "next_tests": [
    {
      "iri": "http://snomed.info/id/...",
      "label": "Serum glucose measurement",
      "information_gain": 0.42
    }
  ],
  "diagnostic_entropy": 2.31
}
```

This is something the IDF approach fundamentally cannot provide.

### Phase 4: Evaluate and replace

Compare Bayes vs IDF on a set of clinical vignettes. If Bayes performs comparably or better on ranking (it should — it has a proper probabilistic foundation), retire the IDF path. The `DiagnosticIndex` with its four-phase matching, IC filtering, specificity penalties, and clamped IDF weights is ~800 lines of hand-tuned heuristics doing what Bayes' theorem does in ~50 lines of math.

## What to Keep from the Current Approach

Not everything should be discarded:

- **The four-phase structural matching is valuable for *evidence construction*, not scoring.** The phases identify *which* findings connect to *which* diseases and through *which* roles. This is the evidence trail. The BN then scores it properly. Consider using the structural matching to populate the `EvidenceSet` with richer evidence rather than just raw finding labels.

- **The inverted index is useful for candidate generation.** With 94K diseases, you could use the inverted index as a fast pre-filter to identify candidate diseases, then run Bayes only on those. But with active-subgraph VE, this isn't necessary — the subgraph pruning already handles it.

- **Prevalence data stays.** It feeds directly into `BayesConfig` as proper Bayesian priors instead of heuristic `sqrt()` weights.

- **The `link_terms` embedding pipeline stays.** It maps free text to SNOMED IRIs, which is orthogonal to how those IRIs get scored.

## What IDF Gets Wrong That Bayes Gets Right

| Scenario | IDF behavior | Bayes behavior |
|----------|-------------|----------------|
| Rare finding matches 2 diseases | High IDF, both score equally | Prior-weighted: common disease scores higher unless other evidence disambiguates |
| 5 common findings all match one disease | Each gets low IDF, total score modest | Combined LR is product of individual LRs — strong cumulative evidence |
| Finding F explained by confirmed D1 | D2 still scores for F | Explaining-away: P(D2\|F, D1=true) drops |
| Which test to order next? | No mechanism | VOI: expected entropy reduction per unobserved observable |
| Patient has finding + explicitly ruled out another | Ruled-out finding ignored | Negative evidence (LR < 1) actively reduces posterior for diseases that predict it |

## Build Asset Integration

The most efficient deployment is to pre-build the BN snapshot:

```bash
# In dealer repo, extend build-assets to also produce bayes snapshot:
dealer build-assets \
    --input ontology.owl \
    --tbox-output snomed_umls_tbox.bin \
    --bayes-output snomed_bayes.bin \    # NEW
    --prevalence prevalence.tsv \
    --labels concept_labels.tsv \
    ...
```

Then in dealer-mcp startup:
```rust
let bayes_snapshot = BayesNetSnapshot::load(bayes_path)?;
let net = bayes_snapshot.into_net()?;
let bridge = TaxonomyBayesBuilder::build_bridge(&config);
let diagnostics = BayesDiagnostics::new(net, bridge);
```

This avoids rebuilding the BN from taxonomy on every MCP server restart. The snapshot is zstd-compressed, portable across platforms, and loads in milliseconds.
