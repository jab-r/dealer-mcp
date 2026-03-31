use std::collections::HashMap;

use dealer_bayes::{BayesConfig, BayesDiagnostics, DefaultCptStrategy, EvidenceSet, TaxonomyBayesBuilder};
use dealer_core::degree::Degree;
use dealer_core::{ConceptId, IndividualId, NormalizedAxiom, RoleId, TNorm};
use dealer_reasoner::snapshot::ReasonerSnapshot;
use dealer_reasoner::Reasoner;
use rustc_hash::FxHashMap;
use tracing::info;

/// Long-lived DEALER state held across the MCP session.
pub struct DealerState {
    pub reasoner: Reasoner<Box<dyn TNorm>>,
    pub concept_map: FxHashMap<String, ConceptId>,
    pub role_map: FxHashMap<String, RoleId>,
    pub reverse_concept_map: HashMap<ConceptId, String>,
    pub individual_iri_map: HashMap<String, IndividualId>,
    pub next_individual_id: u32,
    pub linker: Option<dealer_embed::ConceptLinker>,
    pub diagnostics: Option<BayesDiagnostics>,
    pub evidence: Option<EvidenceSet>,
    /// Checkpoint for ABox reset.
    checkpoint_reasoner: Reasoner<Box<dyn TNorm>>,
    checkpoint_individual_iri_map: HashMap<String, IndividualId>,
    checkpoint_next_individual_id: u32,
}

impl DealerState {
    pub fn load(
        tbox_path: &str,
        model_path: Option<&str>,
        tokenizer_path: Option<&str>,
        index_path: Option<&str>,
        dimension: usize,
        threshold: f32,
        bayes_config_path: Option<&str>,
        cpt_strategy: u8,
    ) -> Result<Self, String> {
        // ── Load TBox snapshot ─────────────────────────────────────────
        let snapshot = ReasonerSnapshot::load(tbox_path)?;
        let num_named = snapshot.num_named();
        let num_roles = snapshot.num_roles();
        let (reasoner, concept_map, role_map) = snapshot.into_parts();

        info!(
            "TBox loaded: {} named concepts, {} roles",
            num_named, num_roles
        );

        let reverse_concept_map: HashMap<ConceptId, String> = concept_map
            .iter()
            .map(|(iri, &id)| (id, iri.clone()))
            .collect();

        // ── Concept linker (optional) ──────────────────────────────────
        let linker = match (model_path, tokenizer_path, index_path) {
            (Some(model), Some(tok), Some(idx)) => {
                info!("loading concept linker");
                let l = dealer_embed::ConceptLinker::from_files(model, tok, idx, dimension)
                    .map_err(|e| format!("concept linker: {e}"))?;
                Some(l.with_threshold(threshold))
            }
            _ => {
                info!("concept linker disabled (missing model/tokenizer/index paths)");
                None
            }
        };

        // ── Bayesian diagnostics ───────────────────────────────────────
        let diagnostics = build_diagnostics(
            &reasoner,
            &concept_map,
            &reverse_concept_map,
            bayes_config_path,
            cpt_strategy,
        )?;

        let checkpoint_reasoner = reasoner.clone();

        Ok(Self {
            reasoner,
            concept_map,
            role_map,
            reverse_concept_map,
            individual_iri_map: HashMap::new(),
            next_individual_id: 0,
            linker,
            diagnostics: Some(diagnostics),
            evidence: None,
            checkpoint_reasoner,
            checkpoint_individual_iri_map: HashMap::new(),
            checkpoint_next_individual_id: 0,
        })
    }

    /// Get or create an individual, returning its ID.
    pub fn get_or_create_individual(&mut self, iri: &str) -> IndividualId {
        if let Some(&id) = self.individual_iri_map.get(iri) {
            return id;
        }
        let id = IndividualId(self.next_individual_id);
        self.next_individual_id += 1;
        self.individual_iri_map.insert(iri.to_string(), id);
        id
    }

    /// Add a class assertion and re-saturate.
    pub fn add_class_assertion(
        &mut self,
        concept_iri: &str,
        individual_iri: &str,
        degree: f64,
    ) -> Result<(), String> {
        let concept_id = *self
            .concept_map
            .get(concept_iri)
            .ok_or_else(|| format!("concept not in TBox: {concept_iri}"))?;
        let ind_id = self.get_or_create_individual(individual_iri);

        self.reasoner
            .add_abox_axioms(vec![NormalizedAxiom::NominalLeft {
                individual: ind_id,
                rhs: concept_id,
                degree: Degree::new(degree),
            }]);
        Ok(())
    }

    /// Add a property assertion and re-saturate.
    pub fn add_property_assertion(
        &mut self,
        property_iri: &str,
        source_iri: &str,
        target_iri: &str,
        degree: f64,
    ) -> Result<(), String> {
        let role_id = *self
            .role_map
            .get(property_iri)
            .ok_or_else(|| format!("role not in TBox: {property_iri}"))?;
        let src_id = self.get_or_create_individual(source_iri);
        let tgt_id = self.get_or_create_individual(target_iri);

        let fresh_src = self.reasoner.alloc_concept_id();
        let fresh_tgt = self.reasoner.alloc_concept_id();
        let deg = Degree::new(degree);

        self.reasoner.add_abox_axioms(vec![
            NormalizedAxiom::NominalLeft {
                individual: src_id,
                rhs: fresh_src,
                degree: Degree::ONE,
            },
            NormalizedAxiom::NominalLeft {
                individual: tgt_id,
                rhs: fresh_tgt,
                degree: Degree::ONE,
            },
            NormalizedAxiom::NominalRight {
                lhs: fresh_tgt,
                individual: tgt_id,
                degree: Degree::ONE,
            },
            NormalizedAxiom::ExistentialRight {
                lhs: fresh_src,
                role: role_id,
                filler: fresh_tgt,
                degree: deg,
            },
        ]);
        Ok(())
    }

    /// Get inferred labels for an individual.
    pub fn individual_labels(&self, individual_iri: &str) -> Option<Vec<(String, f64)>> {
        let ind_id = self.individual_iri_map.get(individual_iri)?;
        let labels = self.reasoner.individual_labels(*ind_id)?;
        Some(
            labels
                .into_iter()
                .filter_map(|(cid, deg)| {
                    self.reverse_concept_map
                        .get(&cid)
                        .map(|iri| (iri.clone(), deg.0))
                })
                .collect(),
        )
    }

    /// Build an evidence set from an individual's labels.
    pub fn evidence_from_individual(&mut self, individual_iri: &str) -> Result<(), String> {
        let ind_id = *self
            .individual_iri_map
            .get(individual_iri)
            .ok_or("individual not found")?;
        let labels = self
            .reasoner
            .individual_labels(ind_id)
            .ok_or("no labels for individual")?;
        self.evidence = Some(EvidenceSet::from_labels(&labels));
        Ok(())
    }

    /// Add positive evidence.
    pub fn evidence_add_positive(&mut self, concept_iri: &str, degree: f64) -> Result<(), String> {
        let concept_id = *self
            .concept_map
            .get(concept_iri)
            .ok_or_else(|| format!("concept not in TBox: {concept_iri}"))?;
        let ev = self.evidence.get_or_insert_with(EvidenceSet::empty);
        ev.positive.insert(concept_id, Degree::new(degree));
        Ok(())
    }

    /// Rule out a concept.
    pub fn evidence_rule_out(&mut self, concept_iri: &str) -> Result<(), String> {
        let concept_id = *self
            .concept_map
            .get(concept_iri)
            .ok_or_else(|| format!("concept not in TBox: {concept_iri}"))?;
        let ev = self.evidence.get_or_insert_with(EvidenceSet::empty);
        ev.rule_out(concept_id);
        Ok(())
    }

    /// Reset ABox to TBox-only state.
    pub fn reset_patient(&mut self) {
        self.reasoner = self.checkpoint_reasoner.clone();
        self.individual_iri_map = self.checkpoint_individual_iri_map.clone();
        self.next_individual_id = self.checkpoint_next_individual_id;
        self.evidence = None;
    }

    /// Resolve a ConceptId to its IRI.
    pub fn resolve_iri(&self, id: ConceptId) -> Option<&str> {
        self.reverse_concept_map.get(&id).map(|s| s.as_str())
    }
}

// ────────────────────────────────────────────────────────────────────────────

fn build_diagnostics(
    reasoner: &Reasoner<Box<dyn TNorm>>,
    concept_map: &FxHashMap<String, ConceptId>,
    reverse_concept_map: &HashMap<ConceptId, String>,
    config_path: Option<&str>,
    cpt_strategy: u8,
) -> Result<BayesDiagnostics, String> {
    let config = match config_path {
        Some(path) => BayesConfig::load(std::path::Path::new(path))
            .map_err(|e| format!("bayes config: {e}"))?,
        None => BayesConfig::empty(),
    };

    let strategy = match cpt_strategy {
        1 => DefaultCptStrategy::DegreeAsConditional,
        2 => DefaultCptStrategy::Uniform,
        _ => DefaultCptStrategy::NoisyOrFromDegrees,
    };

    // Extract taxonomy from reasoner.
    let mut subsumer_map: FxHashMap<ConceptId, FxHashMap<ConceptId, Degree>> =
        FxHashMap::default();
    for (concept, ctx) in reasoner.iter_contexts() {
        subsumer_map.insert(concept, ctx.labels.to_fuzzy_map());
    }
    let taxonomy = dealer_taxonomy::extract_taxonomy(
        &subsumer_map,
        reasoner.named_concepts(),
        Degree::ONE,
    );

    let resolve_iri = |id: ConceptId| -> String {
        reverse_concept_map
            .get(&id)
            .cloned()
            .unwrap_or_else(|| format!("concept_{}", id.0))
    };
    let degrees = |sub: ConceptId, sup: ConceptId| -> Degree {
        reasoner.subsumption_degree(sub, sup)
    };

    let builder = TaxonomyBayesBuilder::new(strategy);
    let (net, _cycles) = builder
        .build(&taxonomy, concept_map, &resolve_iri, &degrees, &config)
        .map_err(|e| format!("bayes build: {e}"))?;

    let bridge = TaxonomyBayesBuilder::build_bridge(&config);
    Ok(BayesDiagnostics::new(net, bridge))
}
