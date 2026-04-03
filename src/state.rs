use std::collections::HashMap;

use dealer_bayes::{BayesConfig, BayesDiagnostics, BayesNetSnapshot, TaxonomyBayesBuilder};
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
    pub reverse_role_map: HashMap<RoleId, String>,
    pub individual_iri_map: HashMap<String, IndividualId>,
    pub next_individual_id: u32,
    pub linker: Option<dealer_embed::ConceptLinker>,
    /// IRI → human-readable label from concept_labels.tsv.
    pub label_map: HashMap<String, String>,
    /// Bayesian diagnostic engine (loaded from snapshot).
    pub bayes: Option<BayesDiagnostics>,
    /// Disease prevalence per 100K population, keyed by IRI.
    pub prevalence_map: HashMap<String, f64>,
    /// Path to TBox snapshot for full reset.
    tbox_path: String,
}

impl DealerState {
    pub fn load(
        tbox_path: &str,
        model_path: Option<&str>,
        tokenizer_path: Option<&str>,
        index_path: Option<&str>,
        dimension: usize,
        threshold: f32,
        labels_path: Option<&str>,
        prevalence_path: Option<&str>,
        bayes_path: Option<&str>,
        bayes_config_path: Option<&str>,
    ) -> Result<Self, String> {
        use std::time::Instant;

        // ── Load TBox snapshot ─────────────────────────────────────────
        let t = Instant::now();
        let snapshot = ReasonerSnapshot::load(tbox_path)?;
        let num_named = snapshot.num_named();
        let num_roles = snapshot.num_roles();
        let (reasoner, concept_map, role_map) = snapshot.into_parts();

        info!(
            "TBox loaded in {:?}: {} named concepts, {} roles",
            t.elapsed(), num_named, num_roles
        );

        let reverse_concept_map: HashMap<ConceptId, String> = concept_map
            .iter()
            .map(|(iri, &id)| (id, iri.clone()))
            .collect();

        let reverse_role_map: HashMap<RoleId, String> = role_map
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

        // ── Concept labels (optional) ─────────────────────────────────
        let label_map = match labels_path {
            Some(path) => {
                info!("loading concept labels: {}", path);
                let text = std::fs::read_to_string(path)
                    .map_err(|e| format!("labels file: {e}"))?;
                let map: HashMap<String, String> = text
                    .lines()
                    .filter_map(|line| {
                        let (iri, label) = line.split_once('\t')?;
                        Some((iri.to_string(), label.to_string()))
                    })
                    .collect();
                info!("loaded {} concept labels", map.len());
                map
            }
            None => {
                info!("no labels file — IRIs will be returned without names");
                HashMap::new()
            }
        };

        // ── Prevalence data (optional) ────────────────────────────────
        let prevalence_map = match prevalence_path {
            Some(path) => {
                info!("loading prevalence data: {}", path);
                let text = std::fs::read_to_string(path)
                    .map_err(|e| format!("prevalence file: {e}"))?;
                let map: HashMap<String, f64> = text
                    .lines()
                    .filter_map(|line| {
                        let parts: Vec<&str> = line.split('\t').collect();
                        if parts.len() < 2 { return None; }
                        let iri = parts[0].to_string();
                        let per_100k: f64 = parts[1].parse().ok()?;
                        Some((iri, per_100k))
                    })
                    .collect();
                info!("loaded {} prevalence entries", map.len());
                map
            }
            None => {
                info!("no prevalence file — lookup_prevalence tool disabled");
                HashMap::new()
            }
        };

        // ── Bayes network (optional) ─────────────────────────────────
        let bayes = match bayes_path {
            Some(path) => {
                info!("loading Bayes network snapshot: {}", path);
                let snap = BayesNetSnapshot::load(path)?;
                info!("Bayes network: {} nodes", snap.node_count());
                let net = snap.into_net().map_err(|e| format!("bayes net: {e}"))?;

                let config = match bayes_config_path {
                    Some(cp) => BayesConfig::load(std::path::Path::new(cp))
                        .map_err(|e| format!("bayes config: {e}"))?,
                    None => BayesConfig::empty(),
                };
                let bridge = TaxonomyBayesBuilder::build_bridge(&config);
                let diag = BayesDiagnostics::new(net, bridge);
                info!("Bayes diagnostics engine ready");
                Some(diag)
            }
            None => {
                info!("no Bayes snapshot — bayes_diagnose tool disabled");
                None
            }
        };

        Ok(Self {
            reasoner,
            concept_map,
            role_map,
            reverse_concept_map,
            reverse_role_map,
            individual_iri_map: HashMap::new(),
            next_individual_id: 0,
            linker,
            label_map,
            prevalence_map,
            bayes,
            tbox_path: tbox_path.to_string(),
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

    /// Assert a SNOMED role on a patient, wrapped in a role group.
    ///
    /// Produces: `{patient} ⊑ ∃roleGroup.(∃role.Concept)` which matches
    /// SNOMED's EquivalentClasses definitions and triggers EL++ classification.
    pub fn add_concept_role(
        &mut self,
        patient_iri: &str,
        role_iri: &str,
        concept_iri: &str,
        degree: f64,
    ) -> Result<(), String> {
        let role_group_id = *self
            .role_map
            .get("http://snomed.info/id/609096000")
            .ok_or("role group (609096000) not in TBox")?;
        let role_id = *self
            .role_map
            .get(role_iri)
            .ok_or_else(|| format!("role not in TBox: {role_iri}"))?;
        let concept_id = *self
            .concept_map
            .get(concept_iri)
            .ok_or_else(|| format!("concept not in TBox: {concept_iri}"))?;
        let ind_id = self.get_or_create_individual(patient_iri);

        let fresh_a = self.reasoner.alloc_concept_id();
        let fresh_rg = self.reasoner.alloc_concept_id();
        let deg = Degree::new(degree);

        self.reasoner.add_abox_axioms(vec![
            NormalizedAxiom::NominalLeft {
                individual: ind_id,
                rhs: fresh_a,
                degree: Degree::ONE,
            },
            NormalizedAxiom::ExistentialRight {
                lhs: fresh_a,
                role: role_group_id,
                filler: fresh_rg,
                degree: deg,
            },
            NormalizedAxiom::ExistentialRight {
                lhs: fresh_rg,
                role: role_id,
                filler: concept_id,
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

    /// Reset to TBox-only state by reloading from snapshot file.
    /// This discards all ABox assertions and individuals.
    pub fn reset_patient(&mut self) -> Result<(), String> {
        info!("reloading TBox snapshot for reset: {}", self.tbox_path);
        let snapshot = ReasonerSnapshot::load(&self.tbox_path)?;
        let (reasoner, concept_map, role_map) = snapshot.into_parts();
        self.reasoner = reasoner;
        self.concept_map = concept_map;
        self.role_map = role_map;
        self.reverse_concept_map = self.concept_map
            .iter()
            .map(|(iri, &id)| (id, iri.clone()))
            .collect();
        self.reverse_role_map = self.role_map
            .iter()
            .map(|(iri, &id)| (id, iri.clone()))
            .collect();
        self.individual_iri_map.clear();
        self.next_individual_id = 0;
        info!("reset complete");
        Ok(())
    }

    /// Resolve a ConceptId to its IRI.
    pub fn resolve_iri(&self, id: ConceptId) -> Option<&str> {
        self.reverse_concept_map.get(&id).map(|s| s.as_str())
    }

    /// Look up a human-readable label for an IRI.
    pub fn label_for(&self, iri: &str) -> Option<&str> {
        self.label_map.get(iri).map(|s| s.as_str())
    }
}

