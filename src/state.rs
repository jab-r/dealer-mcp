use std::collections::HashMap;

use dealer_bayes::{BayesConfig, BayesDiagnostics, BayesNetSnapshot, EvidenceSet, TaxonomyBayesBuilder};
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
    pub diagnostics: Option<BayesDiagnostics>,
    pub evidence: Option<EvidenceSet>,
    /// IRI → human-readable label from concept_labels.tsv.
    pub label_map: HashMap<String, String>,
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
        bayes_snapshot_path: Option<&str>,
        bayes_config_path: Option<&str>,
        labels_path: Option<&str>,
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

        // ── Bayes network: load snapshot or build flat uniform fallback ──
        let net = if let Some(snap_path) = bayes_snapshot_path {
            info!("loading pre-built Bayes network: {}", snap_path);
            let snap = BayesNetSnapshot::load(snap_path)?;
            let net = snap
                .into_net()
                .map_err(|e| format!("bayes net: {e}"))?;
            info!("Bayes network loaded: {} nodes", net.node_count());
            net
        } else {
            info!("no Bayes snapshot — using flat uniform fallback");
            let named: Vec<_> = concept_map.values().copied().collect();
            dealer_bayes::BayesNet::flat_uniform(&named, 0.5)
                .map_err(|e| format!("flat uniform bayes: {e}"))?
        };

        let config = match bayes_config_path {
            Some(path) => BayesConfig::load(std::path::Path::new(path))
                .map_err(|e| format!("bayes config: {e}"))?,
            None => BayesConfig::empty(),
        };
        let bridge = TaxonomyBayesBuilder::build_bridge(&config);
        let diagnostics = BayesDiagnostics::new(net, bridge);
        Ok(Self {
            reasoner,
            concept_map,
            role_map,
            reverse_concept_map,
            reverse_role_map,
            individual_iri_map: HashMap::new(),
            next_individual_id: 0,
            linker,
            diagnostics: Some(diagnostics),
            evidence: None,
            label_map,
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
        self.evidence = None;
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

    /// SNOMED structural differential diagnosis.
    ///
    /// For each finding F, finds descendants of F in the classified taxonomy.
    /// Descendants include specific disease variants like "Sciatica due to disc herniation".
    /// Extracts "Due to" (42752001) and "Causative agent" (246075003) role targets
    /// from those descendants — these are the causes/diagnoses.
    ///
    /// Scores causes by: (1) how many findings link to them, (2) sum of finding degrees.
    pub fn differential(
        &self,
        findings: &[(String, f64)],
    ) -> Vec<DifferentialEntry> {
        // Resolve "Due to" and "Causative agent" role IDs
        let causal_roles: Vec<(RoleId, &str)> = [
            ("http://snomed.info/id/42752001", "due_to"),
            ("http://snomed.info/id/246075003", "causative_agent"),
            ("http://snomed.info/id/255234002", "after"),
        ]
        .iter()
        .filter_map(|(iri, name)| {
            self.role_map.get(*iri).map(|&rid| (rid, *name))
        })
        .collect();

        if causal_roles.is_empty() {
            return Vec::new();
        }

        // cause ConceptId -> accumulated evidence
        let mut cause_evidence: HashMap<ConceptId, DifferentialAccum> = HashMap::new();
        // Also collect the descendant diseases themselves (the "due to" concepts)
        let mut descendant_diseases: HashMap<ConceptId, Vec<(String, String)>> = HashMap::new();

        for (finding_iri, finding_degree) in findings {
            let concept_id = match self.concept_map.get(finding_iri.as_str()) {
                Some(&id) => id,
                None => continue,
            };

            // Find descendants of this finding in the taxonomy
            let descendants = self.reasoner.find_descendants(concept_id);

            for desc_id in descendants {
                // Check if this descendant has causal role targets
                if let Some(targets) = self.reasoner.concept_role_targets(desc_id) {
                    for &(role_id, role_name) in &causal_roles {
                        if let Some(concepts) = targets.get(&role_id) {
                            let desc_iri = self.reverse_concept_map.get(&desc_id)
                                .cloned().unwrap_or_default();
                            let desc_label = self.label_map.get(&desc_iri)
                                .cloned().unwrap_or_else(|| desc_iri.clone());

                            for (cause_id, _degree) in concepts {
                                let entry = cause_evidence
                                    .entry(*cause_id)
                                    .or_insert_with(|| DifferentialAccum {
                                        hit_count: 0,
                                        score: 0.0,
                                        evidence: Vec::new(),
                                    });
                                entry.hit_count += 1;
                                entry.score += finding_degree;
                                entry.evidence.push((
                                    format!("{} (via {})", role_name, desc_label),
                                    finding_iri.clone(),
                                ));

                                // Track the descendant disease
                                descendant_diseases
                                    .entry(*cause_id)
                                    .or_default()
                                    .push((desc_iri.clone(), desc_label.clone()));
                            }
                        }
                    }
                }
            }
        }

        let mut results: Vec<DifferentialEntry> = cause_evidence
            .into_iter()
            .filter_map(|(cause_id, accum)| {
                let iri = self.reverse_concept_map.get(&cause_id)?.clone();
                let label = self.label_map.get(&iri).cloned();
                let diseases = descendant_diseases.get(&cause_id).cloned().unwrap_or_default();
                Some(DifferentialEntry {
                    iri,
                    label,
                    hit_count: accum.hit_count,
                    score: accum.score,
                    evidence: accum.evidence,
                    descendant_diseases: diseases,
                })
            })
            .collect();

        results.sort_by(|a, b| {
            b.hit_count.cmp(&a.hit_count)
                .then(b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal))
        });
        results
    }
}

struct DifferentialAccum {
    hit_count: u32,
    score: f64,
    evidence: Vec<(String, String)>,
}

pub struct DifferentialEntry {
    pub iri: String,
    pub label: Option<String>,
    pub hit_count: u32,
    pub score: f64,
    pub evidence: Vec<(String, String)>,
    pub descendant_diseases: Vec<(String, String)>,  // (iri, label) of "X due to Y" concepts
}

