use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use dealer_bayes::{BayesConfig, BayesDiagnostics, BayesNetSnapshot, TaxonomyBayesBuilder};
use dealer_core::degree::Degree;
use dealer_core::{ConceptId, IndividualId, NormalizedAxiom, RoleId, TNorm};
use dealer_reasoner::snapshot::ReasonerSnapshot;
use dealer_reasoner::Reasoner;
use rustc_hash::FxHashMap;
use tracing::info;

/// Loads SharedState on a background thread so the MCP stdio loop can start
/// immediately and respond to `initialize` / `ping` without waiting for the
/// ~10 s TBox deserialization.
pub struct DeferredLoader {
    handle: std::sync::Mutex<Option<std::thread::JoinHandle<Result<Arc<SharedState>, String>>>>,
    result: std::sync::OnceLock<Result<Arc<SharedState>, String>>,
}

impl DeferredLoader {
    /// Spawn the background loader thread.
    pub fn start(
        tbox: String,
        model: Option<String>,
        tokenizer: Option<String>,
        index: Option<String>,
        dimension: usize,
        threshold: f32,
        labels: Option<String>,
        prevalence: Option<String>,
        bayes: Option<String>,
        bayes_config: Option<String>,
        guideline_index: Option<String>,
        guideline_model: Option<String>,
        guideline_tokenizer: Option<String>,
    ) -> Arc<Self> {
        let loader = Arc::new(Self {
            handle: std::sync::Mutex::new(None),
            result: std::sync::OnceLock::new(),
        });

        let join = std::thread::spawn(move || {
            info!("loading TBox snapshot: {}", tbox);
            let shared = SharedState::load(
                &tbox,
                model.as_deref(),
                tokenizer.as_deref(),
                index.as_deref(),
                dimension,
                threshold,
                labels.as_deref(),
                prevalence.as_deref(),
                bayes.as_deref(),
                bayes_config.as_deref(),
                guideline_index.as_deref(),
                guideline_model.as_deref(),
                guideline_tokenizer.as_deref(),
            )?;
            info!("DEALER ready");
            Ok(Arc::new(shared))
        });

        *loader.handle.lock().unwrap() = Some(join);
        loader
    }

    /// Block until loading completes and return the shared state (or error).
    /// Safe to call multiple times — the result is cached.
    pub fn wait(&self) -> Result<Arc<SharedState>, String> {
        self.result
            .get_or_init(|| {
                if let Some(handle) = self.handle.lock().unwrap().take() {
                    match handle.join() {
                        Ok(r) => r,
                        Err(_) => Err("loader thread panicked".to_string()),
                    }
                } else {
                    Err("loader already consumed".to_string())
                }
            })
            .clone()
    }
}

/// Immutable state shared across all sessions (Arc-wrapped).
pub struct SharedState {
    pub template_reasoner: Reasoner<Box<dyn TNorm>>,
    pub concept_map: FxHashMap<String, ConceptId>,
    pub role_map: FxHashMap<String, RoleId>,
    pub reverse_concept_map: HashMap<ConceptId, String>,
    pub reverse_role_map: HashMap<RoleId, String>,
    pub linker: Option<dealer_embed::ConceptLinker>,
    pub label_map: HashMap<String, String>,
    pub prevalence_map: HashMap<String, f64>,
    pub bayes: Option<BayesDiagnostics>,
    pub guidelines: Option<dealer_guidelines::GuidelineStore>,
}

/// Per-session mutable state (one per patient encounter).
pub struct SessionState {
    pub reasoner: Reasoner<Box<dyn TNorm>>,
    pub individual_iri_map: HashMap<String, IndividualId>,
    pub next_individual_id: u32,
    pub last_active: Instant,
}

/// Tool dispatch wrapper combining shared + per-session state.
pub struct DealerSession {
    pub shared: Arc<SharedState>,
    pub session: SessionState,
}

impl SharedState {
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
        guideline_index_path: Option<&str>,
        guideline_model_path: Option<&str>,
        guideline_tokenizer_path: Option<&str>,
    ) -> Result<Self, String> {
        let t = Instant::now();
        let snapshot = ReasonerSnapshot::load(tbox_path)?;
        let num_named = snapshot.num_named();
        let num_roles = snapshot.num_roles();
        let (reasoner, concept_map, role_map) = snapshot.into_parts();

        info!(
            "TBox loaded in {:?}: {} named concepts, {} roles",
            t.elapsed(),
            num_named,
            num_roles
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
                let text =
                    std::fs::read_to_string(path).map_err(|e| format!("labels file: {e}"))?;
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
                        if parts.len() < 2 {
                            return None;
                        }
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

        // ── Guideline store (optional) ───────────────────────────────
        let guidelines = match (guideline_index_path, guideline_model_path, guideline_tokenizer_path) {
            (Some(index_dir), Some(model), Some(tokenizer)) => {
                info!("loading guideline store: {}", index_dir);
                let embedder = dealer_embed::Embedder::from_files(
                    model,
                    tokenizer,
                    dealer_embed::PoolingStrategy::MeanTokens,
                )
                .map_err(|e| format!("guideline embedder: {e}"))?;
                let store = dealer_guidelines::GuidelineStore::load(
                    std::path::Path::new(index_dir),
                    embedder,
                )
                .map_err(|e| format!("guideline store: {e}"))?;
                info!("guideline store ready");
                Some(store)
            }
            _ => {
                info!("guideline store disabled (missing --guideline-index/--guideline-model/--guideline-tokenizer)");
                None
            }
        };

        Ok(Self {
            template_reasoner: reasoner,
            concept_map,
            role_map,
            reverse_concept_map,
            reverse_role_map,
            linker,
            label_map,
            prevalence_map,
            bayes,
            guidelines,
        })
    }
}

impl DealerSession {
    /// Create a new session by cloning the template reasoner.
    pub fn new(shared: Arc<SharedState>) -> Self {
        let reasoner = shared.template_reasoner.clone();
        DealerSession {
            shared,
            session: SessionState {
                reasoner,
                individual_iri_map: HashMap::new(),
                next_individual_id: 0,
                last_active: Instant::now(),
            },
        }
    }

    /// Get or create an individual, returning its ID.
    pub fn get_or_create_individual(&mut self, iri: &str) -> IndividualId {
        if let Some(&id) = self.session.individual_iri_map.get(iri) {
            return id;
        }
        let id = IndividualId(self.session.next_individual_id);
        self.session.next_individual_id += 1;
        self.session.individual_iri_map.insert(iri.to_string(), id);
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
            .shared
            .concept_map
            .get(concept_iri)
            .ok_or_else(|| format!("concept not in TBox: {concept_iri}"))?;
        let ind_id = self.get_or_create_individual(individual_iri);

        self.session
            .reasoner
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
            .shared
            .role_map
            .get(property_iri)
            .ok_or_else(|| format!("role not in TBox: {property_iri}"))?;
        let src_id = self.get_or_create_individual(source_iri);
        let tgt_id = self.get_or_create_individual(target_iri);

        let fresh_src = self.session.reasoner.alloc_concept_id();
        let fresh_tgt = self.session.reasoner.alloc_concept_id();
        let deg = Degree::new(degree);

        self.session.reasoner.add_abox_axioms(vec![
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
    pub fn add_concept_role(
        &mut self,
        patient_iri: &str,
        role_iri: &str,
        concept_iri: &str,
        degree: f64,
    ) -> Result<(), String> {
        let role_group_id = *self
            .shared
            .role_map
            .get("http://snomed.info/id/609096000")
            .ok_or("role group (609096000) not in TBox")?;
        let role_id = *self
            .shared
            .role_map
            .get(role_iri)
            .ok_or_else(|| format!("role not in TBox: {role_iri}"))?;
        let concept_id = *self
            .shared
            .concept_map
            .get(concept_iri)
            .ok_or_else(|| format!("concept not in TBox: {concept_iri}"))?;
        let ind_id = self.get_or_create_individual(patient_iri);

        let fresh_a = self.session.reasoner.alloc_concept_id();
        let fresh_rg = self.session.reasoner.alloc_concept_id();
        let deg = Degree::new(degree);

        self.session.reasoner.add_abox_axioms(vec![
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
        let ind_id = self.session.individual_iri_map.get(individual_iri)?;
        let labels = self.session.reasoner.individual_labels(*ind_id)?;
        Some(
            labels
                .into_iter()
                .filter_map(|(cid, deg)| {
                    self.shared
                        .reverse_concept_map
                        .get(&cid)
                        .map(|iri| (iri.clone(), deg.0))
                })
                .collect(),
        )
    }

    /// Reset to TBox-only state by cloning from the template reasoner (in-memory, no disk I/O).
    pub fn reset_patient(&mut self) -> Result<(), String> {
        info!("resetting patient (in-memory clone from template)");
        self.session.reasoner = self.shared.template_reasoner.clone();
        self.session.individual_iri_map.clear();
        self.session.next_individual_id = 0;
        info!("reset complete");
        Ok(())
    }

    /// Resolve a ConceptId to its IRI.
    pub fn resolve_iri(&self, id: ConceptId) -> Option<&str> {
        self.shared.reverse_concept_map.get(&id).map(|s| s.as_str())
    }

    /// Look up a human-readable label for an IRI.
    pub fn label_for(&self, iri: &str) -> Option<&str> {
        self.shared.label_map.get(iri).map(|s| s.as_str())
    }
}
