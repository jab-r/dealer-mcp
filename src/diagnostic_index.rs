use dealer_core::{ConceptId, RoleId, TNorm};
use dealer_reasoner::Reasoner;
use rustc_hash::{FxHashMap, FxHashSet};
use tracing::info;

/// SNOMED concept-model structural attributes — used in Phase 1 (forward matching).
///
/// Phase 1 extracts these roles from FINDING contexts and matches against
/// diseases that share the same (role, target) pairs.
const STRUCTURAL_ROLES: &[(&str, f64, &str)] = &[
    ("http://snomed.info/id/363698007", 1.0, "finding_site"),
    ("http://snomed.info/id/116676008", 1.0, "morphology"),
    ("http://snomed.info/id/42752001", 3.0, "due_to"),
    ("http://snomed.info/id/246075003", 3.0, "causative_agent"),
    ("http://snomed.info/id/370135005", 2.0, "pathological_process"),
    ("http://snomed.info/id/363714003", 1.5, "interprets"),
    ("http://snomed.info/id/363713009", 1.5, "has_interpretation"),
    ("http://snomed.info/id/255234002", 2.0, "after"),
    ("http://snomed.info/id/47429007", 1.5, "associated_with"),
];

/// UMLS MRREL bridge roles — used in Phase 3 (reverse finding lookup) only.
///
/// These roles create disease→finding edges (e.g. Polyneuropathy disease_has_finding
/// Paresthesia). They must NOT be used in Phase 1 forward matching because MRREL
/// also creates finding→disease edges that would cause spurious transitive matches
/// (e.g. Paresthesia has_manifestation X, Disease Y has_manifestation X → false match).
const BRIDGE_ROLES: &[(&str, f64, &str)] = &[
    ("http://umls.nlm.nih.gov/rela#disease_has_finding", 4.0, "disease_has_finding"),
    ("http://umls.nlm.nih.gov/rela#has_manifestation", 4.0, "has_manifestation"),
    ("http://umls.nlm.nih.gov/rela#disease_may_have_finding", 2.0, "disease_may_have_finding"),
    ("http://umls.nlm.nih.gov/rela#manifestation_of", 4.0, "manifestation_of"),
    ("http://umls.nlm.nih.gov/rela#is_finding_of_disease", 4.0, "is_finding_of_disease"),
    ("http://umls.nlm.nih.gov/rela#may_be_finding_of_disease", 2.0, "may_be_finding_of_disease"),
    ("http://umls.nlm.nih.gov/rela#clinically_associated_with", 2.0, "clinically_associated_with"),
    ("http://umls.nlm.nih.gov/rela#cause_of", 3.0, "cause_of"),
];

/// SNOMED role group attribute (609096000).
const ROLE_GROUP_IRI: &str = "http://snomed.info/id/609096000";
/// SNOMED Disease concept (64572001).
const DISEASE_IRI: &str = "http://snomed.info/id/64572001";

/// Inverted attribute index for structural differential diagnosis.
///
/// Built once from the classified TBox at load time. Maps (role, target) pairs
/// to the set of disease concepts that share that structural attribute.
///
/// SNOMED wraps concept-model attributes inside role groups:
///   `Disease ⊑ ∃roleGroup.(∃findingSite.BodyPart)`
/// After EL++ classification, the actual attributes (findingSite → BodyPart)
/// are on fresh auxiliary concepts, one hop through the role group edge.
/// This index traverses through role groups to extract the real attributes.
pub struct DiagnosticIndex {
    /// (RoleId, target ConceptId) → disease ConceptIds that have this attribute.
    inv: FxHashMap<(RoleId, ConceptId), Vec<ConceptId>>,
    /// All resolved diagnostic roles (structural + bridge): (RoleId, weight, name).
    roles: Vec<(RoleId, f64, &'static str)>,
    /// Structural roles only — used for Phase 1 forward attribute extraction.
    structural_role_set: FxHashSet<RoleId>,
    /// Pre-built named concept set for filtering.
    named_set: FxHashSet<ConceptId>,
    /// Role group RoleId (609096000), if present.
    role_group_id: Option<RoleId>,
    /// Total disease count for IDF.
    total_diseases: u32,
    /// Disease concepts (descendants of 64572001).
    diseases: FxHashSet<ConceptId>,
    /// Prevalence prior per disease (prevalence_per_100k). Loaded from external TSV.
    /// Used to downweight rare diseases in scoring: score *= log(1 + prevalence).
    prevalence: FxHashMap<ConceptId, f64>,
    /// Default prevalence for diseases not in the prevalence map.
    default_prevalence: f64,
    /// Inverted subsumer index: concept → diseases that have it as an IS-A ancestor.
    /// Phase 4 uses this to catch diseases that lack concept-model attributes but
    /// share IS-A categories with patient findings (e.g. statin myopathy shares
    /// "Muscle finding" ancestor with "proximal muscle weakness").
    subsumer_inv: FxHashMap<ConceptId, Vec<ConceptId>>,
}

/// A single attribute match between a finding and a candidate disease.
#[derive(Clone)]
pub struct AttributeMatch {
    pub finding_idx: usize,
    pub role_name: &'static str,
    pub target_id: ConceptId,
    pub weight: f64,
}

/// A scored diagnostic candidate.
pub struct DiagnosticCandidate {
    pub concept_id: ConceptId,
    /// Number of distinct findings that contributed this disease (= tier).
    pub hit_count: u32,
    pub weighted_score: f64,
    pub matches: Vec<AttributeMatch>,
}

/// Result of a set-intersection diagnostic query.
pub struct QueryResult {
    pub candidates: Vec<DiagnosticCandidate>,
    /// True if even the top tier has too many candidates to be useful.
    pub too_broad: bool,
    /// Indices of findings that individually map to too many diseases.
    /// The LLM should ask follow-up questions to narrow these.
    pub broad_findings: Vec<usize>,
    /// Number of diseases each finding maps to individually.
    pub finding_set_sizes: Vec<usize>,
}

impl DiagnosticIndex {
    /// Extract structural attributes for a concept, traversing through role groups.
    ///
    /// Returns (role_id, target_concept_id) pairs for diagnostic roles.
    /// Handles both direct attributes and attributes nested inside role groups.
    fn extract_attributes<T: TNorm>(
        reasoner: &Reasoner<T>,
        concept: ConceptId,
        role_group_id: Option<RoleId>,
        diagnostic_role_set: &FxHashSet<RoleId>,
        named_set: &FxHashSet<ConceptId>,
    ) -> Vec<(RoleId, ConceptId)> {
        let mut attrs = Vec::new();
        let successors = match reasoner.context_successors(concept) {
            Some(s) => s,
            None => return attrs,
        };

        for (&role, targets) in successors {
            if Some(role) == role_group_id {
                // Role group edge — follow one level to get inner attributes.
                // The targets are fresh auxiliary concepts whose successors hold
                // the actual concept-model attributes.
                for (rg_target, deg) in targets.iter_pairs() {
                    if deg.is_zero() {
                        continue;
                    }
                    if let Some(inner_succ) = reasoner.context_successors(rg_target) {
                        for (&inner_role, inner_targets) in inner_succ {
                            if !diagnostic_role_set.contains(&inner_role) {
                                continue;
                            }
                            for (inner_target, inner_deg) in inner_targets.iter_pairs() {
                                if !inner_deg.is_zero() && named_set.contains(&inner_target) {
                                    attrs.push((inner_role, inner_target));
                                }
                            }
                        }
                    }
                }
            } else if diagnostic_role_set.contains(&role) {
                // Direct attribute (not wrapped in role group) — rare but possible
                // if role chain axioms promote attributes through role groups.
                for (target_id, deg) in targets.iter_pairs() {
                    if !deg.is_zero() && named_set.contains(&target_id) {
                        attrs.push((role, target_id));
                    }
                }
            }
        }

        attrs
    }

    /// Load prevalence data from a TSV file (IRI\tprevalence_per_100k\tlabel).
    /// Returns a map from ConceptId to prevalence_per_100k.
    pub fn load_prevalence(
        path: &str,
        concept_map: &FxHashMap<String, ConceptId>,
    ) -> FxHashMap<ConceptId, f64> {
        let mut prevalence = FxHashMap::default();
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) => {
                info!("prevalence file not loaded: {e}");
                return prevalence;
            }
        };
        for line in text.lines() {
            let parts: Vec<&str> = line.split('\t').collect();
            if parts.len() >= 2 {
                if let Some(&cid) = concept_map.get(parts[0]) {
                    if let Ok(prev) = parts[1].parse::<f64>() {
                        prevalence.insert(cid, prev);
                    }
                }
            }
        }
        info!("loaded {} prevalence priors", prevalence.len());
        prevalence
    }

    /// Build the diagnostic index from a classified TBox reasoner.
    pub fn build<T: TNorm>(
        reasoner: &Reasoner<T>,
        concept_map: &FxHashMap<String, ConceptId>,
        role_map: &FxHashMap<String, RoleId>,
        prevalence: FxHashMap<ConceptId, f64>,
    ) -> Option<Self> {
        let start = std::time::Instant::now();

        // Resolve structural + bridge role IRIs to RoleIds
        let structural_roles: Vec<(RoleId, f64, &'static str)> = STRUCTURAL_ROLES
            .iter()
            .filter_map(|(iri, weight, name)| {
                role_map.get(*iri).map(|&rid| (rid, *weight, *name))
            })
            .collect();
        let bridge_roles: Vec<(RoleId, f64, &'static str)> = BRIDGE_ROLES
            .iter()
            .filter_map(|(iri, weight, name)| {
                role_map.get(*iri).map(|&rid| (rid, *weight, *name))
            })
            .collect();

        let structural_role_set: FxHashSet<RoleId> =
            structural_roles.iter().map(|(r, _, _)| *r).collect();

        // All roles combined (for inverted index build + Phase 3)
        let mut roles = structural_roles;
        roles.extend(bridge_roles.iter().copied());

        if roles.is_empty() {
            info!("diagnostic index: no diagnostic roles found in TBox");
            return None;
        }

        info!(
            "diagnostic index: {} structural + {} bridge = {} total roles resolved",
            structural_role_set.len(),
            bridge_roles.len(),
            roles.len(),
        );

        // All roles for building the inverted index (diseases may have any role)
        let all_role_set: FxHashSet<RoleId> = roles.iter().map(|(r, _, _)| *r).collect();
        let role_group_id = role_map.get(ROLE_GROUP_IRI).copied();
        if role_group_id.is_some() {
            info!("diagnostic index: role group (609096000) found — will traverse through role groups");
        } else {
            info!("diagnostic index: no role group found — using direct attributes only");
        }

        // Pre-build named concept set
        let named_set: FxHashSet<ConceptId> =
            reasoner.named_concepts().iter().copied().collect();

        // Identify disease concepts: descendants of 64572001
        let disease_root = concept_map.get(DISEASE_IRI).copied()?;
        let mut diseases = FxHashSet::default();
        for &c in reasoner.named_concepts() {
            if let Some(labels) = reasoner.subsumers(c) {
                if labels.contains(disease_root) {
                    diseases.insert(c);
                }
            }
        }
        let total_diseases = diseases.len() as u32;
        info!(
            "diagnostic index: {} diseases identified out of {} named concepts",
            total_diseases,
            named_set.len()
        );

        // Build inverted index: extract attributes through role groups.
        // Uses ALL roles (structural + bridge) so Phase 3 can find MRREL edges.
        let mut inv: FxHashMap<(RoleId, ConceptId), Vec<ConceptId>> = FxHashMap::default();
        let mut total_attrs = 0u64;
        for &disease_id in &diseases {
            let attrs = Self::extract_attributes(
                reasoner,
                disease_id,
                role_group_id,
                &all_role_set,
                &named_set,
            );
            for (role_id, target_id) in &attrs {
                inv.entry((*role_id, *target_id))
                    .or_default()
                    .push(disease_id);
            }
            total_attrs += attrs.len() as u64;
        }

        let num_buckets = inv.len();
        let total_entries: usize = inv.values().map(|v| v.len()).sum();
        info!(
            "diagnostic index built in {:?}: {} diseases × {:.1} avg attrs = {} buckets, {} index entries",
            start.elapsed(),
            total_diseases,
            total_attrs as f64 / total_diseases.max(1) as f64,
            num_buckets,
            total_entries,
        );

        // Build subsumer inverted index for Phase 4 (shared ancestor matching).
        // Maps each concept to the diseases that have it as an IS-A ancestor.
        let mut subsumer_inv: FxHashMap<ConceptId, Vec<ConceptId>> = FxHashMap::default();
        for &disease_id in &diseases {
            if let Some(labels) = reasoner.subsumers(disease_id) {
                for (ancestor_id, deg) in labels.iter_pairs() {
                    if !deg.is_zero() && named_set.contains(&ancestor_id) {
                        subsumer_inv.entry(ancestor_id).or_default().push(disease_id);
                    }
                }
            }
        }
        info!(
            "diagnostic index: subsumer inverted index has {} ancestor keys",
            subsumer_inv.len(),
        );

        let prev_count = prevalence.len();
        info!(
            "diagnostic index: {} prevalence priors loaded for {} diseases",
            prev_count, total_diseases,
        );

        Some(DiagnosticIndex {
            inv,
            roles,
            structural_role_set,
            named_set,
            role_group_id,
            total_diseases,
            diseases,
            prevalence,
            default_prevalence: 1.0, // conservative default: rare
            subsumer_inv,
        })
    }

    /// Small-bucket threshold: buckets this size or smaller are processed
    /// inline (Pass 1). Larger buckets are deferred for intersection.
    const MAX_BUCKET_SIZE: usize = 500;

    // ABSOLUTE_MAX_BUCKET removed: IDF naturally attenuates broad buckets.
    // Hard caps prune correct diagnoses before scoring can rank them.

    /// Maximum evidence matches to store per candidate disease.
    const MAX_MATCHES_PER_CANDIDATE: usize = 50;

    /// Findings mapping to more diseases than this are "broad" —
    /// the tool should suggest adding more findings to narrow them.
    const BROAD_FINDING_THRESHOLD: usize = 1_000;

    /// Base weight for IS-A descendant matches. A disease that IS-A a patient
    /// finding is a strong diagnostic candidate (e.g. "Diabetic polyneuropathy"
    /// IS-A "Polyneuropathy" when the patient has polyneuropathy).
    const ISA_BASE_WEIGHT: f64 = 5.0;

    // MAX_ISA_DESCENDANTS removed: IDF handles dilution for broad findings.
    // Hard caps can exclude the correct diagnosis (e.g. Polyneuropathy descendants).

    /// Base weight for shared IS-A ancestor matches (Phase 4). Lower than
    /// direct IS-A (Phase 2) since shared ancestry is weaker evidence.
    const ISA_SUBSUMER_BASE_WEIGHT: f64 = 3.0;

    /// Maximum diseases per shared ancestor bucket. Ancestors broader than
    /// this are too unspecific even after IC filtering.
    const MAX_SUBSUMER_BUCKET: usize = 5000;

    /// Query the index: given patient findings, return ranked disease candidates.
    ///
    /// Two-pass approach:
    /// - Pass 1: Process small buckets (≤500) inline. Defer large buckets.
    /// - Pass 2: Intersect deferred large-bucket disease sets across findings.
    ///   Only add diseases from large buckets if they appear in 2+ findings'
    ///   large sets OR already exist as candidates from Pass 1.
    ///
    /// This surfaces common diseases (which live in large buckets) when multiple
    /// findings agree, without exploding memory.
    pub fn query<T: TNorm>(
        &self,
        findings: &[(ConceptId, f64)],
        reasoner: &Reasoner<T>,
    ) -> QueryResult {
        // Build role_id → (weight, name) lookup for all roles
        let role_info: FxHashMap<RoleId, (f64, &'static str)> = self
            .roles
            .iter()
            .map(|&(r, w, n)| (r, (w, n)))
            .collect();

        let mut candidates: FxHashMap<ConceptId, CandidateAccum> = FxHashMap::default();
        // Track which diseases each finding maps to (for metadata).
        let mut finding_disease_sets: Vec<FxHashSet<ConceptId>> =
            vec![FxHashSet::default(); findings.len()];
        // Deferred large buckets for Pass 2 intersection.
        let mut deferred: Vec<DeferredBucket> = Vec::new();

        // ── Phase 1: Forward attribute matching (structural roles only) ─
        // Only extract SNOMED structural roles from findings. MRREL bridge
        // roles must NOT be extracted here — they create finding→disease
        // edges that produce spurious transitive matches.
        for (finding_idx, &(finding_id, degree)) in findings.iter().enumerate() {
            let attrs = Self::extract_attributes(
                reasoner,
                finding_id,
                self.role_group_id,
                &self.structural_role_set,
                &self.named_set,
            );

            for (role_id, target_id) in attrs {
                let (weight, name) = match role_info.get(&role_id) {
                    Some(info) => *info,
                    None => continue,
                };

                let mut keys_to_check = vec![(role_id, target_id)];
                if let Some(target_labels) = reasoner.subsumers(target_id) {
                    for (ancestor_id, anc_deg) in target_labels.iter_pairs() {
                        if anc_deg.is_zero()
                            || ancestor_id == target_id
                            || !self.named_set.contains(&ancestor_id)
                        {
                            continue;
                        }
                        // Skip ultra-broad target ancestors (IC < 3.0 = covers >5% of diseases).
                        // Without this, targets walk up to "Clinical finding" / "Anatomical structure"
                        // which match every disease and drown out specific matches.
                        if let Some(diseases) = self.subsumer_inv.get(&ancestor_id) {
                            let ic = (self.total_diseases as f64 / diseases.len() as f64).ln();
                            if ic < 3.0 {
                                continue;
                            }
                        }
                        keys_to_check.push((role_id, ancestor_id));
                    }
                }

                // Max score per disease for this attribute (not additive across ancestors)
                let mut best: FxHashMap<ConceptId, (f64, ConceptId)> = FxHashMap::default();

                for (r, t) in keys_to_check {
                    if let Some(disease_ids) = self.inv.get(&(r, t)) {
                        if disease_ids.len() > Self::MAX_BUCKET_SIZE {
                            deferred.push(DeferredBucket {
                                finding_idx,
                                inv_key: (r, t),
                                role_name: name,
                                weight,
                                degree,
                            });
                            continue;
                        }

                        let bucket_size = disease_ids.len() as f64;
                        let idf = (self.total_diseases as f64 / bucket_size).ln().max(0.1).min(3.0);
                        let attr_score = degree * weight * idf;

                        for &disease_id in disease_ids {
                            let e = best.entry(disease_id).or_insert((0.0, t));
                            if attr_score > e.0 {
                                *e = (attr_score, t);
                            }
                        }
                    }
                }

                // Commit only the best ancestor-level score per disease
                for (disease_id, (best_score, best_target)) in best {
                    finding_disease_sets[finding_idx].insert(disease_id);
                    let accum = candidates
                        .entry(disease_id)
                        .or_insert_with(CandidateAccum::new);
                    if accum.seen_findings.insert(finding_idx) {
                        accum.hit_count += 1;
                    }
                    accum.weighted_score += best_score;
                    if accum.matches.len() < Self::MAX_MATCHES_PER_CANDIDATE {
                        accum.matches.push(AttributeMatch {
                            finding_idx,
                            role_name: name,
                            target_id: best_target,
                            weight: best_score,
                        });
                    }
                }
            }
        }

        // ── Phase 2: IS-A descendant matching ──────────────────────────
        for (finding_idx, &(finding_id, degree)) in findings.iter().enumerate() {
            let descendants = reasoner.find_descendants(finding_id);
            let disease_descendants: Vec<ConceptId> = descendants
                .into_iter()
                .filter(|d| self.diseases.contains(d))
                .collect();

            if disease_descendants.is_empty() {
                continue;
            }

            let idf = (self.total_diseases as f64 / disease_descendants.len() as f64)
                .ln()
                .max(0.1)
                .min(3.0);

            for desc_id in disease_descendants {
                finding_disease_sets[finding_idx].insert(desc_id);
                let accum = candidates
                    .entry(desc_id)
                    .or_insert_with(CandidateAccum::new);
                if accum.seen_findings.insert(finding_idx) {
                    accum.hit_count += 1;
                }
                let isa_score = degree * Self::ISA_BASE_WEIGHT * idf;
                accum.weighted_score += isa_score;
                if accum.matches.len() < Self::MAX_MATCHES_PER_CANDIDATE {
                    accum.matches.push(AttributeMatch {
                        finding_idx,
                        role_name: "is_a",
                        target_id: finding_id,
                        weight: isa_score,
                    });
                }
            }
        }

        // ── Phase 3: Reverse finding lookup ───────────────────────────
        for (finding_idx, &(finding_id, degree)) in findings.iter().enumerate() {
            let mut concepts_to_check = vec![finding_id];
            if let Some(labels) = reasoner.subsumers(finding_id) {
                for (ancestor_id, anc_deg) in labels.iter_pairs() {
                    if anc_deg.is_zero()
                        || ancestor_id == finding_id
                        || !self.named_set.contains(&ancestor_id)
                    {
                        continue;
                    }
                    // Skip ultra-broad finding ancestors (same IC threshold as Phase 4).
                    if let Some(diseases) = self.subsumer_inv.get(&ancestor_id) {
                        let ic = (self.total_diseases as f64 / diseases.len() as f64).ln();
                        if ic < 3.0 {
                            continue;
                        }
                    }
                    concepts_to_check.push(ancestor_id);
                }
            }

            // Max score per (role, disease) across all finding ancestors
            let mut best: FxHashMap<(RoleId, ConceptId), (f64, ConceptId, &'static str)> =
                FxHashMap::default();

            for &concept_id in &concepts_to_check {
                for &(role_id, weight, name) in &self.roles {
                    if let Some(disease_ids) = self.inv.get(&(role_id, concept_id)) {
                        if disease_ids.len() > Self::MAX_BUCKET_SIZE {
                            deferred.push(DeferredBucket {
                                finding_idx,
                                inv_key: (role_id, concept_id),
                                role_name: name,
                                weight,
                                degree,
                            });
                            continue;
                        }
                        let bucket_size = disease_ids.len() as f64;
                        let idf =
                            (self.total_diseases as f64 / bucket_size).ln().max(0.1).min(3.0);
                        let score = degree * weight * idf;

                        for &disease_id in disease_ids {
                            let e = best
                                .entry((role_id, disease_id))
                                .or_insert((0.0, concept_id, name));
                            if score > e.0 {
                                *e = (score, concept_id, name);
                            }
                        }
                    }
                }
            }

            // Commit only the best ancestor-level score per (role, disease)
            for ((_, disease_id), (best_score, best_concept, best_name)) in best {
                finding_disease_sets[finding_idx].insert(disease_id);
                let accum = candidates
                    .entry(disease_id)
                    .or_insert_with(CandidateAccum::new);
                if accum.seen_findings.insert(finding_idx) {
                    accum.hit_count += 1;
                }
                accum.weighted_score += best_score;
                if accum.matches.len() < Self::MAX_MATCHES_PER_CANDIDATE {
                    accum.matches.push(AttributeMatch {
                        finding_idx,
                        role_name: best_name,
                        target_id: best_concept,
                        weight: best_score,
                    });
                }
            }
        }

        // ── Phase 4: Shared IS-A ancestor matching ─────────────────
        // Catches under-axiomatized diseases (e.g. diabetic neuropathy,
        // statin myopathy) that share IS-A categories with patient findings.
        // IDF + specificity scoring handle broad ancestors statistically.
        {
        for (finding_idx, &(finding_id, degree)) in findings.iter().enumerate() {
            if let Some(labels) = reasoner.subsumers(finding_id) {
                let mut best: FxHashMap<ConceptId, (f64, ConceptId)> = FxHashMap::default();

                for (ancestor_id, anc_deg) in labels.iter_pairs() {
                    if ancestor_id == finding_id {
                        continue;
                    }
                    if anc_deg.is_zero() || !self.named_set.contains(&ancestor_id) {
                        continue;
                    }
                    if let Some(disease_ids) = self.subsumer_inv.get(&ancestor_id) {
                        if disease_ids.len() > Self::MAX_SUBSUMER_BUCKET {
                            continue;
                        }
                        let bucket_size = disease_ids.len() as f64;
                        let ic = (self.total_diseases as f64 / bucket_size).ln().max(0.0);
                        // Skip ancestors that are too broad (cover >5% of diseases).
                        // IC 3.0 ≈ ln(20) means ancestor covers 1/20th of diseases.
                        if ic < 3.0 {
                            continue;
                        }
                        let ic_max = (self.total_diseases as f64).ln();
                        let specificity = if ic_max > 0.0 { (ic / ic_max).powi(2) } else { 1.0 };
                        let score = degree * Self::ISA_SUBSUMER_BASE_WEIGHT * ic * specificity;

                        for &disease_id in disease_ids {
                            let e = best.entry(disease_id).or_insert((0.0, ancestor_id));
                            if score > e.0 {
                                *e = (score, ancestor_id);
                            }
                        }
                    }
                }

                for (disease_id, (best_score, best_ancestor)) in best {
                    finding_disease_sets[finding_idx].insert(disease_id);
                    let accum = candidates
                        .entry(disease_id)
                        .or_insert_with(CandidateAccum::new);
                    if accum.seen_findings.insert(finding_idx) {
                        accum.hit_count += 1;
                    }
                    accum.weighted_score += best_score;
                    if accum.matches.len() < Self::MAX_MATCHES_PER_CANDIDATE {
                        accum.matches.push(AttributeMatch {
                            finding_idx,
                            role_name: "shared_ancestor",
                            target_id: best_ancestor,
                            weight: best_score,
                        });
                    }
                }
            }
        }
        } // end Phase 4

        // ── Pass 2: Large-bucket intersection ────────────────────────
        // Build per-finding disease sets from deferred large buckets,
        // then only add diseases that appear in 2+ findings' sets
        // OR already exist as candidates from Pass 1.
        if !deferred.is_empty() {
            // Step 1: Build per-finding disease sets from large buckets
            let mut per_finding_large: Vec<FxHashSet<ConceptId>> =
                vec![FxHashSet::default(); findings.len()];
            for db in &deferred {
                if let Some(disease_ids) = self.inv.get(&db.inv_key) {
                    per_finding_large[db.finding_idx]
                        .extend(disease_ids.iter().copied());
                }
            }

            // Step 2: Count how many findings each disease appears in
            let mut large_finding_counts: FxHashMap<ConceptId, u32> =
                FxHashMap::default();
            for set in &per_finding_large {
                for &disease_id in set {
                    *large_finding_counts.entry(disease_id).or_insert(0) += 1;
                }
            }

            // Step 3: Qualify — all large-bucket diseases are candidates.
            // IDF and prevalence weighting handle ranking; hard pruning
            // discards correct diagnoses.
            let qualified: FxHashSet<ConceptId> = large_finding_counts
                .iter()
                .filter(|(_, &count)| count >= 1)
                .map(|(&did, _)| did)
                .collect();

            info!(
                "large-bucket intersection: {} deferred buckets, {} qualified diseases",
                deferred.len(),
                qualified.len(),
            );

            // Step 4: Score qualified diseases (max per finding×role×disease)
            // Deferred buckets from the same (finding, role) but different
            // ancestor targets are ancestor variants of the same conceptual
            // match — take the max, not the sum.
            let mut deferred_best: FxHashMap<
                (usize, RoleId, ConceptId),
                (f64, ConceptId, &'static str),
            > = FxHashMap::default();

            for db in &deferred {
                if let Some(disease_ids) = self.inv.get(&db.inv_key) {
                    let bucket_size = disease_ids.len() as f64;
                    let idf =
                        (self.total_diseases as f64 / bucket_size).ln().max(0.1).min(3.0);
                    let score = db.degree * db.weight * idf;

                    for &disease_id in disease_ids {
                        if !qualified.contains(&disease_id) {
                            continue;
                        }
                        let key = (db.finding_idx, db.inv_key.0, disease_id);
                        let e = deferred_best
                            .entry(key)
                            .or_insert((0.0, db.inv_key.1, db.role_name));
                        if score > e.0 {
                            *e = (score, db.inv_key.1, db.role_name);
                        }
                    }
                }
            }

            for ((fidx, _, disease_id), (best_score, best_target, best_name)) in
                deferred_best
            {
                finding_disease_sets[fidx].insert(disease_id);
                let accum = candidates
                    .entry(disease_id)
                    .or_insert_with(CandidateAccum::new);
                if accum.seen_findings.insert(fidx) {
                    accum.hit_count += 1;
                }
                accum.weighted_score += best_score;
                if accum.matches.len() < Self::MAX_MATCHES_PER_CANDIDATE {
                    accum.matches.push(AttributeMatch {
                        finding_idx: fidx,
                        role_name: best_name,
                        target_id: best_target,
                        weight: best_score,
                    });
                }
            }
        }

        // ── Build results + metadata ────────────────────────────────
        let finding_set_sizes: Vec<usize> =
            finding_disease_sets.iter().map(|s| s.len()).collect();
        let broad_findings: Vec<usize> = finding_set_sizes
            .iter()
            .enumerate()
            .filter(|(_, &sz)| sz > Self::BROAD_FINDING_THRESHOLD)
            .map(|(i, _)| i)
            .collect();

        let mut results: Vec<DiagnosticCandidate> = candidates
            .into_iter()
            .map(|(concept_id, accum)| {
                // Apply prevalence prior: score *= sqrt(prevalence_per_100k)
                // sqrt gives 7.7× separation between common (3000) and
                // moderate-rare (50), vs only 2× with the old ln(1+x).
                // sqrt(3000) ≈ 54.8, sqrt(50) ≈ 7.1, sqrt(0.01) = 0.1
                let prev = self.prevalence.get(&concept_id)
                    .copied()
                    .unwrap_or(self.default_prevalence);
                let prev_weight = prev.max(0.01).sqrt();
                DiagnosticCandidate {
                    concept_id,
                    hit_count: accum.hit_count,
                    weighted_score: accum.weighted_score * prev_weight,
                    matches: accum.matches,
                }
            })
            .collect();

        // Sort by hit_count descending, then prevalence-weighted score descending.
        results.sort_by(|a, b| {
            b.hit_count
                .cmp(&a.hit_count)
                .then(
                    b.weighted_score
                        .partial_cmp(&a.weighted_score)
                        .unwrap_or(std::cmp::Ordering::Equal),
                )
        });

        // Top tier = diseases matching the most findings
        let top_tier = results.first().map(|r| r.hit_count).unwrap_or(0);
        let top_tier_count = results.iter().filter(|r| r.hit_count == top_tier).count();
        let too_broad = top_tier_count > 50;

        info!(
            "query: {} candidates, top tier={} ({} diseases), {} broad findings, per-finding sizes={:?}",
            results.len(), top_tier, top_tier_count, broad_findings.len(), finding_set_sizes,
        );

        QueryResult {
            candidates: results,
            too_broad,
            broad_findings,
            finding_set_sizes,
        }
    }
}

struct CandidateAccum {
    hit_count: u32,
    weighted_score: f64,
    matches: Vec<AttributeMatch>,
    seen_findings: FxHashSet<usize>,
}

impl CandidateAccum {
    fn new() -> Self {
        CandidateAccum {
            hit_count: 0,
            weighted_score: 0.0,
            matches: Vec::new(),
            seen_findings: FxHashSet::default(),
        }
    }
}

/// A large bucket deferred for Pass 2 intersection.
struct DeferredBucket {
    finding_idx: usize,
    inv_key: (RoleId, ConceptId),
    role_name: &'static str,
    weight: f64,
    degree: f64,
}
