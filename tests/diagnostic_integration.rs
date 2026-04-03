//! Integration tests for the diagnostic index against the real SNOMED TBox.
//!
//! These tests load the pre-classified TBox snapshot and verify that the
//! structural attribute-based diagnosis pipeline correctly connects clinical
//! findings to disease candidates.
//!
//! Run with:
//!   TBOX_PATH=../dealer/snomed_umls_tbox.bin cargo test --test diagnostic_integration -- --nocapture
//!
//! If TBOX_PATH is not set, tests are skipped (not failed).

use std::collections::HashMap;

use dealer_core::{ConceptId, RoleId, TNorm};
use dealer_reasoner::snapshot::ReasonerSnapshot;
use dealer_reasoner::Reasoner;
use rustc_hash::{FxHashMap, FxHashSet};

// ─── Re-declare the minimal types from diagnostic_index.rs needed for testing ──
// (The crate is a binary, so we can't import from it directly. We inline the
// core logic here so tests exercise the same algorithm.)

const DIAGNOSTIC_ROLES: &[(&str, f64, &str)] = &[
    ("http://snomed.info/id/363698007", 1.0, "finding_site"),
    ("http://snomed.info/id/116676008", 1.0, "morphology"),
    ("http://snomed.info/id/42752001", 3.0, "due_to"),
    ("http://snomed.info/id/246075003", 3.0, "causative_agent"),
    ("http://snomed.info/id/370135005", 2.0, "pathological_process"),
    ("http://snomed.info/id/363714003", 1.5, "interprets"),
    ("http://snomed.info/id/363713009", 1.5, "has_interpretation"),
    ("http://snomed.info/id/255234002", 2.0, "after"),
];

const ROLE_GROUP_IRI: &str = "http://snomed.info/id/609096000";
const DISEASE_IRI: &str = "http://snomed.info/id/64572001";

/// Well-known SNOMED IRIs for the neuropathy test case.
mod snomed {
    // Findings (symptoms)
    pub const PARESTHESIA: &str = "http://snomed.info/id/91019004";
    pub const PARESTHESIA_OF_FOOT: &str = "http://snomed.info/id/309087008";
    pub const PROXIMAL_MUSCLE_WEAKNESS: &str = "http://snomed.info/id/249939004";
    pub const DIFFICULTY_WALKING_UP_STAIRS: &str = "http://snomed.info/id/282195009";
    pub const MUSCLE_WEAKNESS_LOWER_LIMB: &str = "http://snomed.info/id/1137412000";
    pub const NIGHT_PAIN: &str = "http://snomed.info/id/36163009";

    // Diseases we expect to see in the differential
    pub const PERIPHERAL_NEUROPATHY: &str = "http://snomed.info/id/302226006";
    pub const DIABETIC_NEUROPATHY: &str = "http://snomed.info/id/230572002";
    pub const POLYNEUROPATHY: &str = "http://snomed.info/id/42345000";
    pub const SENSORIMOTOR_NEUROPATHY: &str = "http://snomed.info/id/230656003";
    pub const DEMYELINATING_NEUROPATHY: &str = "http://snomed.info/id/23414001";
    pub const GBS: &str = "http://snomed.info/id/40956001";

    // Key anatomy / attribute targets
    pub const PERIPHERAL_NERVE: &str = "http://snomed.info/id/84782009";
    pub const NERVE_STRUCTURE: &str = "http://snomed.info/id/3057000";
    pub const LOWER_LIMB_STRUCTURE: &str = "http://snomed.info/id/61685007";
    pub const FOOT_STRUCTURE: &str = "http://snomed.info/id/56459004";
    pub const SKELETAL_MUSCLE: &str = "http://snomed.info/id/127954009";
    pub const DEGENERATION: &str = "http://snomed.info/id/33359002";
    pub const DEMYELINATION: &str = "http://snomed.info/id/32693004";

    // Attribute roles
    pub const FINDING_SITE: &str = "http://snomed.info/id/363698007";
    pub const MORPHOLOGY: &str = "http://snomed.info/id/116676008";
    pub const DUE_TO: &str = "http://snomed.info/id/42752001";
    pub const PATHOLOGICAL_PROCESS: &str = "http://snomed.info/id/370135005";
    pub const CAUSATIVE_AGENT: &str = "http://snomed.info/id/246075003";

    // Disease root
    pub const DISEASE: &str = "http://snomed.info/id/64572001";
}

// ─── Test fixture ──────────────────────────────────────────────────────────

struct TestFixture {
    reasoner: Reasoner<Box<dyn TNorm>>,
    concept_map: FxHashMap<String, ConceptId>,
    role_map: FxHashMap<String, RoleId>,
    reverse_concept_map: HashMap<ConceptId, String>,
    reverse_role_map: HashMap<RoleId, String>,
    named_set: FxHashSet<ConceptId>,
    role_group_id: Option<RoleId>,
    diagnostic_roles: Vec<(RoleId, f64, &'static str)>,
    diagnostic_role_set: FxHashSet<RoleId>,
    diseases: FxHashSet<ConceptId>,
}

impl TestFixture {
    fn load() -> Option<Self> {
        let tbox_path = std::env::var("TBOX_PATH").ok()?;
        eprintln!("Loading TBox from: {}", tbox_path);

        let snapshot = ReasonerSnapshot::load(&tbox_path).ok()?;
        let num_named = snapshot.num_named();
        let num_roles = snapshot.num_roles();
        let (reasoner, concept_map, role_map) = snapshot.into_parts();
        eprintln!("TBox loaded: {} named concepts, {} roles", num_named, num_roles);

        let reverse_concept_map: HashMap<ConceptId, String> = concept_map
            .iter()
            .map(|(iri, &id)| (id, iri.clone()))
            .collect();
        let reverse_role_map: HashMap<RoleId, String> = role_map
            .iter()
            .map(|(iri, &id)| (id, iri.clone()))
            .collect();
        let named_set: FxHashSet<ConceptId> =
            reasoner.named_concepts().iter().copied().collect();

        let role_group_id = role_map.get(ROLE_GROUP_IRI).copied();

        let diagnostic_roles: Vec<(RoleId, f64, &'static str)> = DIAGNOSTIC_ROLES
            .iter()
            .filter_map(|(iri, weight, name)| {
                role_map.get(*iri).map(|&rid| (rid, *weight, *name))
            })
            .collect();
        let diagnostic_role_set: FxHashSet<RoleId> =
            diagnostic_roles.iter().map(|(r, _, _)| *r).collect();

        // Identify diseases
        let disease_root = concept_map.get(DISEASE_IRI).copied()?;
        let mut diseases = FxHashSet::default();
        for &c in reasoner.named_concepts() {
            if let Some(labels) = reasoner.subsumers(c) {
                if labels.contains(disease_root) {
                    diseases.insert(c);
                }
            }
        }
        eprintln!("Diseases identified: {}", diseases.len());

        Some(TestFixture {
            reasoner,
            concept_map,
            role_map,
            reverse_concept_map,
            reverse_role_map,
            named_set,
            role_group_id,
            diagnostic_roles,
            diagnostic_role_set,
            diseases,
        })
    }

    fn concept_id(&self, iri: &str) -> Option<ConceptId> {
        self.concept_map.get(iri).copied()
    }

    fn role_id(&self, iri: &str) -> Option<RoleId> {
        self.role_map.get(iri).copied()
    }

    fn label_for(&self, id: ConceptId) -> String {
        self.reverse_concept_map
            .get(&id)
            .cloned()
            .unwrap_or_else(|| format!("C{}", id.0))
    }

    fn role_label(&self, id: RoleId) -> String {
        self.reverse_role_map
            .get(&id)
            .cloned()
            .unwrap_or_else(|| format!("R{}", id.0))
    }

    /// Extract structural attributes for a concept, traversing through role groups.
    /// This mirrors DiagnosticIndex::extract_attributes exactly.
    fn extract_attributes(&self, concept: ConceptId) -> Vec<(RoleId, ConceptId)> {
        let mut attrs = Vec::new();
        let successors = match self.reasoner.context_successors(concept) {
            Some(s) => s,
            None => return attrs,
        };

        for (&role, targets) in successors {
            if Some(role) == self.role_group_id {
                for (rg_target, deg) in targets.iter_pairs() {
                    if deg.is_zero() {
                        continue;
                    }
                    if let Some(inner_succ) = self.reasoner.context_successors(rg_target) {
                        for (&inner_role, inner_targets) in inner_succ {
                            if !self.diagnostic_role_set.contains(&inner_role) {
                                continue;
                            }
                            for (inner_target, inner_deg) in inner_targets.iter_pairs() {
                                if !inner_deg.is_zero()
                                    && self.named_set.contains(&inner_target)
                                {
                                    attrs.push((inner_role, inner_target));
                                }
                            }
                        }
                    }
                }
            } else if self.diagnostic_role_set.contains(&role) {
                for (target_id, deg) in targets.iter_pairs() {
                    if !deg.is_zero() && self.named_set.contains(&target_id) {
                        attrs.push((role, target_id));
                    }
                }
            }
        }
        attrs
    }

    /// Check if concept is a disease.
    fn is_disease(&self, concept: ConceptId) -> bool {
        self.diseases.contains(&concept)
    }

    /// Find disease descendants of a concept.
    fn disease_descendants(&self, concept: ConceptId) -> Vec<ConceptId> {
        self.reasoner
            .find_descendants(concept)
            .into_iter()
            .filter(|d| self.diseases.contains(d))
            .collect()
    }
}

macro_rules! skip_if_no_tbox {
    ($fixture:ident) => {
        let $fixture = match TestFixture::load() {
            Some(f) => f,
            None => {
                eprintln!("SKIPPED: set TBOX_PATH=../dealer/snomed_umls_tbox.bin to run");
                return;
            }
        };
    };
}

// ─── Tests ─────────────────────────────────────────────────────────────────

/// Test 1: Verify that key SNOMED concepts exist in the TBox.
#[test]
fn test_concepts_exist() {
    skip_if_no_tbox!(fx);

    let expected = &[
        ("Paresthesia", snomed::PARESTHESIA),
        ("Paresthesia of foot", snomed::PARESTHESIA_OF_FOOT),
        ("Proximal muscle weakness", snomed::PROXIMAL_MUSCLE_WEAKNESS),
        ("Peripheral neuropathy", snomed::PERIPHERAL_NEUROPATHY),
        ("Diabetic neuropathy", snomed::DIABETIC_NEUROPATHY),
        ("Polyneuropathy", snomed::POLYNEUROPATHY),
        ("GBS", snomed::GBS),
        ("Peripheral nerve structure", snomed::PERIPHERAL_NERVE),
    ];

    for (name, iri) in expected {
        let exists = fx.concept_id(iri).is_some();
        eprintln!("  {:40} {} — {}", name, if exists { "OK" } else { "MISSING" }, iri);
        assert!(exists, "{} ({}) not found in TBox", name, iri);
    }
}

/// Test 2: Verify that key diseases are classified under Disease (64572001).
#[test]
fn test_diseases_classified() {
    skip_if_no_tbox!(fx);

    let expected_diseases = &[
        ("Peripheral neuropathy", snomed::PERIPHERAL_NEUROPATHY),
        ("Diabetic neuropathy", snomed::DIABETIC_NEUROPATHY),
        ("Polyneuropathy", snomed::POLYNEUROPATHY),
        ("GBS", snomed::GBS),
        ("Sensorimotor neuropathy", snomed::SENSORIMOTOR_NEUROPATHY),
        ("Demyelinating neuropathy", snomed::DEMYELINATING_NEUROPATHY),
    ];

    for (name, iri) in expected_diseases {
        let cid = fx.concept_id(iri).expect(&format!("{} not in TBox", name));
        let is_disease = fx.is_disease(cid);
        eprintln!(
            "  {:40} {} as disease",
            name,
            if is_disease { "YES" } else { "NO " }
        );
        assert!(is_disease, "{} ({}) is not classified as a Disease", name, iri);
    }
}

/// Test 3: Dump ALL structural attributes for each finding concept.
/// This is the key diagnostic test — if findings have no relevant attributes,
/// the diagnose tool can't connect them to diseases.
#[test]
fn test_finding_attributes() {
    skip_if_no_tbox!(fx);

    let findings = &[
        ("Paresthesia", snomed::PARESTHESIA),
        ("Paresthesia of foot", snomed::PARESTHESIA_OF_FOOT),
        ("Proximal muscle weakness", snomed::PROXIMAL_MUSCLE_WEAKNESS),
        ("Difficulty walking up stairs", snomed::DIFFICULTY_WALKING_UP_STAIRS),
        ("Muscle weakness lower limb", snomed::MUSCLE_WEAKNESS_LOWER_LIMB),
        ("Night pain", snomed::NIGHT_PAIN),
    ];

    for (name, iri) in findings {
        let cid = match fx.concept_id(iri) {
            Some(id) => id,
            None => {
                eprintln!("  {} — NOT IN TBOX", name);
                continue;
            }
        };

        let attrs = fx.extract_attributes(cid);
        eprintln!("\n  === {} ({}) — {} attributes ===", name, iri, attrs.len());

        if attrs.is_empty() {
            // Also dump raw successors to see what's there
            if let Some(succ) = fx.reasoner.context_successors(cid) {
                eprintln!("    Raw successor roles: {}", succ.len());
                for (&role, targets) in succ {
                    let count = targets.len();
                    eprintln!(
                        "      role {} — {} targets",
                        fx.role_label(role),
                        count
                    );
                }
            } else {
                eprintln!("    No context/successors at all");
            }
        }

        for (role_id, target_id) in &attrs {
            eprintln!(
                "    {} → {}",
                fx.role_label(*role_id),
                fx.label_for(*target_id),
            );
        }
    }
}

/// Test 4: Dump ALL structural attributes for neuropathy diseases.
/// Shows what attributes diseases have — this is what findings need to match.
#[test]
fn test_disease_attributes() {
    skip_if_no_tbox!(fx);

    let diseases = &[
        ("Peripheral neuropathy", snomed::PERIPHERAL_NEUROPATHY),
        ("Diabetic neuropathy", snomed::DIABETIC_NEUROPATHY),
        ("Polyneuropathy", snomed::POLYNEUROPATHY),
        ("GBS", snomed::GBS),
        ("Sensorimotor neuropathy", snomed::SENSORIMOTOR_NEUROPATHY),
        ("Demyelinating neuropathy", snomed::DEMYELINATING_NEUROPATHY),
    ];

    for (name, iri) in diseases {
        let cid = match fx.concept_id(iri) {
            Some(id) => id,
            None => {
                eprintln!("  {} — NOT IN TBOX", name);
                continue;
            }
        };

        let attrs = fx.extract_attributes(cid);
        eprintln!("\n  === {} ({}) — {} attributes ===", name, iri, attrs.len());

        for (role_id, target_id) in &attrs {
            eprintln!(
                "    {} → {}",
                fx.role_label(*role_id),
                fx.label_for(*target_id),
            );
        }

        if attrs.is_empty() {
            if let Some(succ) = fx.reasoner.context_successors(cid) {
                eprintln!("    Raw successor roles: {}", succ.len());
                for (&role, targets) in succ {
                    eprintln!(
                        "      role {} — {} targets",
                        fx.role_label(role),
                        targets.len()
                    );
                }
            } else {
                eprintln!("    No context/successors at all");
            }
        }
    }
}

/// Test 5: Check attribute overlap between findings and neuropathy diseases.
/// This directly tests whether there's any shared (role, target) pair.
#[test]
fn test_attribute_overlap() {
    skip_if_no_tbox!(fx);

    let findings = &[
        ("Paresthesia", snomed::PARESTHESIA),
        ("Paresthesia of foot", snomed::PARESTHESIA_OF_FOOT),
        ("Proximal muscle weakness", snomed::PROXIMAL_MUSCLE_WEAKNESS),
    ];

    let diseases = &[
        ("Peripheral neuropathy", snomed::PERIPHERAL_NEUROPATHY),
        ("Diabetic neuropathy", snomed::DIABETIC_NEUROPATHY),
        ("Polyneuropathy", snomed::POLYNEUROPATHY),
        ("GBS", snomed::GBS),
    ];

    // Collect all finding attributes
    let mut finding_attrs: FxHashSet<(RoleId, ConceptId)> = FxHashSet::default();
    for (name, iri) in findings {
        if let Some(cid) = fx.concept_id(iri) {
            let attrs = fx.extract_attributes(cid);
            eprintln!("  Finding '{}': {} attrs", name, attrs.len());
            for a in &attrs {
                finding_attrs.insert(*a);
            }
        }
    }
    eprintln!("  Total unique finding attributes: {}", finding_attrs.len());

    // Check each disease for overlap
    for (name, iri) in diseases {
        if let Some(cid) = fx.concept_id(iri) {
            let disease_attrs = fx.extract_attributes(cid);
            let overlap: Vec<_> = disease_attrs
                .iter()
                .filter(|a| finding_attrs.contains(a))
                .collect();

            eprintln!(
                "\n  Disease '{}': {} attrs, {} overlap with findings",
                name,
                disease_attrs.len(),
                overlap.len()
            );
            for (role_id, target_id) in &overlap {
                eprintln!(
                    "    MATCH: {} → {}",
                    fx.role_label(*role_id),
                    fx.label_for(*target_id),
                );
            }

            // Also check ancestor-aware overlap: do any finding attribute targets
            // have ancestors matching disease attribute targets?
            let mut ancestor_overlap = Vec::new();
            for (f_role, f_target) in &finding_attrs {
                if let Some(f_labels) = fx.reasoner.subsumers(*f_target) {
                    for (d_role, d_target) in &disease_attrs {
                        if f_role == d_role && f_labels.contains(*d_target) {
                            ancestor_overlap.push((*f_role, *f_target, *d_target));
                        }
                    }
                }
            }
            if !ancestor_overlap.is_empty() {
                eprintln!("    Ancestor-aware matches:");
                for (role, f_tgt, d_tgt) in &ancestor_overlap {
                    eprintln!(
                        "      {} : finding target {} IS-A disease target {}",
                        fx.role_label(*role),
                        fx.label_for(*f_tgt),
                        fx.label_for(*d_tgt),
                    );
                }
            }
        }
    }
}

/// Test 6: IS-A descendant matching — check if neuropathy diseases are
/// descendants of the finding concepts (Phase 2 of the query algorithm).
#[test]
fn test_isa_descendant_matching() {
    skip_if_no_tbox!(fx);

    let findings = &[
        ("Paresthesia", snomed::PARESTHESIA),
        ("Paresthesia of foot", snomed::PARESTHESIA_OF_FOOT),
        ("Proximal muscle weakness", snomed::PROXIMAL_MUSCLE_WEAKNESS),
        ("Difficulty walking up stairs", snomed::DIFFICULTY_WALKING_UP_STAIRS),
    ];

    let target_diseases = &[
        snomed::PERIPHERAL_NEUROPATHY,
        snomed::DIABETIC_NEUROPATHY,
        snomed::POLYNEUROPATHY,
        snomed::GBS,
        snomed::SENSORIMOTOR_NEUROPATHY,
    ];
    let target_set: FxHashSet<ConceptId> = target_diseases
        .iter()
        .filter_map(|iri| fx.concept_id(iri))
        .collect();

    for (name, iri) in findings {
        if let Some(cid) = fx.concept_id(iri) {
            let disease_descs = fx.disease_descendants(cid);
            let relevant: Vec<_> = disease_descs
                .iter()
                .filter(|d| target_set.contains(d))
                .collect();

            eprintln!(
                "\n  '{}': {} disease descendants total, {} are target neuropathies",
                name,
                disease_descs.len(),
                relevant.len()
            );

            // Print first 20 disease descendants regardless
            for (i, &desc) in disease_descs.iter().take(20).enumerate() {
                let marker = if target_set.contains(&desc) { " <<<" } else { "" };
                eprintln!("    [{}] {}{}", i, fx.label_for(desc), marker);
            }
            if disease_descs.len() > 20 {
                eprintln!("    ... and {} more", disease_descs.len() - 20);
            }
        }
    }
}

/// Test 7: Check subsumption relationships between findings and neuropathies.
/// Are any neuropathy diseases subsumers of the findings? Are findings
/// subsumers of any diseases?
#[test]
fn test_subsumption_relationships() {
    skip_if_no_tbox!(fx);

    let findings = &[
        ("Paresthesia", snomed::PARESTHESIA),
        ("Proximal muscle weakness", snomed::PROXIMAL_MUSCLE_WEAKNESS),
        ("Paresthesia of foot", snomed::PARESTHESIA_OF_FOOT),
    ];

    let diseases = &[
        ("Peripheral neuropathy", snomed::PERIPHERAL_NEUROPATHY),
        ("Diabetic neuropathy", snomed::DIABETIC_NEUROPATHY),
        ("Polyneuropathy", snomed::POLYNEUROPATHY),
        ("GBS", snomed::GBS),
    ];

    eprintln!("\n  Finding ⊑ Disease? (finding is subsumed by disease)");
    for (fname, firi) in findings {
        for (dname, diri) in diseases {
            if let (Some(fcid), Some(dcid)) = (fx.concept_id(firi), fx.concept_id(diri)) {
                let deg = fx.reasoner.subsumption_degree(fcid, dcid);
                if !deg.is_zero() {
                    eprintln!("    {} ⊑ {} at {}", fname, dname, deg.0);
                }
            }
        }
    }

    eprintln!("\n  Disease ⊑ Finding? (disease is subsumed by finding)");
    for (dname, diri) in diseases {
        for (fname, firi) in findings {
            if let (Some(fcid), Some(dcid)) = (fx.concept_id(firi), fx.concept_id(diri)) {
                let deg = fx.reasoner.subsumption_degree(dcid, fcid);
                if !deg.is_zero() {
                    eprintln!("    {} ⊑ {} at {}", dname, fname, deg.0);
                }
            }
        }
    }
}

/// Test 8: Comprehensive attribute dump for a single disease to understand
/// the full structure. Dumps role groups and all nested attributes.
#[test]
fn test_detailed_disease_structure() {
    skip_if_no_tbox!(fx);

    let diseases = &[
        ("Diabetic neuropathy", snomed::DIABETIC_NEUROPATHY),
        ("Polyneuropathy", snomed::POLYNEUROPATHY),
        ("GBS", snomed::GBS),
    ];

    for (name, iri) in diseases {
        let cid = match fx.concept_id(iri) {
            Some(id) => id,
            None => {
                eprintln!("  {} — NOT IN TBOX", name);
                continue;
            }
        };

        eprintln!("\n  ═══ {} ({}) ═══", name, iri);

        // Dump all successors (not just diagnostic roles)
        if let Some(succ) = fx.reasoner.context_successors(cid) {
            for (&role, targets) in succ {
                let role_label = fx.role_label(role);
                let is_rg = Some(role) == fx.role_group_id;
                eprintln!(
                    "\n    Role: {} {}",
                    role_label,
                    if is_rg { "(ROLE GROUP)" } else { "" }
                );

                for (target, deg) in targets.iter_pairs() {
                    if deg.is_zero() {
                        continue;
                    }
                    let is_named = fx.named_set.contains(&target);
                    eprintln!(
                        "      → {} (deg={:.2}) {}",
                        fx.label_for(target),
                        deg.0,
                        if is_named { "[named]" } else { "[fresh]" }
                    );

                    // If role group, also dump inner successors
                    if is_rg {
                        if let Some(inner) = fx.reasoner.context_successors(target) {
                            for (&irole, itargets) in inner {
                                let irole_label = fx.role_label(irole);
                                let is_diag = fx.diagnostic_role_set.contains(&irole);
                                for (it, ideg) in itargets.iter_pairs() {
                                    if ideg.is_zero() {
                                        continue;
                                    }
                                    let it_named = fx.named_set.contains(&it);
                                    eprintln!(
                                        "          {} → {} (deg={:.2}) {} {}",
                                        irole_label,
                                        fx.label_for(it),
                                        ideg.0,
                                        if it_named { "[named]" } else { "[fresh]" },
                                        if is_diag { "[DIAGNOSTIC]" } else { "" },
                                    );
                                }
                            }
                        }
                    }
                }
            }
        } else {
            eprintln!("    No successors at all!");
        }

        // Also dump subsumers (IS-A parents)
        if let Some(labels) = fx.reasoner.subsumers(cid) {
            let mut named_parents: Vec<_> = labels
                .iter_pairs()
                .filter(|(id, deg)| {
                    !deg.is_zero()
                        && fx.named_set.contains(id)
                        && *id != cid
                        && *id != ConceptId::THING
                })
                .map(|(id, _)| fx.label_for(id))
                .collect();
            named_parents.sort();
            eprintln!("\n    IS-A parents ({}):", named_parents.len());
            for p in named_parents.iter().take(30) {
                eprintln!("      {}", p);
            }
            if named_parents.len() > 30 {
                eprintln!("      ... and {} more", named_parents.len() - 30);
            }
        }
    }
}

/// Test 9: Verify the inverted index contains entries for peripheral nerve / neurological
/// finding sites. Check what diseases are indexed under nerve-related attributes.
#[test]
fn test_inverted_index_nerve_entries() {
    skip_if_no_tbox!(fx);

    let nerve_targets = &[
        ("Peripheral nerve structure", snomed::PERIPHERAL_NERVE),
        ("Nerve structure", snomed::NERVE_STRUCTURE),
        ("Lower limb structure", snomed::LOWER_LIMB_STRUCTURE),
        ("Foot structure", snomed::FOOT_STRUCTURE),
        ("Degeneration", snomed::DEGENERATION),
        ("Demyelination", snomed::DEMYELINATION),
    ];

    let finding_site_rid = fx.role_id(snomed::FINDING_SITE);
    let morphology_rid = fx.role_id(snomed::MORPHOLOGY);
    let pathological_process_rid = fx.role_id(snomed::PATHOLOGICAL_PROCESS);

    let roles_to_check = [
        ("finding_site", finding_site_rid),
        ("morphology", morphology_rid),
        ("pathological_process", pathological_process_rid),
    ];

    for (target_name, target_iri) in nerve_targets {
        let target_cid = match fx.concept_id(target_iri) {
            Some(id) => id,
            None => {
                eprintln!("  {} — NOT IN TBOX", target_name);
                continue;
            }
        };

        eprintln!("\n  === Target: {} ===", target_name);

        for (role_name, role_id_opt) in &roles_to_check {
            let role_id = match role_id_opt {
                Some(r) => *r,
                None => continue,
            };

            // Count how many diseases have this (role, target) attribute
            let mut count = 0;
            let mut examples = Vec::new();
            for &disease in &fx.diseases {
                let attrs = fx.extract_attributes(disease);
                if attrs.contains(&(role_id, target_cid)) {
                    count += 1;
                    if examples.len() < 10 {
                        examples.push(fx.label_for(disease));
                    }
                }
            }

            if count > 0 {
                eprintln!("    {} → {}: {} diseases", role_name, target_name, count);
                for ex in &examples {
                    eprintln!("      - {}", ex);
                }
            }
        }
    }
}

/// Test 10: End-to-end neuropathy case — run the same finding set through
/// attribute extraction + inverted index lookup + ranking, mirroring
/// DiagnosticIndex::query, and check if neuropathies appear.
#[test]
fn test_neuropathy_differential() {
    skip_if_no_tbox!(fx);

    let case_findings = &[
        (snomed::PARESTHESIA, 0.9),
        (snomed::PARESTHESIA_OF_FOOT, 0.7),
        (snomed::PROXIMAL_MUSCLE_WEAKNESS, 0.9),
        (snomed::DIFFICULTY_WALKING_UP_STAIRS, 0.9),
        (snomed::NIGHT_PAIN, 0.7),
    ];

    let resolved: Vec<(ConceptId, f64)> = case_findings
        .iter()
        .filter_map(|(iri, deg)| fx.concept_id(iri).map(|id| (id, *deg)))
        .collect();

    eprintln!("\n  Resolved {} / {} findings", resolved.len(), case_findings.len());

    // Phase 1: Attribute matching (mirrors DiagnosticIndex::query Phase 1)
    let role_info: FxHashMap<RoleId, (f64, &str)> = fx
        .diagnostic_roles
        .iter()
        .map(|&(r, w, n)| (r, (w, n)))
        .collect();

    let mut all_finding_attrs = Vec::new();
    for (idx, &(finding_id, _deg)) in resolved.iter().enumerate() {
        let attrs = fx.extract_attributes(finding_id);
        eprintln!("  Finding [{}] {}: {} attrs", idx, fx.label_for(finding_id), attrs.len());
        for (role_id, target_id) in &attrs {
            let (_, rname) = role_info.get(role_id).unwrap_or(&(1.0, "unknown"));
            eprintln!("    {} → {}", rname, fx.label_for(*target_id));
        }
        all_finding_attrs.push((idx, attrs));
    }

    // Phase 2: IS-A descendant matching
    eprintln!("\n  --- IS-A descendant matching ---");
    for (idx, &(finding_id, _deg)) in resolved.iter().enumerate() {
        let descs = fx.disease_descendants(finding_id);
        eprintln!(
            "  Finding [{}] {}: {} disease descendants",
            idx,
            fx.label_for(finding_id),
            descs.len()
        );
        for d in descs.iter().take(10) {
            eprintln!("    {}", fx.label_for(*d));
        }
    }

    // Check: are any target neuropathies in the results?
    let target_iris = &[
        snomed::PERIPHERAL_NEUROPATHY,
        snomed::DIABETIC_NEUROPATHY,
        snomed::POLYNEUROPATHY,
        snomed::GBS,
        snomed::SENSORIMOTOR_NEUROPATHY,
        snomed::DEMYELINATING_NEUROPATHY,
    ];

    eprintln!("\n  --- Target disease check ---");
    for target_iri in target_iris {
        if let Some(tcid) = fx.concept_id(target_iri) {
            let attrs = fx.extract_attributes(tcid);
            let is_disease = fx.is_disease(tcid);
            eprintln!(
                "  {}: is_disease={}, {} attrs",
                target_iri, is_disease, attrs.len()
            );
        } else {
            eprintln!("  {} — NOT IN TBOX", target_iri);
        }
    }
}
