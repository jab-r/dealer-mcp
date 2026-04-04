use dealer_bayes::EvidenceSet;
use dealer_core::degree::Degree;
use serde_json::{json, Value};

use crate::state::DealerSession;

/// Build a JSON object for a concept IRI, including label if available.
fn concept_json(session: &DealerSession, iri: &str, degree: f64) -> Value {
    let mut v = json!({ "iri": iri, "degree": degree });
    if let Some(label) = session.label_for(iri) {
        v["label"] = json!(label);
    }
    v
}

/// Return MCP tool definitions for tools/list.
pub fn tool_definitions() -> Value {
    json!([
        {
            "name": "link_terms",
            "description": "Map clinical terms (free text) to SNOMED CT concept IRIs via SapBERT embedding similarity. Returns linked IRIs with similarity scores and any unmapped terms. Use this to convert extracted clinical findings into ontology concepts before adding them as findings.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "terms": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Clinical terms to link (e.g. [\"chest pain\", \"shortness of breath\"])"
                    }
                },
                "required": ["terms"]
            }
        },
        {
            "name": "add_findings",
            "description": "Assert clinical findings (class assertions) into the reasoner for a patient. Each finding is a SNOMED IRI + fuzzy degree. The reasoner re-saturates incrementally after each assertion. Call link_terms first to get IRIs from free text.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "patient_id": {
                        "type": "string",
                        "description": "Patient/encounter identifier (e.g. \"patient:42\")"
                    },
                    "findings": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "iri": { "type": "string", "description": "SNOMED concept IRI" },
                                "degree": { "type": "number", "description": "Fuzzy degree 0.0-1.0 (confidence/severity)" }
                            },
                            "required": ["iri", "degree"]
                        },
                        "description": "Findings to assert"
                    }
                },
                "required": ["patient_id", "findings"]
            }
        },
        {
            "name": "add_relationship",
            "description": "Assert a property (role) relationship between two individuals. The property IRI must exist in the TBox (e.g. SNOMED relationship types). Individuals are auto-created.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "property_iri": { "type": "string", "description": "Object property IRI (e.g. findingSite)" },
                    "source_id": { "type": "string", "description": "Source individual IRI" },
                    "target_id": { "type": "string", "description": "Target individual IRI" },
                    "degree": { "type": "number", "description": "Fuzzy degree 0.0-1.0" }
                },
                "required": ["property_iri", "source_id", "target_id", "degree"]
            }
        },
        {
            "name": "add_role",
            "description": "Assert a SNOMED role on a patient's finding, wrapped in a role group. This triggers EL++ classification through SNOMED's defined concepts. E.g., findingSite(363698007) = Left upper limb structure(80768000).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "patient_id": {
                        "type": "string",
                        "description": "Patient/encounter identifier"
                    },
                    "role_iri": {
                        "type": "string",
                        "description": "SNOMED attribute IRI (e.g. http://snomed.info/id/363698007 for findingSite)"
                    },
                    "concept_iri": {
                        "type": "string",
                        "description": "Target concept IRI (e.g. http://snomed.info/id/80768000 for Left upper limb structure)"
                    },
                    "degree": {
                        "type": "number",
                        "description": "Fuzzy degree 0.0-1.0"
                    }
                },
                "required": ["patient_id", "role_iri", "concept_iri", "degree"]
            }
        },
        {
            "name": "diagnose",
            "description": "Bayesian differential diagnosis. Takes positive findings (IRI + degree) and optionally ruled-out findings. Returns posterior probabilities for diseases via variable elimination over a pre-built SNOMED Bayes network. Use this as the primary diagnostic tool after add_findings.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "findings": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "iri": { "type": "string", "description": "SNOMED concept IRI" },
                                "degree": { "type": "number", "description": "Fuzzy degree 0.0-1.0" }
                            },
                            "required": ["iri", "degree"]
                        },
                        "description": "Positive findings with fuzzy degrees"
                    },
                    "ruled_out": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "IRIs of findings explicitly assessed as absent"
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Max diseases to return (default: 30)"
                    },
                    "include_voi": {
                        "type": "boolean",
                        "description": "Include value-of-information analysis: which unobserved findings would most reduce diagnostic uncertainty (default: false)"
                    }
                },
                "required": ["findings"]
            }
        },
        {
            "name": "get_labels",
            "description": "Get inferred SNOMED hierarchy labels for a patient. Returns concepts the patient is classified under via EL++ subsumption (IS-A parents). Use 'diagnose' for differential diagnosis.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "patient_id": {
                        "type": "string",
                        "description": "Patient/encounter identifier"
                    },
                    "min_degree": {
                        "type": "number",
                        "description": "Minimum degree threshold (default: 0.0)"
                    }
                },
                "required": ["patient_id"]
            }
        },
        {
            "name": "lookup_prevalence",
            "description": "Look up disease prevalence (per 100K population) for SNOMED concept IRIs. Use this after generating candidate diagnoses to compute Bayesian posteriors: posterior ∝ likelihood × prevalence. Returns prevalence data and a normalized prior probability for each IRI.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "iris": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "SNOMED concept IRIs to look up prevalence for"
                    }
                },
                "required": ["iris"]
            }
        },
        {
            "name": "pubmed_search",
            "description": "Generate PubMed search URLs for finding↔diagnosis associations. For each pair of clinical terms, constructs a PubMed MeSH search URL. Use this after generating a differential diagnosis to provide evidence links the clinician can review.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "pairs": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "finding": { "type": "string", "description": "Clinical finding term (e.g. 'Paresthesia')" },
                                "diagnosis": { "type": "string", "description": "Diagnosis term (e.g. 'Polyneuropathy')" }
                            },
                            "required": ["finding", "diagnosis"]
                        },
                        "description": "Finding-diagnosis pairs to search PubMed for"
                    }
                },
                "required": ["pairs"]
            }
        },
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
        },
        {
            "name": "reset_patient",
            "description": "Reset the reasoner to its TBox-only state, discarding all patient findings and evidence. Call this between patients or to start a fresh encounter.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        }
    ])
}

/// Dispatch a tool call to its handler.
pub fn call_tool(
    name: &str,
    args: &Value,
    session: &mut DealerSession,
) -> Result<Value, String> {
    match name {
        "link_terms" => tool_link_terms(args, session),
        "add_findings" => tool_add_findings(args, session),
        "add_relationship" => tool_add_relationship(args, session),
        "add_role" => tool_add_role(args, session),
        "diagnose" => tool_diagnose(args, session),
        "get_labels" => tool_get_labels(args, session),
        "lookup_prevalence" => tool_lookup_prevalence(args, session),
        "pubmed_search" => tool_pubmed_search(args),
        "retrieve_guidelines" => tool_retrieve_guidelines(args, session),
        "reset_patient" => tool_reset_patient(session),
        _ => Err(format!("unknown tool: {name}")),
    }
}

// ────────────────────────────── tool implementations ──────────────────────────

fn tool_link_terms(args: &Value, session: &mut DealerSession) -> Result<Value, String> {
    let linker = session
        .shared
        .linker
        .as_ref()
        .ok_or("concept linker not loaded (server started without --model/--tokenizer/--index)")?;

    let terms: Vec<&str> = args
        .get("terms")
        .and_then(|v| v.as_array())
        .ok_or("missing 'terms' array")?
        .iter()
        .filter_map(|v| v.as_str())
        .collect();

    let result = linker
        .link_terms(&terms)
        .map_err(|e| format!("linking failed: {e}"))?;

    let linked: Vec<Value> = result
        .linked
        .iter()
        .map(|l| {
            json!({
                "term": l.term,
                "iri": l.iri,
                "label": l.label,
                "similarity": l.similarity
            })
        })
        .collect();

    let unmapped: Vec<Value> = result
        .unmapped
        .iter()
        .map(|u| {
            let mut v = json!({ "term": u.term });
            if let Some((ref iri, sim)) = u.best_match {
                v["best_match_iri"] = json!(iri);
                v["best_match_similarity"] = json!(sim);
            }
            v
        })
        .collect();

    Ok(json!({
        "linked": linked,
        "unmapped": unmapped,
        "linked_count": linked.len(),
        "unmapped_count": unmapped.len()
    }))
}

fn tool_add_findings(args: &Value, session: &mut DealerSession) -> Result<Value, String> {
    let patient_id = args
        .get("patient_id")
        .and_then(|v| v.as_str())
        .ok_or("missing 'patient_id'")?;

    let findings = args
        .get("findings")
        .and_then(|v| v.as_array())
        .ok_or("missing 'findings' array")?;

    let mut added = 0u32;
    let mut errors = Vec::new();

    for f in findings {
        let iri = f.get("iri").and_then(|v| v.as_str()).unwrap_or("");
        let degree = f.get("degree").and_then(|v| v.as_f64()).unwrap_or(1.0);

        match session.add_class_assertion(iri, patient_id, degree) {
            Ok(()) => added += 1,
            Err(e) => errors.push(json!({ "iri": iri, "error": e })),
        }
    }

    Ok(json!({
        "added": added,
        "errors": errors
    }))
}

fn tool_add_relationship(args: &Value, session: &mut DealerSession) -> Result<Value, String> {
    let property_iri = args
        .get("property_iri")
        .and_then(|v| v.as_str())
        .ok_or("missing 'property_iri'")?;
    let source_id = args
        .get("source_id")
        .and_then(|v| v.as_str())
        .ok_or("missing 'source_id'")?;
    let target_id = args
        .get("target_id")
        .and_then(|v| v.as_str())
        .ok_or("missing 'target_id'")?;
    let degree = args
        .get("degree")
        .and_then(|v| v.as_f64())
        .unwrap_or(1.0);

    session.add_property_assertion(property_iri, source_id, target_id, degree)?;
    Ok(json!({ "ok": true }))
}

fn tool_add_role(args: &Value, session: &mut DealerSession) -> Result<Value, String> {
    let patient_id = args
        .get("patient_id")
        .and_then(|v| v.as_str())
        .ok_or("missing 'patient_id'")?;
    let role_iri = args
        .get("role_iri")
        .and_then(|v| v.as_str())
        .ok_or("missing 'role_iri'")?;
    let concept_iri = args
        .get("concept_iri")
        .and_then(|v| v.as_str())
        .ok_or("missing 'concept_iri'")?;
    let degree = args
        .get("degree")
        .and_then(|v| v.as_f64())
        .unwrap_or(1.0);

    session.add_concept_role(patient_id, role_iri, concept_iri, degree)?;
    Ok(json!({ "ok": true }))
}

fn tool_diagnose(args: &Value, session: &DealerSession) -> Result<Value, String> {
    let bayes = session
        .shared
        .bayes
        .as_ref()
        .ok_or("Bayes network not loaded (server started without --bayes)")?;

    let findings_arr = args
        .get("findings")
        .and_then(|v| v.as_array())
        .ok_or("missing 'findings' array")?;
    let max_results = args
        .get("max_results")
        .and_then(|v| v.as_u64())
        .unwrap_or(30) as usize;
    let include_voi = args
        .get("include_voi")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    // Build EvidenceSet from findings
    let mut evidence = EvidenceSet::empty();
    for f in findings_arr {
        let iri = f.get("iri").and_then(|v| v.as_str()).unwrap_or("");
        let degree = f.get("degree").and_then(|v| v.as_f64()).unwrap_or(0.0);
        if let Some(&cid) = session.shared.concept_map.get(iri) {
            evidence.positive.insert(cid, Degree::new(degree));
        }
    }

    // Rule out explicitly absent findings
    if let Some(ruled_out) = args.get("ruled_out").and_then(|v| v.as_array()) {
        for item in ruled_out {
            if let Some(iri) = item.as_str() {
                if let Some(&cid) = session.shared.concept_map.get(iri) {
                    evidence.rule_out(cid);
                }
            }
        }
    }

    if include_voi {
        let result = bayes.differential_with_voi(&evidence);

        let diagnoses: Vec<Value> = result
            .posteriors
            .iter()
            .take(max_results)
            .filter_map(|&(cid, posterior)| {
                let iri = session.resolve_iri(cid)?;
                let mut v = json!({
                    "iri": iri,
                    "posterior": (posterior * 10000.0).round() / 10000.0,
                });
                if let Some(label) = session.label_for(iri) {
                    v["label"] = json!(label);
                }
                Some(v)
            })
            .collect();

        let next_tests: Vec<Value> = result
            .voi
            .iter()
            .take(10)
            .filter_map(|&(cid, info_gain)| {
                let iri = session.resolve_iri(cid)?;
                let mut v = json!({
                    "iri": iri,
                    "information_gain": (info_gain * 10000.0).round() / 10000.0,
                });
                if let Some(label) = session.label_for(iri) {
                    v["label"] = json!(label);
                }
                Some(v)
            })
            .collect();

        Ok(json!({
            "diagnoses": diagnoses,
            "entropy": (result.entropy * 1000.0).round() / 1000.0,
            "next_best_tests": next_tests,
        }))
    } else {
        let posteriors = bayes.differential(&evidence);

        let diagnoses: Vec<Value> = posteriors
            .iter()
            .take(max_results)
            .filter_map(|&(cid, posterior)| {
                let iri = session.resolve_iri(cid)?;
                let mut v = json!({
                    "iri": iri,
                    "posterior": (posterior * 10000.0).round() / 10000.0,
                });
                if let Some(label) = session.label_for(iri) {
                    v["label"] = json!(label);
                }
                Some(v)
            })
            .collect();

        Ok(json!({
            "diagnoses": diagnoses,
        }))
    }
}

fn tool_get_labels(args: &Value, session: &DealerSession) -> Result<Value, String> {
    let patient_id = args
        .get("patient_id")
        .and_then(|v| v.as_str())
        .ok_or("missing 'patient_id'")?;
    let min_degree = args
        .get("min_degree")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);

    let labels = session
        .individual_labels(patient_id)
        .ok_or("individual not found or has no labels")?;

    let filtered: Vec<Value> = labels
        .into_iter()
        .filter(|(_, deg)| *deg >= min_degree)
        .map(|(iri, deg)| concept_json(session, &iri, deg))
        .collect();

    Ok(json!({
        "labels": filtered,
        "count": filtered.len(),
    }))
}

fn tool_lookup_prevalence(args: &Value, session: &DealerSession) -> Result<Value, String> {
    if session.shared.prevalence_map.is_empty() {
        return Err("prevalence data not loaded (server started without --prevalence)".into());
    }

    let iris = args
        .get("iris")
        .and_then(|v| v.as_array())
        .ok_or("missing 'iris' array")?;

    let mut prevalences = Vec::new();
    let mut not_found = Vec::new();

    for iri_val in iris {
        let iri = iri_val.as_str().ok_or("iris must be strings")?;
        if let Some(&per_100k) = session.shared.prevalence_map.get(iri) {
            let prior = (per_100k / 100_000.0).clamp(1e-7, 0.5);
            let mut v = json!({
                "iri": iri,
                "prevalence_per_100k": per_100k,
                "prior": (prior * 1_000_000.0).round() / 1_000_000.0,
            });
            if let Some(label) = session.label_for(iri) {
                v["label"] = json!(label);
            }
            prevalences.push(v);
        } else {
            not_found.push(json!(iri));
        }
    }

    Ok(json!({
        "prevalences": prevalences,
        "not_found": not_found,
    }))
}

fn tool_pubmed_search(args: &Value) -> Result<Value, String> {
    let pairs = args
        .get("pairs")
        .and_then(|v| v.as_array())
        .ok_or("missing 'pairs' array")?;

    let mut results = Vec::new();

    for pair in pairs {
        let finding = pair
            .get("finding")
            .and_then(|v| v.as_str())
            .ok_or("each pair needs 'finding'")?;
        let diagnosis = pair
            .get("diagnosis")
            .and_then(|v| v.as_str())
            .ok_or("each pair needs 'diagnosis'")?;

        // URL-encode the MeSH search query
        let query = format!(
            "\"{}\"[Title/Abstract] AND \"{}\"[Title/Abstract]",
            finding, diagnosis
        );
        let encoded = query
            .replace(' ', "+")
            .replace('"', "%22")
            .replace('[', "%5B")
            .replace(']', "%5D")
            .replace('/', "%2F");
        let url = format!("https://pubmed.ncbi.nlm.nih.gov/?term={}", encoded);

        results.push(json!({
            "finding": finding,
            "diagnosis": diagnosis,
            "pubmed_url": url,
        }));
    }

    Ok(json!({ "results": results }))
}

fn tool_retrieve_guidelines(args: &Value, session: &DealerSession) -> Result<Value, String> {
    let store = session
        .shared
        .guidelines
        .as_ref()
        .ok_or("Guidelines not loaded — provide --guideline-index, --guideline-model, --guideline-tokenizer")?;

    let iris: Vec<String> = serde_json::from_value(
        args.get("concept_iris").cloned().unwrap_or_default(),
    )
    .map_err(|e| format!("invalid concept_iris: {e}"))?;

    let posteriors: Vec<f64> = serde_json::from_value(
        args.get("posteriors").cloned().unwrap_or_default(),
    )
    .map_err(|e| format!("invalid posteriors: {e}"))?;

    if iris.len() != posteriors.len() {
        return Err("concept_iris and posteriors must have the same length".into());
    }

    let context = args
        .get("clinical_context")
        .and_then(|v| v.as_str())
        .unwrap_or("");

    let max_results = args
        .get("max_results")
        .and_then(|v| v.as_u64())
        .unwrap_or(10) as usize;

    let pairs: Vec<(String, f64)> = iris.into_iter().zip(posteriors).collect();

    let results = store
        .retrieve_for_differential(&pairs, context, max_results)
        .map_err(|e| e.to_string())?;

    serde_json::to_value(&results).map_err(|e| e.to_string())
}

fn tool_reset_patient(session: &mut DealerSession) -> Result<Value, String> {
    session.reset_patient()?;
    Ok(json!({ "ok": true }))
}
