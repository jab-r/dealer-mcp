use serde_json::{json, Value};

use crate::state::DealerState;

/// Build a JSON object for a concept IRI, including label if available.
fn concept_json(state: &DealerState, iri: &str, degree: f64) -> Value {
    let mut v = json!({ "iri": iri, "degree": degree });
    if let Some(label) = state.label_for(iri) {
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
            "description": "Intersection-based differential diagnosis. For each asserted finding, queries UMLS disease associations, then ranks diseases by how many findings link to them (hit_count) and the sum of finding degrees (score). A disease matching 4/5 findings ranks above one matching 1/5. Returns ranked diseases with labels, hit counts, scores, and which findings provided the evidence.",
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
                        "description": "The findings to diagnose from (same as what was passed to add_findings)"
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Max diseases to return (default: 30)"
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
    state: &mut DealerState,
) -> Result<Value, String> {
    match name {
        "link_terms" => tool_link_terms(args, state),
        "add_findings" => tool_add_findings(args, state),
        "add_relationship" => tool_add_relationship(args, state),
        "add_role" => tool_add_role(args, state),
        "diagnose" => tool_diagnose(args, state),
        "get_labels" => tool_get_labels(args, state),
        "reset_patient" => tool_reset_patient(state),
        _ => Err(format!("unknown tool: {name}")),
    }
}

// ────────────────────────────── tool implementations ──────────────────────────

fn tool_link_terms(args: &Value, state: &mut DealerState) -> Result<Value, String> {
    let linker = state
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

fn tool_add_findings(args: &Value, state: &mut DealerState) -> Result<Value, String> {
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

        match state.add_class_assertion(iri, patient_id, degree) {
            Ok(()) => added += 1,
            Err(e) => errors.push(json!({ "iri": iri, "error": e })),
        }
    }

    Ok(json!({
        "added": added,
        "errors": errors
    }))
}

fn tool_add_relationship(args: &Value, state: &mut DealerState) -> Result<Value, String> {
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

    state.add_property_assertion(property_iri, source_id, target_id, degree)?;
    Ok(json!({ "ok": true }))
}

fn tool_add_role(args: &Value, state: &mut DealerState) -> Result<Value, String> {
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

    state.add_concept_role(patient_id, role_iri, concept_iri, degree)?;
    Ok(json!({ "ok": true }))
}

fn tool_diagnose(args: &Value, state: &DealerState) -> Result<Value, String> {
    let findings_arr = args
        .get("findings")
        .and_then(|v| v.as_array())
        .ok_or("missing 'findings' array")?;
    let max_results = args
        .get("max_results")
        .and_then(|v| v.as_u64())
        .unwrap_or(30) as usize;

    let findings: Vec<(String, f64)> = findings_arr
        .iter()
        .filter_map(|f| {
            let iri = f.get("iri")?.as_str()?.to_string();
            let degree = f.get("degree")?.as_f64()?;
            Some((iri, degree))
        })
        .collect();

    let results = state.differential(&findings);
    let total = results.len();

    let diagnoses: Vec<Value> = results
        .into_iter()
        .take(max_results)
        .map(|entry| {
            let evidence: Vec<Value> = entry.evidence
                .iter()
                .map(|(role_iri, finding_iri)| {
                    let role_name = role_iri
                        .rsplit_once('#')
                        .map(|(_, f)| f)
                        .unwrap_or(role_iri);
                    let finding_label = state.label_for(finding_iri);
                    let mut v = json!({
                        "relationship": role_name,
                        "finding_iri": finding_iri,
                    });
                    if let Some(l) = finding_label {
                        v["finding"] = json!(l);
                    }
                    v
                })
                .collect();
            // Deduplicate descendant diseases
            let mut seen_diseases = std::collections::HashSet::new();
            let diseases: Vec<Value> = entry.descendant_diseases.iter()
                .filter(|(iri, _)| seen_diseases.insert(iri.clone()))
                .map(|(iri, label)| json!({ "iri": iri, "label": label }))
                .collect();

            let mut v = json!({
                "iri": entry.iri,
                "hit_count": entry.hit_count,
                "score": entry.score,
                "evidence": evidence,
                "via_diseases": diseases,
            });
            if let Some(ref l) = entry.label {
                v["label"] = json!(l);
            }
            v
        })
        .collect();

    let num_findings = findings.len();
    Ok(json!({
        "diagnoses": diagnoses,
        "total_candidates": total,
        "num_findings": num_findings,
    }))
}

fn tool_get_labels(args: &Value, state: &DealerState) -> Result<Value, String> {
    let patient_id = args
        .get("patient_id")
        .and_then(|v| v.as_str())
        .ok_or("missing 'patient_id'")?;
    let min_degree = args
        .get("min_degree")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);

    let labels = state
        .individual_labels(patient_id)
        .ok_or("individual not found or has no labels")?;

    let filtered: Vec<Value> = labels
        .into_iter()
        .filter(|(_, deg)| *deg >= min_degree)
        .map(|(iri, deg)| concept_json(state, &iri, deg))
        .collect();

    Ok(json!({
        "labels": filtered,
        "count": filtered.len(),
    }))
}

fn tool_reset_patient(state: &mut DealerState) -> Result<Value, String> {
    state.reset_patient()?;
    Ok(json!({ "ok": true }))
}
