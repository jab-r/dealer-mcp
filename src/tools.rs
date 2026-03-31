use serde_json::{json, Value};

use crate::state::DealerState;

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
            "name": "diagnose",
            "description": "Run Bayesian differential diagnosis for a patient. Returns ranked diagnoses with posterior probabilities, suggested next questions (value of information), and diagnostic entropy. Lower entropy = more diagnostic certainty. Higher VOI = more informative question to ask next.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "patient_id": {
                        "type": "string",
                        "description": "Patient/encounter identifier"
                    },
                    "max_diagnoses": {
                        "type": "integer",
                        "description": "Max diagnoses to return (default: 10)"
                    },
                    "max_questions": {
                        "type": "integer",
                        "description": "Max next-questions to return (default: 5)"
                    }
                },
                "required": ["patient_id"]
            }
        },
        {
            "name": "get_labels",
            "description": "Get raw fuzzy inferred labels for a patient (without Bayesian inference). Returns all concepts the reasoner inferred for this individual, sorted by degree descending. Faster than diagnose but no probabilistic ranking or VOI.",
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
            "name": "update_evidence",
            "description": "Update the evidence set for the current diagnostic session. Use this to add newly confirmed findings or rule out absent findings, then call diagnose again to get updated posteriors and next questions.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "positive": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "iri": { "type": "string" },
                                "degree": { "type": "number" }
                            },
                            "required": ["iri", "degree"]
                        },
                        "description": "Findings confirmed present (IRI + degree)"
                    },
                    "ruled_out": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Concept IRIs explicitly ruled out by clinician"
                    }
                }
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
        "diagnose" => tool_diagnose(args, state),
        "get_labels" => tool_get_labels(args, state),
        "update_evidence" => tool_update_evidence(args, state),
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

fn tool_diagnose(args: &Value, state: &mut DealerState) -> Result<Value, String> {
    let patient_id = args
        .get("patient_id")
        .and_then(|v| v.as_str())
        .ok_or("missing 'patient_id'")?;
    let max_dx = args
        .get("max_diagnoses")
        .and_then(|v| v.as_u64())
        .unwrap_or(10) as usize;
    let max_q = args
        .get("max_questions")
        .and_then(|v| v.as_u64())
        .unwrap_or(5) as usize;

    // Build evidence from individual labels if not already set.
    if state.evidence.is_none() {
        state.evidence_from_individual(patient_id)?;
    }

    let diagnostics = state
        .diagnostics
        .as_ref()
        .ok_or("Bayesian diagnostics not available")?;
    let evidence = state.evidence.as_ref().unwrap();
    let result = diagnostics.differential_with_voi(evidence);

    let diagnoses: Vec<Value> = result
        .posteriors
        .iter()
        .take(max_dx)
        .filter_map(|(cid, prob)| {
            state
                .resolve_iri(*cid)
                .map(|iri| json!({ "iri": iri, "probability": prob }))
        })
        .collect();

    let next_questions: Vec<Value> = result
        .voi
        .iter()
        .take(max_q)
        .filter_map(|(cid, voi)| {
            state
                .resolve_iri(*cid)
                .map(|iri| json!({ "iri": iri, "information_value": voi }))
        })
        .collect();

    Ok(json!({
        "diagnoses": diagnoses,
        "next_questions": next_questions,
        "entropy": result.entropy,
        "diagnosis_count": result.posteriors.len(),
        "unobserved_count": result.voi.len()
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
        .map(|(iri, deg)| json!({ "iri": iri, "degree": deg }))
        .collect();

    Ok(json!({
        "labels": filtered,
        "count": filtered.len()
    }))
}

fn tool_update_evidence(args: &Value, state: &mut DealerState) -> Result<Value, String> {
    let mut added = 0u32;
    let mut ruled_out = 0u32;

    if let Some(positives) = args.get("positive").and_then(|v| v.as_array()) {
        for p in positives {
            let iri = p.get("iri").and_then(|v| v.as_str()).unwrap_or("");
            let degree = p.get("degree").and_then(|v| v.as_f64()).unwrap_or(1.0);
            state.evidence_add_positive(iri, degree)?;
            added += 1;
        }
    }

    if let Some(negatives) = args.get("ruled_out").and_then(|v| v.as_array()) {
        for n in negatives {
            if let Some(iri) = n.as_str() {
                state.evidence_rule_out(iri)?;
                ruled_out += 1;
            }
        }
    }

    Ok(json!({
        "positive_added": added,
        "ruled_out": ruled_out
    }))
}

fn tool_reset_patient(state: &mut DealerState) -> Result<Value, String> {
    state.reset_patient();
    Ok(json!({ "ok": true }))
}
