use serde_json::{json, Value};

use crate::state::DealerSession;
use crate::tools;

/// Handle a JSON-RPC 2.0 request and return a response.
pub fn handle_request(request: &Value, session: &mut DealerSession) -> Value {
    let id = request.get("id").cloned().unwrap_or(Value::Null);
    let method = request
        .get("method")
        .and_then(|m| m.as_str())
        .unwrap_or("");

    match method {
        "initialize" => initialize_response(id, request),
        "notifications/initialized" => Value::Null,
        "tools/list" => tools_list_response(id),
        "tools/call" => tools_call_response(id, request, session),
        "ping" => json!({ "jsonrpc": "2.0", "id": id, "result": {} }),
        _ => error_response(id, -32601, &format!("unknown method: {method}")),
    }
}

/// Handle protocol messages that don't require a loaded session.
/// Used while the background loader is still running.
pub fn handle_request_no_session(request: &Value) -> Value {
    let id = request.get("id").cloned().unwrap_or(Value::Null);
    let method = request
        .get("method")
        .and_then(|m| m.as_str())
        .unwrap_or("");

    match method {
        "initialize" => initialize_response(id, request),
        "notifications/initialized" => Value::Null,
        "tools/list" => tools_list_response(id),
        "ping" => json!({ "jsonrpc": "2.0", "id": id, "result": {} }),
        _ => error_response(id, -32601, &format!("unknown method: {method}")),
    }
}

pub fn error_response(id: Value, code: i64, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": { "code": code, "message": message }
    })
}

fn initialize_response(id: Value, request: &Value) -> Value {
    let _protocol_version = request
        .pointer("/params/protocolVersion")
        .and_then(|v| v.as_str())
        .unwrap_or("2025-03-26");

    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": {
            "protocolVersion": "2025-03-26",
            "capabilities": {
                "tools": {}
            },
            "serverInfo": {
                "name": "dealer-mcp",
                "version": env!("CARGO_PKG_VERSION")
            },
            "instructions": DIAGNOSTIC_INSTRUCTIONS
        }
    })
}

/// Workflow instructions sent to LLM clients via the MCP initialize response.
/// Guides the LLM through the Bayesian diagnostic pipeline step by step.
const DIAGNOSTIC_INSTRUCTIONS: &str = "\
DEALER Clinical Diagnostic Workflow

You are connected to DEALER, a clinical reasoning engine that grounds findings in \
SNOMED CT and provides prevalence data for Bayesian diagnosis. Follow this workflow \
for each patient encounter:

1. reset_patient — Clear the reasoner before each new encounter.

2. link_terms — Extract clinical findings from the patient description (symptoms, \
   signs, demographics, medications) and map them to SNOMED IRIs. Include age, sex, \
   and relevant medications as separate terms.

3. add_findings — Assert each linked finding (IRI + degree 0.0-1.0) into the reasoner. \
   Use degree=1.0 for clearly present findings, lower values for uncertain ones.

4. Generate candidate diagnoses — Using your medical knowledge and the linked findings, \
   propose 5-10 candidate diagnoses with a likelihood estimate (0.0-1.0) for each. \
   The likelihood represents P(findings | disease): how well the full symptom pattern \
   fits each disease.

5. link_terms — Ground each candidate diagnosis name to a SNOMED IRI.

6. lookup_prevalence — Get prevalence (per 100K) for each candidate diagnosis IRI. \
   The returned 'prior' field is the base-rate probability.

7. Compute ranked differential — For each candidate, calculate: \
   posterior ∝ likelihood × prior. Normalize so posteriors sum to 1. \
   Present a ranked table with columns: Diagnosis, Likelihood, Prior, Posterior.

8. pubmed_search — Generate PubMed evidence URLs for the top finding↔diagnosis \
   associations so the clinician can review the literature.

9. retrieve_guidelines — Pass the top 5-10 diagnosis IRIs (from step 7) with their \
   posterior probabilities, plus a clinical_context string summarizing the patient \
   (e.g., \"68F, dyspnea, BNP 1200, EF 25%, top Dx: HFrEF 0.92, HHD 0.06\"). \
   The tool returns ranked guideline chunks, each with: text, source, section, \
   recommendation_class (I/IIa/IIb/III), evidence_level (A/B-R/B-NR/C-LD/C-EO), \
   and score. If guidelines are not loaded the tool returns an error — skip this \
   step and proceed to step 10.

10. Present the ranked differential with:
   - The diagnosis table from step 7 (Diagnosis, Likelihood, Prior, Posterior).
   - PubMed evidence links from step 8.
   - Treatment recommendations from step 9 guideline passages. Cite specific \
     sources and sections with recommendation class and evidence level \
     (e.g., \"Per AHA/ACC 2022 §7.3.1, Class I, LOE A: ...\"). \
     Distinguish published guidelines from institutional protocols \
     ([INSTITUTION] prefix in source). Prioritize Class I recommendations.

Important notes:
- The LLM provides the medical knowledge (which findings suggest which diagnoses). \
  SNOMED provides structural classification; prevalence data provides Bayesian priors.
- Always call lookup_prevalence and compute explicit posteriors — do not skip the \
  Bayesian step or rely on qualitative reasoning alone.
- When new findings are reported, call link_terms + add_findings for them, regenerate \
  candidates with updated likelihoods, re-lookup prevalence, and recompute posteriors.
- The 'diagnose' tool uses a pre-built Bayes network (requires --bayes flag) and is \
  an alternative to the LLM-driven pipeline above. If it returns an error, use the \
  LLM pipeline (steps 4-7).
";

fn tools_list_response(id: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": {
            "tools": tools::tool_definitions()
        }
    })
}

fn tools_call_response(id: Value, request: &Value, session: &mut DealerSession) -> Value {
    let tool_name = request
        .pointer("/params/name")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let arguments = request
        .pointer("/params/arguments")
        .cloned()
        .unwrap_or(json!({}));

    let result = tools::call_tool(tool_name, &arguments, session);

    match result {
        Ok(content) => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "content": [{
                    "type": "text",
                    "text": serde_json::to_string_pretty(&content).unwrap_or_default()
                }]
            }
        }),
        Err(e) => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "content": [{
                    "type": "text",
                    "text": e
                }],
                "isError": true
            }
        }),
    }
}
