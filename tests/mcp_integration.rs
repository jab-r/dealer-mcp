//! MCP protocol integration test.
//!
//! Spawns the dealer-mcp binary, sends JSON-RPC messages over stdin/stdout,
//! and verifies the full clinical workflow:
//!   link_terms → add_findings → diagnose → get_labels
//!
//! Run with:
//!   cargo build --release && cargo test --test mcp_integration -- --nocapture
//!
//! Requires the release binary and model files to exist (see .mcp.json).

use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};


/// Path configuration — mirrors .mcp.json
const BINARY: &str = "./target/release/dealer-mcp";
const TBOX: &str = "../dealer/snomed_umls_tbox.bin";
const MODEL: &str = "../dealer/sapbert/onnx/model_quantized.onnx";
const TOKENIZER: &str = "../dealer/sapbert/tokenizer.json";
const INDEX: &str = "../dealer/snomed_index/";
const LABELS: &str = "../dealer/concept_labels.tsv";
const PREVALENCE: &str = "../dealer/prevalence.tsv";

struct McpServer {
    child: std::process::Child,
    stdin: std::process::ChildStdin,
    reader: BufReader<std::process::ChildStdout>,
    next_id: u64,
}

impl McpServer {
    fn start() -> Option<Self> {
        // Check binary exists
        if !std::path::Path::new(BINARY).exists() {
            eprintln!("SKIPPED: {} not found — run `cargo build --release` first", BINARY);
            return None;
        }
        if !std::path::Path::new(TBOX).exists() {
            eprintln!("SKIPPED: TBox not found at {}", TBOX);
            return None;
        }

        let mut child = Command::new(BINARY)
            .args([
                "--tbox", TBOX,
                "--model", MODEL,
                "--tokenizer", TOKENIZER,
                "--index", INDEX,
                "--labels", LABELS,
                "--prevalence", PREVALENCE,
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit()) // show server logs
            .spawn()
            .expect("failed to spawn dealer-mcp");

        let stdin = child.stdin.take().expect("no stdin");
        let stdout = child.stdout.take().expect("no stdout");
        let reader = BufReader::new(stdout);

        let mut server = McpServer {
            child,
            stdin,
            reader,
            next_id: 1,
        };

        // Initialize MCP handshake
        let init_resp = server.request("initialize", json!({
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": { "name": "test", "version": "0.1" }
        }));
        assert!(init_resp.get("result").is_some(), "initialize failed: {}", init_resp);

        // Send initialized notification (no response expected)
        server.notify("notifications/initialized", json!({}));

        Some(server)
    }

    fn request(&mut self, method: &str, params: Value) -> Value {
        let id = self.next_id;
        self.next_id += 1;

        let msg = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });

        let line = serde_json::to_string(&msg).unwrap();
        writeln!(self.stdin, "{}", line).expect("write to stdin");
        self.stdin.flush().expect("flush stdin");

        // Read response line
        let mut resp_line = String::new();
        self.reader.read_line(&mut resp_line).expect("read from stdout");
        serde_json::from_str(&resp_line).expect("parse JSON response")
    }

    fn notify(&mut self, method: &str, params: Value) {
        let msg = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        });
        let line = serde_json::to_string(&msg).unwrap();
        writeln!(self.stdin, "{}", line).expect("write notification");
        self.stdin.flush().expect("flush stdin");
        // Server writes "null" for notifications — consume it
        let mut discard = String::new();
        let _ = self.reader.read_line(&mut discard);
    }

    /// Call an MCP tool and return the parsed content JSON.
    fn call_tool(&mut self, name: &str, arguments: Value) -> Value {
        let resp = self.request("tools/call", json!({
            "name": name,
            "arguments": arguments,
        }));

        // Extract the text content from the MCP response
        let text = resp
            .pointer("/result/content/0/text")
            .and_then(|v| v.as_str())
            .unwrap_or_else(|| panic!("no content in response: {}", resp));

        serde_json::from_str(text).unwrap_or_else(|_| json!(text))
    }
}

impl Drop for McpServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
    }
}

// ─── Tests ─────────────────────────────────────────────────────────────────

#[test]
fn test_link_terms_paresthesia() {
    let mut server = match McpServer::start() {
        Some(s) => s,
        None => return,
    };

    let result = server.call_tool("link_terms", json!({
        "terms": [
            "paresthesia of foot",
            "tingling sensation in lower extremity",
            "numbness and tingling feet",
            "paresthesia"
        ]
    }));

    eprintln!("\n=== link_terms result ===");
    eprintln!("{}", serde_json::to_string_pretty(&result).unwrap());

    // All 4 terms should link successfully
    let linked = result["linked"].as_array().expect("linked array");
    let unmapped = result["unmapped"].as_array().expect("unmapped array");

    eprintln!("\nLinked: {}, Unmapped: {}", linked.len(), unmapped.len());
    for item in linked {
        eprintln!(
            "  {} → {} (sim={:.3})",
            item["term"].as_str().unwrap_or("?"),
            item["iri"].as_str().unwrap_or("?"),
            item["similarity"].as_f64().unwrap_or(0.0),
        );
    }

    assert!(linked.len() >= 3, "expected at least 3 linked terms, got {}", linked.len());

    // "paresthesia of foot" should map to 309087008 with high similarity
    let pof = linked.iter().find(|l| {
        l["term"].as_str() == Some("paresthesia of foot")
    });
    assert!(pof.is_some(), "paresthesia of foot not linked");
    let pof = pof.unwrap();
    assert!(
        pof["iri"].as_str().unwrap().contains("309087008"),
        "paresthesia of foot mapped to wrong concept: {}",
        pof["iri"]
    );
    assert!(
        pof["similarity"].as_f64().unwrap() > 0.95,
        "paresthesia of foot similarity too low: {}",
        pof["similarity"]
    );
}

#[test]
fn test_neuropathy_clinical_workflow() {
    let mut server = match McpServer::start() {
        Some(s) => s,
        None => return,
    };

    // Step 1: Reset patient
    let reset = server.call_tool("reset_patient", json!({}));
    assert_eq!(reset["ok"], true, "reset_patient failed");
    eprintln!("\n=== Patient reset ===");

    // Step 2: Link clinical terms
    let linked = server.call_tool("link_terms", json!({
        "terms": [
            "paresthesia of foot",
            "proximal muscle weakness",
            "difficulty climbing stairs"
        ]
    }));

    eprintln!("\n=== link_terms ===");
    let linked_arr = linked["linked"].as_array().expect("linked array");
    assert!(linked_arr.len() >= 2, "expected at least 2 linked terms");

    // Collect IRIs for findings
    let mut findings = Vec::new();
    for item in linked_arr {
        let iri = item["iri"].as_str().unwrap();
        eprintln!("  {} → {}", item["term"].as_str().unwrap(), iri);
        findings.push(json!({ "iri": iri, "degree": 0.9 }));
    }

    // Also try unmapped terms at lower threshold
    if let Some(unmapped) = linked["unmapped"].as_array() {
        for item in unmapped {
            if let Some(iri) = item["best_match_iri"].as_str() {
                let sim = item["best_match_similarity"].as_f64().unwrap_or(0.0);
                eprintln!("  [unmapped] {} → {} (sim={:.3})", item["term"].as_str().unwrap_or("?"), iri, sim);
            }
        }
    }

    // Step 3: Add findings
    let add_result = server.call_tool("add_findings", json!({
        "patient_id": "patient:test",
        "findings": findings,
    }));
    let added = add_result["added"].as_u64().unwrap_or(0);
    eprintln!("\n=== add_findings: {} added ===", added);
    assert!(added >= 2, "expected at least 2 findings added");

    // Step 4: Diagnose
    let dx = server.call_tool("diagnose", json!({
        "findings": findings,
        "max_results": 30,
    }));

    eprintln!("\n=== diagnose ===");
    eprintln!("total_candidates: {}", dx["total_candidates"]);
    eprintln!("findings_with_attributes: {}", dx["findings_with_attributes"]);

    let diagnoses = dx["diagnoses"].as_array().expect("diagnoses array");
    eprintln!("\nTop {} diagnoses:", diagnoses.len());
    for (i, d) in diagnoses.iter().enumerate() {
        eprintln!(
            "  {:2}. [hits={}, score={:.1}] {}",
            i + 1,
            d["hit_count"],
            d["score"].as_f64().unwrap_or(0.0),
            d["label"].as_str().unwrap_or(&d["iri"].to_string()),
        );
        // Print evidence
        if let Some(evidence) = d["evidence"].as_array() {
            for e in evidence.iter().take(3) {
                eprintln!(
                    "      {} : {} → {}",
                    e["role"].as_str().unwrap_or("?"),
                    e.get("finding").and_then(|v| v.as_str()).unwrap_or("?"),
                    e.get("shared_with").and_then(|v| v.as_str()).unwrap_or("?"),
                );
            }
        }
    }

    assert!(!diagnoses.is_empty(), "no diagnoses returned");

    // Step 5: Get labels for classification context
    let labels = server.call_tool("get_labels", json!({
        "patient_id": "patient:test",
        "min_degree": 0.5,
    }));

    if let Some(concepts) = labels["concepts"].as_array() {
        eprintln!("\n=== get_labels ({} concepts) ===", concepts.len());
        for c in concepts.iter().take(15) {
            eprintln!(
                "  {} (deg={:.2})",
                c.get("label").and_then(|v| v.as_str())
                    .or_else(|| c.get("iri").and_then(|v| v.as_str()))
                    .unwrap_or("?"),
                c.get("degree").and_then(|v| v.as_f64()).unwrap_or(0.0),
            );
        }
    }
}
