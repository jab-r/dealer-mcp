mod mcp;
mod state;
mod tools;

#[cfg(feature = "http")]
mod http;

use std::io::{self, BufRead, Write};
use std::sync::Arc;

use clap::Parser;
use tracing::info;

#[derive(Parser)]
#[command(about = "MCP server for DEALER clinical reasoning")]
struct Args {
    /// Path to the pre-classified TBox snapshot (.bin).
    #[arg(long)]
    tbox: String,

    /// Path to the ONNX embedding model.
    #[arg(long)]
    model: Option<String>,

    /// Path to the HuggingFace tokenizer.json.
    #[arg(long)]
    tokenizer: Option<String>,

    /// Path to the concept vocabulary index directory.
    #[arg(long)]
    index: Option<String>,

    /// Embedding dimension (default: 768 for SapBERT).
    #[arg(long, default_value = "768")]
    dimension: usize,

    /// Concept linking similarity threshold (default: 0.80).
    #[arg(long, default_value = "0.80")]
    threshold: f32,

    /// Path to concept_labels.tsv (IRI\tlabel) for human-readable names.
    #[arg(long)]
    labels: Option<String>,

    /// Path to prevalence.tsv (IRI\tprevalence_per_100k\tlabel) for disease priors.
    #[arg(long)]
    prevalence: Option<String>,

    /// Path to a pre-built Bayes network snapshot (.bin).
    #[arg(long)]
    bayes: Option<String>,

    /// Path to Bayes config JSON (degree bridge settings).
    #[arg(long)]
    bayes_config: Option<String>,

    /// Server mode: stdio or http.
    #[arg(long, default_value = "stdio")]
    mode: String,

    /// HTTP listen port (http mode only).
    #[arg(long, default_value = "3000")]
    port: u16,

    /// Path to pre-built guideline index directory.
    #[arg(long)]
    guideline_index: Option<String>,

    /// Path to BioLORD ONNX model for guideline semantic search.
    #[arg(long)]
    guideline_model: Option<String>,

    /// Path to BioLORD tokenizer.json for guideline semantic search.
    #[arg(long)]
    guideline_tokenizer: Option<String>,

    /// API key for Bearer token authentication (http mode only).
    /// If not set, no authentication is required.
    #[arg(long)]
    api_key: Option<String>,
}

fn main() {
    tracing_subscriber::fmt()
        .with_writer(io::stderr)
        .init();

    let args = Args::parse();

    match args.mode.as_str() {
        "stdio" => {
            // Start loading on a background thread so the stdio loop can
            // respond to initialize/ping immediately (avoids MCP client timeout).
            let loader = state::DeferredLoader::start(
                args.tbox,
                args.model,
                args.tokenizer,
                args.index,
                args.dimension,
                args.threshold,
                args.labels,
                args.prevalence,
                args.bayes,
                args.bayes_config,
                args.guideline_index,
                args.guideline_model,
                args.guideline_tokenizer,
            );
            run_stdio(loader);
        }
        "http" => {
            // HTTP mode loads synchronously (no client timeout issue).
            info!("loading TBox snapshot: {}", args.tbox);
            let shared = Arc::new(
                state::SharedState::load(
                    &args.tbox,
                    args.model.as_deref(),
                    args.tokenizer.as_deref(),
                    args.index.as_deref(),
                    args.dimension,
                    args.threshold,
                    args.labels.as_deref(),
                    args.prevalence.as_deref(),
                    args.bayes.as_deref(),
                    args.bayes_config.as_deref(),
                    args.guideline_index.as_deref(),
                    args.guideline_model.as_deref(),
                    args.guideline_tokenizer.as_deref(),
                )
                .expect("failed to initialize DEALER state"),
            );
            info!("DEALER ready");

            #[cfg(feature = "http")]
            {
                let rt = tokio::runtime::Runtime::new().expect("failed to create tokio runtime");
                rt.block_on(http::run_http(shared, args.port, args.api_key));
            }
            #[cfg(not(feature = "http"))]
            {
                let _ = shared;
                eprintln!("error: HTTP mode requires building with --features http");
                std::process::exit(1);
            }
        }
        other => {
            eprintln!("error: unknown mode '{other}', expected 'stdio' or 'http'");
            std::process::exit(1);
        }
    }
}

/// MCP stdio loop: read JSON-RPC from stdin, write responses to stdout.
/// Protocol messages (initialize, ping, tools/list) are handled immediately.
/// Tool calls block until the background loader finishes.
fn run_stdio(loader: Arc<state::DeferredLoader>) {
    let stdin = io::stdin().lock();
    let mut stdout = io::stdout().lock();

    // Session is created lazily once loading completes.
    let mut session: Option<state::DealerSession> = None;

    for line in stdin.lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        if line.trim().is_empty() {
            continue;
        }

        let request: serde_json::Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(e) => {
                let err = mcp::error_response(serde_json::Value::Null, -32700, &e.to_string());
                let _ = writeln!(stdout, "{}", serde_json::to_string(&err).unwrap());
                let _ = stdout.flush();
                continue;
            }
        };

        let method = request
            .get("method")
            .and_then(|m| m.as_str())
            .unwrap_or("");

        // Protocol messages that don't need the loaded state.
        let needs_state = method == "tools/call";

        if needs_state && session.is_none() {
            // Block until loading completes, then create the session.
            match loader.wait() {
                Ok(shared) => {
                    session = Some(state::DealerSession::new(shared));
                }
                Err(e) => {
                    let id = request.get("id").cloned().unwrap_or(serde_json::Value::Null);
                    let err = mcp::error_response(id, -32603, &format!("startup failed: {e}"));
                    let _ = writeln!(stdout, "{}", serde_json::to_string(&err).unwrap());
                    let _ = stdout.flush();
                    continue;
                }
            }
        }

        let response = if let Some(ref mut s) = session {
            mcp::handle_request(&request, s)
        } else {
            // Not loaded yet — handle protocol messages only.
            mcp::handle_request_no_session(&request)
        };
        if !response.is_null() {
            let _ = writeln!(stdout, "{}", serde_json::to_string(&response).unwrap());
            let _ = stdout.flush();
        }
    }
}
