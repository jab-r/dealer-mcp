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

    match args.mode.as_str() {
        "stdio" => run_stdio(shared),
        "http" => {
            #[cfg(feature = "http")]
            {
                let rt = tokio::runtime::Runtime::new().expect("failed to create tokio runtime");
                rt.block_on(http::run_http(shared, args.port, args.api_key));
            }
            #[cfg(not(feature = "http"))]
            {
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
fn run_stdio(shared: Arc<state::SharedState>) {
    let mut session = state::DealerSession::new(shared);

    let stdin = io::stdin().lock();
    let mut stdout = io::stdout().lock();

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

        let response = mcp::handle_request(&request, &mut session);
        let _ = writeln!(stdout, "{}", serde_json::to_string(&response).unwrap());
        let _ = stdout.flush();
    }
}
