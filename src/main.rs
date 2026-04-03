mod mcp;
mod state;
mod tools;

use std::io::{self, BufRead, Write};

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
}

fn main() {
    tracing_subscriber::fmt()
        .with_writer(io::stderr)
        .init();

    let args = Args::parse();

    info!("loading TBox snapshot: {}", args.tbox);
    let mut state = state::DealerState::load(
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
    )
    .expect("failed to initialize DEALER state");
    info!("DEALER ready");

    // MCP stdio loop: read JSON-RPC from stdin, write responses to stdout.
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

        let response = mcp::handle_request(&request, &mut state);
        let _ = writeln!(stdout, "{}", serde_json::to_string(&response).unwrap());
        let _ = stdout.flush();
    }
}
