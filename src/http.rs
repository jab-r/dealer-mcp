use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::{
    body::Body,
    extract::State,
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use axum_server::tls_rustls::RustlsConfig;
use serde_json::{json, Value};
use tokio::sync::Mutex as TokioMutex;
use tower_http::cors::CorsLayer;
use tracing::info;

use crate::mcp;
use crate::state::{DealerSession, SharedState};

type SessionMap = HashMap<String, Arc<std::sync::Mutex<DealerSession>>>;

struct AppState {
    shared: Arc<SharedState>,
    sessions: TokioMutex<SessionMap>,
    api_key: Option<String>,
}

pub async fn run_http(shared: Arc<SharedState>, port: u16, api_key: Option<String>) {
    if api_key.is_some() {
        info!("API key authentication enabled");
    }
    let app_state = Arc::new(AppState {
        shared,
        sessions: TokioMutex::new(HashMap::new()),
        api_key,
    });

    // Spawn session reaper (drops sessions idle > 30 min)
    let reaper_state = app_state.clone();
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_secs(60));
        loop {
            interval.tick().await;
            let mut sessions = reaper_state.sessions.lock().await;
            let before = sessions.len();
            let now = Instant::now();
            sessions.retain(|id, session| {
                let last = session.lock().unwrap().session.last_active;
                let keep = now.duration_since(last) < Duration::from_secs(1800);
                if !keep {
                    info!("reaping idle session: {id}");
                }
                keep
            });
            let reaped = before - sessions.len();
            if reaped > 0 {
                info!("reaped {reaped} idle sessions, {} active", sessions.len());
            }
        }
    });

    let app = Router::new()
        .route("/mcp", post(post_mcp).get(get_mcp).delete(delete_mcp))
        .route("/health", get(health))
        .layer(CorsLayer::permissive())
        .with_state(app_state);

    let addr = format!("127.0.0.1:{port}");

    // Generate self-signed TLS cert for Cloudflare Tunnel origin
    let cert = rcgen::generate_simple_self_signed(vec![
        "localhost".to_string(),
        "127.0.0.1".to_string(),
    ])
    .expect("failed to generate self-signed cert");
    let cert_pem = cert.cert.pem();
    let key_pem = cert.key_pair.serialize_pem();
    let tls_config = RustlsConfig::from_pem(cert_pem.into(), key_pem.into())
        .await
        .expect("failed to configure TLS");

    info!("MCP HTTPS server listening on {addr}");
    let addr: std::net::SocketAddr = addr.parse().unwrap();
    axum_server::bind_rustls(addr, tls_config)
        .serve(app.into_make_service())
        .await
        .expect("server error");
}

fn check_auth(app: &AppState, headers: &HeaderMap) -> Option<Response> {
    let api_key = match &app.api_key {
        Some(k) => k,
        None => return None, // no auth required
    };
    let provided = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "));
    match provided {
        Some(token) if token == api_key => None,
        _ => Some(
            Response::builder()
                .status(StatusCode::UNAUTHORIZED)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_string(&json!({
                        "jsonrpc": "2.0",
                        "id": null,
                        "error": {"code": -32000, "message": "Unauthorized"}
                    }))
                    .unwrap(),
                ))
                .unwrap(),
        ),
    }
}

async fn post_mcp(
    State(app): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(request): Json<Value>,
) -> Response {
    if let Some(resp) = check_auth(&app, &headers) {
        return resp;
    }

    let method = request
        .get("method")
        .and_then(|m| m.as_str())
        .unwrap_or("");

    if method == "initialize" {
        // Create new session, clone template reasoner
        let session_id = uuid::Uuid::new_v4().to_string();
        let session = DealerSession::new(app.shared.clone());
        let session_arc = Arc::new(std::sync::Mutex::new(session));

        let response = {
            let mut s = session_arc.lock().unwrap();
            mcp::handle_request(&request, &mut s)
        };

        app.sessions
            .lock()
            .await
            .insert(session_id.clone(), session_arc);
        info!("new session: {session_id}");

        Response::builder()
            .header(header::CONTENT_TYPE, "application/json")
            .header("Mcp-Session-Id", &session_id)
            .body(Body::from(serde_json::to_string(&response).unwrap()))
            .unwrap()
    } else {
        // Require valid session ID
        let session_id = match headers.get("Mcp-Session-Id").and_then(|v| v.to_str().ok()) {
            Some(id) => id.to_string(),
            None => {
                let id = request.get("id").cloned().unwrap_or(Value::Null);
                return error_response(
                    StatusCode::BAD_REQUEST,
                    id,
                    "Missing Mcp-Session-Id header",
                );
            }
        };

        let session_arc = {
            let sessions = app.sessions.lock().await;
            sessions.get(&session_id).cloned()
        };

        let session_arc = match session_arc {
            Some(s) => s,
            None => {
                let id = request.get("id").cloned().unwrap_or(Value::Null);
                return error_response(
                    StatusCode::BAD_REQUEST,
                    id,
                    "Invalid or expired session ID",
                );
            }
        };

        // spawn_blocking for CPU-intensive reasoning
        let response = tokio::task::spawn_blocking(move || {
            let mut session = session_arc.lock().unwrap();
            session.session.last_active = Instant::now();
            mcp::handle_request(&request, &mut session)
        })
        .await
        .unwrap();

        if response.is_null() {
            // Notification — no response body expected
            Response::builder()
                .status(StatusCode::ACCEPTED)
                .body(Body::empty())
                .unwrap()
        } else {
            Response::builder()
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(serde_json::to_string(&response).unwrap()))
                .unwrap()
        }
    }
}

async fn get_mcp() -> StatusCode {
    StatusCode::METHOD_NOT_ALLOWED
}

async fn delete_mcp(
    State(app): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    if let Some(resp) = check_auth(&app, &headers) {
        return resp;
    }

    let session_id = match headers.get("Mcp-Session-Id").and_then(|v| v.to_str().ok()) {
        Some(id) => id.to_string(),
        None => return StatusCode::BAD_REQUEST.into_response(),
    };

    if app.sessions.lock().await.remove(&session_id).is_some() {
        info!("session terminated: {session_id}");
        StatusCode::OK.into_response()
    } else {
        StatusCode::NOT_FOUND.into_response()
    }
}

async fn health(State(app): State<Arc<AppState>>) -> Json<Value> {
    let count = app.sessions.lock().await.len();
    Json(json!({ "ok": true, "sessions": count }))
}

fn error_response(status: StatusCode, id: Value, message: &str) -> Response {
    let body = mcp::error_response(id, -32000, message);
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(serde_json::to_string(&body).unwrap()))
        .unwrap()
}
