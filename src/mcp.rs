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
            }
        }
    })
}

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
