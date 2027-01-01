// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

use super::*;
use std::io::{Read, Write};
use std::net::TcpStream;

const TINY_TOKENIZER: &str = r#"{
      "version": "1.0",
      "truncation": null,
      "padding": null,
      "added_tokens": [
        {"id": 10, "content": "<｜begin▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 11, "content": "<｜end▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 12, "content": "<｜System｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 13, "content": "<｜User｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 14, "content": "<｜Assistant｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
      ],
      "normalizer": null,
      "pre_tokenizer": {"type": "Whitespace"},
      "post_processor": null,
      "decoder": null,
      "model": {
        "type": "WordLevel",
        "vocab": {
          "[UNK]": 0, "hello": 1, "world": 2, "!": 3, "hi": 4, "Capital": 5, "France": 6, "?": 7,
          "<think>": 8, "</think>": 9, "<｜begin▁of▁sentence｜>": 10, "<｜end▁of▁sentence｜>": 11,
          "<｜System｜>": 12, "<｜User｜>": 13, "<｜Assistant｜>": 14
        },
        "unk_token": "[UNK]"
      }
    }"#;

struct TempModelDir(PathBuf);

impl Drop for TempModelDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn test_tokenizer() -> Tokenizer {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let dir = TempModelDir(std::env::temp_dir().join(format!(
        "xengine_serve_tok_{}_{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    )));
    std::fs::create_dir_all(&dir.0).expect("temp dir");
    std::fs::write(dir.0.join("tokenizer.json"), TINY_TOKENIZER).expect("write tokenizer");
    Tokenizer::from_model_dir(&dir.0).expect("load tiny tokenizer")
}

fn test_state(phase: EngineState, handle: Option<ServeLoopHandle>) -> Arc<AppState> {
    let phase_arc = if let Some(ref h) = handle {
        h.set_state(phase);
        h.state_arc()
    } else {
        Arc::new(AtomicU8::new(phase as u8))
    };
    Arc::new(AppState {
        phase: phase_arc,
        handle: Mutex::new(handle),
        shutdown_requested: Arc::new(AtomicBool::new(false)),
        api_key: None,
        tenant_auth: TenantAuthConfig::default(),
        scope_binding: CacheScopeBinding::default(),
        enable_hot_reload: false,
        enable_sleep_mode: false,
        allow_remote_metrics: true,
        tokenizer: test_tokenizer(),
        served_model_name: "xengine-test".to_owned(),
        tokenizer_mode: "auto".to_owned(),
        enable_prefix_caching: false,
        speculative_enabled: false,
        max_model_len: 4096,
        page_block_tokens: 16,
        max_pages_per_seq: 256,
        num_kv_pages: AtomicUsize::new(4096),
        created_at: 0,
        started: Instant::now(),
        request_counter: AtomicU64::new(0),
        kv_events_dropped: Arc::new(AtomicU64::new(0)),
        otlp: None,
        retention: KvRetentionTable::new_shared(),
        pd_role: Mutex::new(PdRoleState::default()),
        identity: RuntimeIdentity::default_for_test(),
    })
}

async fn spawn_server(state: Arc<AppState>) -> SocketAddr {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let address = listener.local_addr().expect("addr");
    tokio::spawn(async move {
        let svc = router(state).into_make_service_with_connect_info::<SocketAddr>();
        let _ = axum::serve(listener, svc).await;
    });
    address
}

fn http(
    address: SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
    headers: &[(&str, &str)],
) -> (u16, String, String) {
    let mut stream = TcpStream::connect(address).expect("connect");
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("timeout");
    let mut request = format!("{method} {path} HTTP/1.1\r\nHost: test\r\nConnection: close\r\n");
    for (name, value) in headers {
        request.push_str(&format!("{name}: {value}\r\n"));
    }
    if let Some(body) = body {
        request.push_str("Content-Type: application/json\r\n");
        request.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    request.push_str("\r\n");
    if let Some(body) = body {
        request.push_str(body);
    }
    stream.write_all(request.as_bytes()).expect("write");
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).expect("read");
    let text = String::from_utf8_lossy(&raw).into_owned();
    let status = text
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse().ok())
        .unwrap_or(0);
    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    (status, head.to_owned(), body.to_owned())
}

fn chat_body(content: &str, stream: bool, extra: &str) -> String {
    format!(r#"{{"messages":[{{"role":"user","content":"{content}"}}],"stream":{stream}{extra}}}"#)
}

mod admin_and_lifecycle;
mod auth_sampling_and_tools;
mod cli_and_http_probes;
mod completions_and_tokenize;
mod identity_and_adaptive_cli;
mod multi_tenant_auth;
mod structured_and_vision;
mod vllm_compat;
