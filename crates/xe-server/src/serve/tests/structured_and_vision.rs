use super::*;

const JSON_TEST_TOKENIZER: &str = r#"{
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
          "[UNK]": 0, "hello": 1, "{": 2, "}": 3, "\"ok\"": 4, ":": 5, "true": 6, "false": 7,
          "<think>": 8, "</think>": 9, "<｜begin▁of▁sentence｜>": 10, "<｜end▁of▁sentence｜>": 11,
          "<｜System｜>": 12, "<｜User｜>": 13, "<｜Assistant｜>": 14, "\"bad\"": 15, "42": 16
        },
        "unk_token": "[UNK]"
      }
    }"#;

fn json_test_state(handle: ServeLoopHandle) -> Arc<AppState> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let dir = TempModelDir(std::env::temp_dir().join(format!(
        "xengine_serve_json_tok_{}_{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    )));
    std::fs::create_dir_all(&dir.0).expect("temp dir");
    std::fs::write(dir.0.join("tokenizer.json"), JSON_TEST_TOKENIZER).expect("write tokenizer");
    let tokenizer = Tokenizer::from_model_dir(&dir.0).expect("load json tokenizer");
    handle.set_state(EngineState::Ready);
    Arc::new(AppState {
        phase: handle.state_arc(),
        handle: Mutex::new(Some(handle)),
        shutdown_requested: Arc::new(AtomicBool::new(false)),
        api_key: None,
        tenant_auth: TenantAuthConfig::default(),
        scope_binding: CacheScopeBinding::default(),
        enable_hot_reload: false,
        enable_sleep_mode: false,
        allow_remote_metrics: true,
        tokenizer,
        served_model_name: "xengine-json-test".to_owned(),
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

#[tokio::test]
async fn response_format_json_schema_constrains_output_and_validates_errors() {
    // Mock script attempts to emit an invalid token (`1` = "hello") at step 0, then valid
    // schema tokens `{"ok": true}` -> constraint must replace step 0 with `{` (token 2).
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1, 4, 5, 6, 3],
        per_token_delay: Duration::from_millis(1),
        ..xe_scheduler::MockScript::default()
    });
    let state = json_test_state(handle.clone());
    let address = spawn_server(state).await;

    // 1. Valid json_schema request: mock's invalid first token ("hello") is masked out and
    //    replaced by `{`, producing valid JSON conforming to the schema.
    let schema_req = json!({
        "model": "xengine-json-test",
        "messages": [{"role": "user", "content": "hello"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "ok_flag",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {"ok": {"type": "boolean"}},
                    "required": ["ok"],
                    "additionalProperties": false
                }
            }
        }
    })
    .to_string();
    // Exercise the bounded blocking path with the same schema and token budget.
    let schema_req = format!("{}{schema_req}", " ".repeat(16 * 1024));
    let (status, _, body) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&schema_req),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "json_schema response={body}");
    let parsed: Value = serde_json::from_str(&body).expect("http json");
    let content = parsed["choices"][0]["message"]["content"]
        .as_str()
        .expect("assistant content");
    let json_out: Value =
        serde_json::from_str(content).unwrap_or_else(|e| panic!("invalid JSON `{content}`: {e}"));
    assert_eq!(json_out, json!({"ok": true}));

    // 2. response_format: {"type": "text"} is accepted without constraining.
    let text_req = json!({
        "model": "xengine-json-test",
        "messages": [{"role": "user", "content": "hello"}],
        "response_format": {"type": "text"}
    })
    .to_string();
    let (status, _, body) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&text_req),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "text response={body}");

    // 3. Unsupported schema keyword (`pattern`) returns 400 invalid_parameter.
    let bad_kw_req = json!({
        "model": "xengine-json-test",
        "messages": [{"role": "user", "content": "hello"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "bad",
                "schema": {"type": "string", "pattern": "^[a-z]+$"}
            }
        }
    })
    .to_string();
    let (status, _, body) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&bad_kw_req),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(
        status, 400,
        "expected 400 for unsupported keyword, got {body}"
    );
    assert!(body.contains("pattern"), "body={body}");

    // 4. Combining json_object/json_schema with active tools returns 400 invalid_parameter.
    let tools_combo_req = json!({
        "model": "xengine-json-test",
        "messages": [{"role": "user", "content": "hello"}],
        "response_format": {"type": "json_object"},
        "tools": [{
            "type": "function",
            "function": {"name": "get_weather", "parameters": {"type": "object"}}
        }]
    })
    .to_string();
    let (status, _, body) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&tools_combo_req),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(
        status, 400,
        "expected 400 for response_format+tools, got {body}"
    );
    assert!(body.contains("active tools"), "body={body}");

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test]
async fn response_format_json_schema_works_with_thinking_mode_prefix() {
    // Thinking tokens `hello </think>` (1, 9) are unconstrained; after `</think>`,
    // the invalid token `1` ("hello") is masked out to `{` (2), producing `{"ok": true}`.
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1, 9, 1, 4, 5, 6, 3],
        per_token_delay: Duration::from_millis(1),
        ..xe_scheduler::MockScript::default()
    });
    let state = json_test_state(handle.clone());
    let address = spawn_server(state).await;

    let req = json!({
        "model": "xengine-json-test",
        "messages": [{"role": "user", "content": "hello"}],
        "chat_template_kwargs": {"enable_thinking": true},
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "ok_flag",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {"ok": {"type": "boolean"}},
                    "required": ["ok"],
                    "additionalProperties": false
                }
            }
        }
    })
    .to_string();
    let (status, _, body) = tokio::task::spawn_blocking(move || {
        http(address, "POST", "/v1/chat/completions", Some(&req), &[])
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "thinking json_schema response={body}");
    let parsed: Value = serde_json::from_str(&body).expect("http json");
    assert_eq!(
        parsed["choices"][0]["message"]["reasoning_content"].as_str(),
        Some("hello")
    );
    let content = parsed["choices"][0]["message"]["content"]
        .as_str()
        .expect("assistant content");
    let json_out: Value =
        serde_json::from_str(content).unwrap_or_else(|e| panic!("invalid JSON `{content}`: {e}"));
    assert_eq!(json_out, json!({"ok": true}));

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test]
async fn thinking_api_streams_reasoning_incrementally_reports_reasoning_tokens_and_handles_effort()
{
    // Emit two reasoning tokens ("hello", "world"), then `</think>` (9), then answer ("hi", "!").
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1, 2, 9, 4, 3],
        per_token_delay: Duration::from_millis(1),
        ..xe_scheduler::MockScript::default()
    });
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let address = spawn_server(state).await;

    // 1. Streaming with `reasoning_effort: "medium"`, `drop_thinking: false`, `include_usage: true`.
    let stream_req = json!({
        "model": "xengine-test",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": true,
        "stream_options": {"include_usage": true},
        "reasoning_effort": "medium",
        "chat_template_kwargs": {"drop_thinking": false}
    })
    .to_string();
    let (status, _, body) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&stream_req),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "stream thinking body={body}");
    let mut reasoning_chunks = Vec::new();
    let mut content_chunks = Vec::new();
    let mut usage_obj: Option<Value> = None;
    for line in body.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            continue;
        }
        let chunk: Value = serde_json::from_str(data).expect("sse json");
        if let Some(rc) = chunk["choices"][0]["delta"]["reasoning_content"].as_str() {
            reasoning_chunks.push(rc.to_owned());
        }
        if let Some(c) = chunk["choices"][0]["delta"]["content"].as_str()
            && !c.is_empty()
        {
            content_chunks.push(c.to_owned());
        }
        if chunk.get("usage").is_some_and(|u| !u.is_null()) {
            usage_obj = Some(chunk["usage"].clone());
        }
    }
    assert!(
        reasoning_chunks.len() >= 2,
        "expected incremental reasoning SSE chunks, got {reasoning_chunks:?}"
    );
    assert!(reasoning_chunks.concat().contains("hello"));
    assert!(reasoning_chunks.concat().contains("world"));
    assert!(content_chunks.concat().contains("hi"));
    let usage = usage_obj.expect("usage chunk");
    assert_eq!(usage["completion_tokens"], json!(5));
    assert_eq!(
        usage["completion_tokens_details"]["reasoning_tokens"],
        json!(3)
    );

    // 2. `reasoning_effort: "none"` keeps chat mode (no reasoning split or reasoning_tokens).
    let none_req = json!({
        "model": "xengine-test",
        "messages": [{"role": "user", "content": "hello"}],
        "reasoning_effort": "none"
    })
    .to_string();
    let (status, _, body) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&none_req),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "none effort body={body}");
    let parsed: Value = serde_json::from_str(&body).expect("json");
    assert!(
        parsed["choices"][0]["message"]
            .get("reasoning_content")
            .is_none()
    );
    assert!(parsed["usage"].get("completion_tokens_details").is_none());

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));

    // 3. Truncated thinking (`</think>` never emitted): stays in `reasoning_content` with empty `content`.
    let trunc_handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1, 2],
        finish: LoopFinishReason::Length,
        per_token_delay: Duration::from_millis(1),
        ..xe_scheduler::MockScript::default()
    });
    let trunc_state = test_state(EngineState::Ready, Some(trunc_handle.clone()));
    let trunc_addr = spawn_server(trunc_state).await;

    let trunc_req = json!({
        "model": "xengine-test",
        "messages": [{"role": "user", "content": "hello"}],
        "chat_template_kwargs": {"enable_thinking": true}
    })
    .to_string();
    let (status, _, body) = tokio::task::spawn_blocking(move || {
        http(
            trunc_addr,
            "POST",
            "/v1/chat/completions",
            Some(&trunc_req),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "truncated thinking body={body}");
    let parsed: Value = serde_json::from_str(&body).expect("json");
    assert_eq!(parsed["choices"][0]["finish_reason"], json!("length"));
    assert_eq!(
        parsed["choices"][0]["message"]["reasoning_content"],
        json!("hello world")
    );
    assert_eq!(parsed["choices"][0]["message"]["content"], json!(""));
    assert_eq!(
        parsed["usage"]["completion_tokens_details"]["reasoning_tokens"],
        json!(2)
    );

    trunc_handle.shutdown();
    let _ = trunc_handle.join(Duration::from_secs(2));
}

#[tokio::test]
async fn feature_combination_matrix_supported_and_rejected_paths() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1, 4, 5, 6, 3],
        per_token_delay: Duration::from_millis(1),
        ..xe_scheduler::MockScript::default()
    });
    let state = json_test_state(handle.clone());
    let address = spawn_server(state).await;

    // 1. Full supported combo: sampling + penalties + logprobs + top_logprobs + json_schema + stream + usage.
    let full_combo_req = json!({
        "model": "xengine-json-test",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": true,
        "stream_options": {"include_usage": true},
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": 40,
        "presence_penalty": 0.2,
        "frequency_penalty": 0.1,
        "seed": 42,
        "logprobs": true,
        "top_logprobs": 2,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "ok_flag",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {"ok": {"type": "boolean"}},
                    "required": ["ok"],
                    "additionalProperties": false
                }
            }
        }
    })
    .to_string();
    let (status, _, body) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&full_combo_req),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "full combo body={body}");
    let mut content = String::new();
    let mut saw_logprobs = false;
    let mut saw_usage = false;
    for line in body.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            continue;
        }
        let chunk: Value = serde_json::from_str(data).expect("sse json");
        if let Some(c) = chunk["choices"][0]["delta"]["content"].as_str() {
            content.push_str(c);
        }
        if chunk["choices"][0]["logprobs"]["content"]
            .as_array()
            .is_some_and(|arr| !arr.is_empty())
        {
            saw_logprobs = true;
        }
        if chunk.get("usage").is_some_and(|u| !u.is_null()) {
            saw_usage = true;
        }
    }
    let parsed_out: Value =
        serde_json::from_str(&content).unwrap_or_else(|e| panic!("invalid JSON `{content}`: {e}"));
    assert_eq!(parsed_out, json!({"ok": true}));
    assert!(saw_logprobs, "expected logprobs in streaming combo");
    assert!(saw_usage, "expected usage chunk in streaming combo");

    // 2. response_format + tools with tool_choice="none" is supported (tools inactive).
    let inactive_tools_req = json!({
        "model": "xengine-json-test",
        "messages": [{"role": "user", "content": "hello"}],
        "response_format": {"type": "json_object"},
        "tools": [{
            "type": "function",
            "function": {"name": "noop", "parameters": {"type": "object"}}
        }],
        "tool_choice": "none"
    })
    .to_string();
    let (status, _, body) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&inactive_tools_req),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "inactive tools + json_object body={body}");

    // 3. Explicitly rejected invalid combinations return 400.
    let bad_payloads = [
        json!({
            "model": "xengine-json-test",
            "messages": [{"role": "user", "content": "hello"}],
            "top_logprobs": 2
        }),
        json!({
            "model": "xengine-json-test",
            "messages": [{"role": "user", "content": "hello"}],
            "logprobs": true,
            "top_logprobs": 6
        }),
        json!({
            "model": "xengine-json-test",
            "messages": [{"role": "user", "content": "hello"}],
            "n": 2
        }),
    ];
    for payload in bad_payloads {
        let req_str = payload.to_string();
        let (status, _, body) = tokio::task::spawn_blocking(move || {
            http(address, "POST", "/v1/chat/completions", Some(&req_str), &[])
        })
        .await
        .expect("join");
        assert_eq!(status, 400, "expected 400 for {payload}, got {body}");
    }

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test]
async fn concurrent_disconnects_repeated_cancel_and_cross_request_isolation() {
    // 12 tokens at 8ms/token so disconnecting clients reliably drop mid-stream while
    // completing requests run concurrently across constrained and unconstrained modes.
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1, 4, 5, 6, 3],
        per_token_delay: Duration::from_millis(8),
        ..xe_scheduler::MockScript::default()
    });
    let state = json_test_state(handle.clone());
    let address = spawn_server(state).await;

    // Duplicate/non-existent cancels must be safe and idempotent.
    handle.cancel(999_999);
    handle.cancel(999_999);

    let mut tasks = Vec::new();
    // 4 mid-stream disconnecting SSE clients.
    for _ in 0..4 {
        tasks.push(tokio::task::spawn_blocking(move || {
            let body = json!({
                "model": "xengine-json-test",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": true,
                "response_format": {"type": "json_object"}
            })
            .to_string();
            let mut stream = TcpStream::connect(address).expect("connect");
            stream
                .set_read_timeout(Some(Duration::from_secs(2)))
                .expect("timeout");
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(req.as_bytes()).expect("write");
            let mut buf = [0u8; 256];
            let _ = stream.read(&mut buf);
            drop(stream);
        }));
    }

    // 4 completing constrained requests + 4 completing unconstrained requests.
    let mut results = Vec::new();
    for idx in 0..8 {
        let constrained = idx % 2 == 0;
        let payload = if constrained {
            json!({
                "model": "xengine-json-test",
                "messages": [{"role": "user", "content": "hello"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "ok_flag",
                        "strict": true,
                        "schema": {
                            "type": "object",
                            "properties": {"ok": {"type": "boolean"}},
                            "required": ["ok"],
                            "additionalProperties": false
                        }
                    }
                }
            })
        } else {
            json!({
                "model": "xengine-json-test",
                "messages": [{"role": "user", "content": "hello"}]
            })
        }
        .to_string();
        results.push((
            constrained,
            tokio::task::spawn_blocking(move || {
                http(address, "POST", "/v1/chat/completions", Some(&payload), &[])
            }),
        ));
    }

    for t in tasks {
        t.await.expect("disconnect task");
    }
    for (constrained, task) in results {
        let (status, _, body) = task.await.expect("complete task");
        assert_eq!(
            status, 200,
            "unexpected status for constrained={constrained}: {body}"
        );
        let parsed: Value = serde_json::from_str(&body).expect("json");
        let content = parsed["choices"][0]["message"]["content"]
            .as_str()
            .expect("content");
        if constrained {
            let obj: Value = serde_json::from_str(content)
                .unwrap_or_else(|e| panic!("constrained output corrupted `{content}`: {e}"));
            assert_eq!(obj, json!({"ok": true}));
        } else {
            assert!(
                content.starts_with("hello"),
                "unconstrained output contaminated by constrained request: `{content}`"
            );
        }
    }

    // Wait briefly for cancelled streams to drain and confirm zero leaked active/waiting gauges.
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let (status, _, metrics_body) =
            tokio::task::spawn_blocking(move || http(address, "GET", "/metrics", None, &[]))
                .await
                .expect("metrics");
        assert_eq!(status, 200);
        if metrics_body.contains("xengine:num_requests_running 0\n")
            && metrics_body.contains("xengine:num_requests_waiting 0\n")
        {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "leaked running/waiting requests after disconnects:\n{metrics_body}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test]
async fn mid_stream_worker_fault_transitions_probes_and_rejects_new_traffic() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1, 2, 3, 4],
        fail_after: Some(2),
        per_token_delay: Duration::from_millis(2),
        ..xe_scheduler::MockScript::default()
    });
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let address = spawn_server(state).await;

    let stream_req = json!({
        "model": "xengine-test",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": true
    })
    .to_string();
    let (status, _, body) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&stream_req),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200);
    assert!(
        body.contains("engine_faulted"),
        "expected fault event in SSE: {body}"
    );
    assert!(
        body.contains("data: [DONE]"),
        "expected [DONE] after fault: {body}"
    );

    // Probes must immediately reflect Faulted state (never claim healthy while faulted).
    let (livez_status, _, _) =
        tokio::task::spawn_blocking(move || http(address, "GET", "/livez", None, &[]))
            .await
            .expect("livez");
    let (health_status, _, health_body) =
        tokio::task::spawn_blocking(move || http(address, "GET", "/health", None, &[]))
            .await
            .expect("health");
    let (ready_status, _, _) =
        tokio::task::spawn_blocking(move || http(address, "GET", "/ready", None, &[]))
            .await
            .expect("ready");
    assert_eq!(livez_status, 200);
    assert_eq!(health_status, 503, "health_body={health_body}");
    assert_eq!(ready_status, 503);

    // Subsequent inference requests must fail fast with 503 engine_faulted.
    let followup_req = json!({
        "model": "xengine-test",
        "messages": [{"role": "user", "content": "hello"}]
    })
    .to_string();
    let (status, _, body) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&followup_req),
            &[],
        )
    })
    .await
    .expect("followup");
    assert_eq!(status, 503, "expected 503 after fault, got {body}");
    assert!(body.contains("engine_faulted"), "body={body}");

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test]
async fn non_streaming_usage_reports_prompt_tokens_details_cached_tokens() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1, 2],
        finish: LoopFinishReason::StopToken,
        cached_tokens: 128,
        ..Default::default()
    });
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let address = spawn_server(state).await;

    let req = json!({
        "model": "xengine-test",
        "messages": [{"role": "user", "content": "hello world"}],
        "stream": false
    })
    .to_string();
    let (status, _, body) = tokio::task::spawn_blocking(move || {
        http(address, "POST", "/v1/chat/completions", Some(&req), &[])
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "body={body}");
    let parsed: Value = serde_json::from_str(&body).expect("valid json");
    assert_eq!(
        parsed["usage"]["prompt_tokens_details"]["cached_tokens"],
        128
    );

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test]
async fn streaming_usage_reports_prompt_tokens_details_cached_tokens() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1, 2],
        finish: LoopFinishReason::StopToken,
        cached_tokens: 256,
        ..Default::default()
    });
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let address = spawn_server(state).await;

    let req = json!({
        "model": "xengine-test",
        "messages": [{"role": "user", "content": "hello world"}],
        "stream": true,
        "stream_options": {"include_usage": true}
    })
    .to_string();
    let (status, _, body) = tokio::task::spawn_blocking(move || {
        http(address, "POST", "/v1/chat/completions", Some(&req), &[])
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "body={body}");
    let usage_event = body
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .filter_map(|data| serde_json::from_str::<Value>(data).ok())
        .find(|ev| ev.get("usage").is_some())
        .expect("usage SSE chunk");
    assert_eq!(
        usage_event["usage"]["prompt_tokens_details"]["cached_tokens"],
        256
    );

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stop_string_reports_prompt_tokens_details_cached_tokens_in_stream_and_non_stream() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1, 2, 3], // decodes to "hello world !"
        per_token_delay: Duration::from_millis(5),
        cached_tokens: 96,
        ..Default::default()
    });
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let address = spawn_server(state).await;

    // Streaming stop-string termination must still report cached_tokens.
    let stream_req = chat_body(
        "hi",
        true,
        r#","max_tokens":16,"stop":["world"],"stream_options":{"include_usage":true}"#,
    );
    let (status_s, _, sse) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&stream_req),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status_s, 200, "sse={sse}");
    assert!(sse.contains("\"finish_reason\":\"stop\""), "sse={sse}");
    assert!(!sse.contains("world"), "stop string must be clipped: {sse}");
    let usage_event = sse
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .filter_map(|data| serde_json::from_str::<Value>(data).ok())
        .find(|ev| ev.get("usage").is_some())
        .expect("usage SSE chunk on stop-string termination");
    assert_eq!(
        usage_event["usage"]["prompt_tokens_details"]["cached_tokens"],
        96
    );

    // Non-streaming stop-string termination must also report cached_tokens.
    let non_stream_req = chat_body("hi", false, r#","max_tokens":16,"stop":["world"]"#);
    let (status_ns, _, body_ns) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&non_stream_req),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status_ns, 200, "body={body_ns}");
    let parsed: Value = serde_json::from_str(&body_ns).expect("valid json");
    assert_eq!(parsed["choices"][0]["finish_reason"], "stop");
    assert!(
        !parsed["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or_default()
            .contains("world"),
        "stop string must be clipped: {body_ns}"
    );
    assert_eq!(
        parsed["usage"]["prompt_tokens_details"]["cached_tokens"],
        96
    );

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

fn tiny_png_data_url(width: u32, height: u32) -> String {
    let mut png = Vec::with_capacity(33);
    png.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    png.extend_from_slice(&13u32.to_be_bytes());
    png.extend_from_slice(b"IHDR");
    png.extend_from_slice(&width.to_be_bytes());
    png.extend_from_slice(&height.to_be_bytes());
    png.extend_from_slice(&[8, 2, 0, 0, 0]);
    png.extend_from_slice(&[0, 0, 0, 0]);
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut b64 = String::with_capacity(png.len().div_ceil(3) * 4);
    for chunk in png.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(chunk.get(1).copied().unwrap_or(0));
        let b2 = u32::from(chunk.get(2).copied().unwrap_or(0));
        let triple = (b0 << 16) | (b1 << 8) | b2;
        b64.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        b64.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        b64.push(if chunk.len() > 1 {
            TABLE[((triple >> 6) & 0x3F) as usize] as char
        } else {
            '='
        });
        b64.push(if chunk.len() > 2 {
            TABLE[(triple & 0x3F) as usize] as char
        } else {
            '='
        });
    }
    format!("data:image/png;base64,{b64}")
}

fn vision_test_state(
    model_config_json: &str,
    extra_added_tokens: &str,
    handle: Option<ServeLoopHandle>,
) -> Arc<AppState> {
    static COUNTER: AtomicU64 = AtomicU64::new(100_000);
    let dir = TempModelDir(std::env::temp_dir().join(format!(
        "xengine_serve_mm_tok_{}_{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    )));
    std::fs::create_dir_all(&dir.0).expect("temp dir");
    let tok_json = format!(
        r#"{{
          "version": "1.0",
          "truncation": null,
          "padding": null,
          "added_tokens": [
            {{"id": 10, "content": "<｜begin▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}},
            {{"id": 11, "content": "<｜end▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}},
            {{"id": 12, "content": "<｜System｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}},
            {{"id": 13, "content": "<｜User｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}},
            {{"id": 14, "content": "<｜Assistant｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}}
            {extra_added_tokens}
          ],
          "normalizer": null,
          "pre_tokenizer": {{"type": "Whitespace"}},
          "post_processor": null,
          "decoder": null,
          "model": {{
            "type": "WordLevel",
            "vocab": {{
              "[UNK]": 0, "hello": 1, "world": 2, "!": 3, "hi": 4,
              "<｜begin▁of▁sentence｜>": 10, "<｜end▁of▁sentence｜>": 11,
              "<｜System｜>": 12, "<｜User｜>": 13, "<｜Assistant｜>": 14
            }},
            "unk_token": "[UNK]"
          }}
        }}"#
    );
    std::fs::write(dir.0.join("tokenizer.json"), tok_json).expect("write tokenizer");
    std::fs::write(dir.0.join("config.json"), model_config_json).expect("write config");
    let tokenizer = Tokenizer::from_model_dir(&dir.0).expect("load vision tokenizer");
    let phase_arc = if let Some(ref h) = handle {
        h.set_state(EngineState::Ready);
        h.state_arc()
    } else {
        Arc::new(AtomicU8::new(EngineState::Ready as u8))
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
        tokenizer,
        served_model_name: "xengine-mm-test".to_owned(),
        tokenizer_mode: "auto".to_owned(),
        enable_prefix_caching: true,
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn multimodal_chat_completions_accepts_vision_models_and_rejects_text_only_or_unsupported() {
    let img_url = tiny_png_data_url(64, 64);

    // 1. Text-only model rejects image_url with HTTP 400.
    let text_handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let text_addr = spawn_server(test_state(EngineState::Ready, Some(text_handle.clone()))).await;
    let img_req = json!({
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "hello"},
                {"type": "image_url", "image_url": {"url": img_url}}
            ]
        }],
        "stream": false,
        "max_tokens": 4
    })
    .to_string();
    let img_req_clone = img_req.clone();
    let (status_txt, _, body_txt) = tokio::task::spawn_blocking(move || {
        http(
            text_addr,
            "POST",
            "/v1/chat/completions",
            Some(&img_req_clone),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(
        status_txt, 400,
        "text-only must reject image_url: {body_txt}"
    );
    text_handle.shutdown();
    let _ = text_handle.join(Duration::from_secs(2));

    // 2. Qwen4 vision model accepts image_url and rejects audio.
    let qwen_handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1, 2],
        ..Default::default()
    });
    let qwen_cfg = r#"{
        "model_type": "qwen4_moe",
        "language_model_only": false,
        "image_token_id": 248056,
        "video_token_id": 248057,
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
        "vision_config": {
            "model_type": "qwen4_moe_vision",
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2
        }
    }"#;
    let qwen_added = r#",
        {"id": 248044, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 248045, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 248053, "content": "<|vision_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 248054, "content": "<|vision_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 248056, "content": "<|image_pad|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 248057, "content": "<|video_pad|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
    "#;
    let qwen_addr = spawn_server(vision_test_state(
        qwen_cfg,
        qwen_added,
        Some(qwen_handle.clone()),
    ))
    .await;
    let img_req_q = img_req.clone();
    let (status_q, _, body_q) = tokio::task::spawn_blocking(move || {
        http(
            qwen_addr,
            "POST",
            "/v1/chat/completions",
            Some(&img_req_q),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(
        status_q, 200,
        "Qwen4 vision must accept image_url: {body_q}"
    );

    let audio_req = json!({
        "messages": [{
            "role": "user",
            "content": [{"type": "input_audio", "text": "x"}]
        }],
        "stream": false
    })
    .to_string();
    let (status_aud, _, body_aud) = tokio::task::spawn_blocking(move || {
        http(
            qwen_addr,
            "POST",
            "/v1/chat/completions",
            Some(&audio_req),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status_aud, 400, "audio must still be rejected: {body_aud}");
    qwen_handle.shutdown();
    let _ = qwen_handle.join(Duration::from_secs(2));

    // 3. DeepSeek-V4.1 vision model accepts image_url and rejects video_url.
    let ds_handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1, 2],
        ..Default::default()
    });
    let ds_cfg = r#"{
        "model_type": "deepseek_v41",
        "image_token_id": 129264,
        "vision_config": {
            "model_type": "deepseek_v41_vision",
            "patch_size": 14,
            "downsample_ratio": 3,
            "max_image_tokens": 1024,
            "min_pixels": 295936
        }
    }"#;
    let ds_added = r#",
        {"id": 129264, "content": "<｜deepseek_image｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
    "#;
    let ds_addr = spawn_server(vision_test_state(ds_cfg, ds_added, Some(ds_handle.clone()))).await;
    let (status_ds, _, body_ds) = tokio::task::spawn_blocking(move || {
        http(ds_addr, "POST", "/v1/chat/completions", Some(&img_req), &[])
    })
    .await
    .expect("join");
    assert_eq!(
        status_ds, 200,
        "DeepSeek-V4.1 vision must accept image_url: {body_ds}"
    );

    let vid_req = json!({
        "messages": [{
            "role": "user",
            "content": [{"type": "video_url", "video_url": {"url": [tiny_png_data_url(32, 32)]}}]
        }],
        "stream": false
    })
    .to_string();
    let (status_vid, _, body_vid) = tokio::task::spawn_blocking(move || {
        http(ds_addr, "POST", "/v1/chat/completions", Some(&vid_req), &[])
    })
    .await
    .expect("join");
    assert_eq!(
        status_vid, 400,
        "DeepSeek-V4.1 image-only model must reject video_url: {body_vid}"
    );
    ds_handle.shutdown();
    let _ = ds_handle.join(Duration::from_secs(2));
}
