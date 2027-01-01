// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

use super::*;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn completions_non_streaming_text_tokens_batch_echo_suffix_and_logprobs() {
    let script = xe_scheduler::MockScript {
        tokens: vec![1, 2, 3],
        ..Default::default()
    };
    let handle = xe_scheduler::spawn_mock(script);
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let addr = spawn_server(state).await;

    // 1. Single string prompt with echo, suffix, and logprobs.
    let body = json!({
        "model": "xengine-test",
        "prompt": "hi",
        "max_tokens": 3,
        "echo": true,
        "suffix": " END",
        "logprobs": 2,
        "temperature": 0.0
    })
    .to_string();
    let (status, head, resp) = tokio::task::spawn_blocking(move || {
        http(addr, "POST", "/v1/completions", Some(&body), &[])
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "unexpected response: {resp}");
    assert!(head.to_ascii_lowercase().contains("x-request-id: cmpl-"));
    let v: Value = serde_json::from_str(&resp).expect("json");
    assert_eq!(v["object"], "text_completion");
    assert_eq!(v["model"], "xengine-test");
    assert_eq!(v["choices"][0]["index"], 0);
    assert!(
        v["choices"][0]["text"]
            .as_str()
            .expect("text")
            .starts_with("hi")
    );
    assert!(
        v["choices"][0]["text"]
            .as_str()
            .expect("text")
            .ends_with(" END")
    );
    assert_eq!(
        v["choices"][0]["logprobs"]["tokens"]
            .as_array()
            .map(Vec::len),
        Some(3)
    );
    assert_eq!(
        v["choices"][0]["logprobs"]["token_logprobs"]
            .as_array()
            .map(Vec::len),
        Some(3)
    );
    assert_eq!(
        v["choices"][0]["logprobs"]["text_offset"][0].as_u64(),
        Some(2)
    );
    assert_eq!(v["usage"]["prompt_tokens"], 1);
    assert_eq!(v["usage"]["completion_tokens"], 3);
    assert_eq!(v["usage"]["total_tokens"], 4);

    // 2. Batch token-ID prompts.
    let batch_body = json!({
        "model": "xengine-test",
        "prompt": [[4], [1, 2]],
        "max_tokens": 3,
        "temperature": 0.0
    })
    .to_string();
    let (st2, _, r2) = tokio::task::spawn_blocking(move || {
        http(addr, "POST", "/v1/completions", Some(&batch_body), &[])
    })
    .await
    .expect("join");
    assert_eq!(st2, 200, "batch failed: {r2}");
    let v2: Value = serde_json::from_str(&r2).expect("json");
    assert_eq!(v2["choices"].as_array().map(Vec::len), Some(2));
    assert_eq!(v2["choices"][0]["index"], 0);
    assert_eq!(v2["choices"][1]["index"], 1);
    assert_eq!(v2["usage"]["prompt_tokens"], 3);
    assert_eq!(v2["usage"]["completion_tokens"], 6);

    // 3. Reject invalid parameters cleanly.
    for bad in [
        json!({"model": "wrong-model", "prompt": "hi"}),
        json!({"prompt": "hi", "max_tokens": 0}),
        json!({"prompt": "hi", "n": 2}),
        json!({"prompt": "hi", "best_of": 2}),
        json!({"prompt": []}),
        json!({"prompt": [99999]}),
        json!({"prompt": "hi", "use_beam_search": true}),
    ] {
        let payload = bad.to_string();
        let (st, _, b) = tokio::task::spawn_blocking(move || {
            http(addr, "POST", "/v1/completions", Some(&payload), &[])
        })
        .await
        .expect("join");
        assert_eq!(st, 400, "expected 400 for {bad}, got {st}: {b}");
    }

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn completions_streaming_sse_stop_and_usage_and_done_uniqueness() {
    let script = xe_scheduler::MockScript {
        tokens: vec![1, 2, 3],
        ..Default::default()
    };
    let handle = xe_scheduler::spawn_mock(script);
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let addr = spawn_server(state).await;

    let body = json!({
        "model": "xengine-test",
        "prompt": "hi",
        "max_tokens": 3,
        "stream": true,
        "stream_options": {"include_usage": true},
        "echo": true,
        "stop": "world",
        "temperature": 0.0
    })
    .to_string();
    let (status, head, sse) = tokio::task::spawn_blocking(move || {
        http(addr, "POST", "/v1/completions", Some(&body), &[])
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "stream failed: {sse}");
    assert!(
        head.to_ascii_lowercase()
            .contains("content-type: text/event-stream")
    );
    let done_count = sse.matches("data: [DONE]").count();
    assert_eq!(done_count, 1, "expected exactly one [DONE], got:\n{sse}");
    let mut saw_echo = false;
    let mut saw_stop = false;
    let mut saw_usage = false;
    for line in sse.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            continue;
        }
        let chunk: Value = serde_json::from_str(data).expect("chunk json");
        assert_eq!(chunk["object"], "text_completion");
        if chunk["choices"].as_array().is_some_and(Vec::is_empty) && chunk["usage"].is_object() {
            saw_usage = true;
            assert_eq!(chunk["usage"]["prompt_tokens"], 1);
        } else {
            if chunk["choices"][0]["text"] == "hi" {
                saw_echo = true;
            }
            if chunk["choices"][0]["finish_reason"] == "stop" {
                saw_stop = true;
            }
        }
    }
    assert!(saw_echo, "missing echo chunk in SSE:\n{sse}");
    assert!(saw_stop, "missing stop finish_reason in SSE:\n{sse}");
    assert!(saw_usage, "missing usage chunk in SSE:\n{sse}");

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tokenize_and_detokenize_support_prompt_chat_and_auth() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let mut state = Arc::try_unwrap(test_state(EngineState::Ready, Some(handle.clone())))
        .ok()
        .expect("unique test state");
    state.api_key = Some(SecretToken::new("tok-secret".to_owned()));
    state.enable_prefix_caching = true;
    let addr = spawn_server(Arc::new(state)).await;

    // 1. Missing bearer token -> 401.
    let body = json!({"prompt": "hello world"}).to_string();
    let (st_unauth, _, _) =
        tokio::task::spawn_blocking(move || http(addr, "POST", "/tokenize", Some(&body), &[]))
            .await
            .expect("join");
    assert_eq!(st_unauth, 401);

    let auth = [("Authorization", "Bearer tok-secret")];

    // 2. Prompt tokenize with token_strs.
    let body2 = json!({
        "model": "xengine-test",
        "prompt": "hello world !",
        "return_token_strs": true
    })
    .to_string();
    let (st_tok, _, b_tok) =
        tokio::task::spawn_blocking(move || http(addr, "POST", "/tokenize", Some(&body2), &auth))
            .await
            .expect("join");
    assert_eq!(st_tok, 200, "tokenize failed: {b_tok}");
    let v_tok: Value = serde_json::from_str(&b_tok).expect("json");
    assert_eq!(v_tok["count"], 3);
    assert_eq!(v_tok["max_model_len"], 4096);
    assert_eq!(v_tok["tokens"], json!([1, 2, 3]));
    assert_eq!(v_tok["token_strs"].as_array().map(Vec::len), Some(3));

    // 3. Chat tokenize.
    let chat_tok = json!({
        "model": "xengine-test",
        "messages": [{"role": "user", "content": "hello world"}]
    })
    .to_string();
    let (st_chat, _, b_chat) = tokio::task::spawn_blocking(move || {
        http(addr, "POST", "/tokenize", Some(&chat_tok), &auth)
    })
    .await
    .expect("join");
    assert_eq!(st_chat, 200, "chat tokenize failed: {b_chat}");
    let v_chat: Value = serde_json::from_str(&b_chat).expect("json");
    assert!(v_chat["count"].as_u64().unwrap_or(0) >= 2);
    assert!(v_chat["token_strs"].is_null());

    // 4. Reject both prompt and messages, or neither.
    let both = json!({"prompt": "hi", "messages": [{"role": "user", "content": "hi"}]}).to_string();
    let (st_both, _, _) =
        tokio::task::spawn_blocking(move || http(addr, "POST", "/tokenize", Some(&both), &auth))
            .await
            .expect("join");
    assert_eq!(st_both, 400);

    let neither = json!({"model": "xengine-test"}).to_string();
    let (st_neither, _, _) =
        tokio::task::spawn_blocking(move || http(addr, "POST", "/tokenize", Some(&neither), &auth))
            .await
            .expect("join");
    assert_eq!(st_neither, 400);

    let no_gen = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "add_generation_prompt": false
    })
    .to_string();
    let (st_no_gen, _, _) =
        tokio::task::spawn_blocking(move || http(addr, "POST", "/tokenize", Some(&no_gen), &auth))
            .await
            .expect("join");
    assert_eq!(st_no_gen, 400);

    // 5. Detokenize round-trip.
    let detok = json!({"model": "xengine-test", "tokens": [1, 2, 3]}).to_string();
    let (st_detok, _, b_detok) =
        tokio::task::spawn_blocking(move || http(addr, "POST", "/detokenize", Some(&detok), &auth))
            .await
            .expect("join");
    assert_eq!(st_detok, 200, "detokenize failed: {b_detok}");
    let v_detok: Value = serde_json::from_str(&b_detok).expect("json");
    let decoded = v_detok["prompt"].as_str().expect("prompt str");
    assert!(decoded.contains("hello") && decoded.contains("world"));

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admin_reset_prefix_cache_works_when_ready_and_rejects_draining() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let addr = spawn_server(Arc::clone(&state)).await;

    let (st1, _, b1) = tokio::task::spawn_blocking(move || {
        http(addr, "POST", "/admin/reset-prefix-cache", None, &[])
    })
    .await
    .expect("join");
    assert_eq!(st1, 200, "reset-prefix-cache failed: {b1}");
    let v1: Value = serde_json::from_str(&b1).expect("json");
    assert_eq!(v1["success"], true);
    assert_eq!(v1["evicted_pages"], 0);

    // Draining must return 503.
    state.set_phase(EngineState::Draining);
    let (st2, _, _) = tokio::task::spawn_blocking(move || {
        http(addr, "POST", "/admin/reset-prefix-cache", None, &[])
    })
    .await
    .expect("join");
    assert_eq!(st2, 503);

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}
