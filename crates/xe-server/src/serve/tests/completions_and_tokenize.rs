// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

use super::*;
use futures_util::StreamExt;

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
async fn completions_logprobs_unicode_echo_multitoken_stop_and_null_missing_lp() {
    let tokenizer = test_tokenizer();
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());

    // 1. Chinese echo ("你好" = 2 Unicode chars, 6 UTF-8 bytes) + multi-token stop ("world !")
    //    + missing logprob (None => null, never fabricated 0.0).
    let (tx, mut rx) = mpsc::unbounded_channel();
    tx.send(LoopEvent::Token {
        request_id: 1,
        token: 1, // "hello"
        logprob: None,
        cached_tokens: 0,
    })
    .expect("send tok1");
    tx.send(LoopEvent::Token {
        request_id: 1,
        token: 2, // "world"
        logprob: Some(xe_scheduler::StepLogprob {
            token: 2,
            logprob: -0.25,
            top_logprobs: vec![],
        }),
        cached_tokens: 0,
    })
    .expect("send tok2");
    tx.send(LoopEvent::Token {
        request_id: 1,
        token: 3, // "!"
        logprob: Some(xe_scheduler::StepLogprob {
            token: 3,
            logprob: -0.5,
            top_logprobs: vec![],
        }),
        cached_tokens: 0,
    })
    .expect("send tok3");
    tx.send(LoopEvent::Finished {
        request_id: 1,
        reason: LoopFinishReason::Length,
        cached_tokens: 0,
    })
    .expect("send fin");
    drop(tx);

    let mut guard = CancelGuard {
        handle: Some(handle.clone()),
        request_id: 1,
        armed: true,
    };
    let collected = completions::collect_completion_non_stream(
        &mut rx,
        completions::NonStreamCollectParams {
            tokenizer: &tokenizer,
            stops: vec!["world !".to_owned()],
            echo_text: "你好".to_owned(),
            suffix: "",
            enable_logprobs: true,
            handle: &handle,
            loop_request_id: 1,
        },
        &mut guard,
    )
    .await
    .expect("collect non-stream");

    assert_eq!(collected.finish_reason, "stop");
    assert_eq!(collected.text, "你好hello ");
    let lp = collected.logprobs.expect("logprobs");
    // Only visible token "hello" must remain; stop tokens "world" and "!" must be excluded.
    assert_eq!(lp["tokens"], json!(["hello"]));
    // Missing logprob must serialize as null (never 0.0).
    assert_eq!(lp["token_logprobs"], json!([null]));
    assert_eq!(lp["top_logprobs"], json!([null]));
    // Offset must be Unicode char count of "你好" (2), NOT UTF-8 byte length (6).
    assert_eq!(lp["text_offset"], json!([2]));

    // 2. Streaming path with identical inputs must emit identical visible logprobs and offsets.
    let (stx, srx) = mpsc::channel(16);
    stx.send(LoopEvent::Token {
        request_id: 2,
        token: 1,
        logprob: None,
        cached_tokens: 0,
    })
    .await
    .expect("send tok1");
    stx.send(LoopEvent::Token {
        request_id: 2,
        token: 2,
        logprob: Some(xe_scheduler::StepLogprob {
            token: 2,
            logprob: -0.25,
            top_logprobs: vec![],
        }),
        cached_tokens: 0,
    })
    .await
    .expect("send tok2");
    stx.send(LoopEvent::Token {
        request_id: 2,
        token: 3,
        logprob: Some(xe_scheduler::StepLogprob {
            token: 3,
            logprob: -0.5,
            top_logprobs: vec![],
        }),
        cached_tokens: 0,
    })
    .await
    .expect("send tok3");
    drop(stx);

    let sse_stream =
        completions::build_completion_sse_stream(completions::CompletionStreamParams {
            rx: srx,
            overflowed: Arc::new(AtomicBool::new(false)),
            decoder: StreamDecoder::new(&tokenizer, vec!["world !".to_owned()]),
            guard: CancelGuard {
                handle: Some(handle.clone()),
                request_id: 2,
                armed: true,
            },
            handle: handle.clone(),
            tokenizer: tokenizer.clone(),
            loop_id: 2,
            req_id: "cmpl-stream-align".to_owned(),
            model: "xengine-test".to_owned(),
            created: 1,
            include_usage: false,
            prompt_tokens: 1,
            echo_pending: Some("你好".to_owned()),
            logprobs: Some(completions::VisibleLogprobsTracker::new("你好")),
            suffix: String::new(),
            otlp: None,
            traceparent: None,
            received_unix_ns: 0,
        });
    let chunks: Vec<String> = sse_stream
        .map(|item| String::from_utf8_lossy(&item.expect("infallible")).into_owned())
        .collect()
        .await;
    let joined = chunks.concat();
    assert_eq!(joined.matches("data: [DONE]").count(), 1);
    let mut emitted_tokens = Vec::new();
    let mut emitted_lps = Vec::new();
    let mut emitted_offsets = Vec::new();
    for line in joined.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            continue;
        }
        let v: Value = serde_json::from_str(data).expect("chunk json");
        if let Some(obj) = v["choices"][0]["logprobs"].as_object() {
            emitted_tokens.extend(obj["tokens"].as_array().expect("tokens").iter().cloned());
            emitted_lps.extend(
                obj["token_logprobs"]
                    .as_array()
                    .expect("token_logprobs")
                    .iter()
                    .cloned(),
            );
            emitted_offsets.extend(
                obj["text_offset"]
                    .as_array()
                    .expect("text_offset")
                    .iter()
                    .cloned(),
            );
        }
    }
    assert_eq!(Value::Array(emitted_tokens), lp["tokens"]);
    assert_eq!(Value::Array(emitted_lps), lp["token_logprobs"]);
    assert_eq!(Value::Array(emitted_offsets), lp["text_offset"]);

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn completions_fault_injection_premature_close_and_sse_overflow_report_error() {
    let tokenizer = test_tokenizer();
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());

    // 1. Non-streaming premature channel closure must fail (never report fake `length`).
    let (tx, mut rx) = mpsc::unbounded_channel();
    tx.send(LoopEvent::Token {
        request_id: 10,
        token: 1,
        logprob: None,
        cached_tokens: 0,
    })
    .expect("send tok");
    drop(tx);
    let mut guard = CancelGuard {
        handle: Some(handle.clone()),
        request_id: 10,
        armed: true,
    };
    let err = completions::collect_completion_non_stream(
        &mut rx,
        completions::NonStreamCollectParams {
            tokenizer: &tokenizer,
            stops: vec![],
            echo_text: String::new(),
            suffix: "",
            enable_logprobs: false,
            handle: &handle,
            loop_request_id: 10,
        },
        &mut guard,
    )
    .await
    .err()
    .expect("premature close must return Err");
    assert!(err.contains("terminal event"), "unexpected error: {err}");

    // 2. Streaming overflow with a queued Finished event must STILL fail as stream_overflow
    //    with exactly one `[DONE]` and NO normal finish_reason / usage chunk.
    let (stx, srx) = mpsc::channel(4);
    stx.send(LoopEvent::Token {
        request_id: 11,
        token: 1,
        logprob: None,
        cached_tokens: 0,
    })
    .await
    .expect("send tok");
    stx.send(LoopEvent::Finished {
        request_id: 11,
        reason: LoopFinishReason::Length,
        cached_tokens: 0,
    })
    .await
    .expect("send fin");
    drop(stx);
    let overflowed = Arc::new(AtomicBool::new(true));
    let sse_stream =
        completions::build_completion_sse_stream(completions::CompletionStreamParams {
            rx: srx,
            overflowed,
            decoder: StreamDecoder::new(&tokenizer, vec![]),
            guard: CancelGuard {
                handle: Some(handle.clone()),
                request_id: 11,
                armed: true,
            },
            handle: handle.clone(),
            tokenizer: tokenizer.clone(),
            loop_id: 11,
            req_id: "cmpl-overflow".to_owned(),
            model: "xengine-test".to_owned(),
            created: 1,
            include_usage: true,
            prompt_tokens: 1,
            echo_pending: None,
            logprobs: None,
            suffix: String::new(),
            otlp: None,
            traceparent: None,
            received_unix_ns: 0,
        });
    let body = sse_stream
        .map(|item| String::from_utf8_lossy(&item.expect("infallible")).into_owned())
        .collect::<Vec<_>>()
        .await
        .concat();
    assert_eq!(body.matches("data: [DONE]").count(), 1, "body:\n{body}");
    assert!(
        body.contains("\"stream_overflow\""),
        "expected stream_overflow error frame in SSE:\n{body}"
    );
    assert!(
        !body.contains("\"finish_reason\":\"length\""),
        "overflow must not emit normal finish_reason:\n{body}"
    );
    assert!(
        !body.contains("\"usage\":"),
        "overflow must not emit usage chunk:\n{body}"
    );

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tokenize_and_detokenize_support_prompt_chat_bounds_and_auth() {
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

    // 4. Reject invalid tokenize requests.
    for payload in [
        json!({"prompt": "hi", "messages": [{"role": "user", "content": "hi"}]}),
        json!({"model": "xengine-test"}),
        json!({"messages": [{"role": "user", "content": "hi"}], "add_generation_prompt": false}),
    ] {
        let s = payload.to_string();
        let (st, _, b) =
            tokio::task::spawn_blocking(move || http(addr, "POST", "/tokenize", Some(&s), &auth))
                .await
                .expect("join");
        assert_eq!(st, 400, "expected 400 for {payload}, got {st}: {b}");
    }

    // 5. Detokenize round-trip and out-of-vocab rejection.
    let detok = json!({"model": "xengine-test", "tokens": [1, 2, 3]}).to_string();
    let (st_detok, _, b_detok) =
        tokio::task::spawn_blocking(move || http(addr, "POST", "/detokenize", Some(&detok), &auth))
            .await
            .expect("join");
    assert_eq!(st_detok, 200, "detokenize failed: {b_detok}");
    let v_detok: Value = serde_json::from_str(&b_detok).expect("json");
    let decoded = v_detok["prompt"].as_str().expect("prompt str");
    assert!(decoded.contains("hello") && decoded.contains("world"));

    let bad_detok = json!({"model": "xengine-test", "tokens": [1, 99999]}).to_string();
    let (st_bad_detok, _, b_bad_detok) = tokio::task::spawn_blocking(move || {
        http(addr, "POST", "/detokenize", Some(&bad_detok), &auth)
    })
    .await
    .expect("join");
    assert_eq!(
        st_bad_detok, 400,
        "expected 400 for oob token: {b_bad_detok}"
    );

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admin_reset_prefix_cache_reports_false_while_active_and_true_when_idle() {
    let script = xe_scheduler::MockScript {
        tokens: vec![1, 2, 3],
        per_token_delay: Duration::from_millis(60),
        ..Default::default()
    };
    let handle = xe_scheduler::spawn_mock(script);
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let addr = spawn_server(Arc::clone(&state)).await;

    // 1. Submit an in-flight request that holds an active slot for ~180ms.
    let (tx, mut rx) = mpsc::unbounded_channel();
    let _req_id = handle
        .submit(SubmitRequest {
            prompt_tokens: vec![4],
            cache_key_tokens: None,
            cache_scope: xe_kv::CacheScope::default(),
            multimodal: None,
            max_new_tokens: 3,
            sampling: SamplingParams::default(),
            constraint: None,
            kv_pull_hint_tokens: 0,
            sink: Arc::new(move |ev| {
                let _ = tx.send(ev);
            }),
        })
        .expect("submit active req");
    // Wait until the first token arrives so the sequence is guaranteed active in the mock loop.
    let first = tokio::time::timeout(Duration::from_secs(2), rx.recv())
        .await
        .expect("timeout waiting for first token");
    assert!(matches!(first, Some(LoopEvent::Token { .. })));

    let (st_busy, _, b_busy) = tokio::task::spawn_blocking(move || {
        http(addr, "POST", "/admin/reset-prefix-cache", None, &[])
    })
    .await
    .expect("join");
    assert_eq!(st_busy, 200, "reset while busy failed: {b_busy}");
    let v_busy: Value = serde_json::from_str(&b_busy).expect("json");
    assert_eq!(v_busy["success"], false);

    // Wait for the active sequence to finish completely.
    while let Some(ev) = rx.recv().await {
        if matches!(ev, LoopEvent::Finished { .. }) {
            break;
        }
    }

    let (st_idle, _, b_idle) = tokio::task::spawn_blocking(move || {
        http(addr, "POST", "/admin/reset-prefix-cache", None, &[])
    })
    .await
    .expect("join");
    assert_eq!(st_idle, 200, "reset while idle failed: {b_idle}");
    let v_idle: Value = serde_json::from_str(&b_idle).expect("json");
    assert_eq!(v_idle["success"], true);
    assert_eq!(v_idle["evicted_pages"], 0);

    // Draining must return 503.
    state.set_phase(EngineState::Draining);
    let (st_drain, _, _) = tokio::task::spawn_blocking(move || {
        http(addr, "POST", "/admin/reset-prefix-cache", None, &[])
    })
    .await
    .expect("join");
    assert_eq!(st_drain, 503);

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}
