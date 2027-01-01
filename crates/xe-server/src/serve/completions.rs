// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! `POST /v1/completions`: OpenAI text completions endpoint backed directly by `ServeLoop`.

use super::*;

const DEFAULT_COMPLETION_MAX_TOKENS: usize = 16;

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum CompletionPrompt {
    SingleText(String),
    TextList(Vec<String>),
    SingleTokens(Vec<u32>),
    TokenLists(Vec<Vec<u32>>),
}

#[derive(Debug, Deserialize)]
struct CompletionRequest {
    #[serde(default)]
    model: Option<String>,
    prompt: CompletionPrompt,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    stop: Option<StopField>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    n: Option<u32>,
    #[serde(default)]
    best_of: Option<u32>,
    #[serde(default)]
    seed: Option<i64>,
    #[serde(default)]
    ignore_eos: Option<bool>,
    #[serde(default)]
    echo: Option<bool>,
    #[serde(default)]
    suffix: Option<String>,
    #[serde(default)]
    logprobs: Option<u32>,
    #[serde(default)]
    presence_penalty: Option<f64>,
    #[serde(default)]
    frequency_penalty: Option<f64>,
    #[serde(default)]
    repetition_penalty: Option<f64>,
    #[serde(default)]
    min_p: Option<f64>,
    #[serde(default = "default_add_special_tokens")]
    add_special_tokens: bool,
    #[serde(default)]
    user: Option<String>,
    #[serde(flatten)]
    extra: BTreeMap<String, Value>,
}

fn default_add_special_tokens() -> bool {
    true
}

struct EncodedPromptItem {
    index: usize,
    token_ids: Vec<i32>,
    echo_text: String,
}

const UNSUPPORTED_COMPLETION_PARAMS: &[&str] = &["logit_bias", "use_beam_search"];

fn extract_completion_request_id(headers: &HeaderMap, state: &AppState) -> String {
    for header_name in ["x-nebula-request-id", "x-request-id"] {
        if let Some(value) = headers.get(header_name)
            && let Ok(text) = value.to_str()
            && !text.trim().is_empty()
        {
            return text.trim().to_owned();
        }
    }
    let counter = state.request_counter.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_nanos())
        .unwrap_or(0);
    format!("cmpl-{nanos:x}-{counter:x}")
}

fn reject_unsupported_completion(request: &CompletionRequest) -> Option<Response> {
    if request.max_tokens == Some(0) {
        return Some(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_parameter",
            "max_tokens must be >= 1",
        ));
    }
    if let Some(n) = request.n
        && n != 1
    {
        return Some(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_parameter",
            &format!("n={n} is not supported"),
        ));
    }
    if let Some(best_of) = request.best_of
        && best_of != 1
    {
        return Some(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_parameter",
            &format!("best_of={best_of} is not supported"),
        ));
    }
    if let Some(opts) = &request.stream_options
        && let Some(unknown) = opts.extra.keys().next()
    {
        return Some(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_parameter",
            &format!("unsupported stream_options parameter `{unknown}`"),
        ));
    }
    if let Some((unsupported, value)) = request.extra.iter().find(|(k, v)| {
        !v.is_null()
            && *v != &Value::Bool(false)
            && UNSUPPORTED_COMPLETION_PARAMS.contains(&k.as_str())
    }) {
        return Some(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_parameter",
            &format!("unsupported parameter `{unsupported}` ({value})"),
        ));
    }
    None
}

#[expect(
    clippy::result_large_err,
    reason = "structured OpenAI HTTP error on failure path"
)]
fn encode_prompts(
    prompt: CompletionPrompt,
    add_special_tokens: bool,
    echo: bool,
    tokenizer: &Tokenizer,
) -> Result<Vec<EncodedPromptItem>, Response> {
    let vocab_size = tokenizer.vocab_size();
    let encode_text = |text: String, index: usize| -> Result<EncodedPromptItem, Response> {
        let ids = if add_special_tokens {
            tokenizer.encode(&text)
        } else {
            tokenizer.encode_plain(&text)
        }
        .map_err(|err| {
            error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_parameter",
                &err.to_string(),
            )
        })?;
        if ids.is_empty() {
            return Err(error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_parameter",
                "prompt must produce at least one token",
            ));
        }
        Ok(EncodedPromptItem {
            index,
            token_ids: ids.into_iter().map(|id| id as i32).collect(),
            echo_text: if echo { text } else { String::new() },
        })
    };
    let encode_tokens = |ids: Vec<u32>, index: usize| -> Result<EncodedPromptItem, Response> {
        if ids.is_empty() {
            return Err(error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_parameter",
                "prompt token list must not be empty",
            ));
        }
        if let Some(&bad) = ids.iter().find(|&&id| (id as usize) >= vocab_size) {
            return Err(error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_parameter",
                &format!("prompt token id {bad} exceeds vocab_size={vocab_size}"),
            ));
        }
        let echo_text = if echo {
            tokenizer.decode(&ids)
        } else {
            String::new()
        };
        Ok(EncodedPromptItem {
            index,
            token_ids: ids.into_iter().map(|id| id as i32).collect(),
            echo_text,
        })
    };

    match prompt {
        CompletionPrompt::SingleText(text) => Ok(vec![encode_text(text, 0)?]),
        CompletionPrompt::TextList(items) => {
            if items.is_empty() {
                return Err(error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_parameter",
                    "prompt array must not be empty",
                ));
            }
            items
                .into_iter()
                .enumerate()
                .map(|(idx, text)| encode_text(text, idx))
                .collect()
        }
        CompletionPrompt::SingleTokens(ids) => Ok(vec![encode_tokens(ids, 0)?]),
        CompletionPrompt::TokenLists(lists) => {
            if lists.is_empty() {
                return Err(error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_parameter",
                    "prompt array must not be empty",
                ));
            }
            lists
                .into_iter()
                .enumerate()
                .map(|(idx, ids)| encode_tokens(ids, idx))
                .collect()
        }
    }
}

struct LegacyLogprobsAccumulator {
    tokens: Vec<String>,
    token_logprobs: Vec<f32>,
    top_logprobs: Vec<serde_json::Map<String, Value>>,
    text_offset: Vec<usize>,
    cursor_offset: usize,
}

impl LegacyLogprobsAccumulator {
    fn new(initial_offset: usize) -> Self {
        Self {
            tokens: Vec::new(),
            token_logprobs: Vec::new(),
            top_logprobs: Vec::new(),
            text_offset: Vec::new(),
            cursor_offset: initial_offset,
        }
    }

    fn push(
        &mut self,
        tokenizer: &Tokenizer,
        token: u32,
        info: Option<&xe_scheduler::StepLogprob>,
    ) {
        let (tok_str, _) = tokenizer.decode_single_token(token);
        let chosen_lp = info.map_or(0.0, |lp| lp.logprob);
        let mut top_map = serde_json::Map::new();
        if let Some(lp) = info {
            for cand in &lp.top_logprobs {
                let (cand_str, _) = tokenizer.decode_single_token(cand.token);
                top_map.insert(cand_str, json!(cand.logprob));
            }
        }
        if !top_map.contains_key(&tok_str) {
            top_map.insert(tok_str.clone(), json!(chosen_lp));
        }
        self.text_offset.push(self.cursor_offset);
        self.cursor_offset += tok_str.len();
        self.tokens.push(tok_str);
        self.token_logprobs.push(chosen_lp);
        self.top_logprobs.push(top_map);
    }

    fn to_json(&self) -> Value {
        json!({
            "tokens": self.tokens,
            "token_logprobs": self.token_logprobs,
            "top_logprobs": self.top_logprobs,
            "text_offset": self.text_offset,
        })
    }
}

fn completion_chunk_json(
    id: &str,
    model: &str,
    created: u64,
    index: usize,
    text: &str,
    logprobs: Option<Value>,
    finish_reason: Option<&str>,
) -> String {
    json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": index,
            "text": text,
            "logprobs": logprobs,
            "finish_reason": finish_reason,
        }],
    })
    .to_string()
}

fn completion_usage_chunk_json(
    id: &str,
    model: &str,
    created: u64,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: usize,
) -> String {
    json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [],
        "usage": usage_json(prompt_tokens, completion_tokens, None, cached_tokens),
    })
    .to_string()
}

pub(super) async fn completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    let request_id = extract_completion_request_id(&headers, &state);
    if let Some(response) = authorize_bearer(&headers, &state) {
        return with_request_id(response, &request_id);
    }
    let identity = state.identity.clone();
    let response = completions_authorized(state, headers, body, request_id).await;
    with_identity_headers(response, &identity)
}

async fn completions_authorized(
    state: Arc<AppState>,
    headers: HeaderMap,
    body: Body,
    request_id: String,
) -> Response {
    let received_unix_ns = crate::otlp::now_unix_ns();
    let traceparent = extract_traceparent(&headers).map(str::to_owned);
    let kv_pull_hint_tokens = extract_kv_pull_hint_tokens(&headers);

    let raw_bytes = match axum::body::to_bytes(body, MAX_HTTP_BODY_BYTES).await {
        Ok(bytes) => bytes,
        Err(_) => {
            return with_request_id(
                error_response(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "invalid_request_error",
                    "payload_too_large",
                    "request body exceeds maximum size of 64 MiB",
                ),
                &request_id,
            );
        }
    };
    let request: CompletionRequest = match serde_json::from_slice(&raw_bytes) {
        Ok(parsed) => parsed,
        Err(err) => {
            return with_request_id(
                error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_json",
                    &format!("invalid completion JSON body: {err}"),
                ),
                &request_id,
            );
        }
    };
    drop(raw_bytes);

    if let Some(response) = lifecycle_error(&state) {
        return with_request_id(response, &request_id);
    }
    if let Some(model) = request.model.as_deref()
        && model != state.served_model_name
    {
        return with_request_id(
            error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "model_not_found",
                &format!(
                    "model `{model}` is not served by this replica (`{}`)",
                    state.served_model_name
                ),
            ),
            &request_id,
        );
    }
    if let Some(response) = reject_unsupported_completion(&request) {
        return with_request_id(response, &request_id);
    }
    let enable_logprobs = request.logprobs.is_some();
    let sampling = match resolve_sampling_fields(
        &SamplingRequestFields {
            temperature: request.temperature,
            top_p: request.top_p,
            top_k: request.top_k,
            presence_penalty: request.presence_penalty,
            frequency_penalty: request.frequency_penalty,
            repetition_penalty: request.repetition_penalty,
            min_p: request.min_p,
            ignore_eos: request.ignore_eos,
            logprobs: enable_logprobs,
            top_logprobs: request.logprobs,
            seed: request.seed,
        },
        &state,
    ) {
        Ok(sampling) => sampling,
        Err(response) => return with_request_id(response, &request_id),
    };
    let stops = match normalise_stops(request.stop.clone()) {
        Ok(stops) => stops,
        Err(response) => return with_request_id(response, &request_id),
    };
    let echo = request.echo.unwrap_or(false);
    let prompts = match encode_prompts(
        request.prompt,
        request.add_special_tokens,
        echo,
        &state.tokenizer,
    ) {
        Ok(items) => items,
        Err(response) => return with_request_id(response, &request_id),
    };
    let max_new_tokens = request.max_tokens.unwrap_or(DEFAULT_COMPLETION_MAX_TOKENS);
    let capacity = state.num_kv_pages.load(Ordering::Acquire);
    for item in &prompts {
        let prompt_len = item.token_ids.len();
        if let Err(error) =
            state
                .tokenizer
                .validate_lengths(prompt_len, max_new_tokens, state.max_model_len)
        {
            let code = match error {
                TokenizerError::ContextLengthExceeded { .. } => "context_length_exceeded",
                _ => "invalid_parameter",
            };
            return with_request_id(
                error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    code,
                    &error.to_string(),
                ),
                &request_id,
            );
        }
        let page_demand =
            request_kv_page_demand(prompt_len, max_new_tokens, state.page_block_tokens);
        if page_demand > state.max_pages_per_seq || page_demand > capacity {
            return with_request_id(
                error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "context_length_exceeded",
                    &format!(
                        "request requires {page_demand} KV pages, exceeding max_pages_per_seq={} or num_kv_pages={}",
                        state.max_pages_per_seq, capacity
                    ),
                ),
                &request_id,
            );
        }
    }

    let Some(handle) = state.handle() else {
        return with_request_id(
            error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                unavailable_code(state.phase()),
                "engine is not ready",
            ),
            &request_id,
        );
    };

    let stream_mode = request.stream.unwrap_or(false);
    let include_usage = request
        .stream_options
        .as_ref()
        .is_some_and(|opts| opts.include_usage);
    let suffix = request.suffix.unwrap_or_default();
    let created = now_secs();
    let model = state.served_model_name.clone();

    if stream_mode {
        if prompts.len() > 1 {
            return with_request_id(
                error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_parameter",
                    "streaming /v1/completions currently supports a single prompt",
                ),
                &request_id,
            );
        }
        let Some(item) = prompts.into_iter().next() else {
            return with_request_id(
                error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_parameter",
                    "prompt must not be empty",
                ),
                &request_id,
            );
        };
        let prompt_tokens = item.token_ids.len();
        let (tx, rx) = mpsc::channel::<LoopEvent>(SSE_CHANNEL_CAPACITY);
        let overflowed = Arc::new(AtomicBool::new(false));
        let assigned_loop_id = Arc::new(AtomicU64::new(0));
        let sink: xe_scheduler::EventSink = {
            let overflowed = Arc::clone(&overflowed);
            let assigned_loop_id = Arc::clone(&assigned_loop_id);
            let handle_for_sink = handle.clone();
            Arc::new(move |event: LoopEvent| {
                if tx.try_send(event).is_err() {
                    overflowed.store(true, Ordering::Release);
                    let id = assigned_loop_id.load(Ordering::Acquire);
                    if id != 0 {
                        handle_for_sink.cancel(id);
                    }
                }
            })
        };
        let (loop_request_id, guard) = match submit_request_async(
            &handle,
            SubmitRequest {
                prompt_tokens: item.token_ids,
                cache_key_tokens: None,
                multimodal: None,
                max_new_tokens,
                sampling,
                constraint: None,
                kv_pull_hint_tokens,
                sink,
            },
        )
        .await
        {
            Ok((id, guard)) => {
                assigned_loop_id.store(id, Ordering::Release);
                if overflowed.load(Ordering::Acquire) {
                    handle.cancel(id);
                }
                (id, guard)
            }
            Err(err) => return with_request_id(map_submit_error(err), &request_id),
        };

        println!(
            "xengine_serve endpoint=/v1/completions request_id={request_id} traceparent={:?} loop_id={loop_request_id} prompt_tokens={prompt_tokens} max_tokens={max_new_tokens} stream=true stops={} seed={:?} user={:?}",
            traceparent,
            stops.len(),
            request.seed,
            request.user
        );

        struct CompletionStreamState {
            rx: mpsc::Receiver<LoopEvent>,
            decoder: StreamDecoder,
            guard: CancelGuard,
            handle: ServeLoopHandle,
            tokenizer: Tokenizer,
            loop_id: u64,
            req_id: String,
            model: String,
            created: u64,
            include_usage: bool,
            prompt_tokens: usize,
            enable_logprobs: bool,
            echo_pending: Option<String>,
            suffix: String,
            text_offset: usize,
            sent_done: bool,
            otlp: Option<crate::otlp::OtlpTraceExporter>,
            traceparent: Option<String>,
            received_unix_ns: u64,
            first_token_unix_ns: Option<u64>,
        }

        let echo_pending = if !item.echo_text.is_empty() {
            Some(item.echo_text)
        } else {
            None
        };
        let initial = CompletionStreamState {
            rx,
            decoder: StreamDecoder::new(&state.tokenizer, stops),
            guard,
            handle,
            tokenizer: state.tokenizer.clone(),
            loop_id: loop_request_id,
            req_id: request_id.clone(),
            model,
            created,
            include_usage,
            prompt_tokens,
            enable_logprobs,
            text_offset: echo_pending.as_ref().map_or(0, String::len),
            echo_pending,
            suffix,
            sent_done: false,
            otlp: state.otlp.clone(),
            traceparent,
            received_unix_ns,
            first_token_unix_ns: None,
        };

        let event_stream = stream::unfold(initial, |mut s| async move {
            if s.sent_done {
                return None;
            }
            let mut payloads: Vec<String> = Vec::new();
            if let Some(echo_text) = s.echo_pending.take() {
                payloads.push(format!(
                    "data: {}\n\n",
                    completion_chunk_json(
                        &s.req_id, &s.model, s.created, 0, &echo_text, None, None
                    )
                ));
            }
            match s.rx.recv().await {
                Some(LoopEvent::Token {
                    token,
                    logprob,
                    cached_tokens,
                    ..
                }) => {
                    if s.first_token_unix_ns.is_none() {
                        s.first_token_unix_ns = Some(crate::otlp::now_unix_ns());
                    }
                    let delta = s.decoder.push(token);
                    let lp_val = if s.enable_logprobs {
                        let mut acc = LegacyLogprobsAccumulator::new(s.text_offset);
                        acc.push(&s.tokenizer, token, logprob.as_ref());
                        s.text_offset = acc.cursor_offset;
                        Some(acc.to_json())
                    } else {
                        None
                    };
                    if !delta.text.is_empty() || lp_val.is_some() {
                        payloads.push(format!(
                            "data: {}\n\n",
                            completion_chunk_json(
                                &s.req_id,
                                &s.model,
                                s.created,
                                0,
                                &delta.text,
                                lp_val,
                                None,
                            )
                        ));
                    }
                    if delta.finished == Some(TokenizerFinishReason::StopString) {
                        s.guard.disarm();
                        s.handle.complete_stop(s.loop_id);
                        payloads.push(format!(
                            "data: {}\n\n",
                            completion_chunk_json(
                                &s.req_id,
                                &s.model,
                                s.created,
                                0,
                                &s.suffix,
                                None,
                                Some("stop"),
                            )
                        ));
                        if s.include_usage {
                            payloads.push(format!(
                                "data: {}\n\n",
                                completion_usage_chunk_json(
                                    &s.req_id,
                                    &s.model,
                                    s.created,
                                    s.prompt_tokens,
                                    s.decoder.token_count(),
                                    cached_tokens,
                                )
                            ));
                        }
                        payloads.push("data: [DONE]\n\n".to_owned());
                        s.sent_done = true;
                        if let Some(ref otlp) = s.otlp {
                            otlp.record(crate::otlp::RequestTraceRecord {
                                request_id: s.req_id.clone(),
                                traceparent: s.traceparent.clone(),
                                model: s.model.clone(),
                                stream: true,
                                prompt_tokens: s.prompt_tokens,
                                output_tokens: s.decoder.token_count(),
                                cached_tokens,
                                finish_reason: "stop".to_owned(),
                                received_unix_ns: s.received_unix_ns,
                                first_token_unix_ns: s.first_token_unix_ns,
                                finished_unix_ns: crate::otlp::now_unix_ns(),
                            });
                        }
                    }
                    Some((Ok::<_, std::convert::Infallible>(bytes_from(payloads)), s))
                }
                Some(LoopEvent::Finished {
                    reason,
                    cached_tokens,
                    ..
                }) => {
                    s.guard.disarm();
                    let tail = s.decoder.finish(finish_reason_to_tokenizer(reason));
                    let final_reason = if tail.finished == Some(TokenizerFinishReason::StopString) {
                        "stop"
                    } else {
                        finish_reason_text(reason)
                    };
                    let mut final_text = tail.text;
                    final_text.push_str(&s.suffix);
                    payloads.push(format!(
                        "data: {}\n\n",
                        completion_chunk_json(
                            &s.req_id,
                            &s.model,
                            s.created,
                            0,
                            &final_text,
                            None,
                            Some(final_reason),
                        )
                    ));
                    if s.include_usage {
                        payloads.push(format!(
                            "data: {}\n\n",
                            completion_usage_chunk_json(
                                &s.req_id,
                                &s.model,
                                s.created,
                                s.prompt_tokens,
                                s.decoder.token_count(),
                                cached_tokens,
                            )
                        ));
                    }
                    payloads.push("data: [DONE]\n\n".to_owned());
                    s.sent_done = true;
                    if let Some(ref otlp) = s.otlp {
                        otlp.record(crate::otlp::RequestTraceRecord {
                            request_id: s.req_id.clone(),
                            traceparent: s.traceparent.clone(),
                            model: s.model.clone(),
                            stream: true,
                            prompt_tokens: s.prompt_tokens,
                            output_tokens: s.decoder.token_count(),
                            cached_tokens,
                            finish_reason: final_reason.to_owned(),
                            received_unix_ns: s.received_unix_ns,
                            first_token_unix_ns: s.first_token_unix_ns,
                            finished_unix_ns: crate::otlp::now_unix_ns(),
                        });
                    }
                    Some((Ok::<_, std::convert::Infallible>(bytes_from(payloads)), s))
                }
                Some(LoopEvent::Failed { message, .. }) => {
                    s.guard.disarm();
                    payloads.push(format!(
                        "data: {}\n\n",
                        error_body("server_error", "engine_faulted", &message)
                    ));
                    payloads.push("data: [DONE]\n\n".to_owned());
                    s.sent_done = true;
                    Some((Ok::<_, std::convert::Infallible>(bytes_from(payloads)), s))
                }
                None => {
                    s.guard.disarm();
                    None
                }
            }
        });
        let mut response = Response::new(Body::from_stream(event_stream));
        response.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream"),
        );
        response
            .headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        return with_request_id(response, &request_id);
    }

    // Non-streaming: execute each prompt (single or batched array) through ServeLoop.
    let mut choices = Vec::with_capacity(prompts.len());
    let mut total_prompt_tokens = 0usize;
    let mut total_completion_tokens = 0usize;
    let mut total_cached_tokens = 0usize;
    let mut first_token_unix_ns: Option<u64> = None;
    let mut last_finish_reason = "length";

    for item in prompts {
        let prompt_len = item.token_ids.len();
        total_prompt_tokens += prompt_len;
        let (tx, mut rx) = mpsc::unbounded_channel::<LoopEvent>();
        let sink: xe_scheduler::EventSink = Arc::new(move |event: LoopEvent| {
            let _ = tx.send(event);
        });
        let (loop_request_id, mut guard) = match submit_request_async(
            &handle,
            SubmitRequest {
                prompt_tokens: item.token_ids,
                cache_key_tokens: None,
                multimodal: None,
                max_new_tokens,
                sampling,
                constraint: None,
                kv_pull_hint_tokens,
                sink,
            },
        )
        .await
        {
            Ok(pair) => pair,
            Err(err) => return with_request_id(map_submit_error(err), &request_id),
        };

        let mut decoder = StreamDecoder::new(&state.tokenizer, stops.clone());
        let mut text = item.echo_text;
        let mut logprobs_acc = enable_logprobs.then(|| LegacyLogprobsAccumulator::new(text.len()));
        let mut finish_reason_str = "length";
        let mut cached_tokens = 0usize;
        let mut failure: Option<String> = None;

        while let Some(event) = rx.recv().await {
            match event {
                LoopEvent::Token {
                    token,
                    logprob,
                    cached_tokens: tok_cached,
                    ..
                } => {
                    if first_token_unix_ns.is_none() {
                        first_token_unix_ns = Some(crate::otlp::now_unix_ns());
                    }
                    cached_tokens = tok_cached;
                    if let Some(ref mut acc) = logprobs_acc {
                        acc.push(&state.tokenizer, token, logprob.as_ref());
                    }
                    let delta = decoder.push(token);
                    text.push_str(&delta.text);
                    if delta.finished == Some(TokenizerFinishReason::StopString) {
                        guard.armed = false;
                        handle.complete_stop(loop_request_id);
                        finish_reason_str = "stop";
                        break;
                    }
                }
                LoopEvent::Finished {
                    reason: finished,
                    cached_tokens: fin_cached,
                    ..
                } => {
                    guard.armed = false;
                    cached_tokens = fin_cached;
                    let tail = decoder.finish(finish_reason_to_tokenizer(finished));
                    text.push_str(&tail.text);
                    finish_reason_str = if tail.finished == Some(TokenizerFinishReason::StopString)
                    {
                        "stop"
                    } else {
                        finish_reason_text(finished)
                    };
                    break;
                }
                LoopEvent::Failed { message, .. } => {
                    guard.armed = false;
                    failure = Some(message);
                    break;
                }
            }
        }
        guard.armed = false;
        if let Some(message) = failure {
            return with_request_id(
                error_response(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "server_error",
                    "engine_faulted",
                    &message,
                ),
                &request_id,
            );
        }
        text.push_str(&suffix);
        total_completion_tokens += decoder.token_count();
        total_cached_tokens += cached_tokens;
        last_finish_reason = finish_reason_str;
        choices.push(json!({
            "index": item.index,
            "text": text,
            "logprobs": logprobs_acc.map(|acc| acc.to_json()),
            "finish_reason": finish_reason_str,
        }));
    }

    if let Some(ref otlp) = state.otlp {
        otlp.record(crate::otlp::RequestTraceRecord {
            request_id: request_id.clone(),
            traceparent,
            model: model.clone(),
            stream: false,
            prompt_tokens: total_prompt_tokens,
            output_tokens: total_completion_tokens,
            cached_tokens: total_cached_tokens,
            finish_reason: last_finish_reason.to_owned(),
            received_unix_ns,
            first_token_unix_ns,
            finished_unix_ns: crate::otlp::now_unix_ns(),
        });
    }

    let body = json!({
        "id": request_id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": choices,
        "usage": usage_json(
            total_prompt_tokens,
            total_completion_tokens,
            None,
            total_cached_tokens,
        ),
    });
    with_request_id(Json(body).into_response(), &request_id)
}
