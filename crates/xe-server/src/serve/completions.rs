// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! `POST /v1/completions`: OpenAI text completions endpoint backed directly by `ServeLoop`.

use std::collections::VecDeque;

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

struct PendingLogprobToken {
    token: String,
    logprob: Option<f32>,
    top_logprobs: Option<serde_json::Map<String, Value>>,
    start_char: usize,
    end_char: usize,
}

/// Legacy OpenAI `/v1/completions` logprobs tracker aligned with visible Unicode character offsets
/// emitted by [`StreamDecoder`] (excluding stop-string truncated suffix tokens, representing
/// absent logprobs as JSON `null` rather than fabricating `0.0`, and running in O(1) amortized
/// time per token by reusing `StreamDecoder::decoded_char_count()`).
pub(super) struct VisibleLogprobsTracker {
    base_char_offset: usize,
    decoded_chars: usize,
    visible_chars: usize,
    pending: VecDeque<PendingLogprobToken>,
    tokens: Vec<String>,
    token_logprobs: Vec<Option<f32>>,
    top_logprobs: Vec<Option<serde_json::Map<String, Value>>>,
    text_offset: Vec<usize>,
}

impl VisibleLogprobsTracker {
    pub(super) fn new(echo_text: &str) -> Self {
        Self {
            base_char_offset: echo_text.chars().count(),
            decoded_chars: 0,
            visible_chars: 0,
            pending: VecDeque::new(),
            tokens: Vec::new(),
            token_logprobs: Vec::new(),
            top_logprobs: Vec::new(),
            text_offset: Vec::new(),
        }
    }

    /// Record one newly generated token using `decoder_char_count` after `StreamDecoder::push`.
    pub(super) fn observe_token(
        &mut self,
        tokenizer: &Tokenizer,
        token: u32,
        info: Option<&xe_scheduler::StepLogprob>,
        decoder_char_count: usize,
    ) {
        let (tok_str, _) = tokenizer.decode_single_token(token);
        let start_char = self.decoded_chars;
        let end_char = decoder_char_count.max(start_char);
        self.decoded_chars = end_char;

        let (chosen_lp, top_map) = match info {
            Some(lp) => {
                let mut map = serde_json::Map::new();
                for cand in &lp.top_logprobs {
                    let (cand_str, _) = tokenizer.decode_single_token(cand.token);
                    map.insert(cand_str, json!(cand.logprob));
                }
                if !map.contains_key(&tok_str) {
                    map.insert(tok_str.clone(), json!(lp.logprob));
                }
                (Some(lp.logprob), Some(map))
            }
            None => (None, None),
        };
        self.pending.push_back(PendingLogprobToken {
            token: tok_str,
            logprob: chosen_lp,
            top_logprobs: top_map,
            start_char,
            end_char,
        });
    }

    /// Advance visible emitted text and return newly committed logprob entries (if any) for SSE.
    pub(super) fn commit_visible_delta(&mut self, delta_text: &str) -> Option<Value> {
        let delta_chars = delta_text.chars().count();
        if delta_chars == 0 {
            return None;
        }
        self.visible_chars += delta_chars;
        let mut chunk_tokens = Vec::new();
        let mut chunk_lps = Vec::new();
        let mut chunk_tops = Vec::new();
        let mut chunk_offsets = Vec::new();

        while let Some(front) = self.pending.front() {
            if front.end_char <= self.visible_chars {
                if let Some(entry) = self.pending.pop_front() {
                    let offset = self.base_char_offset + entry.start_char;
                    chunk_tokens.push(entry.token.clone());
                    chunk_lps.push(entry.logprob);
                    chunk_tops.push(entry.top_logprobs.clone());
                    chunk_offsets.push(offset);

                    self.tokens.push(entry.token);
                    self.token_logprobs.push(entry.logprob);
                    self.top_logprobs.push(entry.top_logprobs);
                    self.text_offset.push(offset);
                }
            } else {
                break;
            }
        }

        if chunk_tokens.is_empty() {
            None
        } else {
            Some(json!({
                "tokens": chunk_tokens,
                "token_logprobs": chunk_lps,
                "top_logprobs": chunk_tops,
                "text_offset": chunk_offsets,
            }))
        }
    }

    /// Drop any buffered tokens truncated by a matched stop sequence.
    pub(super) fn discard_pending(&mut self) {
        self.pending.clear();
    }

    pub(super) fn to_json(&self) -> Value {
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

pub(super) struct CompletionStreamParams {
    pub(super) rx: mpsc::Receiver<LoopEvent>,
    pub(super) overflowed: Arc<AtomicBool>,
    pub(super) decoder: StreamDecoder,
    pub(super) guard: CancelGuard,
    pub(super) handle: ServeLoopHandle,
    pub(super) tokenizer: Tokenizer,
    pub(super) loop_id: u64,
    pub(super) req_id: String,
    pub(super) model: String,
    pub(super) created: u64,
    pub(super) include_usage: bool,
    pub(super) prompt_tokens: usize,
    pub(super) echo_pending: Option<String>,
    pub(super) logprobs: Option<VisibleLogprobsTracker>,
    pub(super) suffix: String,
    pub(super) otlp: Option<crate::otlp::OtlpTraceExporter>,
    pub(super) traceparent: Option<String>,
    pub(super) received_unix_ns: u64,
}

/// Drive the SSE stream for `/v1/completions`, guaranteeing explicit terminal error reporting
/// on backpressure overflow or premature channel closure and exactly one `data: [DONE]`.
pub(super) fn build_completion_sse_stream(
    params: CompletionStreamParams,
) -> impl futures_util::Stream<Item = Result<Bytes, std::convert::Infallible>> {
    struct StreamRuntime {
        p: CompletionStreamParams,
        sent_done: bool,
        first_token_unix_ns: Option<u64>,
    }

    let initial = StreamRuntime {
        p: params,
        sent_done: false,
        first_token_unix_ns: None,
    };

    stream::unfold(initial, |mut s| async move {
        if s.sent_done {
            return None;
        }
        let mut payloads: Vec<String> = Vec::new();
        let emit_overflow_terminal = |s: &mut StreamRuntime, payloads: &mut Vec<String>| -> Bytes {
            s.p.guard.disarm();
            let code = "stream_overflow";
            let message = "SSE consumer fell behind channel capacity; request cancelled";
            payloads.push(format!(
                "data: {}\n\n",
                error_body("server_error", code, message)
            ));
            payloads.push("data: [DONE]\n\n".to_owned());
            s.sent_done = true;
            if let Some(ref otlp) = s.p.otlp {
                otlp.record(crate::otlp::RequestTraceRecord {
                    request_id: s.p.req_id.clone(),
                    traceparent: s.p.traceparent.clone(),
                    model: s.p.model.clone(),
                    stream: true,
                    prompt_tokens: s.p.prompt_tokens,
                    output_tokens: s.p.decoder.token_count(),
                    cached_tokens: 0,
                    finish_reason: code.to_owned(),
                    received_unix_ns: s.p.received_unix_ns,
                    first_token_unix_ns: s.first_token_unix_ns,
                    finished_unix_ns: crate::otlp::now_unix_ns(),
                });
            }
            bytes_from(std::mem::take(payloads))
        };
        if s.p.overflowed.load(Ordering::Acquire) {
            let bytes = emit_overflow_terminal(&mut s, &mut payloads);
            return Some((Ok::<_, std::convert::Infallible>(bytes), s));
        }
        if let Some(echo_text) = s.p.echo_pending.take() {
            payloads.push(format!(
                "data: {}\n\n",
                completion_chunk_json(
                    &s.p.req_id,
                    &s.p.model,
                    s.p.created,
                    0,
                    &echo_text,
                    None,
                    None,
                )
            ));
        }
        let next_event = s.p.rx.recv().await;
        // Overflow is an unrecoverable terminal error: once triggered by a dropped event,
        // never process subsequent queued events (including Finished) as a normal completion.
        if s.p.overflowed.load(Ordering::Acquire) {
            let bytes = emit_overflow_terminal(&mut s, &mut payloads);
            return Some((Ok::<_, std::convert::Infallible>(bytes), s));
        }
        match next_event {
            Some(LoopEvent::Token {
                token,
                logprob,
                cached_tokens,
                ..
            }) => {
                if s.first_token_unix_ns.is_none() {
                    s.first_token_unix_ns = Some(crate::otlp::now_unix_ns());
                }
                let delta = s.p.decoder.push(token);
                if let Some(ref mut tracker) = s.p.logprobs {
                    tracker.observe_token(
                        &s.p.tokenizer,
                        token,
                        logprob.as_ref(),
                        s.p.decoder.decoded_char_count(),
                    );
                }
                let lp_val =
                    s.p.logprobs
                        .as_mut()
                        .and_then(|tracker| tracker.commit_visible_delta(&delta.text));
                if !delta.text.is_empty() || lp_val.is_some() {
                    payloads.push(format!(
                        "data: {}\n\n",
                        completion_chunk_json(
                            &s.p.req_id,
                            &s.p.model,
                            s.p.created,
                            0,
                            &delta.text,
                            lp_val,
                            None,
                        )
                    ));
                }
                if delta.finished == Some(TokenizerFinishReason::StopString) {
                    s.p.guard.disarm();
                    s.p.handle.complete_stop(s.p.loop_id);
                    if let Some(ref mut tracker) = s.p.logprobs {
                        tracker.discard_pending();
                    }
                    payloads.push(format!(
                        "data: {}\n\n",
                        completion_chunk_json(
                            &s.p.req_id,
                            &s.p.model,
                            s.p.created,
                            0,
                            &s.p.suffix,
                            None,
                            Some("stop"),
                        )
                    ));
                    if s.p.include_usage {
                        payloads.push(format!(
                            "data: {}\n\n",
                            completion_usage_chunk_json(
                                &s.p.req_id,
                                &s.p.model,
                                s.p.created,
                                s.p.prompt_tokens,
                                s.p.decoder.token_count(),
                                cached_tokens,
                            )
                        ));
                    }
                    payloads.push("data: [DONE]\n\n".to_owned());
                    s.sent_done = true;
                    if let Some(ref otlp) = s.p.otlp {
                        otlp.record(crate::otlp::RequestTraceRecord {
                            request_id: s.p.req_id.clone(),
                            traceparent: s.p.traceparent.clone(),
                            model: s.p.model.clone(),
                            stream: true,
                            prompt_tokens: s.p.prompt_tokens,
                            output_tokens: s.p.decoder.token_count(),
                            cached_tokens,
                            finish_reason: "stop".to_owned(),
                            received_unix_ns: s.p.received_unix_ns,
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
                s.p.guard.disarm();
                let tail = s.p.decoder.finish(finish_reason_to_tokenizer(reason));
                let lp_val =
                    s.p.logprobs
                        .as_mut()
                        .and_then(|tracker| tracker.commit_visible_delta(&tail.text));
                if let Some(ref mut tracker) = s.p.logprobs {
                    tracker.discard_pending();
                }
                let final_reason = if tail.finished == Some(TokenizerFinishReason::StopString) {
                    "stop"
                } else {
                    finish_reason_text(reason)
                };
                let mut final_text = tail.text;
                final_text.push_str(&s.p.suffix);
                payloads.push(format!(
                    "data: {}\n\n",
                    completion_chunk_json(
                        &s.p.req_id,
                        &s.p.model,
                        s.p.created,
                        0,
                        &final_text,
                        lp_val,
                        Some(final_reason),
                    )
                ));
                if s.p.include_usage {
                    payloads.push(format!(
                        "data: {}\n\n",
                        completion_usage_chunk_json(
                            &s.p.req_id,
                            &s.p.model,
                            s.p.created,
                            s.p.prompt_tokens,
                            s.p.decoder.token_count(),
                            cached_tokens,
                        )
                    ));
                }
                payloads.push("data: [DONE]\n\n".to_owned());
                s.sent_done = true;
                if let Some(ref otlp) = s.p.otlp {
                    otlp.record(crate::otlp::RequestTraceRecord {
                        request_id: s.p.req_id.clone(),
                        traceparent: s.p.traceparent.clone(),
                        model: s.p.model.clone(),
                        stream: true,
                        prompt_tokens: s.p.prompt_tokens,
                        output_tokens: s.p.decoder.token_count(),
                        cached_tokens,
                        finish_reason: final_reason.to_owned(),
                        received_unix_ns: s.p.received_unix_ns,
                        first_token_unix_ns: s.first_token_unix_ns,
                        finished_unix_ns: crate::otlp::now_unix_ns(),
                    });
                }
                Some((Ok::<_, std::convert::Infallible>(bytes_from(payloads)), s))
            }
            Some(LoopEvent::Failed { message, .. }) => {
                s.p.guard.disarm();
                payloads.push(format!(
                    "data: {}\n\n",
                    error_body("server_error", "engine_faulted", &message)
                ));
                payloads.push("data: [DONE]\n\n".to_owned());
                s.sent_done = true;
                if let Some(ref otlp) = s.p.otlp {
                    otlp.record(crate::otlp::RequestTraceRecord {
                        request_id: s.p.req_id.clone(),
                        traceparent: s.p.traceparent.clone(),
                        model: s.p.model.clone(),
                        stream: true,
                        prompt_tokens: s.p.prompt_tokens,
                        output_tokens: s.p.decoder.token_count(),
                        cached_tokens: 0,
                        finish_reason: "failed".to_owned(),
                        received_unix_ns: s.p.received_unix_ns,
                        first_token_unix_ns: s.first_token_unix_ns,
                        finished_unix_ns: crate::otlp::now_unix_ns(),
                    });
                }
                Some((Ok::<_, std::convert::Infallible>(bytes_from(payloads)), s))
            }
            None => {
                s.p.guard.disarm();
                let (code, message) = if s.p.overflowed.load(Ordering::Acquire) {
                    (
                        "stream_overflow",
                        "SSE consumer fell behind channel capacity; request cancelled",
                    )
                } else {
                    (
                        "engine_stream_closed",
                        "engine closed event stream before emitting a terminal event",
                    )
                };
                payloads.push(format!(
                    "data: {}\n\n",
                    error_body("server_error", code, message)
                ));
                payloads.push("data: [DONE]\n\n".to_owned());
                s.sent_done = true;
                if let Some(ref otlp) = s.p.otlp {
                    otlp.record(crate::otlp::RequestTraceRecord {
                        request_id: s.p.req_id.clone(),
                        traceparent: s.p.traceparent.clone(),
                        model: s.p.model.clone(),
                        stream: true,
                        prompt_tokens: s.p.prompt_tokens,
                        output_tokens: s.p.decoder.token_count(),
                        cached_tokens: 0,
                        finish_reason: code.to_owned(),
                        received_unix_ns: s.p.received_unix_ns,
                        first_token_unix_ns: s.first_token_unix_ns,
                        finished_unix_ns: crate::otlp::now_unix_ns(),
                    });
                }
                Some((Ok::<_, std::convert::Infallible>(bytes_from(payloads)), s))
            }
        }
    })
}

pub(super) struct CollectedCompletion {
    pub(super) text: String,
    pub(super) logprobs: Option<Value>,
    pub(super) finish_reason: &'static str,
    pub(super) completion_tokens: usize,
    pub(super) cached_tokens: usize,
    pub(super) first_token_unix_ns: Option<u64>,
}

pub(super) struct NonStreamCollectParams<'a> {
    pub(super) tokenizer: &'a Tokenizer,
    pub(super) stops: Vec<String>,
    pub(super) echo_text: String,
    pub(super) suffix: &'a str,
    pub(super) enable_logprobs: bool,
    pub(super) handle: &'a ServeLoopHandle,
    pub(super) loop_request_id: u64,
}

/// Collect a non-streaming completion from `rx`, returning `Err` if the channel closes without
/// an explicit terminal event (`Finished`, `Failed`, or caller `StopString`).
pub(super) async fn collect_completion_non_stream(
    rx: &mut mpsc::UnboundedReceiver<LoopEvent>,
    params: NonStreamCollectParams<'_>,
    guard: &mut CancelGuard,
) -> Result<CollectedCompletion, String> {
    let NonStreamCollectParams {
        tokenizer,
        stops,
        echo_text,
        suffix,
        enable_logprobs,
        handle,
        loop_request_id,
    } = params;
    let mut decoder = StreamDecoder::new(tokenizer, stops);
    let mut logprobs_tracker = enable_logprobs.then(|| VisibleLogprobsTracker::new(&echo_text));
    let mut text = echo_text;
    let mut finish_reason_str: Option<&'static str> = None;
    let mut cached_tokens = 0usize;
    let mut first_token_unix_ns: Option<u64> = None;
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
                let delta = decoder.push(token);
                if let Some(ref mut tracker) = logprobs_tracker {
                    tracker.observe_token(
                        tokenizer,
                        token,
                        logprob.as_ref(),
                        decoder.decoded_char_count(),
                    );
                    let _ = tracker.commit_visible_delta(&delta.text);
                }
                text.push_str(&delta.text);
                if delta.finished == Some(TokenizerFinishReason::StopString) {
                    guard.armed = false;
                    handle.complete_stop(loop_request_id);
                    if let Some(ref mut tracker) = logprobs_tracker {
                        tracker.discard_pending();
                    }
                    finish_reason_str = Some("stop");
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
                if let Some(ref mut tracker) = logprobs_tracker {
                    let _ = tracker.commit_visible_delta(&tail.text);
                    tracker.discard_pending();
                }
                text.push_str(&tail.text);
                finish_reason_str = Some(
                    if tail.finished == Some(TokenizerFinishReason::StopString) {
                        "stop"
                    } else {
                        finish_reason_text(finished)
                    },
                );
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
        return Err(message);
    }
    let Some(finish_reason) = finish_reason_str else {
        return Err("engine closed event stream before emitting a terminal event".to_owned());
    };
    text.push_str(suffix);
    Ok(CollectedCompletion {
        text,
        logprobs: logprobs_tracker.map(|tracker| tracker.to_json()),
        finish_reason,
        completion_tokens: decoder.token_count(),
        cached_tokens,
        first_token_unix_ns,
    })
}

pub(super) async fn completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    let request_id = extract_completion_request_id(&headers, &state);
    let cache_scope = match authorize_inference_request(&headers, &state) {
        Ok(scope) => scope,
        Err(response) => return with_request_id(*response, &request_id),
    };
    let identity = state.identity.clone();
    let response = completions_authorized(state, headers, body, request_id, cache_scope).await;
    with_identity_headers(response, &identity)
}

async fn completions_authorized(
    state: Arc<AppState>,
    headers: HeaderMap,
    body: Body,
    request_id: String,
    cache_scope: xe_kv::CacheScope,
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
                if overflowed.load(Ordering::Acquire) {
                    return;
                }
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
                cache_scope,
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

        let logprobs = enable_logprobs.then(|| VisibleLogprobsTracker::new(&item.echo_text));
        let echo_pending = (!item.echo_text.is_empty()).then_some(item.echo_text);
        let event_stream = build_completion_sse_stream(CompletionStreamParams {
            rx,
            overflowed,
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
            echo_pending,
            logprobs,
            suffix,
            otlp: state.otlp.clone(),
            traceparent,
            received_unix_ns,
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
                cache_scope,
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

        let collected = match collect_completion_non_stream(
            &mut rx,
            NonStreamCollectParams {
                tokenizer: &state.tokenizer,
                stops: stops.clone(),
                echo_text: item.echo_text,
                suffix: &suffix,
                enable_logprobs,
                handle: &handle,
                loop_request_id,
            },
            &mut guard,
        )
        .await
        {
            Ok(done) => done,
            Err(message) => {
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
        };
        if first_token_unix_ns.is_none() {
            first_token_unix_ns = collected.first_token_unix_ns;
        }
        total_completion_tokens += collected.completion_tokens;
        total_cached_tokens += collected.cached_tokens;
        last_finish_reason = collected.finish_reason;
        choices.push(json!({
            "index": item.index,
            "text": collected.text,
            "logprobs": collected.logprobs,
            "finish_reason": collected.finish_reason,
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
