use super::*;

// ---------------------------------------------------------------------------
// Chat completions
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Deserialize)]
pub(super) struct StreamOptions {
    #[serde(default)]
    pub(super) include_usage: bool,
    #[serde(flatten)]
    pub(super) extra: BTreeMap<String, Value>,
}

#[derive(Debug, Default, Deserialize)]
pub(super) struct ChatTemplateKwargs {
    #[serde(default)]
    pub(super) deepseek_tool_suffix: bool,
    #[serde(default)]
    pub(super) thinking: Option<Value>,
    #[serde(default)]
    pub(super) enable_thinking: Option<Value>,
    #[serde(default)]
    pub(super) thinking_mode: Option<String>,
    #[serde(default)]
    pub(super) drop_thinking: Option<bool>,
    #[serde(default)]
    pub(super) preserve_thinking: Option<Value>,
    #[serde(default)]
    pub(super) reasoning_effort: Option<Value>,
    #[serde(flatten)]
    pub(super) extra: BTreeMap<String, Value>,
}

#[derive(Debug, Deserialize, Clone)]
#[serde(untagged)]
pub(super) enum StopField {
    One(String),
    Many(Vec<String>),
}

impl StopField {
    pub(super) fn into_vec(self) -> Vec<String> {
        match self {
            Self::One(value) => vec![value],
            Self::Many(values) => values,
        }
    }
}

#[derive(Debug, Deserialize)]
pub(super) struct ChatRequest {
    #[serde(default)]
    pub(super) model: Option<String>,
    pub(super) messages: Vec<ChatMessage>,
    #[serde(default)]
    pub(super) max_tokens: Option<usize>,
    #[serde(default)]
    pub(super) max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub(super) stream: Option<bool>,
    #[serde(default)]
    pub(super) stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub(super) stop: Option<StopField>,
    #[serde(default)]
    pub(super) temperature: Option<f64>,
    #[serde(default)]
    pub(super) top_p: Option<f64>,
    #[serde(default)]
    pub(super) top_k: Option<i32>,
    #[serde(default)]
    pub(super) n: Option<u32>,
    #[serde(default)]
    pub(super) seed: Option<i64>,
    #[serde(default)]
    pub(super) ignore_eos: Option<bool>,
    #[serde(default)]
    pub(super) tools: Option<Vec<ToolDefinition>>,
    #[serde(default)]
    pub(super) tool_choice: Option<ToolChoice>,
    #[serde(default)]
    pub(super) parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub(super) response_format: Option<Value>,
    #[serde(default)]
    pub(super) logprobs: Option<bool>,
    #[serde(default)]
    pub(super) top_logprobs: Option<u32>,
    #[serde(default)]
    pub(super) presence_penalty: Option<f64>,
    #[serde(default)]
    pub(super) frequency_penalty: Option<f64>,
    #[serde(default)]
    pub(super) repetition_penalty: Option<f64>,
    #[serde(default)]
    pub(super) min_p: Option<f64>,
    #[serde(default)]
    pub(super) reasoning_effort: Option<Value>,
    #[serde(default)]
    pub(super) thinking: Option<Value>,
    #[serde(default)]
    pub(super) chat_template_kwargs: Option<ChatTemplateKwargs>,
    #[serde(default)]
    pub(super) user: Option<String>,
    #[serde(flatten)]
    pub(super) extra: BTreeMap<String, Value>,
}

pub(super) fn extract_request_id(headers: &HeaderMap, state: &AppState) -> String {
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
    format!("chatcmpl-{nanos:x}-{counter:x}")
}

pub(super) fn extract_traceparent(headers: &HeaderMap) -> Option<&str> {
    headers
        .get("traceparent")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

/// Parse `x-nebula-kv-pull-hint` header (`"4096"` or `"tokens=4096;source=shared_l2"`).
pub(super) fn extract_kv_pull_hint_tokens(headers: &HeaderMap) -> usize {
    let Some(raw) = headers
        .get("x-nebula-kv-pull-hint")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return 0;
    };
    if let Ok(val) = raw.parse::<usize>() {
        return val;
    }
    for part in raw.split([';', ',']) {
        let trimmed = part.trim();
        if let Some(rest) = trimmed.strip_prefix("tokens=")
            && let Ok(val) = rest.trim().parse::<usize>()
        {
            return val;
        }
    }
    0
}

pub(super) struct StructuredTokenConstraint(pub(super) StructuredOutputConstraint);

impl TokenConstraint for StructuredTokenConstraint {
    fn fill_allowed_mask(&self, bitmask: &mut [u32]) -> bool {
        self.0.fill_allowed_mask(bitmask)
    }

    fn advance(&mut self, token_id: u32) {
        self.0.advance_token(token_id);
    }
}

pub(super) struct Qwen4ToolTokenConstraint(pub(super) Qwen4ToolChoiceConstraint);

impl TokenConstraint for Qwen4ToolTokenConstraint {
    fn fill_allowed_mask(&self, bitmask: &mut [u32]) -> bool {
        self.0.fill_allowed_mask(bitmask)
    }

    fn advance(&mut self, token_id: u32) {
        self.0.advance_token(token_id);
    }
}

/// OpenAI Chat Completions parameters that materially alter generation or output
/// semantics and are not implemented by this engine. Any other unrecognized
/// top-level JSON field (such as gateway/router passthrough metadata like
/// `provider_id`, `metadata`, `store`, or `service_tier`) is ignored for
/// forward compatibility with OpenAI-compatible gateways and SDKs.
pub(super) const UNSUPPORTED_SEMANTIC_PARAMS: &[&str] = &[
    "audio",
    "function_call",
    "functions",
    "logit_bias",
    "prediction",
    "web_search_options",
];

pub(super) fn reject_unsupported(request: &ChatRequest) -> Option<Response> {
    if request.max_tokens == Some(0) || request.max_completion_tokens == Some(0) {
        return Some(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_parameter",
            "max_tokens / max_completion_tokens must be >= 1",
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
    if let Some(kwargs) = &request.chat_template_kwargs
        && let Some(unknown) = kwargs.extra.keys().next()
    {
        return Some(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_parameter",
            &format!("unsupported chat_template_kwargs parameter `{unknown}`"),
        ));
    }
    if let Some((unsupported, value)) = request
        .extra
        .iter()
        .find(|(k, v)| !v.is_null() && UNSUPPORTED_SEMANTIC_PARAMS.contains(&k.as_str()))
    {
        return Some(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_parameter",
            &format!("unsupported parameter `{unsupported}` ({value})"),
        ));
    }
    None
}

pub(super) struct SamplingRequestFields {
    pub(super) temperature: Option<f64>,
    pub(super) top_p: Option<f64>,
    pub(super) top_k: Option<i32>,
    pub(super) presence_penalty: Option<f64>,
    pub(super) frequency_penalty: Option<f64>,
    pub(super) repetition_penalty: Option<f64>,
    pub(super) min_p: Option<f64>,
    pub(super) ignore_eos: Option<bool>,
    pub(super) logprobs: bool,
    pub(super) top_logprobs: Option<u32>,
    pub(super) seed: Option<i64>,
}

#[expect(
    clippy::result_large_err,
    reason = "structured OpenAI HTTP error on failure path"
)]
pub(super) fn resolve_sampling_fields(
    fields: &SamplingRequestFields,
    state: &AppState,
) -> Result<SamplingParams, Response> {
    let gen_defaults = state.tokenizer.generation_defaults();
    let temperature = fields.temperature.unwrap_or(gen_defaults.temperature);
    if !temperature.is_finite() || !(0.0..=2.0).contains(&temperature) {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_parameter",
            "temperature must be finite and within [0.0, 2.0]",
        ));
    }
    let top_p = fields.top_p.unwrap_or(gen_defaults.top_p);
    let top_p_f32 = top_p as f32;
    if !top_p.is_finite() || !top_p_f32.is_finite() || top_p_f32 <= 0.0 || top_p_f32 > 1.0 {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_parameter",
            "top_p must be finite and within (0.0, 1.0]",
        ));
    }
    let raw_top_k = fields.top_k.unwrap_or(gen_defaults.top_k);
    if raw_top_k < -1 {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_parameter",
            "top_k must be -1, 0 (disabled), or >= 1",
        ));
    }
    let top_k = if raw_top_k <= 0 { 0 } else { raw_top_k };
    let presence_penalty = fields.presence_penalty.unwrap_or(0.0);
    if !presence_penalty.is_finite() || !(-2.0..=2.0).contains(&presence_penalty) {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_parameter",
            "presence_penalty must be finite and within [-2.0, 2.0]",
        ));
    }
    let frequency_penalty = fields.frequency_penalty.unwrap_or(0.0);
    if !frequency_penalty.is_finite() || !(-2.0..=2.0).contains(&frequency_penalty) {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_parameter",
            "frequency_penalty must be finite and within [-2.0, 2.0]",
        ));
    }
    if let Some(rp) = fields.repetition_penalty
        && (!rp.is_finite() || rp <= 0.0)
    {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_parameter",
            "repetition_penalty must be finite and > 0.0",
        ));
    }
    if let Some(mp) = fields.min_p
        && (!mp.is_finite() || !(0.0..=1.0).contains(&mp))
    {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_parameter",
            "min_p must be finite and within [0.0, 1.0]",
        ));
    }
    let ignore_eos = fields.ignore_eos.unwrap_or(false);
    let logprobs = fields.logprobs;
    let top_logprobs = fields.top_logprobs.unwrap_or(0);
    if fields.top_logprobs.is_some() && !logprobs {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_parameter",
            "top_logprobs can only be specified when logprobs is true",
        ));
    }
    if top_logprobs > 5 {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_parameter",
            "top_logprobs must be between 0 and 5",
        ));
    }
    let temperature_f32 = temperature as f32;
    let seed = if temperature_f32 <= 0.0 {
        0
    } else if let Some(explicit) = fields.seed {
        explicit as u64
    } else {
        let counter = state.request_counter.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|elapsed| elapsed.as_nanos() as u64)
            .unwrap_or(0);
        splitmix64(
            nanos
                ^ counter.rotate_left(29)
                ^ u64::from(std::process::id()).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        )
    };
    Ok(SamplingParams {
        temperature: temperature_f32,
        top_p: top_p_f32,
        top_k,
        seed,
        presence_penalty: presence_penalty as f32,
        frequency_penalty: frequency_penalty as f32,
        ignore_eos,
        logprobs,
        top_logprobs,
    })
}

#[expect(
    clippy::result_large_err,
    reason = "structured OpenAI HTTP error on failure path"
)]
pub(super) fn resolve_sampling_params(
    request: &ChatRequest,
    state: &AppState,
) -> Result<SamplingParams, Response> {
    resolve_sampling_fields(
        &SamplingRequestFields {
            temperature: request.temperature,
            top_p: request.top_p,
            top_k: request.top_k,
            presence_penalty: request.presence_penalty,
            frequency_penalty: request.frequency_penalty,
            repetition_penalty: request.repetition_penalty,
            min_p: request.min_p,
            ignore_eos: request.ignore_eos,
            logprobs: request.logprobs.unwrap_or(false),
            top_logprobs: request.top_logprobs,
            seed: request.seed,
        },
        state,
    )
}

#[expect(
    clippy::result_large_err,
    reason = "structured OpenAI HTTP error on failure path"
)]
pub(super) fn normalise_stops(stops: Option<StopField>) -> Result<Vec<String>, Response> {
    let Some(stop) = stops else {
        return Ok(Vec::new());
    };
    let values = stop.into_vec();
    if values.len() > MAX_STOP_SEQUENCES {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_parameter",
            &format!("at most {MAX_STOP_SEQUENCES} stop strings are supported"),
        ));
    }
    let mut out = Vec::with_capacity(values.len());
    for value in values {
        if value.is_empty() {
            return Err(error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_parameter",
                "stop strings must not be empty",
            ));
        }
        if value.len() > MAX_STOP_BYTES {
            return Err(error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_parameter",
                &format!("stop strings must be <= {MAX_STOP_BYTES} bytes"),
            ));
        }
        out.push(value);
    }
    Ok(out)
}

pub(super) fn chunk_json(
    id: &str,
    model: &str,
    created: u64,
    delta: Value,
    finish_reason: Option<&str>,
    logprobs: Option<Value>,
) -> String {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "logprobs": logprobs,
            "finish_reason": finish_reason,
        }],
    })
    .to_string()
}

pub(super) fn format_logprob_item(
    tokenizer: &Tokenizer,
    token: u32,
    logprob_info: Option<&xe_scheduler::StepLogprob>,
    top_logprobs_requested: bool,
) -> Value {
    let (token_str, token_bytes) = tokenizer.decode_single_token(token);
    let chosen_logprob = logprob_info.map_or(0.0, |lp| lp.logprob);
    let top_logprobs_val = if top_logprobs_requested {
        let mut entries = Vec::new();
        if let Some(lp) = logprob_info {
            for cand in &lp.top_logprobs {
                let (cand_str, cand_bytes) = tokenizer.decode_single_token(cand.token);
                entries.push(json!({
                    "token": cand_str,
                    "logprob": cand.logprob,
                    "bytes": cand_bytes,
                }));
            }
        }
        json!(entries)
    } else {
        json!([])
    };
    json!({
        "token": token_str,
        "logprob": chosen_logprob,
        "bytes": token_bytes,
        "top_logprobs": top_logprobs_val,
    })
}

pub(super) fn usage_json(
    prompt_tokens: usize,
    completion_tokens: usize,
    reasoning_tokens: Option<usize>,
    cached_tokens: usize,
) -> Value {
    let mut usage = json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": {
            "cached_tokens": cached_tokens,
        },
    });
    if let Some(rt) = reasoning_tokens {
        usage["completion_tokens_details"] = json!({
            "reasoning_tokens": rt,
        });
    }
    usage
}

pub(super) fn usage_chunk_json(
    id: &str,
    model: &str,
    created: u64,
    prompt_tokens: usize,
    completion_tokens: usize,
    reasoning_tokens: Option<usize>,
    cached_tokens: usize,
) -> String {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [],
        "usage": usage_json(
            prompt_tokens,
            completion_tokens,
            reasoning_tokens,
            cached_tokens,
        ),
    })
    .to_string()
}

pub(super) fn finish_reason_text(reason: LoopFinishReason) -> &'static str {
    match reason {
        LoopFinishReason::Length => "length",
        LoopFinishReason::StopToken => "stop",
        LoopFinishReason::Cancelled => "cancelled",
        LoopFinishReason::Failed => "failed",
    }
}

pub(super) struct StreamState {
    pub(super) rx: mpsc::Receiver<LoopEvent>,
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
    pub(super) enable_logprobs: bool,
    pub(super) top_logprobs_requested: bool,
    pub(super) buffered_logprobs: Vec<Value>,
    pub(super) tool_parser: Option<ToolCallStreamParser>,
    pub(super) reasoning: ReasoningSplitter,
    pub(super) track_reasoning_tokens: bool,
    pub(super) reasoning_tokens: usize,
    pub(super) sent_role: bool,
    pub(super) sent_done: bool,
    pub(super) otlp: Option<crate::otlp::OtlpTraceExporter>,
    pub(super) traceparent: Option<String>,
    pub(super) received_unix_ns: u64,
    pub(super) first_token_unix_ns: Option<u64>,
}

pub(super) struct CancelGuard {
    pub(super) handle: Option<ServeLoopHandle>,
    pub(super) request_id: u64,
    pub(super) armed: bool,
}

impl CancelGuard {
    pub(super) fn new(handle: ServeLoopHandle, request_id: u64) -> Self {
        Self {
            handle: Some(handle),
            request_id,
            armed: true,
        }
    }

    pub(super) fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        if self.armed
            && let Some(handle) = self.handle.take()
        {
            handle.cancel(self.request_id);
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct ResolvedThinkingControls {
    pub(super) mode: ThinkingMode,
    pub(super) effort: Option<String>,
    pub(super) enable_thinking: Option<bool>,
    pub(super) preserve_thinking: Option<bool>,
}

pub(super) fn parse_bool_field(val: &Value, name: &str) -> Result<bool, String> {
    val.as_bool()
        .ok_or_else(|| format!("`{name}` must be a boolean (`true` or `false`)"))
}

pub(super) fn parse_effort_value(val: &Value, name: &str) -> Result<String, String> {
    match val {
        Value::String(s) => Ok(s.clone()),
        Value::Number(n) => Ok(n.to_string()),
        _ => Err(format!("`{name}` must be a string or number")),
    }
}

pub(super) fn parse_top_thinking_param(val: &Value) -> Result<bool, String> {
    if let Some(flag) = val.as_bool() {
        return Ok(flag);
    }
    let Some(obj) = val.as_object() else {
        return Err(
            "`thinking` must be a boolean (`true` | `false`) or an object like `{\"type\": \"enabled\" | \"disabled\"}`".to_owned(),
        );
    };
    match obj.get("type").and_then(Value::as_str) {
        Some("enabled") => Ok(true),
        Some("disabled") => Ok(false),
        Some(other) => Err(format!(
            "invalid `thinking.type` `{other}`: expected `enabled` or `disabled`"
        )),
        None => Err("`thinking.type` is required when `thinking` is an object".to_owned()),
    }
}

pub(super) fn resolve_thinking_controls(
    request: &ChatRequest,
    format: ChatTemplateFormat,
) -> Result<ResolvedThinkingControls, String> {
    let top_thinking = match &request.thinking {
        Some(v) if !v.is_null() => Some(parse_top_thinking_param(v)?),
        _ => None,
    };
    let top_effort = match &request.reasoning_effort {
        Some(v) if !v.is_null() => Some(parse_effort_value(v, "reasoning_effort")?),
        _ => None,
    };
    let (kw_enable, kw_mode, kw_preserve, kw_effort) =
        if let Some(kwargs) = &request.chat_template_kwargs {
            let kw_th = match &kwargs.thinking {
                Some(v) if !v.is_null() => Some(parse_top_thinking_param(v)?),
                _ => None,
            };
            let en = match &kwargs.enable_thinking {
                Some(v) if !v.is_null() => {
                    Some(parse_bool_field(v, "chat_template_kwargs.enable_thinking")?)
                }
                _ => None,
            };
            let pres = match &kwargs.preserve_thinking {
                Some(v) if !v.is_null() => Some(parse_bool_field(
                    v,
                    "chat_template_kwargs.preserve_thinking",
                )?),
                _ => None,
            };
            let eff = match &kwargs.reasoning_effort {
                Some(v) if !v.is_null() => Some(parse_effort_value(
                    v,
                    "chat_template_kwargs.reasoning_effort",
                )?),
                _ => None,
            };
            (kw_th.or(en), kwargs.thinking_mode.as_deref(), pres, eff)
        } else {
            (None, None, None, None)
        };

    if format == ChatTemplateFormat::HyV4Flash {
        let mode_toggle = match kw_mode {
            Some("thinking") => Some(true),
            Some("chat") => Some(false),
            Some(other) => {
                return Err(format!(
                    "invalid chat_template_kwargs.thinking_mode `{other}`"
                ));
            }
            None => None,
        };
        let resolved_enable = kw_enable.or(mode_toggle).or(top_thinking);
        let raw_eff = kw_effort.as_deref().or(top_effort.as_deref());
        let final_eff =
            xe_tokenizer::normalize_hy4_thinking(resolved_enable, raw_eff, ThinkingMode::Thinking)
                .map_err(|e| e.to_string())?;
        let preserve = kw_preserve.or_else(|| {
            request
                .chat_template_kwargs
                .as_ref()
                .and_then(|k| k.drop_thinking.map(|d| !d))
        });
        return Ok(ResolvedThinkingControls {
            mode: if final_eff == "no_think" {
                ThinkingMode::Chat
            } else {
                ThinkingMode::Thinking
            },
            effort: Some(final_eff.to_owned()),
            enable_thinking: Some(final_eff != "no_think"),
            preserve_thinking: preserve,
        });
    }

    if format == ChatTemplateFormat::Qwen4 {
        let mode_toggle = match kw_mode {
            Some("thinking") => Some(true),
            Some("chat") => Some(false),
            Some(other) => {
                return Err(format!(
                    "invalid chat_template_kwargs.thinking_mode `{other}`"
                ));
            }
            None => None,
        };
        let resolved_enable = kw_enable.or(mode_toggle).or(top_thinking);
        // Check resolved `enable_thinking` strictly against `chat_template_kwargs.reasoning_effort`.
        if kw_effort.is_some() {
            let eff = normalize_qwen4_thinking(
                resolved_enable,
                kw_effort.as_deref(),
                ThinkingMode::Thinking,
            )
            .map_err(|e| e.to_string())?;
            return Ok(ResolvedThinkingControls {
                mode: if eff == "off" {
                    ThinkingMode::Chat
                } else {
                    ThinkingMode::Thinking
                },
                effort: Some(eff.to_owned()),
                enable_thinking: resolved_enable,
                preserve_thinking: Some(kw_preserve.unwrap_or_else(|| {
                    request
                        .chat_template_kwargs
                        .as_ref()
                        .and_then(|k| k.drop_thinking.map(|d| !d))
                        .unwrap_or(true)
                })),
            });
        }
        // Validate top-level `reasoning_effort` if provided.
        let validated_top = match top_effort.as_deref() {
            Some(raw) => Some(
                normalize_qwen4_thinking(None, Some(raw), ThinkingMode::Thinking)
                    .map_err(|e| e.to_string())?,
            ),
            None => None,
        };
        let final_effort = match (resolved_enable, validated_top) {
            (Some(false), Some(eff)) if eff != "off" => {
                if top_thinking == Some(false) && kw_enable.is_none() {
                    // Top-level `thinking={"type":"disabled"}` with no `chat_template_kwargs.reasoning_effort`
                    // disables thinking cleanly per SGLang Qwen4 cookbook §3.1.
                    "off"
                } else {
                    return Err(format!(
                        "conflicting thinking settings for Qwen4: enable_thinking=false with reasoning_effort={eff:?}"
                    ));
                }
            }
            (Some(true), Some("off")) => {
                return Err(
                    "conflicting thinking settings for Qwen4: enable_thinking=true with reasoning_effort='off'"
                        .to_owned(),
                );
            }
            (Some(false), _) => "off",
            (Some(true), Some(eff)) => eff,
            (Some(true), None) => "high",
            (None, Some(eff)) => eff,
            (None, None) => "high",
        };
        let preserve = kw_preserve.unwrap_or_else(|| {
            request
                .chat_template_kwargs
                .as_ref()
                .and_then(|k| k.drop_thinking.map(|d| !d))
                .unwrap_or(true)
        });
        return Ok(ResolvedThinkingControls {
            mode: if final_effort == "off" {
                ThinkingMode::Chat
            } else {
                ThinkingMode::Thinking
            },
            effort: Some(final_effort.to_owned()),
            enable_thinking: Some(final_effort != "off"),
            preserve_thinking: Some(preserve),
        });
    }

    if let Some(mode_str) = kw_mode {
        let mode = match mode_str {
            "thinking" => ThinkingMode::Thinking,
            "chat" => ThinkingMode::Chat,
            other => {
                return Err(format!(
                    "invalid chat_template_kwargs.thinking_mode `{other}`"
                ));
            }
        };
        return Ok(ResolvedThinkingControls {
            mode,
            effort: top_effort.or(kw_effort),
            enable_thinking: kw_enable.or(top_thinking),
            preserve_thinking: kw_preserve,
        });
    }
    if let Some(enable) = kw_enable.or(top_thinking) {
        return Ok(ResolvedThinkingControls {
            mode: if enable {
                ThinkingMode::Thinking
            } else {
                ThinkingMode::Chat
            },
            effort: top_effort.or(kw_effort),
            enable_thinking: Some(enable),
            preserve_thinking: kw_preserve,
        });
    }
    let merged_effort = top_effort.or(kw_effort);
    if let Some(ref effort) = merged_effort {
        if matches!(effort.trim().to_ascii_lowercase().as_str(), "none" | "off") {
            return Ok(ResolvedThinkingControls {
                mode: ThinkingMode::Chat,
                effort: merged_effort,
                enable_thinking: None,
                preserve_thinking: kw_preserve,
            });
        }
        return Ok(ResolvedThinkingControls {
            mode: ThinkingMode::Thinking,
            effort: merged_effort,
            enable_thinking: None,
            preserve_thinking: kw_preserve,
        });
    }
    Ok(ResolvedThinkingControls {
        mode: ThinkingMode::Chat,
        effort: None,
        enable_thinking: None,
        preserve_thinking: kw_preserve,
    })
}

pub(super) fn assistant_message(
    text: &str,
    thinking: bool,
    tool_calling_active: bool,
    allow_parallel: bool,
    template_format: ChatTemplateFormat,
    tools: Option<&[ToolDefinition]>,
    finish_reason: &str,
) -> (Value, String, Option<Qwen4ToolError>) {
    let (reasoning, visible) = split_reasoning_content_for_format(template_format, text, thinking);
    let (content_text, calls, tool_err) = if tool_calling_active {
        let (parsed, q4_err) = parse_tool_calls_with_tools(template_format, &visible, tools);
        let mut calls = parsed.tool_calls;
        if !allow_parallel {
            calls.truncate(1);
        }
        (parsed.content, calls, q4_err)
    } else {
        (visible, Vec::new(), None)
    };
    let finish_reason =
        if !calls.is_empty() && !matches!(finish_reason, "length" | "cancelled" | "failed") {
            "tool_calls".to_owned()
        } else {
            finish_reason.to_owned()
        };
    let content_val = if !calls.is_empty() && content_text.trim().is_empty() {
        Value::Null
    } else {
        Value::String(content_text)
    };
    let mut message = json!({
        "role": "assistant",
        "content": content_val,
    });
    if let Some(reasoning) = reasoning {
        message["reasoning_content"] = Value::String(reasoning);
    }
    if !calls.is_empty() {
        message["tool_calls"] = json!(calls);
    }
    (message, finish_reason, tool_err)
}

pub(super) fn take_logprobs(s: &mut StreamState) -> Option<Value> {
    if s.enable_logprobs {
        Some(json!({
            "content": std::mem::take(&mut s.buffered_logprobs),
        }))
    } else {
        None
    }
}

pub(super) fn emit_pieces(
    s: &mut StreamState,
    pieces: Vec<ReasoningPiece>,
    payloads: &mut Vec<String>,
) {
    for piece in pieces {
        match piece {
            ReasoningPiece::Reasoning(text) => {
                if text.is_empty() {
                    continue;
                }
                let logprobs = take_logprobs(s);
                payloads.push(format!(
                    "data: {}\n\n",
                    chunk_json(
                        &s.req_id,
                        &s.model,
                        s.created,
                        json!({"reasoning_content": text}),
                        None,
                        logprobs,
                    )
                ));
            }
            ReasoningPiece::Content(text) => {
                if text.is_empty() {
                    continue;
                }
                if let Some(events) = s.tool_parser.as_mut().map(|parser| parser.push(&text)) {
                    emit_stream_tool_events(s, events, payloads);
                } else {
                    let logprobs = take_logprobs(s);
                    payloads.push(format!(
                        "data: {}\n\n",
                        chunk_json(
                            &s.req_id,
                            &s.model,
                            s.created,
                            json!({"content": text}),
                            None,
                            logprobs,
                        )
                    ));
                }
            }
        }
    }
}

pub(super) fn emit_generated_text(s: &mut StreamState, text: &str, payloads: &mut Vec<String>) {
    let pieces = s.reasoning.push(text);
    emit_pieces(s, pieces, payloads);
}

pub(super) fn flush_reasoning_and_tools(s: &mut StreamState, payloads: &mut Vec<String>) {
    let pieces = s.reasoning.finish();
    emit_pieces(s, pieces, payloads);
    if let Some(flushed) = s.tool_parser.as_mut().map(|parser| parser.finish()) {
        emit_stream_tool_events(s, flushed, payloads);
    }
}

pub(super) fn emit_stream_tool_events(
    s: &mut StreamState,
    events: Vec<StreamToolEvent>,
    payloads: &mut Vec<String>,
) {
    for ev in events {
        match ev {
            StreamToolEvent::Content(text) => {
                if text.is_empty() {
                    continue;
                }
                let logprobs_chunk = if s.enable_logprobs {
                    Some(json!({
                        "content": std::mem::take(&mut s.buffered_logprobs),
                    }))
                } else {
                    None
                };
                payloads.push(format!(
                    "data: {}\n\n",
                    chunk_json(
                        &s.req_id,
                        &s.model,
                        s.created,
                        json!({"content": text}),
                        None,
                        logprobs_chunk,
                    )
                ));
            }
            StreamToolEvent::ToolCall { index, call } => {
                payloads.push(format!(
                    "data: {}\n\n",
                    chunk_json(
                        &s.req_id,
                        &s.model,
                        s.created,
                        json!({
                            "tool_calls": [{
                                "index": index,
                                "id": call.id,
                                "type": call.kind,
                                "function": {
                                    "name": call.function.name,
                                    "arguments": call.function.arguments,
                                }
                            }]
                        }),
                        None,
                        None,
                    )
                ));
            }
        }
    }
}

pub(super) async fn submit_request_async(
    handle: &ServeLoopHandle,
    request: SubmitRequest,
) -> std::result::Result<(u64, CancelGuard), SubmitError> {
    let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
    let guard_handle = handle.clone();
    handle.submit_with_reply(request, move |res| {
        let guarded = res.map(|request_id| {
            let guard = CancelGuard::new(guard_handle, request_id);
            (request_id, guard)
        });
        let _ = reply_tx.send(guarded);
    })?;
    reply_rx
        .await
        .unwrap_or_else(|_| Err(SubmitError::Unavailable(handle.state())))
}

pub(super) fn map_submit_error(error: SubmitError) -> Response {
    match error {
        SubmitError::Overloaded => error_response(
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limit_error",
            "engine_overloaded",
            "xengine waiting queue or slot pool is full",
        ),
        SubmitError::InvalidDemand(msg) => error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "context_length_exceeded",
            &msg,
        ),
        SubmitError::Unavailable(state) => error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            unavailable_code(state),
            "xengine is not accepting new requests",
        ),
    }
}

pub(super) fn finish_reason_to_tokenizer(reason: LoopFinishReason) -> TokenizerFinishReason {
    match reason {
        LoopFinishReason::Length => TokenizerFinishReason::Length,
        LoopFinishReason::StopToken => TokenizerFinishReason::StopToken,
        LoopFinishReason::Cancelled => TokenizerFinishReason::Cancelled,
        LoopFinishReason::Failed => TokenizerFinishReason::Failed,
    }
}

pub(super) fn bytes_from(payloads: Vec<String>) -> Bytes {
    Bytes::from(payloads.concat())
}

pub(super) fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or(0)
}
