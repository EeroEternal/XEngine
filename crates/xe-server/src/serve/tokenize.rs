// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! `POST /tokenize` and `POST /detokenize` kernel primitives backed directly by `xe-tokenizer`.

use super::*;

#[derive(Debug, Deserialize)]
struct TokenizeRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    messages: Option<Vec<ChatMessage>>,
    #[serde(default = "default_true")]
    add_special_tokens: bool,
    #[serde(default)]
    return_token_strs: bool,
    #[serde(default)]
    add_generation_prompt: Option<bool>,
    #[serde(default)]
    continue_final_message: Option<bool>,
    #[serde(default)]
    tools: Option<Vec<ToolDefinition>>,
    #[serde(default)]
    tool_choice: Option<ToolChoice>,
    #[serde(default)]
    chat_template_kwargs: Option<ChatTemplateKwargs>,
    #[serde(default)]
    reasoning_effort: Option<Value>,
    #[serde(default)]
    thinking: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct DetokenizeRequest {
    #[serde(default)]
    model: Option<String>,
    tokens: Vec<u32>,
}

fn default_true() -> bool {
    true
}

fn validate_optional_model(model: Option<&str>, state: &AppState) -> Option<Response> {
    if let Some(requested) = model
        && requested != state.served_model_name
    {
        return Some(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "model_not_found",
            &format!(
                "model `{requested}` is not served by this replica (`{}`)",
                state.served_model_name
            ),
        ));
    }
    None
}

pub(super) async fn tokenize(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    let request_id = extract_request_id(&headers, &state);
    if let Some(response) = authorize_bearer(&headers, &state) {
        return with_request_id(response, &request_id);
    }
    let identity = state.identity.clone();
    let response = tokenize_authorized(state, body, request_id).await;
    with_identity_headers(response, &identity)
}

async fn tokenize_authorized(state: Arc<AppState>, body: Body, request_id: String) -> Response {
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
    let large_body = raw_bytes.len() >= 16 * 1024;
    let request: TokenizeRequest = match serde_json::from_slice(&raw_bytes) {
        Ok(parsed) => parsed,
        Err(err) => {
            return with_request_id(
                error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_json",
                    &format!("invalid tokenize JSON body: {err}"),
                ),
                &request_id,
            );
        }
    };
    drop(raw_bytes);

    if let Some(response) = validate_optional_model(request.model.as_deref(), &state) {
        return with_request_id(response, &request_id);
    }

    let tokens = match (request.prompt, request.messages) {
        (Some(_), Some(_)) => {
            return with_request_id(
                error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_parameter",
                    "specify either `prompt` or `messages`, not both",
                ),
                &request_id,
            );
        }
        (None, None) => {
            return with_request_id(
                error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_parameter",
                    "either `prompt` or `messages` is required",
                ),
                &request_id,
            );
        }
        (Some(prompt), None) => {
            let add_special = request.add_special_tokens;
            let encode_result = if large_body {
                let permit = LONG_CHAT_SLOTS
                    .acquire()
                    .await
                    .expect("static semaphore remains open");
                let tokenizer = state.tokenizer.clone();
                match tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    if add_special {
                        tokenizer.encode(&prompt)
                    } else {
                        tokenizer.encode_plain(&prompt)
                    }
                })
                .await
                {
                    Ok(res) => res,
                    Err(_) => {
                        return with_request_id(
                            error_response(
                                StatusCode::INTERNAL_SERVER_ERROR,
                                "server_error",
                                "tokenization_failed",
                                "tokenizer worker failed",
                            ),
                            &request_id,
                        );
                    }
                }
            } else if add_special {
                state.tokenizer.encode(&prompt)
            } else {
                state.tokenizer.encode_plain(&prompt)
            };
            match encode_result {
                Ok(ids) => ids,
                Err(err) => {
                    return with_request_id(
                        error_response(
                            StatusCode::BAD_REQUEST,
                            "invalid_request_error",
                            "invalid_parameter",
                            &err.to_string(),
                        ),
                        &request_id,
                    );
                }
            }
        }
        (None, Some(messages)) => {
            if messages.is_empty() {
                return with_request_id(
                    error_response(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "invalid_parameter",
                        "messages must not be empty",
                    ),
                    &request_id,
                );
            }
            if request.add_generation_prompt == Some(false) {
                return with_request_id(
                    error_response(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "invalid_parameter",
                        "add_generation_prompt=false is not supported",
                    ),
                    &request_id,
                );
            }
            if request.continue_final_message == Some(true) {
                return with_request_id(
                    error_response(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "invalid_parameter",
                        "continue_final_message=true is not supported",
                    ),
                    &request_id,
                );
            }
            if let Some(kwargs) = &request.chat_template_kwargs
                && let Some(unknown) = kwargs.extra.keys().next()
            {
                return with_request_id(
                    error_response(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "invalid_parameter",
                        &format!("unsupported chat_template_kwargs parameter `{unknown}`"),
                    ),
                    &request_id,
                );
            }
            if let Err(err) =
                validate_tools_and_choice(request.tools.as_deref(), request.tool_choice.as_ref())
            {
                return with_request_id(
                    error_response(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "invalid_parameter",
                        &err.to_string(),
                    ),
                    &request_id,
                );
            }
            let template_format = state.template_format();
            let synthetic_chat = ChatRequest {
                model: request.model,
                messages: Vec::new(),
                max_tokens: None,
                max_completion_tokens: None,
                stream: None,
                stream_options: None,
                stop: None,
                temperature: None,
                top_p: None,
                top_k: None,
                n: None,
                seed: None,
                ignore_eos: None,
                tools: request.tools.clone(),
                tool_choice: request.tool_choice.clone(),
                parallel_tool_calls: None,
                response_format: None,
                logprobs: None,
                top_logprobs: None,
                presence_penalty: None,
                frequency_penalty: None,
                repetition_penalty: None,
                min_p: None,
                reasoning_effort: request.reasoning_effort,
                thinking: request.thinking,
                chat_template_kwargs: request.chat_template_kwargs,
                user: None,
                extra: BTreeMap::new(),
            };
            let thinking_controls =
                match resolve_thinking_controls(&synthetic_chat, template_format) {
                    Ok(ctrl) => ctrl,
                    Err(message) => {
                        return with_request_id(
                            error_response(
                                StatusCode::BAD_REQUEST,
                                "invalid_request_error",
                                "invalid_parameter",
                                &message,
                            ),
                            &request_id,
                        );
                    }
                };
            let drop_thinking = synthetic_chat
                .chat_template_kwargs
                .as_ref()
                .and_then(|k| k.drop_thinking)
                .unwrap_or(true);
            let options = ChatTemplateOptions {
                format: template_format,
                thinking_mode: thinking_controls.mode,
                reasoning_effort: thinking_controls.effort,
                drop_thinking,
                preserve_thinking: thinking_controls.preserve_thinking,
                enable_thinking: thinking_controls.enable_thinking,
                add_bos: request.add_special_tokens,
                tools: request.tools,
                tool_choice: request.tool_choice,
                deepseek_tool_suffix: synthetic_chat
                    .chat_template_kwargs
                    .as_ref()
                    .is_some_and(|k| k.deepseek_tool_suffix),
                ..ChatTemplateOptions::default()
            };
            let encode_result = if large_body {
                let permit = LONG_CHAT_SLOTS
                    .acquire()
                    .await
                    .expect("static semaphore remains open");
                let tokenizer = state.tokenizer.clone();
                match tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    tokenizer.encode_chat_for_serving(&messages, &options)
                })
                .await
                {
                    Ok(res) => res,
                    Err(_) => {
                        return with_request_id(
                            error_response(
                                StatusCode::INTERNAL_SERVER_ERROR,
                                "server_error",
                                "tokenization_failed",
                                "chat tokenizer worker failed",
                            ),
                            &request_id,
                        );
                    }
                }
            } else {
                state.tokenizer.encode_chat_for_serving(&messages, &options)
            };
            match encode_result {
                Ok(encoded) => encoded.token_ids,
                Err(err) => {
                    return with_request_id(
                        error_response(
                            StatusCode::BAD_REQUEST,
                            "invalid_request_error",
                            "invalid_parameter",
                            &err.to_string(),
                        ),
                        &request_id,
                    );
                }
            }
        }
    };

    let token_strs = request.return_token_strs.then(|| {
        tokens
            .iter()
            .map(|&id| state.tokenizer.decode_single_token(id).0)
            .collect::<Vec<String>>()
    });
    let body = json!({
        "count": tokens.len(),
        "max_model_len": state.max_model_len,
        "tokens": tokens,
        "token_strs": token_strs,
    });
    with_request_id(Json(body).into_response(), &request_id)
}

pub(super) async fn detokenize(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    let request_id = extract_request_id(&headers, &state);
    if let Some(response) = authorize_bearer(&headers, &state) {
        return with_request_id(response, &request_id);
    }
    let identity = state.identity.clone();
    let response = detokenize_authorized(state, body, request_id).await;
    with_identity_headers(response, &identity)
}

async fn detokenize_authorized(state: Arc<AppState>, body: Body, request_id: String) -> Response {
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
    let request: DetokenizeRequest = match serde_json::from_slice(&raw_bytes) {
        Ok(parsed) => parsed,
        Err(err) => {
            return with_request_id(
                error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_json",
                    &format!("invalid detokenize JSON body: {err}"),
                ),
                &request_id,
            );
        }
    };
    if let Some(response) = validate_optional_model(request.model.as_deref(), &state) {
        return with_request_id(response, &request_id);
    }
    let vocab_size = state.tokenizer.vocab_size();
    if let Some(&bad) = request
        .tokens
        .iter()
        .find(|&&id| (id as usize) >= vocab_size)
    {
        return with_request_id(
            error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_parameter",
                &format!("token id {bad} exceeds vocab_size={vocab_size}"),
            ),
            &request_id,
        );
    }
    let prompt = state.tokenizer.decode(&request.tokens);
    with_request_id(
        Json(json!({ "prompt": prompt })).into_response(),
        &request_id,
    )
}
