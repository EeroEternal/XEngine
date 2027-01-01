use super::*;

pub(super) async fn chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    let request_id = extract_request_id(&headers, &state);
    let cache_scope = match authorize_inference_request(&headers, &state) {
        Ok(scope) => scope,
        Err(response) => return with_request_id(*response, &request_id),
    };
    let identity = state.identity.clone();
    let response = chat_completions_authorized(state, headers, body, request_id, cache_scope).await;
    with_identity_headers(response, &identity)
}

pub(super) async fn chat_completions_authorized(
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
    let request: ChatRequest = match serde_json::from_slice(&raw_bytes) {
        Ok(parsed) => parsed,
        Err(err) => {
            return with_request_id(
                error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_json",
                    &format!("invalid chat completion JSON body: {err}"),
                ),
                &request_id,
            );
        }
    };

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
    if let Some(response) = reject_unsupported(&request) {
        return with_request_id(response, &request_id);
    }
    let sampling = match resolve_sampling_params(&request, &state) {
        Ok(sampling) => sampling,
        Err(response) => return with_request_id(response, &request_id),
    };
    let stops = match normalise_stops(request.stop.clone()) {
        Ok(stops) => stops,
        Err(response) => return with_request_id(response, &request_id),
    };
    if request.messages.is_empty() {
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
    let template_format = state.template_format();
    let thinking_controls = match resolve_thinking_controls(&request, template_format) {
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
    let thinking_mode = thinking_controls.mode;
    let allow_parallel = request.parallel_tool_calls.unwrap_or(true);
    let split_thinking = thinking_mode == ThinkingMode::Thinking;
    let resolved_tool_choice =
        match validate_tools_and_choice(request.tools.as_deref(), request.tool_choice.as_ref()) {
            Ok(choice) => choice,
            Err(error) => {
                return with_request_id(
                    error_response(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "invalid_parameter",
                        &error.to_string(),
                    ),
                    &request_id,
                );
            }
        };
    let tool_calling_active = !matches!(resolved_tool_choice, ResolvedToolChoice::None);
    let compiled_schema = if let Some(rf) = request.response_format.as_ref() {
        match parse_response_format(rf) {
            Ok((_fmt, compiled)) => compiled,
            Err(error) => {
                return with_request_id(
                    error_response(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "invalid_parameter",
                        &error.to_string(),
                    ),
                    &request_id,
                );
            }
        }
    } else {
        None
    };
    if compiled_schema.is_some() && tool_calling_active {
        return with_request_id(
            error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_parameter",
                "response_format json_object/json_schema cannot be combined with active tools",
            ),
            &request_id,
        );
    }
    let constraint: Option<Box<dyn TokenConstraint>> = if let Some(compiled) = compiled_schema {
        let vocab = state.tokenizer.constraint_index();
        let shared_schema = vocab.intern_schema(compiled);
        Some(
            Box::new(StructuredTokenConstraint(StructuredOutputConstraint::new(
                shared_schema,
                vocab,
                split_thinking,
            ))) as Box<dyn TokenConstraint>,
        )
    } else if template_format == ChatTemplateFormat::Qwen4
        && matches!(
            resolved_tool_choice,
            ResolvedToolChoice::Required | ResolvedToolChoice::Function(_)
        )
    {
        let vocab = state.tokenizer.constraint_index();
        let tools_slice = request.tools.as_deref().unwrap_or(&[]);
        Qwen4ToolChoiceConstraint::build(
            &state.tokenizer,
            &vocab,
            tools_slice,
            &resolved_tool_choice,
            split_thinking,
            allow_parallel,
        )
        .map(|c| Box::new(Qwen4ToolTokenConstraint(c)) as Box<dyn TokenConstraint>)
    } else {
        None
    };
    let drop_thinking = request
        .chat_template_kwargs
        .as_ref()
        .and_then(|k| k.drop_thinking)
        .unwrap_or(true);
    let options = ChatTemplateOptions {
        format: template_format,
        thinking_mode,
        reasoning_effort: thinking_controls.effort,
        drop_thinking,
        preserve_thinking: thinking_controls.preserve_thinking,
        enable_thinking: thinking_controls.enable_thinking,
        tools: request.tools.clone(),
        tool_choice: request.tool_choice.clone(),
        deepseek_tool_suffix: request
            .chat_template_kwargs
            .as_ref()
            .is_some_and(|k| k.deepseek_tool_suffix),
        parallel_tool_calls: allow_parallel,
        ..ChatTemplateOptions::default()
    };
    // Keep readiness probes and streaming frames runnable during long CPU prefills.
    let large_body = raw_bytes.len() >= 16 * 1024;
    drop(raw_bytes);
    let result = if large_body {
        let permit = LONG_CHAT_SLOTS
            .acquire()
            .await
            .expect("static semaphore remains open");
        let tokenizer = state.tokenizer.clone();
        let messages = request.messages;
        let task = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            tokenizer.encode_chat_for_serving(&messages, &options)
        });
        match task.await {
            Ok(result) => result,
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
        state
            .tokenizer
            .encode_chat_for_serving(&request.messages, &options)
    };
    let encoded = match result {
        Ok(encoded) => encoded,
        Err(error) => {
            return with_request_id(
                error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_parameter",
                    &error.to_string(),
                ),
                &request_id,
            );
        }
    };
    let prompt_tokens = encoded.token_ids.len();
    let max_new_tokens = request
        .max_completion_tokens
        .or(request.max_tokens)
        .unwrap_or(DEFAULT_MAX_TOKENS);
    if let Err(error) =
        state
            .tokenizer
            .validate_lengths(prompt_tokens, max_new_tokens, state.max_model_len)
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
        request_kv_page_demand(prompt_tokens, max_new_tokens, state.page_block_tokens);
    let capacity = state.num_kv_pages.load(Ordering::Acquire);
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
        .is_some_and(|options| options.include_usage);
    let prompt_ids: Vec<i32> = encoded.token_ids.iter().map(|id| *id as i32).collect();
    let (cache_key_tokens, multimodal_payload) = if encoded.multimodal.is_empty() {
        (None, None)
    } else {
        let arch = match state.tokenizer.multimodal_config().map(|c| c.architecture) {
            Some(VisionArchitecture::DeepSeekV41) => "deepseek_v41",
            Some(VisionArchitecture::Qwen4Vl) | None => "qwen4_vl",
        };
        let manifest = StagedMmManifestSpec {
            architecture: arch,
            prompt_len: prompt_ids.len(),
            mrope_position_delta: encoded.multimodal.mrope_position_delta,
            items: encoded
                .multimodal
                .items
                .into_iter()
                .map(|item| StagedMmItemSpec {
                    modality: match item.modality {
                        MediaModality::Image => "image",
                        MediaModality::Video => "video",
                    },
                    content_hash: item.content_hash,
                    token_offset: item.token_offset,
                    num_vision_tokens: item.num_vision_tokens,
                    span_start: item.span_start,
                    span_end: item.span_end,
                    grid_thw: item.grid_thw,
                    llm_grid_hw: item.llm_grid_hw,
                    timestamps: item.timestamps,
                    frame_token_offsets: item.frame_token_offsets,
                    frame_bytes: item.frame_bytes,
                })
                .collect(),
        };
        let staged = match stage_multimodal_payload(&manifest) {
            Ok(payload) => payload,
            Err(err) => {
                return with_request_id(
                    error_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "server_error",
                        "multimodal_staging_failed",
                        &format!("failed to stage multimodal payload: {err}"),
                    ),
                    &request_id,
                );
            }
        };
        (Some(encoded.cache_key_tokens), Some(staged))
    };

    if stream_mode {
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
                prompt_tokens: prompt_ids,
                cache_key_tokens,
                cache_scope,
                multimodal: multimodal_payload,
                max_new_tokens,
                sampling,
                constraint,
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
            "xengine_serve request_id={request_id} traceparent={:?} loop_id={loop_request_id} prompt_tokens={prompt_tokens} max_tokens={max_new_tokens} stream=true stops={} seed={:?} user={:?}",
            traceparent,
            stops.len(),
            request.seed,
            request.user
        );

        let created = now_secs();
        let model = state.served_model_name.clone();
        let decoder = StreamDecoder::new(&state.tokenizer, stops);
        let initial_state = StreamState {
            rx,
            decoder,
            guard,
            handle,
            tokenizer: state.tokenizer.clone(),
            loop_id: loop_request_id,
            req_id: request_id.clone(),
            model,
            created,
            include_usage,
            prompt_tokens,
            enable_logprobs: request.logprobs.unwrap_or(false),
            top_logprobs_requested: request.top_logprobs.is_some(),
            buffered_logprobs: Vec::new(),
            tool_parser: tool_calling_active.then(|| {
                let mut parser =
                    ToolCallStreamParser::new_with_tools(template_format, request.tools.clone());
                if !allow_parallel {
                    parser.set_max_calls(1);
                }
                parser
            }),
            reasoning: ReasoningSplitter::for_format(template_format, split_thinking),
            track_reasoning_tokens: split_thinking,
            reasoning_tokens: 0,
            sent_role: false,
            sent_done: false,
            otlp: state.otlp.clone(),
            traceparent: traceparent.clone(),
            received_unix_ns,
            first_token_unix_ns: None,
        };

        let event_stream = stream::unfold(initial_state, |mut s| async move {
            if s.sent_done {
                return None;
            }
            let mut payloads: Vec<String> = Vec::new();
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
                    if !s.sent_role {
                        payloads.push(format!(
                            "data: {}\n\n",
                            chunk_json(
                                &s.req_id,
                                &s.model,
                                s.created,
                                json!({"role": "assistant", "content": ""}),
                                None,
                                None,
                            )
                        ));
                        s.sent_role = true;
                    }
                    let was_in_reasoning = s.reasoning.is_in_reasoning();
                    let delta = s.decoder.push(token);
                    if s.enable_logprobs {
                        s.buffered_logprobs.push(format_logprob_item(
                            &s.tokenizer,
                            token,
                            logprob.as_ref(),
                            s.top_logprobs_requested,
                        ));
                    }
                    if !delta.text.is_empty() {
                        emit_generated_text(&mut s, &delta.text, &mut payloads);
                    }
                    if was_in_reasoning {
                        s.reasoning_tokens += 1;
                    }
                    if delta.finished == Some(TokenizerFinishReason::StopString) {
                        s.guard.disarm();
                        s.handle.complete_stop(s.loop_id);
                        flush_reasoning_and_tools(&mut s, &mut payloads);
                        let stop_reason = if s
                            .tool_parser
                            .as_ref()
                            .is_some_and(|p| p.emitted_tool_calls() > 0)
                        {
                            "tool_calls"
                        } else {
                            "stop"
                        };
                        payloads.push(format!(
                            "data: {}\n\n",
                            chunk_json(
                                &s.req_id,
                                &s.model,
                                s.created,
                                json!({}),
                                Some(stop_reason),
                                None
                            )
                        ));
                        if s.include_usage {
                            payloads.push(format!(
                                "data: {}\n\n",
                                usage_chunk_json(
                                    &s.req_id,
                                    &s.model,
                                    s.created,
                                    s.prompt_tokens,
                                    s.decoder.token_count(),
                                    s.track_reasoning_tokens.then_some(s.reasoning_tokens),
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
                                finish_reason: stop_reason.to_owned(),
                                received_unix_ns: s.received_unix_ns,
                                first_token_unix_ns: s.first_token_unix_ns,
                                finished_unix_ns: crate::otlp::now_unix_ns(),
                            });
                        }
                        return Some((Ok::<_, std::convert::Infallible>(bytes_from(payloads)), s));
                    }
                    Some((Ok::<_, std::convert::Infallible>(bytes_from(payloads)), s))
                }
                Some(LoopEvent::Finished {
                    reason,
                    cached_tokens,
                    ..
                }) => {
                    s.guard.disarm();
                    if !s.sent_role {
                        payloads.push(format!(
                            "data: {}\n\n",
                            chunk_json(
                                &s.req_id,
                                &s.model,
                                s.created,
                                json!({"role": "assistant", "content": ""}),
                                None,
                                None,
                            )
                        ));
                    }
                    let tail = s.decoder.finish(finish_reason_to_tokenizer(reason));
                    if !tail.text.is_empty() {
                        emit_generated_text(&mut s, &tail.text, &mut payloads);
                    }
                    flush_reasoning_and_tools(&mut s, &mut payloads);
                    let stopped_by_stop_str =
                        tail.finished == Some(TokenizerFinishReason::StopString);
                    if !stopped_by_stop_str
                        && reason == LoopFinishReason::StopToken
                        && let Some(err) = s.tool_parser.as_ref().and_then(|p| p.qwen4_error())
                    {
                        payloads.push(format!(
                            "data: {}\n\n",
                            json!({
                                "error": {
                                    "message": err.message(),
                                    "type": err.code(),
                                    "code": 500,
                                }
                            })
                        ));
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
                                finish_reason: "tool_parse_error".to_owned(),
                                received_unix_ns: s.received_unix_ns,
                                first_token_unix_ns: s.first_token_unix_ns,
                                finished_unix_ns: crate::otlp::now_unix_ns(),
                            });
                        }
                        return Some((Ok::<_, std::convert::Infallible>(bytes_from(payloads)), s));
                    }
                    let base_reason = if stopped_by_stop_str {
                        "stop"
                    } else {
                        finish_reason_text(reason)
                    };
                    let final_reason = if !matches!(base_reason, "length" | "cancelled" | "failed")
                        && s.tool_parser
                            .as_ref()
                            .is_some_and(|p| p.emitted_tool_calls() > 0)
                    {
                        "tool_calls"
                    } else {
                        base_reason
                    };
                    payloads.push(format!(
                        "data: {}\n\n",
                        chunk_json(
                            &s.req_id,
                            &s.model,
                            s.created,
                            json!({}),
                            Some(final_reason),
                            None
                        )
                    ));
                    if s.include_usage {
                        payloads.push(format!(
                            "data: {}\n\n",
                            usage_chunk_json(
                                &s.req_id,
                                &s.model,
                                s.created,
                                s.prompt_tokens,
                                s.decoder.token_count(),
                                s.track_reasoning_tokens.then_some(s.reasoning_tokens),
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
                    if let Some(ref otlp) = s.otlp {
                        otlp.record(crate::otlp::RequestTraceRecord {
                            request_id: s.req_id.clone(),
                            traceparent: s.traceparent.clone(),
                            model: s.model.clone(),
                            stream: true,
                            prompt_tokens: s.prompt_tokens,
                            output_tokens: s.decoder.token_count(),
                            cached_tokens: 0,
                            finish_reason: "failed".to_owned(),
                            received_unix_ns: s.received_unix_ns,
                            first_token_unix_ns: s.first_token_unix_ns,
                            finished_unix_ns: crate::otlp::now_unix_ns(),
                        });
                    }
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

    // Non-streaming: unbounded receiver prevents silent token drops on fast bursts.
    let (tx, mut rx) = mpsc::unbounded_channel::<LoopEvent>();
    let sink: xe_scheduler::EventSink = Arc::new(move |event: LoopEvent| {
        let _ = tx.send(event);
    });
    let (loop_request_id, mut guard) = match submit_request_async(
        &handle,
        SubmitRequest {
            prompt_tokens: prompt_ids,
            cache_key_tokens,
            cache_scope,
            multimodal: multimodal_payload,
            max_new_tokens,
            sampling,
            constraint,
            kv_pull_hint_tokens,
            sink,
        },
    )
    .await
    {
        Ok(pair) => pair,
        Err(err) => return with_request_id(map_submit_error(err), &request_id),
    };

    println!(
        "xengine_serve request_id={request_id} traceparent={:?} loop_id={loop_request_id} prompt_tokens={prompt_tokens} max_tokens={max_new_tokens} stream=false stops={} seed={:?} user={:?}",
        traceparent,
        stops.len(),
        request.seed,
        request.user
    );

    let created = now_secs();
    let model = state.served_model_name.clone();
    let mut decoder = StreamDecoder::new(&state.tokenizer, stops);
    let enable_logprobs = request.logprobs.unwrap_or(false);
    let top_logprobs_requested = request.top_logprobs.is_some();
    let mut logprobs_content = Vec::new();
    let mut text = String::new();
    let mut reasoning_tracker = ReasoningSplitter::for_format(template_format, split_thinking);
    let mut reasoning_tokens = 0usize;
    let mut finish_reason_str = "length";
    let mut stopped_by_stop_string = false;
    let mut cached_tokens = 0usize;
    let mut first_token_unix_ns: Option<u64> = None;
    let mut failure: Option<String> = None;

    while let Some(event) = rx.recv().await {
        match event {
            LoopEvent::Token {
                token,
                logprob,
                cached_tokens: token_cached_tokens,
                ..
            } => {
                if first_token_unix_ns.is_none() {
                    first_token_unix_ns = Some(crate::otlp::now_unix_ns());
                }
                cached_tokens = token_cached_tokens;
                if enable_logprobs {
                    logprobs_content.push(format_logprob_item(
                        &state.tokenizer,
                        token,
                        logprob.as_ref(),
                        top_logprobs_requested,
                    ));
                }
                let was_in_reasoning = reasoning_tracker.is_in_reasoning();
                let delta = decoder.push(token);
                if !delta.text.is_empty() {
                    let _ = reasoning_tracker.push(&delta.text);
                }
                if was_in_reasoning {
                    reasoning_tokens += 1;
                }
                text.push_str(&delta.text);
                if delta.finished == Some(TokenizerFinishReason::StopString) {
                    guard.armed = false;
                    handle.complete_stop(loop_request_id);
                    finish_reason_str = "stop";
                    stopped_by_stop_string = true;
                    break;
                }
            }
            LoopEvent::Finished {
                reason: finished,
                cached_tokens: finished_cached_tokens,
                ..
            } => {
                guard.armed = false;
                cached_tokens = finished_cached_tokens;
                let tail = decoder.finish(finish_reason_to_tokenizer(finished));
                text.push_str(&tail.text);
                if tail.finished == Some(TokenizerFinishReason::StopString) {
                    stopped_by_stop_string = true;
                    finish_reason_str = "stop";
                } else {
                    finish_reason_str = finish_reason_text(finished);
                }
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
    let completion_tokens = decoder.token_count();
    let logprobs_payload = if enable_logprobs {
        Some(json!({
            "content": logprobs_content,
        }))
    } else {
        None
    };
    let (message_payload, finish_reason_str, tool_parse_err) = assistant_message(
        &text,
        split_thinking,
        tool_calling_active,
        allow_parallel,
        template_format,
        request.tools.as_deref(),
        finish_reason_str,
    );
    if !stopped_by_stop_string
        && finish_reason_str == "stop"
        && let Some(err) = tool_parse_err
    {
        return with_request_id(
            error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                err.code(),
                err.code(),
                &err.message(),
            ),
            &request_id,
        );
    }
    if let Some(ref otlp) = state.otlp {
        otlp.record(crate::otlp::RequestTraceRecord {
            request_id: request_id.clone(),
            traceparent: traceparent.clone(),
            model: model.clone(),
            stream: false,
            prompt_tokens,
            output_tokens: completion_tokens,
            cached_tokens,
            finish_reason: finish_reason_str.to_owned(),
            received_unix_ns,
            first_token_unix_ns,
            finished_unix_ns: crate::otlp::now_unix_ns(),
        });
    }
    let body = json!({
        "id": request_id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": message_payload,
            "logprobs": logprobs_payload,
            "finish_reason": finish_reason_str,
        }],
        "usage": usage_json(
            prompt_tokens,
            completion_tokens,
            split_thinking.then_some(reasoning_tokens),
            cached_tokens,
        ),
    });
    with_request_id(Json(body).into_response(), &request_id)
}
