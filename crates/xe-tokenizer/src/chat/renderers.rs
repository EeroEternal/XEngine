use super::*;

fn reasoning_budget(effort: Option<&str>) -> Result<u32> {
    let Some(raw) = effort else {
        return Ok(75); // DEFAULT_REASONING_EFFORT = "high"
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "minimal" | "low" => Ok(50),
        "none" | "off" | "medium" | "high" | "xhigh" => Ok(75),
        "max" => Ok(100),
        other => {
            let budget: u32 = other.parse().map_err(|_| {
                TokenizerError::Invalid(format!(
                    "invalid reasoning_effort `{raw}`: expected none/minimal/low/medium/high/xhigh/max or an integer in 1..=100"
                ))
            })?;
            if (1..=100).contains(&budget) {
                Ok(budget)
            } else {
                Err(TokenizerError::Invalid(format!(
                    "reasoning_effort {budget} is outside 1..=100"
                )))
            }
        }
    }
}

pub(super) fn render_reasoning_effort(
    index: usize,
    mode: ThinkingMode,
    effort: Option<&str>,
) -> Result<String> {
    if index != 0 {
        return Ok(String::new());
    }
    let budget = reasoning_budget(effort)?;
    if mode != ThinkingMode::Thinking {
        return Ok(String::new());
    }
    Ok(format!(
        "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
    ))
}

#[derive(Debug, Clone)]
enum DeepSeekUserBlock {
    Piece(ContentPiece),
    ToolResult {
        tool_use_id: String,
        pieces: Vec<ContentPiece>,
    },
}

#[derive(Debug, Clone)]
enum DeepSeekTurn {
    System {
        pieces: Vec<ContentPiece>,
    },
    User {
        blocks: Vec<DeepSeekUserBlock>,
    },
    LatestReminder {
        pieces: Vec<ContentPiece>,
    },
    Assistant {
        pieces: Vec<ContentPiece>,
        reasoning: Option<String>,
        tool_calls: Option<serde_json::Value>,
        wo_eos: bool,
    },
}

impl DeepSeekTurn {
    fn is_assistant_or_reminder(&self) -> bool {
        matches!(self, Self::Assistant { .. } | Self::LatestReminder { .. })
    }
}

fn reject_deepseek_image_placeholder_in_text(text: &str, field_desc: &str) -> Result<()> {
    if text.contains(DEEPSEEK_IMAGE_TOKEN) {
        return Err(TokenizerError::Invalid(format!(
            "{field_desc} contains image special token `{DEEPSEEK_IMAGE_TOKEN}`; images must be separate image content blocks"
        )));
    }
    Ok(())
}

fn parse_deepseek_block_item(
    block: &serde_json::Value,
    mm_cfg: Option<&MultimodalConfig>,
) -> Result<Option<ContentPiece>> {
    let btype = block
        .get("type")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    match btype {
        "text" => {
            let txt = block
                .get("text")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            reject_deepseek_image_placeholder_in_text(txt, "text content block")?;
            if txt.is_empty() {
                Ok(None)
            } else {
                Ok(Some(ContentPiece::Text(txt.to_owned())))
            }
        }
        "image" | "image_url" => {
            if !mm_cfg.is_some_and(MultimodalConfig::supports_images) {
                return Err(TokenizerError::Unsupported(format!(
                    "multimodal content_blocks type `{btype}` is not supported"
                )));
            }
            let url = block
                .get("image_url")
                .and_then(|v| {
                    v.as_str()
                        .or_else(|| v.get("url").and_then(serde_json::Value::as_str))
                })
                .or_else(|| {
                    block.get("image").and_then(|v| {
                        v.as_str()
                            .or_else(|| v.get("url").and_then(serde_json::Value::as_str))
                    })
                })
                .or_else(|| block.get("url").and_then(serde_json::Value::as_str))
                .ok_or_else(|| {
                    TokenizerError::Invalid(format!(
                        "content_blocks entry of type `{btype}` is missing image URL"
                    ))
                })?;
            Ok(Some(ContentPiece::Image {
                url: url.to_owned(),
            }))
        }
        "video" | "video_url" => Err(TokenizerError::Unsupported(format!(
            "multimodal content_blocks type `{btype}` is not supported for DeepSeek-V4.1"
        ))),
        other => Err(TokenizerError::Unsupported(format!(
            "multimodal content_blocks type `{other}` is not supported"
        ))),
    }
}

fn extract_deepseek_non_user_pieces(
    message: &ChatMessage,
    mm_cfg: Option<&MultimodalConfig>,
) -> Result<Vec<ContentPiece>> {
    if let Some(blocks) = &message.content_blocks {
        let Some(arr) = blocks.as_array() else {
            return Err(TokenizerError::Invalid(
                "`content_blocks` must be a JSON array".to_owned(),
            ));
        };
        let mut out = Vec::with_capacity(arr.len());
        for block in arr {
            if let Some(piece) = parse_deepseek_block_item(block, mm_cfg)? {
                out.push(piece);
            }
        }
        return Ok(out);
    }
    match &message.content {
        None => Ok(Vec::new()),
        Some(MessageContent::Text(txt)) => {
            reject_deepseek_image_placeholder_in_text(txt, "message content")?;
            if txt.is_empty() {
                Ok(Vec::new())
            } else {
                Ok(vec![ContentPiece::Text(txt.clone())])
            }
        }
        Some(content) => {
            let pieces = content.resolve_pieces(mm_cfg)?;
            let has_image = pieces
                .iter()
                .any(|p| matches!(p, ContentPiece::Image { .. }));
            for piece in &pieces {
                match piece {
                    ContentPiece::Text(t) => {
                        reject_deepseek_image_placeholder_in_text(t, "text content block")?;
                    }
                    ContentPiece::Video { .. } => {
                        return Err(TokenizerError::Unsupported(
                            "multimodal content part type `video_url` is not supported for DeepSeek-V4.1"
                                .to_owned(),
                        ));
                    }
                    ContentPiece::Image { .. } => {}
                }
            }
            if !has_image && pieces.len() > 1 {
                let mut joined = String::new();
                for p in pieces {
                    if let ContentPiece::Text(t) = p {
                        joined.push_str(&t);
                    }
                }
                return Ok(if joined.is_empty() {
                    Vec::new()
                } else {
                    vec![ContentPiece::Text(joined)]
                });
            }
            Ok(pieces)
        }
    }
}

fn extract_deepseek_user_blocks(
    message: &ChatMessage,
    mm_cfg: Option<&MultimodalConfig>,
) -> Result<Vec<DeepSeekUserBlock>> {
    if let Some(blocks) = &message.content_blocks {
        let Some(arr) = blocks.as_array() else {
            return Err(TokenizerError::Invalid(
                "`content_blocks` must be a JSON array".to_owned(),
            ));
        };
        let mut out = Vec::with_capacity(arr.len());
        for block in arr {
            let btype = block
                .get("type")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            if btype == "tool_result" {
                let tool_use_id = block
                    .get("tool_use_id")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let mut tr_pieces = Vec::new();
                match block.get("content") {
                    None | Some(serde_json::Value::Null) => {}
                    Some(serde_json::Value::String(s)) => {
                        reject_deepseek_image_placeholder_in_text(s, "tool_result content")?;
                        if !s.is_empty() {
                            tr_pieces.push(ContentPiece::Text(s.clone()));
                        }
                    }
                    Some(serde_json::Value::Array(sub_arr)) => {
                        for sub in sub_arr {
                            if let Some(p) = parse_deepseek_block_item(sub, mm_cfg)? {
                                tr_pieces.push(p);
                            }
                        }
                    }
                    Some(_) => {
                        return Err(TokenizerError::Invalid(
                            "`tool_result.content` must be a string or content block array"
                                .to_owned(),
                        ));
                    }
                }
                out.push(DeepSeekUserBlock::ToolResult {
                    tool_use_id,
                    pieces: tr_pieces,
                });
            } else if let Some(piece) = parse_deepseek_block_item(block, mm_cfg)? {
                out.push(DeepSeekUserBlock::Piece(piece));
            }
        }
        return Ok(out);
    }
    let pieces = extract_deepseek_non_user_pieces(message, mm_cfg)?;
    Ok(pieces.into_iter().map(DeepSeekUserBlock::Piece).collect())
}

fn preprocess_deepseek_turns(
    messages: &[ChatMessage],
    mm_cfg: Option<&MultimodalConfig>,
) -> Result<Vec<DeepSeekTurn>> {
    let mut turns: Vec<DeepSeekTurn> = Vec::with_capacity(messages.len());
    for message in messages {
        if message.tools.is_some() {
            return Err(TokenizerError::Unsupported(
                "per-message `tools` is not supported; pass top-level `tools` instead".to_owned(),
            ));
        }
        if message.function_call.is_some() {
            return Err(TokenizerError::Unsupported(
                "legacy `function_call` is not supported; use `tool_calls` instead".to_owned(),
            ));
        }
        if message.tool_calls.is_some() && message.role != "assistant" {
            return Err(TokenizerError::Invalid(
                "`tool_calls` is only valid on `assistant` messages".to_owned(),
            ));
        }
        if message.tool_call_id.is_some() && message.role != "tool" {
            return Err(TokenizerError::Invalid(
                "`tool_call_id` is only valid on `tool` messages".to_owned(),
            ));
        }
        if message.response_format.is_some() {
            return Err(TokenizerError::Unsupported(
                "response_format is not supported by xengine online serving (P0)".to_owned(),
            ));
        }
        if message.task.is_some() {
            return Err(TokenizerError::Unsupported(
                "internal task messages are not supported".to_owned(),
            ));
        }
        if message.audio.is_some() {
            return Err(TokenizerError::Unsupported(
                "multimodal audio inputs are not supported".to_owned(),
            ));
        }
        let reasoning = message.resolved_reasoning()?;
        if let Some(ref rc) = reasoning {
            reject_deepseek_image_placeholder_in_text(rc, "reasoning_content")?;
        }
        match message.role.as_str() {
            "system" => {
                let pieces = extract_deepseek_non_user_pieces(message, mm_cfg)?;
                turns.push(DeepSeekTurn::System { pieces });
            }
            "user" => {
                let user_blocks = extract_deepseek_user_blocks(message, mm_cfg)?;
                if let Some(DeepSeekTurn::User { blocks }) = turns.last_mut() {
                    blocks.extend(user_blocks);
                } else {
                    turns.push(DeepSeekTurn::User {
                        blocks: user_blocks,
                    });
                }
            }
            "tool" => {
                let tr_pieces = extract_deepseek_non_user_pieces(message, mm_cfg)?;
                let tr_block = DeepSeekUserBlock::ToolResult {
                    tool_use_id: message.tool_call_id.clone().unwrap_or_default(),
                    pieces: tr_pieces,
                };
                if let Some(DeepSeekTurn::User { blocks }) = turns.last_mut() {
                    blocks.push(tr_block);
                } else {
                    turns.push(DeepSeekTurn::User {
                        blocks: vec![tr_block],
                    });
                }
            }
            "latest_reminder" => {
                let pieces = extract_deepseek_non_user_pieces(message, mm_cfg)?;
                turns.push(DeepSeekTurn::LatestReminder { pieces });
            }
            "assistant" => {
                let pieces = extract_deepseek_non_user_pieces(message, mm_cfg)?;
                turns.push(DeepSeekTurn::Assistant {
                    pieces,
                    reasoning,
                    tool_calls: message.tool_calls.clone(),
                    wo_eos: message.wo_eos,
                });
            }
            other => {
                return Err(TokenizerError::Invalid(format!("unknown role `{other}`")));
            }
        }
    }

    // Reorder `tool_result` blocks within merged user turns to match the preceding assistant's `tool_calls` ID order.
    let mut last_call_order: Vec<String> = Vec::new();
    for turn in &mut turns {
        match turn {
            DeepSeekTurn::Assistant {
                tool_calls: Some(raw_calls),
                ..
            } => {
                last_call_order.clear();
                if let Some(arr) = raw_calls.as_array() {
                    for tc in arr {
                        let tc_id = tc
                            .get("id")
                            .and_then(serde_json::Value::as_str)
                            .or_else(|| {
                                tc.get("function")
                                    .and_then(|f| f.get("id"))
                                    .and_then(serde_json::Value::as_str)
                            })
                            .unwrap_or("");
                        if !tc_id.is_empty() {
                            last_call_order.push(tc_id.to_owned());
                        }
                    }
                }
            }
            DeepSeekTurn::User { blocks } if !last_call_order.is_empty() => {
                let tool_count = blocks
                    .iter()
                    .filter(|b| matches!(b, DeepSeekUserBlock::ToolResult { .. }))
                    .count();
                if tool_count > 1 {
                    let mut tool_blocks: Vec<(usize, DeepSeekUserBlock)> = blocks
                        .iter()
                        .filter_map(|b| match b {
                            DeepSeekUserBlock::ToolResult { tool_use_id, .. } => {
                                let ord = last_call_order
                                    .iter()
                                    .position(|id| id == tool_use_id)
                                    .unwrap_or(0);
                                Some((ord, b.clone()))
                            }
                            DeepSeekUserBlock::Piece(_) => None,
                        })
                        .collect();
                    tool_blocks.sort_by_key(|(ord, _)| *ord);
                    let mut sorted_iter = tool_blocks.into_iter().map(|(_, b)| b);
                    for slot in blocks.iter_mut() {
                        if matches!(slot, DeepSeekUserBlock::ToolResult { .. })
                            && let Some(next_tr) = sorted_iter.next()
                        {
                            *slot = next_tr;
                        }
                    }
                }
            }
            _ => {}
        }
    }

    Ok(turns)
}

fn find_last_deepseek_user_turn(turns: &[DeepSeekTurn]) -> Option<usize> {
    turns
        .iter()
        .enumerate()
        .rev()
        .find(|(idx, turn)| match turn {
            DeepSeekTurn::System { .. } => *idx > 0,
            DeepSeekTurn::User { blocks } => {
                blocks.is_empty()
                    || blocks
                        .iter()
                        .any(|b| matches!(b, DeepSeekUserBlock::Piece(_)))
            }
            _ => false,
        })
        .map(|(idx, _)| idx)
}

pub(super) fn render_chatml(
    messages: &[ChatMessage],
    options: &ChatTemplateOptions,
    tools_prompt: &str,
) -> Result<String> {
    if let Some(effort) = options.reasoning_effort.as_deref() {
        let _ = reasoning_budget(Some(effort))?;
    }
    let mut prompt = String::new();
    let has_leading_system = messages.first().is_some_and(|m| m.role == "system");
    if !tools_prompt.is_empty() && !has_leading_system {
        prompt.push_str("<|im_start|>system\n");
        prompt.push_str(tools_prompt);
        prompt.push_str("<|im_end|>\n");
    }

    let mut index = 0usize;
    while index < messages.len() {
        let message = &messages[index];
        let content = message.resolved_content()?;
        match message.role.as_str() {
            "system" => {
                prompt.push_str("<|im_start|>system\n");
                prompt.push_str(&content);
                if index == 0 && !tools_prompt.is_empty() {
                    if !content.is_empty() {
                        prompt.push_str("\n\n");
                    }
                    prompt.push_str(tools_prompt);
                }
                prompt.push_str("<|im_end|>\n");
                index += 1;
            }
            "user" => {
                prompt.push_str("<|im_start|>user\n");
                prompt.push_str(&content);
                prompt.push_str("<|im_end|>\n");
                index += 1;
            }
            "assistant" => {
                prompt.push_str("<|im_start|>assistant\n");
                if let Some(reasoning) = message.reasoning_content.as_deref()
                    && !reasoning.is_empty()
                {
                    prompt.push_str("<think>\n");
                    prompt.push_str(reasoning);
                    prompt.push_str("\n</think>\n\n");
                }
                prompt.push_str(&content);
                if let Some(raw_calls) = &message.tool_calls {
                    let rendered_calls = render_chatml_tool_calls(raw_calls)?;
                    if !rendered_calls.is_empty() {
                        if !content.is_empty() {
                            prompt.push('\n');
                        }
                        prompt.push_str(&rendered_calls);
                    }
                }
                let is_last = index + 1 == messages.len();
                if !(is_last && message.wo_eos) {
                    prompt.push_str("<|im_end|>\n");
                }
                index += 1;
            }
            "tool" => {
                prompt.push_str("<|im_start|>user\n");
                let mut first = true;
                while index < messages.len() && messages[index].role == "tool" {
                    let tool_content = messages[index].resolved_content()?;
                    if !first {
                        prompt.push('\n');
                    }
                    first = false;
                    prompt.push_str("<tool_response>\n");
                    prompt.push_str(&tool_content);
                    prompt.push_str("\n</tool_response>");
                    index += 1;
                }
                prompt.push_str("<|im_end|>\n");
            }
            other => {
                return Err(TokenizerError::Invalid(format!("unknown role `{other}`")));
            }
        }
    }
    let needs_generation_prompt = messages
        .last()
        .is_some_and(|last| !(last.role == "assistant" && last.wo_eos));
    if needs_generation_prompt {
        prompt.push_str("<|im_start|>assistant\n");
        if options.thinking_mode == ThinkingMode::Thinking {
            prompt.push_str("<think>\n");
        }
    }
    Ok(prompt)
}

pub(super) fn note_single_tool(prompt: &mut String, parallel: bool) {
    if !parallel && !prompt.is_empty() {
        prompt.push_str("\nInvoke at most one tool.");
    }
}

pub(super) fn strip_leading_think(text: &mut String) {
    let Some(rest) = text.strip_prefix(THINK_START_TOKEN) else {
        return;
    };
    let rest = rest.strip_prefix('\n').unwrap_or(rest);
    *text = rest.to_owned();
}

/// Normalize Qwen4 `enable_thinking` + `reasoning_effort` into `"xhigh" | "high" | "low" | "off"`,
/// strictly rejecting contradictory settings (`enable_thinking=false` with active effort, or
/// `enable_thinking=true` with `"off"`/`"none"`).
pub fn normalize_qwen4_thinking(
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
    fallback_mode: ThinkingMode,
) -> Result<&'static str> {
    let parsed_effort = match reasoning_effort {
        None => None,
        Some(raw) => {
            let trimmed = raw.trim();
            let lower = trimmed.to_ascii_lowercase();
            let mapped = match lower.as_str() {
                "xhigh" | "max" | "ultra" => "xhigh",
                "high" | "medium" => "high",
                "low" | "minimal" => "low",
                "off" | "none" => "off",
                _ => {
                    if let Ok(num) = trimmed.parse::<f64>()
                        && num.is_finite()
                        && (0.0..=0.99).contains(&num)
                    {
                        if num == 0.0 {
                            "off"
                        } else if num < (1.0 / 3.0) {
                            "low"
                        } else if num < (2.0 / 3.0) {
                            "high"
                        } else {
                            "xhigh"
                        }
                    } else {
                        return Err(TokenizerError::Invalid(format!(
                            "invalid Qwen4 reasoning_effort `{raw}`: expected xhigh/high/low/off (or max/ultra/medium/minimal/none or float in [0, 0.99])"
                        )));
                    }
                }
            };
            Some(mapped)
        }
    };

    match (enable_thinking, parsed_effort) {
        (Some(false), Some(eff)) if eff != "off" => Err(TokenizerError::Invalid(format!(
            "conflicting thinking settings for Qwen4: enable_thinking=false with reasoning_effort={eff:?}"
        ))),
        (Some(true), Some("off")) => Err(TokenizerError::Invalid(
            "conflicting thinking settings for Qwen4: enable_thinking=true with reasoning_effort='off'"
                .to_owned(),
        )),
        (Some(false), _) => Ok("off"),
        (Some(true), Some(eff)) => Ok(eff),
        (Some(true), None) => Ok("high"),
        (None, Some(eff)) => Ok(eff),
        (None, None) => {
            if fallback_mode == ThinkingMode::Chat {
                Ok("off")
            } else {
                Ok("high")
            }
        }
    }
}

/// Build token-space `EncodeSegment`s for `ChatTemplateFormat::Qwen4`, matching `encoding_qwen4.py`.
pub fn render_qwen4_segments(
    messages: &[ChatMessage],
    options: &ChatTemplateOptions,
) -> Result<Vec<EncodeSegment>> {
    render_qwen4_segments_with_mm(messages, options, None)
}

fn push_qwen4_pieces(segs: &mut Vec<EncodeSegment>, pieces: Vec<ContentPiece>, trim: bool) {
    let total = pieces.len();
    for (idx, piece) in pieces.into_iter().enumerate() {
        match piece {
            ContentPiece::Text(t) => {
                let s = if trim && total == 1 {
                    t.trim().to_owned()
                } else if trim && idx == 0 {
                    t.trim_start().to_owned()
                } else if trim && idx + 1 == total {
                    t.trim_end().to_owned()
                } else {
                    t
                };
                if !s.is_empty() {
                    segs.push(EncodeSegment::data(s));
                }
            }
            ContentPiece::Image { url } => {
                let placeholder = format!(
                    "{QWEN_VISION_START_TOKEN}{QWEN_IMAGE_PAD_TOKEN}{QWEN_VISION_END_TOKEN}"
                );
                segs.push(EncodeSegment::media_image(url, &placeholder));
            }
            ContentPiece::Video { frame_urls, fps } => {
                let placeholder = format!(
                    "{QWEN_VISION_START_TOKEN}{QWEN_VIDEO_PAD_TOKEN}{QWEN_VISION_END_TOKEN}"
                );
                segs.push(EncodeSegment::media_video(frame_urls, fps, &placeholder));
            }
        }
    }
}

/// Build token-space `EncodeSegment`s for `ChatTemplateFormat::Qwen4` with optional multimodal support.
pub fn render_qwen4_segments_with_mm(
    messages: &[ChatMessage],
    options: &ChatTemplateOptions,
    mm_cfg: Option<&MultimodalConfig>,
) -> Result<Vec<EncodeSegment>> {
    if messages.is_empty() {
        return Err(TokenizerError::Invalid(
            "messages must contain at least one entry".to_owned(),
        ));
    }
    for message in messages {
        message.validate_supported_with_mm(mm_cfg)?;
    }
    let resolved_choice =
        validate_tools_and_choice(options.tools.as_deref(), options.tool_choice.as_ref())?;
    let tools_slice = options.tools.as_deref().unwrap_or(&[]);
    let effort = normalize_qwen4_thinking(
        options.enable_thinking,
        options.reasoning_effort.as_deref(),
        options.thinking_mode,
    )?;
    let preserve_thinking = options.preserve_thinking.unwrap_or(true);

    // Normalize `"developer"` -> `"system"` and reorder consecutive tool responses.
    let mut normalized: Vec<ChatMessage> = Vec::with_capacity(messages.len());
    for msg in messages {
        let mut copy = msg.clone();
        if copy.role == "developer" {
            copy.role = "system".to_owned();
        }
        normalized.push(copy);
    }
    let effective = reorder_qwen4_tool_results(&normalized);
    let last_user_idx = effective
        .iter()
        .enumerate()
        .rev()
        .find(|(_, m)| m.role == "user")
        .map(|(i, _)| i);

    let mut segs: Vec<EncodeSegment> = Vec::with_capacity(effective.len() * 6 + 8);

    // Turn 0: Synthetic system frame with reasoning effort + optional active `# Tools`.
    segs.push(EncodeSegment::special("<|im_start|>system\n"));
    segs.push(EncodeSegment::data(format!(
        "Reasoning effort is set to {effort}."
    )));
    let tool_segs = render_qwen4_tools_segments(tools_slice, &resolved_choice);
    segs.extend(tool_segs);
    segs.push(EncodeSegment::special("<|im_end|>\n"));

    for (idx, msg) in effective.iter().enumerate() {
        let pieces = msg.resolved_pieces(mm_cfg)?;
        match msg.role.as_str() {
            "system" => {
                segs.push(EncodeSegment::special("<|im_start|>system\n"));
                push_qwen4_pieces(&mut segs, pieces, false);
                segs.push(EncodeSegment::special("<|im_end|>\n"));
            }
            "user" => {
                segs.push(EncodeSegment::special("<|im_start|>user\n"));
                push_qwen4_pieces(&mut segs, pieces, false);
                segs.push(EncodeSegment::special("<|im_end|>\n"));
            }
            "assistant" => {
                segs.push(EncodeSegment::special("<|im_start|>assistant\n"));
                let keep_hist_reasoning =
                    preserve_thinking || last_user_idx.is_none_or(|lu| idx > lu);
                let raw_reasoning = if keep_hist_reasoning {
                    msg.resolved_reasoning()?.unwrap_or_default()
                } else {
                    String::new()
                };
                let trimmed_reasoning = raw_reasoning.trim();
                segs.push(EncodeSegment::special("<think>"));
                if !trimmed_reasoning.is_empty() {
                    segs.push(EncodeSegment::data(trimmed_reasoning.to_owned()));
                }
                segs.push(EncodeSegment::special("</think>"));

                push_qwen4_pieces(&mut segs, pieces, true);
                if let Some(raw_calls) = &msg.tool_calls {
                    segs.extend(render_qwen4_assistant_tool_calls(raw_calls)?);
                }
                let is_last = idx + 1 == effective.len();
                if !(is_last && msg.wo_eos) {
                    segs.push(EncodeSegment::special("<|im_end|>\n"));
                }
            }
            "tool" => {
                segs.push(EncodeSegment::special("<|im_start|>tool\n"));
                push_qwen4_pieces(&mut segs, pieces, false);
                segs.push(EncodeSegment::special("\n<|im_end|>\n"));
            }
            other => {
                return Err(TokenizerError::Invalid(format!("unknown role `{other}`")));
            }
        }
    }

    let needs_generation_prompt = effective
        .last()
        .is_some_and(|last| !(last.role == "assistant" && last.wo_eos));
    if needs_generation_prompt {
        segs.push(EncodeSegment::special("<|im_start|>assistant\n"));
        segs.push(EncodeSegment::special("<think>"));
        if effort == "off" {
            segs.push(EncodeSegment::special("</think>"));
        }
    }
    Ok(segs)
}

/// Normalize HY-V4-Flash `enable_thinking` + `reasoning_effort` into `"high" | "no_think"`,
/// matching `chat_template.jinja` while accepting standard OpenAI aliases (`"off"`, `"none"`, `"low"`, `"medium"`).
pub fn normalize_hy4_thinking(
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
    fallback_mode: ThinkingMode,
) -> Result<&'static str> {
    let parsed_effort = match reasoning_effort {
        None => None,
        Some(raw) => {
            let lower = raw.trim().to_ascii_lowercase();
            let mapped = match lower.as_str() {
                "no_think" | "off" | "none" => "no_think",
                "high" | "medium" | "low" | "minimal" | "xhigh" | "max" => "high",
                _ => {
                    return Err(TokenizerError::Invalid(format!(
                        "invalid HY-V4-Flash reasoning_effort `{raw}`: expected no_think/high (or off/none/low/medium/max)"
                    )));
                }
            };
            Some(mapped)
        }
    };

    match (enable_thinking, parsed_effort) {
        (Some(false), Some("high")) => Err(TokenizerError::Invalid(
            "conflicting thinking settings for HY-V4-Flash: enable_thinking=false with reasoning_effort='high'"
                .to_owned(),
        )),
        (Some(true), Some("no_think")) => Err(TokenizerError::Invalid(
            "conflicting thinking settings for HY-V4-Flash: enable_thinking=true with reasoning_effort='no_think'"
                .to_owned(),
        )),
        (Some(false), _) => Ok("no_think"),
        (Some(true), _) => Ok("high"),
        (None, Some(eff)) => Ok(eff),
        (None, None) => {
            if fallback_mode == ThinkingMode::Chat {
                Ok("no_think")
            } else {
                Ok("high")
            }
        }
    }
}

fn render_hy4_tool_json(tool: &ToolDefinition) -> String {
    let mut parts = Vec::new();
    parts.push(format!(
        "\"name\": {}",
        serde_json::to_string(&tool.function.name).unwrap_or_else(|_| "\"\"".to_owned())
    ));
    if let Some(desc) = &tool.function.description {
        parts.push(format!(
            "\"description\": {}",
            serde_json::to_string(desc).unwrap_or_else(|_| "\"\"".to_owned())
        ));
    }
    if let Some(params) = &tool.function.parameters {
        parts.push(format!(
            "\"parameters\": {}",
            serde_json::to_string(params).unwrap_or_else(|_| "{}".to_owned())
        ));
    }
    format!("{{{}}}", parts.join(", "))
}

pub(super) fn render_hy4_tools_prompt(
    tools: &[ToolDefinition],
    choice: &ResolvedToolChoice,
) -> String {
    let active: Vec<&ToolDefinition> = match choice {
        ResolvedToolChoice::None => return String::new(),
        ResolvedToolChoice::Function(target) => tools
            .iter()
            .filter(|t| t.function.name == *target)
            .collect(),
        ResolvedToolChoice::Auto | ResolvedToolChoice::Required => tools.iter().collect(),
    };
    if active.is_empty() {
        return String::new();
    }
    let mut out = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for (idx, tool) in active.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        out.push_str(&render_hy4_tool_json(tool));
    }
    out.push_str("\n</tools>\n\nFor function call returns, you should first print ");
    out.push_str(HY_TOOLCALLS_BEGIN_TOKEN);
    out.push_str("\nFor each function call, you should return object like:\n");
    out.push_str(HY_TOOLCALL_BEGIN_TOKEN);
    out.push_str("{function-name}");
    out.push_str(HY_ARGKEY_BEGIN_TOKEN);
    out.push_str("{arg-key-1}");
    out.push_str(HY_ARGKEY_END_TOKEN);
    out.push_str(HY_ARGVALUE_BEGIN_TOKEN);
    out.push_str("{arg-value-1}");
    out.push_str(HY_ARGVALUE_END_TOKEN);
    out.push_str(HY_ARGKEY_BEGIN_TOKEN);
    out.push_str("{arg-key-2}");
    out.push_str(HY_ARGKEY_END_TOKEN);
    out.push_str(HY_ARGVALUE_BEGIN_TOKEN);
    out.push_str("{arg-value-2}");
    out.push_str(HY_ARGVALUE_END_TOKEN);
    out.push_str("...");
    out.push_str(HY_TOOLCALL_END_TOKEN);
    out.push_str("\nAt the end of function call returns, you should print ");
    out.push_str(HY_TOOLCALLS_END_TOKEN);
    out
}

pub(super) fn render_hy4_assistant_tool_calls(
    raw_calls: &serde_json::Value,
) -> Result<(String, Vec<String>)> {
    let Some(arr) = raw_calls.as_array() else {
        return Err(TokenizerError::Invalid(
            "assistant `tool_calls` must be a JSON array".to_owned(),
        ));
    };
    if arr.is_empty() {
        return Ok((String::new(), Vec::new()));
    }
    let mut ids = Vec::with_capacity(arr.len());
    let mut ids_complete = true;
    let mut out = String::from(HY_TOOLCALLS_BEGIN_TOKEN);
    for item in arr {
        let id_opt = item
            .get("id")
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                item.get("tool_call_id")
                    .and_then(serde_json::Value::as_str)
                    .filter(|s| !s.is_empty())
            });
        if let Some(id_val) = id_opt {
            ids.push(id_val.to_owned());
        } else {
            ids_complete = false;
        }
        let func = item.get("function").unwrap_or(item);
        let name = func
            .get("name")
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                TokenizerError::Invalid("tool_call missing non-empty function `name`".to_owned())
            })?;
        let args_val = func.get("arguments").ok_or_else(|| {
            TokenizerError::Invalid("tool_call missing function `arguments`".to_owned())
        })?;
        let args_obj = match args_val {
            serde_json::Value::Object(map) => map.clone(),
            serde_json::Value::String(raw_str) => {
                if raw_str.trim().is_empty() {
                    serde_json::Map::new()
                } else {
                    serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(raw_str)
                        .map_err(|err| {
                            TokenizerError::Invalid(format!(
                                "tool_call `arguments` must be valid JSON object: {err}"
                            ))
                        })?
                }
            }
            _ => {
                return Err(TokenizerError::Invalid(
                    "tool_call `arguments` must be a JSON object or JSON string".to_owned(),
                ));
            }
        };
        out.push_str(HY_TOOLCALL_BEGIN_TOKEN);
        out.push_str(name);
        for (k, v) in &args_obj {
            out.push_str(HY_ARGKEY_BEGIN_TOKEN);
            out.push_str(k);
            out.push_str(HY_ARGKEY_END_TOKEN);
            out.push_str(HY_ARGVALUE_BEGIN_TOKEN);
            if let Some(s) = v.as_str() {
                out.push_str(s);
            } else {
                out.push_str(&serde_json::to_string(v).unwrap_or_default());
            }
            out.push_str(HY_ARGVALUE_END_TOKEN);
        }
        out.push_str(HY_TOOLCALL_END_TOKEN);
    }
    out.push_str(HY_TOOLCALLS_END_TOKEN);
    Ok((out, if ids_complete { ids } else { Vec::new() }))
}

pub(super) fn render_hy4_flash(
    messages: &[ChatMessage],
    options: &ChatTemplateOptions,
    resolved_choice: &ResolvedToolChoice,
) -> Result<String> {
    let tools_slice = options.tools.as_deref().unwrap_or(&[]);
    let effort = normalize_hy4_thinking(
        options.enable_thinking,
        options.reasoning_effort.as_deref(),
        options.thinking_mode,
    )?;
    let mut tools_prompt = render_hy4_tools_prompt(tools_slice, resolved_choice);
    note_single_tool(&mut tools_prompt, options.parallel_tool_calls);
    let preserved_thinking = options
        .preserve_thinking
        .unwrap_or(!tools_prompt.is_empty());

    enum NormedTurn<'a> {
        Single(&'a ChatMessage),
        ToolCluster(Vec<&'a ChatMessage>),
    }

    let mut normed: Vec<NormedTurn<'_>> = Vec::with_capacity(messages.len());
    let mut idx = 0usize;
    while idx < messages.len() {
        if messages[idx].role == "tool" {
            let mut cluster = Vec::new();
            while idx < messages.len() && messages[idx].role == "tool" {
                cluster.push(&messages[idx]);
                idx += 1;
            }
            normed.push(NormedTurn::ToolCluster(cluster));
        } else {
            normed.push(NormedTurn::Single(&messages[idx]));
            idx += 1;
        }
    }

    let has_leading_system = matches!(
        normed.first(),
        Some(NormedTurn::Single(msg)) if msg.role == "system"
    );
    let last_user_index: Option<usize> = normed
        .iter()
        .enumerate()
        .rev()
        .find(|(_, turn)| matches!(turn, NormedTurn::Single(msg) if msg.role == "user"))
        .map(|(i, _)| i);

    let mut out = String::new();
    if !has_leading_system {
        out.push_str(HY_START_TOKEN);
        out.push_str("system");
        out.push_str(HY_MIDDLE_TOKEN);
        if !tools_prompt.is_empty() {
            out.push_str(&tools_prompt);
        }
        out.push_str(HY_REASONING_MODE_TOKEN);
        out.push_str("reasoning_effort:");
        out.push_str(effort);
        out.push_str(HY_END_TOKEN);
    }

    let mut last_is_assistant = false;
    let mut prev_tool_call_ids: Vec<String> = Vec::new();
    let total_turns = normed.len();

    for (turn_idx, turn) in normed.into_iter().enumerate() {
        let is_last = turn_idx + 1 == total_turns;
        match turn {
            NormedTurn::Single(msg) => {
                let content = msg.resolved_content()?;
                match msg.role.as_str() {
                    "system" => {
                        out.push_str(HY_START_TOKEN);
                        out.push_str("system");
                        out.push_str(HY_MIDDLE_TOKEN);
                        if turn_idx == 0 {
                            if !tools_prompt.is_empty() {
                                out.push_str(&tools_prompt);
                                if !content.is_empty() {
                                    out.push_str("\n\n");
                                }
                            }
                            out.push_str(&content);
                            out.push_str(HY_REASONING_MODE_TOKEN);
                            out.push_str("reasoning_effort:");
                            out.push_str(effort);
                        } else {
                            out.push_str(&content);
                        }
                        out.push_str(HY_END_TOKEN);
                        prev_tool_call_ids.clear();
                    }
                    "user" => {
                        out.push_str(HY_START_TOKEN);
                        out.push_str("user");
                        out.push_str(HY_MIDDLE_TOKEN);
                        out.push_str(&content);
                        out.push_str(HY_END_TOKEN);
                        prev_tool_call_ids.clear();
                    }
                    "assistant" => {
                        let reasoning_text = if let Some(r) = &msg.reasoning {
                            let resolved = r.resolve_text()?;
                            if !resolved.is_empty() {
                                resolved
                            } else {
                                msg.reasoning_content.clone().unwrap_or_default()
                            }
                        } else {
                            msg.reasoning_content.clone().unwrap_or_default()
                        };
                        let after_last_user = last_user_index.is_none_or(|lu| turn_idx > lu);
                        let keep_reasoning = effort != "no_think"
                            && (preserved_thinking || after_last_user)
                            && !reasoning_text.is_empty();

                        out.push_str(HY_START_TOKEN);
                        out.push_str("assistant");
                        out.push_str(HY_MIDDLE_TOKEN);
                        out.push_str(HY_THINK_BEGIN_TOKEN);
                        if keep_reasoning {
                            out.push_str(&reasoning_text);
                        }
                        out.push_str(HY_THINK_END_TOKEN);
                        out.push_str(&content);

                        if let Some(raw_calls) = &msg.tool_calls {
                            let (rendered_calls, call_ids) =
                                render_hy4_assistant_tool_calls(raw_calls)?;
                            if !rendered_calls.is_empty() {
                                out.push_str(&rendered_calls);
                                prev_tool_call_ids = call_ids;
                            } else {
                                prev_tool_call_ids.clear();
                            }
                        } else {
                            prev_tool_call_ids.clear();
                        }

                        if !(is_last && msg.wo_eos) {
                            out.push_str(HY_END_TOKEN);
                        }
                        if is_last {
                            last_is_assistant = true;
                        }
                    }
                    other => {
                        return Err(TokenizerError::Invalid(format!("unknown role `{other}`")));
                    }
                }
            }
            NormedTurn::ToolCluster(cluster) => {
                out.push_str(HY_START_TOKEN);
                out.push_str("tool");
                out.push_str(HY_MIDDLE_TOKEN);
                let mut ordered: Vec<&ChatMessage> = Vec::with_capacity(cluster.len());
                let mut matched =
                    !prev_tool_call_ids.is_empty() && prev_tool_call_ids.len() == cluster.len();
                if matched {
                    for target_id in &prev_tool_call_ids {
                        let hits: Vec<&ChatMessage> = cluster
                            .iter()
                            .copied()
                            .filter(|m| m.tool_call_id.as_deref() == Some(target_id.as_str()))
                            .collect();
                        if hits.len() == 1 {
                            ordered.push(hits[0]);
                        } else {
                            matched = false;
                            break;
                        }
                    }
                }
                let effective_cluster = if matched { ordered } else { cluster };
                for tool_msg in effective_cluster {
                    out.push_str(HY_TOOLRESPONSE_BEGIN_TOKEN);
                    out.push_str(&tool_msg.resolved_content()?);
                    out.push_str(HY_TOOLRESPONSE_END_TOKEN);
                }
                out.push_str(HY_END_TOKEN);
                prev_tool_call_ids.clear();
            }
        }
    }

    if !last_is_assistant {
        out.push_str(HY_START_TOKEN);
        out.push_str("assistant");
        out.push_str(HY_MIDDLE_TOKEN);
        out.push_str(HY_THINK_BEGIN_TOKEN);
        if effort == "no_think" {
            out.push_str(HY_THINK_END_TOKEN);
        }
    }
    Ok(out)
}

fn push_deepseek_plain_pieces(
    segs: &mut Vec<EncodeSegment>,
    pieces: &[ContentPiece],
    preserve_assistant_grounding: bool,
) -> Result<()> {
    for (idx, piece) in pieces.iter().enumerate() {
        if idx > 0 {
            segs.push(EncodeSegment::data("\n\n"));
        }
        match piece {
            ContentPiece::Text(t) => {
                if preserve_assistant_grounding {
                    push_deepseek_assistant_text(segs, t);
                } else {
                    segs.push(EncodeSegment::data(t));
                }
            }
            ContentPiece::Image { url } => {
                segs.push(EncodeSegment::media_image(url, DEEPSEEK_IMAGE_TOKEN));
            }
            ContentPiece::Video { .. } => {
                return Err(TokenizerError::Unsupported(
                    "multimodal content part type `video_url` is not supported for DeepSeek-V4.1"
                        .to_owned(),
                ));
            }
        }
    }
    Ok(())
}

/// Build token-space `EncodeSegment`s for `ChatTemplateFormat::DeepSeekV41` (`1214` official parity)
/// with optional multimodal support and literal/control-token boundary isolation.
pub fn render_deepseek_segments_with_mm(
    messages: &[ChatMessage],
    options: &ChatTemplateOptions,
    mm_cfg: Option<&MultimodalConfig>,
) -> Result<Vec<EncodeSegment>> {
    if messages.is_empty() {
        return Err(TokenizerError::Invalid(
            "messages must contain at least one entry".to_owned(),
        ));
    }
    let turns = preprocess_deepseek_turns(messages, mm_cfg)?;
    if turns.is_empty() {
        return Err(TokenizerError::Invalid(
            "no messages left to render".to_owned(),
        ));
    }
    let resolved_choice =
        validate_tools_and_choice(options.tools.as_deref(), options.tool_choice.as_ref())?;
    let tools_slice = options.tools.as_deref().unwrap_or(&[]);
    let has_tools = !tools_slice.is_empty() && !matches!(resolved_choice, ResolvedToolChoice::None);

    // Keep the tool schema prefix identical across required and auto turns.
    // The mandatory instruction stays in a system segment, outside user data.
    let suffix_required = options.deepseek_tool_suffix
        && matches!(resolved_choice, ResolvedToolChoice::Required)
        && matches!(turns.last(), Some(DeepSeekTurn::User { .. }));
    let schema_choice = if suffix_required {
        &ResolvedToolChoice::Auto
    } else {
        &resolved_choice
    };

    // DeepSeek-V4.1-1214 rule: tools present anywhere disable `drop_thinking` unless
    // `preserve_thinking` was explicitly set by the caller.
    let effective_drop = match options.preserve_thinking {
        Some(preserve) => !preserve,
        None => options.drop_thinking && !has_tools,
    };
    let keep_thinking = !effective_drop;
    let last_user_index = find_last_deepseek_user_turn(&turns);
    let thinking = options.thinking_mode == ThinkingMode::Thinking;

    let mut segs: Vec<EncodeSegment> = Vec::with_capacity(turns.len() * 6 + 4);
    if options.add_bos {
        segs.push(EncodeSegment::special(BOS_TOKEN));
    }

    for (index, turn) in turns.iter().enumerate() {
        let effort_prompt = render_reasoning_effort(
            index,
            options.thinking_mode,
            options.reasoning_effort.as_deref(),
        )?;
        let inject_tools = index == 0 && has_tools;
        if index == 0
            && (!effort_prompt.is_empty()
                || inject_tools
                || matches!(turn, DeepSeekTurn::System { .. }))
        {
            segs.push(EncodeSegment::special(SYSTEM_TOKEN));
        }
        if !effort_prompt.is_empty() {
            segs.push(EncodeSegment::data(effort_prompt));
        }

        match turn {
            DeepSeekTurn::System { pieces } => {
                if index > 0 {
                    segs.push(EncodeSegment::special(SYSTEM_TOKEN));
                }
                push_deepseek_plain_pieces(&mut segs, pieces, false)?;
                if inject_tools {
                    if !pieces.is_empty() {
                        segs.push(EncodeSegment::data("\n\n"));
                    }
                    push_deepseek_tools_prompt_segments(
                        &mut segs,
                        tools_slice,
                        schema_choice,
                        options.parallel_tool_calls,
                    )?;
                }
            }
            DeepSeekTurn::User { blocks } => {
                if inject_tools {
                    push_deepseek_tools_prompt_segments(
                        &mut segs,
                        tools_slice,
                        schema_choice,
                        options.parallel_tool_calls,
                    )?;
                }
                segs.push(EncodeSegment::special(USER_TOKEN));
                for (b_idx, block) in blocks.iter().enumerate() {
                    if b_idx > 0 {
                        segs.push(EncodeSegment::data("\n\n"));
                    }
                    match block {
                        DeepSeekUserBlock::Piece(piece) => {
                            push_deepseek_plain_pieces(
                                &mut segs,
                                std::slice::from_ref(piece),
                                false,
                            )?;
                        }
                        DeepSeekUserBlock::ToolResult { pieces, .. } => {
                            segs.push(EncodeSegment::data(DEEPSEEK_TOOL_RESULT_START));
                            push_deepseek_plain_pieces(&mut segs, pieces, false)?;
                            segs.push(EncodeSegment::data(DEEPSEEK_TOOL_RESULT_END));
                        }
                    }
                }
            }
            DeepSeekTurn::LatestReminder { pieces } => {
                if inject_tools {
                    push_deepseek_tools_prompt_segments(
                        &mut segs,
                        tools_slice,
                        schema_choice,
                        options.parallel_tool_calls,
                    )?;
                }
                segs.push(EncodeSegment::special(LATEST_REMINDER_TOKEN));
                push_deepseek_plain_pieces(&mut segs, pieces, false)?;
            }
            DeepSeekTurn::Assistant {
                pieces,
                reasoning,
                tool_calls,
                wo_eos,
            } => {
                if inject_tools {
                    push_deepseek_tools_prompt_segments(
                        &mut segs,
                        tools_slice,
                        schema_choice,
                        options.parallel_tool_calls,
                    )?;
                }
                if thinking && (keep_thinking || last_user_index.is_none_or(|last| index > last)) {
                    if let Some(rc) = reasoning.as_deref()
                        && !rc.is_empty()
                    {
                        push_deepseek_assistant_text(&mut segs, rc);
                    }
                    segs.push(EncodeSegment::special(THINK_END_TOKEN));
                }
                push_deepseek_plain_pieces(&mut segs, pieces, true)?;
                if let Some(raw_calls) = tool_calls {
                    push_deepseek_tool_calls_segments(&mut segs, raw_calls, true)?;
                }
                if !wo_eos {
                    segs.push(EncodeSegment::special(EOS_TOKEN));
                }
            }
        }

        if index + 1 < turns.len() && !turns[index + 1].is_assistant_or_reminder() {
            continue;
        }
        if matches!(turn, DeepSeekTurn::User { .. })
            || (matches!(turn, DeepSeekTurn::System { .. }) && index > 0)
        {
            if suffix_required && index + 1 == turns.len() {
                segs.push(EncodeSegment::special(SYSTEM_TOKEN));
                segs.push(EncodeSegment::data(
                    crate::tools::DEEPSEEK_REQUIRED_DIRECTIVE,
                ));
            }
            segs.push(EncodeSegment::special(ASSISTANT_TOKEN));
            if thinking && (keep_thinking || last_user_index.is_none_or(|last| index >= last)) {
                segs.push(EncodeSegment::special(THINK_START_TOKEN));
            } else {
                segs.push(EncodeSegment::special(THINK_END_TOKEN));
            }
        }
    }
    Ok(segs)
}
