// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! Chat prompt rendering for DeepSeek-V4.1 (`encoding/encoding.py::encode_messages`),
//! Qwen4 (`encoding_qwen4.py`), HY-V4-Flash, and generic ChatML (`Qwen3.5-35B-A3B` / `Qwen2.5`),
//! including multimodal (`image_url` / `video_url`) content part extraction gated on model vision
//! capabilities.

use serde::{Deserialize, Serialize};

use crate::multimodal::{
    DEEPSEEK_IMAGE_TOKEN, MultimodalConfig, QWEN_IMAGE_PAD_TOKEN, QWEN_VIDEO_PAD_TOKEN,
    QWEN_VISION_END_TOKEN, QWEN_VISION_START_TOKEN,
};

use crate::qwen4_tools::{
    render_qwen4_assistant_tool_calls, render_qwen4_tools_segments, reorder_qwen4_tool_results,
};
use crate::tools::{
    DEEPSEEK_TOOL_RESULT_END, DEEPSEEK_TOOL_RESULT_START, ResolvedToolChoice, ToolChoice,
    ToolDefinition, push_deepseek_assistant_text, push_deepseek_tool_calls_segments,
    push_deepseek_tools_prompt_segments, render_chatml_tool_calls, render_chatml_tools_prompt,
    validate_tools_and_choice,
};
use crate::{
    ASSISTANT_TOKEN, BOS_TOKEN, EOS_TOKEN, HY_ARGKEY_BEGIN_TOKEN, HY_ARGKEY_END_TOKEN,
    HY_ARGVALUE_BEGIN_TOKEN, HY_ARGVALUE_END_TOKEN, HY_END_TOKEN, HY_MIDDLE_TOKEN,
    HY_REASONING_MODE_TOKEN, HY_START_TOKEN, HY_THINK_BEGIN_TOKEN, HY_THINK_END_TOKEN,
    HY_TOOLCALL_BEGIN_TOKEN, HY_TOOLCALL_END_TOKEN, HY_TOOLCALLS_BEGIN_TOKEN,
    HY_TOOLCALLS_END_TOKEN, HY_TOOLRESPONSE_BEGIN_TOKEN, HY_TOOLRESPONSE_END_TOKEN,
    LATEST_REMINDER_TOKEN, Result, SYSTEM_TOKEN, THINK_END_TOKEN, THINK_START_TOKEN,
    TokenizerError, USER_TOKEN,
};

/// Prompt template dialect.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatTemplateFormat {
    #[default]
    DeepSeekV41,
    ChatMl,
    Qwen4,
    HyV4Flash,
}

/// Segment inside a token-space prompt (`allow_special=true` for protocol control scaffolding,
/// `allow_special=false` for user/assistant/tool text so literal `<think>` or `<|im_end|>`
/// never becomes a special token, plus explicit multimodal image/video segments).
#[derive(Debug, Clone, PartialEq)]
pub enum EncodeSegmentKind {
    Text {
        text: String,
        allow_special: bool,
    },
    Image {
        url: String,
    },
    Video {
        frame_urls: Vec<String>,
        fps: Option<f64>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct EncodeSegment {
    pub text: String,
    pub allow_special: bool,
    pub kind: EncodeSegmentKind,
}

impl EncodeSegment {
    pub fn special(text: impl Into<String>) -> Self {
        let s = text.into();
        Self {
            kind: EncodeSegmentKind::Text {
                text: s.clone(),
                allow_special: true,
            },
            text: s,
            allow_special: true,
        }
    }

    pub fn data(text: impl Into<String>) -> Self {
        let s = text.into();
        Self {
            kind: EncodeSegmentKind::Text {
                text: s.clone(),
                allow_special: false,
            },
            text: s,
            allow_special: false,
        }
    }

    pub fn media_image(url: impl Into<String>, placeholder: &str) -> Self {
        Self {
            text: placeholder.to_owned(),
            allow_special: true,
            kind: EncodeSegmentKind::Image { url: url.into() },
        }
    }

    pub fn media_video(frame_urls: Vec<String>, fps: Option<f64>, placeholder: &str) -> Self {
        Self {
            text: placeholder.to_owned(),
            allow_special: true,
            kind: EncodeSegmentKind::Video { frame_urls, fps },
        }
    }
}

/// Extracted OpenAI message content piece (text, image URL, or video frame URLs).
#[derive(Debug, Clone, PartialEq)]
pub enum ContentPiece {
    Text(String),
    Image {
        url: String,
    },
    Video {
        frame_urls: Vec<String>,
        fps: Option<f64>,
    },
}

/// OpenAI `image_url` value (`{"url": "...", "detail": "..."}` or shorthand string).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MediaUrlField {
    Url(String),
    Object {
        url: String,
        #[serde(default)]
        detail: Option<String>,
    },
}

impl MediaUrlField {
    pub fn url(&self) -> &str {
        match self {
            Self::Url(s) => s.as_str(),
            Self::Object { url, .. } => url.as_str(),
        }
    }
}

/// OpenAI / Qwen-VL `video_url` / `video` value (single URL, frame URL list, or `{url|urls, fps}`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum VideoUrlField {
    Single(String),
    Frames(Vec<String>),
    Object {
        #[serde(default)]
        url: Option<String>,
        #[serde(default)]
        urls: Option<Vec<String>>,
        #[serde(default)]
        fps: Option<f64>,
    },
}

impl VideoUrlField {
    pub fn into_frames_and_fps(self) -> Result<(Vec<String>, Option<f64>)> {
        match self {
            Self::Single(url) => Ok((vec![url], None)),
            Self::Frames(urls) => {
                if urls.is_empty() {
                    return Err(TokenizerError::Invalid(
                        "video frame URL list must not be empty".to_owned(),
                    ));
                }
                Ok((urls, None))
            }
            Self::Object { url, urls, fps } => {
                if let Some(list) = urls {
                    if list.is_empty() {
                        return Err(TokenizerError::Invalid(
                            "video_url `urls` list must not be empty".to_owned(),
                        ));
                    }
                    Ok((list, fps))
                } else if let Some(single) = url {
                    Ok((vec![single], fps))
                } else {
                    Err(TokenizerError::Invalid(
                        "video content part is missing `url` or `urls`".to_owned(),
                    ))
                }
            }
        }
    }
}

/// Thinking mode (`chat` renders a closed `</think>` on DeepSeek-V4.1, `thinking` opens `<think>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingMode {
    Chat,
    Thinking,
}

/// Content part inside an OpenAI array-valued `content` field.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContentPart {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub image_url: Option<MediaUrlField>,
    #[serde(default)]
    pub image: Option<MediaUrlField>,
    #[serde(default)]
    pub video_url: Option<VideoUrlField>,
    #[serde(default)]
    pub video: Option<VideoUrlField>,
    #[serde(default)]
    pub fps: Option<f64>,
}

/// OpenAI message `content` (`string` or `[{type: "text"|"image_url"|"video_url", ...}]`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
    UnsupportedValue(serde_json::Value),
}

impl MessageContent {
    pub fn resolve_text(&self) -> Result<String> {
        let pieces = self.resolve_pieces(None)?;
        let mut joined = String::new();
        for piece in pieces {
            if let ContentPiece::Text(t) = piece {
                joined.push_str(&t);
            }
        }
        Ok(joined)
    }

    pub fn resolve_pieces(&self, mm_cfg: Option<&MultimodalConfig>) -> Result<Vec<ContentPiece>> {
        match self {
            Self::Text(text) => Ok(if text.is_empty() {
                Vec::new()
            } else {
                vec![ContentPiece::Text(text.clone())]
            }),
            Self::Parts(parts) => {
                let mut pieces = Vec::with_capacity(parts.len());
                for part in parts {
                    match part.kind.as_str() {
                        "text" => {
                            let Some(text) = &part.text else {
                                return Err(TokenizerError::Invalid(
                                    "content part of type `text` is missing `text` field"
                                        .to_owned(),
                                ));
                            };
                            if !text.is_empty() {
                                pieces.push(ContentPiece::Text(text.clone()));
                            }
                        }
                        "image_url" | "image" | "input_image" => {
                            let Some(cfg) = mm_cfg.filter(|c| c.supports_images()) else {
                                return Err(TokenizerError::Unsupported(format!(
                                    "multimodal content part type `{}` is not supported",
                                    part.kind
                                )));
                            };
                            let _ = cfg;
                            let field = part
                                .image_url
                                .as_ref()
                                .or(part.image.as_ref())
                                .ok_or_else(|| {
                                    TokenizerError::Invalid(format!(
                                        "content part of type `{}` is missing `image_url` field",
                                        part.kind
                                    ))
                                })?;
                            pieces.push(ContentPiece::Image {
                                url: field.url().to_owned(),
                            });
                        }
                        "video_url" | "video" => {
                            let Some(cfg) = mm_cfg.filter(|c| c.supports_videos()) else {
                                return Err(TokenizerError::Unsupported(format!(
                                    "multimodal content part type `{}` is not supported",
                                    part.kind
                                )));
                            };
                            let _ = cfg;
                            let field = part
                                .video_url
                                .clone()
                                .or_else(|| part.video.clone())
                                .ok_or_else(|| {
                                    TokenizerError::Invalid(format!(
                                        "content part of type `{}` is missing `video_url` field",
                                        part.kind
                                    ))
                                })?;
                            let (frame_urls, field_fps) = field.into_frames_and_fps()?;
                            pieces.push(ContentPiece::Video {
                                frame_urls,
                                fps: part.fps.or(field_fps),
                            });
                        }
                        other => {
                            return Err(TokenizerError::Unsupported(format!(
                                "multimodal content part type `{other}` is not supported"
                            )));
                        }
                    }
                }
                Ok(pieces)
            }
            Self::UnsupportedValue(_) => Err(TokenizerError::Invalid(
                "message `content` must be a string or an array of content parts".to_owned(),
            )),
        }
    }
}

/// One OpenAI chat message (text-only subset).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<MessageContent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<MessageContent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub function_call: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_blocks: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<serde_json::Value>,
    #[serde(default)]
    pub wo_eos: bool,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".to_owned(),
            content: Some(MessageContent::Text(content.into())),
            ..Self::default()
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".to_owned(),
            content: Some(MessageContent::Text(content.into())),
            ..Self::default()
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".to_owned(),
            content: Some(MessageContent::Text(content.into())),
            ..Self::default()
        }
    }

    fn resolved_content(&self) -> Result<String> {
        match &self.content {
            None => Ok(String::new()),
            Some(content) => content.resolve_text(),
        }
    }

    fn resolved_pieces(&self, mm_cfg: Option<&MultimodalConfig>) -> Result<Vec<ContentPiece>> {
        if let Some(blocks) = &self.content_blocks {
            let Some(cfg) = mm_cfg.filter(|c| c.supports_images()) else {
                return Err(TokenizerError::Unsupported(
                    "multimodal content blocks are not supported".to_owned(),
                ));
            };
            let Some(arr) = blocks.as_array() else {
                return Err(TokenizerError::Invalid(
                    "`content_blocks` must be a JSON array".to_owned(),
                ));
            };
            let mut out = Vec::with_capacity(arr.len());
            for (idx, block) in arr.iter().enumerate() {
                let btype = block
                    .get("type")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("");
                if idx > 0 {
                    out.push(ContentPiece::Text("\n\n".to_owned()));
                }
                match btype {
                    "text" => {
                        let txt = block
                            .get("text")
                            .and_then(serde_json::Value::as_str)
                            .unwrap_or("");
                        if !txt.is_empty() {
                            out.push(ContentPiece::Text(txt.to_owned()));
                        }
                    }
                    "image" | "image_url" => {
                        let url = block
                            .get("image_url")
                            .and_then(|v| {
                                v.as_str()
                                    .or_else(|| v.get("url").and_then(serde_json::Value::as_str))
                            })
                            .or_else(|| {
                                block.get("image").and_then(|v| {
                                    v.as_str().or_else(|| {
                                        v.get("url").and_then(serde_json::Value::as_str)
                                    })
                                })
                            })
                            .or_else(|| block.get("url").and_then(serde_json::Value::as_str))
                            .ok_or_else(|| {
                                TokenizerError::Invalid(format!(
                                    "content_blocks entry of type `{btype}` is missing image URL"
                                ))
                            })?;
                        out.push(ContentPiece::Image {
                            url: url.to_owned(),
                        });
                    }
                    "video" | "video_url" => {
                        if !cfg.supports_videos() {
                            return Err(TokenizerError::Unsupported(format!(
                                "multimodal content_blocks type `{btype}` is not supported"
                            )));
                        }
                        let raw_val = block
                            .get("video_url")
                            .or_else(|| block.get("video"))
                            .ok_or_else(|| {
                                TokenizerError::Invalid(format!(
                                    "content_blocks entry of type `{btype}` is missing video URL"
                                ))
                            })?;
                        let field: VideoUrlField = serde_json::from_value(raw_val.clone())
                            .map_err(|err| {
                                TokenizerError::Invalid(format!(
                                    "invalid video_url in content_blocks: {err}"
                                ))
                            })?;
                        let (frame_urls, fps) = field.into_frames_and_fps()?;
                        out.push(ContentPiece::Video { frame_urls, fps });
                    }
                    other => {
                        return Err(TokenizerError::Unsupported(format!(
                            "multimodal content_blocks type `{other}` is not supported"
                        )));
                    }
                }
            }
            return Ok(out);
        }
        match &self.content {
            None => Ok(Vec::new()),
            Some(content) => content.resolve_pieces(mm_cfg),
        }
    }

    fn resolved_reasoning(&self) -> Result<Option<String>> {
        if let Some(rc) = &self.reasoning_content {
            return Ok(Some(rc.clone()));
        }
        if let Some(th) = &self.thinking {
            return Ok(Some(th.clone()));
        }
        if let Some(r) = &self.reasoning {
            return Ok(Some(r.resolve_text()?));
        }
        Ok(None)
    }

    fn validate_supported(&self) -> Result<()> {
        self.validate_supported_with_mm(None)
    }

    fn validate_supported_with_mm(&self, mm_cfg: Option<&MultimodalConfig>) -> Result<()> {
        if self.tools.is_some() {
            return Err(TokenizerError::Unsupported(
                "per-message `tools` is not supported; pass top-level `tools` instead".to_owned(),
            ));
        }
        if self.function_call.is_some() {
            return Err(TokenizerError::Unsupported(
                "legacy `function_call` is not supported; use `tool_calls` instead".to_owned(),
            ));
        }
        if self.tool_calls.is_some() && self.role != "assistant" {
            return Err(TokenizerError::Invalid(
                "`tool_calls` is only valid on `assistant` messages".to_owned(),
            ));
        }
        if self.tool_call_id.is_some() && self.role != "tool" {
            return Err(TokenizerError::Invalid(
                "`tool_call_id` is only valid on `tool` messages".to_owned(),
            ));
        }
        if self.response_format.is_some() {
            return Err(TokenizerError::Unsupported(
                "response_format is not supported by xengine online serving (P0)".to_owned(),
            ));
        }
        if self.task.is_some() {
            return Err(TokenizerError::Unsupported(
                "internal task messages are not supported".to_owned(),
            ));
        }
        if self.audio.is_some() {
            return Err(TokenizerError::Unsupported(
                "multimodal audio inputs are not supported".to_owned(),
            ));
        }
        if self.content_blocks.is_some() && !mm_cfg.is_some_and(MultimodalConfig::supports_images) {
            return Err(TokenizerError::Unsupported(
                "multimodal content blocks are not supported".to_owned(),
            ));
        }
        let _ = self.resolved_pieces(mm_cfg)?;
        let _ = self.resolved_reasoning()?;
        Ok(())
    }
}

/// Rendering options mirroring `encode_messages(...)` parameters plus dialect selection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatTemplateOptions {
    #[serde(default)]
    pub format: ChatTemplateFormat,
    pub thinking_mode: ThinkingMode,
    /// `"low" | "high" | "max"` or a numeric string in `1..=100`.
    pub reasoning_effort: Option<String>,
    pub drop_thinking: bool,
    /// Optional explicit Qwen4 `preserve_thinking` toggle (`true` by default on Qwen4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preserve_thinking: Option<bool>,
    /// Optional explicit `enable_thinking` toggle for conflict checking.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_thinking: Option<bool>,
    pub add_bos: bool,
    /// Optional OpenAI function tool definitions for the request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ToolDefinition>>,
    /// Optional OpenAI `tool_choice` directive.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
    /// Place the DeepSeek required-call instruction in a final system segment.
    #[serde(default)]
    pub deepseek_tool_suffix: bool,
    /// OpenAI `parallel_tool_calls`. `false` asks for a single tool call.
    #[serde(default = "default_parallel_tool_calls")]
    pub parallel_tool_calls: bool,
}

fn default_parallel_tool_calls() -> bool {
    true
}

impl Default for ChatTemplateOptions {
    fn default() -> Self {
        Self {
            format: ChatTemplateFormat::DeepSeekV41,
            thinking_mode: ThinkingMode::Chat,
            reasoning_effort: None,
            drop_thinking: true,
            preserve_thinking: None,
            enable_thinking: None,
            add_bos: true,
            tools: None,
            tool_choice: None,
            deepseek_tool_suffix: false,
            parallel_tool_calls: true,
        }
    }
}

impl ChatTemplateOptions {
    pub fn chat() -> Self {
        Self::default()
    }

    pub fn for_format(format: ChatTemplateFormat) -> Self {
        let thinking_mode = if matches!(
            format,
            ChatTemplateFormat::Qwen4 | ChatTemplateFormat::HyV4Flash
        ) {
            ThinkingMode::Thinking
        } else {
            ThinkingMode::Chat
        };
        Self {
            format,
            thinking_mode,
            ..Self::default()
        }
    }

    pub fn thinking(effort: Option<&str>) -> Self {
        Self {
            thinking_mode: ThinkingMode::Thinking,
            reasoning_effort: effort.map(str::to_owned),
            ..Self::default()
        }
    }
}

mod reasoning;
mod renderers;
pub use reasoning::{
    ReasoningPiece, ReasoningSplitter, split_reasoning_content, split_reasoning_content_for_format,
};
use renderers::*;
pub use renderers::{
    normalize_hy4_thinking, normalize_qwen4_thinking, render_deepseek_segments_with_mm,
    render_qwen4_segments, render_qwen4_segments_with_mm,
};

/// Render a prompt string from OpenAI-style messages according to `options.format`.
pub fn render_chat(messages: &[ChatMessage], options: &ChatTemplateOptions) -> Result<String> {
    if messages.is_empty() {
        return Err(TokenizerError::Invalid(
            "messages must contain at least one entry".to_owned(),
        ));
    }

    if options.format == ChatTemplateFormat::DeepSeekV41 {
        let segs = render_deepseek_segments_with_mm(messages, options, None)?;
        let mut out = String::new();
        for seg in segs {
            out.push_str(&seg.text);
        }
        return Ok(out);
    }

    for message in messages {
        message.validate_supported()?;
    }
    let resolved_choice =
        validate_tools_and_choice(options.tools.as_deref(), options.tool_choice.as_ref())?;
    let tools_slice = options.tools.as_deref().unwrap_or(&[]);

    if options.format == ChatTemplateFormat::Qwen4 {
        let segs = render_qwen4_segments(messages, options)?;
        let mut out = String::new();
        for seg in segs {
            out.push_str(&seg.text);
        }
        return Ok(out);
    }

    if options.format == ChatTemplateFormat::HyV4Flash {
        return render_hy4_flash(messages, options, &resolved_choice);
    }

    let mut tools_prompt = if matches!(resolved_choice, ResolvedToolChoice::None) {
        String::new()
    } else {
        render_chatml_tools_prompt(tools_slice, &resolved_choice)
    };
    note_single_tool(&mut tools_prompt, options.parallel_tool_calls);
    render_chatml(messages, options, &tools_prompt)
}

#[cfg(test)]
mod tests;
