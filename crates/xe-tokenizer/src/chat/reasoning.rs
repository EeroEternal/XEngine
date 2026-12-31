use super::*;

/// Split a thinking-mode completion according to `format` (`Qwen4` & `HyV4Flash` preserve exact whitespace).
pub fn split_reasoning_content_for_format(
    format: ChatTemplateFormat,
    text: &str,
    thinking: bool,
) -> (Option<String>, String) {
    if !matches!(
        format,
        ChatTemplateFormat::Qwen4 | ChatTemplateFormat::HyV4Flash
    ) {
        return split_reasoning_content(text, thinking);
    }
    if !thinking {
        return (None, text.to_owned());
    }
    let (open_tag, close_tag) = if format == ChatTemplateFormat::HyV4Flash {
        (HY_THINK_BEGIN_TOKEN, HY_THINK_END_TOKEN)
    } else {
        (THINK_START_TOKEN, THINK_END_TOKEN)
    };
    let body = text.strip_prefix(open_tag).unwrap_or(text);
    if let Some(end) = body.find(close_tag) {
        let reasoning = body[..end].to_owned();
        let content = body[end + close_tag.len()..].to_owned();
        (Some(reasoning), content)
    } else {
        (Some(body.to_owned()), String::new())
    }
}

/// Split a thinking-mode completion on `</think>`.
///
/// The opening `<think>` is part of the prompt, so the generation is
/// `{reasoning}</think>{answer}`. Chat mode returns the text unchanged.
/// A thinking-mode generation truncated before `</think>` (e.g. `max_tokens` hit)
/// keeps the partial chain-of-thought in `reasoning_content` with empty `content`.
pub fn split_reasoning_content(text: &str, thinking: bool) -> (Option<String>, String) {
    if !thinking {
        return (None, text.to_owned());
    }
    let Some(end) = text.find(THINK_END_TOKEN) else {
        let mut reasoning = text.to_owned();
        strip_leading_think(&mut reasoning);
        let reasoning = reasoning.trim().to_owned();
        return if reasoning.is_empty() {
            (None, String::new())
        } else {
            (Some(reasoning), String::new())
        };
    };
    let mut reasoning = text[..end].to_owned();
    strip_leading_think(&mut reasoning);
    let reasoning = reasoning.trim().to_owned();
    let mut content = text[end + THINK_END_TOKEN.len()..].to_owned();
    if let Some(stripped) = content.strip_prefix('\n') {
        content = stripped.to_owned();
    }
    (Some(reasoning), content)
}

/// One piece of a thinking-mode stream.
///
/// Reasoning text is streamed incrementally as soon as bytes cannot be part of a
/// split `</think>` closing tag (at most 7 bytes held back at the tail).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReasoningPiece {
    Reasoning(String),
    Content(String),
}

/// Longest trailing suffix length of `text` that is a non-empty prefix of `needle`.
fn pending_tag_suffix_len(text: &str, needle: &str) -> usize {
    let max_len = text.len().min(needle.len().saturating_sub(1));
    for len in (1..=max_len).rev() {
        let start = text.len() - len;
        if text.is_char_boundary(start) && needle.starts_with(&text[start..]) {
            return len;
        }
    }
    0
}

#[derive(Debug)]
pub struct ReasoningSplitter {
    format: ChatTemplateFormat,
    enabled: bool,
    pending: String,
    closed: bool,
    emitted_reasoning: bool,
    at_output_start: bool,
    strip_leading_content_nl: bool,
}

impl ReasoningSplitter {
    pub fn new(enabled: bool) -> Self {
        Self::for_format(ChatTemplateFormat::DeepSeekV41, enabled)
    }

    pub fn for_format(format: ChatTemplateFormat, enabled: bool) -> Self {
        Self {
            format,
            enabled,
            pending: String::new(),
            closed: !enabled,
            emitted_reasoning: false,
            at_output_start: true,
            strip_leading_content_nl: false,
        }
    }

    /// Returns `true` while the splitter is still inside the thinking segment (before `</think>`).
    pub fn is_in_reasoning(&self) -> bool {
        self.enabled && !self.closed
    }

    pub fn push(&mut self, chunk: &str) -> Vec<ReasoningPiece> {
        if chunk.is_empty() {
            return Vec::new();
        }
        if !self.enabled {
            return vec![ReasoningPiece::Content(chunk.to_owned())];
        }
        if matches!(
            self.format,
            ChatTemplateFormat::Qwen4 | ChatTemplateFormat::HyV4Flash
        ) {
            return self.push_exact_tags(chunk);
        }
        if self.closed {
            let mut text = chunk.to_owned();
            if self.strip_leading_content_nl {
                self.strip_leading_content_nl = false;
                if let Some(stripped) = text.strip_prefix('\n') {
                    text = stripped.to_owned();
                }
            }
            return if text.is_empty() {
                Vec::new()
            } else {
                vec![ReasoningPiece::Content(text)]
            };
        }

        self.pending.push_str(chunk);

        // Strip optional echoed leading `<think>` (and one following `\n`) before emitting reasoning.
        if !self.emitted_reasoning {
            if let Some(rest) = self.pending.strip_prefix(THINK_START_TOKEN) {
                let mut trimmed = rest.to_owned();
                if let Some(after_nl) = trimmed.strip_prefix('\n') {
                    trimmed = after_nl.to_owned();
                } else if trimmed.is_empty() {
                    self.pending.clear();
                    self.emitted_reasoning = true;
                    return Vec::new();
                }
                self.pending = trimmed;
                self.emitted_reasoning = true;
            } else if THINK_START_TOKEN.starts_with(&self.pending) {
                return Vec::new();
            }
        }

        if let Some(end) = self.pending.find(THINK_END_TOKEN) {
            let reasoning = self.pending[..end].to_owned();
            let mut content = self.pending[end + THINK_END_TOKEN.len()..].to_owned();
            self.pending.clear();
            self.closed = true;
            let mut out = Vec::new();
            if !reasoning.is_empty() {
                self.emitted_reasoning = true;
                out.push(ReasoningPiece::Reasoning(reasoning));
            }
            if content.is_empty() {
                self.strip_leading_content_nl = true;
            } else {
                if let Some(stripped) = content.strip_prefix('\n') {
                    content = stripped.to_owned();
                }
                if !content.is_empty() {
                    out.push(ReasoningPiece::Content(content));
                }
            }
            return out;
        }

        // Stream all reasoning text except a possible partial `</think>` prefix at the tail.
        let keep = pending_tag_suffix_len(&self.pending, THINK_END_TOKEN);
        let emit_end = self.pending.len() - keep;
        if emit_end == 0 {
            return Vec::new();
        }
        let emit = self.pending[..emit_end].to_owned();
        self.pending.drain(..emit_end);
        self.emitted_reasoning = true;
        vec![ReasoningPiece::Reasoning(emit)]
    }

    fn push_exact_tags(&mut self, chunk: &str) -> Vec<ReasoningPiece> {
        if self.closed {
            return vec![ReasoningPiece::Content(chunk.to_owned())];
        }
        let (open_tag, close_tag) = if self.format == ChatTemplateFormat::HyV4Flash {
            (HY_THINK_BEGIN_TOKEN, HY_THINK_END_TOKEN)
        } else {
            (THINK_START_TOKEN, THINK_END_TOKEN)
        };
        self.pending.push_str(chunk);

        if self.at_output_start {
            if let Some(rest) = self.pending.strip_prefix(open_tag) {
                self.pending = rest.to_owned();
                self.at_output_start = false;
                if self.pending.is_empty() {
                    return Vec::new();
                }
            } else if open_tag.starts_with(&self.pending) {
                return Vec::new();
            } else {
                self.at_output_start = false;
            }
        }

        if let Some(end) = self.pending.find(close_tag) {
            let reasoning = self.pending[..end].to_owned();
            let content = self.pending[end + close_tag.len()..].to_owned();
            self.pending.clear();
            self.closed = true;
            let mut out = Vec::new();
            if !reasoning.is_empty() {
                self.emitted_reasoning = true;
                out.push(ReasoningPiece::Reasoning(reasoning));
            }
            if !content.is_empty() {
                out.push(ReasoningPiece::Content(content));
            }
            return out;
        }

        let keep = pending_tag_suffix_len(&self.pending, close_tag);
        let emit_end = self.pending.len() - keep;
        if emit_end == 0 {
            return Vec::new();
        }
        let emit = self.pending[..emit_end].to_owned();
        self.pending.drain(..emit_end);
        self.emitted_reasoning = true;
        vec![ReasoningPiece::Reasoning(emit)]
    }

    /// Flush remaining buffered text on stream completion.
    ///
    /// If thinking mode was active and `</think>` was never emitted (e.g. `max_tokens` hit),
    /// the remaining buffered tail stays in `Reasoning` rather than leaking into `Content`.
    pub fn finish(&mut self) -> Vec<ReasoningPiece> {
        if self.pending.is_empty() {
            self.closed = true;
            return Vec::new();
        }
        let mut rest = std::mem::take(&mut self.pending);
        if self.enabled && !self.closed {
            self.closed = true;
            if matches!(
                self.format,
                ChatTemplateFormat::Qwen4 | ChatTemplateFormat::HyV4Flash
            ) {
                let open_tag = if self.format == ChatTemplateFormat::HyV4Flash {
                    HY_THINK_BEGIN_TOKEN
                } else {
                    THINK_START_TOKEN
                };
                if self.at_output_start
                    && let Some(stripped) = rest.strip_prefix(open_tag)
                {
                    rest = stripped.to_owned();
                }
                self.at_output_start = false;
            } else if !self.emitted_reasoning {
                strip_leading_think(&mut rest);
            }
            if rest.is_empty() {
                Vec::new()
            } else {
                vec![ReasoningPiece::Reasoning(rest)]
            }
        } else {
            self.closed = true;
            vec![ReasoningPiece::Content(rest)]
        }
    }
}
