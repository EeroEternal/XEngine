// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! HuggingFace tokenizer, DeepSeek-V4.1 / ChatML chat template renderer, and incremental
//! streaming detokenizer for the `xengine` online serving path.
//!
//! This crate is independent from the SHM data plane: it turns OpenAI-style chat messages
//! into prompt token IDs and turns generated token IDs back into UTF-8 chunks with
//! cross-chunk `stop` string clipping.

#![cfg_attr(not(test), deny(clippy::unwrap_used))]

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};

use serde::{Deserialize, Serialize};

pub mod chat;
pub mod fingerprint;
pub mod multimodal;
pub mod qwen4_tools;
pub mod stream;
pub mod structured;
pub mod tools;

pub use chat::{
    ChatMessage, ChatTemplateFormat, ChatTemplateOptions, ContentPiece, EncodeSegment,
    EncodeSegmentKind, MediaUrlField, MessageContent, ReasoningPiece, ReasoningSplitter,
    ThinkingMode, VideoUrlField, normalize_hy4_thinking, normalize_qwen4_thinking,
    render_deepseek_segments_with_mm, render_qwen4_segments, render_qwen4_segments_with_mm,
    split_reasoning_content, split_reasoning_content_for_format,
};
pub use fingerprint::{
    CONFIG_FILES as RF1_CONFIG_FILES, LAYOUT_VERSION as RF1_LAYOUT_VERSION,
    PROCESSOR_FILES as RF1_PROCESSOR_FILES, RenderFingerprint,
    TOKENIZER_FILES as RF1_TOKENIZER_FILES, build_manifest as build_rf1_manifest,
    canonical_json as rf1_canonical_json, collect_files as collect_rf1_files,
    compute_render_fingerprint, render_fingerprint as format_render_fingerprint,
    renderer_tag as build_renderer_tag,
};
pub use multimodal::{
    DEEPSEEK_IMAGE_TOKEN, MAX_MULTIMODAL_ITEMS_PER_REQUEST, MAX_SINGLE_MEDIA_BYTES,
    MAX_VIDEO_FRAMES_PER_ITEM, MediaModality, MultimodalConfig, MultimodalPromptData,
    QWEN_IMAGE_PAD_TOKEN, QWEN_VIDEO_PAD_TOKEN, QWEN_VISION_END_TOKEN, QWEN_VISION_START_TOKEN,
    StagedMediaItem, VisionArchitecture, build_cache_key_tokens, compute_image_layout,
    compute_qwen_video_layout, decode_base64, decode_media_url, deepseek_v41_image_geometry,
    hash_media_frames, probe_image_dimensions, qwen_smart_resize,
};
pub use qwen4_tools::{Qwen4ToolChoiceConstraint, Qwen4ToolError, parse_qwen4_tool_calls};
pub use stream::{FinishReason, StreamDecoder, StreamDelta};
pub use structured::{
    CompiledJsonSchema, JsonSchemaConfig, MASK_WORDS, MAX_MASK_VOCAB, ResponseFormat,
    StructuredOutputConstraint, VocabConstraintIndex, parse_response_format,
};
pub use tools::{
    FunctionDefinition, NamedFunctionChoice, NamedToolChoice, ParsedToolOutput, ResolvedToolChoice,
    StreamToolEvent, ToolCall, ToolCallFunction, ToolCallStreamParser, ToolChoice, ToolDefinition,
    parse_tool_calls, parse_tool_calls_with_tools, validate_tools_and_choice,
};

/// Errors surfaced by the tokenizer layer. The HTTP layer maps
/// [`TokenizerError::ContextLengthExceeded`] to `400 context_length_exceeded` and
/// [`TokenizerError::Unsupported`] / [`TokenizerError::Invalid`] to `400 invalid_parameter`.
#[derive(Debug, thiserror::Error)]
pub enum TokenizerError {
    #[error("model directory {path} does not contain tokenizer.json")]
    MissingTokenizerJson { path: PathBuf },
    #[error("failed to load tokenizer.json: {0}")]
    Load(String),
    #[error("failed to tokenize prompt: {0}")]
    Encode(String),
    #[error(
        "requested {requested_total} tokens ({prompt_tokens} prompt + {max_new_tokens} completion) exceeds max_model_len {max_model_len}"
    )]
    ContextLengthExceeded {
        prompt_tokens: usize,
        max_new_tokens: usize,
        requested_total: usize,
        max_model_len: usize,
    },
    #[error("unsupported request feature: {0}")]
    Unsupported(String),
    #[error("invalid request: {0}")]
    Invalid(String),
}

pub type Result<T> = std::result::Result<T, TokenizerError>;

/// Canonical DeepSeek-V4.1 control tokens (must match `encoding/encoding.py`).
pub const BOS_TOKEN: &str = "<｜begin▁of▁sentence｜>";
pub const EOS_TOKEN: &str = "<｜end▁of▁sentence｜>";
pub const SYSTEM_TOKEN: &str = "<｜System｜>";
pub const USER_TOKEN: &str = "<｜User｜>";
pub const ASSISTANT_TOKEN: &str = "<｜Assistant｜>";
pub const LATEST_REMINDER_TOKEN: &str = "<｜latest_reminder｜>";
pub const THINK_START_TOKEN: &str = "<think>";
pub const THINK_END_TOKEN: &str = "</think>";

/// Canonical Tencent HY-V4-Flash (`:opensource`) control tokens (`chat_template.jinja`).
pub const HY_START_TOKEN: &str = "<｜hy_start:opensource｜>";
pub const HY_MIDDLE_TOKEN: &str = "<｜hy_middle:opensource｜>";
pub const HY_END_TOKEN: &str = "<｜hy_end:opensource｜>";
pub const HY_EOT_TOKEN: &str = "<｜hy_EOT｜>";
pub const HY_REASONING_MODE_TOKEN: &str = "<｜reasoning_mode:opensource｜>";
pub const HY_THINK_BEGIN_TOKEN: &str = "<think:opensource>";
pub const HY_THINK_END_TOKEN: &str = "</think:opensource>";
pub const HY_TOOLCALLS_BEGIN_TOKEN: &str = "<tool_calls:opensource>";
pub const HY_TOOLCALLS_END_TOKEN: &str = "</tool_calls:opensource>";
pub const HY_TOOLCALL_BEGIN_TOKEN: &str = "<tool_call:opensource>";
pub const HY_TOOLCALL_END_TOKEN: &str = "</tool_call:opensource>";
pub const HY_ARGKEY_BEGIN_TOKEN: &str = "<arg_key:opensource>";
pub const HY_ARGKEY_END_TOKEN: &str = "</arg_key:opensource>";
pub const HY_ARGVALUE_BEGIN_TOKEN: &str = "<arg_value:opensource>";
pub const HY_ARGVALUE_END_TOKEN: &str = "</arg_value:opensource>";
pub const HY_TOOLRESPONSE_BEGIN_TOKEN: &str = "<tool_response:opensource>";
pub const HY_TOOLRESPONSE_END_TOKEN: &str = "</tool_response:opensource>";

/// Rendered prompt string, encoded token IDs, APC prefix-cache key tokens,
/// and staged multimodal media metadata for one message list.
#[derive(Debug, Clone)]
pub struct EncodedChat {
    pub prompt: String,
    pub token_ids: Vec<u32>,
    pub cache_key_tokens: Vec<i32>,
    pub multimodal: MultimodalPromptData,
}

#[derive(Debug, Default, Deserialize)]
struct ModelConfigTextEosProbe {
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    eos_token_id: Option<serde_json::Value>,
}

#[derive(Debug, Default, Deserialize)]
struct ModelConfigEosProbe {
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    eos_token_id: Option<serde_json::Value>,
    #[serde(default)]
    text_config: Option<ModelConfigTextEosProbe>,
    #[serde(default)]
    do_sample: Option<bool>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
    #[serde(default)]
    top_k: Option<i32>,
}

#[derive(Debug, Default, Deserialize)]
struct TokenizerConfigClassProbe {
    #[serde(default)]
    tokenizer_class: Option<String>,
}

/// Default sampling parameters loaded from `generation_config.json` (when `do_sample != false`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GenerationDefaults {
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: i32,
}

impl Default for GenerationDefaults {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
        }
    }
}

pub fn is_qwen4_model_type(kind: &str) -> bool {
    matches!(
        kind,
        "qwen4" | "qwen4_moe" | "qwen4_moe_text" | "qwen4_exp" | "qwen4_exp_text"
    )
}

pub fn is_hy4_flash_model_type(kind: &str) -> bool {
    matches!(kind, "hy_v4_flash" | "hy_v4_flash_text" | "hy4_flash")
}

fn push_unique_id(dst: &mut Vec<u32>, id: u32) {
    if !dst.contains(&id) {
        dst.push(id);
    }
}

fn collect_eos_from_json_value(dst: &mut Vec<u32>, value: &serde_json::Value) {
    match value {
        serde_json::Value::Number(num) => {
            if let Some(raw) = num.as_u64()
                && let Ok(id) = u32::try_from(raw)
            {
                push_unique_id(dst, id);
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                collect_eos_from_json_value(dst, item);
            }
        }
        _ => {}
    }
}

const PLAIN_CACHE_MIN_BYTES: usize = 16;
const PLAIN_CACHE_MAX_ENTRY_BYTES: usize = 256 * 1024;
const PLAIN_CACHE_MAX_ENTRIES: usize = 1024;
const PLAIN_CACHE_MAX_TOTAL_BYTES: usize = 16 * 1024 * 1024;
const PARALLEL_PLAIN_MIN_BYTES: usize = 4 * 1024;
const PARALLEL_PLAIN_TARGET_CHUNK_BYTES: usize = 2 * 1024;
const PARALLEL_PLAIN_MAX_CHUNKS: usize = 256;
// Cap helper threads to 16 so multi-socket / 8-NUMA hosts (e.g. 192-core Kunpeng 920)
// stay within one NUMA domain and avoid cross-socket contention on tokenizers' BPE cache RwLock.
const PARALLEL_PLAIN_MAX_WORKERS: usize = 16;

const QWEN4_PARALLEL_SAFE_REGEXES: &[&str] = &[
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
];

fn supports_parallel_plain_split_json(plain_json: &serde_json::Value) -> bool {
    let model_is_bpe = plain_json
        .get("model")
        .and_then(|m| m.get("type"))
        .and_then(serde_json::Value::as_str)
        == Some("BPE");
    if !model_is_bpe {
        return false;
    }

    let normalizer_ok = match plain_json.get("normalizer") {
        None | Some(serde_json::Value::Null) => true,
        Some(norm) => norm.get("type").and_then(serde_json::Value::as_str) == Some("NFC"),
    };
    if !normalizer_ok {
        return false;
    }

    let post_proc_ok = match plain_json.get("post_processor") {
        None | Some(serde_json::Value::Null) => true,
        Some(pp) => {
            pp.get("type").and_then(serde_json::Value::as_str) == Some("ByteLevel")
                && pp
                    .get("add_prefix_space")
                    .and_then(serde_json::Value::as_bool)
                    != Some(true)
        }
    };
    if !post_proc_ok {
        return false;
    }

    let Some(pre) = plain_json.get("pre_tokenizer") else {
        return false;
    };
    if pre.get("type").and_then(serde_json::Value::as_str) != Some("Sequence") {
        return false;
    }
    let Some(parts) = pre
        .get("pretokenizers")
        .and_then(serde_json::Value::as_array)
    else {
        return false;
    };
    if parts.len() != 2 {
        return false;
    }
    let split = &parts[0];
    let split_ok = split.get("type").and_then(serde_json::Value::as_str) == Some("Split")
        && split.get("behavior").and_then(serde_json::Value::as_str) == Some("Isolated")
        && split.get("invert").and_then(serde_json::Value::as_bool) == Some(false)
        && split
            .get("pattern")
            .and_then(|p| p.get("Regex"))
            .and_then(serde_json::Value::as_str)
            .is_some_and(|re| QWEN4_PARALLEL_SAFE_REGEXES.contains(&re));
    let byte_level = &parts[1];
    let byte_level_ok = byte_level.get("type").and_then(serde_json::Value::as_str)
        == Some("ByteLevel")
        && byte_level
            .get("add_prefix_space")
            .and_then(serde_json::Value::as_bool)
            == Some(false)
        && byte_level
            .get("use_regex")
            .and_then(serde_json::Value::as_bool)
            == Some(false);
    split_ok && byte_level_ok
}

fn is_safe_qwen4_plain_split_boundary(bytes: &[u8], i: usize) -> bool {
    if i == 0 || i >= bytes.len() {
        return false;
    }
    let prev = bytes[i - 1];
    let cur = bytes[i];
    // ASCII newline -> ASCII alphanumeric: NFC is independent across ASCII starters, and
    // Qwen4's leftmost-first Split branches ending in `[\r\n]+` or `[\r\n]*` always stop
    // strictly before `[A-Za-z0-9]`.
    if prev == b'\n' && cur.is_ascii_alphanumeric() {
        return true;
    }
    // ASCII word/closing-punct -> ASCII space -> ASCII letter: NFC is independent across 3
    // consecutive ASCII bytes, no regex branch joins `prev` with `' '`, and `' ' + [A-Za-z]`
    // always opens a fresh `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+` match.
    if cur == b' ' && i + 1 < bytes.len() {
        let next = bytes[i + 1];
        let prev_ok = prev.is_ascii_alphanumeric()
            || matches!(
                prev,
                b'.' | b',' | b'!' | b'?' | b';' | b':' | b')' | b']' | b'}'
            );
        if prev_ok && next.is_ascii_alphabetic() {
            return true;
        }
    }
    false
}

fn prefix_stable_chunk_step(pos: usize, min_bytes: usize) -> usize {
    // Depend strictly on byte offset `pos` (never on total `bytes.len()`) so extending
    // a shared prefix across 256 KiB / 512 KiB boundaries never invalidates cached chunks.
    if pos < 64 * 1024 {
        min_bytes
    } else if pos < 512 * 1024 {
        min_bytes.saturating_mul(2)
    } else if pos < 2 * 1024 * 1024 {
        min_bytes.saturating_mul(8)
    } else {
        min_bytes.saturating_mul(32)
    }
}

fn split_parallel_plain_ranges(
    text: &str,
    max_chunks: usize,
    min_chunk_bytes: usize,
) -> Vec<(usize, usize)> {
    let bytes = text.as_bytes();
    let min_bytes = min_chunk_bytes.max(1);
    if bytes.len() < PARALLEL_PLAIN_MIN_BYTES || max_chunks <= 1 {
        return vec![(0, bytes.len())];
    }
    let desired_chunks = (bytes.len() / min_bytes).clamp(1, max_chunks);
    if desired_chunks <= 1 {
        return vec![(0, bytes.len())];
    }
    let mut ranges = Vec::with_capacity(desired_chunks);
    let mut pos = 0usize;
    while ranges.len() + 1 < max_chunks {
        let step = prefix_stable_chunk_step(pos, min_bytes);
        if pos.saturating_add(step) >= bytes.len().saturating_sub(1) {
            break;
        }
        let mut cut = pos + step;
        while cut < bytes.len() && !is_safe_qwen4_plain_split_boundary(bytes, cut) {
            cut += 1;
        }
        if cut >= bytes.len() {
            break;
        }
        ranges.push((pos, cut));
        pos = cut;
    }
    ranges.push((pos, bytes.len()));
    ranges
}

fn encode_plain_piece(
    tokenizer: &tokenizers::Tokenizer,
    cache: &RwLock<PlainSegmentCache>,
    text: &str,
) -> Result<Arc<[u32]>> {
    let cacheable = (PLAIN_CACHE_MIN_BYTES..=PLAIN_CACHE_MAX_ENTRY_BYTES).contains(&text.len());
    if cacheable {
        let guard = cache
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(ids) = guard.get(text) {
            return Ok(ids);
        }
    }
    let encoding = tokenizer
        .encode_fast(text, false)
        .map_err(|error| TokenizerError::Encode(error.to_string()))?;
    let ids: Arc<[u32]> = Arc::from(encoding.get_ids());
    if cacheable {
        cache
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(text, Arc::clone(&ids));
    }
    Ok(ids)
}

struct ParallelChunkJob {
    cache: Arc<RwLock<PlainSegmentCache>>,
    tokenizer: Arc<tokenizers::Tokenizer>,
    text: Arc<str>,
    ranges: Vec<(usize, usize)>,
    next_idx: AtomicUsize,
    remaining: AtomicUsize,
    results: Vec<OnceLock<Result<Arc<[u32]>>>>,
    done_mu: Mutex<()>,
    done_cv: Condvar,
}

impl ParallelChunkJob {
    fn run_worker_loop(&self) {
        let total = self.ranges.len();
        loop {
            let idx = self.next_idx.fetch_add(1, Ordering::Relaxed);
            if idx >= total {
                break;
            }
            let (start, end) = self.ranges[idx];
            let chunk = &self.text[start..end];
            let res = encode_plain_piece(&self.tokenizer, &self.cache, chunk);
            let _ = self.results[idx].set(res);
            if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                let _guard = self
                    .done_mu
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                self.done_cv.notify_one();
            }
        }
    }
}

type ParallelJobQueue = (Mutex<VecDeque<(Arc<ParallelChunkJob>, usize)>>, Condvar);

struct ParallelPlainPool {
    queue: Arc<ParallelJobQueue>,
    num_helpers: usize,
}

impl ParallelPlainPool {
    fn global() -> &'static Self {
        static POOL: OnceLock<ParallelPlainPool> = OnceLock::new();
        POOL.get_or_init(Self::new)
    }

    fn new() -> Self {
        let disabled = std::env::var("TOKENIZERS_PARALLELISM")
            .ok()
            .is_some_and(|v| v.eq_ignore_ascii_case("false") || v == "0");
        let avail = if disabled {
            1
        } else {
            std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(1)
                .clamp(1, PARALLEL_PLAIN_MAX_WORKERS)
        };
        let num_helpers = avail.saturating_sub(1);
        let queue: Arc<ParallelJobQueue> = Arc::new((Mutex::new(VecDeque::new()), Condvar::new()));
        let mut spawned = 0usize;
        for worker_idx in 0..num_helpers {
            let q = Arc::clone(&queue);
            if std::thread::Builder::new()
                .name(format!("xe-tok-{worker_idx}"))
                .spawn(move || {
                    let (mu, cv) = &*q;
                    loop {
                        let job = {
                            let mut guard =
                                mu.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                            loop {
                                if let Some((front_job, rem_helpers)) = guard.front_mut() {
                                    let cloned = Arc::clone(front_job);
                                    if *rem_helpers <= 1 {
                                        guard.pop_front();
                                    } else {
                                        *rem_helpers -= 1;
                                    }
                                    break cloned;
                                }
                                guard = cv
                                    .wait(guard)
                                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                            }
                        };
                        job.run_worker_loop();
                    }
                })
                .is_ok()
            {
                spawned += 1;
            }
        }
        Self {
            queue,
            num_helpers: spawned,
        }
    }

    fn encode_ranges(
        &self,
        tokenizer: &Arc<tokenizers::Tokenizer>,
        cache: &Arc<RwLock<PlainSegmentCache>>,
        text: &str,
        ranges: Vec<(usize, usize)>,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        let num_chunks = ranges.len();
        if num_chunks <= 1 || self.num_helpers == 0 {
            for (start, end) in ranges {
                out.extend_from_slice(&encode_plain_piece(tokenizer, cache, &text[start..end])?);
            }
            return Ok(());
        }
        let mut results = Vec::with_capacity(num_chunks);
        results.resize_with(num_chunks, OnceLock::new);
        let job = Arc::new(ParallelChunkJob {
            cache: Arc::clone(cache),
            tokenizer: Arc::clone(tokenizer),
            text: Arc::from(text),
            ranges,
            next_idx: AtomicUsize::new(0),
            remaining: AtomicUsize::new(num_chunks),
            results,
            done_mu: Mutex::new(()),
            done_cv: Condvar::new(),
        });
        let helpers_needed = (num_chunks - 1).min(self.num_helpers);
        {
            let (mu, cv) = &*self.queue;
            let mut guard = mu.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.push_back((Arc::clone(&job), helpers_needed));
            if helpers_needed == 1 {
                cv.notify_one();
            } else {
                cv.notify_all();
            }
        }
        // Calling thread participates in work-stealing until all chunks are claimed.
        job.run_worker_loop();
        if job.remaining.load(Ordering::Acquire) > 0 {
            let mut guard = job
                .done_mu
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            while job.remaining.load(Ordering::Acquire) > 0 {
                guard = job
                    .done_cv
                    .wait(guard)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
        }
        let mut total_ids = 0usize;
        for slot in &job.results {
            let Some(res) = slot.get() else {
                return Err(TokenizerError::Encode(
                    "parallel tokenizer chunk missing result".to_owned(),
                ));
            };
            match res {
                Ok(ids) => total_ids = total_ids.saturating_add(ids.len()),
                Err(err) => return Err(TokenizerError::Encode(err.to_string())),
            }
        }
        out.reserve(total_ids);
        for slot in &job.results {
            if let Some(Ok(ids)) = slot.get() {
                out.extend_from_slice(ids);
            }
        }
        Ok(())
    }
}

#[derive(Default)]
struct PlainSegmentCache {
    entries: HashMap<Arc<str>, Arc<[u32]>>,
    order: VecDeque<Arc<str>>,
    total_bytes: usize,
}

impl PlainSegmentCache {
    fn get(&self, text: &str) -> Option<Arc<[u32]>> {
        self.entries.get(text).cloned()
    }

    fn insert(&mut self, text: &str, ids: Arc<[u32]>) {
        if self.entries.contains_key(text) {
            return;
        }
        let entry_bytes = text
            .len()
            .saturating_add(std::mem::size_of_val(ids.as_ref()));
        if entry_bytes > PLAIN_CACHE_MAX_TOTAL_BYTES {
            return;
        }
        while self.entries.len() >= PLAIN_CACHE_MAX_ENTRIES
            || self.total_bytes.saturating_add(entry_bytes) > PLAIN_CACHE_MAX_TOTAL_BYTES
        {
            let Some(evicted_key) = self.order.pop_front() else {
                break;
            };
            if let Some(evicted_val) = self.entries.remove(&evicted_key) {
                let evicted_bytes = evicted_key
                    .len()
                    .saturating_add(std::mem::size_of_val(evicted_val.as_ref()));
                self.total_bytes = self.total_bytes.saturating_sub(evicted_bytes);
            }
        }
        let key: Arc<str> = Arc::from(text);
        self.order.push_back(Arc::clone(&key));
        self.entries.insert(key, ids);
        self.total_bytes = self.total_bytes.saturating_add(entry_bytes);
    }
}

/// Loaded HuggingFace tokenizer plus model metadata and EOS token IDs.
#[derive(Clone)]
pub struct Tokenizer {
    inner: Arc<tokenizers::Tokenizer>,
    plain_inner: Option<Arc<tokenizers::Tokenizer>>,
    decode_inner: Arc<tokenizers::Tokenizer>,
    eos_ids: Vec<u32>,
    model_type: Option<String>,
    is_qwen4: bool,
    supports_parallel_plain_split: bool,
    generation_defaults: GenerationDefaults,
    multimodal_config: Option<MultimodalConfig>,
    pub model_dir: PathBuf,
    rf1_files: Arc<BTreeMap<String, Option<String>>>,
    constraint_index: Arc<OnceLock<Arc<VocabConstraintIndex>>>,
    plain_segment_cache: Arc<RwLock<PlainSegmentCache>>,
}

impl std::fmt::Debug for Tokenizer {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Tokenizer")
            .field("model_dir", &self.model_dir)
            .field("model_type", &self.model_type)
            .field("eos_ids", &self.eos_ids)
            .finish_non_exhaustive()
    }
}

impl Tokenizer {
    /// Load `<model_dir>/tokenizer.json` (falling back to `<model_dir>/tokenizer-compat/tokenizer.json`
    /// for read-only Qwen4 checkpoints) and inspect `config.json` / `generation_config.json`.
    pub fn from_model_dir(model_dir: impl AsRef<Path>) -> Result<Self> {
        let model_dir = model_dir.as_ref().to_path_buf();
        let root_tokenizer_path = model_dir.join("tokenizer.json");
        let compat_tokenizer_path = model_dir.join("tokenizer-compat").join("tokenizer.json");
        let tokenizer_path = if root_tokenizer_path.is_file() {
            root_tokenizer_path
        } else if compat_tokenizer_path.is_file() {
            compat_tokenizer_path
        } else {
            return Err(TokenizerError::MissingTokenizerJson {
                path: root_tokenizer_path,
            });
        };
        let raw_tok_bytes = std::fs::read(&tokenizer_path)
            .map_err(|error| TokenizerError::Load(error.to_string()))?;
        let mut inner = tokenizers::Tokenizer::from_bytes(&raw_tok_bytes)
            .map_err(|error| TokenizerError::Load(error.to_string()))?;
        inner.with_padding(None);
        let _ = inner.with_truncation(None);

        let mut eos_ids = Vec::new();
        let mut model_type = None;
        let mut generation_defaults = GenerationDefaults::default();

        for filename in ["config.json", "generation_config.json"] {
            let path = model_dir.join(filename);
            if let Ok(raw) = std::fs::read_to_string(&path)
                && let Ok(probe) = serde_json::from_str::<ModelConfigEosProbe>(&raw)
            {
                if model_type.is_none() {
                    model_type = probe.model_type.filter(|s| !s.is_empty()).or_else(|| {
                        probe
                            .text_config
                            .as_ref()
                            .and_then(|tc| tc.model_type.clone())
                            .filter(|s| !s.is_empty())
                    });
                }
                if let Some(eos_val) = &probe.eos_token_id {
                    collect_eos_from_json_value(&mut eos_ids, eos_val);
                }
                if let Some(tc) = &probe.text_config
                    && let Some(eos_val) = &tc.eos_token_id
                {
                    collect_eos_from_json_value(&mut eos_ids, eos_val);
                }
                if filename == "generation_config.json" && probe.do_sample != Some(false) {
                    if let Some(temp) = probe.temperature {
                        generation_defaults.temperature = temp;
                    }
                    if let Some(tp) = probe.top_p {
                        generation_defaults.top_p = tp;
                    }
                    if let Some(tk) = probe.top_k {
                        generation_defaults.top_k = tk;
                    }
                }
            }
        }

        let mut is_qwen4 = model_type.as_deref().is_some_and(is_qwen4_model_type);
        if !is_qwen4 {
            let tok_cfg_path = model_dir.join("tokenizer_config.json");
            if let Ok(raw) = std::fs::read_to_string(&tok_cfg_path)
                && let Ok(probe) = serde_json::from_str::<TokenizerConfigClassProbe>(&raw)
                && probe.tokenizer_class.as_deref() == Some("Qwen4Tokenizer")
            {
                is_qwen4 = true;
            }
        }

        for candidate in [
            EOS_TOKEN,
            HY_END_TOKEN,
            HY_EOT_TOKEN,
            "<|im_end|>",
            "<|endoftext|>",
            "</s>",
        ] {
            if let Some(id) = inner.token_to_id(candidate) {
                push_unique_id(&mut eos_ids, id);
            }
        }

        let is_deepseek_v41 = model_type.as_deref() == Some("deepseek_v41")
            || (model_type.is_none()
                && inner.token_to_id(BOS_TOKEN).is_some()
                && inner.token_to_id(USER_TOKEN).is_some());

        let inner = Arc::new(inner);
        let (plain_inner, decode_inner, supports_parallel_plain_split) = if is_qwen4 {
            let mut plain_json: serde_json::Value = serde_json::from_slice(&raw_tok_bytes)
                .map_err(|err| TokenizerError::Load(err.to_string()))?;
            let mut decode_json = plain_json.clone();
            plain_json["added_tokens"] = serde_json::json!([]);
            plain_json["padding"] = serde_json::Value::Null;
            plain_json["truncation"] = serde_json::Value::Null;
            let parallel_ok = supports_parallel_plain_split_json(&plain_json);
            if let Some(arr) = decode_json
                .get_mut("added_tokens")
                .and_then(serde_json::Value::as_array_mut)
            {
                for entry in arr {
                    if let Some(content) = entry.get("content").and_then(serde_json::Value::as_str)
                        && matches!(
                            content,
                            "<think>" | "</think>" | "<tool_call>" | "</tool_call>"
                        )
                    {
                        entry["special"] = serde_json::Value::Bool(false);
                    }
                }
            }
            let plain_bytes = serde_json::to_vec(&plain_json)
                .map_err(|err| TokenizerError::Load(err.to_string()))?;
            let decode_bytes = serde_json::to_vec(&decode_json)
                .map_err(|err| TokenizerError::Load(err.to_string()))?;
            let p_tok = tokenizers::Tokenizer::from_bytes(&plain_bytes)
                .map_err(|err| TokenizerError::Load(err.to_string()))?;
            let mut d_tok = tokenizers::Tokenizer::from_bytes(&decode_bytes)
                .map_err(|err| TokenizerError::Load(err.to_string()))?;
            d_tok.with_padding(None);
            let _ = d_tok.with_truncation(None);
            if parallel_ok {
                let _ = ParallelPlainPool::global();
            }
            (Some(Arc::new(p_tok)), Arc::new(d_tok), parallel_ok)
        } else if is_deepseek_v41 {
            let mut plain_json: serde_json::Value = serde_json::from_slice(&raw_tok_bytes)
                .map_err(|err| TokenizerError::Load(err.to_string()))?;
            plain_json["added_tokens"] = serde_json::json!([]);
            plain_json["padding"] = serde_json::Value::Null;
            plain_json["truncation"] = serde_json::Value::Null;
            let parallel_ok = supports_parallel_plain_split_json(&plain_json);
            let plain_bytes = serde_json::to_vec(&plain_json)
                .map_err(|err| TokenizerError::Load(err.to_string()))?;
            let p_tok = tokenizers::Tokenizer::from_bytes(&plain_bytes)
                .map_err(|err| TokenizerError::Load(err.to_string()))?;
            if parallel_ok {
                let _ = ParallelPlainPool::global();
            }
            (Some(Arc::new(p_tok)), Arc::clone(&inner), parallel_ok)
        } else {
            (None, Arc::clone(&inner), false)
        };

        let multimodal_config =
            MultimodalConfig::from_model_dir(&model_dir, |tok| inner.token_to_id(tok));
        let rf1_files = Arc::new(fingerprint::collect_files(
            &model_dir, &model_dir, &model_dir,
        ));

        Ok(Self {
            inner,
            plain_inner,
            decode_inner,
            eos_ids,
            model_type,
            is_qwen4,
            supports_parallel_plain_split,
            generation_defaults,
            multimodal_config,
            model_dir,
            rf1_files,
            constraint_index: Arc::new(OnceLock::new()),
            plain_segment_cache: Arc::new(RwLock::new(PlainSegmentCache::default())),
        })
    }

    /// Compute the deterministic cross-language `rf1` render fingerprint from the
    /// file hashes captured when this tokenizer was loaded and the active render flags.
    pub fn render_fingerprint(
        &self,
        tokenizer_mode: &str,
        max_model_len: Option<usize>,
    ) -> RenderFingerprint {
        let renderer = match tokenizer_mode {
            "deepseek_v41" => "deepseek_v41",
            "chatml" => "chatml",
            "qwen4" => "qwen4",
            "hy_v4_flash" | "hy4_flash" => "hy_v4_flash",
            _ => match self.default_template_format() {
                ChatTemplateFormat::DeepSeekV41 => "deepseek_v41",
                ChatTemplateFormat::ChatMl => "chatml",
                ChatTemplateFormat::Qwen4 => "qwen4",
                ChatTemplateFormat::HyV4Flash => "hy_v4_flash",
            },
        };
        let mut flags = BTreeMap::new();
        flags.insert(
            "tokenizer_mode".to_owned(),
            serde_json::Value::String(tokenizer_mode.to_owned()),
        );
        flags.insert(
            "renderer".to_owned(),
            serde_json::Value::String(renderer.to_owned()),
        );
        flags.insert(
            "multimodal_enabled".to_owned(),
            serde_json::Value::Bool(self.multimodal_config.is_some()),
        );
        flags.insert(
            "max_model_len".to_owned(),
            match max_model_len {
                Some(len) => serde_json::Value::from(len as u64),
                None => serde_json::Value::Null,
            },
        );
        let manifest = fingerprint::build_manifest(&self.rf1_files, &flags);
        let tag = fingerprint::renderer_tag(env!("CARGO_PKG_VERSION"), renderer, "tokenizers/0.21")
            .unwrap_or_else(|_| {
                format!(
                    "xengine-rs/{};renderer=auto;tokenizer=tokenizers/0.21",
                    env!("CARGO_PKG_VERSION")
                )
            });
        let fp = fingerprint::render_fingerprint(&manifest, &tag)
            .unwrap_or_else(|_| format!("rf{}:{:064}:{tag}", fingerprint::LAYOUT_VERSION, 0u8));
        RenderFingerprint {
            render_fingerprint: fp,
            manifest,
        }
    }

    pub fn multimodal_config(&self) -> Option<&MultimodalConfig> {
        self.multimodal_config.as_ref()
    }

    pub fn disable_multimodal(&mut self) {
        self.multimodal_config = None;
    }

    pub fn generation_defaults(&self) -> GenerationDefaults {
        self.generation_defaults
    }

    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_ids
    }

    pub fn is_eos(&self, token_id: u32) -> bool {
        self.eos_ids.contains(&token_id)
    }

    pub fn model_type(&self) -> Option<&str> {
        self.model_type.as_deref()
    }

    /// Infer the chat template format when `--tokenizer-mode auto` is active.
    pub fn default_template_format(&self) -> ChatTemplateFormat {
        if self.is_qwen4 || matches!(self.model_type.as_deref(), Some("qwen3_5" | "qwen3_5_text")) {
            return ChatTemplateFormat::Qwen4;
        }
        if self
            .model_type
            .as_deref()
            .is_some_and(is_hy4_flash_model_type)
        {
            return ChatTemplateFormat::HyV4Flash;
        }
        if self.model_type.as_deref() == Some("deepseek_v41") {
            return ChatTemplateFormat::DeepSeekV41;
        }
        if self.model_type.is_none()
            && self.inner.token_to_id(BOS_TOKEN).is_some()
            && self.inner.token_to_id(USER_TOKEN).is_some()
        {
            return ChatTemplateFormat::DeepSeekV41;
        }
        ChatTemplateFormat::ChatMl
    }

    pub fn vocab_size(&self) -> usize {
        if self.is_qwen4 {
            self.inner.get_vocab_size(true).max(248_320)
        } else {
            self.inner.get_vocab_size(true)
        }
    }

    /// Returns `true` if `token_id` is an EOS or special control token.
    pub fn is_special_token(&self, token_id: u32) -> bool {
        (self.is_qwen4 && token_id >= 248_044)
            || self.eos_ids.contains(&token_id)
            || self
                .inner
                .get_added_vocabulary()
                .get_added_tokens_decoder()
                .get(&token_id)
                .is_some_and(|tok| tok.special)
    }

    /// Lazily build and cache the vocabulary constraint index for structured decoding.
    pub fn constraint_index(&self) -> Arc<VocabConstraintIndex> {
        Arc::clone(
            self.constraint_index
                .get_or_init(|| Arc::new(VocabConstraintIndex::build(self))),
        )
    }

    /// Encode raw text with added/special tokens enabled in the vocabulary trie.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let encoding = self
            .inner
            .encode_fast(text, false)
            .map_err(|error| TokenizerError::Encode(error.to_string()))?;
        Ok(encoding.get_ids().to_vec())
    }

    fn encode_plain_into(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        let target = self.plain_inner.as_ref().unwrap_or(&self.inner);
        if self.supports_parallel_plain_split && text.len() >= PARALLEL_PLAIN_MIN_BYTES {
            let ranges = split_parallel_plain_ranges(
                text,
                PARALLEL_PLAIN_MAX_CHUNKS,
                PARALLEL_PLAIN_TARGET_CHUNK_BYTES,
            );
            if ranges.len() > 1 {
                return ParallelPlainPool::global().encode_ranges(
                    target,
                    &self.plain_segment_cache,
                    text,
                    ranges,
                    out,
                );
            }
        }
        out.extend_from_slice(&encode_plain_piece(
            target,
            &self.plain_segment_cache,
            text,
        )?);
        Ok(())
    }

    /// Encode plain data text without matching any `added_tokens` (prevents control-token
    /// injection on Qwen4, matching `tiktoken` `disallowed_special=()`).
    pub fn encode_plain(&self, text: &str) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        self.encode_plain_into(text, &mut out)?;
        Ok(out)
    }

    /// Decode a token sequence with EOS/control tokens filtered out (preserving `<think>`,
    /// `</think>`, `<tool_call>`, and `</tool_call>` on Qwen4).
    pub fn decode(&self, token_ids: &[u32]) -> String {
        if self.is_qwen4 && token_ids.iter().any(|id| self.eos_ids.contains(id)) {
            let filtered: Vec<u32> = token_ids
                .iter()
                .copied()
                .filter(|id| !self.eos_ids.contains(id))
                .collect();
            return self
                .decode_inner
                .decode(&filtered, true)
                .unwrap_or_default();
        }
        self.decode_inner
            .decode(token_ids, true)
            .unwrap_or_default()
    }

    /// Decode a single token ID with special tokens preserved (for logprobs formatting).
    pub fn decode_single_token(&self, token_id: u32) -> (String, Vec<u8>) {
        if let Ok(text) = self.inner.decode(&[token_id], false) {
            let bytes = text.as_bytes().to_vec();
            (text, bytes)
        } else if let Some(token_str) = self.inner.id_to_token(token_id) {
            let bytes = token_str.as_bytes().to_vec();
            (token_str, bytes)
        } else {
            (String::new(), Vec::new())
        }
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    /// Render the prompt string for `messages` (no tokenizer round-trip).
    pub fn render_chat(
        &self,
        messages: &[ChatMessage],
        options: &ChatTemplateOptions,
    ) -> Result<String> {
        chat::render_chat(messages, options)
    }

    /// Render + encode a chat request (including multimodal image/video placeholder expansion
    /// when the loaded checkpoint exposes a vision tower).
    pub fn encode_chat(
        &self,
        messages: &[ChatMessage],
        options: &ChatTemplateOptions,
    ) -> Result<EncodedChat> {
        self.encode_chat_inner(messages, options, true)
    }

    /// Render + encode a chat request for online serving without allocating an unused rendered
    /// prompt string or redundant text-only cache-key copy.
    pub fn encode_chat_for_serving(
        &self,
        messages: &[ChatMessage],
        options: &ChatTemplateOptions,
    ) -> Result<EncodedChat> {
        self.encode_chat_inner(messages, options, false)
    }

    fn encode_chat_inner(
        &self,
        messages: &[ChatMessage],
        options: &ChatTemplateOptions,
        include_prompt: bool,
    ) -> Result<EncodedChat> {
        let mm_cfg = self.multimodal_config.as_ref();
        match options.format {
            ChatTemplateFormat::Qwen4 => {
                let segs = chat::render_qwen4_segments_with_mm(messages, options, mm_cfg)?;
                self.encode_segments_with_mm(segs, mm_cfg, include_prompt)
            }
            ChatTemplateFormat::DeepSeekV41 => {
                let segs = chat::render_deepseek_segments_with_mm(messages, options, mm_cfg)?;
                self.encode_segments_with_mm(segs, mm_cfg, include_prompt)
            }
            ChatTemplateFormat::ChatMl | ChatTemplateFormat::HyV4Flash => {
                let prompt = chat::render_chat(messages, options)?;
                let token_ids = self.encode(&prompt)?;
                let cache_key_tokens = if include_prompt {
                    token_ids.iter().map(|&id| id as i32).collect()
                } else {
                    Vec::new()
                };
                Ok(EncodedChat {
                    prompt: if include_prompt {
                        prompt
                    } else {
                        String::new()
                    },
                    token_ids,
                    cache_key_tokens,
                    multimodal: MultimodalPromptData::default(),
                })
            }
        }
    }

    fn encode_segments_with_mm(
        &self,
        segs: Vec<EncodeSegment>,
        mm_cfg: Option<&MultimodalConfig>,
        include_prompt: bool,
    ) -> Result<EncodedChat> {
        let mut prompt = String::new();
        let mut token_ids: Vec<u32> = Vec::new();
        let mut items: Vec<StagedMediaItem> = Vec::new();
        let mut mrope_delta: i32 = 0;
        let mut pending_plain = String::new();

        for seg in segs {
            match seg.kind {
                EncodeSegmentKind::Text {
                    text,
                    allow_special,
                } => {
                    if text.is_empty() {
                        continue;
                    }
                    if include_prompt {
                        prompt.push_str(&text);
                    }
                    if allow_special {
                        if !pending_plain.is_empty() {
                            self.encode_plain_into(&pending_plain, &mut token_ids)?;
                            pending_plain.clear();
                        }
                        if let Some(exact_id) = self.inner.token_to_id(&text) {
                            token_ids.push(exact_id);
                        } else {
                            token_ids.extend(self.encode(&text)?);
                        }
                    } else {
                        pending_plain.push_str(&text);
                    }
                }
                EncodeSegmentKind::Image { url } => {
                    if !pending_plain.is_empty() {
                        self.encode_plain_into(&pending_plain, &mut token_ids)?;
                        pending_plain.clear();
                    }
                    let Some(cfg) = mm_cfg.filter(|c| c.supports_images()) else {
                        return Err(TokenizerError::Unsupported(
                            "multimodal content part type `image_url` is not supported".to_owned(),
                        ));
                    };
                    if items.len() >= MAX_MULTIMODAL_ITEMS_PER_REQUEST {
                        return Err(TokenizerError::Invalid(format!(
                            "request exceeds maximum of {MAX_MULTIMODAL_ITEMS_PER_REQUEST} multimodal items"
                        )));
                    }
                    let raw = decode_media_url(&url)?;
                    let (width, height) = probe_image_dimensions(&raw)?;
                    let (grid_thw, llm_grid_hw, num_tokens) =
                        compute_image_layout(width, height, cfg)?;
                    let content_hash =
                        hash_media_frames(MediaModality::Image, std::slice::from_ref(&raw));
                    let image_token_id = cfg.image_token_id.ok_or_else(|| {
                        TokenizerError::Unsupported(
                            "model config is missing `image_token_id`".to_owned(),
                        )
                    })?;

                    let span_start = token_ids.len();
                    let token_offset = match cfg.architecture {
                        VisionArchitecture::Qwen4Vl => {
                            let vs = cfg.vision_start_token_id.ok_or_else(|| {
                                TokenizerError::Unsupported(
                                    "model config is missing `vision_start_token_id`".to_owned(),
                                )
                            })?;
                            let ve = cfg.vision_end_token_id.ok_or_else(|| {
                                TokenizerError::Unsupported(
                                    "model config is missing `vision_end_token_id`".to_owned(),
                                )
                            })?;
                            if include_prompt {
                                prompt.push_str(QWEN_VISION_START_TOKEN);
                                prompt.push_str(QWEN_IMAGE_PAD_TOKEN);
                                prompt.push_str(QWEN_VISION_END_TOKEN);
                            }
                            token_ids.push(vs);
                            let off = token_ids.len();
                            token_ids.extend(std::iter::repeat_n(image_token_id, num_tokens));
                            token_ids.push(ve);
                            let extent = llm_grid_hw[0].max(llm_grid_hw[1]) as i32;
                            mrope_delta += extent - (num_tokens as i32);
                            off
                        }
                        VisionArchitecture::DeepSeekV41 => {
                            if include_prompt {
                                prompt.push_str(DEEPSEEK_IMAGE_TOKEN);
                            }
                            let off = token_ids.len();
                            token_ids.extend(std::iter::repeat_n(image_token_id, num_tokens));
                            off
                        }
                    };
                    let span_end = token_ids.len();
                    items.push(StagedMediaItem {
                        modality: MediaModality::Image,
                        content_hash,
                        frame_bytes: vec![raw],
                        width,
                        height,
                        token_offset,
                        num_vision_tokens: num_tokens,
                        span_start,
                        span_end,
                        grid_thw,
                        llm_grid_hw,
                        timestamps: Vec::new(),
                        frame_token_offsets: Vec::new(),
                    });
                }
                EncodeSegmentKind::Video { frame_urls, fps } => {
                    if !pending_plain.is_empty() {
                        self.encode_plain_into(&pending_plain, &mut token_ids)?;
                        pending_plain.clear();
                    }
                    let Some(cfg) = mm_cfg.filter(|c| c.supports_videos()) else {
                        return Err(TokenizerError::Unsupported(
                            "multimodal content part type `video_url` is not supported".to_owned(),
                        ));
                    };
                    if items.len() >= MAX_MULTIMODAL_ITEMS_PER_REQUEST {
                        return Err(TokenizerError::Invalid(format!(
                            "request exceeds maximum of {MAX_MULTIMODAL_ITEMS_PER_REQUEST} multimodal items"
                        )));
                    }
                    if frame_urls.is_empty() {
                        return Err(TokenizerError::Invalid(
                            "video item must include at least one frame".to_owned(),
                        ));
                    }
                    let mut frame_bytes = Vec::with_capacity(frame_urls.len());
                    let mut base_dims: Option<(u32, u32)> = None;
                    for frame_url in &frame_urls {
                        let raw = decode_media_url(frame_url)?;
                        let dims = probe_image_dimensions(&raw)?;
                        if base_dims.is_none() {
                            base_dims = Some(dims);
                        }
                        frame_bytes.push(raw);
                    }
                    let (width, height) = base_dims.unwrap_or((1, 1));
                    let eff_fps = fps.unwrap_or(cfg.default_video_fps);
                    let (grid_thw, llm_grid_hw, timestamps) =
                        compute_qwen_video_layout(frame_bytes.len(), width, height, eff_fps, cfg)?;
                    let content_hash = hash_media_frames(MediaModality::Video, &frame_bytes);
                    let video_token_id = cfg.video_token_id.ok_or_else(|| {
                        TokenizerError::Unsupported(
                            "model config is missing `video_token_id`".to_owned(),
                        )
                    })?;
                    let vs = cfg.vision_start_token_id.ok_or_else(|| {
                        TokenizerError::Unsupported(
                            "model config is missing `vision_start_token_id`".to_owned(),
                        )
                    })?;
                    let ve = cfg.vision_end_token_id.ok_or_else(|| {
                        TokenizerError::Unsupported(
                            "model config is missing `vision_end_token_id`".to_owned(),
                        )
                    })?;
                    let tokens_per_frame = (llm_grid_hw[0] as usize) * (llm_grid_hw[1] as usize);
                    let extent = llm_grid_hw[0].max(llm_grid_hw[1]) as i32;
                    let span_start = token_ids.len();
                    let mut frame_token_offsets = Vec::with_capacity(timestamps.len());
                    for &ts in &timestamps {
                        let ts_text = format!("<{ts:.1} seconds>");
                        if include_prompt {
                            prompt.push_str(&ts_text);
                        }
                        self.encode_plain_into(&ts_text, &mut token_ids)?;
                        if include_prompt {
                            prompt.push_str(QWEN_VISION_START_TOKEN);
                            prompt.push_str(QWEN_VIDEO_PAD_TOKEN);
                            prompt.push_str(QWEN_VISION_END_TOKEN);
                        }
                        token_ids.push(vs);
                        frame_token_offsets.push(token_ids.len());
                        token_ids.extend(std::iter::repeat_n(video_token_id, tokens_per_frame));
                        token_ids.push(ve);
                        mrope_delta += extent - (tokens_per_frame as i32);
                    }
                    let span_end = token_ids.len();
                    items.push(StagedMediaItem {
                        modality: MediaModality::Video,
                        content_hash,
                        frame_bytes,
                        width,
                        height,
                        token_offset: frame_token_offsets.first().copied().unwrap_or(span_start),
                        num_vision_tokens: (grid_thw[0] as usize) * tokens_per_frame,
                        span_start,
                        span_end,
                        grid_thw,
                        llm_grid_hw,
                        timestamps,
                        frame_token_offsets,
                    });
                }
            }
        }
        if !pending_plain.is_empty() {
            self.encode_plain_into(&pending_plain, &mut token_ids)?;
        }

        let multimodal = MultimodalPromptData {
            items,
            mrope_position_delta: mrope_delta,
        };
        let cache_key_tokens = if multimodal.is_empty() {
            if include_prompt {
                token_ids.iter().map(|&id| id as i32).collect()
            } else {
                Vec::new()
            }
        } else {
            build_cache_key_tokens(&token_ids, &multimodal)
        };
        Ok(EncodedChat {
            prompt,
            token_ids,
            cache_key_tokens,
            multimodal,
        })
    }

    /// Enforce `prompt + max_new_tokens <= max_model_len` before admitting a request.
    pub fn validate_lengths(
        &self,
        prompt_tokens: usize,
        max_new_tokens: usize,
        max_model_len: usize,
    ) -> Result<()> {
        if prompt_tokens == 0 {
            return Err(TokenizerError::Invalid(
                "prompt must not be empty".to_owned(),
            ));
        }
        let requested_total = prompt_tokens.saturating_add(max_new_tokens);
        if requested_total > max_model_len {
            return Err(TokenizerError::ContextLengthExceeded {
                prompt_tokens,
                max_new_tokens,
                requested_total,
                max_model_len,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
