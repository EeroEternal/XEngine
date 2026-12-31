// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! OpenAI `response_format` (`text` | `json_object` | `json_schema`) parsing, JSON Schema
//! validation/compilation, and incremental byte-level constrained-decoding bitmask generation.
//!
//! This module implements a deterministic, zero-external-dependency pushdown FSM that operates
//! over raw decoded token bytes, supporting multi-character BPE tokens, multi-byte UTF-8
//! codepoints split across tokens, optional `<think>...</think>` reasoning prefixes, and
//! fast first-byte bucketed vocabulary masking.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{Result, THINK_END_TOKEN, Tokenizer, TokenizerError};

/// Maximum vocabulary ID covered by `fill_allowed_mask` (matches `xe_wire::MAX_LOGIT_MASK_VOCAB`).
pub const MAX_MASK_VOCAB: usize = 262_144;
/// Number of `u32` words in a full vocabulary bitmask (`MAX_MASK_VOCAB / 32 = 8192`).
pub const MASK_WORDS: usize = MAX_MASK_VOCAB / 32;
/// Maximum simultaneous parser branches kept alive for `anyOf` / `oneOf` / `enum`.
const MAX_BRANCHES: usize = 64;
/// Maximum JSON Schema nesting / `$ref` expansion depth.
const MAX_SCHEMA_DEPTH: usize = 32;

/// Parsed and validated OpenAI `response_format` specification.
#[derive(Debug, Clone, PartialEq)]
pub enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema(JsonSchemaConfig),
}

/// Validated `response_format.json_schema` payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonSchemaConfig {
    pub name: String,
    pub description: Option<String>,
    pub schema: Value,
    pub strict: Option<bool>,
}

/// Parse and validate an OpenAI `response_format` JSON value.
///
/// Supports:
/// - `{"type": "text"}`
/// - `{"type": "json_object"}`
/// - `{"type": "json_schema", "json_schema": {"name": "...", "schema": {...}, ...}}`
///
/// Unknown fields, unsupported `type` values, or unsupported JSON Schema keywords are
/// explicitly rejected with [`TokenizerError::Invalid`] or [`TokenizerError::Unsupported`].
pub fn parse_response_format(
    value: &Value,
) -> Result<(ResponseFormat, Option<CompiledJsonSchema>)> {
    let obj = value.as_object().ok_or_else(|| {
        TokenizerError::Invalid("response_format must be a JSON object".to_owned())
    })?;
    let kind = obj.get("type").and_then(Value::as_str).ok_or_else(|| {
        TokenizerError::Invalid("response_format.type must be a non-empty string".to_owned())
    })?;

    for key in obj.keys() {
        match (kind, key.as_str()) {
            (_, "type") => {}
            ("json_schema", "json_schema") => {}
            _ => {
                return Err(TokenizerError::Invalid(format!(
                    "unsupported response_format field `{key}` for type `{kind}`"
                )));
            }
        }
    }

    match kind {
        "text" => Ok((ResponseFormat::Text, None)),
        "json_object" => {
            let compiled = CompiledJsonSchema::any_object();
            Ok((ResponseFormat::JsonObject, Some(compiled)))
        }
        "json_schema" => {
            let js_val = obj.get("json_schema").ok_or_else(|| {
                TokenizerError::Invalid(
                    "response_format.json_schema is required when type is `json_schema`".to_owned(),
                )
            })?;
            let js_obj = js_val.as_object().ok_or_else(|| {
                TokenizerError::Invalid(
                    "response_format.json_schema must be a JSON object".to_owned(),
                )
            })?;
            for key in js_obj.keys() {
                if !matches!(key.as_str(), "name" | "description" | "schema" | "strict") {
                    return Err(TokenizerError::Invalid(format!(
                        "unsupported response_format.json_schema field `{key}`"
                    )));
                }
            }
            let name = js_obj
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    TokenizerError::Invalid(
                        "response_format.json_schema.name must be a non-empty string".to_owned(),
                    )
                })?
                .to_owned();
            let description = match js_obj.get("description") {
                None | Some(Value::Null) => None,
                Some(Value::String(s)) => Some(s.clone()),
                Some(_) => {
                    return Err(TokenizerError::Invalid(
                        "response_format.json_schema.description must be a string".to_owned(),
                    ));
                }
            };
            let strict = match js_obj.get("strict") {
                None | Some(Value::Null) => None,
                Some(Value::Bool(b)) => Some(*b),
                Some(_) => {
                    return Err(TokenizerError::Invalid(
                        "response_format.json_schema.strict must be a boolean".to_owned(),
                    ));
                }
            };
            let schema = js_obj
                .get("schema")
                .ok_or_else(|| {
                    TokenizerError::Invalid(
                        "response_format.json_schema.schema is required".to_owned(),
                    )
                })?
                .clone();
            if !schema.is_object() {
                return Err(TokenizerError::Invalid(
                    "response_format.json_schema.schema must be a JSON object".to_owned(),
                ));
            }
            let compiled = CompiledJsonSchema::compile(&schema)?;
            Ok((
                ResponseFormat::JsonSchema(JsonSchemaConfig {
                    name,
                    description,
                    schema,
                    strict,
                }),
                Some(compiled),
            ))
        }
        other => Err(TokenizerError::Unsupported(format!(
            "unsupported response_format.type `{other}` (supported: `text`, `json_object`, `json_schema`)"
        ))),
    }
}

/// Additional-properties policy for an object schema node.
#[derive(Debug, Clone, PartialEq, Eq)]
enum AdditionalProps {
    False,
    Any,
    Schema(usize),
}

/// Compiled JSON Schema IR node stored inside [`CompiledJsonSchema`].
#[derive(Debug, Clone, PartialEq)]
enum SchemaNode {
    Any,
    Null,
    Boolean,
    Integer,
    Number,
    String,
    ExactLiteral(Arc<[u8]>),
    ExactString(Arc<[u8]>),
    Object {
        properties: BTreeMap<String, usize>,
        required: Vec<String>,
        additional_properties: AdditionalProps,
    },
    Array {
        items: Option<usize>,
        min_items: usize,
        max_items: Option<usize>,
    },
    AnyOf(Vec<usize>),
}

/// Maximum cached `(vocab_ptr, parser_branches) -> full vocabulary bitmask` entries per schema.
const MAX_CACHED_STATE_MASKS: usize = 512;
/// Maximum total estimated bytes (key metadata + bitmask payloads) retained in a schema's mask cache.
const MAX_MASK_CACHE_BYTES_PER_SCHEMA: usize = 8 * 1024 * 1024;

type StateMaskCacheKey = (usize, Vec<ParserBranch>);
type StateMaskCacheMap = HashMap<StateMaskCacheKey, Arc<[u32; MASK_WORDS]>>;

#[derive(Default)]
struct StateMaskCache {
    entries: StateMaskCacheMap,
    total_bytes: usize,
}

fn static_literal_arc(slot: &'static OnceLock<Arc<[u8]>>, bytes: &'static [u8]) -> Arc<[u8]> {
    Arc::clone(slot.get_or_init(|| Arc::from(bytes)))
}

fn literal_null_arc() -> Arc<[u8]> {
    static CELL: OnceLock<Arc<[u8]>> = OnceLock::new();
    static_literal_arc(&CELL, b"null")
}

fn literal_true_arc() -> Arc<[u8]> {
    static CELL: OnceLock<Arc<[u8]>> = OnceLock::new();
    static_literal_arc(&CELL, b"true")
}

fn literal_false_arc() -> Arc<[u8]> {
    static CELL: OnceLock<Arc<[u8]>> = OnceLock::new();
    static_literal_arc(&CELL, b"false")
}

/// Validated, self-contained JSON Schema graph ready for incremental constrained decoding.
#[derive(Clone)]
pub struct CompiledJsonSchema {
    nodes: Vec<SchemaNode>,
    root: usize,
    mask_cache: Arc<Mutex<StateMaskCache>>,
}

impl std::fmt::Debug for CompiledJsonSchema {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledJsonSchema")
            .field("nodes", &self.nodes)
            .field("root", &self.root)
            .finish()
    }
}

impl PartialEq for CompiledJsonSchema {
    fn eq(&self, other: &Self) -> bool {
        self.root == other.root && self.nodes == other.nodes
    }
}

mod compiler;
mod parser;
#[cfg(test)]
use compiler::value_matches_type_decl;
use parser::*;

/// Lexicographically sorted bucket entry storing `tid` and its longest common byte prefix length
/// (`lcp >= 1` for `i > 0`) with the immediately preceding token in the same `first_byte` bucket.
#[derive(Clone, Copy)]
struct SortedBucketToken {
    tid: u32,
    lcp: u16,
}

/// Maximum interned [`CompiledJsonSchema`] graphs retained per [`VocabConstraintIndex`].
const MAX_INTERNED_SCHEMAS: usize = 64;

/// Precomputed per-tokenizer byte & first-byte bucket index for constrained decoding.
pub struct VocabConstraintIndex {
    vocab_len: usize,
    token_bytes: Vec<Vec<u8>>,
    eos_ids: Vec<u32>,
    think_end_ids: Vec<u32>,
    sorted_buckets: Box<[Vec<SortedBucketToken>; 256]>,
    /// Precomputed bitmask of tokens safe to emit inside an unconstrained JSON string body
    /// (non-special, non-empty, valid ASCII/UTF-8, no control bytes `0x00..=0x1F`, no `"`, no `\`).
    safe_plain_string_mask: Vec<u32>,
    /// Cross-request interned schemas so concurrent requests with identical `response_format`
    /// share one `Arc<CompiledJsonSchema>` and its `mask_cache` (`O(1)` bitmask reuse).
    interned_schemas: Mutex<Vec<Arc<CompiledJsonSchema>>>,
}

impl std::fmt::Debug for VocabConstraintIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VocabConstraintIndex")
            .field("vocab_len", &self.vocab_len)
            .field("eos_ids", &self.eos_ids)
            .finish_non_exhaustive()
    }
}

impl VocabConstraintIndex {
    /// Build the vocabulary index once from a loaded [`Tokenizer`].
    pub fn build(tokenizer: &Tokenizer) -> Self {
        let vocab_len = tokenizer.vocab_size().min(MAX_MASK_VOCAB);
        let eos_ids: Vec<u32> = tokenizer
            .eos_token_ids()
            .iter()
            .copied()
            .filter(|&id| (id as usize) < vocab_len)
            .collect();
        let mut think_end_ids = Vec::new();
        if let Some(id) = tokenizer.token_to_id(THINK_END_TOKEN)
            && (id as usize) < vocab_len
        {
            think_end_ids.push(id);
        }
        let mut token_bytes = Vec::with_capacity(vocab_len);
        let mut first_byte_buckets: Box<[Vec<u32>; 256]> =
            Box::new(std::array::from_fn(|_| Vec::new()));
        let mut safe_plain_string_mask = vec![0u32; MASK_WORDS];

        for id in 0..vocab_len {
            let tid = id as u32;
            if tokenizer.is_special_token(tid) {
                token_bytes.push(Vec::new());
                continue;
            }
            let (_text, bytes) = tokenizer.decode_single_token(tid);
            if let Some(&first) = bytes.first() {
                first_byte_buckets[first as usize].push(tid);
                if is_safe_plain_json_string_bytes(&bytes) {
                    safe_plain_string_mask[id >> 5] |= 1u32 << (id & 31);
                }
            }
            token_bytes.push(bytes);
        }

        let sorted_buckets: Box<[Vec<SortedBucketToken>; 256]> =
            Box::new(std::array::from_fn(|b| {
                let mut tids = first_byte_buckets[b].clone();
                tids.sort_by(|&a, &c| {
                    token_bytes[a as usize]
                        .cmp(&token_bytes[c as usize])
                        .then_with(|| a.cmp(&c))
                });
                let mut entries = Vec::with_capacity(tids.len());
                for (i, &tid) in tids.iter().enumerate() {
                    let lcp = if i == 0 {
                        0u16
                    } else {
                        let prev = &token_bytes[tids[i - 1] as usize];
                        let curr = &token_bytes[tid as usize];
                        prev.iter()
                            .zip(curr.iter())
                            .take_while(|(x, y)| x == y)
                            .count()
                            .min(usize::from(u16::MAX)) as u16
                    };
                    entries.push(SortedBucketToken { tid, lcp });
                }
                entries
            }));

        Self {
            vocab_len,
            token_bytes,
            eos_ids,
            think_end_ids,
            sorted_buckets,
            safe_plain_string_mask,
            interned_schemas: Mutex::new(Vec::new()),
        }
    }

    /// Intern `compiled` so concurrent/repeated requests with an identical JSON Schema graph
    /// share the same [`CompiledJsonSchema`] and its precomputed parser-state bitmask cache.
    pub fn intern_schema(&self, compiled: CompiledJsonSchema) -> Arc<CompiledJsonSchema> {
        let mut guard = self
            .interned_schemas
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(existing) = guard.iter().find(|entry| entry.as_ref() == &compiled) {
            return Arc::clone(existing);
        }
        if guard.len() >= MAX_INTERNED_SCHEMAS {
            guard.remove(0);
        }
        let shared = Arc::new(compiled);
        guard.push(Arc::clone(&shared));
        shared
    }

    /// Raw decoded bytes for `token_id`, or `&[]` if special/out-of-range.
    #[inline]
    pub fn bytes_for(&self, token_id: u32) -> &[u8] {
        self.token_bytes
            .get(token_id as usize)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    #[inline]
    pub fn vocab_len(&self) -> usize {
        self.vocab_len
    }
}

fn estimate_mask_cache_entry_bytes(branches: &[ParserBranch]) -> usize {
    let mut bytes = std::mem::size_of::<StateMaskCacheKey>()
        + std::mem::size_of::<Arc<[u32; MASK_WORDS]>>()
        + MASK_WORDS * std::mem::size_of::<u32>()
        + std::mem::size_of_val(branches);
    for branch in branches {
        bytes = bytes.saturating_add(std::mem::size_of_val(branch.stack.as_slice()));
        for frame in &branch.stack {
            if let Frame::InObject {
                seen_keys, phase, ..
            } = frame
            {
                bytes = bytes.saturating_add(std::mem::size_of_val(seen_keys.as_slice()));
                for k in seen_keys {
                    bytes = bytes.saturating_add(k.len());
                }
                match phase {
                    ObjectPhase::InKey { buf, .. } => {
                        bytes = bytes.saturating_add(buf.len());
                    }
                    ObjectPhase::AfterKey { key } => {
                        bytes = bytes.saturating_add(key.len());
                    }
                    ObjectPhase::AfterOpen | ObjectPhase::AfterValue | ObjectPhase::AfterComma => {}
                }
            }
        }
    }
    bytes
}

fn is_safe_plain_json_string_bytes(bytes: &[u8]) -> bool {
    if bytes.is_empty() || std::str::from_utf8(bytes).is_err() {
        return false;
    }
    bytes.iter().all(|&b| b >= 0x20 && b != b'"' && b != b'\\')
}

// ---------------------------------------------------------------------------
// Incremental byte-level JSON / JSON Schema pushdown automaton
// ---------------------------------------------------------------------------

/// Stateful per-request structured-output constraint (JSON object / JSON Schema).
///
/// Tracks optional `<think>...</think>` reasoning prefixes before activating JSON
/// masking, advances on every sampled token, and writes `u32` vocabulary bitmasks.
#[derive(Debug, Clone)]
pub struct StructuredOutputConstraint {
    schema: Arc<CompiledJsonSchema>,
    vocab: Arc<VocabConstraintIndex>,
    branches: Vec<ParserBranch>,
    waiting_for_think_end: bool,
    think_tail: Vec<u8>,
}

impl StructuredOutputConstraint {
    /// Create a new structured-output constraint for a single request.
    ///
    /// When `wait_for_think_end` is `true`, tokens are unconstrained until `</think>`
    /// has been emitted, after which the JSON/Schema constraint activates immediately.
    pub fn new(
        schema: Arc<CompiledJsonSchema>,
        vocab: Arc<VocabConstraintIndex>,
        wait_for_think_end: bool,
    ) -> Self {
        let mut branches = Vec::new();
        ParserBranch::new(schema.root).expand_expect(&schema, &mut branches);
        Self {
            schema,
            vocab,
            branches,
            waiting_for_think_end: wait_for_think_end,
            think_tail: Vec::new(),
        }
    }

    /// Returns `true` if the current JSON state is complete and may terminate with EOS.
    pub fn can_finish(&self) -> bool {
        !self.waiting_for_think_end && self.branches.iter().any(ParserBranch::can_finish)
    }

    /// Returns `true` if at least one parser branch is alive.
    pub fn is_alive(&self) -> bool {
        self.waiting_for_think_end || !self.branches.is_empty()
    }

    /// Feed raw bytes directly into the JSON FSM (useful for tests and post-`</think>` tails).
    pub fn advance_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.branches = step_branches(&self.branches, b, &self.schema);
            if self.branches.is_empty() {
                break;
            }
        }
    }

    /// Advance the constraint after the worker sampled `token_id`.
    pub fn advance_token(&mut self, token_id: u32) {
        if self.waiting_for_think_end {
            if self.vocab.think_end_ids.contains(&token_id) {
                self.waiting_for_think_end = false;
                self.think_tail.clear();
                return;
            }
            let bytes = self.vocab.bytes_for(token_id);
            self.think_tail.extend_from_slice(bytes);
            let marker = THINK_END_TOKEN.as_bytes();
            if let Some(pos) = find_subslice(&self.think_tail, marker) {
                let after = self.think_tail[pos + marker.len()..].to_vec();
                self.waiting_for_think_end = false;
                self.think_tail.clear();
                self.advance_bytes(&after);
            } else if self.think_tail.len() > marker.len() {
                let drain = self.think_tail.len() - marker.len();
                self.think_tail.drain(..drain);
            }
            return;
        }
        if self.vocab.eos_ids.contains(&token_id) {
            return;
        }
        let bytes = self.vocab.bytes_for(token_id).to_vec();
        self.advance_bytes(&bytes);
    }

    /// Compute the allowed-token bitmask for the next decode step.
    ///
    /// Returns `false` if this step is currently unconstrained (e.g., while inside
    /// `<think>...</think>`), or `true` after writing `bitmask` (length >= [`MASK_WORDS`]).
    pub fn fill_allowed_mask(&self, bitmask: &mut [u32]) -> bool {
        if self.waiting_for_think_end {
            return false;
        }
        let words = bitmask.len().min(MASK_WORDS);
        if words == 0 {
            return true;
        }

        if self.branches.is_empty() {
            bitmask[..words].fill(0);
            // Fallback: allow EOS so the request terminates cleanly instead of stalling.
            for &eos in &self.vocab.eos_ids {
                let idx = eos as usize;
                if (idx >> 5) < words {
                    bitmask[idx >> 5] |= 1u32 << (idx & 31);
                }
            }
            return true;
        }

        let vocab_key = Arc::as_ptr(&self.vocab) as usize;
        if let Ok(guard) = self.schema.mask_cache.lock()
            && let Some(cached) = guard.entries.get(&(vocab_key, self.branches.clone()))
        {
            bitmask[..words].copy_from_slice(&cached[..words]);
            return true;
        }

        let full = self.compute_full_allowed_mask();
        bitmask[..words].copy_from_slice(&full[..words]);

        let entry_bytes = estimate_mask_cache_entry_bytes(&self.branches);
        if entry_bytes <= MAX_MASK_CACHE_BYTES_PER_SCHEMA
            && let Ok(mut guard) = self.schema.mask_cache.lock()
        {
            if guard.entries.len() >= MAX_CACHED_STATE_MASKS
                || guard.total_bytes.saturating_add(entry_bytes) > MAX_MASK_CACHE_BYTES_PER_SCHEMA
            {
                guard.entries.clear();
                guard.total_bytes = 0;
            }
            let key = (vocab_key, self.branches.clone());
            if guard.entries.insert(key, Arc::new(full)).is_none() {
                guard.total_bytes = guard.total_bytes.saturating_add(entry_bytes);
            }
        }

        true
    }

    fn compute_full_allowed_mask(&self) -> [u32; MASK_WORDS] {
        let mut full = [0u32; MASK_WORDS];

        // Fast path: if any branch is in an unconstrained plain string body, OR the
        // precomputed safe plain-string bitmask in O(MASK_WORDS) (~2 µs).
        let has_plain_string = self
            .branches
            .iter()
            .any(ParserBranch::is_unconstrained_plain_string);
        if has_plain_string {
            for (dst, &src) in full
                .iter_mut()
                .zip(self.vocab.safe_plain_string_mask.iter())
            {
                *dst |= src;
            }
        }

        let mut allowed_first = [false; 256];
        for branch in &self.branches {
            branch.mark_allowed_first_bytes(&self.schema, &mut allowed_first);
        }

        let mut depth_states: Vec<Vec<ParserBranch>> = Vec::with_capacity(32);
        for (first_byte, &is_allowed) in allowed_first.iter().enumerate() {
            if !is_allowed {
                continue;
            }
            let bucket = &self.vocab.sorted_buckets[first_byte];
            if bucket.is_empty() {
                continue;
            }
            let d1 = step_branches(&self.branches, first_byte as u8, &self.schema);
            if d1.is_empty() {
                continue;
            }

            depth_states.clear();
            depth_states.push(Vec::new());
            depth_states.push(d1);
            let mut valid_depth = 1usize;
            let mut dead_depth: Option<usize> = None;
            let first_arr = [first_byte as u8];
            let mut last_bytes: &[u8] = &first_arr;
            let mut prev_was_skipped = true;

            for entry in bucket {
                let idx = entry.tid as usize;
                let word = idx >> 5;
                if word >= MASK_WORDS {
                    prev_was_skipped = true;
                    continue;
                }
                let bit = 1u32 << (idx & 31);
                if (full[word] & bit) != 0 {
                    prev_was_skipped = true;
                    continue;
                }
                let bytes = &self.vocab.token_bytes[idx];
                let common = if prev_was_skipped {
                    last_bytes
                        .iter()
                        .zip(bytes.iter())
                        .take_while(|(x, y)| x == y)
                        .count()
                } else {
                    usize::from(entry.lcp)
                };
                prev_was_skipped = false;

                if let Some(dd) = dead_depth {
                    if common >= dd {
                        last_bytes = bytes;
                        continue;
                    }
                    dead_depth = None;
                }

                let keep_depth = common.min(valid_depth);
                valid_depth = keep_depth;
                depth_states.truncate(valid_depth + 1);
                last_bytes = bytes;

                for &byte_val in &bytes[valid_depth..] {
                    let next_b = step_branches(&depth_states[valid_depth], byte_val, &self.schema);
                    if next_b.is_empty() {
                        dead_depth = Some(valid_depth + 1);
                        break;
                    }
                    depth_states.push(next_b);
                    valid_depth += 1;
                }

                if dead_depth.is_none() {
                    full[word] |= bit;
                }
            }
        }

        if self.can_finish() {
            for &eos in &self.vocab.eos_ids {
                let idx = eos as usize;
                if (idx >> 5) < MASK_WORDS {
                    full[idx >> 5] |= 1u32 << (idx & 31);
                }
            }
        }

        full
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn step_branches(
    branches: &[ParserBranch],
    byte: u8,
    schema: &CompiledJsonSchema,
) -> Vec<ParserBranch> {
    let mut next = Vec::with_capacity(branches.len().saturating_mul(2).min(MAX_BRANCHES));
    for branch in branches {
        branch.clone().step_byte(byte, schema, &mut next);
        if next.len() >= MAX_BRANCHES {
            break;
        }
    }
    if next.is_empty() {
        return Vec::new();
    }
    // Deduplicate surviving branches directly via `ParserBranch: Eq + Hash` (zero string formatting).
    let mut deduped = Vec::with_capacity(next.len().min(MAX_BRANCHES));
    let mut seen_large: Option<HashSet<ParserBranch>> = None;
    let mut expanded = Vec::with_capacity(4);
    for b in next {
        expanded.clear();
        b.expand_expect(schema, &mut expanded);
        for eb in expanded.drain(..) {
            let is_new = if let Some(ref mut set) = seen_large {
                set.insert(eb.clone())
            } else if deduped.len() < 8 {
                !deduped.contains(&eb)
            } else {
                let mut set: HashSet<ParserBranch> = deduped.iter().cloned().collect();
                let inserted = set.insert(eb.clone());
                seen_large = Some(set);
                inserted
            };
            if is_new {
                deduped.push(eb);
                if deduped.len() >= MAX_BRANCHES {
                    return deduped;
                }
            }
        }
    }
    deduped
}

#[cfg(test)]
fn branches_accept_bytes(
    branches: &[ParserBranch],
    bytes: &[u8],
    schema: &CompiledJsonSchema,
) -> bool {
    if bytes.is_empty() {
        return false;
    }
    // Single-byte fast path avoids cloning/allocating intermediate vectors for most tokens.
    if bytes.len() == 1 {
        let b = bytes[0];
        let mut tmp = Vec::with_capacity(2);
        for branch in branches {
            tmp.clear();
            branch.clone().step_byte(b, schema, &mut tmp);
            if !tmp.is_empty() {
                return true;
            }
        }
        return false;
    }

    let mut cur: Vec<ParserBranch> = branches.to_vec();
    for &b in bytes {
        cur = step_branches(&cur, b, schema);
        if cur.is_empty() {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests;
