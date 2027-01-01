// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! Practical `vllm` / `vllm-ascend` CLI compatibility layer and startup summary formatting.
//!
//! Lives purely in the Rust CLI parser with zero runtime dependency on `vllm`.
//! Policies:
//! - Alias only flags whose semantics genuinely match `xengine serve`.
//! - Reject conflicting alias/canonical pairs explicitly instead of silently overwriting.
//! - Fail closed with actionable migration hints for flags without a clean semantic equivalent.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::de::{self, Deserializer, MapAccess, Visitor};
use serde_json::Value;
use xe_scheduler::SpeculativeMethod;

use super::cli::{ServeArgs, is_qwen4_exp_dir};

const SPECULATIVE_CONFIG_SUPPORTED_KEYS: &str =
    "method, num_speculative_tokens, prompt_lookup_max, prompt_lookup_min";

/// Map a known boolean flag to its canonical `(flag, value)` pair.
pub(super) fn canonical_bool_flag(flag: &str) -> Option<(&'static str, &'static str)> {
    match flag {
        "--enable-prefix-caching" => Some(("--enable-prefix-caching", "true")),
        "--no-enable-prefix-caching" => Some(("--enable-prefix-caching", "false")),
        "--allow-remote-metrics" => Some(("--allow-remote-metrics", "true")),
        "--no-allow-remote-metrics" => Some(("--allow-remote-metrics", "false")),
        "--dynamic-prefill-budget" => Some(("--dynamic-prefill-budget", "true")),
        "--no-dynamic-prefill-budget" => Some(("--dynamic-prefill-budget", "false")),
        "--spec-mixed-prefill" => Some(("--spec-mixed-prefill", "true")),
        "--spec-greedy-only" => Some(("--spec-greedy-only", "true")),
        "--disable-vision" => Some(("--disable-vision", "true")),
        "--no-disable-vision" => Some(("--disable-vision", "false")),
        "--enable-hot-reload" => Some(("--enable-hot-reload", "true")),
        "--no-enable-hot-reload" => Some(("--enable-hot-reload", "false")),
        "--enable-sleep-mode" => Some(("--enable-sleep-mode", "true")),
        "--no-enable-sleep-mode" => Some(("--enable-sleep-mode", "false")),
        "--multi-tenant" => Some(("--multi-tenant", "true")),
        "--no-multi-tenant" => Some(("--multi-tenant", "false")),
        _ => None,
    }
}

/// Map a vLLM-compatible value flag alias to its canonical `xengine serve` flag.
pub(super) fn canonical_value_alias(flag: &str) -> Option<&'static str> {
    match flag {
        "--model" => Some("--model-dir"),
        "--tensor-parallel-size" | "-tp" => Some("--world-size"),
        "--max-num-seqs" => Some("--max-seqs"),
        "--max-num-batched-tokens" => Some("--max-step-tokens"),
        "--block-size" => Some("--page-block-tokens"),
        _ => None,
    }
}

/// Return true if `token` is a known vLLM compatibility flag name (value alias or JSON shim).
pub(super) fn is_vllm_compat_flag(token: &str) -> bool {
    let flag_name = split_inline_flag(token).map_or(token, |(name, _)| name);
    flag_name == "--speculative-config" || canonical_value_alias(flag_name).is_some()
}

/// Split `--flag=value` or `-tp=value` into `(flag, value)` on the first `=`.
pub(super) fn split_inline_flag(token: &str) -> Option<(&str, &str)> {
    if !token.starts_with('-') {
        return None;
    }
    let (name, value) = token.split_once('=')?;
    if name.starts_with("--") || name == "-tp" || name == "-ep" || name == "-pp" || name == "-dp" {
        Some((name, value))
    } else {
        None
    }
}

/// Format an unknown-option error with an actionable XEngine migration hint for common vLLM flags.
pub(super) fn unknown_option_error(flag: &str) -> String {
    let base = format!("unknown option `{flag}` for `serve`");
    match vllm_migration_hint(flag) {
        Some(hint) => format!("{base}; hint: {hint}"),
        None => base,
    }
}

fn vllm_migration_hint(flag: &str) -> Option<&'static str> {
    match flag {
        "--compilation-config" => Some(
            "XEngine manages CUDA/NPU Graphs internally without vLLM JSON compilation configs (on Ascend, control NPUGraph capture via `XENGINE_ASCEND_ENABLE_NPUGRAPH=1|0`)",
        ),
        "--enforce-eager" => Some(
            "XEngine does not accept `--enforce-eager`; use `XENGINE_ASCEND_ENABLE_NPUGRAPH=0` on Ascend or `XENGINE_DISABLE_VERIFY_GRAPHS=1` / `XENGINE_DISABLE_DRAFT_GRAPHS=1` for graph diagnostics",
        ),
        "--quantization" | "-q" => Some(
            "XEngine auto-detects pre-quantized checkpoints from `config.json`; on Ascend select MoE precision via `XENGINE_ASCEND_MOE_BACKEND=auto|mix_w8a8|grouped_matmul|eager_bf16`",
        ),
        "--enable-expert-parallel" | "-ep" => Some(
            "XEngine enables TP/EP automatically from `--world-size` and `--attention-dp-width`; remove `--enable-expert-parallel`",
        ),
        "--dtype" => Some(
            "XEngine infers model weight dtype from checkpoint `config.json` (use `--kv-cache-dtype` for KV cache dtype and `XENGINE_ASCEND_MOE_BACKEND=grouped_matmul` for pure BF16 MoE on Ascend)",
        ),
        "--trust-remote-code" => Some(
            "XEngine uses native Rust/Python model runners and never executes remote checkpoint Python code; remove `--trust-remote-code`",
        ),
        "--pipeline-parallel-size" | "-pp" => {
            Some("set `XENGINE_PIPELINE_PARALLEL_SIZE=<N>` instead")
        }
        "--data-parallel-size" | "-dp" => {
            Some("use `--attention-dp-width <N>` (or `XENGINE_ASCEND_DP_SIZE=<N>` on Ascend)")
        }
        "--swap-space" => Some("use `--dram-kv-blocks <N>` for host DRAM KV offloading"),
        "--enable-chunked-prefill"
        | "--no-enable-chunked-prefill"
        | "--max-num-partial-prefills" => Some(
            "XEngine uses chunked prefill natively; tune chunking with `--max-prefill-chunk` and `--max-step-tokens`",
        ),
        "--disable-log-requests" | "--disable-log-stats" => {
            Some("unsupported in `xengine serve`; remove the flag")
        }
        _ => None,
    }
}

/// Insert a canonical flag value while rejecting conflicts across distinct aliases.
pub(super) fn insert_with_alias_check(
    values: &mut BTreeMap<String, String>,
    sources: &mut BTreeMap<String, String>,
    canonical_flag: &str,
    source_flag: &str,
    value: String,
) -> Result<(), String> {
    if let Some(prev_source) = sources.get(canonical_flag)
        && prev_source != source_flag
    {
        return Err(format!(
            "conflicting options `{prev_source}` and `{source_flag}` both set `{canonical_flag}`; pass only one"
        ));
    }
    sources.insert(canonical_flag.to_owned(), source_flag.to_owned());
    values.insert(canonical_flag.to_owned(), value);
    Ok(())
}

struct ParsedSpeculativeConfig {
    method: String,
    num_speculative_tokens: Option<u64>,
    prompt_lookup_max: Option<u64>,
    prompt_lookup_min: Option<u64>,
}

impl<'de> serde::Deserialize<'de> for ParsedSpeculativeConfig {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct SpecConfigVisitor;

        impl<'de> Visitor<'de> for SpecConfigVisitor {
            type Value = ParsedSpeculativeConfig;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON object for --speculative-config")
            }

            fn visit_map<M>(self, mut map: M) -> Result<Self::Value, M::Error>
            where
                M: MapAccess<'de>,
            {
                let mut seen: BTreeSet<String> = BTreeSet::new();
                let mut method_value: Option<String> = None;
                let mut num_tokens_value: Option<u64> = None;
                let mut lookup_max_value: Option<u64> = None;
                let mut lookup_min_value: Option<u64> = None;

                while let Some(key) = map.next_key::<String>()? {
                    if !seen.insert(key.clone()) {
                        return Err(de::Error::custom(format!(
                            "duplicate key `{key}` in --speculative-config"
                        )));
                    }
                    let val: Value = map.next_value()?;
                    match key.as_str() {
                        "method" => {
                            let Some(method_str) = val.as_str() else {
                                return Err(de::Error::custom(
                                    "`method` in --speculative-config must be a string",
                                ));
                            };
                            let normalized = method_str.trim().to_ascii_lowercase();
                            if normalized.is_empty() {
                                return Err(de::Error::custom(
                                    "`method` in --speculative-config must not be empty",
                                ));
                            }
                            method_value = Some(normalized);
                        }
                        "num_speculative_tokens" => {
                            let Some(n) = val.as_u64() else {
                                return Err(de::Error::custom(
                                    "`num_speculative_tokens` in --speculative-config must be a non-negative integer",
                                ));
                            };
                            num_tokens_value = Some(n);
                        }
                        "prompt_lookup_max" => {
                            let Some(n) = val.as_u64() else {
                                return Err(de::Error::custom(
                                    "`prompt_lookup_max` in --speculative-config must be a non-negative integer",
                                ));
                            };
                            lookup_max_value = Some(n);
                        }
                        "prompt_lookup_min" => {
                            let Some(n) = val.as_u64() else {
                                return Err(de::Error::custom(
                                    "`prompt_lookup_min` in --speculative-config must be a non-negative integer",
                                ));
                            };
                            lookup_min_value = Some(n);
                        }
                        other => {
                            return Err(de::Error::custom(format!(
                                "unsupported key `{other}` in --speculative-config; supported keys are: {SPECULATIVE_CONFIG_SUPPORTED_KEYS}"
                            )));
                        }
                    }
                }

                if seen.is_empty() {
                    return Err(de::Error::custom(format!(
                        "--speculative-config must specify at least `method` (supported keys: {SPECULATIVE_CONFIG_SUPPORTED_KEYS})"
                    )));
                }
                let Some(method) = method_value else {
                    return Err(de::Error::custom(format!(
                        "--speculative-config requires a `method` key (supported keys: {SPECULATIVE_CONFIG_SUPPORTED_KEYS})"
                    )));
                };
                Ok(ParsedSpeculativeConfig {
                    method,
                    num_speculative_tokens: num_tokens_value,
                    prompt_lookup_max: lookup_max_value,
                    prompt_lookup_min: lookup_min_value,
                })
            }
        }

        deserializer.deserialize_any(SpecConfigVisitor)
    }
}

/// Parse vLLM `--speculative-config '<JSON>'` into canonical XEngine speculative flags.
pub(super) fn apply_speculative_config_json(
    raw: &str,
    values: &mut BTreeMap<String, String>,
    sources: &mut BTreeMap<String, String>,
) -> Result<(), String> {
    if sources.values().any(|src| src == "--speculative-config") {
        return Err("duplicate option `--speculative-config`; pass only one".to_owned());
    }
    let parsed: ParsedSpeculativeConfig = serde_json::from_str(raw)
        .map_err(|err| format!("invalid `--speculative-config`: {err}"))?;

    insert_with_alias_check(
        values,
        sources,
        "--speculative-method",
        "--speculative-config",
        parsed.method,
    )?;
    if let Some(tokens) = parsed.num_speculative_tokens {
        insert_with_alias_check(
            values,
            sources,
            "--num-speculative-tokens",
            "--speculative-config",
            tokens.to_string(),
        )?;
    }
    if let Some(max_n) = parsed.prompt_lookup_max {
        insert_with_alias_check(
            values,
            sources,
            "--prompt-lookup-max",
            "--speculative-config",
            max_n.to_string(),
        )?;
    }
    if let Some(min_n) = parsed.prompt_lookup_min {
        insert_with_alias_check(
            values,
            sources,
            "--prompt-lookup-min",
            "--speculative-config",
            min_n.to_string(),
        )?;
    }
    Ok(())
}

/// Format a concise startup configuration summary (INFO) including resolved speculative mode,
/// batch limits, and (on Ascend) effective MoE precision / runtime env defaults.
pub(super) fn format_serve_startup_summary_with_env(
    args: &ServeArgs,
    env_lookup: impl Fn(&str) -> Option<String>,
) -> String {
    let backend = args.backend_env.as_deref().unwrap_or("auto");
    let spec_method = match args.speculative.method {
        SpeculativeMethod::None => "none",
        SpeculativeMethod::Ngram => "ngram",
        SpeculativeMethod::Mtp => "mtp",
        SpeculativeMethod::Dspark => "dspark",
        SpeculativeMethod::Dfly2 => "dfly2",
    };
    let mut line = format!(
        "xengine_serve_config backend={backend} model={} world_size={} attention_dp_width={} max_model_len={} max_seqs={} max_step_tokens={} max_prefill_chunk={} kv_cache_dtype={} enable_prefix_caching={} spec={spec_method}:{}",
        args.served_model_name,
        args.world_size,
        args.attention_dp_width,
        args.max_model_len,
        args.max_seqs,
        args.max_step_tokens,
        args.max_prefill_chunk,
        args.kv_cache_dtype,
        args.enable_prefix_caching,
        args.speculative.num_speculative_tokens,
    );
    if args.auto_mtp_disabled_reason.is_some() {
        line.push_str(" auto_mtp_fallback=budget_limited");
    }
    if xe_scheduler::is_ascend_backend_name(args.backend_env.as_deref()) {
        let raw_moe = env_lookup("XENGINE_ASCEND_MOE_BACKEND")
            .map(|v| v.trim().to_ascii_lowercase())
            .filter(|v| !v.is_empty());
        let is_prequant = is_prequantized_model_dir(&args.model_dir);
        let moe_label = match raw_moe.as_deref() {
            None | Some("auto") if is_qwen4_exp_dir(&args.model_dir) && !is_prequant => {
                "auto(online_w8a8_on_bf16_qwen4)".to_owned()
            }
            None => "auto".to_owned(),
            Some(explicit) => explicit.to_owned(),
        };
        let hccl_buf = env_lookup("HCCL_BUFFSIZE")
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| "128(default)".to_owned());
        let task_queue = env_lookup("TASK_QUEUE_ENABLE")
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| "1(default)".to_owned());
        let npu_alloc = env_lookup("PYTORCH_NPU_ALLOC_CONF")
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| "expandable_segments:True(default)".to_owned());
        line.push_str(&format!(
            " ascend_moe_backend={moe_label} hccl_buffsize={hccl_buf} task_queue_enable={task_queue} npu_alloc_conf={npu_alloc}"
        ));
    }
    line
}

fn is_prequantized_model_dir(model_dir: &std::path::Path) -> bool {
    if model_dir.join("quant_model_description.json").is_file() {
        return true;
    }
    std::fs::read_to_string(model_dir.join("config.json"))
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .is_some_and(|value| {
            value
                .get("quantization_config")
                .or_else(|| {
                    value
                        .get("text_config")
                        .and_then(|tc| tc.get("quantization_config"))
                })
                .and_then(Value::as_object)
                .is_some_and(|obj| !obj.is_empty())
        })
}
