use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;
use sha2::{Digest, Sha256};
use xe_scheduler::{
    DEFAULT_HEARTBEAT_TIMEOUT, EngineConfig, SpeculativeMethod, WorkerLaunchConfig,
};
use xe_wire::ShmGeometry;

use super::cli::ServeArgs;
use super::version;

/// Runtime identity context used to verify adaptive draft policy artifacts.
#[derive(Debug, Clone, Default)]
pub(crate) struct AdaptivePolicyRuntimeContext {
    pub env_policy_path: Option<String>,
    pub env_approval_registry_path: Option<String>,
    pub env_hardware: Option<String>,
    pub engine_revision: Option<String>,
    pub wheel_sha256: Option<String>,
    pub actual_wheel_path: Option<String>,
    pub actual_wheel_sha256: Option<String>,
    pub auto_probe_wheel_sha256: bool,
}

pub(super) fn probe_runtime_hardware(
    is_ascend_backend: bool,
    is_ascend_950_host: bool,
) -> Option<String> {
    if is_ascend_backend {
        return Some(
            if is_ascend_950_host {
                "Ascend 950PR"
            } else {
                "Ascend 910"
            }
            .to_owned(),
        );
    }
    let entries = std::fs::read_dir("/proc/driver/nvidia/gpus").ok()?;
    let mut gpu_dirs: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|entry| entry.path()))
        .collect();
    gpu_dirs.sort();
    for dir in gpu_dirs {
        let info_path = dir.join("information");
        if let Ok(raw) = std::fs::read_to_string(info_path) {
            for line in raw.lines() {
                if let Some(model) = line.strip_prefix("Model:") {
                    let trimmed = model.trim();
                    if !trimmed.is_empty() {
                        return Some(trimmed.to_owned());
                    }
                }
            }
        }
    }
    None
}

pub(super) fn resolve_runtime_engine_revision() -> String {
    xe_wire::BUILD_GIT_SHA
        .map(str::to_owned)
        .unwrap_or_else(|| version::ENGINE_VERSION.to_owned())
}

pub(super) fn is_hex_sha256(raw: &str) -> bool {
    raw.len() == 64 && raw.bytes().all(|b| b.is_ascii_hexdigit())
}

pub(crate) fn read_pinned_evokernels_sha256(worker_root: &Path) -> Option<String> {
    let raw = std::fs::read_to_string(worker_root.join("third_party/evokernels.sha256")).ok()?;
    let token = raw.split_whitespace().next()?.trim();
    if is_hex_sha256(token) {
        Some(token.to_ascii_lowercase())
    } else {
        None
    }
}

pub(crate) fn compute_wheel_file_sha256(path: &Path) -> Result<String, String> {
    use std::io::Read as _;

    let meta = std::fs::metadata(path).map_err(|err| {
        format!(
            "failed to stat actual loaded wheel artifact `{}`: {err}",
            path.display()
        )
    })?;
    if !meta.is_file() {
        return Err(format!(
            "actual loaded wheel artifact `{}` is not a regular file",
            path.display()
        ));
    }
    if meta.len() == 0 {
        return Err(format!(
            "actual loaded wheel artifact `{}` is empty (0 bytes)",
            path.display()
        ));
    }
    let mut file = std::fs::File::open(path).map_err(|err| {
        format!(
            "failed to open actual loaded wheel artifact `{}`: {err}",
            path.display()
        )
    })?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total_bytes = 0u64;
    loop {
        let n = file.read(&mut buf).map_err(|err| {
            format!(
                "failed to read actual loaded wheel artifact `{}`: {err}",
                path.display()
            )
        })?;
        if n == 0 {
            break;
        }
        total_bytes = total_bytes.saturating_add(n as u64);
        hasher.update(&buf[..n]);
    }
    if total_bytes == 0 {
        return Err(format!(
            "actual loaded wheel artifact `{}` is empty (0 bytes)",
            path.display()
        ));
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(hex, "{byte:02x}");
    }
    Ok(hex)
}

pub(super) fn resolve_actual_wheel_sha256(
    actual_wheel_path: Option<&Path>,
    env_actual_wheel_sha256: Option<&str>,
) -> Result<Option<String>, String> {
    let preverified_sha = match env_actual_wheel_sha256 {
        Some(raw) => {
            if !is_hex_sha256(raw) {
                return Err(format!(
                    "invalid `XENGINE_ACTUAL_WHEEL_SHA256` `{raw}` (expected 64 hex chars)"
                ));
            }
            Some(raw.to_ascii_lowercase())
        }
        None => None,
    };
    if let Some(wheel_path) = actual_wheel_path {
        let computed = compute_wheel_file_sha256(wheel_path)?;
        if let Some(ref preverified) = preverified_sha
            && !computed.eq_ignore_ascii_case(preverified)
        {
            return Err(format!(
                "actual loaded wheel artifact `{}` SHA-256 `{computed}` disagrees with `XENGINE_ACTUAL_WHEEL_SHA256` `{preverified}`",
                wheel_path.display()
            ));
        }
        return Ok(Some(computed));
    }
    // An environment digest can corroborate the artifact but cannot replace it.
    Ok(None)
}

impl ServeArgs {
    /// Resolve `(pages_per_prefix_node, num_recurrent_checkpoints)` for Automatic Prefix Caching.
    pub fn resolved_apc_geometry(&self) -> Result<(usize, u32), String> {
        if !self.enable_prefix_caching {
            return Ok((0, 0));
        }
        if is_deepseek_v41_dir(&self.model_dir) {
            if self.page_block_tokens != 128 {
                return Err(format!(
                    "--enable-prefix-caching on deepseek_v41 requires --page-block-tokens 128 (got {})",
                    self.page_block_tokens
                ));
            }
            Ok((1, 0))
        } else if is_hy4_flash_dir(&self.model_dir) {
            Err(
                "--enable-prefix-caching is not supported on hy_v4_flash (decoupled SWA ring + Indexed MLA pools); omit it or pass --no-enable-prefix-caching"
                    .to_owned(),
            )
        } else {
            let gdn_node_tokens = self.apc_gdn_node_tokens;
            if self.page_block_tokens > gdn_node_tokens
                || gdn_node_tokens % self.page_block_tokens != 0
            {
                return Err(format!(
                    "--enable-prefix-caching on hybrid GDN runner requires --page-block-tokens dividing --apc-gdn-node-tokens {gdn_node_tokens} (got {})",
                    self.page_block_tokens
                ));
            }
            let default_ckpts = match self.world_size {
                1 => 63,
                _ => 255,
            };
            let max_ckpts = std::env::var("XENGINE_APC_RECURRENT_CHECKPOINTS")
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
                .map(|v| v.clamp(1, 255))
                .unwrap_or(default_ckpts);
            Ok((
                (gdn_node_tokens / self.page_block_tokens) as usize,
                max_ckpts,
            ))
        }
    }

    fn decoupled_swa_default_enabled(&self) -> bool {
        is_deepseek_v41_dir(&self.model_dir)
            && (!self.dram_tier.is_enabled() || self.dram_tier.swa_skip_replay_blocks > 0)
            && self.swa_kv_pages_env != Some(0)
    }

    pub fn resolved_num_kv_pages(&self) -> u32 {
        self.num_kv_pages.unwrap_or_else(|| {
            let base = if is_deepseek_v41_dir(&self.model_dir) {
                if self.world_size <= 4 {
                    if self.decoupled_swa_default_enabled() {
                        2_048.0
                    } else {
                        1_024.0
                    }
                } else if self.decoupled_swa_default_enabled() {
                    10_240.0
                } else if self.speculative.method == SpeculativeMethod::Dspark {
                    2_560.0
                } else {
                    4_096.0
                }
            } else if is_hy4_flash_dir(&self.model_dir) {
                4_096.0
            } else if self
                .backend_env
                .as_deref()
                .is_some_and(|b| matches!(b, "sail" | "ppu"))
            {
                match self.world_size {
                    1 => 4_096.0,
                    2 => {
                        if self.disable_vision {
                            229_376.0
                        } else {
                            196_608.0
                        }
                    }
                    _ => 262_144.0,
                }
            } else {
                let generic = match self.world_size {
                    1 => 4_096.0,
                    2 => 16_384.0,
                    4 => 32_768.0,
                    _ => 49_152.0,
                };
                // A replicated BF16 vision tower (Qwen4/Qwen3.8 ViT, ~0.8 GiB per rank) is
                // resident for the life of the process, so reserve 1/12 of the default KV pool
                // for it. Calibrated on 8-die Ascend 910C Qwen3.8-Flash-Next TP=8: 49,152 pages
                // OOM at 32 concurrent text requests with vision loaded, 45,056 restores the
                // text-only HBM headroom.
                if !self.disable_vision && model_has_vision_tower(&self.model_dir) {
                    generic - generic / VISION_KV_RESERVE_DIVISOR
                } else {
                    generic
                }
            };
            let scaled = (self.gpu_memory_utilization / 0.95) * base;
            (scaled.round() as u32).max(128)
        })
    }

    /// Resolved decoupled SWA 128-token KV page count for DeepSeek-V4.1 (`0` = disabled / uniform).
    pub fn resolved_swa_kv_pages(&self) -> usize {
        if !is_deepseek_v41_dir(&self.model_dir) {
            return 0;
        }
        let num_kv = self.resolved_num_kv_pages() as usize;
        if let Some(explicit) = self.swa_kv_pages_env {
            return if explicit > 0 && explicit < num_kv {
                explicit
            } else {
                0
            };
        }
        if self.dram_tier.is_enabled() && self.dram_tier.swa_skip_replay_blocks == 0 {
            return 0;
        }
        let base_swa = if self.speculative.method == SpeculativeMethod::Dspark {
            1_536.0
        } else {
            2_048.0
        };
        let min_active = 2 * self.max_seqs as usize + 128;
        let scaled = ((self.gpu_memory_utilization / 0.95) * base_swa).round() as usize;
        let swa = scaled.max(min_active);
        if swa < num_kv { swa } else { 0 }
    }

    pub fn resolved_max_pages_per_seq(&self) -> u32 {
        self.max_model_len
            .div_ceil(self.page_block_tokens as usize)
            .max(1) as u32
    }

    pub(super) fn engine_config(&self, cancel_flag: Option<Arc<AtomicBool>>) -> EngineConfig {
        let max_pages_per_seq = self.resolved_max_pages_per_seq();
        let num_kv_pages = self.resolved_num_kv_pages();
        let (_, num_recurrent_checkpoints) = self.resolved_apc_geometry().unwrap_or((0, 0));
        EngineConfig {
            shm_name: unique_shm_name(&self.served_model_name),
            geometry: ShmGeometry {
                world_size: self.world_size,
                max_seqs: self.max_seqs,
                max_step_tokens: self.max_step_tokens,
                max_decoder_rows: self.max_step_tokens,
                max_pages_per_seq,
                page_block_tokens: self.page_block_tokens,
                spec_verify_width: if self.speculative.enabled() {
                    self.speculative.num_speculative_tokens as u32 + 1
                } else {
                    6
                },
            },
            max_prefill_chunk: self.max_prefill_chunk,
            steps: 1,
            token_counts: vec![1],
            speculative: self.speculative.clone(),
            launch: WorkerLaunchConfig {
                python_executable: PathBuf::from(&self.python),
                worker_root: self.worker_root.clone(),
                adaptive_wheel: self.adaptive_wheel.clone(),
                hidden_size: 5120,
                output_features: 129_280,
                router_experts: 384,
                router_top_k: 6,
                allreduce_blocks: self.allreduce_blocks,
                allreduce_threads: self.allreduce_threads,
                allreduce_blocks_explicit: self.allreduce_blocks_explicit,
                allreduce_threads_explicit: self.allreduce_threads_explicit,
                model_dir: Some(self.model_dir.clone()),
                num_kv_pages,
                num_recurrent_checkpoints,
                dram_kv_blocks: self.dram_tier.num_dram_blocks,
                swa_kv_pages: self.resolved_swa_kv_pages(),
                kv_calibration: (self.num_kv_pages.is_none()
                    && is_deepseek_v41_dir(&self.model_dir)
                    && matches!(
                        self.backend_env.as_deref(),
                        None | Some("auto" | "cuda" | "sm120")
                    ))
                .then_some(xe_scheduler::KvCalibration {
                    utilization: self.gpu_memory_utilization,
                    auto_swa: self.swa_kv_pages_env.is_none(),
                }),
                max_model_len: Some(self.max_model_len),
                disable_vision: self.disable_vision,
                enable_sleep_mode: self.enable_sleep_mode,
                ep_placement_scope: self.ep_placement_scope.clone(),
                ep_active_extra_replicas: self.ep_active_extra_replicas,
                shared_l2: self.shared_l2.clone(),
                attention_dp_width: self.attention_dp_width,
                cancel_flag,
            },
            ready_timeout: self.ready_timeout,
            step_timeout: self.step_timeout,
            heartbeat_timeout: DEFAULT_HEARTBEAT_TIMEOUT,
        }
    }
}

pub(super) fn prefill_chunk_alignment(is_dsv41: bool, is_hy4: bool) -> usize {
    if is_dsv41 || is_hy4 { 4 } else { 1 }
}

pub(super) fn is_deepseek_v41_dir(model_dir: &Path) -> bool {
    let config = model_dir.join("config.json");
    std::fs::read_to_string(config)
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .and_then(|value| {
            value
                .get("model_type")
                .and_then(|kind| kind.as_str())
                .map(str::to_owned)
        })
        .is_some_and(|kind| kind == "deepseek_v41")
}

pub(super) fn is_qwen35_moe_dir(model_dir: &Path) -> bool {
    let config = model_dir.join("config.json");
    std::fs::read_to_string(config)
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .and_then(|value| {
            value
                .get("model_type")
                .or_else(|| value.get("text_config").and_then(|tc| tc.get("model_type")))
                .and_then(|kind| kind.as_str())
                .map(str::to_owned)
        })
        .is_some_and(|kind| kind == "qwen3_5_moe")
}

pub(super) fn is_qwen4_exp_dir(model_dir: &Path) -> bool {
    let config = model_dir.join("config.json");
    std::fs::read_to_string(config)
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .and_then(|value| {
            value
                .get("model_type")
                .or_else(|| value.get("text_config").and_then(|tc| tc.get("model_type")))
                .and_then(|kind| kind.as_str())
                .map(str::to_owned)
        })
        .is_some_and(|kind| xe_tokenizer::is_qwen4_model_type(&kind))
}

/// Whether `model_dir` is a Qwen4 checkpoint declaring MTP layers in `config.json`
/// and (when a safetensors weight index is present) containing MTP fusion weights.
pub(super) fn model_has_qwen4_mtp(model_dir: &Path) -> bool {
    let config = model_dir.join("config.json");
    let Some(value) = std::fs::read_to_string(config)
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
    else {
        return false;
    };
    let is_qwen4 = value
        .get("model_type")
        .or_else(|| value.get("text_config").and_then(|tc| tc.get("model_type")))
        .and_then(Value::as_str)
        .is_some_and(xe_tokenizer::is_qwen4_model_type);
    if !is_qwen4 {
        return false;
    }
    let mtp_layers = value
        .get("mtp_num_hidden_layers")
        .or_else(|| {
            value
                .get("text_config")
                .and_then(|tc| tc.get("mtp_num_hidden_layers"))
        })
        .or_else(|| value.get("mtp").and_then(|m| m.get("num_hidden_layers")))
        .or_else(|| {
            value
                .get("text_config")
                .and_then(|tc| tc.get("mtp"))
                .and_then(|m| m.get("num_hidden_layers"))
        })
        .and_then(Value::as_u64)
        .unwrap_or(0);
    if mtp_layers == 0 {
        return false;
    }
    for index_name in [
        "model.safetensors.index.json",
        "quant_model_weights.safetensors.index.json",
    ] {
        let index_path = model_dir.join(index_name);
        if index_path.is_file() {
            return std::fs::read_to_string(&index_path)
                .ok()
                .is_some_and(|raw| raw.contains("\"mtp.pre_fc_norm_embedding.weight\""));
        }
    }
    true
}

pub(super) fn is_qwen4_nvfp4_dir(model_dir: &Path) -> bool {
    let config = model_dir.join("config.json");
    let Some(value) = std::fs::read_to_string(config)
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
    else {
        return false;
    };
    let is_qwen4 = value
        .get("model_type")
        .or_else(|| value.get("text_config").and_then(|tc| tc.get("model_type")))
        .and_then(|kind| kind.as_str())
        .is_some_and(xe_tokenizer::is_qwen4_model_type);
    if !is_qwen4 {
        return false;
    }
    let Some(qc) = value
        .get("quantization_config")
        .or_else(|| {
            value
                .get("text_config")
                .and_then(|tc| tc.get("quantization_config"))
        })
        .and_then(Value::as_object)
    else {
        return false;
    };
    if qc
        .get("quant_algo")
        .and_then(Value::as_str)
        .is_some_and(|algo| algo.eq_ignore_ascii_case("NVFP4"))
    {
        return true;
    }
    if qc
        .get("quantized_layers")
        .and_then(Value::as_object)
        .is_some_and(|layers| {
            layers.values().any(|entry| {
                entry
                    .get("quant_algo")
                    .and_then(Value::as_str)
                    .is_some_and(|algo| algo.eq_ignore_ascii_case("NVFP4"))
            })
        })
    {
        return true;
    }
    qc.get("config_groups")
        .and_then(Value::as_object)
        .is_some_and(|groups| {
            groups.values().any(|group| {
                group
                    .get("weights")
                    .and_then(Value::as_object)
                    .is_some_and(|w| {
                        w.get("num_bits").and_then(Value::as_u64) == Some(4)
                            && w.get("type")
                                .and_then(Value::as_str)
                                .is_some_and(|t| t.eq_ignore_ascii_case("float"))
                    })
            })
        })
}

pub(super) fn is_hy4_flash_dir(model_dir: &Path) -> bool {
    let config = model_dir.join("config.json");
    std::fs::read_to_string(config)
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .and_then(|value| {
            value
                .get("model_type")
                .or_else(|| value.get("text_config").and_then(|tc| tc.get("model_type")))
                .and_then(|kind| kind.as_str())
                .map(str::to_owned)
        })
        .is_some_and(|kind| xe_tokenizer::is_hy4_flash_model_type(&kind))
}

/// Fraction (1/N) of the generic default KV page pool reserved for a resident vision tower.
pub(super) const VISION_KV_RESERVE_DIVISOR: f64 = 12.0;

/// Whether `config.json` declares a non-empty top-level `vision_config` (and is not marked
/// `language_model_only`), mirroring the worker's `Qwen4VisionConfig.from_model_dir` gate, i.e.
/// the worker will load a resident vision tower unless vision is disabled.
pub(super) fn model_has_vision_tower(model_dir: &Path) -> bool {
    let config = model_dir.join("config.json");
    std::fs::read_to_string(config)
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .is_some_and(|value| {
            let lm_only = value
                .get("language_model_only")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let has_vc = value
                .get("vision_config")
                .and_then(Value::as_object)
                .is_some_and(|obj| !obj.is_empty());
            has_vc && !lm_only
        })
}

pub(super) fn unique_shm_name(label: &str) -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_nanos())
        .unwrap_or(0);
    let safe: String = label
        .chars()
        .take(16)
        .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '_' })
        .collect();
    format!("xengine_srv_{safe}_{}_{nanos:x}", std::process::id())
}
