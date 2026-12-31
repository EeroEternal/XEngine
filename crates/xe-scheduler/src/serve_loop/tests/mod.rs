// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

use super::*;

fn make_in_memory_engine_config(
    label: &str,
    speculative: SpeculativeConfig,
    num_kv_pages: u32,
    dram_kv_blocks: usize,
) -> crate::EngineConfig {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    crate::EngineConfig {
        shm_name: format!("xe_test_{label}_{}_{id}", std::process::id()),
        geometry: xe_wire::ShmGeometry {
            world_size: 1,
            max_seqs: 4,
            max_step_tokens: 64,
            max_decoder_rows: 64,
            max_pages_per_seq: 16,
            page_block_tokens: 16,
            spec_verify_width: if speculative.enabled() {
                speculative.num_speculative_tokens as u32 + 1
            } else {
                4
            },
        },
        max_prefill_chunk: 64,
        steps: 1,
        token_counts: vec![1],
        launch: crate::WorkerLaunchConfig {
            python_executable: std::path::PathBuf::from("python3"),
            worker_root: std::path::PathBuf::from("."),
            adaptive_wheel: None,
            hidden_size: 64,
            output_features: 64,
            router_experts: 4,
            router_top_k: 1,
            allreduce_blocks: 1,
            allreduce_threads: 32,
            allreduce_blocks_explicit: false,
            allreduce_threads_explicit: false,
            model_dir: None,
            num_kv_pages,
            kv_calibration: None,
            num_recurrent_checkpoints: 0,
            dram_kv_blocks,
            swa_kv_pages: 0,
            max_model_len: Some(256),
            disable_vision: true,
            enable_sleep_mode: false,
            ep_placement_scope: "group".to_owned(),
            ep_active_extra_replicas: 0,
            shared_l2: xe_kv::SharedL2Config::default(),
            attention_dp_width: 1,
            cancel_flag: None,
        },
        speculative,
        ready_timeout: Duration::from_secs(2),
        step_timeout: Duration::from_secs(2),
        heartbeat_timeout: Duration::from_secs(5),
    }
}

mod adaptive_and_mixed;
mod cancellation_and_lifecycle;
mod fault_matrix;
mod scheduling_and_metrics;
mod snapshot_preemption;
