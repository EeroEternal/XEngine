// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

use super::*;
use crate::serve::vllm_compat::format_serve_startup_summary_with_env;

fn make_temp_model_dir(name: &str, config_json: &str) -> TempModelDir {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let dir = TempModelDir(std::env::temp_dir().join(format!(
        "xengine_vllm_compat_{name}_{}_{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    )));
    std::fs::create_dir_all(&dir.0).expect("create temp model dir");
    std::fs::write(dir.0.join("config.json"), config_json).expect("write config.json");
    dir
}

fn vec_strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_owned()).collect()
}

#[test]
fn vllm_aliases_positional_and_inline_values_map_to_canonical_serve_args() {
    let model = make_temp_model_dir("qwen4_mtp", r#"{"model_type":"qwen4_exp"}"#);
    let model_path = model.0.to_string_lossy().into_owned();
    let argv = vec_strings(&[
        &model_path,
        "-tp",
        "4",
        "--max-num-seqs=32",
        "--max-num-batched-tokens",
        "2048",
        "--block-size=16",
        "--kv-cache-dtype=bfloat16",
        "--speculative-config",
        r#"{"method":"mtp","num_speculative_tokens":3}"#,
    ]);
    let parsed = ServeArgs::parse_with_env(&argv, None, None).expect("parse vllm aliases");
    assert_eq!(parsed.model_dir, model.0);
    assert_eq!(parsed.world_size, 4);
    assert_eq!(parsed.max_seqs, 32);
    assert_eq!(parsed.max_step_tokens, 2048);
    assert_eq!(parsed.page_block_tokens, 16);
    assert_eq!(parsed.kv_cache_dtype, "bfloat16");
    assert_eq!(parsed.speculative.method, SpeculativeMethod::Mtp);
    assert_eq!(parsed.speculative.num_speculative_tokens, 3);
}

#[test]
fn vllm_model_and_tensor_parallel_size_and_ngram_spec_config_parse() {
    let model = make_temp_model_dir("dsv41", r#"{"model_type":"deepseek_v41"}"#);
    let model_path = model.0.to_string_lossy().into_owned();
    let argv = vec_strings(&[
        "--model",
        &model_path,
        "--tensor-parallel-size=8",
        "--kv-cache-dtype",
        "fp8_e4m3",
        "--speculative-config",
        r#"{"method":"ngram","num_speculative_tokens":4,"prompt_lookup_max":6,"prompt_lookup_min":2}"#,
    ]);
    let parsed = ServeArgs::parse_with_env(&argv, None, None).expect("parse vllm flags");
    assert_eq!(parsed.model_dir, model.0);
    assert_eq!(parsed.world_size, 8);
    assert_eq!(parsed.kv_cache_dtype, "fp8_e4m3");
    assert_eq!(parsed.speculative.method, SpeculativeMethod::Ngram);
    assert_eq!(parsed.speculative.num_speculative_tokens, 4);
    assert_eq!(parsed.speculative.prompt_lookup_max, 6);
    assert_eq!(parsed.speculative.prompt_lookup_min, 2);
}

#[test]
fn vllm_alias_conflicts_and_duplicate_positionals_are_rejected() {
    let model = make_temp_model_dir("conflict", r#"{"model_type":"qwen4_exp"}"#);
    let model_path = model.0.to_string_lossy().into_owned();

    let cases: &[(&[&str], &str)] = &[
        (
            &[&model_path, "--model-dir", &model_path],
            "conflicting options",
        ),
        (
            &["--model-dir", &model_path, &model_path],
            "conflicting options",
        ),
        (
            &["--model", &model_path, "--model-dir", &model_path],
            "conflicting options",
        ),
        (
            &[&model_path, "/extra/positional"],
            "unexpected positional argument",
        ),
        (
            &[&model_path, "-tp", "8", "--world-size", "4"],
            "conflicting options",
        ),
        (
            &[&model_path, "--tensor-parallel-size", "8", "-tp", "4"],
            "conflicting options",
        ),
        (
            &[&model_path, "--max-num-seqs", "32", "--max-seqs", "64"],
            "conflicting options",
        ),
        (
            &[
                &model_path,
                "--max-num-batched-tokens",
                "2048",
                "--max-step-tokens",
                "4096",
            ],
            "conflicting options",
        ),
        (
            &[
                &model_path,
                "--block-size",
                "16",
                "--page-block-tokens",
                "16",
            ],
            "conflicting options",
        ),
        (
            &[
                &model_path,
                "--speculative-config",
                r#"{"method":"mtp","num_speculative_tokens":3}"#,
                "--speculative-method",
                "mtp",
            ],
            "conflicting options",
        ),
        (
            &[
                &model_path,
                "--num-speculative-tokens",
                "2",
                "--speculative-config",
                r#"{"method":"mtp","num_speculative_tokens":3}"#,
            ],
            "conflicting options",
        ),
        (
            &[
                &model_path,
                "--speculative-config",
                r#"{"method":"mtp","num_speculative_tokens":3}"#,
                "--speculative-config",
                r#"{"method":"none"}"#,
            ],
            "duplicate option `--speculative-config`",
        ),
        (&[""], "empty positional argument"),
    ];

    for (raw_args, expected_substr) in cases {
        let argv = vec_strings(raw_args);
        let err = ServeArgs::parse_with_env(&argv, None, None)
            .expect_err(&format!("expected conflict error for {raw_args:?}"));
        assert!(
            err.contains(expected_substr),
            "expected `{expected_substr}` in `{err}` for {raw_args:?}"
        );
    }
}

#[test]
fn vllm_speculative_config_fails_closed_on_unknown_keys_and_bad_types() {
    let model = make_temp_model_dir("bad_spec", r#"{"model_type":"qwen4_exp"}"#);
    let model_path = model.0.to_string_lossy().into_owned();

    let cases: &[(&str, &str)] = &[
        ("{not-json", "invalid `--speculative-config`"),
        ("[1,2,3]", "a JSON object for --speculative-config"),
        ("{}", "must specify at least `method`"),
        (r#"{"num_speculative_tokens":3}"#, "requires a `method` key"),
        (r#"{"method":""}"#, "must not be empty"),
        (r#"{"method":123}"#, "must be a string"),
        (
            r#"{"method":"mtp","num_speculative_tokens":"3"}"#,
            "non-negative integer",
        ),
        (
            r#"{"method":"mtp","model":"/some/draft"}"#,
            "unsupported key `model` in --speculative-config",
        ),
        (
            r#"{"method":"mtp","method":"none"}"#,
            "duplicate key `method` in --speculative-config",
        ),
        (
            r#"{"method":"mtp","num_speculative_tokens":3,"num_speculative_tokens":1}"#,
            "duplicate key `num_speculative_tokens` in --speculative-config",
        ),
    ];
    for (json_raw, expected) in cases {
        let argv = vec_strings(&[&model_path, "--speculative-config", json_raw]);
        let err = ServeArgs::parse_with_env(&argv, None, None).expect_err(&format!(
            "expected error for --speculative-config {json_raw}"
        ));
        assert!(
            err.contains(expected),
            "expected `{expected}` in `{err}` for {json_raw}"
        );
    }
}

#[test]
fn vllm_unsupported_flags_fail_closed_with_actionable_migration_hints() {
    let model = make_temp_model_dir("hints", r#"{"model_type":"qwen4_exp"}"#);
    let model_path = model.0.to_string_lossy().into_owned();

    let cases: &[(&[&str], &str)] = &[
        (
            &[&model_path, "--compilation-config", "{}"],
            "XENGINE_ASCEND_ENABLE_NPUGRAPH",
        ),
        (
            &[&model_path, "--compilation-config={}"],
            "XENGINE_ASCEND_ENABLE_NPUGRAPH",
        ),
        (
            &[&model_path, "--enforce-eager"],
            "XENGINE_ASCEND_ENABLE_NPUGRAPH=0",
        ),
        (
            &[&model_path, "--quantization", "ascend"],
            "XENGINE_ASCEND_MOE_BACKEND",
        ),
        (
            &[&model_path, "--enable-expert-parallel"],
            "enables TP/EP automatically",
        ),
        (&[&model_path, "-ep"], "enables TP/EP automatically"),
        (
            &[&model_path, "--dtype", "bfloat16"],
            "infers model weight dtype",
        ),
        (
            &[&model_path, "--trust-remote-code"],
            "never executes remote checkpoint",
        ),
        (
            &[&model_path, "--pipeline-parallel-size", "2"],
            "XENGINE_PIPELINE_PARALLEL_SIZE",
        ),
        (
            &[&model_path, "--data-parallel-size", "2"],
            "--attention-dp-width",
        ),
        (&[&model_path, "--swap-space", "4"], "--dram-kv-blocks"),
        (
            &[&model_path, "--enable-chunked-prefill"],
            "--max-prefill-chunk",
        ),
        (&[&model_path, "--kv-cache-dtype", "fp8_e5m2"], "E4M3"),
        (
            &[&model_path, "--enable-prefix-caching=true"],
            "does not take an inline value",
        ),
    ];
    for (raw_args, expected_hint) in cases {
        let argv = vec_strings(raw_args);
        let err = ServeArgs::parse_with_env(&argv, None, None)
            .expect_err(&format!("expected error for {raw_args:?}"));
        assert!(
            err.contains(expected_hint),
            "expected `{expected_hint}` in `{err}` for {raw_args:?}"
        );
    }
}

#[test]
fn inline_next_flags_are_not_swallowed_or_echoed_with_values_and_blank_model_dirs_fail() {
    let model = make_temp_model_dir("inline_next", r#"{"model_type":"qwen4_exp"}"#);
    let model_path = model.0.to_string_lossy().into_owned();

    // Dash-allowing secret flags must not swallow a following inline known flag or echo its value.
    for next_tok in [
        "--world-size=8",
        "--enable-prefix-caching=true",
        "-tp=4",
        "--trusted-proxy-secret=top-secret-val",
    ] {
        let argv = vec_strings(&[&model_path, "--api-key", next_tok]);
        let err = ServeArgs::parse_with_env(&argv, None, None).expect_err(&format!(
            "expected missing value error for --api-key {next_tok}"
        ));
        assert!(
            err.contains("missing value for `--api-key`"),
            "unexpected error for {next_tok}: {err}"
        );
        assert!(
            !err.contains('='),
            "error must not echo inline value for {next_tok}: {err}"
        );
        assert!(
            !err.contains("top-secret-val"),
            "error must not leak inline secret: {err}"
        );
    }

    // Normal value flags followed by an inline flag must only echo the flag name, never its value.
    let err_secret = ServeArgs::parse_with_env(
        &vec_strings(&[&model_path, "--port", "--api-key=super-secret-token"]),
        None,
        None,
    )
    .expect_err("expected missing value for --port");
    assert!(
        err_secret.contains("missing value for `--port` (got `--api-key`)"),
        "unexpected error: {err_secret}"
    );
    assert!(
        !err_secret.contains("super-secret-token"),
        "error must not leak inline secret: {err_secret}"
    );

    // Empty / whitespace-only --model and --model-dir values fail consistently with empty positional.
    for raw_args in [
        vec_strings(&["--model", ""]),
        vec_strings(&["--model", "   "]),
        vec_strings(&["--model=   "]),
        vec_strings(&["--model-dir", ""]),
        vec_strings(&["--model-dir", "   "]),
        vec_strings(&["--model-dir=   "]),
    ] {
        let err = ServeArgs::parse_with_env(&raw_args, None, None)
            .expect_err(&format!("expected empty model dir error for {raw_args:?}"));
        assert!(
            err.contains("--model-dir must not be empty"),
            "unexpected error for {raw_args:?}: {err}"
        );
    }
}

#[test]
fn ascend_qwen4_auto_mtp_fallback_reason_and_startup_summary_are_reported() {
    let model = make_temp_model_dir(
        "qwen4_bf16_mtp",
        r#"{"model_type":"qwen4_exp","mtp_num_hidden_layers":1}"#,
    );
    let model_path = model.0.to_string_lossy().into_owned();

    // Budget below 4 * max_seqs (256 < 4 * 128 = 512) disables auto-MTP and records reason.
    let argv_low = vec_strings(&[&model_path, "--max-seqs", "128", "--max-step-tokens", "256"]);
    let low = ServeArgs::parse_with_runtime_env(&argv_low, None, None, None, None, Some("ascend"))
        .expect("parse low budget");
    assert_eq!(low.speculative.method, SpeculativeMethod::None);
    let reason = low
        .auto_mtp_disabled_reason
        .as_deref()
        .expect("auto_mtp_disabled_reason must be populated");
    assert!(reason.contains("max_step_tokens (256) < 4 * max_seqs (512)"));

    let summary_default = format_serve_startup_summary_with_env(&low, |_| None);
    assert!(summary_default.contains("backend=ascend"));
    assert!(summary_default.contains("spec=none:0"));
    assert!(summary_default.contains("auto_mtp_fallback=budget_limited"));
    assert!(summary_default.contains("ascend_moe_backend=auto(online_w8a8_on_bf16_qwen4)"));
    assert!(summary_default.contains("hccl_buffsize=128(default)"));
    assert!(summary_default.contains("task_queue_enable=1(default)"));
    assert!(summary_default.contains("npu_alloc_conf=expandable_segments:True(default)"));

    // Explicit env overrides appear verbatim in summary.
    let summary_override = format_serve_startup_summary_with_env(&low, |k| match k {
        "XENGINE_ASCEND_MOE_BACKEND" => Some("grouped_matmul".to_owned()),
        "HCCL_BUFFSIZE" => Some("512".to_owned()),
        "TASK_QUEUE_ENABLE" => Some("0".to_owned()),
        "PYTORCH_NPU_ALLOC_CONF" => Some("max_split_size_mb:128".to_owned()),
        _ => None,
    });
    assert!(summary_override.contains("ascend_moe_backend=grouped_matmul"));
    assert!(summary_override.contains("hccl_buffsize=512"));
    assert!(summary_override.contains("task_queue_enable=0"));
    assert!(summary_override.contains("npu_alloc_conf=max_split_size_mb:128"));

    // Sufficient budget enables auto-MTP and clears fallback reason.
    let argv_ok = vec_strings(&[&model_path, "--max-seqs", "64", "--max-step-tokens", "4096"]);
    let ok = ServeArgs::parse_with_runtime_env(&argv_ok, None, None, None, None, Some("ascend"))
        .expect("parse sufficient budget");
    assert_eq!(ok.speculative.method, SpeculativeMethod::Mtp);
    assert_eq!(ok.speculative.num_speculative_tokens, 3);
    assert!(ok.auto_mtp_disabled_reason.is_none());

    // Pre-quantized Qwen4 checkpoint must NOT claim online BF16->W8A8 quantization.
    let prequant = make_temp_model_dir(
        "qwen4_prequant",
        r#"{"model_type":"qwen4_exp","quantization_config":{"quant_method":"modelslim"}}"#,
    );
    let prequant_path = prequant.0.to_string_lossy().into_owned();
    let prequant_args = ServeArgs::parse_with_runtime_env(
        &vec_strings(&[&prequant_path]),
        None,
        None,
        None,
        None,
        Some("ascend"),
    )
    .expect("parse prequant");
    let prequant_summary = format_serve_startup_summary_with_env(&prequant_args, |_| None);
    assert!(prequant_summary.contains("ascend_moe_backend=auto "));
    assert!(!prequant_summary.contains("online_w8a8"));
}
