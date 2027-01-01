use super::*;

#[test]
fn cli_parser_enforces_nebula_contract_flags_and_model_defaults() {
    let parse = |items: &[&str]| {
        let raw: Vec<String> = items.iter().copied().map(str::to_owned).collect();
        ServeArgs::parse_with_runtime_env(&raw, None, None, None, None, None)
    };
    assert!(parse(&["--model-dir"]).is_err(), "missing value must fail");
    assert!(
        parse(&["--model-dir", "/tmp/m", "--page-block-tokens", "0"]).is_err(),
        "zero page_block_tokens must fail"
    );
    assert!(
        parse(&["--model-dir", "/tmp/m", "--page-block-tokens", "24"]).is_err(),
        "hybrid APC requires page_block_tokens dividing apc_gdn_node_tokens"
    );
    assert!(
        parse(&["--model-dir", "/tmp/m", "--apc-gdn-node-tokens", "96"]).is_err(),
        "apc_gdn_node_tokens must be 64 or 128"
    );
    assert!(
        parse(&["--model-dir", "/tmp/m", "--world-size", "32"]).is_err(),
        "world_size > 16 must fail"
    );
    assert!(
        parse(&["--model-dir", "/tmp/qwen35", "--kv-cache-dtype", "fp8",]).is_err(),
        "fp8 kv_cache_dtype must fail loudly on BF16 model runner"
    );
    let default_apc = parse(&["--model-dir", "/tmp/qwen35"]).expect("default qwen args");
    assert!(default_apc.enable_prefix_caching);
    assert_eq!(default_apc.apc_gdn_node_tokens, 128);
    assert_eq!(default_apc.resolved_apc_geometry().expect("apc"), (8, 255));
    let apc_64 = parse(&["--model-dir", "/tmp/qwen35", "--apc-gdn-node-tokens", "64"])
        .expect("64-token hybrid GDN APC");
    assert_eq!(apc_64.resolved_apc_geometry().expect("apc64"), (4, 255));
    let apc_512 = parse(&["--model-dir", "/tmp/qwen35", "--apc-gdn-node-tokens", "512"])
        .expect("512-token hybrid GDN APC");
    assert_eq!(apc_512.resolved_apc_geometry().expect("apc512"), (32, 255));
    let apc_64k = parse(&["--model-dir", "/tmp/qwen35", "--max-model-len", "65536"])
        .expect("64k auto apc node tokens");
    assert_eq!(apc_64k.apc_gdn_node_tokens, 256);
    assert_eq!(apc_64k.resolved_apc_geometry().expect("apc64k"), (16, 255));
    let apc_128k = parse(&["--model-dir", "/tmp/qwen35", "--max-model-len", "131072"])
        .expect("128k auto apc node tokens");
    assert_eq!(apc_128k.apc_gdn_node_tokens, 512);
    assert_eq!(
        apc_128k.resolved_apc_geometry().expect("apc128k"),
        (32, 255)
    );
    let apc_256k = parse(&["--model-dir", "/tmp/qwen35", "--max-model-len", "262144"])
        .expect("256k auto apc node tokens");
    assert_eq!(apc_256k.apc_gdn_node_tokens, 1024);
    assert_eq!(
        apc_256k.resolved_apc_geometry().expect("apc256k"),
        (64, 255)
    );
    let apc_512k = parse(&["--model-dir", "/tmp/qwen35", "--max-model-len", "524288"])
        .expect("512k auto apc node tokens");
    assert_eq!(apc_512k.apc_gdn_node_tokens, 2048);
    assert_eq!(
        apc_512k.resolved_apc_geometry().expect("apc512k"),
        (128, 255)
    );
    let apc_1m = parse(&["--model-dir", "/tmp/qwen35", "--max-model-len", "1048576"])
        .expect("1m auto apc node tokens");
    assert_eq!(apc_1m.apc_gdn_node_tokens, 4096);
    assert_eq!(apc_1m.resolved_apc_geometry().expect("apc1m"), (256, 255));
    let apc_2m = parse(&["--model-dir", "/tmp/qwen35", "--max-model-len", "2097152"])
        .expect("2m auto apc node tokens");
    assert_eq!(apc_2m.apc_gdn_node_tokens, 8192);
    assert_eq!(apc_2m.resolved_apc_geometry().expect("apc2m"), (512, 255));
    let apc_128k_explicit = parse(&[
        "--model-dir",
        "/tmp/qwen35",
        "--max-model-len",
        "131072",
        "--apc-gdn-node-tokens",
        "128",
    ])
    .expect("128k explicit apc node tokens");
    assert_eq!(apc_128k_explicit.apc_gdn_node_tokens, 128);
    let with_kv_events = parse(&[
        "--model-dir",
        "/tmp/qwen35",
        "--kv-events-endpoint",
        "tcp://127.0.0.1:5557",
        "--kv-events-topic",
        "qwen35/0",
    ])
    .expect("kv events flags");
    assert_eq!(
        with_kv_events.kv_events_endpoint.as_deref(),
        Some("tcp://127.0.0.1:5557")
    );
    assert_eq!(with_kv_events.kv_events_topic.as_deref(), Some("qwen35/0"));
    assert_eq!(
        default_apc
            .engine_config(None)
            .launch
            .num_recurrent_checkpoints,
        255
    );

    let ok = parse(&[
        "--model-dir",
        "/tmp/qwen35",
        "--enable-prefix-caching",
        "--no-enable-prefix-caching",
        "--kv-cache-dtype",
        "bf16",
        "--max-model-len",
        "16384",
        "--gpu-memory-utilization",
        "0.95",
    ])
    .expect("valid qwen args");
    assert!(!ok.enable_prefix_caching);
    assert_eq!(ok.resolved_apc_geometry().expect("disabled apc"), (0, 0));
    assert_eq!(ok.page_block_tokens, 16);
    assert_eq!(ok.resolved_num_kv_pages(), 49_152);
    assert_eq!(ok.resolved_swa_kv_pages(), 0);
    assert_eq!(ok.engine_config(None).launch.swa_kv_pages, 0);
    assert_eq!(ok.engine_config(None).launch.max_model_len, Some(16_384));
    assert_eq!(ok.engine_config(None).launch.num_recurrent_checkpoints, 0);

    let reenabled = parse(&[
        "--model-dir",
        "/tmp/qwen35",
        "--no-enable-prefix-caching",
        "--enable-prefix-caching",
    ])
    .expect("last flag wins");
    assert!(reenabled.enable_prefix_caching);

    let dsv41_dir = TempModelDir(
        std::env::temp_dir().join(format!("xengine_dsv41_cfg_{}", std::process::id())),
    );
    std::fs::create_dir_all(&dsv41_dir.0).expect("dsv41 temp dir");
    std::fs::write(
        dsv41_dir.0.join("config.json"),
        r#"{"model_type":"deepseek_v41"}"#,
    )
    .expect("write dsv41 config");
    let dsv41_path = dsv41_dir.0.to_str().expect("utf8 path");
    assert!(
        parse(&["--model-dir", dsv41_path, "--kv-cache-dtype", "bf16"]).is_err(),
        "bf16 kv_cache_dtype must fail loudly on deepseek_v41 runner"
    );
    assert!(
        parse(&["--model-dir", dsv41_path, "--page-block-tokens", "64"]).is_err(),
        "deepseek_v41 APC requires 128-token pages"
    );
    let local = ["--model-dir", dsv41_path, "--shared-l2-backend", "xcache"];
    let parsed = parse(&local).expect("xcache needs no remote endpoint");
    assert!(parsed.shared_l2.is_xcache());
    assert_eq!(
        parsed.engine_config(None).launch.shared_l2,
        parsed.shared_l2
    );
    assert_eq!(parsed.shared_l2.swa_skip_replay_blocks, 1);
    for flags in [
        &["--no-enable-prefix-caching"][..],
        &["--attention-dp-width", "2"],
        &["--shared-l2-segment-mb", "0"],
        &["--world-size", "2"],
    ] {
        assert!(parse(&[&local[..], flags].concat()).is_err());
    }
    assert!(parse(&["--model-dir", "/tmp/m", "--shared-l2-backend", "xcache"]).is_err());
    let raw: Vec<_> = local.into_iter().map(str::to_owned).collect();
    assert!(ServeArgs::parse_with_runtime_env(&raw, None, None, None, None, Some("sail")).is_err());
    let dsv41_ok =
        parse(&["--model-dir", dsv41_path, "--kv-cache-dtype", "fp8"]).expect("dsv41 fp8 ok");
    assert!(dsv41_ok.enable_prefix_caching);
    assert_eq!(dsv41_ok.page_block_tokens, 128);
    assert_eq!(dsv41_ok.resolved_apc_geometry().expect("dsv41 apc"), (1, 0));
    let auto = dsv41_ok
        .engine_config(None)
        .launch
        .kv_calibration
        .expect("auto KV");
    assert!(auto.auto_swa);
    assert_eq!(auto.utilization, dsv41_ok.gpu_memory_utilization);
    assert_eq!(dsv41_ok.resolved_num_kv_pages(), 10_240);
    assert_eq!(dsv41_ok.resolved_swa_kv_pages(), 2_048);
    assert_eq!(dsv41_ok.engine_config(None).launch.swa_kv_pages, 2_048);
    let dsv41_small =
        parse(&["--model-dir", dsv41_path, "--num-kv-pages", "1024"]).expect("dsv41 small kv ok");
    assert!(
        dsv41_small
            .engine_config(None)
            .launch
            .kv_calibration
            .is_none()
    );
    assert_eq!(dsv41_small.resolved_num_kv_pages(), 1_024);
    assert_eq!(dsv41_small.resolved_swa_kv_pages(), 0);
    let dsv41_dram =
        parse(&["--model-dir", dsv41_path, "--dram-kv-blocks", "1024"]).expect("dsv41 dram ok");
    assert_eq!(dsv41_dram.dram_tier.swa_skip_replay_blocks, 1);
    assert_eq!(dsv41_dram.resolved_num_kv_pages(), 10_240);
    assert_eq!(dsv41_dram.resolved_swa_kv_pages(), 2_048);
    let dsv41_dspark = parse(&[
        "--model-dir",
        dsv41_path,
        "--speculative-method",
        "dspark",
        "--num-speculative-tokens",
        "5",
        "--max-consecutive-prefills",
        "0",
    ])
    .expect("dsv41 dspark ok");
    assert_eq!(dsv41_dspark.resolved_num_kv_pages(), 10_240);
    assert_eq!(dsv41_dspark.resolved_swa_kv_pages(), 1_536);
    assert_eq!(dsv41_dspark.prefill_policy.max_consecutive_prefills, 0);
    let parse_backend = |argv: &[&str], backend: Option<&str>| {
        let raw: Vec<String> = argv.iter().map(|s| (*s).to_owned()).collect();
        ServeArgs::parse_with_runtime_env(&raw, None, None, None, None, backend)
    };
    let dsv41_cuda_dspark = parse_backend(
        &[
            "--model-dir",
            dsv41_path,
            "--speculative-method",
            "dspark",
            "--num-speculative-tokens",
            "5",
        ],
        None,
    )
    .expect("dsv41 non-ascend dspark ok");
    assert_eq!(dsv41_cuda_dspark.speculative.max_spec_batch_size, 12);
    let dsv41_ascend_dspark = parse_backend(
        &[
            "--model-dir",
            dsv41_path,
            "--speculative-method",
            "dspark",
            "--num-speculative-tokens",
            "4",
        ],
        Some("ascend"),
    )
    .expect("dsv41 ascend dspark ok");
    assert_eq!(
        dsv41_ascend_dspark.speculative.max_spec_batch_size, 0,
        "Ascend 910C DSpark must default max_spec_batch_size to 0 (uncapped)"
    );
    let dsv41_ascend_explicit = parse_backend(
        &[
            "--model-dir",
            dsv41_path,
            "--speculative-method",
            "dspark",
            "--max-spec-batch-size",
            "16",
        ],
        Some("ascend"),
    )
    .expect("dsv41 ascend explicit max_spec_batch_size ok");
    assert_eq!(dsv41_ascend_explicit.speculative.max_spec_batch_size, 16);

    // SM120 / CUDA Qwen4 NVFP4 TP8 MTP-3 defaults max_spec_batch_size to 2 (keeps 2*4=8 verify
    // rows inside b12x direct_micro), while explicit `--max-spec-batch-size 0`, non-NVFP4,
    // non-TP8, non-MTP-3, and Ascend/SAIL stay uncapped (0).
    let qwen4_nvfp4_dir = TempModelDir(std::env::temp_dir().join(format!(
        "xengine_serve_qwen4_nvfp4_mtp_cap_{}",
        std::process::id()
    )));
    std::fs::create_dir_all(&qwen4_nvfp4_dir.0).expect("create qwen4 nvfp4 temp dir");
    std::fs::write(
        qwen4_nvfp4_dir.0.join("config.json"),
        r#"{"model_type":"qwen4_exp","quantization_config":{"quant_method":"modelopt","quant_algo":"MIXED_PRECISION","quantized_layers":{"model.language_model.layers.0.mlp.experts":{"quant_algo":"NVFP4","group_size":16}}},"text_config":{"model_type":"qwen4_exp_text","hidden_size":2560,"num_hidden_layers":48}}"#,
    )
    .expect("write qwen4 nvfp4 config");
    let qwen4_nvfp4_path = qwen4_nvfp4_dir.0.to_str().expect("utf8 qwen4 nvfp4 path");
    let qwen4_sm120_tp8_mtp3 = parse_backend(
        &[
            "--model-dir",
            qwen4_nvfp4_path,
            "--world-size",
            "8",
            "--speculative-method",
            "mtp",
        ],
        Some("sm120"),
    )
    .expect("qwen4 sm120 tp8 mtp3 ok");
    assert_eq!(qwen4_sm120_tp8_mtp3.speculative.num_speculative_tokens, 3);
    assert_eq!(qwen4_sm120_tp8_mtp3.speculative.max_spec_batch_size, 2);
    let qwen4_sm120_uncapped = parse_backend(
        &[
            "--model-dir",
            qwen4_nvfp4_path,
            "--world-size",
            "8",
            "--speculative-method",
            "mtp",
            "--max-spec-batch-size",
            "0",
        ],
        Some("sm120"),
    )
    .expect("qwen4 sm120 mtp uncapped ok");
    assert_eq!(qwen4_sm120_uncapped.speculative.max_spec_batch_size, 0);
    let qwen4_sm120_tp4_mtp3 = parse_backend(
        &[
            "--model-dir",
            qwen4_nvfp4_path,
            "--world-size",
            "4",
            "--speculative-method",
            "mtp",
        ],
        Some("sm120"),
    )
    .expect("qwen4 sm120 tp4 mtp3 ok");
    assert_eq!(qwen4_sm120_tp4_mtp3.speculative.max_spec_batch_size, 0);
    let qwen4_sm120_tp8_mtp2 = parse_backend(
        &[
            "--model-dir",
            qwen4_nvfp4_path,
            "--world-size",
            "8",
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "2",
        ],
        Some("sm120"),
    )
    .expect("qwen4 sm120 tp8 mtp2 ok");
    assert_eq!(qwen4_sm120_tp8_mtp2.speculative.max_spec_batch_size, 0);
    let qwen4_sail_mtp = parse_backend(
        &[
            "--model-dir",
            qwen4_nvfp4_path,
            "--world-size",
            "8",
            "--speculative-method",
            "mtp",
        ],
        Some("sail"),
    )
    .expect("qwen4 sail mtp ok");
    assert_eq!(qwen4_sail_mtp.speculative.max_spec_batch_size, 0);

    let qwen4_bf16_dir = TempModelDir(std::env::temp_dir().join(format!(
        "xengine_serve_qwen4_bf16_mtp_cap_{}",
        std::process::id()
    )));
    std::fs::create_dir_all(&qwen4_bf16_dir.0).expect("create qwen4 bf16 temp dir");
    std::fs::write(
        qwen4_bf16_dir.0.join("config.json"),
        r#"{"model_type":"qwen4_exp","text_config":{"model_type":"qwen4_exp_text","hidden_size":2560,"num_hidden_layers":48}}"#,
    )
    .expect("write qwen4 bf16 config");
    let qwen4_bf16_path = qwen4_bf16_dir.0.to_str().expect("utf8 qwen4 bf16 path");
    let qwen4_bf16_tp8_mtp3 = parse_backend(
        &[
            "--model-dir",
            qwen4_bf16_path,
            "--world-size",
            "8",
            "--speculative-method",
            "mtp",
        ],
        Some("sm120"),
    )
    .expect("qwen4 bf16 sm120 tp8 mtp3 ok");
    assert_eq!(qwen4_bf16_tp8_mtp3.speculative.max_spec_batch_size, 0);
    assert_eq!(
        cli::resolve_runtime_backend(None, true).as_deref(),
        Some("ascend")
    );
    assert_eq!(
        cli::resolve_runtime_backend(Some("auto"), true).as_deref(),
        Some("ascend")
    );
    assert_eq!(
        cli::resolve_runtime_backend(Some("cuda"), true).as_deref(),
        Some("cuda")
    );
    assert_eq!(cli::resolve_runtime_backend(None, false), None);
    assert!(
        parse(&[
            "--model-dir",
            dsv41_path,
            "--max-consecutive-prefills",
            "abc"
        ])
        .is_err()
    );

    let parse_with_swa_env = |argv: &[&str], swa_env: Option<&str>| {
        let raw: Vec<String> = argv.iter().map(|s| (*s).to_owned()).collect();
        ServeArgs::parse_with_all_env(&raw, None, None, swa_env)
    };
    let dsv41_swa_zero = parse_with_swa_env(&["--model-dir", dsv41_path], Some("0"))
        .expect("XENGINE_SWA_KV_PAGES=0 disables decoupled SWA");
    assert_eq!(dsv41_swa_zero.resolved_num_kv_pages(), 4_096);
    assert_eq!(dsv41_swa_zero.resolved_swa_kv_pages(), 0);
    assert_eq!(dsv41_swa_zero.engine_config(None).launch.swa_kv_pages, 0);

    let dsv41_dspark_swa_zero = parse_with_swa_env(
        &["--model-dir", dsv41_path, "--speculative-method", "dspark"],
        Some("0"),
    )
    .expect("XENGINE_SWA_KV_PAGES=0 with dspark");
    assert_eq!(dsv41_dspark_swa_zero.resolved_num_kv_pages(), 2_560);
    assert_eq!(dsv41_dspark_swa_zero.resolved_swa_kv_pages(), 0);

    let dsv41_swa_1024 = parse_with_swa_env(&["--model-dir", dsv41_path], Some("1024"))
        .expect("XENGINE_SWA_KV_PAGES=1024 ok");
    assert_eq!(dsv41_swa_1024.resolved_num_kv_pages(), 10_240);
    assert_eq!(dsv41_swa_1024.resolved_swa_kv_pages(), 1_024);

    let dsv41_scaled = parse(&[
        "--model-dir",
        dsv41_path,
        "--gpu-memory-utilization",
        "0.5",
        "--max-seqs",
        "128",
    ])
    .expect("dsv41 scaled ok");
    // 0.5 / 0.95 * 2048 = 1078 > min_active = 2 * 128 + 128 = 384
    assert_eq!(dsv41_scaled.resolved_swa_kv_pages(), 1_078);
    let dsv41_clamped = parse(&[
        "--model-dir",
        dsv41_path,
        "--gpu-memory-utilization",
        "0.15",
        "--max-seqs",
        "128",
    ])
    .expect("dsv41 min_active clamp ok");
    // 0.15 / 0.95 * 2048 = 323 < min_active = 384
    assert_eq!(dsv41_clamped.resolved_swa_kv_pages(), 384);

    for bad_env in ["abc", "-1", "256", "10240", "12000"] {
        assert!(
            parse_with_swa_env(&["--model-dir", dsv41_path], Some(bad_env)).is_err(),
            "XENGINE_SWA_KV_PAGES={bad_env:?} must fail loudly"
        );
    }
    let dsv41_swa_and_dram = parse_with_swa_env(
        &["--model-dir", dsv41_path, "--dram-kv-blocks", "1024"],
        Some("1024"),
    )
    .expect("XENGINE_SWA_KV_PAGES > 0 coexists with --dram-kv-blocks > 0 under SWA-skip L2");
    assert_eq!(dsv41_swa_and_dram.resolved_swa_kv_pages(), 1024);
    assert_eq!(dsv41_swa_and_dram.dram_tier.swa_skip_replay_blocks, 1);

    // Issue #196: Qwen4 enables real hybrid-GDN APC (8 pages/node, 255 recurrent checkpoints)
    // and never silently accepts `--enable-prefix-caching` only to turn it off.
    let qwen4_dir = TempModelDir(
        std::env::temp_dir().join(format!("xengine_qwen4_apc_{}", std::process::id())),
    );
    std::fs::create_dir_all(&qwen4_dir.0).expect("qwen4 temp dir");
    std::fs::write(
        qwen4_dir.0.join("config.json"),
        r#"{"model_type":"qwen4_moe"}"#,
    )
    .expect("write qwen4 config");
    let qwen4_path = qwen4_dir.0.to_str().expect("utf8 path");
    let qwen4_apc =
        parse(&["--model-dir", qwen4_path, "--enable-prefix-caching"]).expect("qwen4 apc ok");
    assert!(qwen4_apc.enable_prefix_caching);
    assert_eq!(
        qwen4_apc.resolved_apc_geometry().expect("qwen4 apc"),
        (8, 255)
    );
    assert_eq!(
        qwen4_apc
            .engine_config(None)
            .launch
            .num_recurrent_checkpoints,
        255
    );
    let qwen4_tp1 = parse(&[
        "--model-dir",
        qwen4_path,
        "--world-size",
        "1",
        "--enable-prefix-caching",
    ])
    .expect("qwen4 tp1 ok");
    assert_eq!(
        qwen4_tp1.resolved_apc_geometry().expect("qwen4 tp1 apc"),
        (8, 63)
    );
    assert_eq!(qwen4_tp1.resolved_num_kv_pages(), 4_096);
    let qwen4_tp2_128k = parse(&[
        "--model-dir",
        qwen4_path,
        "--world-size",
        "2",
        "--max-model-len",
        "131072",
        "--enable-prefix-caching",
    ])
    .expect("qwen4 tp2 128k ok");
    assert_eq!(
        qwen4_tp2_128k
            .resolved_apc_geometry()
            .expect("qwen4 tp2 128k apc"),
        (32, 255)
    );
    // SAIL backend scales default KV pool to match 96 GiB PPU-ZW810E headroom,
    // and `--disable-vision` / `XENGINE_DISABLE_VISION` unlocks extra TP=2 pages.
    let parse_sail = |args: &[&str], env_disable_vision: Option<bool>| {
        let raw: Vec<String> = args.iter().map(|s| (*s).to_owned()).collect();
        ServeArgs::parse_with_runtime_env(&raw, None, None, None, env_disable_vision, Some("sail"))
    };
    let sail_tp2 =
        parse_sail(&["--model-dir", qwen4_path, "--world-size", "2"], None).expect("sail tp2 ok");
    assert!(!sail_tp2.disable_vision);
    assert_eq!(sail_tp2.resolved_num_kv_pages(), 196_608);
    assert!(!sail_tp2.engine_config(None).launch.disable_vision);

    let sail_tp2_novis = parse_sail(
        &[
            "--model-dir",
            qwen4_path,
            "--world-size",
            "2",
            "--disable-vision",
        ],
        None,
    )
    .expect("sail tp2 --disable-vision ok");
    assert!(sail_tp2_novis.disable_vision);
    assert_eq!(sail_tp2_novis.resolved_num_kv_pages(), 229_376);
    assert!(sail_tp2_novis.engine_config(None).launch.disable_vision);

    let sail_tp2_env_novis = parse_sail(
        &["--model-dir", qwen4_path, "--world-size", "2"],
        Some(true),
    )
    .expect("sail tp2 env disable vision ok");
    assert!(sail_tp2_env_novis.disable_vision);
    assert_eq!(sail_tp2_env_novis.resolved_num_kv_pages(), 229_376);

    let sail_tp2_cli_re_enable = parse_sail(
        &[
            "--model-dir",
            qwen4_path,
            "--world-size",
            "2",
            "--no-disable-vision",
        ],
        Some(true),
    )
    .expect("sail tp2 --no-disable-vision ok");
    assert!(!sail_tp2_cli_re_enable.disable_vision);
    assert_eq!(sail_tp2_cli_re_enable.resolved_num_kv_pages(), 196_608);

    let sail_tp4 =
        parse_sail(&["--model-dir", qwen4_path, "--world-size", "4"], None).expect("sail tp4 ok");
    assert_eq!(sail_tp4.resolved_num_kv_pages(), 262_144);
    let sail_tp8 =
        parse_sail(&["--model-dir", qwen4_path, "--world-size", "8"], None).expect("sail tp8 ok");
    assert_eq!(sail_tp8.resolved_num_kv_pages(), 262_144);
    let qwen4_no_apc =
        parse(&["--model-dir", qwen4_path, "--no-enable-prefix-caching"]).expect("qwen4 no-apc");
    assert!(!qwen4_no_apc.enable_prefix_caching);
    assert_eq!(
        qwen4_no_apc.resolved_apc_geometry().expect("qwen4 no-apc"),
        (0, 0)
    );
    assert_eq!(
        qwen4_no_apc
            .engine_config(None)
            .launch
            .num_recurrent_checkpoints,
        0
    );

    // Resident vision tower (non-SAIL generic default, e.g. Ascend/SM120 Qwen4): reserve 1/12
    // of the default KV pool so high-concurrency text traffic keeps text-only HBM headroom.
    // Calibrated on 8-die Ascend 910C Qwen3.8-Flash-Next TP=8 (49,152 OOM at c32, 45,056 fits).
    let qwen4_vis_dir = TempModelDir(
        std::env::temp_dir().join(format!("xengine_qwen4_vis_{}", std::process::id())),
    );
    std::fs::create_dir_all(&qwen4_vis_dir.0).expect("qwen4 vision temp dir");
    std::fs::write(
        qwen4_vis_dir.0.join("config.json"),
        r#"{"model_type":"qwen4_exp","vision_config":{"model_type":"qwen4_moe_vision","depth":27}}"#,
    )
    .expect("write qwen4 vision config");
    let qwen4_vis_path = qwen4_vis_dir.0.to_str().expect("utf8 path");
    assert!(cli::model_has_vision_tower(&qwen4_vis_dir.0));
    assert!(!cli::model_has_vision_tower(&qwen4_dir.0));

    let qwen4_vis_tp8 = parse(&["--model-dir", qwen4_vis_path]).expect("qwen4 vision tp8 ok");
    assert!(!qwen4_vis_tp8.disable_vision);
    assert_eq!(qwen4_vis_tp8.resolved_num_kv_pages(), 45_056);
    let qwen4_vis_tp2 =
        parse(&["--model-dir", qwen4_vis_path, "--world-size", "2"]).expect("qwen4 vision tp2 ok");
    assert_eq!(qwen4_vis_tp2.resolved_num_kv_pages(), 15_019);
    let qwen4_vis_scaled = parse(&[
        "--model-dir",
        qwen4_vis_path,
        "--gpu-memory-utilization",
        "0.5",
    ])
    .expect("qwen4 vision scaled ok");
    // 0.5 / 0.95 * 45056 = 23713.7
    assert_eq!(qwen4_vis_scaled.resolved_num_kv_pages(), 23_714);
    let qwen4_vis_explicit = parse(&["--model-dir", qwen4_vis_path, "--num-kv-pages", "49152"])
        .expect("qwen4 vision explicit pages ok");
    assert_eq!(qwen4_vis_explicit.resolved_num_kv_pages(), 49_152);

    let qwen4_vis_cli_off = parse(&["--model-dir", qwen4_vis_path, "--disable-vision"])
        .expect("qwen4 --disable-vision ok");
    assert!(qwen4_vis_cli_off.disable_vision);
    assert_eq!(qwen4_vis_cli_off.resolved_num_kv_pages(), 49_152);
    let qwen4_vis_env_off = ServeArgs::parse_with_runtime_env(
        &["--model-dir".to_owned(), qwen4_vis_path.to_owned()],
        None,
        None,
        None,
        Some(true),
        None,
    )
    .expect("qwen4 XENGINE_DISABLE_VISION ok");
    assert!(qwen4_vis_env_off.disable_vision);
    assert_eq!(qwen4_vis_env_off.resolved_num_kv_pages(), 49_152);

    let qwen4_lm_only_dir = TempModelDir(
        std::env::temp_dir().join(format!("xengine_qwen4_lm_only_{}", std::process::id())),
    );
    std::fs::create_dir_all(&qwen4_lm_only_dir.0).expect("qwen4 lm-only temp dir");
    std::fs::write(
        qwen4_lm_only_dir.0.join("config.json"),
        r#"{"model_type":"qwen4_moe","language_model_only":true,"vision_config":{"depth":27}}"#,
    )
    .expect("write qwen4 lm-only config");
    assert!(!cli::model_has_vision_tower(&qwen4_lm_only_dir.0));
    let qwen4_lm_only = parse(&[
        "--model-dir",
        qwen4_lm_only_dir.0.to_str().expect("utf8 path"),
    ])
    .expect("qwen4 lm-only ok");
    assert_eq!(qwen4_lm_only.resolved_num_kv_pages(), 49_152);

    // Unsupported APC model (`hy_v4_flash`): omitted flag resolves honestly to false,
    // while explicit `--enable-prefix-caching` fails fast instead of silently disabling.
    let hy4_dir =
        TempModelDir(std::env::temp_dir().join(format!("xengine_hy4_apc_{}", std::process::id())));
    std::fs::create_dir_all(&hy4_dir.0).expect("hy4 temp dir");
    std::fs::write(
        hy4_dir.0.join("config.json"),
        r#"{"model_type":"hy_v4_flash"}"#,
    )
    .expect("write hy4 config");
    let hy4_path = hy4_dir.0.to_str().expect("utf8 path");
    for path in [dsv41_path, hy4_path] {
        for flag in ["--max-prefill-chunk", "--max-step-tokens"] {
            for limit in ["1", "2", "3"] {
                let error = parse(&["--model-dir", path, "--max-seqs", "1", flag, limit])
                    .expect_err("a non-final prefill must fit one compression group");
                assert!(error.contains("aligned prefill chunks"), "{error}");
            }
            for limit in ["4", "5"] {
                parse(&["--model-dir", path, "--max-seqs", "1", flag, limit])
                    .expect("chunk caps may exceed alignment without being multiples of it");
            }
        }
    }
    for (width, below, boundary) in [("2", "6", "7"), ("4", "12", "13")] {
        let parse_dp = |tokens: &str| {
            parse(&[
                "--model-dir",
                dsv41_path,
                "--world-size",
                "4",
                "--attention-dp-width",
                width,
                "--max-seqs",
                width,
                "--max-step-tokens",
                tokens,
            ])
        };
        let error = parse_dp(below).expect_err("three tokens per group cannot advance prefill");
        assert!(error.contains("per-group step budget (3 tokens"), "{error}");
        assert!(error.contains(">= 4"), "{error}");
        parse_dp(boundary).expect("rounding up gives each group four tokens");
    }
    parse(&["--model-dir", qwen4_path, "--max-prefill-chunk", "1"])
        .expect("Qwen4 can prefill a single token");
    let hy4_default = parse(&["--model-dir", hy4_path]).expect("hy4 default ok");
    assert!(!hy4_default.enable_prefix_caching);
    assert_eq!(
        hy4_default.resolved_apc_geometry().expect("hy4 default"),
        (0, 0)
    );
    assert!(
        parse(&["--model-dir", hy4_path, "--enable-prefix-caching"]).is_err(),
        "explicit --enable-prefix-caching on hy_v4_flash must fail loudly"
    );

    // Hygon DCU backend: non-Qwen4 models (e.g. Qwen3.5) keep APC & speculative decoding
    // fail-stop, while Qwen4-35B-A3B supports verified Hybrid APC + adaptive MTP-1/2/3.
    let dcu_default = parse_backend(&["--model-dir", "/tmp/m"], Some("dcu")).expect("dcu ok");
    assert!(!dcu_default.enable_prefix_caching);
    assert_eq!(
        dcu_default.resolved_apc_geometry().expect("dcu default"),
        (0, 0)
    );
    assert!(
        parse_backend(
            &["--model-dir", "/tmp/m", "--enable-prefix-caching"],
            Some("dcu"),
        )
        .is_err(),
        "explicit --enable-prefix-caching on non-Qwen4 dcu must fail loudly"
    );
    assert!(
        parse_backend(
            &[
                "--model-dir",
                "/tmp/m",
                "--speculative-method",
                "mtp",
                "--num-speculative-tokens",
                "3",
            ],
            Some("dcu"),
        )
        .is_err(),
        "explicit --speculative-method mtp on non-Qwen4 dcu must fail loudly"
    );

    let dcu_q4_dir = TempModelDir(
        std::env::temp_dir().join(format!("xengine_dcu_q4_cli_{}", std::process::id())),
    );
    std::fs::create_dir_all(&dcu_q4_dir.0).expect("dcu q4 temp dir");
    std::fs::write(
        dcu_q4_dir.0.join("config.json"),
        r#"{"model_type":"qwen4_moe","num_hidden_layers":40,"text_config":{"layer_types":["linear_attention","linear_attention","linear_attention","full_attention"]}}"#,
    )
    .expect("write dcu q4 config");
    let dcu_q4_path = dcu_q4_dir.0.to_str().expect("utf8 path");
    let dcu_q4_apc_mtp = parse_backend(
        &[
            "--model-dir",
            dcu_q4_path,
            "--enable-prefix-caching",
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
            "--max-spec-batch-size",
            "8",
        ],
        Some("dcu"),
    )
    .expect("qwen4 dcu supports Hybrid APC and adaptive MTP");

    let ascend_q4_apc_mtp = parse_backend(
        &[
            "--model-dir",
            dcu_q4_path,
            "--world-size",
            "8",
            "--enable-prefix-caching",
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "1",
        ],
        Some("ascend"),
    )
    .expect("qwen4 ascend supports Hybrid APC and MTP");
    assert!(ascend_q4_apc_mtp.enable_prefix_caching);
    assert_eq!(
        ascend_q4_apc_mtp
            .resolved_apc_geometry()
            .expect("qwen4 ascend apc"),
        (8, 255)
    );
    let ascend_q4_default_apc = parse_backend(
        &["--model-dir", dcu_q4_path, "--world-size", "8"],
        Some("ascend"),
    )
    .expect("qwen4 ascend default apc");
    assert!(ascend_q4_default_apc.enable_prefix_caching);
    assert_eq!(
        ascend_q4_default_apc.speculative.method,
        SpeculativeMethod::None,
        "qwen4 checkpoint without MTP config stays non-speculative by default"
    );

    // Qwen4 checkpoints with MTP config + ModelSlim index auto-enable MTP-3 on Ascend,
    // while explicit `--speculative-method none`, non-Ascend backends, missing MTP weights,
    // and insufficient `--max-step-tokens` stay disabled.
    let ascend_q4_mtp_dir = TempModelDir(
        std::env::temp_dir().join(format!("xengine_ascend_q4_auto_mtp_{}", std::process::id())),
    );
    std::fs::create_dir_all(&ascend_q4_mtp_dir.0).expect("ascend q4 mtp temp dir");
    std::fs::write(
        ascend_q4_mtp_dir.0.join("config.json"),
        r#"{"model_type":"qwen4_exp","text_config":{"model_type":"qwen4_exp_text","mtp_num_hidden_layers":1,"mtp":{"hybrid":true,"num_hidden_layers":1}}}"#,
    )
    .expect("write ascend q4 mtp config");
    std::fs::write(
        ascend_q4_mtp_dir
            .0
            .join("quant_model_weights.safetensors.index.json"),
        r#"{"weight_map":{"mtp.pre_fc_norm_embedding.weight":"quant_model_weights-00066-of-00066.safetensors"}}"#,
    )
    .expect("write ascend q4 modelslim index");
    let ascend_q4_mtp_path = ascend_q4_mtp_dir.0.to_str().expect("utf8 path");
    let ascend_auto_mtp = parse_backend(
        &[
            "--model-dir",
            ascend_q4_mtp_path,
            "--world-size",
            "8",
            "--max-seqs",
            "64",
        ],
        Some("ascend"),
    )
    .expect("ascend qwen4 mtp auto-default");
    assert_eq!(ascend_auto_mtp.speculative.method, SpeculativeMethod::Mtp);
    assert_eq!(ascend_auto_mtp.speculative.num_speculative_tokens, 3);
    assert_eq!(ascend_auto_mtp.speculative.max_spec_batch_size, 0);
    assert!(ascend_auto_mtp.speculative.allow_stochastic_verify);
    assert_eq!(
        ascend_auto_mtp.speculative.stochastic_max_spec_batch_size,
        xe_scheduler::ASCEND_QWEN4_STOCHASTIC_VERIFY_MAX_BATCH_SIZE
    );

    let ascend_auto_mtp_greedy = parse_backend(
        &[
            "--model-dir",
            ascend_q4_mtp_path,
            "--world-size",
            "8",
            "--max-seqs",
            "64",
            "--spec-greedy-only",
        ],
        Some("ascend"),
    )
    .expect("ascend qwen4 mtp greedy-only override");
    assert!(!ascend_auto_mtp_greedy.speculative.allow_stochastic_verify);

    let ascend_explicit_none = parse_backend(
        &[
            "--model-dir",
            ascend_q4_mtp_path,
            "--world-size",
            "8",
            "--speculative-method",
            "none",
        ],
        Some("ascend"),
    )
    .expect("explicit --speculative-method none must override auto MTP");
    assert_eq!(
        ascend_explicit_none.speculative.method,
        SpeculativeMethod::None
    );
    assert!(!ascend_explicit_none.speculative.allow_stochastic_verify);
    assert_eq!(
        ascend_explicit_none
            .speculative
            .stochastic_max_spec_batch_size,
        0
    );

    let cuda_no_auto_mtp = parse_backend(
        &["--model-dir", ascend_q4_mtp_path, "--world-size", "8"],
        Some("sm120"),
    )
    .expect("non-ascend keeps explicit opt-in default");
    assert_eq!(cuda_no_auto_mtp.speculative.method, SpeculativeMethod::None);

    assert!(
        parse_backend(
            &["--model-dir", qwen4_path, "--spec-greedy-only"],
            Some("sm120"),
        )
        .is_err()
    );
    for (path, method) in [(qwen4_path, "mtp"), (dsv41_path, "dspark")] {
        let mut args = vec!["--model-dir", path, "--speculative-method", method];
        let default = parse_backend(&args, Some("sm120")).expect("SM120 speculation");
        assert!(default.speculative.allow_stochastic_verify);
        assert_eq!(default.speculative.stochastic_max_spec_batch_size, 0);
        args.push("--spec-greedy-only");
        let greedy = parse_backend(&args, Some("sm120")).expect("greedy-only speculation");
        assert!(!greedy.speculative.allow_stochastic_verify);
        assert_eq!(greedy.speculative.method, default.speculative.method);
        assert_eq!(
            greedy.speculative.num_speculative_tokens,
            default.speculative.num_speculative_tokens
        );
    }
    {
        let mut args = vec!["--model-dir", dsv41_path, "--speculative-method", "dspark"];
        let ascend_default = parse_backend(&args, Some("ascend")).expect("Ascend DSV4.1 DSpark");
        assert!(ascend_default.speculative.allow_stochastic_verify);
        assert_eq!(ascend_default.speculative.stochastic_max_spec_batch_size, 0);
        args.push("--spec-greedy-only");
        let ascend_greedy =
            parse_backend(&args, Some("ascend")).expect("Ascend DSV4.1 greedy-only DSpark");
        assert!(!ascend_greedy.speculative.allow_stochastic_verify);
    }

    let ascend_small_step = parse_backend(
        &[
            "--model-dir",
            ascend_q4_mtp_path,
            "--world-size",
            "8",
            "--max-seqs",
            "64",
            "--max-step-tokens",
            "128",
        ],
        Some("ascend"),
    )
    .expect("small --max-step-tokens avoids auto MTP validation error");
    assert_eq!(
        ascend_small_step.speculative.method,
        SpeculativeMethod::None
    );

    std::fs::write(
        ascend_q4_mtp_dir
            .0
            .join("quant_model_weights.safetensors.index.json"),
        r#"{"weight_map":{"model.language_model.embed_tokens.weight":"quant_model_weights-00001-of-00066.safetensors"}}"#,
    )
    .expect("rewrite index without mtp weight");
    let ascend_missing_mtp_weights = parse_backend(
        &["--model-dir", ascend_q4_mtp_path, "--world-size", "8"],
        Some("ascend"),
    )
    .expect("missing mtp weights in index disables auto MTP");
    assert_eq!(
        ascend_missing_mtp_weights.speculative.method,
        SpeculativeMethod::None
    );
    assert!(dcu_q4_apc_mtp.enable_prefix_caching);
    assert_eq!(dcu_q4_apc_mtp.speculative.method, SpeculativeMethod::Mtp);
    assert_eq!(dcu_q4_apc_mtp.speculative.num_speculative_tokens, 3);
    assert_eq!(dcu_q4_apc_mtp.speculative.max_spec_batch_size, 8);
    assert!(!dcu_q4_apc_mtp.speculative.allow_stochastic_verify);
    assert!(
        parse_backend(
            &["--model-dir", dcu_q4_path, "--speculative-method", "ngram",],
            Some("dcu"),
        )
        .is_err(),
        "unsupported --speculative-method ngram on Qwen4 dcu must still fail loudly"
    );

    // Explicit vs default `--allreduce-blocks` / `--allreduce-threads` tracking (Issue #200):
    // Omitted flags keep explicit=false so SAIL runners honor XENGINE_SAIL_AR_* / policy JSON,
    // while explicitly passing even default numeric values (8 / 256) marks explicit=true.
    let ar_default = parse(&["--model-dir", "/tmp/m"]).expect("ar default ok");
    assert_eq!(ar_default.allreduce_blocks, 8);
    assert_eq!(ar_default.allreduce_threads, 256);
    assert!(!ar_default.allreduce_blocks_explicit);
    assert!(!ar_default.allreduce_threads_explicit);
    let ar_default_launch = ar_default.engine_config(None).launch;
    assert!(!ar_default_launch.allreduce_blocks_explicit);
    assert!(!ar_default_launch.allreduce_threads_explicit);

    let ar_explicit_same = parse(&[
        "--model-dir",
        "/tmp/m",
        "--allreduce-blocks",
        "8",
        "--allreduce-threads",
        "256",
    ])
    .expect("ar explicit default values ok");
    assert_eq!(ar_explicit_same.allreduce_blocks, 8);
    assert_eq!(ar_explicit_same.allreduce_threads, 256);
    assert!(ar_explicit_same.allreduce_blocks_explicit);
    assert!(ar_explicit_same.allreduce_threads_explicit);
    let ar_explicit_launch = ar_explicit_same.engine_config(None).launch;
    assert!(ar_explicit_launch.allreduce_blocks_explicit);
    assert!(ar_explicit_launch.allreduce_threads_explicit);

    let ar_blocks_only =
        parse(&["--model-dir", "/tmp/m", "--allreduce-blocks", "64"]).expect("ar blocks only ok");
    assert_eq!(ar_blocks_only.allreduce_blocks, 64);
    assert!(ar_blocks_only.allreduce_blocks_explicit);
    assert!(!ar_blocks_only.allreduce_threads_explicit);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn startup_publication_and_drain_during_starting_plus_early_stream_fault() {
    // 1) Drain requested while still `Starting` (`handle == None`):
    //    - `/health` stays 503 `starting` until `publish_launched_handle` finishes.
    //    - `publish_launched_handle` preserves `Draining` (never clobbers to `Ready`)
    //      and immediately drains the handle so new requests get `503 engine_draining`.
    let starting_state = test_state(EngineState::Starting, None);
    let addr = spawn_server(starting_state.clone()).await;
    let (drain_status, _, _) =
        tokio::task::spawn_blocking(move || http(addr, "POST", "/admin/drain", None, &[]))
            .await
            .expect("join");
    assert_eq!(drain_status, 200);
    let (health_before, _, body_before) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/health", None, &[]))
            .await
            .expect("join");
    assert_eq!(health_before, 503);
    assert!(body_before.contains("starting"), "{body_before}");

    let mock_handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    publish_launched_handle(&starting_state, mock_handle.clone());
    assert_eq!(starting_state.phase(), EngineState::Draining);
    assert!(starting_state.handle().is_some());

    let (health_after, _, body_after) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/health", None, &[]))
            .await
            .expect("join");
    assert_eq!(health_after, 200);
    assert!(body_after.contains("draining"), "{body_after}");

    let chat = chat_body("hi", false, "");
    let (chat_code, _, chat_err) = tokio::task::spawn_blocking(move || {
        http(addr, "POST", "/v1/chat/completions", Some(&chat), &[])
    })
    .await
    .expect("join");
    assert_eq!(chat_code, 503);
    assert!(chat_err.contains("engine_draining"), "{chat_err}");

    mock_handle.shutdown();
    let _ = mock_handle.join(Duration::from_secs(2));

    // 2) Normal `Starting -> Ready` publication + streaming failure before first token:
    //    SSE emits ONLY `engine_faulted` + `[DONE]` without an empty assistant role chunk.
    let fail0_handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1],
        fail_after: Some(0),
        ..Default::default()
    });
    fail0_handle.set_state(EngineState::Starting);
    let ready_state = Arc::new(AppState {
        phase: fail0_handle.state_arc(),
        handle: Mutex::new(None),
        shutdown_requested: Arc::new(AtomicBool::new(false)),
        api_key: None,
        tenant_auth: TenantAuthConfig::default(),
        scope_binding: CacheScopeBinding::default(),
        enable_hot_reload: false,
        enable_sleep_mode: false,
        allow_remote_metrics: true,
        tokenizer: test_tokenizer(),
        served_model_name: "xengine-test".to_owned(),
        tokenizer_mode: "auto".to_owned(),
        enable_prefix_caching: false,
        speculative_enabled: false,
        max_model_len: 4096,
        page_block_tokens: 16,
        max_pages_per_seq: 256,
        num_kv_pages: AtomicUsize::new(4096),
        created_at: 0,
        started: Instant::now(),
        request_counter: AtomicU64::new(0),
        kv_events_dropped: Arc::new(AtomicU64::new(0)),
        otlp: None,
        retention: KvRetentionTable::new_shared(),
        pd_role: Mutex::new(PdRoleState::default()),
        identity: RuntimeIdentity::default_for_test(),
    });
    publish_launched_handle(&ready_state, fail0_handle.clone());
    assert_eq!(ready_state.phase(), EngineState::Ready);
    assert!(ready_state.handle().is_some());

    let addr2 = spawn_server(ready_state).await;
    let stream_req = chat_body("hi", true, r#","max_tokens":4"#);
    let (sse_code, _, sse_body) = tokio::task::spawn_blocking(move || {
        http(
            addr2,
            "POST",
            "/v1/chat/completions",
            Some(&stream_req),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(sse_code, 200);
    assert!(sse_body.contains("engine_faulted"), "{sse_body}");
    assert!(
        !sse_body.contains("\"role\":\"assistant\""),
        "early failure before first token must not emit assistant role chunk: {sse_body}"
    );
    assert_eq!(sse_body.matches("data: [DONE]").count(), 1, "{sse_body}");

    fail0_handle.shutdown();
    let _ = fail0_handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn probe_matrix_and_runtime_fault_propagate_to_health_503() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1, 2, 3],
        fail_after: Some(1),
        ..Default::default()
    });
    let state = test_state(EngineState::Starting, Some(handle.clone()));
    let address = spawn_server(state.clone()).await;
    let call = |method: &'static str, path: &'static str| {
        std::thread::spawn(move || http(address, method, path, None, &[]))
            .join()
            .expect("join")
    };
    let (livez, _, _) = call("GET", "/livez");
    let (health, _, _) = call("GET", "/health");
    let (ready, _, _) = call("GET", "/ready");
    let (models, _, _) = call("GET", "/v1/models");
    assert_eq!((livez, health, ready, models), (200, 503, 503, 503));

    state.set_phase(EngineState::Ready);
    assert_eq!(call("GET", "/health").0, 200);
    assert_eq!(call("GET", "/ready").0, 200);
    assert_eq!(call("GET", "/v1/models").0, 200);

    // Trigger mid-step failure in ServeLoop -> shared atomic flips `/health` to 503!
    let req_body = chat_body("hi", false, r#","max_tokens":4"#);
    let (status, _, err_body) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&req_body),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 503);
    assert!(err_body.contains("engine_faulted"), "{err_body}");
    let (health_after_fault, _, h_body) = call("GET", "/health");
    assert_eq!(health_after_fault, 503);
    assert!(h_body.contains("faulted"), "{h_body}");

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admin_drain_keeps_health_200_and_metrics_live() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let address = spawn_server(state).await;
    let (drain_code, _, _) =
        tokio::task::spawn_blocking(move || http(address, "POST", "/admin/drain", None, &[]))
            .await
            .expect("join");
    assert_eq!(drain_code, 200);

    let (health_code, _, health_body) =
        tokio::task::spawn_blocking(move || http(address, "GET", "/health", None, &[]))
            .await
            .expect("join");
    assert_eq!(health_code, 200);
    assert!(health_body.contains("draining"));

    let (ready_code, _, _) =
        tokio::task::spawn_blocking(move || http(address, "GET", "/ready", None, &[]))
            .await
            .expect("join");
    assert_eq!(ready_code, 503);

    let body = chat_body("hi", false, "");
    let (chat_code, _, chat_err) = tokio::task::spawn_blocking(move || {
        http(address, "POST", "/v1/chat/completions", Some(&body), &[])
    })
    .await
    .expect("join");
    assert_eq!(chat_code, 503);
    assert!(chat_err.contains("engine_draining"), "{chat_err}");

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn request_drain_cas_preserves_terminal_faulted_and_handles_starting_and_sleeping() {
    // 1) Deterministic TOCTOU race: `ServeLoop` flips shared phase to `Faulted` after
    //    `request_drain` observes `Ready` and before CAS commits -> `Faulted` MUST win.
    {
        let phase = AtomicU8::new(EngineState::Ready as u8);
        let mut injected = false;
        let result = transition_phase_to_draining_with(&phase, |observed| {
            if !injected {
                assert_eq!(observed, EngineState::Ready);
                injected = true;
                phase.store(EngineState::Faulted as u8, Ordering::Release);
            }
        });
        assert_eq!(result, EngineState::Faulted);
        assert_eq!(
            EngineState::from_u8(phase.load(Ordering::Acquire)),
            EngineState::Faulted
        );
    }

    // 2) Deterministic CAS retry: concurrent `Wake` flips `Sleeping -> Ready` before CAS
    //    commits -> loop retries and cleanly transitions `Ready -> Draining`.
    {
        let phase = AtomicU8::new(EngineState::Sleeping as u8);
        let mut injected = false;
        let result = transition_phase_to_draining_with(&phase, |observed| {
            if !injected {
                assert_eq!(observed, EngineState::Sleeping);
                injected = true;
                phase.store(EngineState::Ready as u8, Ordering::Release);
            }
        });
        assert_eq!(result, EngineState::Draining);
        assert_eq!(
            EngineState::from_u8(phase.load(Ordering::Acquire)),
            EngineState::Draining
        );
    }

    // 3) End-to-end HTTP: once a launched engine faults, `POST /admin/drain` MUST NOT
    //    overwrite `Faulted` to `Draining` and `/health` MUST stay `503 faulted`.
    {
        let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
            tokens: vec![1, 2],
            fail_after: Some(1),
            ..Default::default()
        });
        let state = test_state(EngineState::Ready, Some(handle.clone()));
        let addr = spawn_server(state.clone()).await;

        let req_body = chat_body("hi", false, r#","max_tokens":4"#);
        let (chat_code, _, _) = tokio::task::spawn_blocking(move || {
            http(addr, "POST", "/v1/chat/completions", Some(&req_body), &[])
        })
        .await
        .expect("join");
        assert_eq!(chat_code, 503);
        assert_eq!(state.phase(), EngineState::Faulted);

        let (drain_code, _, drain_body) =
            tokio::task::spawn_blocking(move || http(addr, "POST", "/admin/drain", None, &[]))
                .await
                .expect("join");
        assert_eq!(drain_code, 503);
        assert!(drain_body.contains("engine_faulted"), "{drain_body}");
        assert_eq!(state.phase(), EngineState::Faulted);
        assert_eq!(request_drain(&state), EngineState::Faulted);

        let (health_code, _, health_body) =
            tokio::task::spawn_blocking(move || http(addr, "GET", "/health", None, &[]))
                .await
                .expect("join");
        assert_eq!(health_code, 503);
        assert!(health_body.contains("faulted"), "{health_body}");

        handle.shutdown();
        let _ = handle.join(Duration::from_secs(2));
    }

    // 4) Startup `Starting` drain (`handle == None`) + `Sleeping` drain both transition cleanly.
    {
        let starting_state = test_state(EngineState::Starting, None);
        assert_eq!(request_drain(&starting_state), EngineState::Draining);
        assert_eq!(starting_state.phase(), EngineState::Draining);
        let launched = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
        publish_launched_handle(&starting_state, launched.clone());
        assert_eq!(starting_state.phase(), EngineState::Draining);
        assert_eq!(launched.state(), EngineState::Draining);
        launched.shutdown();
        let _ = launched.join(Duration::from_secs(2));

        let sleeping_handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
        sleeping_handle.sleep(1).expect("sleep ok");
        assert_eq!(sleeping_handle.state(), EngineState::Sleeping);
        let sleeping_state = test_state(EngineState::Sleeping, Some(sleeping_handle.clone()));
        assert_eq!(request_drain(&sleeping_state), EngineState::Draining);
        assert_eq!(sleeping_state.phase(), EngineState::Draining);
        assert_eq!(sleeping_handle.state(), EngineState::Draining);
        sleeping_handle.shutdown();
        let _ = sleeping_handle.join(Duration::from_secs(2));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn non_stream_and_stream_stop_string_cancels_backend_and_emits_choices_empty_usage() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1, 2, 3], // decodes to "hello world !"
        per_token_delay: Duration::from_millis(5),
        ..Default::default()
    });
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let address = spawn_server(state).await;

    // 1) Streaming with stop=["world"] + include_usage=true
    let stream_body = chat_body(
        "hi",
        true,
        r#","max_tokens":16,"stop":["world"],"stream_options":{"include_usage":true}"#,
    );
    let (status, headers, sse) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&stream_body),
            &[("x-nebula-request-id", "req_sse_stop")],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "{sse}");
    assert!(
        headers
            .to_lowercase()
            .contains("x-request-id: req_sse_stop")
    );
    assert_eq!(sse.matches("data: [DONE]").count(), 1, "{sse}");
    assert!(sse.contains("\"finish_reason\":\"stop\""), "{sse}");
    assert!(!sse.contains("world"), "stop string must be clipped: {sse}");
    assert!(
        sse.contains("\"choices\":[],\"usage\"")
            || sse.contains("\"choices\":[]") && sse.contains("\"usage\""),
        "usage chunk must carry empty choices array: {sse}"
    );

    // 2) Non-streaming with stop=["world"] + metrics histogram validation
    let non_stream_body = chat_body("hi", false, r#","max_tokens":16,"stop":["world"]"#);
    let (status2, _, json_resp) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&non_stream_body),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status2, 200, "{json_resp}");
    assert!(
        json_resp.contains("\"finish_reason\":\"stop\""),
        "{json_resp}"
    );
    assert!(!json_resp.contains("world"), "{json_resp}");

    let (_, _, prom) =
        tokio::task::spawn_blocking(move || http(address, "GET", "/metrics", None, &[]))
            .await
            .expect("join");
    assert!(prom.contains("xengine:time_to_first_token_seconds_bucket{le=\"+Inf\"}"));
    assert!(prom.contains("xengine:time_per_output_token_seconds_bucket{le=\"+Inf\"}"));
    assert!(!prom.contains("prefix_cache_hits_total"));

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn client_disconnect_mid_stream_cancels_in_flight_sequence() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1; 40],
        per_token_delay: Duration::from_millis(25),
        ..Default::default()
    });
    let metrics = handle.metrics();
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let address = spawn_server(state).await;

    tokio::task::spawn_blocking(move || {
            let mut stream = TcpStream::connect(address).expect("connect");
            let body = chat_body("hi", true, r#","max_tokens":40"#);
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(req.as_bytes()).expect("write");
            let mut buf = [0u8; 128];
            let _ = stream.read(&mut buf);
            // Drop socket abruptly mid-stream!
        })
        .await
        .expect("join");

    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline {
        if metrics.cancelled.load(Ordering::Relaxed) >= 1
            && metrics.running.load(Ordering::Relaxed) == 0
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(metrics.running.load(Ordering::Relaxed), 0);
    assert!(metrics.cancelled.load(Ordering::Relaxed) >= 1);

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unsupported_unknown_and_malformed_requests_return_400_json() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let address = spawn_server(state).await;
    let cases = [
        chat_body("hi", false, r#","temperature":-0.1"#),
        chat_body("hi", false, r#","temperature":2.5"#),
        chat_body("hi", false, r#","top_p":0.0"#),
        chat_body("hi", false, r#","top_p":1e-50"#),
        chat_body("hi", false, r#","top_p":1.5"#),
        chat_body("hi", false, r#","top_k":-2"#),
        chat_body("hi", false, r#","presence_penalty":-2.1"#),
        chat_body("hi", false, r#","presence_penalty":2.1"#),
        chat_body("hi", false, r#","frequency_penalty":-2.1"#),
        chat_body("hi", false, r#","frequency_penalty":2.1"#),
        chat_body("hi", false, r#","max_tokens":0"#),
        chat_body("hi", false, r#","n":2"#),
        chat_body("hi", false, r#","tool_choice":"required""#),
        chat_body(
            "hi",
            false,
            r#","tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":{"type":"function","function":{"name":"missing"}}"#,
        ),
        chat_body("hi", false, r#","top_logprobs":2"#),
        chat_body("hi", false, r#","logprobs":true,"top_logprobs":6"#),
        chat_body("hi", false, r#","logit_bias":{"1":5}"#),
        chat_body("hi", false, r#","provider_id":1,"logit_bias":{"1":5}"#),
        chat_body("hi", false, r#","functions":[{"name":"f"}]"#),
        chat_body("hi", false, r#","function_call":"auto""#),
        chat_body("hi", false, r#","audio":{"voice":"alloy","format":"wav"}"#),
        chat_body(
            "hi",
            false,
            r#","prediction":{"type":"content","content":"x"}"#,
        ),
        chat_body("hi", false, r#","web_search_options":{}"#),
        chat_body("hi", false, r#","stream_options":{"unknown_flag":true}"#),
        chat_body(
            "hi",
            false,
            r#","chat_template_kwargs":{"unknown_kw":true}"#,
        ),
        chat_body("hi", false, r#","stop":["a","b","c","d","e"]"#),
        r#"{"model":"other-model","messages":[{"role":"user","content":"hi"}]}"#.to_owned(),
        r#"{"messages":[]}"#.to_owned(),
        r#"{"messages":[{"role":"user","content":[{"type":"image_url"}]}]}"#.to_owned(),
        r#"{"not_valid_json""#.to_owned(),
    ];
    for body in cases {
        let request_body = body.clone();
        let (status, headers, response) = tokio::task::spawn_blocking(move || {
            http(
                address,
                "POST",
                "/v1/chat/completions",
                Some(&request_body),
                &[("x-request-id", "req_bad_400")],
            )
        })
        .await
        .expect("join");
        assert_eq!(status, 400, "body={body} response={response}");
        assert!(response.contains("invalid_request_error"), "{response}");
        assert!(headers.to_lowercase().contains("x-request-id: req_bad_400"));
    }

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unknown_top_level_passthrough_parameters_are_ignored() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let address = spawn_server(state).await;

    let extra = r#","provider_id":1,"metadata":{"tenant":"trial"},"store":false,"service_tier":"default","prompt_cache_key":"k1","logit_bias":null"#;
    for stream in [false, true] {
        let request_body = chat_body("hi", stream, extra);
        let (status, _, response) = tokio::task::spawn_blocking(move || {
            http(
                address,
                "POST",
                "/v1/chat/completions",
                Some(&request_body),
                &[("x-request-id", "req_passthrough_200")],
            )
        })
        .await
        .expect("join");
        assert_eq!(status, 200, "stream={stream} response={response}");
        if stream {
            assert!(response.contains("data: [DONE]"), "{response}");
        } else {
            let parsed: Value = serde_json::from_str(&response).expect("json");
            assert_eq!(parsed["object"], "chat.completion");
        }
    }

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn overload_returns_429_not_503() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1, 2, 3],
        per_token_delay: Duration::from_millis(250),
        max_waiting: 1,
        max_seqs: 1,
        ..Default::default()
    });
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let address = spawn_server(state).await;
    let mut tasks = Vec::new();
    for _ in 0..5 {
        tasks.push(tokio::task::spawn_blocking(move || {
            let body = chat_body("hi", false, r#","max_tokens":4"#);
            http(address, "POST", "/v1/chat/completions", Some(&body), &[])
        }));
    }
    let mut saw_429 = false;
    for task in tasks {
        let (status, _, body) = task.await.expect("join");
        assert_ne!(status, 503, "overload must never return 503: {body}");
        if status == 429 {
            assert!(body.contains("engine_overloaded"), "{body}");
            saw_429 = true;
        }
    }
    assert!(
        saw_429,
        "expected at least one 429 response under saturation"
    );

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn metrics_exposes_apc_counters_iff_prefix_caching_is_enabled() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let metrics = handle.metrics();
    metrics.sequence_slots_capacity.store(4, Ordering::Relaxed);
    metrics.kv_allocatable_tokens.store(176, Ordering::Relaxed);
    metrics
        .restore
        .shared_l2
        .elapsed_ns
        .store(1_000_000_042, Ordering::Relaxed);
    metrics.restore.dram.errors.store(2, Ordering::Relaxed);
    metrics.prefix_cache_queries.store(1024, Ordering::Relaxed);
    metrics.prefix_cache_hits.store(768, Ordering::Relaxed);
    metrics.prefix_cache_evictions.store(16, Ordering::Relaxed);
    metrics
        .apc_recurrent_checkpoints_used
        .store(42, Ordering::Relaxed);
    metrics
        .apc_recurrent_checkpoints_capacity
        .store(255, Ordering::Relaxed);
    metrics
        .apc_recurrent_internal_reclaims
        .store(128, Ordering::Relaxed);
    metrics.apc_evicted_unhit_leaves.store(7, Ordering::Relaxed);
    metrics
        .apc_evicted_reused_leaves
        .store(19, Ordering::Relaxed);
    metrics.apc_evicted_soft_pinned.store(3, Ordering::Relaxed);

    let apc_state = Arc::new(AppState {
        phase: handle.state_arc(),
        handle: Mutex::new(Some(handle.clone())),
        shutdown_requested: Arc::new(AtomicBool::new(false)),
        api_key: None,
        tenant_auth: TenantAuthConfig::default(),
        scope_binding: CacheScopeBinding::default(),
        enable_hot_reload: false,
        enable_sleep_mode: false,
        allow_remote_metrics: true,
        tokenizer: test_tokenizer(),
        served_model_name: "xengine-test".to_owned(),
        tokenizer_mode: "auto".to_owned(),
        enable_prefix_caching: true,
        speculative_enabled: false,
        max_model_len: 4096,
        page_block_tokens: 16,
        max_pages_per_seq: 256,
        num_kv_pages: AtomicUsize::new(4096),
        created_at: 0,
        started: Instant::now(),
        request_counter: AtomicU64::new(0),
        kv_events_dropped: Arc::new(AtomicU64::new(0)),
        otlp: None,
        retention: KvRetentionTable::new_shared(),
        pd_role: Mutex::new(PdRoleState::default()),
        identity: RuntimeIdentity::default_for_test(),
    });
    let address = spawn_server(apc_state).await;
    let (status, _, prom) =
        tokio::task::spawn_blocking(move || http(address, "GET", "/metrics", None, &[]))
            .await
            .expect("join");
    assert_eq!(status, 200);
    assert!(
        prom.contains("xengine:prefix_cache_queries_total 1024\n"),
        "{prom}"
    );
    assert!(
        prom.contains("xengine:prefix_cache_hits_total 768\n"),
        "{prom}"
    );
    assert!(
        prom.contains("xengine:prefix_cache_evictions_total 16\n"),
        "{prom}"
    );
    assert!(prom.contains("xengine:kv_restore_seconds_total{tier=\"shared_l2\"} 1.000000042\n"));
    assert!(prom.contains("xengine:kv_restore_errors_total{tier=\"dram\"} 2\n"));
    assert!(prom.contains("xengine:kv_restore_errors_total{tier=\"shared_l2\"} 0\n"));
    assert!(prom.contains("xengine:apc_recurrent_checkpoints_free 213\n"));
    assert!(prom.contains("xengine:kv_allocatable_tokens 176\n"));
    assert!(prom.contains("xengine:sequence_slots_capacity 4\n"));
    assert!(
        prom.contains("xengine:apc_recurrent_checkpoints_used 42\n"),
        "{prom}"
    );
    assert!(
        prom.contains("xengine:apc_recurrent_checkpoints_capacity 255\n"),
        "{prom}"
    );
    assert!(
        prom.contains("xengine:apc_recurrent_internal_reclaims_total 128\n"),
        "{prom}"
    );
    assert!(
        prom.contains("xengine:apc_evicted_unhit_leaves_total 7\n"),
        "{prom}"
    );
    assert!(
        prom.contains("xengine:apc_evicted_reused_leaves_total 19\n"),
        "{prom}"
    );
    assert!(
        prom.contains("xengine:apc_evicted_soft_pinned_total 3\n"),
        "{prom}"
    );

    let argv = |xs: &[&str]| xs.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
    let pol_default = ServeArgs::parse(&argv(&["--model-dir", "/tmp/m"])).expect("default lru");
    assert_eq!(
        pol_default.apc_eviction_policy,
        xe_scheduler::PrefixEvictionPolicy::StrictLru
    );
    let pol_explicit_depth = ServeArgs::parse(&argv(&[
        "--model-dir",
        "/tmp/m",
        "--kv-soft-pin-max-depth-tokens",
        "4096",
    ]))
    .expect("explicit soft-pin depth selects recency-soft-pin");
    assert_eq!(
        pol_explicit_depth.apc_eviction_policy,
        xe_scheduler::PrefixEvictionPolicy::RecencySoftPin
    );
    let pol_recency = ServeArgs::parse(&argv(&[
        "--model-dir",
        "/tmp/m",
        "--apc-eviction-policy",
        "recency-soft-pin",
    ]))
    .expect("recency-soft-pin");
    assert_eq!(
        pol_recency.apc_eviction_policy,
        xe_scheduler::PrefixEvictionPolicy::RecencySoftPin
    );
    let pol_legacy = ServeArgs::parse(&argv(&[
        "--model-dir",
        "/tmp/m",
        "--apc-eviction-policy",
        "legacy-soft-pin",
    ]))
    .expect("legacy-soft-pin");
    assert_eq!(
        pol_legacy.apc_eviction_policy,
        xe_scheduler::PrefixEvictionPolicy::LegacySoftPin
    );
    let pol_lru = ServeArgs::parse(&argv(&[
        "--model-dir",
        "/tmp/m",
        "--apc-eviction-policy",
        "lru",
    ]))
    .expect("lru");
    assert_eq!(
        pol_lru.apc_eviction_policy,
        xe_scheduler::PrefixEvictionPolicy::StrictLru
    );
    assert!(
        ServeArgs::parse(&argv(&[
            "--model-dir",
            "/tmp/m",
            "--apc-eviction-policy",
            "bogus"
        ]))
        .is_err(),
        "unknown eviction policy must fail loudly"
    );

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}
