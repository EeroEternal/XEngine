use super::*;

#[test]
fn parses_multi_tier_benchmark_spec() {
    let tiers = parse_bench_tiers("c1:1:20:1024:256;c32:32:200:1024:256;c128:128:400:1024:256")
        .expect("valid bench tiers");
    assert_eq!(tiers.len(), 3);
    assert_eq!(tiers[0].label, "c1");
    assert_eq!(tiers[0].concurrency, 1);
    assert_eq!(tiers[1].concurrency, 32);
    assert_eq!(tiers[2].num_prompts, 400);
    assert_eq!(tiers[2].input_len, 1024);
    assert_eq!(tiers[2].output_len, 256);
}

#[test]
fn greedy_match_reports_prefix_rate_and_first_divergence() {
    let vllm_steps = vec![
        VllmTop2Step {
            top1_token: 10,
            top1_logprob: -0.01,
            top2_token: 50,
            top2_logprob: -4.01,
            top1_minus_top2_margin: 4.0,
        },
        VllmTop2Step {
            top1_token: 11,
            top1_logprob: -0.02,
            top2_token: 51,
            top2_logprob: -3.02,
            top1_minus_top2_margin: 3.0,
        },
        VllmTop2Step {
            top1_token: 12,
            top1_logprob: -0.68,
            top2_token: 99,
            top2_logprob: -0.71,
            top1_minus_top2_margin: 0.03,
        },
        VllmTop2Step {
            top1_token: 13,
            top1_logprob: -0.05,
            top2_token: 53,
            top2_logprob: -2.05,
            top1_minus_top2_margin: 2.0,
        },
    ];
    let xengine_steps = vec![
        StepTop2Logits {
            top1_token: 10,
            top1_logit: 20.0,
            top2_token: 50,
            top2_logit: 16.0,
            top1_minus_top2_margin: 4.0,
        },
        StepTop2Logits {
            top1_token: 11,
            top1_logit: 19.0,
            top2_token: 51,
            top2_logit: 16.0,
            top1_minus_top2_margin: 3.0,
        },
        StepTop2Logits {
            top1_token: 99,
            top1_logit: 18.125,
            top2_token: 12,
            top2_logit: 18.125,
            top1_minus_top2_margin: 0.0,
        },
        StepTop2Logits {
            top1_token: 13,
            top1_logit: 17.0,
            top2_token: 53,
            top2_logit: 15.0,
            top1_minus_top2_margin: 2.0,
        },
    ];
    let report = greedy_match(
        &[10, 11, 12, 13],
        &vllm_steps,
        &[10, 11, 99, 13],
        &xengine_steps,
    );
    assert_eq!(report.exact_prefix_match_tokens, 2);
    assert_eq!(report.total_tokens, 4);
    assert_eq!(report.exact_token_matches, 3);
    assert_eq!(report.exact_token_match_rate, 0.75);
    assert!(!report.all_matched);
    assert_eq!(report.first_mismatch_token_index, Some(2));
    assert!((report.mean_top1_minus_top2_margin - 2.25).abs() < 1e-6);
    assert_eq!(report.min_top1_minus_top2_margin, 0.0);
    let diag = report.first_mismatch_diagnostics.expect("mismatch diag");
    assert_eq!(diag.token_index, 2);
    assert!(diag.prefix_identical_at_step);
    assert_eq!(diag.expected_token, 12);
    assert_eq!(diag.generated_token, 99);
    assert_eq!(diag.xengine_top2.top2_token, 12);
}

#[test]
fn greedy_verification_arguments_are_paired_and_model_scoped() {
    let args = |tail: &[&str]| {
        let raw: Vec<String> = tail.iter().copied().map(str::to_owned).collect();
        parse_arguments(&raw)
    };
    assert!(args(&["--verify-greedy-json", "reference.json"]).is_err());
    assert!(
        args(&[
            "--model-dir",
            "model",
            "--verify-greedy-json",
            "reference.json",
            "--verify-output-json",
            "report.json",
        ])
        .is_ok()
    );
    assert!(
        args(&[
            "--verify-greedy-json",
            "reference.json",
            "--verify-output-json",
            "report.json",
        ])
        .is_err()
    );
}

#[test]
fn cli_accepts_direct_options_run_subcommand_and_legacy_mode_b_flag() {
    let parse = |items: &[&str]| {
        let raw: Vec<String> = items.iter().copied().map(str::to_owned).collect();
        parse_arguments(&raw).expect("valid CLI arguments")
    };

    let direct = parse(&["--world-size", "4", "--steps", "32"]);
    assert_eq!(direct.world_size, 4);
    assert_eq!(direct.steps, 32);

    let subcmd = parse(&["run", "--world-size", "2", "--steps", "16"]);
    assert_eq!(subcmd.world_size, 2);
    assert_eq!(subcmd.steps, 16);

    let legacy = parse(&["--mode-b", "--world-size", "8", "--steps", "64"]);
    assert_eq!(legacy.world_size, 8);
    assert_eq!(legacy.steps, 64);

    let err = parse_arguments(&["bogus".to_owned()])
        .err()
        .expect("unknown subcommand");
    assert!(err.contains("unknown option bogus"));
}

#[test]
fn greedy_gate_matches_archived_phase2_phase3_and_phase36_reports() {
    let bench_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../docs/benchmarks");
    let load_report = |filename: &str| -> GreedyParityReport {
        let bytes = std::fs::read(bench_dir.join(filename)).expect(filename);
        serde_json::from_slice(&bytes).expect("valid GreedyParityReport JSON")
    };

    let phase2 = load_report("phase2_greedy_parity_report.json");
    let phase3 = load_report("phase3_greedy_parity_report.json");
    let phase36 = load_report("phase36_b12x_greedy_parity_report.json");
    let prime_only = vec!["prime_squares_table".to_owned()];

    for report in [&phase2, &phase3, &phase36] {
        // 1) Default documented invocation (`rc = 0`): enforces zero Triton recompilations.
        assert!(validate_greedy_report_gate(report, &GreedyGatePolicy::default()).is_ok());

        // 2) Case-scoped exact parity (`--require-exact-cases prime_squares_table`, `rc = 0`).
        assert!(
            validate_greedy_report_gate(
                report,
                &GreedyGatePolicy {
                    require_exact_cases: &prime_only,
                    ..GreedyGatePolicy::default()
                },
            )
            .is_ok()
        );

        // 3) Full `--require-exact-greedy true` fails (`rc = 1`) when `all_matched == false`.
        assert!(
            validate_greedy_report_gate(
                report,
                &GreedyGatePolicy {
                    require_exact_all: true,
                    ..GreedyGatePolicy::default()
                },
            )
            .is_err()
        );
    }

    // 4) Strict BF16 ULP tie gate (`--max-greedy-mismatch-margin 0.25`):
    //    passes (`rc = 0`) on Phase 2 BF16 (`<= 0.25`), fails (`rc = 1`) on Phase 3 / 3.6 MXFP8/MXFP4.
    let ulp_gate = GreedyGatePolicy {
        max_mismatch_margin: Some(0.25),
        ..GreedyGatePolicy::default()
    };
    assert!(validate_greedy_report_gate(&phase2, &ulp_gate).is_ok());
    assert!(validate_greedy_report_gate(&phase3, &ulp_gate).is_err());
    assert!(validate_greedy_report_gate(&phase36, &ulp_gate).is_err());

    // 5) Runtime Triton recompilation is unconditionally fatal (`rc = 1`).
    let mut recomp_report = phase2;
    recomp_report.triton_recompilations = Some(1);
    assert!(validate_greedy_report_gate(&recomp_report, &GreedyGatePolicy::default()).is_err());
}

#[test]
fn run_speculative_config_honors_cli_and_env_while_preserving_greedy_gate_isolation() {
    let bench_args = parse_arguments(&[
        "--model-dir".to_owned(),
        "model".to_owned(),
        "--bench-tiers".to_owned(),
        "spec_c1:1:8:512:128".to_owned(),
    ])
    .expect("valid bench args");
    let cfg_env = resolve_run_speculative_config(
        &bench_args,
        true,
        true,
        false,
        128,
        4096,
        Some("dspark"),
        Some("5"),
    )
    .expect("dspark env config");
    assert_eq!(cfg_env.method, SpeculativeMethod::Dspark);
    assert_eq!(cfg_env.num_speculative_tokens, 5);

    let cli_args = parse_arguments(&[
        "--model-dir".to_owned(),
        "model".to_owned(),
        "--speculative-method".to_owned(),
        "dspark".to_owned(),
        "--num-speculative-tokens".to_owned(),
        "7".to_owned(),
        "--bench-tiers".to_owned(),
        "spec_c1:1:8:512:128".to_owned(),
    ])
    .expect("valid cli spec args");
    let cfg_cli = resolve_run_speculative_config(
        &cli_args,
        true,
        true,
        false,
        128,
        4096,
        Some("dspark"),
        Some("5"),
    )
    .expect("cli overrides env");
    assert_eq!(cfg_cli.method, SpeculativeMethod::Dspark);
    assert_eq!(cfg_cli.num_speculative_tokens, 7);

    let greedy_args = parse_arguments(&[
        "--model-dir".to_owned(),
        "model".to_owned(),
        "--verify-greedy-json".to_owned(),
        "ref.json".to_owned(),
        "--verify-output-json".to_owned(),
        "out.json".to_owned(),
    ])
    .expect("valid greedy args");
    let cfg_greedy = resolve_run_speculative_config(
        &greedy_args,
        true,
        true,
        false,
        16,
        4096,
        Some("dspark"),
        Some("5"),
    )
    .expect("greedy isolation");
    assert_eq!(cfg_greedy.method, SpeculativeMethod::None);
}
