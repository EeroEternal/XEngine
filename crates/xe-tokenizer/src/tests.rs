use super::*;

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/deepseek_v41_golden.json")
}

fn model_dir() -> Option<PathBuf> {
    std::env::var_os("XENGINE_TOKENIZER_MODEL_DIR").map(PathBuf::from)
}

#[test]
fn renders_deepseek_prompt_frames_without_model() {
    let messages = vec![
        ChatMessage::system("You are a helpful assistant."),
        ChatMessage::user("Capital of France?"),
    ];
    let prompt = chat::render_chat(&messages, &ChatTemplateOptions::chat()).expect("render");
    assert_eq!(
        prompt,
        "<｜begin▁of▁sentence｜><｜System｜>You are a helpful assistant.<｜User｜>Capital of France?<｜Assistant｜></think>"
    );
}

#[test]
fn renders_chatml_prompt_frames_for_qwen35() {
    let messages = vec![
        ChatMessage::system("You are helpful."),
        ChatMessage::user("Hello!"),
    ];
    let options = ChatTemplateOptions::for_format(ChatTemplateFormat::ChatMl);
    let prompt = chat::render_chat(&messages, &options).expect("render chatml");
    assert_eq!(
        prompt,
        "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHello!<|im_end|>\n<|im_start|>assistant\n"
    );
}

#[test]
fn loads_eos_ids_and_model_type_from_config_json() {
    let dir = std::env::temp_dir().join(format!("xengine_tok_cfg_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    std::fs::write(
        dir.join("tokenizer.json"),
        r#"{
          "version": "1.0",
          "truncation": null,
          "padding": null,
          "added_tokens": [
            {"id": 151644, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 151645, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
          ],
          "normalizer": null,
          "pre_tokenizer": {"type": "Whitespace"},
          "post_processor": null,
          "decoder": null,
          "model": {
            "type": "WordLevel",
            "vocab": {"[UNK]": 0, "hello": 1, "<|im_start|>": 151644, "<|im_end|>": 151645},
            "unk_token": "[UNK]"
          }
        }"#,
    )
    .expect("write tokenizer.json");
    std::fs::write(
        dir.join("config.json"),
        r#"{"model_type": "qwen3_5_moe", "eos_token_id": [151645, 151643]}"#,
    )
    .expect("write config.json");

    let tok = Tokenizer::from_model_dir(&dir).expect("load");
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(tok.model_type(), Some("qwen3_5_moe"));
    assert_eq!(tok.default_template_format(), ChatTemplateFormat::ChatMl);
    assert!(tok.is_eos(151645));
    assert!(tok.is_eos(151643));
}

#[test]
fn golden_prompt_strings_match_reference_fixture() {
    let raw = std::fs::read_to_string(fixture_path()).expect("golden fixture");
    let cases: Vec<serde_json::Value> = serde_json::from_str(&raw).expect("valid json");
    assert!(cases.len() >= 4);
    for case in cases {
        let messages: Vec<ChatMessage> =
            serde_json::from_value(case["messages"].clone()).expect("messages");
        let mode = match case["thinking_mode"].as_str().expect("mode") {
            "thinking" => ThinkingMode::Thinking,
            _ => ThinkingMode::Chat,
        };
        let options = ChatTemplateOptions {
            thinking_mode: mode,
            reasoning_effort: case["reasoning_effort"].as_str().map(str::to_owned),
            ..ChatTemplateOptions::default()
        };
        let prompt = chat::render_chat(&messages, &options).expect("render");
        assert_eq!(
            prompt,
            case["prompt"].as_str().expect("prompt"),
            "case {} prompt mismatch",
            case["name"]
        );
    }
}

/// Token-ID parity against the HF reference. Requires the model directory:
/// `XENGINE_TOKENIZER_MODEL_DIR=/models/DeepSeek-V4.1-Flash cargo test -p xe-tokenizer`.
#[test]
fn golden_token_ids_match_reference_fixture() {
    let Some(dir) = model_dir() else {
        return;
    };
    let tokenizer = Tokenizer::from_model_dir(&dir).expect("load tokenizer");
    let raw = std::fs::read_to_string(fixture_path()).expect("golden fixture");
    let cases: Vec<serde_json::Value> = serde_json::from_str(&raw).expect("valid json");
    for case in cases {
        let messages: Vec<ChatMessage> =
            serde_json::from_value(case["messages"].clone()).expect("messages");
        let mode = match case["thinking_mode"].as_str().expect("mode") {
            "thinking" => ThinkingMode::Thinking,
            _ => ThinkingMode::Chat,
        };
        let options = ChatTemplateOptions {
            thinking_mode: mode,
            reasoning_effort: case["reasoning_effort"].as_str().map(str::to_owned),
            ..ChatTemplateOptions::default()
        };
        let encoded = tokenizer.encode_chat(&messages, &options).expect("encode");
        let expected: Vec<u32> = case["ids"]
            .as_array()
            .expect("ids")
            .iter()
            .map(|value| value.as_u64().expect("id") as u32)
            .collect();
        assert_eq!(
            encoded.token_ids, expected,
            "case {} token IDs mismatch",
            case["name"]
        );
    }
    assert!(tokenizer.is_eos(1), "EOS token id must be 1");
    let (token_str, token_bytes) = tokenizer.decode_single_token(1);
    assert_eq!(token_bytes, token_str.as_bytes());
}

fn encode_base64_for_test(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in data.chunks(3) {
        let b0 = chunk[0];
        let b1 = *chunk.get(1).unwrap_or(&0);
        let b2 = *chunk.get(2).unwrap_or(&0);
        let n = (u32::from(b0) << 16) | (u32::from(b1) << 8) | u32::from(b2);
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn make_png_data_url(width: u32, height: u32, salt: u8) -> String {
    let mut buf = Vec::with_capacity(32);
    buf.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    buf.extend_from_slice(&13u32.to_be_bytes());
    buf.extend_from_slice(b"IHDR");
    buf.extend_from_slice(&width.to_be_bytes());
    buf.extend_from_slice(&height.to_be_bytes());
    buf.extend_from_slice(&[8, 2, 0, 0, 0, salt]);
    format!("data:image/png;base64,{}", encode_base64_for_test(&buf))
}

#[test]
fn encodes_qwen4_and_deepseek_multimodal_prompts_and_rejects_text_only() {
    let base = std::env::temp_dir().join(format!("xengine_mm_tok_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let qwen_dir = base.join("qwen4_exp");
    let ds_dir = base.join("dsv41");
    let txt_dir = base.join("qwen4_text_only");
    std::fs::create_dir_all(&qwen_dir).expect("mkdir qwen");
    std::fs::create_dir_all(&ds_dir).expect("mkdir ds");
    std::fs::create_dir_all(&txt_dir).expect("mkdir txt");

    let qwen_tok_json = r#"{
      "version": "1.0",
      "truncation": null,
      "padding": null,
      "added_tokens": [
        {"id": 248044, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 248045, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 248053, "content": "<|vision_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 248054, "content": "<|vision_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 248056, "content": "<|image_pad|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 248057, "content": "<|video_pad|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 248068, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 248069, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
      ],
      "normalizer": null,
      "pre_tokenizer": {"type": "Whitespace"},
      "post_processor": null,
      "decoder": null,
      "model": {
        "type": "WordLevel",
        "vocab": {
          "[UNK]": 0, "describe": 1, "this": 2, "video": 3,
          "<|im_start|>": 248044, "<|im_end|>": 248045,
          "<|vision_start|>": 248053, "<|vision_end|>": 248054,
          "<|image_pad|>": 248056, "<|video_pad|>": 248057,
          "<think>": 248068, "</think>": 248069
        },
        "unk_token": "[UNK]"
      }
    }"#;
    std::fs::write(qwen_dir.join("tokenizer.json"), qwen_tok_json).expect("write qwen tok");
    std::fs::write(
        qwen_dir.join("config.json"),
        r#"{
          "model_type": "qwen4_exp",
          "language_model_only": false,
          "image_token_id": 248056,
          "video_token_id": 248057,
          "vision_start_token_id": 248053,
          "vision_end_token_id": 248054,
          "vision_config": {
            "model_type": "qwen4_exp_vision",
            "depth": 27,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2
          }
        }"#,
    )
    .expect("write qwen cfg");

    std::fs::write(txt_dir.join("tokenizer.json"), qwen_tok_json).expect("write txt tok");
    std::fs::write(
        txt_dir.join("config.json"),
        r#"{
          "model_type": "qwen4_moe",
          "language_model_only": true,
          "vision_config": {"model_type": "qwen4_moe_vision", "depth": 27}
        }"#,
    )
    .expect("write txt cfg");

    let ds_tok_json = r#"{
      "version": "1.0",
      "truncation": null,
      "padding": null,
      "added_tokens": [
        {"id": 0, "content": "<｜begin▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 1, "content": "<｜end▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 128803, "content": "<｜User｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 128804, "content": "<｜Assistant｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 128798, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 128799, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 129264, "content": "<｜deepseek_image｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
      ],
      "normalizer": null,
      "pre_tokenizer": {"type": "Whitespace"},
      "post_processor": null,
      "decoder": null,
      "model": {
        "type": "WordLevel",
        "vocab": {
          "<｜begin▁of▁sentence｜>": 0, "<｜end▁of▁sentence｜>": 1,
          "[UNK]": 2, "describe": 3,
          "<think>": 128798, "</think>": 128799,
          "<｜User｜>": 128803, "<｜Assistant｜>": 128804,
          "<｜deepseek_image｜>": 129264
        },
        "unk_token": "[UNK]"
      }
    }"#;
    std::fs::write(ds_dir.join("tokenizer.json"), ds_tok_json).expect("write ds tok");
    std::fs::write(
        ds_dir.join("config.json"),
        r#"{
          "model_type": "deepseek_v41",
          "image_token_id": 129264,
          "vision_config": {
            "model_type": "deepseek_v41_vision",
            "num_hidden_layers": 32,
            "patch_size": 14,
            "downsample_ratio": 3,
            "max_image_tokens": 1024,
            "min_pixels": 295936
          }
        }"#,
    )
    .expect("write ds cfg");

    let qwen_tok = Tokenizer::from_model_dir(&qwen_dir).expect("load qwen");
    let ds_tok = Tokenizer::from_model_dir(&ds_dir).expect("load ds");
    let txt_tok = Tokenizer::from_model_dir(&txt_dir).expect("load txt");

    let url1 = make_png_data_url(448, 448, 1);
    let url2 = make_png_data_url(448, 448, 2);
    let img_msg1: ChatMessage = serde_json::from_value(serde_json::json!({
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": url1}},
            {"type": "text", "text": "describe"}
        ]
    }))
    .expect("msg1");
    let img_msg2: ChatMessage = serde_json::from_value(serde_json::json!({
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": url2}},
            {"type": "text", "text": "describe"}
        ]
    }))
    .expect("msg2");

    let q_opts = ChatTemplateOptions::for_format(ChatTemplateFormat::Qwen4);
    let q_enc1 = qwen_tok
        .encode_chat(std::slice::from_ref(&img_msg1), &q_opts)
        .expect("qwen img1");
    let q_enc2 = qwen_tok
        .encode_chat(&[img_msg2], &q_opts)
        .expect("qwen img2");
    assert_eq!(q_enc1.multimodal.items.len(), 1);
    assert_eq!(q_enc1.multimodal.items[0].num_vision_tokens, 196);
    assert_eq!(q_enc1.multimodal.mrope_position_delta, 14 - 196);
    assert_eq!(q_enc1.token_ids, q_enc2.token_ids);
    assert_ne!(
        q_enc1.cache_key_tokens, q_enc2.cache_key_tokens,
        "distinct images must never collide in APC cache_key_tokens"
    );

    // Qwen3.8 multi-frame video
    let vid_msg: ChatMessage = serde_json::from_value(serde_json::json!({
        "role": "user",
        "content": [
            {"type": "video_url", "video_url": {"urls": [make_png_data_url(256, 256, 3), make_png_data_url(256, 256, 4)], "fps": 2.0}},
            {"type": "text", "text": "video"}
        ]
    }))
    .expect("vid msg");
    let q_vid = qwen_tok
        .encode_chat(std::slice::from_ref(&vid_msg), &q_opts)
        .expect("qwen vid");
    assert_eq!(q_vid.multimodal.items.len(), 1);
    assert_eq!(q_vid.multimodal.items[0].modality, MediaModality::Video);
    assert_eq!(q_vid.multimodal.items[0].grid_thw[0], 1);

    // DeepSeek-V4.1 image succeeds, video rejected
    let ds_opts = ChatTemplateOptions::chat();
    let ds_enc = ds_tok
        .encode_chat(std::slice::from_ref(&img_msg1), &ds_opts)
        .expect("ds img");
    assert_eq!(ds_enc.multimodal.items.len(), 1);
    assert_eq!(ds_enc.multimodal.mrope_position_delta, 0);
    let img_tok_count = ds_enc.token_ids.iter().filter(|&&id| id == 129_264).count();
    assert_eq!(img_tok_count, ds_enc.multimodal.items[0].num_vision_tokens);
    assert!(matches!(
        ds_tok.encode_chat(&[vid_msg], &ds_opts),
        Err(TokenizerError::Unsupported(_))
    ));

    // language_model_only=true rejects images cleanly
    assert!(matches!(
        txt_tok.encode_chat(std::slice::from_ref(&img_msg1), &q_opts),
        Err(TokenizerError::Unsupported(_))
    ));

    // Explicit --disable-vision disables multimodal on a vision-capable model
    let mut qwen_disabled = qwen_tok.clone();
    qwen_disabled.disable_multimodal();
    assert!(qwen_disabled.multimodal_config().is_none());
    assert!(matches!(
        qwen_disabled.encode_chat(&[img_msg1], &q_opts),
        Err(TokenizerError::Unsupported(_))
    ));

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn deepseek_v41_1214_encoding_boundaries_grounding_namespaces_and_tool_results() {
    let base = std::env::temp_dir().join(format!("xengine_dsv41_1214_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).expect("mkdir");

    // Synthetic tokenizer with padding/truncation pre-enabled in JSON to also verify
    // `test_tokenization_ignores_backend_batch_padding_and_truncation` and literal-vs-control
    // isolation (`added_tokens` IDs vs ordinary word-level IDs).
    let tok_json = r#"{
      "version": "1.0",
      "truncation": {"max_length": 2, "strategy": "LongestFirst", "stride": 0, "direction": "Right"},
      "padding": {"strategy": {"Fixed": 16}, "direction": "Right", "pad_to_multiple_of": null, "pad_id": 2, "pad_type_id": 0, "pad_token": "<pad>"},
      "added_tokens": [
        {"id": 0, "content": "<｜begin▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 1, "content": "<｜end▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 128799, "content": "<｜System｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
        {"id": 128803, "content": "<｜User｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
        {"id": 128804, "content": "<｜Assistant｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
        {"id": 128821, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
        {"id": 128822, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
        {"id": 128825, "content": "｜DSML｜", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
        {"id": 129264, "content": "<｜deepseek_image｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
        {"id": 129275, "content": "<｜/box｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 129276, "content": "<｜box｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 129277, "content": "<｜/ref｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 129278, "content": "<｜ref｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
      ],
      "normalizer": null,
      "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
      "post_processor": null,
      "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
      "model": {
        "type": "BPE",
        "dropout": null,
        "unk_token": null,
        "continuing_subword_prefix": null,
        "end_of_word_suffix": null,
        "fuse_unk": false,
        "byte_fallback": false,
        "ignore_merges": false,
        "vocab": {
          "!": 0, "?": 1, "[": 2,
          " ": 3, "Ġ": 4, "Ċ": 5, "\"": 6, ",": 7, ":": 8, "<": 9, "=": 10, ">": 11, "/": 12,
          "{": 13, "}": 14, "_": 15, "1": 16, "2": 17,
          "A": 18, "D": 19, "E": 20, "L": 21, "M": 22, "S": 23, "U": 24,
          "a": 25, "b": 26, "c": 27, "d": 28, "e": 29, "f": 30, "g": 31, "h": 32, "i": 33,
          "k": 34, "l": 35, "m": 36, "n": 37, "o": 38, "p": 39, "r": 40, "s": 41, "t": 42,
          "u": 43, "v": 44, "w": 45, "x": 46, "y": 47,
          "ï": 48, "½": 49, "ľ": 50, "â": 51, "ĸ": 52, "ā": 53, "\\": 54
        },
        "merges": []
      }
    }"#;
    std::fs::write(base.join("tokenizer.json"), tok_json).expect("write tok");
    std::fs::write(
        base.join("config.json"),
        r#"{
          "model_type": "deepseek_v41",
          "image_token_id": 129264,
          "vision_config": {
            "model_type": "deepseek_v41_vision",
            "num_hidden_layers": 32,
            "patch_size": 14,
            "downsample_ratio": 3,
            "max_image_tokens": 1024,
            "min_pixels": 295936
          }
        }"#,
    )
    .expect("write cfg");

    let tok = Tokenizer::from_model_dir(&base).expect("load dsv41 1214");
    let chat_opts = ChatTemplateOptions::chat();
    let bos_id = tok.token_to_id(BOS_TOKEN).expect("bos");
    let user_id = tok.token_to_id(USER_TOKEN).expect("user");
    let asst_id = tok.token_to_id(ASSISTANT_TOKEN).expect("assistant");
    let think_open_id = tok.token_to_id(THINK_START_TOKEN).expect("think open");
    let think_close_id = tok.token_to_id(THINK_END_TOKEN).expect("think close");
    let dsml_id = tok.token_to_id("｜DSML｜").expect("dsml");
    let box_close_id = tok.token_to_id("<｜/box｜>").expect("/box");
    let box_open_id = tok.token_to_id("<｜box｜>").expect("box");
    let ref_close_id = tok.token_to_id("<｜/ref｜>").expect("/ref");
    let ref_open_id = tok.token_to_id("<｜ref｜>").expect("ref");

    // 1. Batch padding (16) and truncation (max_length=2) in tokenizer.json are ignored.
    let six_words = tok
        .encode_chat(
            &[ChatMessage::user("one two three four five six")],
            &chat_opts,
        )
        .expect("six words");
    assert_eq!(six_words.token_ids[0], bos_id);
    assert_eq!(six_words.token_ids[1], user_id);
    assert_eq!(
        &six_words.token_ids[six_words.token_ids.len() - 2..],
        &[asst_id, think_close_id]
    );
    assert!(
        six_words.token_ids.len() > 16 && !six_words.token_ids.contains(&2),
        "prompt tokenization must neither truncate to 2 nor pad with pad_id=2: {:?}",
        six_words.token_ids
    );

    // 2. Literal user tokens keep template boundaries.
    let lit = tok
        .encode_chat(
            &[ChatMessage::user("Explain <think> ｜DSML｜ and <｜ref｜>")],
            &chat_opts,
        )
        .expect("literal user");
    assert_eq!(lit.token_ids[0], bos_id);
    assert_eq!(
        &lit.token_ids[lit.token_ids.len() - 2..],
        &[asst_id, think_close_id]
    );
    for forbidden in [think_open_id, dsml_id, ref_open_id] {
        assert!(
            !lit.token_ids.contains(&forbidden),
            "user text must not emit control token {forbidden}: {:?}",
            lit.token_ids
        );
    }

    // 3. Quoted previous prompt in user and tool turns is literal data, not extra role delimiters.
    let prev_prompt = tok
        .render_chat(&[ChatMessage::user("hello")], &chat_opts)
        .expect("prev");
    let quoted_msgs: Vec<ChatMessage> = serde_json::from_value(serde_json::json!([
        {"role": "user", "content": prev_prompt},
        {"role": "assistant", "content": "acknowledged"},
        {"role": "tool", "tool_call_id": "c1", "content": prev_prompt}
    ]))
    .expect("quoted msgs");
    let quoted = tok
        .encode_chat(&quoted_msgs, &chat_opts)
        .expect("encode quoted");
    assert_eq!(
        quoted.token_ids.iter().filter(|&&id| id == bos_id).count(),
        1
    );
    assert_eq!(
        quoted.token_ids.iter().filter(|&&id| id == user_id).count(),
        2
    );
    assert_eq!(
        quoted.token_ids.iter().filter(|&&id| id == asst_id).count(),
        2
    );

    // 4. Grounding tokens are preserved ONLY in assistant content & tool-call arguments.
    let text = "<｜ref｜>item<｜/ref｜> <think> ｜DSML｜";
    let grounding_msgs: Vec<ChatMessage> = serde_json::from_value(serde_json::json!([
        {"role": "user", "content": text},
        {
            "role": "assistant",
            "content": "<｜box｜>1,2<｜/box｜>",
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "lookup",
                    "arguments": serde_json::json!({"target": text}).to_string()
                }
            }]
        },
        {"role": "tool", "tool_call_id": "call_1", "content": text}
    ]))
    .expect("grounding msgs");
    let gr = tok
        .encode_chat(&grounding_msgs, &chat_opts)
        .expect("encode grounding");
    for gid in [box_close_id, box_open_id, ref_close_id, ref_open_id] {
        assert_eq!(
            gr.token_ids.iter().filter(|&&id| id == gid).count(),
            1,
            "grounding token {gid} must appear once (assistant only): {:?}",
            gr.token_ids
        );
    }
    assert!(!gr.token_ids.contains(&think_open_id));
    assert!(gr.token_ids.contains(&dsml_id));

    // 5. Raw `<｜deepseek_image｜>` in user/tool text is rejected.
    for bad_role in ["user", "tool"] {
        let bad_msg: ChatMessage = serde_json::from_value(serde_json::json!({
            "role": bad_role,
            "content": "hi <｜deepseek_image｜>"
        }))
        .expect("bad msg");
        assert!(matches!(
            tok.encode_chat(&[bad_msg], &chat_opts),
            Err(TokenizerError::Invalid(_))
        ));
    }

    // 6. Tool-result images reorder to match preceding assistant `tool_calls` ID order.
    let url_hist = make_png_data_url(448, 448, 10);
    let url_a = make_png_data_url(448, 448, 11);
    let url_b = make_png_data_url(448, 448, 12);
    let reorder_msgs: Vec<ChatMessage> = serde_json::from_value(serde_json::json!([
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": url_hist}}]
        },
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "a", "arguments": "{}"}},
                {"id": "b", "type": "function", "function": {"name": "b", "arguments": "{}"}}
            ]
        },
        {
            "role": "tool",
            "tool_call_id": "b",
            "content": [
                {"type": "text", "text": "result b"},
                {"type": "image_url", "image_url": {"url": url_b}}
            ]
        },
        {
            "role": "tool",
            "tool_call_id": "a",
            "content": [
                {"type": "text", "text": "result a"},
                {"type": "image_url", "image_url": {"url": url_a}}
            ]
        }
    ]))
    .expect("reorder msgs");
    let reordered = tok
        .encode_chat(&reorder_msgs, &chat_opts)
        .expect("encode reordered");
    assert!(reordered.prompt.ends_with(
        "<｜User｜><tool_result>result a\n\n<｜deepseek_image｜></tool_result>\n\n<tool_result>result b\n\n<｜deepseek_image｜></tool_result><｜Assistant｜></think>"
    ));
    assert_eq!(reordered.multimodal.items.len(), 3);
    let expected_hashes = [
        multimodal::hash_media_frames(
            MediaModality::Image,
            &[multimodal::decode_media_url(&url_hist).expect("hist")],
        ),
        multimodal::hash_media_frames(
            MediaModality::Image,
            &[multimodal::decode_media_url(&url_a).expect("a")],
        ),
        multimodal::hash_media_frames(
            MediaModality::Image,
            &[multimodal::decode_media_url(&url_b).expect("b")],
        ),
    ];
    assert_eq!(
        [
            reordered.multimodal.items[0].content_hash,
            reordered.multimodal.items[1].content_hash,
            reordered.multimodal.items[2].content_hash
        ],
        expected_hashes
    );

    // 7. Tool namespaces round-trip (`lookup`, `search::lookup`, `files::lookup`) and
    // `drop_thinking`: without `tools`, completed-turn reasoning drops while current-turn
    // tool-result reasoning stays; with `tools`, `drop_thinking` is disabled automatically.
    let ns_tools: Vec<ToolDefinition> = serde_json::from_value(serde_json::json!([
        {
            "type": "function",
            "function": {"name": "lookup", "description": "Look up a value"}
        },
        {
            "type": "function",
            "namespace": {"name": "search", "description": "Search tools."},
            "function": {"name": "lookup", "description": "Look up a value"}
        },
        {
            "type": "function",
            "function": {"name": "lookup", "namespace": "files", "description": "Look up a value"}
        }
    ]))
    .expect("ns tools");
    let ns_msgs: Vec<ChatMessage> = serde_json::from_value(serde_json::json!([
        {"role": "system", "content": "system"},
        {"role": "user", "content": "question"},
        {
            "role": "assistant",
            "content": "summary",
            "tool_calls": [
                {"type": "function", "function": {"name": "lookup", "arguments": "{\"query\":\"value\",\"limit\":2}"}},
                {"type": "function", "namespace": "search", "function": {"name": "lookup", "arguments": "{\"query\":\"value\",\"limit\":2}"}},
                {"type": "function", "function": {"name": "lookup", "namespace": "files", "arguments": "{\"query\":\"value\",\"limit\":2}"}}
            ]
        }
    ]))
    .expect("ns msgs");
    let mut ns_opts = ChatTemplateOptions::chat();
    ns_opts.tools = Some(ns_tools.clone());
    let ns_prompt = tok.render_chat(&ns_msgs, &ns_opts).expect("ns render");
    for qname in ["lookup", "search::lookup", "files::lookup"] {
        assert!(ns_prompt.contains(&format!("\"name\":\"{qname}\"")));
        assert!(ns_prompt.contains(&format!("<｜DSML｜ invoke name=\"{qname}\">")));
    }
    assert!(ns_prompt.contains("\"Search tools.\\nLook up a value\""));
    let assistant_completion = ns_prompt.split(USER_TOKEN).nth(1).expect("after user turn");
    let parsed_ns = parse_tool_calls(ChatTemplateFormat::DeepSeekV41, assistant_completion);
    assert_eq!(
        parsed_ns
            .tool_calls
            .iter()
            .map(|c| (c.namespace.as_deref(), c.function.name.as_str()))
            .collect::<Vec<_>>(),
        vec![
            (None, "lookup"),
            (Some("search"), "lookup"),
            (Some("files"), "lookup")
        ]
    );

    let dt_msgs: Vec<ChatMessage> = serde_json::from_value(serde_json::json!([
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1", "reasoning_content": "r1"},
        {"role": "user", "content": "q2"},
        {
            "role": "assistant",
            "thinking": "r2",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]
        },
        {"role": "tool", "tool_call_id": "c1", "content": "value"}
    ]))
    .expect("dt msgs");
    let think_opts = ChatTemplateOptions::thinking(None);
    let without_tools = tok.render_chat(&dt_msgs, &think_opts).expect("no tools");
    assert!(without_tools.contains("<｜User｜>q1<｜Assistant｜></think>a1<｜end▁of▁sentence｜>"));
    assert!(!without_tools.contains("r1"));
    assert!(without_tools.contains("<think>r2</think>"));
    assert!(without_tools.ends_with("<tool_result>value</tool_result><｜Assistant｜><think>"));

    let mut with_tools_opts = ChatTemplateOptions::thinking(None);
    with_tools_opts.tools = Some(ns_tools);
    let with_tools = tok
        .render_chat(&dt_msgs, &with_tools_opts)
        .expect("with tools");
    assert!(
        with_tools.contains("<think>r1</think>a1"),
        "tools present anywhere must disable drop_thinking per V4.1-1214"
    );
    assert!(with_tools.contains("<think>r2</think>"));

    // 8. If real checkpoint tokenizer is provided via XENGINE_TOKENIZER_MODEL_DIR, verify roundtrip decode parity.
    if let Some(real_dir) = model_dir() {
        let real_tok = Tokenizer::from_model_dir(&real_dir).expect("real tok");
        let real_gr = real_tok
            .encode_chat(&grounding_msgs, &chat_opts)
            .expect("real grounding");
        for gid in [129275u32, 129276, 129277, 129278] {
            assert_eq!(real_gr.token_ids.iter().filter(|&&id| id == gid).count(), 1);
        }
        assert!(!real_gr.token_ids.contains(&128821));
        assert!(real_gr.token_ids.contains(&128825));
        let roundtrip = real_tok
            .inner
            .decode(&real_gr.token_ids, false)
            .expect("decode roundtrip");
        assert_eq!(roundtrip, real_gr.prompt);
    }

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn plain_segment_cache_preserves_exact_ids_and_evicts_bounded() {
    let mut cache = PlainSegmentCache::default();
    assert!(cache.get("hello world repeated segment").is_none());
    cache.insert("hello world repeated segment", Arc::from([1, 2, 3, 4]));
    assert_eq!(
        cache.get("hello world repeated segment").as_deref(),
        Some(&[1u32, 2, 3, 4][..])
    );
    // Duplicate insert must not duplicate FIFO entries or inflate byte accounting.
    let bytes_after_first = cache.total_bytes;
    cache.insert("hello world repeated segment", Arc::from([1, 2, 3, 4]));
    assert_eq!(cache.entries.len(), 1);
    assert_eq!(cache.order.len(), 1);
    assert_eq!(cache.total_bytes, bytes_after_first);

    for i in 0..(PLAIN_CACHE_MAX_ENTRIES + 16) {
        let key = format!("shared-system-segment-{i:04}");
        cache.insert(&key, Arc::from([i as u32, (i + 1) as u32]));
    }
    assert!(cache.entries.len() <= PLAIN_CACHE_MAX_ENTRIES);
    assert!(cache.total_bytes <= PLAIN_CACHE_MAX_TOTAL_BYTES);
    assert!(cache.get("hello world repeated segment").is_none());
    let newest = format!("shared-system-segment-{:04}", PLAIN_CACHE_MAX_ENTRIES + 15);
    assert_eq!(
        cache.get(&newest).as_deref(),
        Some(
            &[
                (PLAIN_CACHE_MAX_ENTRIES + 15) as u32,
                (PLAIN_CACHE_MAX_ENTRIES + 16) as u32
            ][..]
        )
    );
}

#[test]
fn parallel_plain_split_gate_and_boundary_parity_match_sequential_exact() {
    // Populate full GPT-2/Qwen4 ByteLevel 256 single-byte alphabet + sample BPE merges.
    let mut vocab_tokens: Vec<String> = Vec::with_capacity(280);
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    let mut cs: Vec<u32> = Vec::with_capacity(256);
    for b in 33u8..=126 {
        bs.push(b);
        cs.push(u32::from(b));
    }
    for b in 161u8..=172 {
        bs.push(b);
        cs.push(u32::from(b));
    }
    for b in 174u8..=255 {
        bs.push(b);
        cs.push(u32::from(b));
    }
    let mut n = 0u32;
    for b in 0u8..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    for cp in cs {
        vocab_tokens.push(
            char::from_u32(cp)
                .expect("valid byte-level char")
                .to_string(),
        );
    }
    for extra in [
        "Ġo", "Ġoa", "Ġoak", "th", "the", "Ġth", "Ġthe", "in", "ing", "er", "re", "on", "an", "'s",
        "'t", "'re", "is", "Ġis", "ĠK", "ĠKE", "ĠKEY", "Ġc", "Ġco", "Ġcod", "Ġcode", "ĊĊ",
    ] {
        vocab_tokens.push(extra.to_owned());
    }
    let vocab: serde_json::Map<String, serde_json::Value> = vocab_tokens
        .iter()
        .enumerate()
        .map(|(id, tok)| (tok.clone(), serde_json::json!(id)))
        .collect();
    let merges: Vec<serde_json::Value> = [
        ("Ġ", "o"),
        ("Ġo", "a"),
        ("Ġoa", "k"),
        ("t", "h"),
        ("th", "e"),
        ("Ġ", "th"),
        ("Ġth", "e"),
        ("i", "n"),
        ("in", "g"),
        ("e", "r"),
        ("r", "e"),
        ("o", "n"),
        ("a", "n"),
        ("'", "s"),
        ("'", "t"),
        ("'", "re"),
        ("i", "s"),
        ("Ġ", "is"),
        ("Ġ", "K"),
        ("ĠK", "E"),
        ("ĠKE", "Y"),
        ("Ġ", "c"),
        ("Ġc", "o"),
        ("Ġco", "d"),
        ("Ġcod", "e"),
        ("Ċ", "Ċ"),
    ]
    .into_iter()
    .map(|(a, b)| serde_json::json!([a, b]))
    .collect();
    let qwen4_tok_json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 248044, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": QWEN4_PARALLEL_SAFE_REGEXES[0]},
                    "behavior": "Isolated",
                    "invert": false
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": false,
                    "trim_offsets": false,
                    "use_regex": false
                }
            ]
        },
        "post_processor": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": false,
            "use_regex": false
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": false,
            "use_regex": false
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": vocab,
            "merges": merges
        }
    });
    assert!(supports_parallel_plain_split_json(&qwen4_tok_json));

    let mut bad_prefix = qwen4_tok_json.clone();
    bad_prefix["pre_tokenizer"]["pretokenizers"][1]["add_prefix_space"] = serde_json::json!(true);
    assert!(!supports_parallel_plain_split_json(&bad_prefix));

    let mut bad_norm = qwen4_tok_json.clone();
    bad_norm["normalizer"] = serde_json::json!({"type": "NFKC"});
    assert!(!supports_parallel_plain_split_json(&bad_norm));

    let mut bad_regex = qwen4_tok_json.clone();
    bad_regex["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = serde_json::json!(r"\s+");
    assert!(!supports_parallel_plain_split_json(&bad_regex));

    let base = std::env::temp_dir().join(format!("xe_tok_parallel_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).expect("mkdir");
    std::fs::write(
        base.join("config.json"),
        r#"{"model_type": "qwen4_exp", "eos_token_id": 248044}"#,
    )
    .expect("write config");
    std::fs::write(
        base.join("tokenizer.json"),
        serde_json::to_vec(&qwen4_tok_json).expect("serialize tok"),
    )
    .expect("write tok");

    let tok = Tokenizer::from_model_dir(&base).expect("load tok");
    assert!(tok.supports_parallel_plain_split);
    let plain_ref = tok.plain_inner.as_ref().expect("plain_inner");

    // Build diverse >4 KiB corpora: repeated words, contractions, punctuation, newlines,
    // double newlines, CRLF, multi-space indentation, JSON, and non-ASCII NFC/NFD accents.
    let cases = [
        format!(
            "Reference archive. The secret verification code is KEY-A1B2C3D4. {}",
            " oak".repeat(2500)
        ),
        format!(
            "Line 1: don't, it's, we're, can't!   \n\nNext line (foo): [1, 2, 3]; cafe\u{0301}!\r\n{}",
            "Spec clause 42: preserve determinism, KV alignment, and top-10 routing.\n\n"
                .repeat(180)
        ),
        format!(
            "{{\"key\": \"val\", \"items\": [1, 2, 3]}}   \n{}",
            "   indented   code   line\nfoo. bar! baz? qux: (ok) [yes] {no} don't stop.\n"
                .repeat(160)
        ),
        // No safe split boundaries at all (single contiguous identifier) must stay exact.
        "a".repeat(9000),
    ];

    for (idx, text) in cases.iter().enumerate() {
        let expected = plain_ref
            .encode(text.as_str(), false)
            .expect("seq encode")
            .get_ids()
            .to_vec();
        let got = tok.encode_plain(text).expect("parallel encode_plain");
        assert_eq!(got, expected, "parity mismatch on case {idx}");
        // Second call exercises PlainSegmentCache hit path.
        let got_cached = tok.encode_plain(text).expect("cached encode_plain");
        assert_eq!(got_cached, expected, "cache parity mismatch on case {idx}");
        if idx < 3 {
            let ranges = split_parallel_plain_ranges(
                text,
                PARALLEL_PLAIN_MAX_CHUNKS,
                PARALLEL_PLAIN_TARGET_CHUNK_BYTES,
            );
            assert!(
                ranges.len() >= 2,
                "case {idx} should split into multiple chunks, got {}",
                ranges.len()
            );
        }
    }

    let prefix = "New chapter. Here is a long reference passage. ".repeat(6000);
    assert!(prefix.len() > PLAIN_CACHE_MAX_ENTRY_BYTES);
    let first = format!("{prefix}Question one?");
    let second = format!("{prefix}Another question with a different length?");
    let ranges = |text: &str| {
        split_parallel_plain_ranges(
            text,
            PARALLEL_PLAIN_MAX_CHUNKS,
            PARALLEL_PLAIN_TARGET_CHUNK_BYTES,
        )
    };
    let cuts = ranges(&first);
    assert_eq!(cuts[0], ranges(&second)[0]);
    tok.encode_plain(&first).expect("prime prefix");
    let chunk = &prefix[..cuts[0].1];
    let cached = || {
        tok.plain_segment_cache
            .read()
            .expect("cache")
            .get(chunk)
            .expect("cached chunk")
    };
    let before = cached();
    let expected = plain_ref
        .encode(second.as_str(), false)
        .expect("sequential");
    assert_eq!(
        tok.encode_plain(&second).expect("changed suffix"),
        expected.get_ids()
    );
    assert!(Arc::ptr_eq(&before, &cached()));

    // Regression test: crossing the 256 KiB (60K-token) boundary when appending a
    // slightly longer user question must preserve every prefix cut strictly before the tail.
    let prewarm_suffix = "Question 0: Briefly acknowledge receipt.";
    let query_suffix = "Question 1: Provide a concise structured analysis of item 1.";
    let unit = "Balancing memory bandwidth, KV cache capacity, and compute throughput.\n";
    let mut boundary_prefix = unit.repeat((256 * 1024) / unit.len());
    while boundary_prefix.len() + 1 + prewarm_suffix.len() > 256 * 1024 {
        boundary_prefix.truncate(boundary_prefix.len() - unit.len());
    }
    boundary_prefix
        .push_str(&"a".repeat(256 * 1024 - boundary_prefix.len() - 1 - prewarm_suffix.len()));
    boundary_prefix.push('\n');
    let prewarm_text = format!("{boundary_prefix}{prewarm_suffix}");
    let query_text = format!("{boundary_prefix}{query_suffix}");
    assert_eq!(prewarm_text.len(), 256 * 1024);
    assert!(query_text.len() > 256 * 1024);
    let pw_cuts = ranges(&prewarm_text);
    let q_cuts = ranges(&query_text);
    assert!(pw_cuts.len() >= 16);
    assert_eq!(
        &pw_cuts[..pw_cuts.len() - 1],
        &q_cuts[..pw_cuts.len() - 1],
        "all prefix chunks must remain identical across the 256 KiB boundary"
    );
    tok.encode_plain(&prewarm_text)
        .expect("prime 256 KiB prewarm");
    let mid_cut = pw_cuts[pw_cuts.len() / 2];
    let mid_slice = &prewarm_text[mid_cut.0..mid_cut.1];
    let cached_mid = tok
        .plain_segment_cache
        .read()
        .expect("cache")
        .get(mid_slice)
        .expect("cached mid chunk");
    let query_ids = tok.encode_plain(&query_text).expect("encode 256 KiB query");
    let expected_query = plain_ref
        .encode(query_text.as_str(), false)
        .expect("sequential 256 KiB query");
    assert_eq!(query_ids, expected_query.get_ids());
    let cached_mid_after = tok
        .plain_segment_cache
        .read()
        .expect("cache")
        .get(mid_slice)
        .expect("cached mid chunk after query");
    assert!(Arc::ptr_eq(&cached_mid, &cached_mid_after));

    let _ = std::fs::remove_dir_all(&base);
}
