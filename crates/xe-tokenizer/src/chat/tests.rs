use super::*;

#[test]
fn deepseek_required_suffix_preserves_tool_schema_and_instruction() -> Result<()> {
    let mut opts = ChatTemplateOptions {
        format: ChatTemplateFormat::DeepSeekV41,
        tool_choice: Some(ToolChoice::Mode("required".into())),
        tools: Some(serde_json::from_str(r#"[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{}}}}]"#).expect("valid tool schema")),
        parallel_tool_calls: false,
        ..Default::default()
    };
    let directive = crate::tools::DEEPSEEK_REQUIRED_DIRECTIVE;
    for messages in [
        vec![ChatMessage::user("trace")],
        vec![ChatMessage::system("policy"), ChatMessage::user("trace")],
    ] {
        let original = render_chat(&messages, &opts)?;
        assert!(
            original
                .split_once(USER_TOKEN)
                .expect("user")
                .0
                .contains(directive)
        );
        opts.deepseek_tool_suffix = true;
        let suffix = render_chat(&messages, &opts)?;
        assert_eq!(suffix.matches(directive).count(), 1);
        assert!(suffix.contains(&format!("trace{SYSTEM_TOKEN}{directive}{ASSISTANT_TOKEN}")));
        opts.tool_choice = Some(ToolChoice::Mode("auto".into()));
        let auto = render_chat(&messages, &opts)?;
        assert_eq!(
            suffix.replace(&format!("{SYSTEM_TOKEN}{directive}"), ""),
            auto
        );
        opts.deepseek_tool_suffix = false;
        assert_eq!(auto, render_chat(&messages, &opts)?);
        opts.tool_choice = Some(ToolChoice::Mode("required".into()));
    }
    Ok(())
}

#[test]
fn thinking_completion_splits_on_close_tag() {
    let (reasoning, content) = split_reasoning_content("step one\n</think>\nfour", true);
    assert_eq!(reasoning.as_deref(), Some("step one"));
    assert_eq!(content, "four");
    let (reasoning, content) = split_reasoning_content("<think>\nstep\n</think>\nok", true);
    assert_eq!(reasoning.as_deref(), Some("step"));
    assert_eq!(content, "ok");
    let (reasoning, content) = split_reasoning_content("plain", true);
    assert_eq!(reasoning.as_deref(), Some("plain"));
    assert_eq!(content, "");
    let (reasoning, content) = split_reasoning_content("x</think>y", false);
    assert!(reasoning.is_none());
    assert_eq!(content, "x</think>y");
}

#[test]
fn streaming_reasoning_splitter_streams_incrementally_and_handles_split_close_tag() {
    let mut splitter = ReasoningSplitter::new(true);
    assert!(splitter.is_in_reasoning());

    // Streams reasoning immediately without waiting for `</think>`
    assert_eq!(
        splitter.push("step one "),
        vec![ReasoningPiece::Reasoning("step one ".to_owned())]
    );
    assert!(splitter.is_in_reasoning());

    // Partial `</th` is held back while non-tag prefix streams immediately
    assert_eq!(
        splitter.push("done</th"),
        vec![ReasoningPiece::Reasoning("done".to_owned())]
    );
    assert!(splitter.is_in_reasoning());

    // Completing `ink>\nanswer` closes reasoning and emits visible content
    assert_eq!(
        splitter.push("ink>\nanswer"),
        vec![ReasoningPiece::Content("answer".to_owned())]
    );
    assert!(!splitter.is_in_reasoning());
    assert_eq!(
        splitter.push(" more"),
        vec![ReasoningPiece::Content(" more".to_owned())]
    );
    assert!(splitter.finish().is_empty());

    // Truncated thinking without `</think>` stays in Reasoning on finish()
    let mut truncated = ReasoningSplitter::new(true);
    assert_eq!(
        truncated.push("partial</thi"),
        vec![ReasoningPiece::Reasoning("partial".to_owned())]
    );
    assert_eq!(
        truncated.finish(),
        vec![ReasoningPiece::Reasoning("</thi".to_owned())]
    );
}

#[test]
fn parallel_false_adds_single_tool_instruction() {
    let tools = vec![crate::tools::ToolDefinition {
        kind: "function".to_owned(),
        function: crate::tools::FunctionDefinition {
            name: "get_weather".to_owned(),
            description: None,
            parameters: None,
            strict: None,
            namespace: None,
        },
        namespace: None,
    }];
    let mut options = ChatTemplateOptions::chat();
    options.tools = Some(tools);
    options.parallel_tool_calls = false;
    let prompt = render_chat(&[ChatMessage::user("hi")], &options).expect("render");
    assert!(prompt.contains("Invoke at most one tool."));
}

#[test]
fn chat_mode_appends_closed_thinking_tag() {
    let messages = vec![ChatMessage::user("hi")];
    let prompt = render_chat(&messages, &ChatTemplateOptions::chat()).expect("render");
    assert_eq!(
        prompt,
        "<｜begin▁of▁sentence｜><｜User｜>hi<｜Assistant｜></think>"
    );
}

#[test]
fn thinking_mode_appends_reasoning_effort_and_open_tag() {
    let messages = vec![ChatMessage::user("1+1=?")];
    let prompt =
        render_chat(&messages, &ChatTemplateOptions::thinking(Some("low"))).expect("render");
    assert!(prompt.starts_with("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 50 "));
    assert!(prompt.ends_with("<｜Assistant｜><think>"));
}

#[test]
fn mid_conversation_system_gets_own_frame() {
    let messages = vec![
        ChatMessage::user("a"),
        ChatMessage::assistant("b"),
        ChatMessage::system("late"),
        ChatMessage::user("c"),
    ];
    let prompt = render_chat(&messages, &ChatTemplateOptions::chat()).expect("render");
    assert!(prompt.contains("<｜end▁of▁sentence｜><｜System｜>late<｜User｜>c"));
}

#[test]
fn tools_and_multimodal_content_parts_are_rejected_while_text_parts_work() {
    let mut message = ChatMessage::user("hi");
    message.tools = Some(serde_json::json!([]));
    assert!(matches!(
        render_chat(&[message], &ChatTemplateOptions::chat()),
        Err(TokenizerError::Unsupported(_))
    ));

    let img_msg: ChatMessage = serde_json::from_value(serde_json::json!({
        "role": "user",
        "content": [
            {"type": "text", "text": "describe this"},
            {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
        ]
    }))
    .expect("deserialize multimodal array");
    assert!(matches!(
        render_chat(&[img_msg], &ChatTemplateOptions::chat()),
        Err(TokenizerError::Unsupported(_))
    ));

    let text_parts_msg: ChatMessage = serde_json::from_value(serde_json::json!({
        "role": "user",
        "content": [
            {"type": "text", "text": "Hello "},
            {"type": "text", "text": "world"}
        ]
    }))
    .expect("deserialize text parts");
    let rendered =
        render_chat(&[text_parts_msg], &ChatTemplateOptions::chat()).expect("render text");
    assert!(rendered.contains("Hello world"));
}

#[test]
fn reasoning_effort_supports_standard_levels_and_rejects_invalid() {
    let messages = vec![ChatMessage::user("hi")];
    // DeepSeek-V4.1-1214 official `effort_map`:
    // {"none": 75, "minimal": 50, "low": 50, "medium": 75, "high": 75, "xhigh": 75, "max": 100}
    let med =
        render_chat(&messages, &ChatTemplateOptions::thinking(Some("medium"))).expect("medium");
    assert!(med.contains("Reasoning Effort: 75 "));
    let min =
        render_chat(&messages, &ChatTemplateOptions::thinking(Some("minimal"))).expect("minimal");
    assert!(min.contains("Reasoning Effort: 50 "));
    let xhigh =
        render_chat(&messages, &ChatTemplateOptions::thinking(Some("xhigh"))).expect("xhigh");
    assert!(xhigh.contains("Reasoning Effort: 75 "));
    let max_p = render_chat(&messages, &ChatTemplateOptions::thinking(Some("max"))).expect("max");
    assert!(max_p.contains("Reasoning Effort: 100 "));
    let none_explicit_thinking =
        render_chat(&messages, &ChatTemplateOptions::thinking(Some("none"))).expect("none");
    assert!(none_explicit_thinking.contains("Reasoning Effort: 75 "));
    assert!(matches!(
        render_chat(&messages, &ChatTemplateOptions::thinking(Some("extreme"))),
        Err(TokenizerError::Invalid(_))
    ));
    assert!(matches!(
        render_chat(&messages, &ChatTemplateOptions::thinking(Some("0"))),
        Err(TokenizerError::Invalid(_))
    ));
    assert!(matches!(
        render_chat(&messages, &ChatTemplateOptions::thinking(Some("101"))),
        Err(TokenizerError::Invalid(_))
    ));
}

#[test]
fn drop_thinking_follows_reference_semantics() {
    let mut history = ChatMessage::assistant("history-answer");
    history.reasoning_content = Some("history-thoughts".to_owned());
    let with_history = vec![ChatMessage::user("u1"), history, ChatMessage::user("u2")];
    let dropped = render_chat(&with_history, &ChatTemplateOptions::thinking(None)).expect("render");
    assert!(
        !dropped.contains("history-thoughts"),
        "history reasoning must be dropped"
    );
    assert!(dropped.ends_with("<｜Assistant｜><think>"));

    let mut current = ChatMessage::assistant("answer");
    current.reasoning_content = Some("current-thoughts".to_owned());
    let with_current = vec![ChatMessage::user("u1"), current];
    let mut options = ChatTemplateOptions::thinking(None);
    options.drop_thinking = false;
    let kept = render_chat(&with_current, &options).expect("render");
    assert!(
        kept.contains("current-thoughts</think>"),
        "current-turn reasoning must render"
    );
}

#[test]
fn deepseek_tools_and_multiturn_tool_results_render_dsml() {
    let tool: crate::ToolDefinition = serde_json::from_value(serde_json::json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get city weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
        }
    }))
    .expect("tool");

    let mut assistant_call = ChatMessage::assistant("");
    assistant_call.tool_calls = Some(serde_json::json!([{
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\",\"days\":2}"}
    }]));
    let mut tool_result = ChatMessage {
        role: "tool".to_owned(),
        content: Some(MessageContent::Text("{\"temp\":20}".to_owned())),
        tool_call_id: Some("call_1".to_owned()),
        ..ChatMessage::default()
    };
    let messages = vec![
        ChatMessage::user("weather in Paris?"),
        assistant_call,
        tool_result.clone(),
    ];
    let mut opts = ChatTemplateOptions::chat();
    opts.tools = Some(vec![tool.clone()]);
    let prompt = render_chat(&messages, &opts).expect("render dsml tools");
    assert!(prompt.contains("<｜System｜>## Tools"));
    assert!(prompt.contains("get_weather"));
    assert!(prompt.contains("<｜DSML｜ calls>"));
    assert!(prompt.contains("<｜DSML｜ invoke name=\"get_weather\">"));
    assert!(prompt.contains("string=\"true\">Paris</｜DSML｜ parameter>"));
    assert!(prompt.contains("string=\"false\">2</｜DSML｜ parameter>"));
    assert!(
        prompt.contains("<｜User｜><tool_result>{\"temp\":20}</tool_result>"),
        "expected V4.1-1214 merged user <tool_result> block, got {prompt}"
    );
    assert!(prompt.ends_with("<｜Assistant｜></think>"));

    // ChatML rendering with tools + tool response
    let mut chatml_opts = ChatTemplateOptions::for_format(ChatTemplateFormat::ChatMl);
    chatml_opts.tools = Some(vec![tool]);
    tool_result.content = Some(MessageContent::Text("{\"temp\":20}".to_owned()));
    let chatml = render_chat(&messages, &chatml_opts).expect("render chatml tools");
    assert!(chatml.contains("<|im_start|>system\n# Tools"));
    assert!(chatml.contains("<tools>\n"));
    assert!(chatml.contains("<tool_call>\n"));
    assert!(chatml.contains(
        "<|im_start|>user\n<tool_response>\n{\"temp\":20}\n</tool_response><|im_end|>\n"
    ));
    assert!(chatml.ends_with("<|im_start|>assistant\n"));
}

#[test]
fn qwen4_prompt_wire_format_preserve_thinking_and_reasoning_parser() {
    let mut h1 = ChatMessage::assistant("first answer");
    h1.reasoning_content = Some("first reasoning\n".to_owned());
    let messages = vec![
        ChatMessage::system("Be concise."),
        ChatMessage::user("Q1"),
        h1,
        ChatMessage::user("Q2"),
    ];

    // Default Qwen4: effort="high", preserve_thinking=true
    let opts = ChatTemplateOptions::for_format(ChatTemplateFormat::Qwen4);
    let prompt = render_chat(&messages, &opts).expect("qwen4 default");
    assert!(prompt.starts_with(
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\nBe concise.<|im_end|>\n"
    ));
    assert!(
        prompt.contains(
            "<|im_start|>assistant\n<think>first reasoning</think>first answer<|im_end|>\n"
        )
    );
    assert!(prompt.ends_with("<|im_start|>assistant\n<think>"));

    // preserve_thinking=false clears reasoning prior to last user turn
    let mut no_preserve = opts.clone();
    no_preserve.preserve_thinking = Some(false);
    let prompt_np = render_chat(&messages, &no_preserve).expect("qwen4 no preserve");
    assert!(prompt_np.contains("<|im_start|>assistant\n<think></think>first answer<|im_end|>\n"));

    // effort="off" closes <think></think> in generation prompt
    let mut off_opts = opts.clone();
    off_opts.reasoning_effort = Some("off".to_owned());
    let prompt_off = render_chat(&messages, &off_opts).expect("qwen4 off");
    assert!(
        prompt_off.starts_with("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n")
    );
    assert!(prompt_off.ends_with("<|im_start|>assistant\n<think></think>"));

    // Contradictory enable_thinking=false + reasoning_effort="high" -> Invalid
    let mut conflict = opts;
    conflict.enable_thinking = Some(false);
    conflict.reasoning_effort = Some("high".to_owned());
    assert!(matches!(
        render_chat(&messages, &conflict),
        Err(TokenizerError::Invalid(_))
    ));

    // Qwen4 reasoning parser keeps exact whitespace and keeps <tool_call> / <think> inside reasoning
    let raw_gen = "I mentioned <tool_call> and <think> here.\n</think>\n\nThe answer is 4.";
    let (rc, c) = split_reasoning_content_for_format(ChatTemplateFormat::Qwen4, raw_gen, true);
    assert_eq!(
        rc.as_deref(),
        Some("I mentioned <tool_call> and <think> here.\n")
    );
    assert_eq!(c, "\n\nThe answer is 4.");

    let mut sp = ReasoningSplitter::for_format(ChatTemplateFormat::Qwen4, true);
    let mut s_rc = String::new();
    let mut s_c = String::new();
    for ch in raw_gen.chars() {
        let mut b = [0u8; 4];
        for p in sp.push(ch.encode_utf8(&mut b)) {
            match p {
                ReasoningPiece::Reasoning(t) => s_rc.push_str(&t),
                ReasoningPiece::Content(t) => s_c.push_str(&t),
            }
        }
    }
    for p in sp.finish() {
        match p {
            ReasoningPiece::Reasoning(t) => s_rc.push_str(&t),
            ReasoningPiece::Content(t) => s_c.push_str(&t),
        }
    }
    assert_eq!(s_rc, "I mentioned <tool_call> and <think> here.\n");
    assert_eq!(s_c, "\n\nThe answer is 4.");
}

#[test]
fn hy4_flash_prompt_tools_and_reasoning_parity() {
    let mut h1 = ChatMessage::assistant("42");
    h1.reasoning_content = Some("compute 6*7".to_owned());
    let messages = vec![
        ChatMessage::system("Helpful math bot."),
        ChatMessage::user("6*7?"),
        h1,
        ChatMessage::user("Next?"),
    ];
    let opts = ChatTemplateOptions::for_format(ChatTemplateFormat::HyV4Flash);
    let prompt = render_chat(&messages, &opts).expect("hy4 default");
    assert_eq!(
        prompt,
        "<｜hy_start:opensource｜>system<｜hy_middle:opensource｜>Helpful math bot.<｜reasoning_mode:opensource｜>reasoning_effort:high<｜hy_end:opensource｜><｜hy_start:opensource｜>user<｜hy_middle:opensource｜>6*7?<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource></think:opensource>42<｜hy_end:opensource｜><｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Next?<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>"
    );

    let mut no_think = opts.clone();
    no_think.reasoning_effort = Some("no_think".to_owned());
    let prompt_nt = render_chat(&messages, &no_think).expect("hy4 no_think");
    assert!(prompt_nt.contains(
        "<｜reasoning_mode:opensource｜>reasoning_effort:no_think<｜hy_end:opensource｜>"
    ));
    assert!(prompt_nt.ends_with("<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource></think:opensource>"));

    let raw_gen = "step A\n</think:opensource>Final: 99<tool_calls:opensource><tool_call:opensource>calc<arg_key:opensource>x</arg_key:opensource><arg_value:opensource>99</arg_value:opensource></tool_call:opensource></tool_calls:opensource>";
    let (rc, rest) =
        split_reasoning_content_for_format(ChatTemplateFormat::HyV4Flash, raw_gen, true);
    assert_eq!(rc.as_deref(), Some("step A\n"));
    let parsed = crate::parse_tool_calls(ChatTemplateFormat::HyV4Flash, &rest);
    assert_eq!(parsed.content, "Final: 99");
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].function.name, "calc");
    assert_eq!(parsed.tool_calls[0].function.arguments, "{\"x\":99}");
}

#[test]
fn multiturn_preserve_thinking_keeps_apc_prefix_invariant_for_deepseek_and_qwen4() {
    let mut turn1_assistant = ChatMessage::assistant("The sum is 42.");
    turn1_assistant.reasoning_content = Some("Compute 6*7=42.".to_owned());

    let turn1_msgs = vec![ChatMessage::user("What is 6*7?")];
    let turn2_msgs = vec![
        ChatMessage::user("What is 6*7?"),
        turn1_assistant.clone(),
        ChatMessage::user("Multiply that by 2."),
    ];

    // 1. DeepSeek-V4.1 with preserve_thinking=true must close historical </think> and make
    // turn 2 a strict prefix extension of turn 1 + generated reasoning/answer + EOS.
    let mut ds_opts = ChatTemplateOptions::thinking(None);
    ds_opts.preserve_thinking = Some(true);
    let ds_t1 = render_chat(&turn1_msgs, &ds_opts).expect("ds turn1");
    let ds_t2 = render_chat(&turn2_msgs, &ds_opts).expect("ds turn2");
    assert!(
        ds_t2.starts_with(&ds_t1),
        "DeepSeek preserve_thinking turn2 must strictly extend turn1 for APC prefix reuse"
    );
    assert!(
        ds_t2.contains("Compute 6*7=42.</think>The sum is 42."),
        "DeepSeek preserve_thinking must close historical </think> before content"
    );
    let ds_t2_segs =
        render_deepseek_segments_with_mm(&turn2_msgs, &ds_opts, None).expect("ds segs");
    let ds_t2_joined: String = ds_t2_segs
        .into_iter()
        .filter_map(|s| match s.kind {
            EncodeSegmentKind::Text { text, .. } => Some(text),
            _ => None,
        })
        .collect();
    assert_eq!(ds_t2_joined, ds_t2);

    // 2. Qwen4 defaults to preserve_thinking=true and maintains strict multi-turn APC prefix.
    let q4_opts = ChatTemplateOptions::for_format(ChatTemplateFormat::Qwen4);
    let q4_t1 = render_chat(&turn1_msgs, &q4_opts).expect("q4 turn1");
    let q4_t2 = render_chat(&turn2_msgs, &q4_opts).expect("q4 turn2");
    assert!(
        q4_t2.starts_with(&q4_t1),
        "Qwen4 default preserve_thinking turn2 must strictly extend turn1 for APC prefix reuse"
    );
}
