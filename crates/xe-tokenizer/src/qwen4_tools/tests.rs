use super::*;
use crate::tools::FunctionDefinition;
use serde_json::json;

fn sample_tools() -> Vec<ToolDefinition> {
    vec![
        ToolDefinition {
            kind: "function".to_owned(),
            function: FunctionDefinition {
                name: "get_weather".to_owned(),
                description: Some("Lookup weather".to_owned()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "zip": {"type": "string"},
                        "days": {"type": "integer"},
                        "include_hourly": {"type": "boolean"},
                        "tag": {"type": ["string", "null"]},
                        "filter": {"type": "object", "required": ["env"]}
                    },
                    "required": ["zip"],
                    "additionalProperties": false
                })),
                strict: Some(true),
                namespace: None,
            },
            namespace: None,
        },
        ToolDefinition {
            kind: "function".to_owned(),
            function: FunctionDefinition {
                name: "run_code".to_owned(),
                description: None,
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "code": {"type": "string"},
                        "timeout": {"type": ["integer", "string"]}
                    },
                    "required": ["code"]
                })),
                strict: None,
                namespace: None,
            },
            namespace: None,
        },
    ]
}

#[test]
fn qwen4_schema_aware_decoding_preserves_strings_and_types() {
    let tools = sample_tools();
    let raw = "Checking:\n<tool_call>\n<function=get_weather>\n\
        <parameter=zip>\n07501\n</parameter>\n\
        <parameter=days>\n3\n</parameter>\n\
        <parameter=include_hourly>\nTrue\n</parameter>\n\
        <parameter=tag>\nnull\n</parameter>\n\
        </function>\n</tool_call>\n";
    let (parsed, err) = parse_qwen4_tool_calls(raw, Some(&tools));
    assert_eq!(err, None);
    assert_eq!(parsed.content, "Checking:\n");
    assert_eq!(parsed.tool_calls.len(), 1);
    let args: Value = serde_json::from_str(&parsed.tool_calls[0].function.arguments).unwrap();
    assert_eq!(args["zip"], Value::String("07501".to_owned()));
    assert_eq!(args["days"], json!(3));
    assert_eq!(args["include_hourly"], json!(true));
    // Union `["string", "null"]` keeps literal `"null"` as string!
    assert_eq!(args["tag"], Value::String("null".to_owned()));
}

#[test]
fn qwen4_repairs_missing_and_typoed_parameter_closers_and_fails_closed() {
    let tools = sample_tools();
    // Typoed `</parameter1>` and missing final `</parameter>` before `</function>`
    let repaired_raw = "<tool_call>\n<function=run_code>\n\
        <parameter=code>\nx = '</tool_call>'\nprint(x)\n</parameter1>\n\
        <parameter=timeout>\n30\n\
        </function>\n</tool_call>";
    let (parsed, err) = parse_qwen4_tool_calls(repaired_raw, Some(&tools));
    assert_eq!(err, None);
    assert_eq!(parsed.tool_calls.len(), 1);
    let args: Value = serde_json::from_str(&parsed.tool_calls[0].function.arguments).unwrap();
    assert_eq!(args["code"], "x = '</tool_call>'\nprint(x)");
    assert_eq!(args["timeout"], json!(30));

    // Unclosed `<tool_call>` NEVER leaks to content and sets `Incomplete`
    let incomplete_raw = "Prefix text.<tool_call>\n<function=run_code>\n<parameter=code>\n1+1";
    let (inc_out, inc_err) = parse_qwen4_tool_calls(incomplete_raw, Some(&tools));
    assert_eq!(inc_out.content, "Prefix text.");
    assert!(inc_out.tool_calls.is_empty());
    assert_eq!(inc_err, Some(Qwen4ToolError::Incomplete));

    // Inline `<tool_call>` in prose without `\n<function=` stays ordinary content
    let prose = "Mentioning <tool_call> inline in prose is fine.";
    let (prose_out, prose_err) = parse_qwen4_tool_calls(prose, Some(&tools));
    assert_eq!(prose_err, None);
    assert_eq!(prose_out.content, prose);
}

#[test]
fn qwen4_streaming_char_by_char_matches_batch_and_suppresses_interblock_ws() {
    let tools = sample_tools();
    let raw = "pre <tool_call>\n<function=run_code>\n<parameter=code>\na\n</parameter>\n</function>\n</tool_call>\n\n\
        <tool_call>\n<function=run_code>\n<parameter=code>\nb\n</parameter>\n</function>\n</tool_call>\n";
    let mut scanner = Qwen4ToolStreamScanner::new(Some(tools.clone()));
    let mut stream_content = String::new();
    let mut stream_calls = Vec::new();
    for ch in raw.chars() {
        let mut b = [0u8; 4];
        for ev in scanner.push(ch.encode_utf8(&mut b)) {
            match ev {
                StreamToolEvent::Content(t) => stream_content.push_str(&t),
                StreamToolEvent::ToolCall { call, .. } => stream_calls.push(call),
            }
        }
    }
    for ev in scanner.finish() {
        match ev {
            StreamToolEvent::Content(t) => stream_content.push_str(&t),
            StreamToolEvent::ToolCall { call, .. } => stream_calls.push(call),
        }
    }
    assert_eq!(scanner.error(), None);
    assert_eq!(stream_content, "pre ");
    assert_eq!(stream_calls.len(), 2);
}

#[test]
fn qwen4_parses_compact_mimo_qwen35_tool_calls_batch_and_streaming() {
    let tools = sample_tools();
    for raw in [
        "<tool_call>\n<function=get_weather>\n<parameter=zip>07501</parameter>\n<parameter=days>3</parameter>\n</function></tool_call>",
        "<tool_call><function=get_weather><parameter=zip>07501</parameter><parameter=days>3</parameter></function></tool_call>",
    ] {
        let (parsed, err) = parse_qwen4_tool_calls(raw, Some(&tools));
        assert_eq!(err, None, "raw={raw}");
        assert_eq!(parsed.tool_calls.len(), 1, "raw={raw}");
        assert_eq!(parsed.tool_calls[0].function.name, "get_weather");
        let args: Value = serde_json::from_str(&parsed.tool_calls[0].function.arguments).unwrap();
        assert_eq!(args["zip"], Value::String("07501".to_owned()));
        assert_eq!(args["days"], json!(3));

        let mut scanner = Qwen4ToolStreamScanner::new(Some(tools.clone()));
        let mut stream_calls = Vec::new();
        for ch in raw.chars() {
            let mut b = [0u8; 4];
            for ev in scanner.push(ch.encode_utf8(&mut b)) {
                if let StreamToolEvent::ToolCall { call, .. } = ev {
                    stream_calls.push(call);
                }
            }
        }
        for ev in scanner.finish() {
            if let StreamToolEvent::ToolCall { call, .. } = ev {
                stream_calls.push(call);
            }
        }
        assert_eq!(scanner.error(), None, "stream raw={raw}");
        assert_eq!(stream_calls.len(), 1, "stream raw={raw}");
    }
}
