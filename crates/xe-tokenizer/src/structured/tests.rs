use super::*;
use serde_json::json;

fn accepts_full_json(schema: &CompiledJsonSchema, text: &str) -> bool {
    let mut branches = Vec::new();
    ParserBranch::new(schema.root).expand_expect(schema, &mut branches);
    for &b in text.as_bytes() {
        branches = step_branches(&branches, b, schema);
        if branches.is_empty() {
            return false;
        }
    }
    branches.iter().any(ParserBranch::can_finish)
}

#[test]
fn parse_response_format_validates_types_and_rejects_unknown_keywords() {
    let (fmt, compiled) = parse_response_format(&json!({"type": "text"})).unwrap();
    assert_eq!(fmt, ResponseFormat::Text);
    assert!(compiled.is_none());

    let (fmt, compiled) = parse_response_format(&json!({"type": "json_object"})).unwrap();
    assert_eq!(fmt, ResponseFormat::JsonObject);
    assert!(compiled.is_some());

    let (fmt, compiled) = parse_response_format(&json!({
        "type": "json_schema",
        "json_schema": {
            "name": "answer",
            "strict": true,
            "schema": {
                "type": "object",
                "properties": {
                    "ok": {"type": "boolean"},
                    "count": {"type": "integer"}
                },
                "required": ["ok"],
                "additionalProperties": false
            }
        }
    }))
    .unwrap();
    assert!(matches!(fmt, ResponseFormat::JsonSchema(_)));
    assert!(compiled.is_some());

    // Unsupported type
    assert!(parse_response_format(&json!({"type": "xml"})).is_err());
    // Missing name
    assert!(
        parse_response_format(&json!({
            "type": "json_schema",
            "json_schema": {"schema": {"type": "object"}}
        }))
        .is_err()
    );
    // Unsupported keyword `pattern` must be rejected explicitly (not silently ignored)
    let err = parse_response_format(&json!({
        "type": "json_schema",
        "json_schema": {
            "name": "bad",
            "schema": {"type": "string", "pattern": "^[a-z]+$"}
        }
    }))
    .unwrap_err();
    assert!(err.to_string().contains("pattern"));
}

#[test]
fn json_object_accepts_arbitrary_valid_objects_and_rejects_non_objects() {
    let schema = CompiledJsonSchema::any_object();
    assert!(accepts_full_json(&schema, r#"{}"#));
    assert!(accepts_full_json(
        &schema,
        r#"{"a": 1, "b": [true, false, null, -3.14e+2, "hi\n中"], "c": {"k": "v"}}"#
    ));
    assert!(!accepts_full_json(&schema, r#"[1, 2, 3]"#));
    assert!(!accepts_full_json(&schema, r#""hello""#));
    assert!(!accepts_full_json(&schema, r#"{"a": 1,}"#));
    assert!(!accepts_full_json(&schema, r#"{"a": 1"#));
}

#[test]
fn json_schema_enforces_required_additional_properties_enum_anyof_and_refs() {
    let schema_json = json!({
        "$defs": {
            "status": {
                "type": "string",
                "enum": ["ok", "error"]
            }
        },
        "type": "object",
        "properties": {
            "status": {"$ref": "#/$defs/status"},
            "code": {"type": "integer"},
            "note": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 2}
        },
        "required": ["status", "code"],
        "additionalProperties": false
    });
    let schema = CompiledJsonSchema::compile(&schema_json).unwrap();

    assert!(accepts_full_json(
        &schema,
        r#"{"status":"ok","code":200,"note":null,"tags":["a"]}"#
    ));
    assert!(accepts_full_json(
        &schema,
        r#"{"code": 404, "status": "error", "note": "missing", "tags": ["x", "y"]}"#
    ));
    // Missing required key `code`
    assert!(!accepts_full_json(&schema, r#"{"status":"ok"}"#));
    // Unknown property rejected when additionalProperties == false
    assert!(!accepts_full_json(
        &schema,
        r#"{"status":"ok","code":200,"extra":1}"#
    ));
    // Invalid enum value
    assert!(!accepts_full_json(
        &schema,
        r#"{"status":"pending","code":200}"#
    ));
    // Float rejected for integer
    assert!(!accepts_full_json(
        &schema,
        r#"{"status":"ok","code":20.5}"#
    ));
    // Array bounds violated
    assert!(!accepts_full_json(
        &schema,
        r#"{"status":"ok","code":200,"tags":[]}"#
    ));
    assert!(!accepts_full_json(
        &schema,
        r#"{"status":"ok","code":200,"tags":["a","b","c"]}"#
    ));
}

#[test]
fn recursive_ref_is_explicitly_rejected() {
    let err = CompiledJsonSchema::compile(&json!({
        "$defs": {
            "node": {
                "type": "object",
                "properties": {"next": {"$ref": "#/$defs/node"}}
            }
        },
        "$ref": "#/$defs/node"
    }))
    .unwrap_err();
    assert!(err.to_string().contains("recursive"));
}

/// Independent JSON Schema validator implementing Draft 2020-12 semantics (including exact-1
/// `oneOf` counting) over parsed `serde_json::Value` to cross-check the compiled automaton.
fn independent_validate(root: &Value, schema: &Value, instance: &Value) -> bool {
    let Some(obj) = schema.as_object() else {
        return false;
    };
    if let Some(ref_str) = obj.get("$ref").and_then(Value::as_str) {
        let Some(ptr) = ref_str.strip_prefix('#') else {
            return false;
        };
        let Some(target) = (if ptr.is_empty() {
            Some(root)
        } else {
            root.pointer(ptr)
        }) else {
            return false;
        };
        if !independent_validate(root, target, instance) {
            return false;
        }
    }
    if let Some(c) = obj.get("const")
        && instance != c
    {
        return false;
    }
    if let Some(items) = obj.get("enum").and_then(Value::as_array)
        && !items.iter().any(|item| item == instance)
    {
        return false;
    }
    if let Some(branches) = obj.get("anyOf").and_then(Value::as_array)
        && !branches
            .iter()
            .any(|br| independent_validate(root, br, instance))
    {
        return false;
    }
    if let Some(branches) = obj.get("oneOf").and_then(Value::as_array) {
        let matches = branches
            .iter()
            .filter(|br| independent_validate(root, br, instance))
            .count();
        if matches != 1 {
            return false;
        }
    }
    if let Some(ty) = obj.get("type")
        && !value_matches_type_decl(instance, ty).unwrap_or(false)
    {
        return false;
    }
    if let Some(map) = instance.as_object() {
        if let Some(req) = obj.get("required").and_then(Value::as_array) {
            for r in req {
                if let Some(k) = r.as_str()
                    && !map.contains_key(k)
                {
                    return false;
                }
            }
        }
        let props = obj.get("properties").and_then(Value::as_object);
        for (k, v) in map {
            if let Some(prop_schema) = props.and_then(|p| p.get(k)) {
                if !independent_validate(root, prop_schema, v) {
                    return false;
                }
            } else if let Some(ap) = obj.get("additionalProperties") {
                match ap {
                    Value::Bool(false) => return false,
                    Value::Bool(true) => {}
                    Value::Object(_) => {
                        if !independent_validate(root, ap, v) {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
        }
    }
    if let Some(arr) = instance.as_array() {
        if let Some(min) = obj.get("minItems").and_then(Value::as_u64)
            && (arr.len() as u64) < min
        {
            return false;
        }
        if let Some(max) = obj.get("maxItems").and_then(Value::as_u64)
            && (arr.len() as u64) > max
        {
            return false;
        }
        if let Some(item_schema) = obj.get("items") {
            for elem in arr {
                if !independent_validate(root, item_schema, elem) {
                    return false;
                }
            }
        }
    }
    true
}

#[test]
fn oneof_rejects_overlapping_branches_and_accepts_provably_disjoint_unions() {
    // Counterexample from Issue #106: `integer` is a subset of `number`, so `1` matches both
    // branches. `anyOf` accepts `1`; `oneOf` MUST be rejected at compile time rather than
    // downgraded to `AnyOf`.
    let overlapping_num = json!({
        "oneOf": [{"type": "integer"}, {"type": "number"}]
    });
    let err = CompiledJsonSchema::compile(&overlapping_num).unwrap_err();
    assert!(
        err.to_string().contains("mutually exclusive"),
        "unexpected error: {err}"
    );
    // Independent validator confirms `1` violates `oneOf`, while `1.5` matches only `number`.
    assert!(!independent_validate(
        &overlapping_num,
        &overlapping_num,
        &json!(1)
    ));
    assert!(independent_validate(
        &overlapping_num,
        &overlapping_num,
        &json!(1.5)
    ));

    // Overlapping open objects: `{"a": 1, "b": 2}` matches both branches. Must be rejected.
    let overlapping_obj = json!({
        "oneOf": [
            {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]},
            {"type": "object", "properties": {"b": {"type": "integer"}}, "required": ["b"]}
        ]
    });
    assert!(CompiledJsonSchema::compile(&overlapping_obj).is_err());

    // Overlapping const + string: `"ok"` matches both branches. Must be rejected.
    let overlapping_str = json!({
        "oneOf": [{"const": "ok"}, {"type": "string"}]
    });
    assert!(CompiledJsonSchema::compile(&overlapping_str).is_err());

    // Overlapping numeric literals `1` vs `1.0`: equal in JSON Schema. Must be rejected.
    let overlapping_lit = json!({
        "oneOf": [{"const": 1}, {"const": 1.0}]
    });
    assert!(CompiledJsonSchema::compile(&overlapping_lit).is_err());

    // Sibling keyword combined with `oneOf`/`anyOf` must be rejected (no silent drop).
    let sibling_oneof = json!({
        "type": "object",
        "oneOf": [{"type": "string"}, {"type": "null"}]
    });
    assert!(CompiledJsonSchema::compile(&sibling_oneof).is_err());

    // Provably disjoint primitive `oneOf`: string | null | boolean.
    let disjoint_prim = json!({
        "oneOf": [{"type": "string"}, {"type": "null"}, {"type": "boolean"}]
    });
    let compiled_prim = CompiledJsonSchema::compile(&disjoint_prim).unwrap();
    for sample in [r#""hi""#, "null", "true", "false", "123", "{}", "[]"] {
        let val: Value = serde_json::from_str(sample).unwrap();
        assert_eq!(
            accepts_full_json(&compiled_prim, sample),
            independent_validate(&disjoint_prim, &disjoint_prim, &val),
            "parity mismatch for {sample}"
        );
    }

    // Provably disjoint discriminated-union objects (standard Agent action schema).
    let tagged_union = json!({
        "oneOf": [
            {
                "type": "object",
                "properties": {
                    "action": {"const": "read"},
                    "path": {"type": "string"}
                },
                "required": ["action", "path"],
                "additionalProperties": false
            },
            {
                "type": "object",
                "properties": {
                    "action": {"const": "calc"},
                    "expression": {"type": "string"},
                    "result": {"type": "integer"}
                },
                "required": ["action", "expression", "result"],
                "additionalProperties": false
            }
        ]
    });
    let compiled_union = CompiledJsonSchema::compile(&tagged_union).unwrap();
    let samples = [
        r#"{"action":"read","path":"README.md"}"#,
        r#"{"action":"calc","expression":"17 * 23","result":391}"#,
        r#"{"action":"read","expression":"1+1","result":2}"#,
        r#"{"action":"unknown","path":"a"}"#,
        r#"{"action":"calc","expression":"1+1","result":2.5}"#,
        r#"{"action":"read","path":"a","extra":1}"#,
    ];
    for sample in samples {
        let val: Value = serde_json::from_str(sample).unwrap();
        assert_eq!(
            accepts_full_json(&compiled_union, sample),
            independent_validate(&tagged_union, &tagged_union, &val),
            "parity mismatch for {sample}"
        );
    }

    // Disjoint closed objects via mutually forbidden required keys.
    let closed_disjoint = json!({
        "oneOf": [
            {
                "type": "object",
                "properties": {"left": {"type": "integer"}},
                "required": ["left"],
                "additionalProperties": false
            },
            {
                "type": "object",
                "properties": {"right": {"type": "integer"}},
                "required": ["right"],
                "additionalProperties": false
            }
        ]
    });
    let compiled_closed = CompiledJsonSchema::compile(&closed_disjoint).unwrap();
    for sample in [
        r#"{"left":1}"#,
        r#"{"right":2}"#,
        r#"{"left":1,"right":2}"#,
        r#"{}"#,
    ] {
        let val: Value = serde_json::from_str(sample).unwrap();
        assert_eq!(
            accepts_full_json(&compiled_closed, sample),
            independent_validate(&closed_disjoint, &closed_disjoint, &val),
            "parity mismatch for {sample}"
        );
    }
}

#[test]
fn sorted_lcp_prefix_mask_matches_bruteforce_across_all_states() -> Result<()> {
    let raw_tokens: Vec<&[u8]> = vec![
        b"",
        b"{",
        b"{\"",
        b"{\"tool\"",
        b"{\"tool\":",
        b"{\"tool\":\"",
        b"{\"tool\":\"search\"",
        b"{\"tool\":\"calc\"",
        b"{\"tool\":\"unknown\"",
        b"\"",
        b"\"tool\"",
        b"\"tool",
        b"\"to",
        b"\"query\"",
        b"\"query",
        b"\"limit\"",
        b"\"limit",
        b"\"bad_key\"",
        b":",
        b":\"",
        b": ",
        b",",
        b",\"",
        b"}",
        b"}\n",
        b"search",
        b"search\"",
        b"sear",
        b"sea",
        b"calc",
        b"calc\"",
        b"hello",
        b"hello ",
        b"hello\"",
        b"hello\\nworld",
        b"hello\\x",
        b"\\\"",
        b"\\n",
        b"\\u0041",
        b"\\u004G",
        b"0",
        b"1",
        b"16",
        b"16}",
        b"16,",
        b"-42",
        b"3.14",
        b"true",
        b"false",
        b"null",
        "昇腾".as_bytes(),
        &"昇腾".as_bytes()[..3],
        &"昇腾".as_bytes()[3..],
    ];
    let vocab_len = raw_tokens.len();
    let token_bytes: Vec<Vec<u8>> = raw_tokens.iter().map(|s| s.to_vec()).collect();
    let eos_ids = vec![0u32];
    let mut first_byte_buckets: Box<[Vec<u32>; 256]> =
        Box::new(std::array::from_fn(|_| Vec::new()));
    let mut safe_plain_string_mask = vec![0u32; MASK_WORDS];
    for (id, bytes) in token_bytes.iter().enumerate() {
        if id == 0 {
            continue;
        }
        if let Some(&first) = bytes.first() {
            first_byte_buckets[first as usize].push(id as u32);
            if is_safe_plain_json_string_bytes(bytes) {
                safe_plain_string_mask[id >> 5] |= 1u32 << (id & 31);
            }
        }
    }
    let sorted_buckets: Box<[Vec<SortedBucketToken>; 256]> = Box::new(std::array::from_fn(|b| {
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
                token_bytes[tids[i - 1] as usize]
                    .iter()
                    .zip(token_bytes[tid as usize].iter())
                    .take_while(|(x, y)| x == y)
                    .count() as u16
            };
            entries.push(SortedBucketToken { tid, lcp });
        }
        entries
    }));
    let vocab = Arc::new(VocabConstraintIndex {
        vocab_len,
        token_bytes,
        eos_ids,
        think_end_ids: Vec::new(),
        sorted_buckets,
        safe_plain_string_mask,
        interned_schemas: Mutex::new(Vec::new()),
    });

    let schema_val = json!({
        "type": "object",
        "properties": {
            "tool": {"type": "string", "enum": ["search", "calc"]},
            "query": {"type": "string"},
            "limit": {"type": "integer"}
        },
        "required": ["tool", "query", "limit"],
        "additionalProperties": false
    });
    let schema = vocab.intern_schema(CompiledJsonSchema::compile(&schema_val)?);
    let sibling_schema = vocab.intern_schema(CompiledJsonSchema::compile(&schema_val)?);
    assert!(Arc::ptr_eq(&schema, &sibling_schema));
    let mut constraint =
        StructuredOutputConstraint::new(Arc::clone(&schema), Arc::clone(&vocab), false);
    let mut sibling = StructuredOutputConstraint::new(sibling_schema, Arc::clone(&vocab), false);

    let valid_payload = r#"{"tool":"search","query":"hello\nworld 昇腾","limit":16}"#.as_bytes();
    let mut fast_mask = [0u32; 4];
    let mut cached_mask = [0u32; 4];
    for step_idx in 0..=valid_payload.len() {
        assert!(constraint.fill_allowed_mask(&mut fast_mask));
        // Second call hits the schema-level state bitmask cache (`O(1)` memcpy).
        assert!(sibling.fill_allowed_mask(&mut cached_mask));
        assert_eq!(fast_mask, cached_mask, "cache mismatch at byte {step_idx}");

        for tid in 0..vocab_len {
            let got = (fast_mask[tid >> 5] & (1u32 << (tid & 31))) != 0;
            let expected = if tid == 0 {
                constraint.can_finish()
            } else {
                branches_accept_bytes(&constraint.branches, &vocab.token_bytes[tid], &schema)
            };
            assert_eq!(
                got,
                expected,
                "token {tid} ({:?}) mismatch at byte {step_idx}",
                String::from_utf8_lossy(&vocab.token_bytes[tid])
            );
        }

        if let Some(&b) = valid_payload.get(step_idx) {
            constraint.advance_bytes(&[b]);
            sibling.advance_bytes(&[b]);
        }
    }
    assert!(constraint.can_finish());
    Ok(())
}

#[test]
fn mask_cache_bounds_memory_and_shares_large_exact_string_via_arc() -> Result<()> {
    let mut token_bytes: Vec<Vec<u8>> = vec![Vec::new(), b"\"".to_vec(), b"a".to_vec()];
    for b in b'b'..=b'f' {
        token_bytes.push(vec![b]);
    }
    let vocab_len = token_bytes.len();
    let eos_ids = vec![0u32];
    let mut first_byte_buckets: Box<[Vec<u32>; 256]> =
        Box::new(std::array::from_fn(|_| Vec::new()));
    let mut safe_plain_string_mask = vec![0u32; MASK_WORDS];
    for (id, bytes) in token_bytes.iter().enumerate() {
        if let Some(&first) = bytes.first() {
            first_byte_buckets[first as usize].push(id as u32);
            if is_safe_plain_json_string_bytes(bytes) {
                safe_plain_string_mask[id >> 5] |= 1u32 << (id & 31);
            }
        }
    }
    let sorted_buckets: Box<[Vec<SortedBucketToken>; 256]> = Box::new(std::array::from_fn(|b| {
        first_byte_buckets[b]
            .iter()
            .enumerate()
            .map(|(i, &tid)| SortedBucketToken {
                tid,
                lcp: if i == 0 { 0 } else { 1 },
            })
            .collect()
    }));
    let vocab = Arc::new(VocabConstraintIndex {
        vocab_len,
        token_bytes,
        eos_ids,
        think_end_ids: Vec::new(),
        sorted_buckets,
        safe_plain_string_mask,
        interned_schemas: Mutex::new(Vec::new()),
    });

    let one_mib_const = "a".repeat(1024 * 1024);
    let schema = vocab.intern_schema(CompiledJsonSchema::compile(&json!({
        "const": one_mib_const
    }))?);
    let schema_arc = match &schema.nodes[schema.root] {
        SchemaNode::ExactString(buf) => Arc::clone(buf),
        other => panic!("expected ExactString schema node, got {other:?}"),
    };

    let mut constraint =
        StructuredOutputConstraint::new(Arc::clone(&schema), Arc::clone(&vocab), false);
    let mut mask = [0u32; 4];
    constraint.advance_bytes(b"\"");

    // Walk 350 distinct parser states across the 1 MiB exact string literal:
    // exceeds 8 MiB bitmask budget (~255 entries x 32 KiB) and verifies bounded eviction + Arc sharing.
    for _ in 0..350 {
        assert!(constraint.fill_allowed_mask(&mut mask));
        let branch_arc = match constraint.branches[0].stack.last() {
            Some(Frame::ExactString { target, .. }) => Arc::clone(target),
            other => panic!("expected ExactString frame, got {other:?}"),
        };
        assert!(
            Arc::ptr_eq(&schema_arc, &branch_arc),
            "ExactString.target must share the schema Arc<[u8]> without deep-copying 1 MiB"
        );
        constraint.advance_bytes(b"a");
    }

    let cache = schema.mask_cache.lock().expect("mask_cache lock");
    assert!(
        cache.total_bytes <= MAX_MASK_CACHE_BYTES_PER_SCHEMA,
        "mask_cache exceeded byte budget: {} > {}",
        cache.total_bytes,
        MAX_MASK_CACHE_BYTES_PER_SCHEMA
    );
    assert!(
        cache.entries.len() < 350,
        "mask_cache must evict before accumulating unbounded 32 KiB bitmasks (got {})",
        cache.entries.len()
    );
    for (_, branches) in cache.entries.keys() {
        for branch in branches {
            for frame in &branch.stack {
                if let Frame::ExactString { target, .. } = frame {
                    assert!(Arc::ptr_eq(&schema_arc, target));
                }
            }
        }
    }
    Ok(())
}
