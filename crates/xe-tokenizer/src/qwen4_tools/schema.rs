use std::collections::{BTreeSet, HashSet};

use serde_json::{Value, json};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum JsonType {
    String,
    Integer,
    Number,
    Boolean,
    Object,
    Array,
    Null,
}

fn all_json_types() -> BTreeSet<JsonType> {
    [
        JsonType::String,
        JsonType::Integer,
        JsonType::Number,
        JsonType::Boolean,
        JsonType::Object,
        JsonType::Array,
        JsonType::Null,
    ]
    .into_iter()
    .collect()
}

fn parse_type_name(name: &str) -> Option<JsonType> {
    match name {
        "string" => Some(JsonType::String),
        "integer" => Some(JsonType::Integer),
        "number" => Some(JsonType::Number),
        "boolean" => Some(JsonType::Boolean),
        "object" => Some(JsonType::Object),
        "array" => Some(JsonType::Array),
        "null" => Some(JsonType::Null),
        _ => None,
    }
}

fn value_json_type(val: &Value) -> JsonType {
    match val {
        Value::Null => JsonType::Null,
        Value::Bool(_) => JsonType::Boolean,
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                JsonType::Integer
            } else {
                JsonType::Number
            }
        }
        Value::String(_) => JsonType::String,
        Value::Array(_) => JsonType::Array,
        Value::Object(_) => JsonType::Object,
    }
}

fn type_matches_set(val: &Value, allowed: &BTreeSet<JsonType>) -> bool {
    let vt = value_json_type(val);
    if allowed.contains(&vt) {
        return true;
    }
    if vt == JsonType::Integer && allowed.contains(&JsonType::Number) {
        return true;
    }
    if let Value::Number(n) = val
        && allowed.contains(&JsonType::Integer)
        && let Some(f) = n.as_f64()
        && f.is_finite()
        && f.fract() == 0.0
    {
        return true;
    }
    false
}

fn resolve_local_ref<'a>(ref_str: &str, root: &'a Value) -> Option<&'a Value> {
    if ref_str == "#" {
        return Some(root);
    }
    let pointer = ref_str.strip_prefix("#/")?;
    let mut cur = root;
    for raw_seg in pointer.split('/') {
        let seg = raw_seg.replace("~1", "/").replace("~0", "~");
        cur = cur.get(&seg)?;
    }
    Some(cur)
}

fn infer_schema_types<'a>(
    schema: &'a Value,
    root: &'a Value,
    open_refs: &mut HashSet<&'a str>,
) -> Option<BTreeSet<JsonType>> {
    let obj = schema.as_object()?;
    let mut constrained: Option<BTreeSet<JsonType>> = None;

    let mut intersect_with = |next: BTreeSet<JsonType>| {
        constrained = Some(match constrained.take() {
            None => next,
            Some(prev) => prev.intersection(&next).copied().collect(),
        });
    };

    if let Some(ref_str) = obj.get("$ref").and_then(Value::as_str)
        && open_refs.insert(ref_str)
    {
        if let Some(target) = resolve_local_ref(ref_str, root)
            && let Some(ref_types) = infer_schema_types(target, root, open_refs)
        {
            intersect_with(ref_types);
        }
        open_refs.remove(ref_str);
    }

    if let Some(type_val) = obj.get("type") {
        let mut set = BTreeSet::new();
        match type_val {
            Value::String(s) => {
                if let Some(t) = parse_type_name(s) {
                    set.insert(t);
                    if t == JsonType::Number {
                        set.insert(JsonType::Integer);
                    }
                }
            }
            Value::Array(items) => {
                for item in items {
                    if let Some(s) = item.as_str()
                        && let Some(t) = parse_type_name(s)
                    {
                        set.insert(t);
                        if t == JsonType::Number {
                            set.insert(JsonType::Integer);
                        }
                    }
                }
            }
            _ => {}
        }
        if !set.is_empty() {
            intersect_with(set);
        }
    }

    for kw in ["anyOf", "oneOf"] {
        if let Some(Value::Array(branches)) = obj.get(kw)
            && !branches.is_empty()
        {
            let mut union_set = BTreeSet::new();
            let mut all_constrained = true;
            for branch in branches {
                if let Some(bt) = infer_schema_types(branch, root, open_refs) {
                    union_set.extend(bt);
                } else {
                    all_constrained = false;
                    break;
                }
            }
            if all_constrained {
                intersect_with(union_set);
            }
        }
    }

    if let Some(Value::Array(branches)) = obj.get("allOf") {
        for branch in branches {
            if let Some(bt) = infer_schema_types(branch, root, open_refs) {
                intersect_with(bt);
            }
        }
    }

    if let Some(Value::Array(vals)) = obj.get("enum")
        && !vals.is_empty()
    {
        let mut set = BTreeSet::new();
        for v in vals {
            let vt = value_json_type(v);
            set.insert(vt);
            if vt == JsonType::Number
                && let Some(f) = v.as_f64()
                && f.fract() == 0.0
            {
                set.insert(JsonType::Integer);
            }
        }
        intersect_with(set);
    }

    if let Some(const_val) = obj.get("const") {
        let mut set = BTreeSet::new();
        let vt = value_json_type(const_val);
        set.insert(vt);
        if vt == JsonType::Number
            && let Some(f) = const_val.as_f64()
            && f.fract() == 0.0
        {
            set.insert(JsonType::Integer);
        }
        intersect_with(set);
    }

    if constrained.is_none() {
        if obj.contains_key("properties") || obj.contains_key("required") {
            let mut s = BTreeSet::new();
            s.insert(JsonType::Object);
            return Some(s);
        }
        if obj.contains_key("items") {
            let mut s = BTreeSet::new();
            s.insert(JsonType::Array);
            return Some(s);
        }
    }
    constrained
}

pub(super) fn validate_against_schema<'a>(
    val: &Value,
    schema: &'a Value,
    root: &'a Value,
    open_refs: &mut HashSet<&'a str>,
) -> bool {
    let obj = match schema {
        Value::Bool(b) => return *b,
        Value::Object(map) => map,
        _ => return true,
    };

    if let Some(ref_str) = obj.get("$ref").and_then(Value::as_str) {
        if !open_refs.insert(ref_str) {
            return true;
        }
        let ok = resolve_local_ref(ref_str, root)
            .is_none_or(|target| validate_against_schema(val, target, root, open_refs));
        open_refs.remove(ref_str);
        if !ok {
            return false;
        }
    }

    if let Some(const_val) = obj.get("const")
        && !json_values_equal(val, const_val)
    {
        return false;
    }

    if let Some(Value::Array(enum_vals)) = obj.get("enum")
        && !enum_vals.iter().any(|ev| json_values_equal(val, ev))
    {
        return false;
    }

    if let Some(type_val) = obj.get("type") {
        let mut allowed = BTreeSet::new();
        match type_val {
            Value::String(s) => {
                if let Some(t) = parse_type_name(s) {
                    allowed.insert(t);
                }
            }
            Value::Array(items) => {
                for item in items {
                    if let Some(s) = item.as_str()
                        && let Some(t) = parse_type_name(s)
                    {
                        allowed.insert(t);
                    }
                }
            }
            _ => allowed = all_json_types(),
        }
        if !allowed.is_empty() && !type_matches_set(val, &allowed) {
            return false;
        }
    }

    if let Some(Value::Array(branches)) = obj.get("anyOf")
        && !branches
            .iter()
            .any(|b| validate_against_schema(val, b, root, open_refs))
    {
        return false;
    }

    if let Some(Value::Array(branches)) = obj.get("oneOf") {
        let matches = branches
            .iter()
            .filter(|b| validate_against_schema(val, b, root, open_refs))
            .count();
        if matches != 1 {
            return false;
        }
    }

    if let Some(Value::Array(branches)) = obj.get("allOf")
        && !branches
            .iter()
            .all(|b| validate_against_schema(val, b, root, open_refs))
    {
        return false;
    }

    match val {
        Value::String(s) => {
            let char_len = s.chars().count() as u64;
            if let Some(min_l) = obj.get("minLength").and_then(Value::as_u64)
                && char_len < min_l
            {
                return false;
            }
            if let Some(max_l) = obj.get("maxLength").and_then(Value::as_u64)
                && char_len > max_l
            {
                return false;
            }
        }
        Value::Number(n) => {
            if let Some(f) = n.as_f64() {
                if let Some(min_v) = obj.get("minimum").and_then(Value::as_f64)
                    && f < min_v
                {
                    return false;
                }
                if let Some(max_v) = obj.get("maximum").and_then(Value::as_f64)
                    && f > max_v
                {
                    return false;
                }
                if let Some(ex_min) = obj.get("exclusiveMinimum").and_then(Value::as_f64)
                    && f <= ex_min
                {
                    return false;
                }
                if let Some(ex_max) = obj.get("exclusiveMaximum").and_then(Value::as_f64)
                    && f >= ex_max
                {
                    return false;
                }
            }
        }
        Value::Array(items) => {
            if let Some(min_i) = obj.get("minItems").and_then(Value::as_u64)
                && (items.len() as u64) < min_i
            {
                return false;
            }
            if let Some(max_i) = obj.get("maxItems").and_then(Value::as_u64)
                && (items.len() as u64) > max_i
            {
                return false;
            }
            if let Some(item_schema) = obj.get("items") {
                for item in items {
                    if !validate_against_schema(item, item_schema, root, open_refs) {
                        return false;
                    }
                }
            }
        }
        Value::Object(map) => {
            if let Some(Value::Array(req)) = obj.get("required") {
                for r in req {
                    if let Some(rk) = r.as_str()
                        && !map.contains_key(rk)
                    {
                        return false;
                    }
                }
            }
            let props = obj.get("properties").and_then(Value::as_object);
            let addl = obj.get("additionalProperties");
            for (k, v) in map {
                if let Some(p_map) = props
                    && let Some(p_schema) = p_map.get(k)
                {
                    if !validate_against_schema(v, p_schema, root, open_refs) {
                        return false;
                    }
                } else if let Some(addl_schema) = addl
                    && !validate_against_schema(v, addl_schema, root, open_refs)
                {
                    return false;
                }
            }
        }
        _ => {}
    }
    true
}

fn json_values_equal(a: &Value, b: &Value) -> bool {
    if a == b {
        return true;
    }
    if let (Value::Number(na), Value::Number(nb)) = (a, b)
        && let (Some(fa), Some(fb)) = (na.as_f64(), nb.as_f64())
    {
        return fa == fb;
    }
    false
}

fn coerce_integral_float(val: Value, types: Option<&BTreeSet<JsonType>>) -> Value {
    if let Some(ts) = types
        && ts.contains(&JsonType::Integer)
        && !ts.contains(&JsonType::Number)
        && let Value::Number(ref n) = val
        && !n.is_i64()
        && !n.is_u64()
        && let Some(f) = n.as_f64()
        && f.is_finite()
        && f.fract() == 0.0
        && f >= (i64::MIN as f64)
        && f < (i64::MAX as f64)
    {
        return json!(f as i64);
    }
    val
}

pub(super) fn decode_parameter_value(
    raw: &str,
    param_schema: Option<&Value>,
    root_schema: &Value,
) -> Value {
    let types = param_schema.and_then(|ps| {
        let mut refs = HashSet::new();
        infer_schema_types(ps, root_schema, &mut refs)
    });

    if let Some(ref ts) = types
        && ts.len() == 1
        && ts.contains(&JsonType::String)
    {
        return Value::String(raw.to_owned());
    }

    let raw_str_val = Value::String(raw.to_owned());
    let validates = |candidate: &Value| -> bool {
        param_schema.is_none_or(|ps| {
            let mut refs = HashSet::new();
            validate_against_schema(candidate, ps, root_schema, &mut refs)
        })
    };

    match serde_json::from_str::<Value>(raw) {
        Ok(parsed) => {
            let coerced = coerce_integral_float(parsed, types.as_ref());
            let Some(ref ts) = types else {
                return coerced;
            };
            if ts.contains(&JsonType::String) {
                if matches!(coerced, Value::Null | Value::String(_)) {
                    if !validates(&raw_str_val) && validates(&coerced) {
                        return coerced;
                    }
                    return raw_str_val;
                }
                if type_matches_set(&coerced, ts) && validates(&coerced) {
                    return coerced;
                }
                return raw_str_val;
            }
            if type_matches_set(&coerced, ts) {
                coerced
            } else {
                raw_str_val
            }
        }
        Err(_) => {
            let Some(ref ts) = types else {
                return raw_str_val;
            };
            let stripped = raw.trim();
            let candidate = if stripped.eq_ignore_ascii_case("true")
                && ts.contains(&JsonType::Boolean)
            {
                Some(Value::Bool(true))
            } else if stripped.eq_ignore_ascii_case("false") && ts.contains(&JsonType::Boolean) {
                Some(Value::Bool(false))
            } else if stripped == "None" && ts.contains(&JsonType::Null) {
                Some(Value::Null)
            } else {
                None
            };
            let Some(cand) = candidate else {
                return raw_str_val;
            };
            if ts.contains(&JsonType::String) {
                if !validates(&raw_str_val) && validates(&cand) {
                    cand
                } else {
                    raw_str_val
                }
            } else if validates(&cand) {
                cand
            } else {
                raw_str_val
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3-Pass Line-Anchored Parameter Scanner & Repair (`qwen4_detector.py`)
// ---------------------------------------------------------------------------
