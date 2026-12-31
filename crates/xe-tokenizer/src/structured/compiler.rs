use super::*;

const ANNOTATION_KEYWORDS: &[&str] = &[
    "title",
    "description",
    "default",
    "examples",
    "$schema",
    "$id",
    "$comment",
    "readOnly",
    "writeOnly",
    "deprecated",
    "$defs",
    "definitions",
];

const SUPPORTED_SCHEMA_KEYWORDS: &[&str] = &[
    "type",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "minItems",
    "maxItems",
    "enum",
    "const",
    "anyOf",
    "oneOf",
    "$ref",
];

impl CompiledJsonSchema {
    /// Schema accepting any valid JSON object (`{"type": "object"}`).
    pub fn any_object() -> Self {
        Self {
            nodes: vec![SchemaNode::Object {
                properties: BTreeMap::new(),
                required: Vec::new(),
                additional_properties: AdditionalProps::Any,
            }],
            root: 0,
            mask_cache: Arc::new(Mutex::new(StateMaskCache::default())),
        }
    }

    /// Compile and validate a JSON Schema document.
    pub fn compile(root_schema: &Value) -> Result<Self> {
        let mut compiler = SchemaCompiler {
            root_doc: root_schema,
            nodes: Vec::new(),
            active_refs: Vec::new(),
        };
        let root = compiler.compile_value(root_schema, 0)?;
        Ok(Self {
            nodes: compiler.nodes,
            root,
            mask_cache: Arc::new(Mutex::new(StateMaskCache::default())),
        })
    }
}

struct SchemaCompiler<'a> {
    root_doc: &'a Value,
    nodes: Vec<SchemaNode>,
    active_refs: Vec<String>,
}

impl<'a> SchemaCompiler<'a> {
    fn push(&mut self, node: SchemaNode) -> usize {
        let idx = self.nodes.len();
        self.nodes.push(node);
        idx
    }

    fn resolve_local_ref(&self, reference: &str) -> Result<&'a Value> {
        let pointer = reference.strip_prefix('#').ok_or_else(|| {
            TokenizerError::Unsupported(format!(
                "external $ref `{reference}` is not supported (only local `#/...` refs are supported)"
            ))
        })?;
        if pointer.is_empty() {
            return Ok(self.root_doc);
        }
        self.root_doc.pointer(pointer).ok_or_else(|| {
            TokenizerError::Invalid(format!("unresolved local JSON Schema $ref `{reference}`"))
        })
    }

    fn compile_const_value(&mut self, value: &Value) -> Result<usize> {
        match value {
            Value::Null => Ok(self.push(SchemaNode::ExactLiteral(literal_null_arc()))),
            Value::Bool(true) => Ok(self.push(SchemaNode::ExactLiteral(literal_true_arc()))),
            Value::Bool(false) => Ok(self.push(SchemaNode::ExactLiteral(literal_false_arc()))),
            Value::Number(num) => Ok(self.push(SchemaNode::ExactLiteral(Arc::from(
                num.to_string().into_bytes(),
            )))),
            Value::String(s) => Ok(self.push(SchemaNode::ExactString(Arc::from(s.as_bytes())))),
            Value::Object(map) => {
                let mut properties = BTreeMap::new();
                let mut required = Vec::with_capacity(map.len());
                for (k, v) in map {
                    let sub = self.compile_const_value(v)?;
                    properties.insert(k.clone(), sub);
                    required.push(k.clone());
                }
                Ok(self.push(SchemaNode::Object {
                    properties,
                    required,
                    additional_properties: AdditionalProps::False,
                }))
            }
            Value::Array(items) => {
                // Exact heterogeneous tuple arrays in const are uncommon; compile homogeneous or
                // reject non-empty heterogeneous arrays explicitly.
                if items.is_empty() {
                    Ok(self.push(SchemaNode::Array {
                        items: None,
                        min_items: 0,
                        max_items: Some(0),
                    }))
                } else {
                    let mut branches = Vec::with_capacity(items.len());
                    for item in items {
                        branches.push(self.compile_const_value(item)?);
                    }
                    let first = branches[0];
                    if branches.iter().all(|&b| b == first) {
                        Ok(self.push(SchemaNode::Array {
                            items: Some(first),
                            min_items: items.len(),
                            max_items: Some(items.len()),
                        }))
                    } else {
                        Err(TokenizerError::Unsupported(
                            "heterogeneous array literals inside `const`/`enum` are not supported"
                                .to_owned(),
                        ))
                    }
                }
            }
        }
    }

    fn compile_value(&mut self, schema: &Value, depth: usize) -> Result<usize> {
        if depth > MAX_SCHEMA_DEPTH {
            return Err(TokenizerError::Unsupported(format!(
                "JSON Schema nesting depth exceeds maximum supported depth {MAX_SCHEMA_DEPTH}"
            )));
        }
        let obj = schema.as_object().ok_or_else(|| {
            TokenizerError::Invalid("JSON Schema node must be an object".to_owned())
        })?;

        for key in obj.keys() {
            let k = key.as_str();
            if !ANNOTATION_KEYWORDS.contains(&k) && !SUPPORTED_SCHEMA_KEYWORDS.contains(&k) {
                return Err(TokenizerError::Unsupported(format!(
                    "unsupported JSON Schema keyword `{k}`"
                )));
            }
        }

        if let Some(ref_val) = obj.get("$ref") {
            for key in obj.keys() {
                let k = key.as_str();
                if k != "$ref" && !ANNOTATION_KEYWORDS.contains(&k) {
                    return Err(TokenizerError::Unsupported(format!(
                        "JSON Schema `$ref` combined with sibling keyword `{k}` is not supported"
                    )));
                }
            }
            let ref_str = ref_val.as_str().ok_or_else(|| {
                TokenizerError::Invalid("JSON Schema `$ref` must be a string".to_owned())
            })?;
            if self.active_refs.iter().any(|r| r == ref_str) {
                return Err(TokenizerError::Unsupported(format!(
                    "recursive JSON Schema $ref `{ref_str}` is not supported"
                )));
            }
            let target = self.resolve_local_ref(ref_str)?;
            self.active_refs.push(ref_str.to_owned());
            let idx = self.compile_value(target, depth + 1);
            self.active_refs.pop();
            return idx;
        }

        if let Some(const_val) = obj.get("const") {
            for key in obj.keys() {
                let k = key.as_str();
                if !matches!(k, "const" | "type") && !ANNOTATION_KEYWORDS.contains(&k) {
                    return Err(TokenizerError::Unsupported(format!(
                        "JSON Schema `const` combined with sibling keyword `{k}` is not supported"
                    )));
                }
            }
            if let Some(ty_val) = obj.get("type")
                && !value_matches_type_decl(const_val, ty_val)?
            {
                return Err(TokenizerError::Invalid(
                    "JSON Schema `const` value does not satisfy sibling `type` constraint"
                        .to_owned(),
                ));
            }
            return self.compile_const_value(const_val);
        }

        if let Some(enum_val) = obj.get("enum") {
            for key in obj.keys() {
                let k = key.as_str();
                if !matches!(k, "enum" | "type") && !ANNOTATION_KEYWORDS.contains(&k) {
                    return Err(TokenizerError::Unsupported(format!(
                        "JSON Schema `enum` combined with sibling keyword `{k}` is not supported"
                    )));
                }
            }
            let items = enum_val.as_array().ok_or_else(|| {
                TokenizerError::Invalid("JSON Schema `enum` must be a non-empty array".to_owned())
            })?;
            if items.is_empty() {
                return Err(TokenizerError::Invalid(
                    "JSON Schema `enum` must not be empty".to_owned(),
                ));
            }
            let ty_decl = obj.get("type");
            let mut branches = Vec::with_capacity(items.len());
            for item in items {
                if let Some(ty_val) = ty_decl
                    && !value_matches_type_decl(item, ty_val)?
                {
                    return Err(TokenizerError::Invalid(
                        "JSON Schema `enum` entry does not satisfy sibling `type` constraint"
                            .to_owned(),
                    ));
                }
                branches.push(self.compile_const_value(item)?);
            }
            return if branches.len() == 1 {
                Ok(branches[0])
            } else {
                Ok(self.push(SchemaNode::AnyOf(branches)))
            };
        }

        if obj.contains_key("anyOf") && obj.contains_key("oneOf") {
            return Err(TokenizerError::Unsupported(
                "JSON Schema combining `anyOf` and `oneOf` on the same node is not supported"
                    .to_owned(),
            ));
        }

        if let Some(arr_val) = obj.get("anyOf") {
            for key in obj.keys() {
                let k = key.as_str();
                if k != "anyOf" && !ANNOTATION_KEYWORDS.contains(&k) {
                    return Err(TokenizerError::Unsupported(format!(
                        "JSON Schema `anyOf` combined with sibling keyword `{k}` is not supported"
                    )));
                }
            }
            let items = arr_val.as_array().ok_or_else(|| {
                TokenizerError::Invalid("JSON Schema `anyOf` must be a non-empty array".to_owned())
            })?;
            if items.is_empty() {
                return Err(TokenizerError::Invalid(
                    "JSON Schema `anyOf` must not be empty".to_owned(),
                ));
            }
            let mut branches = Vec::with_capacity(items.len());
            for item in items {
                branches.push(self.compile_value(item, depth + 1)?);
            }
            return if branches.len() == 1 {
                Ok(branches[0])
            } else {
                Ok(self.push(SchemaNode::AnyOf(branches)))
            };
        }

        if let Some(arr_val) = obj.get("oneOf") {
            for key in obj.keys() {
                let k = key.as_str();
                if k != "oneOf" && !ANNOTATION_KEYWORDS.contains(&k) {
                    return Err(TokenizerError::Unsupported(format!(
                        "JSON Schema `oneOf` combined with sibling keyword `{k}` is not supported"
                    )));
                }
            }
            let items = arr_val.as_array().ok_or_else(|| {
                TokenizerError::Invalid("JSON Schema `oneOf` must be a non-empty array".to_owned())
            })?;
            if items.is_empty() {
                return Err(TokenizerError::Invalid(
                    "JSON Schema `oneOf` must not be empty".to_owned(),
                ));
            }
            let mut branches = Vec::with_capacity(items.len());
            for item in items {
                branches.push(self.compile_value(item, depth + 1)?);
            }
            if branches.len() == 1 {
                return Ok(branches[0]);
            }
            // Soundness guarantee for `oneOf`: a union automaton (`AnyOf`) preserves exact-one
            // semantics if and only if all branches are pairwise mutually exclusive. If any pair
            // can overlap (or cannot be statically proven disjoint), reject at schema compile time
            // rather than silently downgrading `oneOf` to `anyOf`.
            for i in 0..branches.len() {
                for j in (i + 1)..branches.len() {
                    if !self.are_nodes_disjoint(branches[i], branches[j], 0) {
                        return Err(TokenizerError::Unsupported(format!(
                            "JSON Schema `oneOf` branches {i} and {j} are not provably mutually exclusive; overlapping `oneOf` schemas are rejected rather than downgraded to `anyOf`"
                        )));
                    }
                }
            }
            return Ok(self.push(SchemaNode::AnyOf(branches)));
        }

        match obj.get("type") {
            None => {
                // Infer object or array if structural keywords are present; otherwise Any.
                if obj.contains_key("properties")
                    || obj.contains_key("required")
                    || obj.contains_key("additionalProperties")
                {
                    self.compile_object(obj, depth)
                } else if obj.contains_key("items")
                    || obj.contains_key("minItems")
                    || obj.contains_key("maxItems")
                {
                    self.compile_array(obj, depth)
                } else {
                    Ok(self.push(SchemaNode::Any))
                }
            }
            Some(Value::String(ty)) => self.compile_single_type(ty, obj, depth),
            Some(Value::Array(types)) => {
                if types.is_empty() {
                    return Err(TokenizerError::Invalid(
                        "JSON Schema `type` array must not be empty".to_owned(),
                    ));
                }
                let mut branches = Vec::with_capacity(types.len());
                for item in types {
                    let ty = item.as_str().ok_or_else(|| {
                        TokenizerError::Invalid(
                            "JSON Schema `type` array entries must be strings".to_owned(),
                        )
                    })?;
                    branches.push(self.compile_single_type(ty, obj, depth)?);
                }
                if branches.len() == 1 {
                    Ok(branches[0])
                } else {
                    Ok(self.push(SchemaNode::AnyOf(branches)))
                }
            }
            Some(_) => Err(TokenizerError::Invalid(
                "JSON Schema `type` must be a string or array of strings".to_owned(),
            )),
        }
    }

    fn compile_single_type(
        &mut self,
        ty: &str,
        obj: &serde_json::Map<String, Value>,
        depth: usize,
    ) -> Result<usize> {
        match ty {
            "null" => Ok(self.push(SchemaNode::Null)),
            "boolean" => Ok(self.push(SchemaNode::Boolean)),
            "integer" => Ok(self.push(SchemaNode::Integer)),
            "number" => Ok(self.push(SchemaNode::Number)),
            "string" => Ok(self.push(SchemaNode::String)),
            "object" => self.compile_object(obj, depth),
            "array" => self.compile_array(obj, depth),
            other => Err(TokenizerError::Invalid(format!(
                "unknown JSON Schema type `{other}`"
            ))),
        }
    }

    fn compile_object(
        &mut self,
        obj: &serde_json::Map<String, Value>,
        depth: usize,
    ) -> Result<usize> {
        let mut properties = BTreeMap::new();
        if let Some(props_val) = obj.get("properties") {
            let props_map = props_val.as_object().ok_or_else(|| {
                TokenizerError::Invalid("JSON Schema `properties` must be an object".to_owned())
            })?;
            for (k, v) in props_map {
                let sub = self.compile_value(v, depth + 1)?;
                properties.insert(k.clone(), sub);
            }
        }
        let mut required = Vec::new();
        if let Some(req_val) = obj.get("required") {
            let req_arr = req_val.as_array().ok_or_else(|| {
                TokenizerError::Invalid("JSON Schema `required` must be an array".to_owned())
            })?;
            for item in req_arr {
                let name = item.as_str().ok_or_else(|| {
                    TokenizerError::Invalid(
                        "JSON Schema `required` entries must be strings".to_owned(),
                    )
                })?;
                if !required.iter().any(|r| r == name) {
                    required.push(name.to_owned());
                }
            }
        }
        let additional_properties = match obj.get("additionalProperties") {
            None | Some(Value::Bool(true)) => AdditionalProps::Any,
            Some(Value::Bool(false)) => AdditionalProps::False,
            Some(sub @ Value::Object(_)) => {
                AdditionalProps::Schema(self.compile_value(sub, depth + 1)?)
            }
            Some(_) => {
                return Err(TokenizerError::Invalid(
                    "JSON Schema `additionalProperties` must be a boolean or schema object"
                        .to_owned(),
                ));
            }
        };
        if matches!(additional_properties, AdditionalProps::False) {
            for req in &required {
                if !properties.contains_key(req) {
                    return Err(TokenizerError::Invalid(format!(
                        "required property `{req}` is missing from `properties` while `additionalProperties` is false"
                    )));
                }
            }
        }
        Ok(self.push(SchemaNode::Object {
            properties,
            required,
            additional_properties,
        }))
    }

    fn compile_array(
        &mut self,
        obj: &serde_json::Map<String, Value>,
        depth: usize,
    ) -> Result<usize> {
        let items = match obj.get("items") {
            None => None,
            Some(sub @ Value::Object(_)) => Some(self.compile_value(sub, depth + 1)?),
            Some(_) => {
                return Err(TokenizerError::Unsupported(
                    "JSON Schema `items` must be a schema object (tuple arrays are not supported)"
                        .to_owned(),
                ));
            }
        };
        let min_items = match obj.get("minItems") {
            None => 0,
            Some(v) => v.as_u64().ok_or_else(|| {
                TokenizerError::Invalid(
                    "JSON Schema `minItems` must be a non-negative integer".to_owned(),
                )
            })? as usize,
        };
        let max_items = match obj.get("maxItems") {
            None => None,
            Some(v) => Some(v.as_u64().ok_or_else(|| {
                TokenizerError::Invalid(
                    "JSON Schema `maxItems` must be a non-negative integer".to_owned(),
                )
            })? as usize),
        };
        if let Some(max) = max_items
            && min_items > max
        {
            return Err(TokenizerError::Invalid(format!(
                "JSON Schema minItems ({min_items}) > maxItems ({max})"
            )));
        }
        Ok(self.push(SchemaNode::Array {
            items,
            min_items,
            max_items,
        }))
    }

    fn node_kind_mask(&self, idx: usize, depth: usize) -> u8 {
        const KIND_NULL: u8 = 1 << 0;
        const KIND_BOOL: u8 = 1 << 1;
        const KIND_NUMBER: u8 = 1 << 2;
        const KIND_STRING: u8 = 1 << 3;
        const KIND_OBJECT: u8 = 1 << 4;
        const KIND_ARRAY: u8 = 1 << 5;
        const KIND_ALL: u8 =
            KIND_NULL | KIND_BOOL | KIND_NUMBER | KIND_STRING | KIND_OBJECT | KIND_ARRAY;

        if depth > MAX_SCHEMA_DEPTH {
            return KIND_ALL;
        }
        match &self.nodes[idx] {
            SchemaNode::Any => KIND_ALL,
            SchemaNode::Null => KIND_NULL,
            SchemaNode::Boolean => KIND_BOOL,
            SchemaNode::Integer | SchemaNode::Number => KIND_NUMBER,
            SchemaNode::String | SchemaNode::ExactString(_) => KIND_STRING,
            SchemaNode::ExactLiteral(lit) => match lit.as_ref() {
                b"null" => KIND_NULL,
                b"true" | b"false" => KIND_BOOL,
                _ => KIND_NUMBER,
            },
            SchemaNode::Object { .. } => KIND_OBJECT,
            SchemaNode::Array { .. } => KIND_ARRAY,
            SchemaNode::AnyOf(alts) => alts
                .iter()
                .fold(0u8, |acc, &alt| acc | self.node_kind_mask(alt, depth + 1)),
        }
    }

    /// Soundness-preserving static disjointness check between two compiled schema nodes.
    ///
    /// Returns `true` ONLY when it is mathematically impossible for any JSON value to satisfy
    /// both `a` and `b`. Whenever uncertain (e.g., `integer` vs `number`, open objects with
    /// overlapping keys, or depth exceeded), conservatively returns `false`.
    fn are_nodes_disjoint(&self, a: usize, b: usize, depth: usize) -> bool {
        if depth > MAX_SCHEMA_DEPTH {
            return false;
        }
        if let SchemaNode::AnyOf(alts) = &self.nodes[a] {
            return alts
                .iter()
                .all(|&alt| self.are_nodes_disjoint(alt, b, depth + 1));
        }
        if let SchemaNode::AnyOf(alts) = &self.nodes[b] {
            return alts
                .iter()
                .all(|&alt| self.are_nodes_disjoint(a, alt, depth + 1));
        }

        if (self.node_kind_mask(a, depth) & self.node_kind_mask(b, depth)) == 0 {
            return true;
        }

        match (&self.nodes[a], &self.nodes[b]) {
            (SchemaNode::ExactString(s1), SchemaNode::ExactString(s2)) => s1 != s2,
            (SchemaNode::ExactLiteral(l1), SchemaNode::ExactLiteral(l2)) => {
                are_exact_literals_disjoint(l1, l2)
            }
            (SchemaNode::ExactLiteral(lit), SchemaNode::Integer)
            | (SchemaNode::Integer, SchemaNode::ExactLiteral(lit)) => {
                is_non_integer_json_number(lit)
            }
            (
                SchemaNode::Object {
                    properties: p1,
                    required: r1,
                    additional_properties: ap1,
                },
                SchemaNode::Object {
                    properties: p2,
                    required: r2,
                    additional_properties: ap2,
                },
            ) => {
                // 1. A key required by one object is explicitly forbidden by the other.
                if r1
                    .iter()
                    .any(|k| matches!(ap2, AdditionalProps::False) && !p2.contains_key(k))
                {
                    return true;
                }
                if r2
                    .iter()
                    .any(|k| matches!(ap1, AdditionalProps::False) && !p1.contains_key(k))
                {
                    return true;
                }
                // 2. A key required by both objects has provably disjoint value schemas
                //    (e.g., discriminated unions via `{"kind": {"const": "a"}}` vs `"b"`).
                for k in r1 {
                    if !r2.iter().any(|rk| rk == k) {
                        continue;
                    }
                    let s1 = p1.get(k).copied().or(match ap1 {
                        AdditionalProps::Schema(idx) => Some(*idx),
                        AdditionalProps::Any | AdditionalProps::False => None,
                    });
                    let s2 = p2.get(k).copied().or(match ap2 {
                        AdditionalProps::Schema(idx) => Some(*idx),
                        AdditionalProps::Any | AdditionalProps::False => None,
                    });
                    if let (Some(n1), Some(n2)) = (s1, s2)
                        && self.are_nodes_disjoint(n1, n2, depth + 1)
                    {
                        return true;
                    }
                }
                false
            }
            (
                SchemaNode::Array {
                    items: items1,
                    min_items: min1,
                    max_items: max1,
                },
                SchemaNode::Array {
                    items: items2,
                    min_items: min2,
                    max_items: max2,
                },
            ) => {
                if max1.is_some_and(|m1| m1 < *min2) || max2.is_some_and(|m2| m2 < *min1) {
                    return true;
                }
                if *min1 >= 1
                    && *min2 >= 1
                    && let (Some(i1), Some(i2)) = (*items1, *items2)
                    && self.are_nodes_disjoint(i1, i2, depth + 1)
                {
                    return true;
                }
                false
            }
            _ => false,
        }
    }
}

fn are_exact_literals_disjoint(l1: &[u8], l2: &[u8]) -> bool {
    match (l1, l2) {
        (b"true", b"false") | (b"false", b"true") => true,
        (b"true", b"true") | (b"false", b"false") | (b"null", b"null") => false,
        _ => {
            let (Ok(Value::Number(n1)), Ok(Value::Number(n2))) = (
                serde_json::from_slice::<Value>(l1),
                serde_json::from_slice::<Value>(l2),
            ) else {
                return false;
            };
            if let (Some(i1), Some(i2)) = (n1.as_i64(), n2.as_i64()) {
                return i1 != i2;
            }
            if let (Some(u1), Some(u2)) = (n1.as_u64(), n2.as_u64()) {
                return u1 != u2;
            }
            if let (Some(f1), Some(f2)) = (n1.as_f64(), n2.as_f64())
                && f1.is_finite()
                && f2.is_finite()
            {
                let scale = f1.abs().max(f2.abs()).max(1.0);
                return (f1 - f2).abs() > 1e-9 * scale;
            }
            false
        }
    }
}

fn is_non_integer_json_number(lit: &[u8]) -> bool {
    if let Ok(Value::Number(n)) = serde_json::from_slice::<Value>(lit)
        && let Some(f) = n.as_f64()
    {
        return f.is_finite() && f.fract() != 0.0;
    }
    false
}

fn value_matches_single_type(value: &Value, ty: &str) -> Result<bool> {
    let ok = match ty {
        "null" => value.is_null(),
        "boolean" => value.is_boolean(),
        "integer" => match value {
            Value::Number(n) => {
                n.is_i64()
                    || n.is_u64()
                    || n.as_f64()
                        .is_some_and(|f| f.is_finite() && f.fract() == 0.0)
            }
            _ => false,
        },
        "number" => value.is_number(),
        "string" => value.is_string(),
        "object" => value.is_object(),
        "array" => value.is_array(),
        other => {
            return Err(TokenizerError::Unsupported(format!(
                "unsupported JSON Schema type `{other}`"
            )));
        }
    };
    Ok(ok)
}

pub(super) fn value_matches_type_decl(value: &Value, ty_decl: &Value) -> Result<bool> {
    match ty_decl {
        Value::String(ty) => value_matches_single_type(value, ty),
        Value::Array(types) => {
            if types.is_empty() {
                return Err(TokenizerError::Invalid(
                    "JSON Schema `type` array must not be empty".to_owned(),
                ));
            }
            for t in types {
                let ty = t.as_str().ok_or_else(|| {
                    TokenizerError::Invalid(
                        "JSON Schema `type` array entries must be strings".to_owned(),
                    )
                })?;
                if value_matches_single_type(value, ty)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        _ => Err(TokenizerError::Invalid(
            "JSON Schema `type` must be a string or array of strings".to_owned(),
        )),
    }
}
