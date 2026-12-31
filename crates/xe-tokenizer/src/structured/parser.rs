use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum EscapeState {
    None,
    AfterBackslash,
    UnicodeHex(u8), // remaining hex digits: 1..=4
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum NumberPhase {
    Start,
    AfterMinus,
    AfterZero,
    InInt,
    AfterDot,
    InFrac,
    AfterExp,
    AfterExpSign,
    InExp,
}

impl NumberPhase {
    #[inline]
    pub(super) fn is_accepting(self) -> bool {
        matches!(
            self,
            Self::AfterZero | Self::InInt | Self::InFrac | Self::InExp
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) enum ObjectPhase {
    AfterOpen,
    InKey { buf: Vec<u8>, escape: EscapeState },
    AfterKey { key: String },
    AfterValue,
    AfterComma,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[expect(
    clippy::enum_variant_names,
    reason = "mirrors grammar/JSON-schema spec terms"
)]
pub(super) enum ArrayPhase {
    AfterOpen,
    AfterValue,
    AfterComma,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) enum Frame {
    ExpectValue(usize),
    ExpectAnyValue,
    Literal {
        expected: Arc<[u8]>,
        pos: usize,
    },
    ExactString {
        target: Arc<[u8]>,
        pos: usize,
        escape: EscapeState,
    },
    InString {
        escape: EscapeState,
    },
    InNumber {
        integer_only: bool,
        phase: NumberPhase,
    },
    InObject {
        schema_idx: usize,
        seen_keys: Vec<String>,
        phase: ObjectPhase,
    },
    InArray {
        items_schema: Option<usize>,
        min_items: usize,
        max_items: Option<usize>,
        count: usize,
        phase: ArrayPhase,
    },
    /// Free-form JSON object/array (for `SchemaNode::Any`).
    AnyObject {
        phase: AnyObjectPhase,
    },
    AnyArray {
        phase: ArrayPhase,
    },
    Done,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[expect(
    clippy::enum_variant_names,
    reason = "mirrors grammar/JSON-schema spec terms"
)]
pub(super) enum AnyObjectPhase {
    AfterOpen,
    AfterKey,
    AfterValue,
    AfterComma,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct ParserBranch {
    pub(super) stack: Vec<Frame>,
    pub(super) utf8_rem: u8,
}

#[inline]
pub(super) fn is_json_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

impl ParserBranch {
    pub(super) fn new(root: usize) -> Self {
        Self {
            stack: vec![Frame::Done, Frame::ExpectValue(root)],
            utf8_rem: 0,
        }
    }

    pub(super) fn can_finish(&self) -> bool {
        match self.stack.as_slice() {
            [Frame::Done] => true,
            [Frame::Done, Frame::InNumber { phase, .. }] => phase.is_accepting(),
            _ => false,
        }
    }

    pub(super) fn is_unconstrained_plain_string(&self) -> bool {
        self.utf8_rem == 0
            && matches!(
                self.stack.last(),
                Some(Frame::InString {
                    escape: EscapeState::None
                })
            )
    }

    /// Expand top-of-stack `ExpectValue(AnyOf)` into concrete branches before consuming a byte.
    pub(super) fn expand_expect(self, schema: &CompiledJsonSchema, out: &mut Vec<ParserBranch>) {
        if out.len() >= MAX_BRANCHES {
            return;
        }
        if let Some(&Frame::ExpectValue(idx)) = self.stack.last()
            && let SchemaNode::AnyOf(alts) = &schema.nodes[idx]
        {
            for &alt in alts {
                let mut b = self.clone();
                if let Some(top) = b.stack.last_mut() {
                    *top = Frame::ExpectValue(alt);
                }
                b.expand_expect(schema, out);
                if out.len() >= MAX_BRANCHES {
                    break;
                }
            }
            return;
        }
        out.push(self);
    }

    /// Mark bytes that could possibly be accepted as the next byte from this branch.
    pub(super) fn mark_allowed_first_bytes(
        &self,
        schema: &CompiledJsonSchema,
        allowed: &mut [bool; 256],
    ) {
        if self.utf8_rem > 0 {
            allowed[0x80..=0xBF].fill(true);
            return;
        }
        let Some(top) = self.stack.last() else {
            return;
        };
        match top {
            Frame::Done => {
                for &ws in b" \t\r\n" {
                    allowed[ws as usize] = true;
                }
            }
            Frame::ExpectAnyValue => {
                for &ws in b" \t\r\n\"{[tfn-0123456789" {
                    allowed[ws as usize] = true;
                }
            }
            Frame::ExpectValue(idx) => {
                for &ws in b" \t\r\n" {
                    allowed[ws as usize] = true;
                }
                mark_schema_first_bytes(schema, *idx, allowed);
            }
            Frame::Literal { expected, pos } => {
                if let Some(&b) = expected.get(*pos) {
                    allowed[b as usize] = true;
                }
            }
            Frame::ExactString {
                target,
                pos,
                escape,
            } => {
                match escape {
                    EscapeState::None => {
                        if *pos == target.len() {
                            allowed[b'"' as usize] = true;
                        } else {
                            let next = target[*pos];
                            if next >= 0x20 && next != b'"' && next != b'\\' {
                                allowed[next as usize] = true;
                            }
                            // Also allow backslash escape for characters that can be escaped.
                            allowed[b'\\' as usize] = true;
                        }
                    }
                    EscapeState::AfterBackslash => {
                        for &c in b"\"\\/bfnrtu" {
                            allowed[c as usize] = true;
                        }
                    }
                    EscapeState::UnicodeHex(_) => {
                        for b in b'0'..=b'9' {
                            allowed[b as usize] = true;
                        }
                        for b in b'a'..=b'f' {
                            allowed[b as usize] = true;
                        }
                        for b in b'A'..=b'F' {
                            allowed[b as usize] = true;
                        }
                    }
                }
            }
            Frame::InString { escape } => match escape {
                EscapeState::None => {
                    allowed[0x20..=0x7F].fill(true);
                    allowed[0xC2..=0xF4].fill(true);
                }
                EscapeState::AfterBackslash => {
                    for &c in b"\"\\/bfnrtu" {
                        allowed[c as usize] = true;
                    }
                }
                EscapeState::UnicodeHex(_) => {
                    for b in b'0'..=b'9' {
                        allowed[b as usize] = true;
                    }
                    for b in b'a'..=b'f' {
                        allowed[b as usize] = true;
                    }
                    for b in b'A'..=b'F' {
                        allowed[b as usize] = true;
                    }
                }
            },
            Frame::InNumber {
                integer_only,
                phase,
            } => {
                match phase {
                    NumberPhase::Start => {
                        allowed[b'-' as usize] = true;
                        for b in b'0'..=b'9' {
                            allowed[b as usize] = true;
                        }
                    }
                    NumberPhase::AfterMinus => {
                        for b in b'0'..=b'9' {
                            allowed[b as usize] = true;
                        }
                    }
                    NumberPhase::AfterZero => {
                        if !integer_only {
                            allowed[b'.' as usize] = true;
                            allowed[b'e' as usize] = true;
                            allowed[b'E' as usize] = true;
                        }
                    }
                    NumberPhase::InInt => {
                        for b in b'0'..=b'9' {
                            allowed[b as usize] = true;
                        }
                        if !integer_only {
                            allowed[b'.' as usize] = true;
                            allowed[b'e' as usize] = true;
                            allowed[b'E' as usize] = true;
                        }
                    }
                    NumberPhase::AfterDot | NumberPhase::AfterExpSign => {
                        for b in b'0'..=b'9' {
                            allowed[b as usize] = true;
                        }
                    }
                    NumberPhase::InFrac => {
                        for b in b'0'..=b'9' {
                            allowed[b as usize] = true;
                        }
                        allowed[b'e' as usize] = true;
                        allowed[b'E' as usize] = true;
                    }
                    NumberPhase::AfterExp => {
                        allowed[b'+' as usize] = true;
                        allowed[b'-' as usize] = true;
                        for b in b'0'..=b'9' {
                            allowed[b as usize] = true;
                        }
                    }
                    NumberPhase::InExp => {
                        for b in b'0'..=b'9' {
                            allowed[b as usize] = true;
                        }
                    }
                }
                if phase.is_accepting() {
                    // Any delimiter accepted by parent frame can terminate the number.
                    for &d in b" \t\r\n,}]" {
                        allowed[d as usize] = true;
                    }
                }
            }
            Frame::InObject {
                schema_idx,
                seen_keys,
                phase,
            } => {
                let SchemaNode::Object {
                    properties,
                    required,
                    additional_properties,
                } = &schema.nodes[*schema_idx]
                else {
                    return;
                };
                match phase {
                    ObjectPhase::AfterOpen => {
                        for &ws in b" \t\r\n" {
                            allowed[ws as usize] = true;
                        }
                        if can_add_more_keys(properties, seen_keys, additional_properties) {
                            allowed[b'"' as usize] = true;
                        }
                        if all_required_seen(required, seen_keys) {
                            allowed[b'}' as usize] = true;
                        }
                    }
                    ObjectPhase::InKey { buf, escape } => match escape {
                        EscapeState::None => {
                            if matches!(additional_properties, AdditionalProps::False) {
                                // Only allow bytes matching an unseen property name prefix (or `"` if exact match).
                                for key in properties.keys() {
                                    if seen_keys.iter().any(|s| s == key) {
                                        continue;
                                    }
                                    let kb = key.as_bytes();
                                    if kb == buf.as_slice() {
                                        allowed[b'"' as usize] = true;
                                    } else if kb.starts_with(buf) {
                                        let next = kb[buf.len()];
                                        if next >= 0x20 && next != b'"' && next != b'\\' {
                                            allowed[next as usize] = true;
                                        }
                                        allowed[b'\\' as usize] = true;
                                    }
                                }
                            } else {
                                allowed[0x20..=0x7F].fill(true);
                                allowed[0xC2..=0xF4].fill(true);
                            }
                        }
                        EscapeState::AfterBackslash => {
                            for &c in b"\"\\/bfnrtu" {
                                allowed[c as usize] = true;
                            }
                        }
                        EscapeState::UnicodeHex(_) => {
                            for b in b'0'..=b'9' {
                                allowed[b as usize] = true;
                            }
                            for b in b'a'..=b'f' {
                                allowed[b as usize] = true;
                            }
                            for b in b'A'..=b'F' {
                                allowed[b as usize] = true;
                            }
                        }
                    },
                    ObjectPhase::AfterKey { .. } => {
                        for &ws in b" \t\r\n:" {
                            allowed[ws as usize] = true;
                        }
                    }
                    ObjectPhase::AfterValue => {
                        for &ws in b" \t\r\n" {
                            allowed[ws as usize] = true;
                        }
                        if can_add_more_keys(properties, seen_keys, additional_properties) {
                            allowed[b',' as usize] = true;
                        }
                        if all_required_seen(required, seen_keys) {
                            allowed[b'}' as usize] = true;
                        }
                    }
                    ObjectPhase::AfterComma => {
                        for &ws in b" \t\r\n\"" {
                            allowed[ws as usize] = true;
                        }
                    }
                }
            }
            Frame::InArray {
                min_items,
                max_items,
                count,
                phase,
                ..
            } => {
                for &ws in b" \t\r\n" {
                    allowed[ws as usize] = true;
                }
                match phase {
                    ArrayPhase::AfterOpen => {
                        if *count >= *min_items {
                            allowed[b']' as usize] = true;
                        }
                        if max_items.is_none_or(|m| *count < m) {
                            // First element can start with any value's first byte.
                            allowed[0x20..=0x7F].fill(true);
                        }
                    }
                    ArrayPhase::AfterValue => {
                        if *count >= *min_items {
                            allowed[b']' as usize] = true;
                        }
                        if max_items.is_none_or(|m| *count < m) {
                            allowed[b',' as usize] = true;
                        }
                    }
                    ArrayPhase::AfterComma => {
                        allowed[0x20..=0x7F].fill(true);
                    }
                }
            }
            Frame::AnyObject { phase } => {
                for &ws in b" \t\r\n" {
                    allowed[ws as usize] = true;
                }
                match phase {
                    AnyObjectPhase::AfterOpen => {
                        allowed[b'}' as usize] = true;
                        allowed[b'"' as usize] = true;
                    }
                    AnyObjectPhase::AfterKey => {
                        allowed[b':' as usize] = true;
                    }
                    AnyObjectPhase::AfterValue => {
                        allowed[b',' as usize] = true;
                        allowed[b'}' as usize] = true;
                    }
                    AnyObjectPhase::AfterComma => {
                        allowed[b'"' as usize] = true;
                    }
                }
            }
            Frame::AnyArray { phase } => {
                for &ws in b" \t\r\n" {
                    allowed[ws as usize] = true;
                }
                match phase {
                    ArrayPhase::AfterOpen => {
                        allowed[b']' as usize] = true;
                        allowed[0x20..=0x7F].fill(true);
                    }
                    ArrayPhase::AfterValue => {
                        allowed[b',' as usize] = true;
                        allowed[b']' as usize] = true;
                    }
                    ArrayPhase::AfterComma => {
                        allowed[0x20..=0x7F].fill(true);
                    }
                }
            }
        }
    }

    /// Feed a single byte, pushing all surviving successor branches into `out`.
    pub(super) fn step_byte(
        mut self,
        byte: u8,
        schema: &CompiledJsonSchema,
        out: &mut Vec<ParserBranch>,
    ) {
        if out.len() >= MAX_BRANCHES {
            return;
        }
        // Handle multi-byte UTF-8 continuation bytes inside string frames.
        if self.utf8_rem > 0 {
            if !(0x80..=0xBF).contains(&byte) {
                return;
            }
            self.utf8_rem -= 1;
            match self.stack.last_mut() {
                Some(Frame::InString { .. }) => {
                    out.push(self);
                }
                Some(Frame::InObject {
                    schema_idx,
                    seen_keys,
                    phase: ObjectPhase::InKey { buf, .. },
                }) => {
                    buf.push(byte);
                    if let SchemaNode::Object {
                        properties,
                        additional_properties: AdditionalProps::False,
                        ..
                    } = &schema.nodes[*schema_idx]
                    {
                        let ok = properties.keys().any(|k| {
                            !seen_keys.iter().any(|s| s == k) && k.as_bytes().starts_with(buf)
                        });
                        if !ok {
                            return;
                        }
                    }
                    out.push(self);
                }
                Some(Frame::ExactString { target, pos, .. }) if target.get(*pos) == Some(&byte) => {
                    *pos += 1;
                    out.push(self);
                }
                _ => {}
            }
            return;
        }

        let Some(top) = self.stack.pop() else {
            return;
        };

        match top {
            Frame::Done => {
                if is_json_ws(byte) {
                    self.stack.push(Frame::Done);
                    out.push(self);
                }
            }
            Frame::ExpectAnyValue => {
                self.enter_any_value(byte, schema, out);
            }
            Frame::ExpectValue(idx) => {
                if is_json_ws(byte) {
                    self.stack.push(Frame::ExpectValue(idx));
                    out.push(self);
                    return;
                }
                match &schema.nodes[idx] {
                    SchemaNode::Any => self.enter_any_value(byte, schema, out),
                    SchemaNode::Null => {
                        if byte == b'n' {
                            self.stack.push(Frame::Literal {
                                expected: literal_null_arc(),
                                pos: 1,
                            });
                            out.push(self);
                        }
                    }
                    SchemaNode::Boolean => {
                        if byte == b't' {
                            self.stack.push(Frame::Literal {
                                expected: literal_true_arc(),
                                pos: 1,
                            });
                            out.push(self);
                        } else if byte == b'f' {
                            self.stack.push(Frame::Literal {
                                expected: literal_false_arc(),
                                pos: 1,
                            });
                            out.push(self);
                        }
                    }
                    SchemaNode::Integer => {
                        self.stack.push(Frame::InNumber {
                            integer_only: true,
                            phase: NumberPhase::Start,
                        });
                        self.step_byte(byte, schema, out);
                    }
                    SchemaNode::Number => {
                        self.stack.push(Frame::InNumber {
                            integer_only: false,
                            phase: NumberPhase::Start,
                        });
                        self.step_byte(byte, schema, out);
                    }
                    SchemaNode::String => {
                        if byte == b'"' {
                            self.stack.push(Frame::InString {
                                escape: EscapeState::None,
                            });
                            out.push(self);
                        }
                    }
                    SchemaNode::ExactLiteral(lit) => {
                        if lit.first() == Some(&byte) {
                            if lit.len() > 1 {
                                self.stack.push(Frame::Literal {
                                    expected: Arc::clone(lit),
                                    pos: 1,
                                });
                            }
                            out.push(self);
                        }
                    }
                    SchemaNode::ExactString(s) => {
                        if byte == b'"' {
                            self.stack.push(Frame::ExactString {
                                target: Arc::clone(s),
                                pos: 0,
                                escape: EscapeState::None,
                            });
                            out.push(self);
                        }
                    }
                    SchemaNode::Object { .. } => {
                        if byte == b'{' {
                            self.stack.push(Frame::InObject {
                                schema_idx: idx,
                                seen_keys: Vec::new(),
                                phase: ObjectPhase::AfterOpen,
                            });
                            out.push(self);
                        }
                    }
                    SchemaNode::Array {
                        items,
                        min_items,
                        max_items,
                    } => {
                        if byte == b'[' {
                            self.stack.push(Frame::InArray {
                                items_schema: *items,
                                min_items: *min_items,
                                max_items: *max_items,
                                count: 0,
                                phase: ArrayPhase::AfterOpen,
                            });
                            out.push(self);
                        }
                    }
                    SchemaNode::AnyOf(alts) => {
                        for &alt in alts {
                            let mut b = self.clone();
                            b.stack.push(Frame::ExpectValue(alt));
                            b.step_byte(byte, schema, out);
                            if out.len() >= MAX_BRANCHES {
                                break;
                            }
                        }
                    }
                }
            }
            Frame::Literal { expected, pos } => {
                if expected.get(pos) == Some(&byte) {
                    if pos + 1 < expected.len() {
                        self.stack.push(Frame::Literal {
                            expected,
                            pos: pos + 1,
                        });
                    }
                    out.push(self);
                }
            }
            Frame::ExactString {
                target,
                pos,
                escape,
            } => {
                match escape {
                    EscapeState::None => {
                        if byte == b'"' {
                            if pos == target.len() {
                                out.push(self);
                            }
                        } else if byte == b'\\' {
                            if pos < target.len() {
                                self.stack.push(Frame::ExactString {
                                    target,
                                    pos,
                                    escape: EscapeState::AfterBackslash,
                                });
                                out.push(self);
                            }
                        } else if byte >= 0x20 && target.get(pos) == Some(&byte) {
                            if let Some(rem) = utf8_lead_continuation_len(byte) {
                                self.utf8_rem = rem;
                            } else if byte >= 0x80 {
                                return;
                            }
                            self.stack.push(Frame::ExactString {
                                target,
                                pos: pos + 1,
                                escape: EscapeState::None,
                            });
                            out.push(self);
                        }
                    }
                    EscapeState::AfterBackslash => {
                        if let Some(unescaped) = decode_simple_escape(byte) {
                            if target.get(pos) == Some(&unescaped) {
                                self.stack.push(Frame::ExactString {
                                    target,
                                    pos: pos + 1,
                                    escape: EscapeState::None,
                                });
                                out.push(self);
                            }
                        } else if byte == b'u' {
                            // Keep unicode escape simple: reject `\uXXXX` inside ExactString
                            // unless target has remaining bytes (rare in enum keys).
                        }
                    }
                    EscapeState::UnicodeHex(_) => {}
                }
            }
            Frame::InString { escape } => match escape {
                EscapeState::None => {
                    if byte == b'"' {
                        out.push(self);
                    } else if byte == b'\\' {
                        self.stack.push(Frame::InString {
                            escape: EscapeState::AfterBackslash,
                        });
                        out.push(self);
                    } else if byte < 0x20 {
                        // Unescaped control bytes are invalid in JSON strings.
                    } else if byte < 0x80 {
                        self.stack.push(Frame::InString {
                            escape: EscapeState::None,
                        });
                        out.push(self);
                    } else if let Some(rem) = utf8_lead_continuation_len(byte) {
                        self.utf8_rem = rem;
                        self.stack.push(Frame::InString {
                            escape: EscapeState::None,
                        });
                        out.push(self);
                    }
                }
                EscapeState::AfterBackslash => {
                    if decode_simple_escape(byte).is_some() {
                        self.stack.push(Frame::InString {
                            escape: EscapeState::None,
                        });
                        out.push(self);
                    } else if byte == b'u' {
                        self.stack.push(Frame::InString {
                            escape: EscapeState::UnicodeHex(4),
                        });
                        out.push(self);
                    }
                }
                EscapeState::UnicodeHex(rem) => {
                    if byte.is_ascii_hexdigit() {
                        let next_esc = if rem <= 1 {
                            EscapeState::None
                        } else {
                            EscapeState::UnicodeHex(rem - 1)
                        };
                        self.stack.push(Frame::InString { escape: next_esc });
                        out.push(self);
                    }
                }
            },
            Frame::InNumber {
                integer_only,
                phase,
            } => {
                let next_phase = match phase {
                    NumberPhase::Start => match byte {
                        b'-' => Some(NumberPhase::AfterMinus),
                        b'0' => Some(NumberPhase::AfterZero),
                        b'1'..=b'9' => Some(NumberPhase::InInt),
                        _ => None,
                    },
                    NumberPhase::AfterMinus => match byte {
                        b'0' => Some(NumberPhase::AfterZero),
                        b'1'..=b'9' => Some(NumberPhase::InInt),
                        _ => None,
                    },
                    NumberPhase::AfterZero => match byte {
                        b'.' if !integer_only => Some(NumberPhase::AfterDot),
                        b'e' | b'E' if !integer_only => Some(NumberPhase::AfterExp),
                        _ => None,
                    },
                    NumberPhase::InInt => match byte {
                        b'0'..=b'9' => Some(NumberPhase::InInt),
                        b'.' if !integer_only => Some(NumberPhase::AfterDot),
                        b'e' | b'E' if !integer_only => Some(NumberPhase::AfterExp),
                        _ => None,
                    },
                    NumberPhase::AfterDot => match byte {
                        b'0'..=b'9' => Some(NumberPhase::InFrac),
                        _ => None,
                    },
                    NumberPhase::InFrac => match byte {
                        b'0'..=b'9' => Some(NumberPhase::InFrac),
                        b'e' | b'E' => Some(NumberPhase::AfterExp),
                        _ => None,
                    },
                    NumberPhase::AfterExp => match byte {
                        b'+' | b'-' => Some(NumberPhase::AfterExpSign),
                        b'0'..=b'9' => Some(NumberPhase::InExp),
                        _ => None,
                    },
                    NumberPhase::AfterExpSign | NumberPhase::InExp => match byte {
                        b'0'..=b'9' => Some(NumberPhase::InExp),
                        _ => None,
                    },
                };
                if let Some(np) = next_phase {
                    self.stack.push(Frame::InNumber {
                        integer_only,
                        phase: np,
                    });
                    out.push(self);
                } else if phase.is_accepting() {
                    // Number finished: re-process delimiter byte in the parent frame.
                    self.step_byte(byte, schema, out);
                }
            }
            Frame::InObject {
                schema_idx,
                mut seen_keys,
                phase,
            } => {
                let SchemaNode::Object {
                    properties,
                    required,
                    additional_properties,
                } = &schema.nodes[schema_idx]
                else {
                    return;
                };
                match phase {
                    ObjectPhase::AfterOpen => {
                        if is_json_ws(byte) {
                            self.stack.push(Frame::InObject {
                                schema_idx,
                                seen_keys,
                                phase: ObjectPhase::AfterOpen,
                            });
                            out.push(self);
                        } else if byte == b'}' {
                            if all_required_seen(required, &seen_keys) {
                                out.push(self);
                            }
                        } else if byte == b'"'
                            && can_add_more_keys(properties, &seen_keys, additional_properties)
                        {
                            self.stack.push(Frame::InObject {
                                schema_idx,
                                seen_keys,
                                phase: ObjectPhase::InKey {
                                    buf: Vec::new(),
                                    escape: EscapeState::None,
                                },
                            });
                            out.push(self);
                        }
                    }
                    ObjectPhase::InKey { mut buf, escape } => match escape {
                        EscapeState::None => {
                            if byte == b'"' {
                                let Ok(key) = String::from_utf8(buf) else {
                                    return;
                                };
                                // Reject duplicate keys.
                                if seen_keys.iter().any(|s| s == &key) {
                                    return;
                                }
                                if matches!(additional_properties, AdditionalProps::False)
                                    && !properties.contains_key(&key)
                                {
                                    return;
                                }
                                self.stack.push(Frame::InObject {
                                    schema_idx,
                                    seen_keys,
                                    phase: ObjectPhase::AfterKey { key },
                                });
                                out.push(self);
                            } else if byte == b'\\' {
                                self.stack.push(Frame::InObject {
                                    schema_idx,
                                    seen_keys,
                                    phase: ObjectPhase::InKey {
                                        buf,
                                        escape: EscapeState::AfterBackslash,
                                    },
                                });
                                out.push(self);
                            } else if byte < 0x20 {
                                // Unescaped control bytes are invalid in JSON keys.
                            } else {
                                if byte >= 0x80 {
                                    let Some(rem) = utf8_lead_continuation_len(byte) else {
                                        return;
                                    };
                                    self.utf8_rem = rem;
                                }
                                buf.push(byte);
                                if matches!(additional_properties, AdditionalProps::False) {
                                    let ok = properties.keys().any(|k| {
                                        !seen_keys.iter().any(|s| s == k)
                                            && k.as_bytes().starts_with(&buf)
                                    });
                                    if !ok {
                                        return;
                                    }
                                }
                                self.stack.push(Frame::InObject {
                                    schema_idx,
                                    seen_keys,
                                    phase: ObjectPhase::InKey {
                                        buf,
                                        escape: EscapeState::None,
                                    },
                                });
                                out.push(self);
                            }
                        }
                        EscapeState::AfterBackslash => {
                            if let Some(unescaped) = decode_simple_escape(byte) {
                                buf.push(unescaped);
                                if matches!(additional_properties, AdditionalProps::False) {
                                    let ok = properties.keys().any(|k| {
                                        !seen_keys.iter().any(|s| s == k)
                                            && k.as_bytes().starts_with(&buf)
                                    });
                                    if !ok {
                                        return;
                                    }
                                }
                                self.stack.push(Frame::InObject {
                                    schema_idx,
                                    seen_keys,
                                    phase: ObjectPhase::InKey {
                                        buf,
                                        escape: EscapeState::None,
                                    },
                                });
                                out.push(self);
                            } else if byte == b'u'
                                && !matches!(additional_properties, AdditionalProps::False)
                            {
                                self.stack.push(Frame::InObject {
                                    schema_idx,
                                    seen_keys,
                                    phase: ObjectPhase::InKey {
                                        buf,
                                        escape: EscapeState::UnicodeHex(4),
                                    },
                                });
                                out.push(self);
                            }
                        }
                        EscapeState::UnicodeHex(rem) => {
                            if byte.is_ascii_hexdigit() {
                                let next_esc = if rem <= 1 {
                                    EscapeState::None
                                } else {
                                    EscapeState::UnicodeHex(rem - 1)
                                };
                                self.stack.push(Frame::InObject {
                                    schema_idx,
                                    seen_keys,
                                    phase: ObjectPhase::InKey {
                                        buf,
                                        escape: next_esc,
                                    },
                                });
                                out.push(self);
                            }
                        }
                    },
                    ObjectPhase::AfterKey { key } => {
                        if is_json_ws(byte) {
                            self.stack.push(Frame::InObject {
                                schema_idx,
                                seen_keys,
                                phase: ObjectPhase::AfterKey { key },
                            });
                            out.push(self);
                        } else if byte == b':' {
                            let val_schema =
                                properties
                                    .get(&key)
                                    .copied()
                                    .or(match additional_properties {
                                        AdditionalProps::Schema(s) => Some(*s),
                                        AdditionalProps::Any | AdditionalProps::False => None,
                                    });
                            seen_keys.push(key);
                            self.stack.push(Frame::InObject {
                                schema_idx,
                                seen_keys,
                                phase: ObjectPhase::AfterValue,
                            });
                            if let Some(vs) = val_schema {
                                self.stack.push(Frame::ExpectValue(vs));
                            } else {
                                self.stack.push(Frame::ExpectAnyValue);
                            }
                            out.push(self);
                        }
                    }
                    ObjectPhase::AfterValue => {
                        if is_json_ws(byte) {
                            self.stack.push(Frame::InObject {
                                schema_idx,
                                seen_keys,
                                phase: ObjectPhase::AfterValue,
                            });
                            out.push(self);
                        } else if byte == b'}' {
                            if all_required_seen(required, &seen_keys) {
                                out.push(self);
                            }
                        } else if byte == b','
                            && can_add_more_keys(properties, &seen_keys, additional_properties)
                        {
                            self.stack.push(Frame::InObject {
                                schema_idx,
                                seen_keys,
                                phase: ObjectPhase::AfterComma,
                            });
                            out.push(self);
                        }
                    }
                    ObjectPhase::AfterComma => {
                        if is_json_ws(byte) {
                            self.stack.push(Frame::InObject {
                                schema_idx,
                                seen_keys,
                                phase: ObjectPhase::AfterComma,
                            });
                            out.push(self);
                        } else if byte == b'"' {
                            self.stack.push(Frame::InObject {
                                schema_idx,
                                seen_keys,
                                phase: ObjectPhase::InKey {
                                    buf: Vec::new(),
                                    escape: EscapeState::None,
                                },
                            });
                            out.push(self);
                        }
                    }
                }
            }
            Frame::InArray {
                items_schema,
                min_items,
                max_items,
                count,
                phase,
            } => match phase {
                ArrayPhase::AfterOpen => {
                    if is_json_ws(byte) {
                        self.stack.push(Frame::InArray {
                            items_schema,
                            min_items,
                            max_items,
                            count,
                            phase: ArrayPhase::AfterOpen,
                        });
                        out.push(self);
                    } else if byte == b']' {
                        if count >= min_items {
                            out.push(self);
                        }
                    } else if max_items.is_none_or(|m| count < m) {
                        self.stack.push(Frame::InArray {
                            items_schema,
                            min_items,
                            max_items,
                            count: count + 1,
                            phase: ArrayPhase::AfterValue,
                        });
                        if let Some(is) = items_schema {
                            self.stack.push(Frame::ExpectValue(is));
                            self.step_byte(byte, schema, out);
                        } else {
                            self.enter_any_value(byte, schema, out);
                        }
                    }
                }
                ArrayPhase::AfterValue => {
                    if is_json_ws(byte) {
                        self.stack.push(Frame::InArray {
                            items_schema,
                            min_items,
                            max_items,
                            count,
                            phase: ArrayPhase::AfterValue,
                        });
                        out.push(self);
                    } else if byte == b']' {
                        if count >= min_items {
                            out.push(self);
                        }
                    } else if byte == b',' && max_items.is_none_or(|m| count < m) {
                        self.stack.push(Frame::InArray {
                            items_schema,
                            min_items,
                            max_items,
                            count,
                            phase: ArrayPhase::AfterComma,
                        });
                        out.push(self);
                    }
                }
                ArrayPhase::AfterComma => {
                    if is_json_ws(byte) {
                        self.stack.push(Frame::InArray {
                            items_schema,
                            min_items,
                            max_items,
                            count,
                            phase: ArrayPhase::AfterComma,
                        });
                        out.push(self);
                    } else {
                        self.stack.push(Frame::InArray {
                            items_schema,
                            min_items,
                            max_items,
                            count: count + 1,
                            phase: ArrayPhase::AfterValue,
                        });
                        if let Some(is) = items_schema {
                            self.stack.push(Frame::ExpectValue(is));
                            self.step_byte(byte, schema, out);
                        } else {
                            self.enter_any_value(byte, schema, out);
                        }
                    }
                }
            },
            Frame::AnyObject { phase } => match phase {
                AnyObjectPhase::AfterOpen => {
                    if is_json_ws(byte) {
                        self.stack.push(Frame::AnyObject {
                            phase: AnyObjectPhase::AfterOpen,
                        });
                        out.push(self);
                    } else if byte == b'}' {
                        out.push(self);
                    } else if byte == b'"' {
                        self.stack.push(Frame::AnyObject {
                            phase: AnyObjectPhase::AfterKey,
                        });
                        self.stack.push(Frame::InString {
                            escape: EscapeState::None,
                        });
                        out.push(self);
                    }
                }
                AnyObjectPhase::AfterKey => {
                    if is_json_ws(byte) {
                        self.stack.push(Frame::AnyObject {
                            phase: AnyObjectPhase::AfterKey,
                        });
                        out.push(self);
                    } else if byte == b':' {
                        self.stack.push(Frame::AnyObject {
                            phase: AnyObjectPhase::AfterValue,
                        });
                        self.push_any_value_frame();
                        out.push(self);
                    }
                }
                AnyObjectPhase::AfterValue => {
                    if is_json_ws(byte) {
                        self.stack.push(Frame::AnyObject {
                            phase: AnyObjectPhase::AfterValue,
                        });
                        out.push(self);
                    } else if byte == b'}' {
                        out.push(self);
                    } else if byte == b',' {
                        self.stack.push(Frame::AnyObject {
                            phase: AnyObjectPhase::AfterComma,
                        });
                        out.push(self);
                    }
                }
                AnyObjectPhase::AfterComma => {
                    if is_json_ws(byte) {
                        self.stack.push(Frame::AnyObject {
                            phase: AnyObjectPhase::AfterComma,
                        });
                        out.push(self);
                    } else if byte == b'"' {
                        self.stack.push(Frame::AnyObject {
                            phase: AnyObjectPhase::AfterKey,
                        });
                        self.stack.push(Frame::InString {
                            escape: EscapeState::None,
                        });
                        out.push(self);
                    }
                }
            },
            Frame::AnyArray { phase } => match phase {
                ArrayPhase::AfterOpen => {
                    if is_json_ws(byte) {
                        self.stack.push(Frame::AnyArray {
                            phase: ArrayPhase::AfterOpen,
                        });
                        out.push(self);
                    } else if byte == b']' {
                        out.push(self);
                    } else {
                        self.stack.push(Frame::AnyArray {
                            phase: ArrayPhase::AfterValue,
                        });
                        self.enter_any_value(byte, schema, out);
                    }
                }
                ArrayPhase::AfterValue => {
                    if is_json_ws(byte) {
                        self.stack.push(Frame::AnyArray {
                            phase: ArrayPhase::AfterValue,
                        });
                        out.push(self);
                    } else if byte == b']' {
                        out.push(self);
                    } else if byte == b',' {
                        self.stack.push(Frame::AnyArray {
                            phase: ArrayPhase::AfterComma,
                        });
                        out.push(self);
                    }
                }
                ArrayPhase::AfterComma => {
                    if is_json_ws(byte) {
                        self.stack.push(Frame::AnyArray {
                            phase: ArrayPhase::AfterComma,
                        });
                        out.push(self);
                    } else {
                        self.stack.push(Frame::AnyArray {
                            phase: ArrayPhase::AfterValue,
                        });
                        self.enter_any_value(byte, schema, out);
                    }
                }
            },
        }
    }

    pub(super) fn push_any_value_frame(&mut self) {
        self.stack.push(Frame::ExpectAnyValue);
    }

    pub(super) fn enter_any_value(
        mut self,
        byte: u8,
        schema: &CompiledJsonSchema,
        out: &mut Vec<ParserBranch>,
    ) {
        if is_json_ws(byte) {
            self.push_any_value_frame();
            out.push(self);
            return;
        }
        match byte {
            b'"' => {
                self.stack.push(Frame::InString {
                    escape: EscapeState::None,
                });
                out.push(self);
            }
            b'{' => {
                self.stack.push(Frame::AnyObject {
                    phase: AnyObjectPhase::AfterOpen,
                });
                out.push(self);
            }
            b'[' => {
                self.stack.push(Frame::AnyArray {
                    phase: ArrayPhase::AfterOpen,
                });
                out.push(self);
            }
            b't' => {
                self.stack.push(Frame::Literal {
                    expected: literal_true_arc(),
                    pos: 1,
                });
                out.push(self);
            }
            b'f' => {
                self.stack.push(Frame::Literal {
                    expected: literal_false_arc(),
                    pos: 1,
                });
                out.push(self);
            }
            b'n' => {
                self.stack.push(Frame::Literal {
                    expected: literal_null_arc(),
                    pos: 1,
                });
                out.push(self);
            }
            b'-' | b'0'..=b'9' => {
                self.stack.push(Frame::InNumber {
                    integer_only: false,
                    phase: NumberPhase::Start,
                });
                self.step_byte(byte, schema, out);
            }
            _ => {}
        }
    }
}

pub(super) fn mark_schema_first_bytes(
    schema: &CompiledJsonSchema,
    idx: usize,
    allowed: &mut [bool; 256],
) {
    match &schema.nodes[idx] {
        SchemaNode::Any => {
            for &b in b"\"{[tfn-0123456789" {
                allowed[b as usize] = true;
            }
        }
        SchemaNode::Null => allowed[b'n' as usize] = true,
        SchemaNode::Boolean => {
            allowed[b't' as usize] = true;
            allowed[b'f' as usize] = true;
        }
        SchemaNode::Integer | SchemaNode::Number => {
            allowed[b'-' as usize] = true;
            for b in b'0'..=b'9' {
                allowed[b as usize] = true;
            }
        }
        SchemaNode::String | SchemaNode::ExactString(_) => allowed[b'"' as usize] = true,
        SchemaNode::ExactLiteral(lit) => {
            if let Some(&b) = lit.first() {
                allowed[b as usize] = true;
            }
        }
        SchemaNode::Object { .. } => allowed[b'{' as usize] = true,
        SchemaNode::Array { .. } => allowed[b'[' as usize] = true,
        SchemaNode::AnyOf(alts) => {
            for &alt in alts {
                mark_schema_first_bytes(schema, alt, allowed);
            }
        }
    }
}

pub(super) fn all_required_seen(required: &[String], seen_keys: &[String]) -> bool {
    required
        .iter()
        .all(|req| seen_keys.iter().any(|seen| seen == req))
}

pub(super) fn can_add_more_keys(
    properties: &BTreeMap<String, usize>,
    seen_keys: &[String],
    additional: &AdditionalProps,
) -> bool {
    match additional {
        AdditionalProps::Any | AdditionalProps::Schema(_) => true,
        AdditionalProps::False => properties.keys().any(|k| !seen_keys.iter().any(|s| s == k)),
    }
}

#[inline]
pub(super) fn decode_simple_escape(byte: u8) -> Option<u8> {
    match byte {
        b'"' => Some(b'"'),
        b'\\' => Some(b'\\'),
        b'/' => Some(b'/'),
        b'b' => Some(0x08),
        b'f' => Some(0x0C),
        b'n' => Some(b'\n'),
        b'r' => Some(b'\r'),
        b't' => Some(b'\t'),
        _ => None,
    }
}

#[inline]
pub(super) fn utf8_lead_continuation_len(byte: u8) -> Option<u8> {
    match byte {
        0xC2..=0xDF => Some(1),
        0xE0..=0xEF => Some(2),
        0xF0..=0xF4 => Some(3),
        _ => None,
    }
}
