use rustc_hash::FxHashMap;

#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(FxHashMap<String, JsonValue>),
}

impl JsonValue {
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            JsonValue::Object(map) => map.get(key),
            _ => None,
        }
    }

    pub fn get_path(&self, path: &[&str]) -> Option<&JsonValue> {
        let mut cur = self;
        for &k in path {
            cur = cur.get(k)?;
        }
        Some(cur)
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::Number(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            JsonValue::Number(n) if *n >= 0.0 => Some(*n as u64),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            JsonValue::Number(n) => Some(*n as i64),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            JsonValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(a) => Some(a),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&FxHashMap<String, JsonValue>> {
        match self {
            JsonValue::Object(map) => Some(map),
            _ => None,
        }
    }

    pub fn serialize_id(&self) -> String {
        match self {
            JsonValue::Number(n) => format!("{}", *n as i64),
            JsonValue::String(s) => format!("\"{}\"", escape_json(s)),
            _ => "null".to_string(),
        }
    }
}

pub struct JsonParser<'a> {
    chars: std::str::Chars<'a>,
    cur: Option<char>,
}

impl<'a> JsonParser<'a> {
    pub fn parse(input: &'a str) -> Result<JsonValue, String> {
        let mut p = Self {
            chars: input.chars(),
            cur: None,
        };
        p.bump();
        p.skip_whitespace();
        let val = p.parse_value()?;
        p.skip_whitespace();
        Ok(val)
    }

    fn bump(&mut self) -> Option<char> {
        self.cur = self.chars.next();
        self.cur
    }

    fn skip_whitespace(&mut self) {
        while let Some(c) = self.cur {
            if c.is_whitespace() {
                self.bump();
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self) -> Result<JsonValue, String> {
        self.skip_whitespace();
        match self.cur {
            Some('{') => self.parse_object(),
            Some('[') => self.parse_array(),
            Some('"') => self.parse_string().map(JsonValue::String),
            Some('t') | Some('f') => self.parse_bool(),
            Some('n') => self.parse_null(),
            Some(c) if c == '-' || c.is_ascii_digit() => self.parse_number(),
            Some(c) => Err(format!("Unexpected character '{}'", c)),
            None => Err("Unexpected end of JSON input".into()),
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, String> {
        self.bump(); // consume '{'
        let mut map = FxHashMap::default();
        self.skip_whitespace();
        if self.cur == Some('}') {
            self.bump();
            return Ok(JsonValue::Object(map));
        }

        loop {
            self.skip_whitespace();
            let key = self.parse_string()?;
            self.skip_whitespace();
            if self.cur != Some(':') {
                return Err(format!("Expected ':' after key \"{}\"", key));
            }
            self.bump(); // consume ':'
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_whitespace();
            match self.cur {
                Some(',') => {
                    self.bump();
                    self.skip_whitespace();
                    if self.cur == Some('}') {
                        self.bump();
                        break;
                    }
                }
                Some('}') => {
                    self.bump();
                    break;
                }
                Some(c) => return Err(format!("Expected ',' or '}}' in object, found '{}'", c)),
                None => return Err("Unterminated object in JSON".into()),
            }
        }
        Ok(JsonValue::Object(map))
    }

    fn parse_array(&mut self) -> Result<JsonValue, String> {
        self.bump(); // consume '['
        let mut list = Vec::new();
        self.skip_whitespace();
        if self.cur == Some(']') {
            self.bump();
            return Ok(JsonValue::Array(list));
        }

        loop {
            list.push(self.parse_value()?);
            self.skip_whitespace();
            match self.cur {
                Some(',') => {
                    self.bump();
                    self.skip_whitespace();
                    if self.cur == Some(']') {
                        self.bump();
                        break;
                    }
                }
                Some(']') => {
                    self.bump();
                    break;
                }
                Some(c) => return Err(format!("Expected ',' or ']' in array, found '{}'", c)),
                None => return Err("Unterminated array in JSON".into()),
            }
        }
        Ok(JsonValue::Array(list))
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.cur != Some('"') {
            return Err("Expected '\"'".into());
        }
        self.bump();
        let mut s = String::new();
        while let Some(c) = self.cur {
            if c == '"' {
                self.bump();
                return Ok(s);
            }
            if c == '\\' {
                match self.bump() {
                    Some('"') => s.push('"'),
                    Some('\\') => s.push('\\'),
                    Some('/') => s.push('/'),
                    Some('b') => s.push('\x08'),
                    Some('f') => s.push('\x0C'),
                    Some('n') => s.push('\n'),
                    Some('r') => s.push('\r'),
                    Some('t') => s.push('\t'),
                    Some('u') => {
                        let mut hex = String::with_capacity(4);
                        for _ in 0..4 {
                            if let Some(h) = self.bump() {
                                hex.push(h);
                            }
                        }
                        if let Ok(code) = u16::from_str_radix(&hex, 16) {
                            if let Some(ch) = char::from_u32(code as u32) {
                                s.push(ch);
                            }
                        }
                    }
                    Some(other) => s.push(other),
                    None => return Err("Unfinished escape sequence in string".into()),
                }
            } else {
                s.push(c);
            }
            self.bump();
        }
        Err("Unterminated string in JSON".into())
    }

    fn parse_bool(&mut self) -> Result<JsonValue, String> {
        if self.cur == Some('t') {
            for expected in ['t', 'r', 'u', 'e'] {
                if self.cur != Some(expected) {
                    return Err("Invalid boolean literal".into());
                }
                self.bump();
            }
            Ok(JsonValue::Bool(true))
        } else {
            for expected in ['f', 'a', 'l', 's', 'e'] {
                if self.cur != Some(expected) {
                    return Err("Invalid boolean literal".into());
                }
                self.bump();
            }
            Ok(JsonValue::Bool(false))
        }
    }

    fn parse_null(&mut self) -> Result<JsonValue, String> {
        for expected in ['n', 'u', 'l', 'l'] {
            if self.cur != Some(expected) {
                return Err("Invalid null literal".into());
            }
            self.bump();
        }
        Ok(JsonValue::Null)
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let mut s = String::new();
        while let Some(c) = self.cur {
            if c == '-' || c == '+' || c == '.' || c.is_ascii_digit() || c == 'e' || c == 'E' {
                s.push(c);
                self.bump();
            } else {
                break;
            }
        }
        s.parse::<f64>()
            .map(JsonValue::Number)
            .map_err(|e| format!("Invalid number '{}': {}", s, e))
    }
}

pub fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    escape_json_into(s, &mut out);
    out
}

pub fn escape_json_into(s: &str, out: &mut String) {
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_json() {
        let raw = r#"{
            "jsonrpc": "2.0",
            "id": 1,
            "method": "textDocument/definition",
            "params": {
                "textDocument": { "uri": "file:///test.neo" },
                "position": { "line": 4, "character": 12 },
                "flags": [true, false, null]
            }
        }"#;

        let val = JsonParser::parse(raw).expect("parse json");
        assert_eq!(val.get("jsonrpc").and_then(|v| v.as_str()), Some("2.0"));
        assert_eq!(val.get("id").and_then(|v| v.as_i64()), Some(1));
        assert_eq!(
            val.get_path(&["params", "textDocument", "uri"])
                .and_then(|v| v.as_str()),
            Some("file:///test.neo")
        );
        assert_eq!(
            val.get_path(&["params", "position", "line"])
                .and_then(|v| v.as_u64()),
            Some(4)
        );
        assert_eq!(
            val.get_path(&["params", "position", "character"])
                .and_then(|v| v.as_u64()),
            Some(12)
        );
    }
}
