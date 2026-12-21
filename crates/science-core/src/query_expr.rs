use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value;

use crate::model::{RETRIEVAL_ONLY_FIELD_KEYS, SourceRecord};
use crate::normalize::{sanitize_md_inline, source_id_sort_key};

pub const MAX_WHERE_LEN: usize = 1000;
pub const MAX_WHERE_NODES: usize = 128;

pub const BUILTIN_SOURCE_FIELDS: &[&str] = &[
    "source_id",
    "id",
    "title",
    "authors",
    "year",
    "venue",
    "doi",
    "url",
    "citations",
    "verification_status",
    "access_tier",
    "pinned",
    "tags",
    "findings",
    "notes",
    "has_abstract",
    "has_fulltext",
    "span_count",
    "reader_count",
    "note_count",
    "scanned",
];

#[derive(Clone, Debug)]
pub struct SourceEvalContext<'a> {
    pub span_counts: &'a BTreeMap<String, i64>,
    pub note_counts: &'a BTreeMap<String, i64>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum QVal {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<QVal>),
    Map(BTreeMap<String, QVal>),
}

impl QVal {
    pub fn from_json(v: &Value) -> Self {
        match v {
            Value::Null => Self::Null,
            Value::Bool(b) => Self::Bool(*b),
            Value::Number(n) => {
                if let Some(i) = n.as_i64() {
                    Self::Int(i)
                } else if let Some(f) = n.as_f64() {
                    if f.is_finite() {
                        Self::Float(f)
                    } else {
                        Self::Null
                    }
                } else {
                    Self::Null
                }
            }
            Value::String(s) => Self::Str(s.clone()),
            Value::Array(arr) => Self::List(arr.iter().map(Self::from_json).collect()),
            Value::Object(map) => Self::Map(
                map.iter()
                    .map(|(k, val)| (k.clone(), Self::from_json(val)))
                    .collect(),
            ),
        }
    }

    pub fn is_truthy(&self) -> bool {
        match self {
            Self::Null => false,
            Self::Bool(b) => *b,
            Self::Int(i) => *i != 0,
            Self::Float(f) => *f != 0.0 && f.is_finite(),
            Self::Str(s) => !s.is_empty(),
            Self::List(l) => !l.is_empty(),
            Self::Map(m) => !m.is_empty(),
        }
    }

    fn as_number(&self) -> Option<f64> {
        match self {
            Self::Int(i) => Some(*i as f64),
            Self::Float(f) if f.is_finite() => Some(*f),
            _ => None,
        }
    }

    fn safe_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Null, Self::Null) => true,
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Int(a), Self::Int(b)) => a == b,
            (a, b) if a.as_number().is_some() && b.as_number().is_some() => {
                a.as_number().unwrap() == b.as_number().unwrap()
            }
            (Self::Str(a), Self::Str(b)) => a == b,
            (Self::List(a), Self::List(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.safe_eq(y))
            }
            (Self::Map(a), Self::Map(b)) => {
                a.len() == b.len()
                    && a.iter()
                        .all(|(k, v)| b.get(k).is_some_and(|ov| v.safe_eq(ov)))
            }
            _ => false,
        }
    }

    fn safe_in(&self, rhs: &Self) -> bool {
        match rhs {
            Self::Null => false,
            Self::Str(hay) => match self {
                Self::Str(needle) => hay.to_lowercase().contains(&needle.to_lowercase()),
                _ => false,
            },
            Self::Map(map) => match self {
                Self::Str(k) => map.contains_key(k),
                _ => false,
            },
            Self::List(items) => match self {
                Self::Str(lhs_s) => {
                    let lhs_lc = lhs_s.to_lowercase();
                    items.iter().any(|elem| match elem {
                        Self::Str(es) => es.to_lowercase() == lhs_lc,
                        _ => false,
                    })
                }
                _ => items.iter().any(|elem| self.safe_eq(elem)),
            },
            _ => false,
        }
    }

    fn safe_cmp(&self, other: &Self) -> Option<Ordering> {
        if matches!(self, Self::Null | Self::Bool(_))
            || matches!(other, Self::Null | Self::Bool(_))
        {
            return None;
        }
        if let (Self::Int(a), Self::Int(b)) = (self, other) {
            return Some(a.cmp(b));
        }
        if let (Some(a), Some(b)) = (self.as_number(), other.as_number()) {
            return a.partial_cmp(&b);
        }
        if let (Self::Str(a), Self::Str(b)) = (self, other) {
            return Some(a.cmp(b));
        }
        None
    }
}

pub fn resolve_source_field(
    src: &SourceRecord,
    name: &str,
    explicit_fields_ns: bool,
    ctx: &SourceEvalContext<'_>,
) -> QVal {
    if explicit_fields_ns {
        return src
            .fields
            .get(name)
            .map(QVal::from_json)
            .unwrap_or(QVal::Null);
    }
    if name == "fields" {
        return QVal::Map(
            src.fields
                .iter()
                .map(|(k, v)| (k.clone(), QVal::from_json(v)))
                .collect(),
        );
    }
    match name {
        "source_id" | "id" => QVal::Str(src.id.clone()),
        "title" => QVal::Str(src.title.clone()),
        "authors" => QVal::Str(src.authors.clone()),
        "year" => src.year.map(QVal::Int).unwrap_or(QVal::Null),
        "venue" => QVal::Str(src.venue.clone()),
        "doi" => QVal::Str(src.doi.clone()),
        "url" => QVal::Str(src.url.clone()),
        "citations" => src.citations.map(QVal::Int).unwrap_or(QVal::Null),
        "verification_status" => QVal::Str(src.verification_status.clone()),
        "access_tier" => QVal::Str(src.access_tier.clone()),
        "pinned" => QVal::Bool(src.pinned),
        "tags" => QVal::List(src.tags.iter().cloned().map(QVal::Str).collect()),
        "findings" => QVal::Str(src.findings.clone()),
        "notes" => QVal::Str(src.notes.clone()),
        "has_abstract" => QVal::Bool(src.has_abstract()),
        "has_fulltext" => QVal::Bool(src.has_fulltext()),
        "span_count" => QVal::Int(*ctx.span_counts.get(&src.id).unwrap_or(&0)),
        "note_count" => QVal::Int(*ctx.note_counts.get(&src.id).unwrap_or(&0)),
        "reader_count" => {
            let count = src
                .reader_log
                .iter()
                .filter(|r| {
                    r.status == "completed" && !r.summary.trim_start().starts_with("RLM task failed:")
                })
                .count() as i64;
            QVal::Int(count)
        }
        "scanned" => QVal::Bool(
            src.fields
                .keys()
                .any(|k| !RETRIEVAL_ONLY_FIELD_KEYS.contains(&k.as_str())),
        ),
        other => src
            .fields
            .get(other)
            .map(QVal::from_json)
            .unwrap_or(QVal::Null),
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Token {
    Ident(String),
    Int(i64),
    Float(f64),
    Str(String),
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Comma,
    Dot,
    Plus,
    Minus,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
    Not,
    In,
    Is,
}

fn tokenize(input: &str) -> Result<Vec<Token>, String> {
    let mut tokens = Vec::new();
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        match ch {
            '(' => {
                tokens.push(Token::LParen);
                i += 1;
            }
            ')' => {
                tokens.push(Token::RParen);
                i += 1;
            }
            '[' => {
                tokens.push(Token::LBracket);
                i += 1;
            }
            ']' => {
                tokens.push(Token::RBracket);
                i += 1;
            }
            '{' => {
                tokens.push(Token::LBrace);
                i += 1;
            }
            '}' => {
                tokens.push(Token::RBrace);
                i += 1;
            }
            ',' => {
                tokens.push(Token::Comma);
                i += 1;
            }
            '.' => {
                tokens.push(Token::Dot);
                i += 1;
            }
            '+' => {
                tokens.push(Token::Plus);
                i += 1;
            }
            '-' => {
                tokens.push(Token::Minus);
                i += 1;
            }
            '=' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    tokens.push(Token::Eq);
                    i += 2;
                } else {
                    return Err(String::from("unexpected '=' in where expression (use '==')"));
                }
            }
            '!' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    tokens.push(Token::Ne);
                    i += 2;
                } else {
                    return Err(String::from(
                        "unexpected '!' in where expression (use '!=' or 'not')",
                    ));
                }
            }
            '<' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    tokens.push(Token::Le);
                    i += 2;
                } else {
                    tokens.push(Token::Lt);
                    i += 1;
                }
            }
            '>' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    tokens.push(Token::Ge);
                    i += 2;
                } else {
                    tokens.push(Token::Gt);
                    i += 1;
                }
            }
            '\'' | '"' => {
                let quote = ch;
                i += 1;
                let mut s = String::new();
                let mut closed = false;
                while i < chars.len() {
                    let c = chars[i];
                    if c == '\\' {
                        i += 1;
                        if i >= chars.len() {
                            return Err(String::from("unterminated string escape"));
                        }
                        match chars[i] {
                            'n' => s.push('\n'),
                            'r' => s.push('\r'),
                            't' => s.push('\t'),
                            '\\' => s.push('\\'),
                            '\'' => s.push('\''),
                            '"' => s.push('"'),
                            other => {
                                s.push('\\');
                                s.push(other);
                            }
                        }
                        i += 1;
                    } else if c == quote {
                        closed = true;
                        i += 1;
                        break;
                    } else {
                        s.push(c);
                        i += 1;
                    }
                }
                if !closed {
                    return Err(String::from("unterminated string literal"));
                }
                tokens.push(Token::Str(s));
            }
            c if c.is_ascii_digit() => {
                let start = i;
                let mut is_float = false;
                while i < chars.len() && chars[i].is_ascii_digit() {
                    i += 1;
                }
                if i < chars.len() && chars[i] == '.' {
                    is_float = true;
                    i += 1;
                    while i < chars.len() && chars[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                if i < chars.len() && (chars[i] == 'e' || chars[i] == 'E') {
                    is_float = true;
                    i += 1;
                    if i < chars.len() && (chars[i] == '+' || chars[i] == '-') {
                        i += 1;
                    }
                    let exp_start = i;
                    while i < chars.len() && chars[i].is_ascii_digit() {
                        i += 1;
                    }
                    if i == exp_start {
                        return Err(String::from("invalid exponent in numeric literal"));
                    }
                }
                let raw: String = chars[start..i].iter().collect();
                if is_float {
                    let f: f64 = raw
                        .parse()
                        .map_err(|_| format!("invalid float literal '{raw}'"))?;
                    if !f.is_finite() {
                        return Err(format!("non-finite float literal '{raw}'"));
                    }
                    tokens.push(Token::Float(f));
                } else {
                    let v: i64 = raw
                        .parse()
                        .map_err(|_| format!("invalid integer literal '{raw}'"))?;
                    tokens.push(Token::Int(v));
                }
            }
            c if c.is_alphabetic() || c == '_' => {
                let start = i;
                while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                let ident: String = chars[start..i].iter().collect();
                match ident.as_str() {
                    "and" => tokens.push(Token::And),
                    "or" => tokens.push(Token::Or),
                    "not" => tokens.push(Token::Not),
                    "in" => tokens.push(Token::In),
                    "is" => tokens.push(Token::Is),
                    _ => tokens.push(Token::Ident(ident)),
                }
            }
            other => {
                return Err(format!("unexpected character '{other}' in where expression"));
            }
        }
    }
    Ok(tokens)
}

#[derive(Clone, Debug, PartialEq)]
enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    In,
    NotIn,
    Is,
    IsNot,
}

#[derive(Clone, Debug)]
enum Expr {
    Literal(QVal),
    Field { name: String, explicit_ns: bool },
    List(Vec<QVal>),
    Not(Box<Expr>),
    And(Vec<Expr>),
    Or(Vec<Expr>),
    Compare { left: Box<Expr>, rest: Vec<(CmpOp, Expr)> },
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    nodes: usize,
}

impl Parser {
    fn bump_node(&mut self) -> Result<(), String> {
        self.nodes += 1;
        if self.nodes > MAX_WHERE_NODES {
            return Err(format!(
                "where expression exceeds maximum complexity ({MAX_WHERE_NODES} nodes)"
            ));
        }
        Ok(())
    }

    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn next(&mut self) -> Option<Token> {
        let tok = self.tokens.get(self.pos).cloned();
        if tok.is_some() {
            self.pos += 1;
        }
        tok
    }

    fn parse_or(&mut self) -> Result<Expr, String> {
        let mut items = vec![self.parse_and()?];
        while matches!(self.peek(), Some(Token::Or)) {
            self.next();
            self.bump_node()?;
            items.push(self.parse_and()?);
        }
        if items.len() == 1 {
            Ok(items.pop().unwrap())
        } else {
            Ok(Expr::Or(items))
        }
    }

    fn parse_and(&mut self) -> Result<Expr, String> {
        let mut items = vec![self.parse_not()?];
        while matches!(self.peek(), Some(Token::And)) {
            self.next();
            self.bump_node()?;
            items.push(self.parse_not()?);
        }
        if items.len() == 1 {
            Ok(items.pop().unwrap())
        } else {
            Ok(Expr::And(items))
        }
    }

    fn parse_not(&mut self) -> Result<Expr, String> {
        if matches!(self.peek(), Some(Token::Not)) {
            self.next();
            self.bump_node()?;
            return Ok(Expr::Not(Box::new(self.parse_not()?)));
        }
        self.parse_compare()
    }

    fn parse_cmp_op(&mut self) -> Result<Option<CmpOp>, String> {
        match self.peek() {
            Some(Token::Eq) => {
                self.next();
                Ok(Some(CmpOp::Eq))
            }
            Some(Token::Ne) => {
                self.next();
                Ok(Some(CmpOp::Ne))
            }
            Some(Token::Lt) => {
                self.next();
                Ok(Some(CmpOp::Lt))
            }
            Some(Token::Le) => {
                self.next();
                Ok(Some(CmpOp::Le))
            }
            Some(Token::Gt) => {
                self.next();
                Ok(Some(CmpOp::Gt))
            }
            Some(Token::Ge) => {
                self.next();
                Ok(Some(CmpOp::Ge))
            }
            Some(Token::In) => {
                self.next();
                Ok(Some(CmpOp::In))
            }
            Some(Token::Not) => {
                if matches!(self.tokens.get(self.pos + 1), Some(Token::In)) {
                    self.next();
                    self.next();
                    Ok(Some(CmpOp::NotIn))
                } else {
                    Ok(None)
                }
            }
            Some(Token::Is) => {
                self.next();
                if matches!(self.peek(), Some(Token::Not)) {
                    self.next();
                    Ok(Some(CmpOp::IsNot))
                } else {
                    Ok(Some(CmpOp::Is))
                }
            }
            _ => Ok(None),
        }
    }

    fn parse_compare(&mut self) -> Result<Expr, String> {
        let left = self.parse_atom()?;
        let mut rest = Vec::new();
        while let Some(op) = self.parse_cmp_op()? {
            self.bump_node()?;
            let right = self.parse_atom()?;
            if matches!(op, CmpOp::Is | CmpOp::IsNot) {
                match &right {
                    Expr::Literal(QVal::Null | QVal::Bool(_)) => {}
                    _ => {
                        return Err(String::from(
                            "'is' / 'is not' comparator must be None/null or True/False",
                        ));
                    }
                }
            }
            rest.push((op, right));
        }
        if rest.is_empty() {
            Ok(left)
        } else {
            Ok(Expr::Compare {
                left: Box::new(left),
                rest,
            })
        }
    }

    fn parse_literal_elem(&mut self) -> Result<QVal, String> {
        self.bump_node()?;
        match self.next() {
            Some(Token::Int(v)) => Ok(QVal::Int(v)),
            Some(Token::Float(v)) => Ok(QVal::Float(v)),
            Some(Token::Str(s)) => Ok(QVal::Str(s)),
            Some(Token::Plus) => match self.next() {
                Some(Token::Int(v)) => Ok(QVal::Int(v)),
                Some(Token::Float(v)) => Ok(QVal::Float(v)),
                _ => Err(String::from("unary '+' only permitted on numeric literals")),
            },
            Some(Token::Minus) => match self.next() {
                Some(Token::Int(v)) => Ok(QVal::Int(v.saturating_neg())),
                Some(Token::Float(v)) => Ok(QVal::Float(-v)),
                _ => Err(String::from("unary '-' only permitted on numeric literals")),
            },
            Some(Token::Ident(name)) => match name.as_str() {
                "true" | "True" => Ok(QVal::Bool(true)),
                "false" | "False" => Ok(QVal::Bool(false)),
                "null" | "None" => Ok(QVal::Null),
                other => Err(format!(
                    "container elements must be literals, not identifier '{other}'"
                )),
            },
            _ => Err(String::from("expected literal element inside collection")),
        }
    }

    fn parse_collection(&mut self, close: Token) -> Result<Expr, String> {
        let mut items = Vec::new();
        while self.peek().is_some() && self.peek() != Some(&close) {
            items.push(self.parse_literal_elem()?);
            if matches!(self.peek(), Some(Token::Comma)) {
                self.next();
            } else {
                break;
            }
        }
        if self.next() != Some(close) {
            return Err(String::from("unclosed collection literal in where expression"));
        }
        Ok(Expr::List(items))
    }

    fn parse_atom(&mut self) -> Result<Expr, String> {
        self.bump_node()?;
        match self.next() {
            Some(Token::LParen) => {
                // Distinguish parenthesized expression vs tuple literal
                if matches!(self.peek(), Some(Token::RParen)) {
                    self.next();
                    return Ok(Expr::List(Vec::new()));
                }
                let saved_pos = self.pos;
                let saved_nodes = self.nodes;
                let first = self.parse_or()?;
                if matches!(self.peek(), Some(Token::Comma)) {
                    // Re-parse as tuple of literals
                    self.pos = saved_pos;
                    self.nodes = saved_nodes;
                    return self.parse_collection(Token::RParen);
                }
                if !matches!(self.next(), Some(Token::RParen)) {
                    return Err(String::from("unclosed '(' in where expression"));
                }
                Ok(first)
            }
            Some(Token::LBracket) => self.parse_collection(Token::RBracket),
            Some(Token::LBrace) => self.parse_collection(Token::RBrace),
            Some(Token::Int(v)) => Ok(Expr::Literal(QVal::Int(v))),
            Some(Token::Float(v)) => Ok(Expr::Literal(QVal::Float(v))),
            Some(Token::Str(s)) => Ok(Expr::Literal(QVal::Str(s))),
            Some(Token::Plus) => match self.next() {
                Some(Token::Int(v)) => Ok(Expr::Literal(QVal::Int(v))),
                Some(Token::Float(v)) => Ok(Expr::Literal(QVal::Float(v))),
                _ => Err(String::from("unary '+' only permitted on numeric literals")),
            },
            Some(Token::Minus) => match self.next() {
                Some(Token::Int(v)) => Ok(Expr::Literal(QVal::Int(v.saturating_neg()))),
                Some(Token::Float(v)) => Ok(Expr::Literal(QVal::Float(-v))),
                _ => Err(String::from("unary '-' only permitted on numeric literals")),
            },
            Some(Token::Ident(name)) => {
                if name.starts_with('_') {
                    return Err(format!("identifier '{name}' must not start with '_'"));
                }
                match name.as_str() {
                    "true" | "True" => Ok(Expr::Literal(QVal::Bool(true))),
                    "false" | "False" => Ok(Expr::Literal(QVal::Bool(false))),
                    "null" | "None" => Ok(Expr::Literal(QVal::Null)),
                    _ => {
                        if matches!(self.peek(), Some(Token::Dot)) {
                            if name != "fields" {
                                return Err(format!(
                                    "attribute access only supported on 'fields.<attr>', not '{name}'"
                                ));
                            }
                            self.next();
                            let attr = match self.next() {
                                Some(Token::Ident(a)) => a,
                                Some(Token::And) => String::from("and"),
                                Some(Token::Or) => String::from("or"),
                                Some(Token::Not) => String::from("not"),
                                Some(Token::In) => String::from("in"),
                                Some(Token::Is) => String::from("is"),
                                _ => {
                                    return Err(String::from(
                                        "expected attribute name after 'fields.'",
                                    ));
                                }
                            };
                            if attr.starts_with('_') {
                                return Err(format!(
                                    "field attribute '{attr}' must not start with '_'"
                                ));
                            }
                            if matches!(self.peek(), Some(Token::Dot)) {
                                return Err(String::from("nested attribute access is not supported"));
                            }
                            Ok(Expr::Field {
                                name: attr,
                                explicit_ns: true,
                            })
                        } else {
                            Ok(Expr::Field {
                                name,
                                explicit_ns: false,
                            })
                        }
                    }
                }
            }
            other => Err(format!(
                "unexpected token {other:?} in where expression"
            )),
        }
    }
}

#[derive(Clone, Debug)]
pub struct CompiledWhere {
    expr: Expr,
}

impl CompiledWhere {
    pub fn compile(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(String::from("where expression must not be empty"));
        }
        if trimmed.len() > MAX_WHERE_LEN {
            return Err(format!(
                "where expression exceeds maximum length ({MAX_WHERE_LEN} chars)"
            ));
        }
        let tokens = tokenize(trimmed)?;
        if tokens.is_empty() {
            return Err(String::from("where expression must not be empty"));
        }
        let mut parser = Parser {
            tokens,
            pos: 0,
            nodes: 0,
        };
        let expr = parser.parse_or()?;
        if parser.pos < parser.tokens.len() {
            return Err(format!(
                "unexpected trailing token {:?} in where expression",
                parser.tokens[parser.pos]
            ));
        }
        Ok(Self { expr })
    }

    pub fn matches(&self, src: &SourceRecord, ctx: &SourceEvalContext<'_>) -> bool {
        eval_expr(&self.expr, src, ctx).is_truthy()
    }
}

fn eval_expr(expr: &Expr, src: &SourceRecord, ctx: &SourceEvalContext<'_>) -> QVal {
    match expr {
        Expr::Literal(v) => v.clone(),
        Expr::Field { name, explicit_ns } => resolve_source_field(src, name, *explicit_ns, ctx),
        Expr::List(items) => QVal::List(items.clone()),
        Expr::Not(inner) => QVal::Bool(!eval_expr(inner, src, ctx).is_truthy()),
        Expr::And(items) => {
            let mut last = QVal::Bool(true);
            for item in items {
                last = eval_expr(item, src, ctx);
                if !last.is_truthy() {
                    return last;
                }
            }
            last
        }
        Expr::Or(items) => {
            let mut last = QVal::Bool(false);
            for item in items {
                last = eval_expr(item, src, ctx);
                if last.is_truthy() {
                    return last;
                }
            }
            last
        }
        Expr::Compare { left, rest } => {
            let mut lhs = eval_expr(left, src, ctx);
            for (op, rhs_expr) in rest {
                let rhs = eval_expr(rhs_expr, src, ctx);
                let ok = match op {
                    CmpOp::Eq => lhs.safe_eq(&rhs),
                    CmpOp::Ne => !lhs.safe_eq(&rhs),
                    CmpOp::Lt => lhs.safe_cmp(&rhs) == Some(Ordering::Less),
                    CmpOp::Le => matches!(lhs.safe_cmp(&rhs), Some(Ordering::Less | Ordering::Equal)),
                    CmpOp::Gt => lhs.safe_cmp(&rhs) == Some(Ordering::Greater),
                    CmpOp::Ge => {
                        matches!(lhs.safe_cmp(&rhs), Some(Ordering::Greater | Ordering::Equal))
                    }
                    CmpOp::In => lhs.safe_in(&rhs),
                    CmpOp::NotIn => !lhs.safe_in(&rhs),
                    CmpOp::Is => match (&lhs, &rhs) {
                        (QVal::Null, QVal::Null) => true,
                        (QVal::Bool(a), QVal::Bool(b)) => a == b,
                        _ => false,
                    },
                    CmpOp::IsNot => !match (&lhs, &rhs) {
                        (QVal::Null, QVal::Null) => true,
                        (QVal::Bool(a), QVal::Bool(b)) => a == b,
                        _ => false,
                    },
                };
                if !ok {
                    return QVal::Bool(false);
                }
                lhs = rhs;
            }
            QVal::Bool(true)
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FieldKind {
    Number,
    Boolean,
    String,
}

pub fn parse_field_spec(raw: &str) -> Result<(String, bool), String> {
    let s = raw.trim();
    if s.is_empty() || s.starts_with('_') {
        return Err(format!("invalid field specifier '{raw}'"));
    }
    if let Some(sub) = s.strip_prefix("fields.") {
        if sub.is_empty() || sub.starts_with('_') || sub.contains('.') {
            return Err(format!("invalid field specifier '{raw}'"));
        }
        Ok((sub.to_string(), true))
    } else if s.contains('.') {
        Err(format!("invalid field specifier '{raw}'"))
    } else {
        Ok((s.to_string(), false))
    }
}

pub fn infer_field_kind(
    records: &[&SourceRecord],
    field: &str,
    explicit_ns: bool,
    ctx: &SourceEvalContext<'_>,
) -> FieldKind {
    if !explicit_ns {
        match field {
            "year" | "citations" | "span_count" | "reader_count" | "note_count" => {
                return FieldKind::Number;
            }
            "pinned" | "has_abstract" | "has_fulltext" | "scanned" => {
                return FieldKind::Boolean;
            }
            "title"
            | "authors"
            | "venue"
            | "verification_status"
            | "access_tier"
            | "source_id"
            | "id" => return FieldKind::String,
            _ => {}
        }
    }
    let mut saw_num = false;
    let mut saw_bool = false;
    let mut saw_other = false;
    for r in records {
        match resolve_source_field(r, field, explicit_ns, ctx) {
            QVal::Null => {}
            QVal::Str(s) if s.trim().is_empty() => {}
            QVal::Int(_) | QVal::Float(_) => saw_num = true,
            QVal::Bool(_) => saw_bool = true,
            _ => saw_other = true,
        }
    }
    if saw_num && !saw_bool && !saw_other {
        FieldKind::Number
    } else if saw_bool && !saw_num && !saw_other {
        FieldKind::Boolean
    } else {
        FieldKind::String
    }
}

pub fn sort_source_records<'a>(
    records: Vec<&'a SourceRecord>,
    sort_by: &str,
    ctx: &SourceEvalContext<'_>,
) -> Result<(Vec<&'a SourceRecord>, String), String> {
    let trimmed = sort_by.trim();
    if trimmed.is_empty() {
        return Err(String::from("sort_by must not be empty"));
    }
    let (explicit_dir, raw_field) = if let Some(rest) = trimmed.strip_prefix('+') {
        (Some(false), rest)
    } else if let Some(rest) = trimmed.strip_prefix('-') {
        (Some(true), rest)
    } else {
        (None, trimmed)
    };
    let (field, explicit_ns) = parse_field_spec(raw_field)?;
    let kind = infer_field_kind(&records, &field, explicit_ns, ctx);
    let desc = explicit_dir.unwrap_or(matches!(kind, FieldKind::Number | FieldKind::Boolean));
    let dir_char = if desc { '-' } else { '+' };
    let normalized = if explicit_ns {
        format!("{dir_char}fields.{field}")
    } else {
        format!("{dir_char}{field}")
    };

    let mut out = records;
    out.sort_by(|a, b| {
        let ord = compare_primary(a, b, &field, explicit_ns, kind, desc, ctx);
        if ord != Ordering::Equal {
            return ord;
        }
        // Tie-breaker 1: citations descending (missing last)
        let ca = a.citations.map(|c| (0u8, std::cmp::Reverse(c))).unwrap_or((1, std::cmp::Reverse(0)));
        let cb = b.citations.map(|c| (0u8, std::cmp::Reverse(c))).unwrap_or((1, std::cmp::Reverse(0)));
        let c_ord = ca.cmp(&cb);
        if c_ord != Ordering::Equal {
            return c_ord;
        }
        // Tie-breaker 2: source_id numeric ascending
        source_id_sort_key(&a.id).cmp(&source_id_sort_key(&b.id))
    });
    Ok((out, normalized))
}

fn compare_primary(
    a: &SourceRecord,
    b: &SourceRecord,
    field: &str,
    explicit_ns: bool,
    kind: FieldKind,
    desc: bool,
    ctx: &SourceEvalContext<'_>,
) -> Ordering {
    if !explicit_ns && (field == "id" || field == "source_id") {
        let ord = source_id_sort_key(&a.id).cmp(&source_id_sort_key(&b.id));
        return if desc { ord.reverse() } else { ord };
    }
    let va = resolve_source_field(a, field, explicit_ns, ctx);
    let vb = resolve_source_field(b, field, explicit_ns, ctx);
    match kind {
        FieldKind::Number => {
            let na = va.as_number();
            let nb = vb.as_number();
            match (na, nb) {
                (Some(x), Some(y)) => {
                    let ord = x.partial_cmp(&y).unwrap_or(Ordering::Equal);
                    if desc { ord.reverse() } else { ord }
                }
                (Some(_), None) => Ordering::Less,
                (None, Some(_)) => Ordering::Greater,
                (None, None) => Ordering::Equal,
            }
        }
        FieldKind::Boolean => {
            let ba = match va {
                QVal::Bool(v) => Some(if v { 1u8 } else { 0u8 }),
                _ => None,
            };
            let bb = match vb {
                QVal::Bool(v) => Some(if v { 1u8 } else { 0u8 }),
                _ => None,
            };
            match (ba, bb) {
                (Some(x), Some(y)) => {
                    let ord = x.cmp(&y);
                    if desc { ord.reverse() } else { ord }
                }
                (Some(_), None) => Ordering::Less,
                (None, Some(_)) => Ordering::Greater,
                (None, None) => Ordering::Equal,
            }
        }
        FieldKind::String => {
            let sa = qval_sort_str(&va);
            let sb = qval_sort_str(&vb);
            match (sa, sb) {
                (Some(x), Some(y)) => {
                    let ord = x.cmp(&y);
                    if desc { ord.reverse() } else { ord }
                }
                (Some(_), None) => Ordering::Less,
                (None, Some(_)) => Ordering::Greater,
                (None, None) => Ordering::Equal,
            }
        }
    }
}

fn qval_sort_str(v: &QVal) -> Option<String> {
    match v {
        QVal::Null | QVal::List(_) | QVal::Map(_) => None,
        QVal::Str(s) => {
            let t = s.trim();
            if t.is_empty() {
                None
            } else {
                Some(t.to_lowercase())
            }
        }
        QVal::Bool(b) => Some(if *b { "true" } else { "false" }.to_string()),
        QVal::Int(i) => Some(i.to_string()),
        QVal::Float(f) if f.is_finite() => Some(f.to_string()),
        QVal::Float(_) => None,
    }
}

#[derive(Clone, Debug)]
pub struct GroupBucket<'a> {
    pub label: String,
    pub is_unset: bool,
    pub numeric_key: Option<f64>,
    pub items: Vec<&'a SourceRecord>,
}

pub fn group_source_records<'a>(
    records: &[&'a SourceRecord],
    group_by: &str,
    ctx: &SourceEvalContext<'_>,
) -> Result<(Vec<GroupBucket<'a>>, String), String> {
    let (field, explicit_ns) = parse_field_spec(group_by)?;
    let kind = infer_field_kind(records, &field, explicit_ns, ctx);
    let mut map: BTreeMap<String, GroupBucket<'a>> = BTreeMap::new();

    for &rec in records {
        let val = resolve_source_field(rec, &field, explicit_ns, ctx);
        let (key, label, is_unset, num_key) = bucket_key(&val);
        let entry = map.entry(key).or_insert_with(|| GroupBucket {
            label,
            is_unset,
            numeric_key: num_key,
            items: Vec::new(),
        });
        entry.items.push(rec);
    }

    let mut buckets: Vec<GroupBucket<'a>> = map.into_values().collect();
    if kind == FieldKind::Number {
        buckets.sort_by(|a, b| match (a.numeric_key, b.numeric_key) {
            (Some(x), Some(y)) => y.partial_cmp(&x).unwrap_or(Ordering::Equal),
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (None, None) => a.label.to_lowercase().cmp(&b.label.to_lowercase()),
        });
    } else {
        buckets.sort_by(|a, b| {
            a.is_unset
                .cmp(&b.is_unset)
                .then_with(|| b.items.len().cmp(&a.items.len()))
                .then_with(|| a.label.to_lowercase().cmp(&b.label.to_lowercase()))
        });
    }

    let norm = if explicit_ns {
        format!("fields.{field}")
    } else {
        field
    };
    Ok((buckets, norm))
}

fn bucket_key(v: &QVal) -> (String, String, bool, Option<f64>) {
    match v {
        QVal::Null => (
            String::from("__unset__"),
            String::from("(unset)"),
            true,
            None,
        ),
        QVal::Str(s) if s.trim().is_empty() => (
            String::from("__unset__"),
            String::from("(unset)"),
            true,
            None,
        ),
        QVal::Float(f) if !f.is_finite() => (
            String::from("__unset__"),
            String::from("(unset)"),
            true,
            None,
        ),
        QVal::Bool(b) => {
            let s = if *b { "true" } else { "false" }.to_string();
            (format!("b:{s}"), s, false, None)
        }
        QVal::Int(i) => (format!("n:{i}"), i.to_string(), false, Some(*i as f64)),
        QVal::Float(f) => {
            let s = if f.fract() == 0.0 && f.abs() < 1e15 {
                format!("{}", *f as i64)
            } else {
                format!("{f}")
            };
            (format!("n:{s}"), s, false, Some(*f))
        }
        QVal::Str(s) => {
            let trimmed = s.trim();
            let lbl = sanitize_md_inline(trimmed, 100);
            (format!("s:{trimmed}"), lbl, false, None)
        }
        QVal::List(_) | QVal::Map(_) => {
            let raw = format!("{v:?}");
            let lbl = sanitize_md_inline(&raw, 100);
            (format!("c:{raw}"), lbl, false, None)
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BreakdownHistogram {
    pub field_label: String,
    pub counts: Vec<(String, usize)>,
}

pub fn compute_sources_breakdown(
    records: &[&SourceRecord],
    group_by: Option<&str>,
    ctx: &SourceEvalContext<'_>,
) -> Vec<BreakdownHistogram> {
    if records.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut seen_labels = BTreeSet::new();

    if let Some(gb) = group_by.map(str::trim).filter(|s| !s.is_empty())
        && let Ok((buckets, norm)) = group_source_records(records, gb, ctx)
    {
        seen_labels.insert(norm.clone());
        out.push(BreakdownHistogram {
            field_label: norm,
            counts: buckets.into_iter().map(|b| (b.label, b.items.len())).collect(),
        });
    }

    let mut field_keys = BTreeSet::new();
    for r in records {
        for k in r.fields.keys() {
            field_keys.insert(k.clone());
        }
    }

    for key in field_keys {
        if out.len() >= 5 {
            break;
        }
        let spec = format!("fields.{key}");
        let display = if BUILTIN_SOURCE_FIELDS.contains(&key.as_str()) {
            spec.clone()
        } else {
            key.clone()
        };
        if seen_labels.contains(&display) || seen_labels.contains(&spec) {
            continue;
        }
        let mut has_complex = false;
        let mut has_long_str = false;
        let mut all_non_unset_strings = true;
        let mut non_unset_distinct = BTreeSet::new();
        for r in records {
            match r.fields.get(&key) {
                None | Some(Value::Null) => {}
                Some(Value::Array(_)) | Some(Value::Object(_)) => {
                    has_complex = true;
                    break;
                }
                Some(Value::String(s)) => {
                    let t = s.trim();
                    if !t.is_empty() {
                        if t.chars().count() > 48 {
                            has_long_str = true;
                            break;
                        }
                        non_unset_distinct.insert(t.to_string());
                    }
                }
                Some(v) => {
                    all_non_unset_strings = false;
                    non_unset_distinct.insert(v.to_string());
                }
            }
        }
        if has_complex || has_long_str || non_unset_distinct.is_empty() {
            continue;
        }
        if non_unset_distinct.len() > 12 {
            continue;
        }
        if all_non_unset_strings && non_unset_distinct.len() >= (records.len() / 2).max(5) {
            continue;
        }
        if let Ok((buckets, _)) = group_source_records(records, &spec, ctx) {
            seen_labels.insert(display.clone());
            out.push(BreakdownHistogram {
                field_label: display,
                counts: buckets.into_iter().map(|b| (b.label, b.items.len())).collect(),
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_src(id: &str, year: Option<i64>, tags: &[&str]) -> SourceRecord {
        SourceRecord {
            id: id.into(),
            title: format!("Title {id}"),
            year,
            citations: Some(10),
            tags: tags.iter().map(|s| s.to_string()).collect(),
            verification_status: "verified".into(),
            access_tier: "full_text".into(),
            fulltext_sha256: "abc".into(),
            ..SourceRecord::default()
        }
    }

    #[test]
    fn where_parser_evaluates_chained_comparisons_and_fields() {
        let mut s = mk_src("src_01", Some(2024), &["Scaling", "LLM"]);
        s.fields.insert("score".into(), serde_json::json!(4.5));
        s.fields.insert("relevant".into(), serde_json::json!(true));
        let spans = BTreeMap::from([(String::from("src_01"), 3)]);
        let notes = BTreeMap::new();
        let ctx = SourceEvalContext {
            span_counts: &spans,
            note_counts: &notes,
        };

        assert!(
            CompiledWhere::compile("2020 <= year <= 2025 and 'llm' in tags and fields.score > 4")
                .unwrap()
                .matches(&s, &ctx)
        );
        assert!(
            CompiledWhere::compile("span_count >= 3 and relevant is true and missing_key is None")
                .unwrap()
                .matches(&s, &ctx)
        );
        assert!(
            !CompiledWhere::compile("year < 2020 or 'missing' in tags")
                .unwrap()
                .matches(&s, &ctx)
        );
        assert!(CompiledWhere::compile("year is 2024").is_err());
        assert!(CompiledWhere::compile("_private == 1").is_err());
    }
}
