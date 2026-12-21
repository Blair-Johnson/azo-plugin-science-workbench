use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::model::SourceRecord;
use crate::normalize::sanitize_md_inline;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct NormalizedScanSchema {
    pub json_schema: Value,
    pub field_order: Vec<String>,
    pub field_types: BTreeMap<String, String>,
    pub enum_values: BTreeMap<String, Vec<String>>,
}

/// Normalizes either shorthand `{field: "boolean"|"string"|"integer"|"number"|["a","b"]|{type,...}}`
/// or a full JSON Schema `{type: "object", properties: {...}}` into a canonical JSON Schema object.
pub fn normalize_scan_schema(raw: &Value) -> Result<NormalizedScanSchema, String> {
    let Some(obj) = raw.as_object() else {
        return Err(String::from("schema must be a JSON object"));
    };
    let props_source = if obj.get("type").and_then(Value::as_str) == Some("object")
        && obj.get("properties").and_then(Value::as_object).is_some()
    {
        obj.get("properties").and_then(Value::as_object).unwrap()
    } else {
        obj
    };
    if props_source.is_empty() {
        return Err(String::from("schema must define at least one field"));
    }

    let mut properties = Map::new();
    let mut required = Vec::new();
    let mut field_order = Vec::new();
    let mut field_types = BTreeMap::new();
    let mut enum_values = BTreeMap::new();

    for (raw_key, spec) in props_source {
        let key = raw_key.trim();
        if key.is_empty() || key.starts_with('_') {
            return Err(format!(
                "invalid schema field name '{raw_key}': must be non-empty and not start with '_'"
            ));
        }
        let prop_schema = match spec {
            Value::String(s) => {
                let kind = s.trim().to_ascii_lowercase();
                let canonical = match kind.as_str() {
                    "bool" | "boolean" => "boolean",
                    "str" | "string" => "string",
                    "int" | "integer" => "integer",
                    "float" | "number" => "number",
                    "list" | "array" | "string[]" => {
                        field_order.push(key.to_string());
                        field_types.insert(key.to_string(), String::from("array"));
                        required.push(Value::String(key.to_string()));
                        properties.insert(
                            key.to_string(),
                            json!({ "type": "array", "items": { "type": "string" } }),
                        );
                        continue;
                    }
                    other => {
                        return Err(format!(
                            "unsupported shorthand type '{other}' for schema field '{key}'"
                        ));
                    }
                };
                field_types.insert(key.to_string(), canonical.to_string());
                json!({ "type": canonical })
            }
            Value::Array(arr) => {
                let mut vals = Vec::new();
                for item in arr {
                    let Some(s) = item.as_str() else {
                        return Err(format!(
                            "enum shorthand for field '{key}' must contain only strings"
                        ));
                    };
                    vals.push(s.to_string());
                }
                if vals.is_empty() {
                    return Err(format!("enum shorthand for field '{key}' must not be empty"));
                }
                field_types.insert(key.to_string(), String::from("string"));
                enum_values.insert(key.to_string(), vals.clone());
                json!({ "type": "string", "enum": vals })
            }
            Value::Object(m) => {
                let ty = m
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or("string")
                    .to_ascii_lowercase();
                if let Some(arr) = m.get("enum").and_then(Value::as_array) {
                    let vals: Vec<String> = arr
                        .iter()
                        .filter_map(Value::as_str)
                        .map(String::from)
                        .collect();
                    if !vals.is_empty() {
                        enum_values.insert(key.to_string(), vals);
                    }
                }
                field_types.insert(key.to_string(), ty);
                Value::Object(m.clone())
            }
            _ => {
                return Err(format!(
                    "invalid schema specification for field '{key}'"
                ));
            }
        };
        field_order.push(key.to_string());
        required.push(Value::String(key.to_string()));
        properties.insert(key.to_string(), prop_schema);
    }

    let json_schema = json!({
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": false,
    });
    Ok(NormalizedScanSchema {
        json_schema,
        field_order,
        field_types,
        enum_values,
    })
}

/// Converts a JSON Schema recursively into strict provider-compatible JSON Schema
/// (`additionalProperties: false`, every property key in `required`).
pub fn make_strict_json_schema(schema: &Value) -> Value {
    match schema {
        Value::Object(map) => {
            let mut out = Map::new();
            for (k, v) in map {
                if k == "properties" {
                    if let Value::Object(pm) = v {
                        let mut new_pm = Map::new();
                        for (pk, pv) in pm {
                            new_pm.insert(pk.clone(), make_strict_json_schema(pv));
                        }
                        out.insert(k.clone(), Value::Object(new_pm));
                    } else {
                        out.insert(k.clone(), v.clone());
                    }
                } else if k == "items" {
                    out.insert(k.clone(), make_strict_json_schema(v));
                } else if matches!(k.as_str(), "anyOf" | "oneOf" | "allOf") {
                    if let Value::Array(arr) = v {
                        out.insert(
                            k.clone(),
                            Value::Array(arr.iter().map(make_strict_json_schema).collect()),
                        );
                    } else {
                        out.insert(k.clone(), v.clone());
                    }
                } else {
                    out.insert(k.clone(), v.clone());
                }
            }
            let is_obj = out.get("type").and_then(Value::as_str) == Some("object")
                || out.contains_key("properties");
            if is_obj {
                out.insert(String::from("additionalProperties"), Value::Bool(false));
                if let Some(Value::Object(pm)) = out.get("properties") {
                    let req: Vec<Value> = pm.keys().cloned().map(Value::String).collect();
                    out.insert(String::from("required"), Value::Array(req));
                }
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(make_strict_json_schema).collect()),
        other => other.clone(),
    }
}

pub fn extract_json_object_from_text(raw: &str) -> Result<Value, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(String::from("empty LLM response"));
    }
    if let Ok(v) = serde_json::from_str::<Value>(trimmed)
        && v.is_object()
    {
        return Ok(v);
    }
    // Strip markdown code fences if present
    if let Some(start) = trimmed.find("```") {
        let after = &trimmed[start + 3..];
        let body = if let Some(nl) = after.find('\n') {
            &after[nl + 1..]
        } else {
            after
        };
        if let Some(end) = body.rfind("```") {
            let candidate = body[..end].trim();
            if let Ok(v) = serde_json::from_str::<Value>(candidate)
                && v.is_object()
            {
                return Ok(v);
            }
        }
    }
    // Fallback to outermost {...}
    if let (Some(l), Some(r)) = (trimmed.find('{'), trimmed.rfind('}'))
        && r > l
        && let Ok(v) = serde_json::from_str::<Value>(&trimmed[l..=r])
        && v.is_object()
    {
        return Ok(v);
    }
    Err(String::from("response did not contain a valid JSON object"))
}

/// Validates and coerces an LLM scan response synchronously (runs inside WASM with zero IPC!).
pub fn validate_scan_output(
    raw_text: &str,
    schema: &NormalizedScanSchema,
) -> Result<BTreeMap<String, Value>, String> {
    let val = extract_json_object_from_text(raw_text)?;
    let Some(map) = val.as_object() else {
        return Err(String::from("scan output must be a JSON object"));
    };

    let mut out = BTreeMap::new();
    for field in &schema.field_order {
        let Some(v) = map.get(field) else {
            return Err(format!("missing required field '{field}'"));
        };
        let expected_ty = schema
            .field_types
            .get(field)
            .map(String::as_str)
            .unwrap_or("string");
        let checked = validate_field_value(field, v, expected_ty, schema.enum_values.get(field))?;
        out.insert(field.clone(), checked);
    }
    Ok(out)
}

fn validate_field_value(
    field: &str,
    v: &Value,
    expected_ty: &str,
    enum_vals: Option<&Vec<String>>,
) -> Result<Value, String> {
    if v.is_null() {
        return Ok(Value::Null);
    }
    match expected_ty {
        "boolean" => match v {
            Value::Bool(b) => Ok(Value::Bool(*b)),
            _ => Err(format!("field '{field}' must be boolean")),
        },
        "integer" => match v {
            Value::Number(n) if n.is_i64() => Ok(v.clone()),
            Value::Number(n) => {
                let f = n.as_f64().unwrap_or(f64::NAN);
                if f.is_finite() && f.fract() == 0.0 {
                    Ok(json!(f as i64))
                } else {
                    Err(format!("field '{field}' must be integer"))
                }
            }
            _ => Err(format!("field '{field}' must be integer")),
        },
        "number" => match v {
            Value::Number(n) if n.as_f64().is_some_and(f64::is_finite) => Ok(v.clone()),
            _ => Err(format!("field '{field}' must be a finite number")),
        },
        "array" => match v {
            Value::Array(_) => Ok(v.clone()),
            _ => Err(format!("field '{field}' must be an array")),
        },
        "object" => match v {
            Value::Object(_) => Ok(v.clone()),
            _ => Err(format!("field '{field}' must be an object")),
        },
        _ => match v {
            Value::String(s) => {
                if let Some(allowed) = enum_vals
                    && !allowed.is_empty()
                    && !allowed.iter().any(|a| a == s)
                {
                    if let Some(matched) = allowed.iter().find(|a| a.eq_ignore_ascii_case(s)) {
                        return Ok(Value::String(matched.clone()));
                    }
                    return Err(format!(
                        "field '{field}' value '{s}' is not one of {:?}",
                        allowed
                    ));
                }
                Ok(Value::String(s.clone()))
            }
            _ => Err(format!("field '{field}' must be string")),
        },
    }
}

pub fn build_scan_item_prompt(
    src: &SourceRecord,
    prompt: &str,
    schema: &NormalizedScanSchema,
) -> String {
    let mut out = String::new();
    out.push_str("Evaluate the following research paper against the task instructions and return ONLY a JSON object matching the schema.\n\n");
    out.push_str(&format!("Task:\n{}\n\n", prompt.trim()));
    out.push_str(&format!(
        "Output JSON Schema:\n{}\n\n",
        serde_json::to_string_pretty(&schema.json_schema).unwrap_or_default()
    ));
    out.push_str(&format!("Paper ID: {}\n", src.id));
    out.push_str(&format!("Title: {}\n", src.title));
    if !src.authors.trim().is_empty() {
        out.push_str(&format!("Authors: {}\n", src.authors));
    }
    if let Some(y) = src.year {
        out.push_str(&format!("Year: {y}\n"));
    }
    if !src.venue.trim().is_empty() {
        out.push_str(&format!("Venue: {}\n", src.venue));
    }
    if let Some(c) = src.citations {
        out.push_str(&format!("Citations: {c}\n"));
    }
    if !src.tags.is_empty() {
        out.push_str(&format!("Tags: {}\n", src.tags.join(", ")));
    }
    out.push_str("\nAbstract:\n");
    if src.abstract_text.trim().is_empty() {
        out.push_str("(No abstract available.)\n");
    } else {
        out.push_str(src.abstract_text.trim());
        out.push('\n');
    }
    out
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScanItemResultRow {
    pub source_id: String,
    pub title: String,
    pub ok: bool,
    #[serde(default)]
    pub data: BTreeMap<String, Value>,
    #[serde(default)]
    pub error: String,
}

/// Unified truthiness check for `filter_field` across report formatting, field saving, and tagging.
pub fn is_truthy_json_value(v: Option<&Value>) -> bool {
    match v {
        Some(Value::Bool(b)) => *b,
        Some(Value::Null) | None => false,
        Some(Value::String(s)) => !s.trim().is_empty(),
        Some(Value::Number(n)) => n.as_f64().is_some_and(|x| x != 0.0),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(m)) => !m.is_empty(),
    }
}

pub fn format_scan_results_markdown(
    plan_id: &str,
    prompt: &str,
    field_order: &[String],
    results: &[ScanItemResultRow],
    filter_field: Option<&str>,
    tag_matches: Option<&str>,
    saved_fields_count: usize,
    tagged_count: usize,
) -> String {
    let total = results.len();
    let ok_rows: Vec<&ScanItemResultRow> = results.iter().filter(|r| r.ok).collect();
    let err_rows: Vec<&ScanItemResultRow> = results.iter().filter(|r| !r.ok).collect();

    let mut md = String::new();
    md.push_str(&format!("# Abstract Scan Results (`{plan_id}`)\n\n"));
    md.push_str(&format!(
        "- **Scanned:** {}/{} succeeded ({} failed)\n",
        ok_rows.len(),
        total,
        err_rows.len()
    ));
    md.push_str(&format!("- **Prompt:** {}\n", sanitize_md_inline(prompt, 240)));
    if saved_fields_count > 0 {
        md.push_str(&format!(
            "- **Persisted fields:** updated {saved_fields_count} source(s)\n"
        ));
    }
    if let Some(tm) = tag_matches.filter(|s| !s.trim().is_empty()) {
        md.push_str(&format!(
            "- **Tagged matches (`{tm}`):** {tagged_count} source(s)\n"
        ));
    }

    // Value breakdown per field
    let mut breakdown_lines = Vec::new();
    for field in field_order {
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut too_many = false;
        for row in &ok_rows {
            let val_s = match row.data.get(field) {
                None | Some(Value::Null) => String::from("(null)"),
                Some(Value::Bool(b)) => b.to_string(),
                Some(Value::Number(n)) => n.to_string(),
                Some(Value::String(s)) => sanitize_md_inline(s, 48),
                Some(other) => sanitize_md_inline(&other.to_string(), 48),
            };
            *counts.entry(val_s).or_insert(0) += 1;
            if counts.len() > 16 {
                too_many = true;
                break;
            }
        }
        if !too_many && !counts.is_empty() {
            let mut pairs: Vec<(String, usize)> = counts.into_iter().collect();
            pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let summary = pairs
                .into_iter()
                .map(|(k, c)| format!("{k}: {c}"))
                .collect::<Vec<_>>()
                .join(", ");
            breakdown_lines.push(format!("  - `{field}`: {summary}"));
        }
    }
    if !breakdown_lines.is_empty() {
        md.push_str("- **Breakdown:**\n");
        for l in breakdown_lines {
            md.push_str(&l);
            md.push('\n');
        }
    }

    // Filter rows if filter_field is set
    let shown: Vec<&ScanItemResultRow> =
        if let Some(ff) = filter_field.filter(|s| !s.trim().is_empty()) {
            ok_rows
                .iter()
                .copied()
                .filter(|r| is_truthy_json_value(r.data.get(ff)))
                .collect()
        } else {
            ok_rows.clone()
        };

    md.push('\n');
    if !shown.is_empty() {
        let mut header = vec![String::from("Source"), String::from("Title")];
        let mut seen_cols = BTreeSet::new();
        for f in field_order {
            if seen_cols.insert(f.clone()) {
                header.push(f.clone());
            }
        }
        md.push_str("| ");
        md.push_str(&header.join(" | "));
        md.push_str(" |\n| ");
        md.push_str(&header.iter().map(|_| "---").collect::<Vec<_>>().join(" | "));
        md.push_str(" |\n");

        for row in &shown {
            let mut cells = vec![
                format!("[{}]", row.source_id),
                sanitize_md_inline(&row.title, 72).replace('|', "\\|"),
            ];
            for f in field_order {
                let cell = match row.data.get(f) {
                    None | Some(Value::Null) => String::from("—"),
                    Some(Value::Bool(b)) => b.to_string(),
                    Some(Value::Number(n)) => n.to_string(),
                    Some(Value::String(s)) => sanitize_md_inline(s, 80).replace('|', "\\|"),
                    Some(other) => sanitize_md_inline(&other.to_string(), 80).replace('|', "\\|"),
                };
                cells.push(cell);
            }
            md.push_str("| ");
            md.push_str(&cells.join(" | "));
            md.push_str(" |\n");
        }
    } else {
        md.push_str("_No matching rows._\n");
    }

    if !err_rows.is_empty() {
        md.push_str("\n## Failed Items\n");
        for row in err_rows {
            md.push_str(&format!(
                "- `[{}]` {}: {}\n",
                row.source_id,
                sanitize_md_inline(&row.title, 60),
                sanitize_md_inline(&row.error, 160)
            ));
        }
    }
    md
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shorthand_schema_and_sync_validation() {
        let raw = json!({
            "relevant": "boolean",
            "category": ["methods", "theory", "other"],
            "confidence": "integer",
            "reason": "string"
        });
        let norm = normalize_scan_schema(&raw).unwrap();
        let strict = make_strict_json_schema(&norm.json_schema);
        assert_eq!(strict["additionalProperties"], json!(false));

        let resp = "```json\n{\"relevant\": true, \"category\": \"Methods\", \"confidence\": 4, \"reason\": \"Directly studies scaling\"}\n```";
        let validated = validate_scan_output(resp, &norm).unwrap();
        assert_eq!(validated["relevant"], json!(true));
        assert_eq!(validated["category"], json!("methods"));
        assert_eq!(validated["confidence"], json!(4));
    }
}
