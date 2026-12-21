#![forbid(unsafe_code)]

//! Native `/config` settings provider & persistence for all 11 `science_workbench.*` settings.

use std::collections::BTreeMap;

use azo_plugin_sdk::{
    JsonValue, emit_json, json_i64, json_obj, json_str, query_json, submit_json,
};

use crate::state::{
    EFFECT_SCIENCE_STORE, ScienceConfig, WorkbenchRuntime, WorkbenchState,
};

pub const GROUP_SCIENCE: &str = "Science Workbench";

pub const KEY_PROFILE_VERIFIER: &str = "science_workbench.profiles.verifier";
pub const KEY_PROFILE_READER: &str = "science_workbench.profiles.reader";
pub const KEY_PROFILE_INTERACTIVE_READER: &str = "science_workbench.profiles.interactive_reader";
pub const KEY_PROFILE_SCANNER: &str = "science_workbench.profiles.scanner";
pub const KEY_CONTACT_EMAIL: &str = "science_workbench.databases.contact_email";
pub const KEY_PDF_TEXT_CMD: &str = "science_workbench.local_tools.pdf_text_command";
pub const KEY_OCR_CMD: &str = "science_workbench.local_tools.ocr_command";
pub const KEY_MAX_BATCH_QUESTIONS: &str = "science_workbench.limits.max_batch_questions";
pub const KEY_MAX_SPAN_CHARS: &str = "science_workbench.limits.max_span_chars";
pub const KEY_MAX_CONCURRENT_VERIFIERS: &str = "science_workbench.limits.max_concurrent_verifiers";
pub const KEY_MAX_CONCURRENT_SCANNERS: &str = "science_workbench.limits.max_concurrent_scanners";
pub const KEY_TRACK_BINARY_ARTIFACTS: &str = "science_workbench.blobs.track_binary_artifacts";

pub const ALL_SETTING_KEYS: &[&str] = &[
    KEY_PROFILE_VERIFIER,
    KEY_PROFILE_READER,
    KEY_PROFILE_INTERACTIVE_READER,
    KEY_PROFILE_SCANNER,
    KEY_CONTACT_EMAIL,
    KEY_PDF_TEXT_CMD,
    KEY_OCR_CMD,
    KEY_MAX_BATCH_QUESTIONS,
    KEY_MAX_SPAN_CHARS,
    KEY_MAX_CONCURRENT_VERIFIERS,
    KEY_MAX_CONCURRENT_SCANNERS,
    KEY_TRACK_BINARY_ARTIFACTS,
];

fn setting_bool(v: bool) -> JsonValue {
    json_obj([("type", json_str("bool")), ("v", JsonValue::Bool(v))])
}

fn setting_str(v: &str) -> JsonValue {
    json_obj([("type", json_str("str")), ("v", json_str(v))])
}

fn setting_int(v: i64) -> JsonValue {
    json_obj([("type", json_str("int")), ("v", json_i64(v))])
}

fn spec_item(key: &str, description: &str, default: JsonValue) -> JsonValue {
    json_obj([
        ("key", json_str(key)),
        ("description", json_str(description)),
        ("default", default),
        ("allow_global", JsonValue::Bool(true)),
    ])
}

/// Build `l1.config.specs` items for all 11 `science_workbench.*` settings.
pub fn build_config_specs() -> JsonValue {
    let def = ScienceConfig::default();
    JsonValue::Array(vec![
        spec_item(
            KEY_PROFILE_VERIFIER,
            "Profile or model used by science-verifier workers for independent citation checks.",
            setting_str(&def.profile_verifier),
        ),
        spec_item(
            KEY_PROFILE_READER,
            "Profile or model used by ask_source full-text science-reader workers.",
            setting_str(&def.profile_reader),
        ),
        spec_item(
            KEY_PROFILE_INTERACTIVE_READER,
            "Profile or model used when launching an interactive paper reader via [a] in the workbench.",
            setting_str(&def.profile_interactive_reader),
        ),
        spec_item(
            KEY_PROFILE_SCANNER,
            "Cheap/fast profile or model used exclusively by scan_abstracts (never overridable by the agent).",
            setting_str(&def.profile_scanner),
        ),
        spec_item(
            KEY_CONTACT_EMAIL,
            "Optional email sent in User-Agent for Crossref and OpenAlex polite pools.",
            setting_str(&def.contact_email),
        ),
        spec_item(
            KEY_PDF_TEXT_CMD,
            "Fast text-layer PDF extractor command suggested to science/verifier agents (e.g. pdftotext -layout).",
            setting_str(&def.pdf_text_command),
        ),
        spec_item(
            KEY_OCR_CMD,
            "Local PDF-to-Markdown OCR tool suggested for scanned/math-heavy PDFs (e.g. marker_single).",
            setting_str(&def.ocr_command),
        ),
        spec_item(
            KEY_MAX_BATCH_QUESTIONS,
            "Maximum number of questions batched into a single ask_source reader call.",
            setting_int(def.max_batch_questions),
        ),
        spec_item(
            KEY_MAX_SPAN_CHARS,
            "Maximum characters captured by a single regex-anchored span citation.",
            setting_int(def.max_span_chars),
        ),
        spec_item(
            KEY_MAX_CONCURRENT_VERIFIERS,
            "Maximum concurrent science-verifier workers per root science session tree (0 = unlimited).",
            setting_int(def.max_concurrent_verifiers),
        ),
        spec_item(
            KEY_MAX_CONCURRENT_SCANNERS,
            "Maximum concurrent single-abstract LLM calls executed in parallel by scan_abstracts.",
            setting_int(def.max_concurrent_scanners),
        ),
        spec_item(
            KEY_TRACK_BINARY_ARTIFACTS,
            "Enable content-addressed tracking of binary PDF/figure artifacts in the BlobStore alongside plain-text extracts.",
            setting_bool(def.blobs_track_binary_artifacts),
        ),
    ])
}

/// Validate a `l1.config.validate` request `{key, value, scope}` for `science_workbench.*`.
pub fn validate_setting_req(req: &JsonValue) -> Vec<String> {
    let key = req.get("key").and_then(JsonValue::as_str).unwrap_or("");
    if !ALL_SETTING_KEYS.contains(&key) {
        return Vec::new();
    }
    let val = req.get("value");
    if matches!(val, None | Some(JsonValue::Null)) {
        return Vec::new();
    }
    let Some(obj) = val.and_then(JsonValue::as_object) else {
        return vec![format!("{key} has invalid tagged SettingValue")];
    };
    let ty = obj.get("type").and_then(JsonValue::as_str).unwrap_or("");
    if ty == "null" {
        return Vec::new();
    }
    match key {
        KEY_PROFILE_VERIFIER
        | KEY_PROFILE_READER
        | KEY_PROFILE_INTERACTIVE_READER
        | KEY_PROFILE_SCANNER
        | KEY_CONTACT_EMAIL
        | KEY_PDF_TEXT_CMD
        | KEY_OCR_CMD => {
            if ty != "str" || obj.get("v").and_then(JsonValue::as_str).is_none() {
                return vec![format!("{key} must be a string")];
            }
            if key == KEY_CONTACT_EMAIL {
                let s = obj
                    .get("v")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .trim();
                if !s.is_empty() && (!s.contains('@') || s.chars().any(char::is_whitespace)) {
                    return vec![format!("{key} must be empty or a valid email address")];
                }
            }
            Vec::new()
        }
        KEY_MAX_BATCH_QUESTIONS => validate_int_range(key, ty, obj.get("v"), 1, 64),
        KEY_MAX_SPAN_CHARS => validate_int_range(key, ty, obj.get("v"), 256, 100_000),
        KEY_MAX_CONCURRENT_VERIFIERS => validate_int_range(key, ty, obj.get("v"), 0, 64),
        KEY_MAX_CONCURRENT_SCANNERS => validate_int_range(key, ty, obj.get("v"), 1, 64),
        KEY_TRACK_BINARY_ARTIFACTS => {
            if ty != "bool" || obj.get("v").and_then(JsonValue::as_bool).is_none() {
                vec![format!("{key} must be a boolean")]
            } else {
                Vec::new()
            }
        }
        _ => Vec::new(),
    }
}

fn validate_int_range(
    key: &str,
    ty: &str,
    v: Option<&JsonValue>,
    min: i64,
    max: i64,
) -> Vec<String> {
    if ty != "int" {
        return vec![format!("{key} must be an integer between {min} and {max}")];
    }
    let Some(n) = v.and_then(JsonValue::as_i64) else {
        return vec![format!("{key} must be an integer between {min} and {max}")];
    };
    if n < min || n > max {
        return vec![format!("{key} must be between {min} and {max} (got {n})")];
    }
    Vec::new()
}

pub fn discover_model_profile_choices() -> Vec<String> {
    let mut out = vec![String::new()];
    if let Ok(JsonValue::Array(items)) = query_json("l3.models.list", &JsonValue::Null) {
        for item in items {
            if let Some(arr) = item.as_array()
                && let Some(pid) = arr.first().and_then(JsonValue::as_str)
            {
                let trimmed = pid.trim();
                if !trimmed.is_empty() && !out.iter().any(|x| x == trimmed) {
                    out.push(trimmed.to_string());
                }
            }
        }
    }
    out
}

fn choices_with_current(base: &[String], current: &str) -> Vec<JsonValue> {
    let mut list: Vec<String> = base.to_vec();
    let cur = current.trim();
    if !cur.is_empty() && !list.iter().any(|x| x == cur) {
        list.push(cur.to_string());
    }
    list.into_iter().map(json_str).collect()
}

/// Build `l3.frontend.plugin_settings.ui_meta` items for all 11 settings.
pub fn build_setting_ui_meta(cfg: &ScienceConfig, model_choices: &[String]) -> JsonValue {
    let profile_meta = |key: &str, label: &str, help: &str, cur: &str, order: i64| -> JsonValue {
        json_obj([
            ("wire_key", json_str(key)),
            ("setting_key", json_str(key)),
            ("group", json_str(GROUP_SCIENCE)),
            ("label", json_str(label)),
            ("help", json_str(help)),
            ("kind", json_str("choice")),
            ("writable", JsonValue::Bool(true)),
            ("apply", json_str("live")),
            (
                "choices",
                JsonValue::Array(choices_with_current(model_choices, cur)),
            ),
            ("empty_label", json_str("Same as session model")),
            ("persist_global", JsonValue::Bool(true)),
            ("current_override", json_str(cur)),
            ("default_wire_fallback", json_str("")),
            ("order_hint", json_i64(order)),
        ])
    };

    let text_meta = |key: &str, label: &str, help: &str, cur: &str, def: &str, order: i64| {
        json_obj([
            ("wire_key", json_str(key)),
            ("setting_key", json_str(key)),
            ("group", json_str(GROUP_SCIENCE)),
            ("label", json_str(label)),
            ("help", json_str(help)),
            ("kind", json_str("text")),
            ("writable", JsonValue::Bool(true)),
            ("apply", json_str("live")),
            ("persist_global", JsonValue::Bool(true)),
            ("current_override", json_str(cur)),
            ("default_wire_fallback", json_str(def)),
            ("order_hint", json_i64(order)),
        ])
    };

    let int_meta = |key: &str,
                    label: &str,
                    help: &str,
                    cur: i64,
                    def: i64,
                    min: i64,
                    max: i64,
                    zero_label: Option<&str>,
                    order: i64| {
        let mut m = BTreeMap::new();
        m.insert("wire_key".into(), json_str(key));
        m.insert("setting_key".into(), json_str(key));
        m.insert("group".into(), json_str(GROUP_SCIENCE));
        m.insert("label".into(), json_str(label));
        m.insert("help".into(), json_str(help));
        m.insert("kind".into(), json_str("int"));
        m.insert("writable".into(), JsonValue::Bool(true));
        m.insert("apply".into(), json_str("live"));
        m.insert("min".into(), json_i64(min));
        m.insert("max".into(), json_i64(max));
        if let Some(zl) = zero_label {
            m.insert("zero_label".into(), json_str(zl));
        }
        m.insert("persist_global".into(), JsonValue::Bool(true));
        m.insert("current_override".into(), json_i64(cur));
        m.insert("default_wire_fallback".into(), json_i64(def));
        m.insert("order_hint".into(), json_i64(order));
        JsonValue::Object(m)
    };

    let def = ScienceConfig::default();
    JsonValue::Array(vec![
        profile_meta(
            KEY_PROFILE_VERIFIER,
            "Verifier profile / model",
            "Profile or model used by science-verifier workers for independent citation checks.",
            &cfg.profile_verifier,
            10,
        ),
        profile_meta(
            KEY_PROFILE_READER,
            "Reader profile / model",
            "Profile or model used by ask_source full-text science-reader workers.",
            &cfg.profile_reader,
            20,
        ),
        profile_meta(
            KEY_PROFILE_INTERACTIVE_READER,
            "Interactive reader profile / model",
            "Profile or model used when launching an interactive paper reader via [a] in the workbench.",
            &cfg.profile_interactive_reader,
            30,
        ),
        profile_meta(
            KEY_PROFILE_SCANNER,
            "Abstract scanner profile / model",
            "Cheap/fast profile or model used exclusively by scan_abstracts (never overridable by the agent).",
            &cfg.profile_scanner,
            40,
        ),
        text_meta(
            KEY_CONTACT_EMAIL,
            "Scholarly API polite-pool email",
            "Optional email sent in User-Agent for Crossref and OpenAlex polite pools. OpenAlex API keys are read exclusively from the OPENALEX_API_KEY environment variable.",
            &cfg.contact_email,
            &def.contact_email,
            50,
        ),
        text_meta(
            KEY_PDF_TEXT_CMD,
            "PDF text extractor command",
            "Fast text-layer PDF extractor command suggested to science/verifier agents (e.g. pdftotext -layout).",
            &cfg.pdf_text_command,
            &def.pdf_text_command,
            60,
        ),
        text_meta(
            KEY_OCR_CMD,
            "PDF OCR / Markdown command",
            "Local PDF-to-Markdown OCR tool suggested for scanned/math-heavy PDFs (e.g. marker_single).",
            &cfg.ocr_command,
            &def.ocr_command,
            70,
        ),
        int_meta(
            KEY_MAX_BATCH_QUESTIONS,
            "Max questions per ask_source batch",
            "Maximum number of questions batched into a single ask_source reader call.",
            cfg.max_batch_questions,
            def.max_batch_questions,
            1,
            64,
            None,
            80,
        ),
        int_meta(
            KEY_MAX_SPAN_CHARS,
            "Max span citation chars",
            "Maximum characters captured by a single regex-anchored span citation.",
            cfg.max_span_chars,
            def.max_span_chars,
            256,
            100_000,
            None,
            90,
        ),
        int_meta(
            KEY_MAX_CONCURRENT_VERIFIERS,
            "Max concurrent verifiers",
            "Maximum number of science-verifier workers running concurrently within a single root science session tree (extra submissions queue automatically; 0 = unlimited).",
            cfg.max_concurrent_verifiers,
            def.max_concurrent_verifiers,
            0,
            64,
            Some("Unlimited"),
            100,
        ),
        int_meta(
            KEY_MAX_CONCURRENT_SCANNERS,
            "Max concurrent abstract scanners",
            "Maximum concurrent single-abstract LLM calls executed in parallel by scan_abstracts.",
            cfg.max_concurrent_scanners,
            def.max_concurrent_scanners,
            1,
            64,
            None,
            110,
        ),
        json_obj([
            ("wire_key", json_str(KEY_TRACK_BINARY_ARTIFACTS)),
            ("setting_key", json_str(KEY_TRACK_BINARY_ARTIFACTS)),
            ("group", json_str(GROUP_SCIENCE)),
            ("label", json_str("Track binary PDF / figure blobs")),
            (
                "help",
                json_str("Store and track binary PDFs, figures, and supplements in the pluggable BlobStore alongside plain-text extracts."),
            ),
            ("kind", json_str("bool")),
            ("writable", JsonValue::Bool(true)),
            ("apply", json_str("live")),
            ("persist_global", JsonValue::Bool(true)),
            (
                "current_override",
                JsonValue::Bool(cfg.blobs_track_binary_artifacts),
            ),
            (
                "default_wire_fallback",
                JsonValue::Bool(def.blobs_track_binary_artifacts),
            ),
            ("order_hint", json_i64(120)),
        ]),
    ])
}

pub fn apply_wire_setting_to_config(
    cfg: &mut ScienceConfig,
    wire_key: &str,
    value: &JsonValue,
) -> Result<bool, String> {
    let mut verifiers_cap_changed = false;
    match wire_key {
        KEY_PROFILE_VERIFIER => {
            cfg.profile_verifier = value.as_str().unwrap_or("").trim().to_string();
        }
        KEY_PROFILE_READER => {
            cfg.profile_reader = value.as_str().unwrap_or("").trim().to_string();
        }
        KEY_PROFILE_INTERACTIVE_READER => {
            cfg.profile_interactive_reader = value.as_str().unwrap_or("").trim().to_string();
        }
        KEY_PROFILE_SCANNER => {
            cfg.profile_scanner = value.as_str().unwrap_or("").trim().to_string();
        }
        KEY_CONTACT_EMAIL => {
            let s = value.as_str().unwrap_or("").trim().to_string();
            if !s.is_empty() && (!s.contains('@') || s.chars().any(char::is_whitespace)) {
                return Err(String::from(
                    "contact_email must be empty or a valid email address.",
                ));
            }
            cfg.contact_email = s;
        }
        KEY_PDF_TEXT_CMD => {
            cfg.pdf_text_command = value.as_str().unwrap_or("").trim().to_string();
        }
        KEY_OCR_CMD => {
            cfg.ocr_command = value.as_str().unwrap_or("").trim().to_string();
        }
        KEY_MAX_BATCH_QUESTIONS => {
            let n = parse_int_wire(value)?;
            if !(1..=64).contains(&n) {
                return Err(String::from("max_batch_questions must be between 1 and 64."));
            }
            cfg.max_batch_questions = n;
        }
        KEY_MAX_SPAN_CHARS => {
            let n = parse_int_wire(value)?;
            if !(256..=100_000).contains(&n) {
                return Err(String::from(
                    "max_span_chars must be between 256 and 100000.",
                ));
            }
            cfg.max_span_chars = n;
        }
        KEY_MAX_CONCURRENT_VERIFIERS => {
            let n = parse_int_wire(value)?;
            if !(0..=64).contains(&n) {
                return Err(String::from(
                    "max_concurrent_verifiers must be between 0 and 64.",
                ));
            }
            verifiers_cap_changed = n != cfg.max_concurrent_verifiers;
            cfg.max_concurrent_verifiers = n;
        }
        KEY_MAX_CONCURRENT_SCANNERS => {
            let n = parse_int_wire(value)?;
            if !(1..=64).contains(&n) {
                return Err(String::from(
                    "max_concurrent_scanners must be between 1 and 64.",
                ));
            }
            cfg.max_concurrent_scanners = n;
        }
        KEY_TRACK_BINARY_ARTIFACTS => {
            cfg.blobs_track_binary_artifacts = match value {
                JsonValue::Bool(b) => *b,
                JsonValue::String(s) => matches!(
                    s.trim().to_ascii_lowercase().as_str(),
                    "true" | "1" | "yes" | "on"
                ),
                _ => return Err(String::from("track_binary_artifacts must be a boolean.")),
            };
        }
        _ => return Err(format!("Unknown science_workbench setting '{wire_key}'")),
    }
    Ok(verifiers_cap_changed)
}

fn parse_int_wire(v: &JsonValue) -> Result<i64, String> {
    if let Some(n) = v.as_i64() {
        return Ok(n);
    }
    if let Some(s) = v.as_str()
        && let Ok(n) = s.trim().parse::<i64>()
    {
        return Ok(n);
    }
    Err(String::from("Expected an integer value."))
}

pub fn emit_intercept_done(request_id: &str, ok: bool, error: Option<(&str, &str)>) {
    let mut m = BTreeMap::new();
    m.insert("request_id".into(), json_str(request_id));
    m.insert("ok".into(), JsonValue::Bool(ok));
    if let Some((code, msg)) = error {
        m.insert(
            "error".into(),
            json_obj([("code", json_str(code)), ("message", json_str(msg))]),
        );
    }
    let _ = emit_json("l3.frontend.plugin_settings.intercept_done", &JsonValue::Object(m));
}

/// Handle `l3.frontend.plugin_settings.intercept` for `science_workbench.*`.
/// Returns `true` if claimed.
pub fn handle_setting_write_intercept(payload: &JsonValue) -> bool {
    let wire_key = payload
        .get("wire_key")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    if !ALL_SETTING_KEYS.contains(&wire_key) {
        return false;
    }
    let request_id = payload
        .get("request_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let value = payload.get("value").unwrap_or(&JsonValue::Null);

    let _ = emit_json(
        "l3.frontend.plugin_settings.intercept_claimed",
        &json_str(request_id),
    );

    let mut rt = WorkbenchRuntime::load();
    let prev_cfg = rt.config.clone();
    let mut next_cfg = prev_cfg.clone();
    let cap_changed = match apply_wire_setting_to_config(&mut next_cfg, wire_key, value) {
        Ok(changed) => changed,
        Err(msg) => {
            emit_intercept_done(request_id, false, Some(("invalid_value", &msg)));
            return true;
        }
    };

    rt.config = next_cfg.clone();
    rt.config_loaded = true;

    let req = json_obj([
        ("action", json_str("config_save")),
        ("config", next_cfg.to_json()),
    ]);
    match submit_json(EFFECT_SCIENCE_STORE, &req) {
        Ok(op_id) => {
            rt.in_flight_ops.insert(
                op_id.to_wire(),
                json_obj([
                    ("kind", json_str("save_config")),
                    ("request_id", json_str(request_id)),
                    ("wire_key", json_str(wire_key)),
                    ("prev_config", prev_cfg.to_json()),
                    ("cap_changed", JsonValue::Bool(cap_changed)),
                ]),
            );
            rt.save();
        }
        Err(_) => {
            rt.config = prev_cfg;
            rt.save();
            emit_intercept_done(
                request_id,
                false,
                Some(("driver_unavailable", "Science Workbench corpus driver unavailable.")),
            );
        }
    }
    true
}

/// Handle `science.corpus.config` I/O completion for startup load or setting save.
pub fn handle_config_io(op_id_str: &str, frame: &JsonValue, rt: &mut WorkbenchRuntime) -> bool {
    if frame.get("kind").and_then(JsonValue::as_str) != Some("terminal") {
        return true;
    }
    let Some(meta) = rt.in_flight_ops.remove(op_id_str) else {
        return false;
    };
    let kind = meta.get("kind").and_then(JsonValue::as_str).unwrap_or("");
    let outcome = frame.get("outcome");
    let status = outcome
        .and_then(|o| o.get("status"))
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let res = outcome.and_then(|o| o.get("res"));

    if kind == "load_config" {
        if status == "completed"
            && let Some(r) = res
        {
            if let Some(cfg_v) = r.get("config") {
                rt.config = ScienceConfig::from_json(cfg_v);
            }
            if let Some(p) = r
                .get("config_path")
                .or_else(|| r.get("path"))
                .and_then(JsonValue::as_str)
            {
                rt.config_path = p.to_string();
            }
            if let Some(w) = r.get("warning").and_then(JsonValue::as_str) {
                rt.config_warning = w.to_string();
            }
            if let Some(g) = r.get("local_tools_guidance").and_then(JsonValue::as_str) {
                rt.local_tools_guidance = g.to_string();
            }
            rt.config_loaded = true;
            if !rt.config_warning.is_empty() {
                let _ = emit_json("l3.frontend.set_notice", &json_str(&rt.config_warning));
            }
        } else {
            rt.config_loaded = true;
        }
        rt.save();
        return true;
    }

    if kind == "save_config" {
        let req_id = meta
            .get("request_id")
            .and_then(JsonValue::as_str)
            .unwrap_or("");
        if status == "completed"
            && let Some(r) = res
            && !r.get("is_error").and_then(JsonValue::as_bool).unwrap_or(false)
        {
            if let Some(cfg_v) = r.get("config") {
                rt.config = ScienceConfig::from_json(cfg_v);
            }
            if let Some(p) = r
                .get("config_path")
                .or_else(|| r.get("path"))
                .and_then(JsonValue::as_str)
            {
                rt.config_path = p.to_string();
            }
            if let Some(g) = r.get("local_tools_guidance").and_then(JsonValue::as_str) {
                rt.local_tools_guidance = g.to_string();
            }
            if meta
                .get("cap_changed")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false)
            {
                let st = WorkbenchState::load();
                let root_sid = if !rt.root_session_id.is_empty() {
                    rt.root_session_id.clone()
                } else {
                    st.effective_corpus_key()
                };
                if let Ok(pool_op) = submit_json(
                    EFFECT_SCIENCE_STORE,
                    &json_obj([
                        ("action", json_str("verifier_pool")),
                        ("pool_action", json_str("set_limit")),
                        ("root_session_id", json_str(&root_sid)),
                        ("corpus_key", json_str(st.effective_corpus_key())),
                        ("limit", json_i64(rt.config.max_concurrent_verifiers)),
                    ]),
                ) {
                    rt.in_flight_ops.insert(
                        pool_op.to_wire(),
                        json_obj([("kind", json_str("verifier_pool_set_limit"))]),
                    );
                }
            }
            rt.save();
            emit_intercept_done(req_id, true, None);
        } else {
            if let Some(prev) = meta.get("prev_config") {
                rt.config = ScienceConfig::from_json(prev);
            }
            rt.save();
            let err = outcome
                .and_then(|o| o.get("error"))
                .and_then(JsonValue::as_str)
                .unwrap_or("Failed to persist science_workbench config.");
            emit_intercept_done(req_id, false, Some(("save_failed", err)));
        }
        return true;
    }

    false
}
