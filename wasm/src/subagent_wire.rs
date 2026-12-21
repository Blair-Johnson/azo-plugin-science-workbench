#![forbid(unsafe_code)]

//! Subagent wire helpers built on Track A's `azo_plugin_sdk::subagent` JSON ABI,
//! with backward-compatible fallback decoding for legacy V3 binary child results.

use std::collections::BTreeMap;

use azo_plugin_sdk::subagent::{self, ChildContract, ChildResult, FinishLifecycle};

pub const PARAM_KEY_SUBAGENT_CONTRACT: &str = subagent::PARAM_KEY_SUBAGENT_CONTRACT;
pub const WIRE_KIND_SUBAGENT_START: &str = subagent::WIRE_KIND_SUBAGENT_START;
pub const WIRE_KIND_SUBAGENT_MESSAGE: &str = subagent::WIRE_KIND_SUBAGENT_MESSAGE;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FinishLifecycleWire {
    Terminate = 0,
    Yield = 1,
    RecordOnly = 2,
}

impl From<FinishLifecycleWire> for FinishLifecycle {
    fn from(v: FinishLifecycleWire) -> Self {
        match v {
            FinishLifecycleWire::Terminate => Self::Terminate,
            FinishLifecycleWire::Yield => Self::Yield,
            FinishLifecycleWire::RecordOnly => Self::RecordOnly,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChildContractWire {
    pub job_id: String,
    pub contract_seq: u64,
    pub parent_session_id: String,
    pub root_session_id: String,
    pub tree_depth: u32,
    pub task_name: Option<String>,
    pub expected_outputs: Vec<String>,
    pub working_directory: Option<String>,
    pub model_profile_override: Option<String>,
    pub system_prompt_override: Option<String>,
    pub is_resume: bool,
    pub lifecycle: FinishLifecycleWire,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChildUsageWire {
    pub provider: String,
    pub api: String,
    pub endpoint: String,
    pub model: String,
    pub fresh_input: u64,
    pub cached_input: u64,
    pub cache_creation: u64,
    pub output: u64,
    pub reasoning: u64,
    pub llm_calls: u64,
    pub jobs: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChildResultWire {
    pub contract_seq: u64,
    pub ok: bool,
    pub summary: String,
    pub error: Option<String>,
    pub outputs: BTreeMap<String, String>,
    pub usage_entries: Vec<ChildUsageWire>,
    pub is_yield: bool,
}

/// Encodes a child contract using `azo_plugin_sdk::subagent` JSON wire (`prefer_json_result = true`).
pub fn encode_child_contract(c: &ChildContractWire) -> Vec<u8> {
    let sdk_contract = ChildContract {
        job_id: c.job_id.clone(),
        contract_seq: c.contract_seq,
        parent_session_id: c.parent_session_id.clone(),
        root_session_id: c.root_session_id.clone(),
        tree_depth: c.tree_depth,
        task_name: c.task_name.clone(),
        expected_outputs: c.expected_outputs.clone(),
        input_buffers: Vec::new(),
        working_directory: c.working_directory.clone(),
        model_profile_override: c.model_profile_override.clone(),
        system_prompt_override: c.system_prompt_override.clone(),
        is_resume: c.is_resume,
        lifecycle: c.lifecycle.into(),
    };
    sdk_contract.encode_json_bytes()
}

pub fn encode_start_payload(contract_seq: u64, expanded_prompt: &str) -> Vec<u8> {
    subagent::encode_start_payload(contract_seq, expanded_prompt)
}

/// Decodes `ChildContractWire` from either JSON wire (`{...}`) or legacy V3 binary wire.
pub fn decode_child_contract(buf: &[u8]) -> Result<ChildContractWire, String> {
    if buf.first().copied() == Some(b'{') {
        let v = azo_plugin_sdk::parse_json(buf).map_err(|e| format!("invalid contract JSON: {e}"))?;
        let lifecycle = match v
            .get("lifecycle")
            .and_then(azo_plugin_sdk::JsonValue::as_str)
            .unwrap_or("terminate")
        {
            "yield" | "Yield" => FinishLifecycleWire::Yield,
            "record_only" | "RecordOnly" => FinishLifecycleWire::RecordOnly,
            _ => FinishLifecycleWire::Terminate,
        };
        return Ok(ChildContractWire {
            job_id: v
                .get("job_id")
                .and_then(azo_plugin_sdk::JsonValue::as_str)
                .unwrap_or("")
                .to_string(),
            contract_seq: v
                .get("contract_seq")
                .and_then(azo_plugin_sdk::JsonValue::as_u64)
                .unwrap_or(1),
            parent_session_id: v
                .get("parent_session_id")
                .and_then(azo_plugin_sdk::JsonValue::as_str)
                .unwrap_or("")
                .to_string(),
            root_session_id: v
                .get("root_session_id")
                .and_then(azo_plugin_sdk::JsonValue::as_str)
                .unwrap_or("")
                .to_string(),
            tree_depth: v
                .get("tree_depth")
                .and_then(azo_plugin_sdk::JsonValue::as_u64)
                .unwrap_or(0) as u32,
            task_name: v
                .get("task_name")
                .and_then(azo_plugin_sdk::JsonValue::as_str)
                .map(String::from),
            expected_outputs: v
                .get("expected_outputs")
                .and_then(azo_plugin_sdk::JsonValue::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(azo_plugin_sdk::JsonValue::as_str)
                        .map(String::from)
                        .collect()
                })
                .unwrap_or_default(),
            working_directory: v
                .get("working_directory")
                .and_then(azo_plugin_sdk::JsonValue::as_str)
                .map(String::from),
            model_profile_override: v
                .get("model_profile_override")
                .and_then(azo_plugin_sdk::JsonValue::as_str)
                .map(String::from),
            system_prompt_override: v
                .get("system_prompt_override")
                .and_then(azo_plugin_sdk::JsonValue::as_str)
                .map(String::from),
            is_resume: v
                .get("is_resume")
                .and_then(azo_plugin_sdk::JsonValue::as_bool)
                .unwrap_or(false),
            lifecycle,
        });
    }
    decode_child_contract_binary(buf)
}

/// Decodes `ChildResultWire` from JSON wire (`azo_plugin_sdk::subagent::ChildResult`) first,
/// falling back to legacy V3 binary wire if restored from an older child session.
pub fn decode_child_result(buf: &[u8]) -> Result<ChildResultWire, String> {
    if buf.first().copied() == Some(b'{') {
        let cr = ChildResult::from_json_bytes(buf)?;
        let mut usage_entries = Vec::new();
        if let Ok(raw) = azo_plugin_sdk::parse_json(buf)
            && let Some(arr) = raw
                .get("usage_entries")
                .and_then(azo_plugin_sdk::JsonValue::as_array)
        {
            for e in arr {
                let target = e.get("target");
                let usage = e.get("usage");
                let get_str = |obj: Option<&azo_plugin_sdk::JsonValue>, k: &str| {
                    obj.and_then(|o| o.get(k))
                        .and_then(azo_plugin_sdk::JsonValue::as_str)
                        .unwrap_or("")
                        .to_string()
                };
                let get_u64 = |obj: Option<&azo_plugin_sdk::JsonValue>, k: &str| {
                    obj.and_then(|o| o.get(k))
                        .and_then(azo_plugin_sdk::JsonValue::as_u64)
                        .unwrap_or(0)
                };
                usage_entries.push(ChildUsageWire {
                    provider: get_str(target, "provider"),
                    api: get_str(target, "api"),
                    endpoint: get_str(target, "endpoint"),
                    model: get_str(target, "model"),
                    fresh_input: get_u64(usage, "fresh_input"),
                    cached_input: get_u64(usage, "cached_input"),
                    cache_creation: get_u64(usage, "cache_creation"),
                    output: get_u64(usage, "output"),
                    reasoning: get_u64(usage, "reasoning"),
                    llm_calls: get_u64(Some(e), "llm_calls"),
                    jobs: get_u64(Some(e), "jobs"),
                });
            }
        }
        return Ok(ChildResultWire {
            contract_seq: cr.contract_seq,
            ok: cr.ok,
            summary: cr.summary,
            error: cr.error,
            outputs: cr.outputs,
            usage_entries,
            is_yield: cr.is_yield,
        });
    }
    decode_child_result_binary(buf)
}

struct BinReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or("overflow")?;
        if end > self.buf.len() {
            return Err(String::from("truncated binary subagent payload"));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn bool(&mut self) -> Result<bool, String> {
        Ok(self.u8()? != 0)
    }
    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
    fn str(&mut self) -> Result<String, String> {
        let len = self.u32()? as usize;
        let b = self.take(len)?;
        String::from_utf8(b.to_vec()).map_err(|e| format!("invalid utf8: {e}"))
    }
    fn opt_str(&mut self) -> Result<Option<String>, String> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.str()?)),
            b => Err(format!("invalid option tag {b}")),
        }
    }
}

fn decode_child_contract_binary(buf: &[u8]) -> Result<ChildContractWire, String> {
    let mut r = BinReader { buf, pos: 0 };
    let job_id = r.str()?;
    let contract_seq = r.u64()?;
    let parent_session_id = r.str()?;
    let root_session_id = r.str()?;
    let tree_depth = r.u32()?;
    let task_name = r.opt_str()?;
    let exp_len = r.u32()? as usize;
    let mut expected_outputs = Vec::with_capacity(exp_len.min(64));
    for _ in 0..exp_len {
        expected_outputs.push(r.str()?);
    }
    let ib_len = r.u32()? as usize;
    for _ in 0..ib_len {
        let _ = r.str()?;
        let _ = r.str()?;
        let _ = r.str()?;
    }
    let working_directory = r.opt_str()?;
    let model_profile_override = r.opt_str()?;
    let system_prompt_override = r.opt_str()?;
    let is_resume = r.bool()?;
    if r.pos < r.buf.len() {
        let _legacy_autonomous = r.bool()?;
    }
    let lifecycle = if r.pos < r.buf.len() {
        match r.u8()? {
            1 => FinishLifecycleWire::Yield,
            2 => FinishLifecycleWire::RecordOnly,
            _ => FinishLifecycleWire::Terminate,
        }
    } else {
        FinishLifecycleWire::Terminate
    };
    Ok(ChildContractWire {
        job_id,
        contract_seq,
        parent_session_id,
        root_session_id,
        tree_depth,
        task_name,
        expected_outputs,
        working_directory,
        model_profile_override,
        system_prompt_override,
        is_resume,
        lifecycle,
    })
}

fn decode_child_result_binary(buf: &[u8]) -> Result<ChildResultWire, String> {
    let mut r = BinReader { buf, pos: 0 };
    let contract_seq = r.u64()?;
    let ok = r.bool()?;
    let summary = r.str()?;
    let error = r.opt_str()?;
    let out_len = r.u32()? as usize;
    let mut outputs = BTreeMap::new();
    for _ in 0..out_len {
        let k = r.str()?;
        let v = r.str()?;
        outputs.insert(k, v);
    }
    let u_len = r.u32()? as usize;
    let mut usage_entries = Vec::with_capacity(u_len.min(32));
    for _ in 0..u_len {
        usage_entries.push(ChildUsageWire {
            provider: r.str()?,
            api: r.str()?,
            endpoint: r.str()?,
            model: r.str()?,
            fresh_input: r.u64()?,
            cached_input: r.u64()?,
            cache_creation: r.u64()?,
            output: r.u64()?,
            reasoning: r.u64()?,
            llm_calls: r.u64()?,
            jobs: r.u64()?,
        });
    }
    let is_yield = if r.pos < r.buf.len() {
        r.bool()?
    } else {
        false
    };
    Ok(ChildResultWire {
        contract_seq,
        ok,
        summary,
        error,
        outputs,
        usage_entries,
        is_yield,
    })
}
