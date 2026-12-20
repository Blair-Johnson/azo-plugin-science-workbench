#![forbid(unsafe_code)]

//! Exact binary wire codec matching `azo-subagents/src/codec.rs` (Schema V3).
//!
//! Used to spawn and communicate with visible `science-verifier` and `science-reader`
//! child sessions over `ms.session.run` / `ms.session.spawn`, and to read inherited
//! `root_session_id` / `parent_session_id` from `ms.current_meta.params["subagent.contract"]`.

use std::collections::BTreeMap;

pub const PARAM_KEY_SUBAGENT_CONTRACT: &str = "subagent.contract";
pub const WIRE_KIND_SUBAGENT_START: &str = "l3.subagent.start";
pub const WIRE_KIND_SUBAGENT_MESSAGE: &str = "l3.subagent.message";

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FinishLifecycleWire {
    Terminate = 0,
    Yield = 1,
    RecordOnly = 2,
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

fn write_str(out: &mut Vec<u8>, s: &str) {
    let len = s.len() as u32;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn write_opt_str(out: &mut Vec<u8>, s: Option<&str>) {
    match s {
        None => out.push(0),
        Some(v) => {
            out.push(1);
            write_str(out, v);
        }
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| String::from("codec overflow"))?;
        if end > self.buf.len() {
            return Err(String::from("truncated subagent payload"));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn bool(&mut self) -> Result<bool, String> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            b => Err(format!("invalid bool byte {b}")),
        }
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
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes)
            .map(String::from)
            .map_err(|e| format!("invalid UTF-8: {e}"))
    }

    fn opt_str(&mut self) -> Result<Option<String>, String> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.str()?)),
            b => Err(format!("invalid opt_str tag {b}")),
        }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }
}

pub fn encode_child_contract(c: &ChildContractWire) -> Vec<u8> {
    let mut out = Vec::new();
    write_str(&mut out, &c.job_id);
    out.extend_from_slice(&c.contract_seq.to_le_bytes());
    write_str(&mut out, &c.parent_session_id);
    write_str(&mut out, &c.root_session_id);
    out.extend_from_slice(&c.tree_depth.to_le_bytes());
    write_opt_str(&mut out, c.task_name.as_deref());
    out.extend_from_slice(&(c.expected_outputs.len() as u32).to_le_bytes());
    for name in &c.expected_outputs {
        write_str(&mut out, name);
    }
    // input_buffers: empty Vec
    out.extend_from_slice(&0u32.to_le_bytes());
    write_opt_str(&mut out, c.working_directory.as_deref());
    write_opt_str(&mut out, c.model_profile_override.as_deref());
    write_opt_str(&mut out, c.system_prompt_override.as_deref());
    out.push(u8::from(c.is_resume));
    // V2 legacy autonomous bool slot (always 1)
    out.push(1u8);
    // V3 lifecycle byte
    out.push(c.lifecycle as u8);
    out
}

pub fn decode_child_contract(raw: &[u8]) -> Result<ChildContractWire, String> {
    let mut r = Reader { buf: raw, pos: 0 };
    let job_id = r.str()?;
    let contract_seq = r.u64()?;
    let parent_session_id = r.str()?;
    let root_session_id = r.str()?;
    let tree_depth = r.u32()?;
    let task_name = r.opt_str()?;
    let exp_len = r.u32()? as usize;
    let mut expected_outputs = Vec::with_capacity(exp_len.min(32));
    for _ in 0..exp_len {
        expected_outputs.push(r.str()?);
    }
    let inp_len = r.u32()? as usize;
    for _ in 0..inp_len {
        let _ = r.str()?;
        let _ = r.str()?;
        let _ = r.str()?;
    }
    let working_directory = r.opt_str()?;
    let model_profile_override = r.opt_str()?;
    let system_prompt_override = r.opt_str()?;
    let is_resume = r.bool()?;
    if r.remaining() > 0 {
        let _legacy_auto = r.bool()?;
    }
    let lifecycle = if r.remaining() > 0 {
        match r.u8()? {
            0 => FinishLifecycleWire::Terminate,
            1 => FinishLifecycleWire::Yield,
            2 => FinishLifecycleWire::RecordOnly,
            b => return Err(format!("invalid lifecycle byte {b}")),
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

pub fn encode_start_payload(contract_seq: u64, expanded_prompt: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + expanded_prompt.len());
    out.extend_from_slice(&contract_seq.to_le_bytes());
    write_str(&mut out, expanded_prompt);
    out
}

pub fn decode_child_result(raw: &[u8]) -> Result<ChildResultWire, String> {
    let mut r = Reader { buf: raw, pos: 0 };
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
        let provider = r.str()?;
        let api = r.str()?;
        let endpoint = r.str()?;
        let model = r.str()?;
        let fresh_input = r.u64()?;
        let cached_input = r.u64()?;
        let cache_creation = r.u64()?;
        let output = r.u64()?;
        let reasoning = r.u64()?;
        let llm_calls = r.u64()?;
        let jobs = r.u64()?;
        usage_entries.push(ChildUsageWire {
            provider,
            api,
            endpoint,
            model,
            fresh_input,
            cached_input,
            cache_creation,
            output,
            reasoning,
            llm_calls,
            jobs,
        });
    }
    let is_yield = if r.remaining() > 0 {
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
