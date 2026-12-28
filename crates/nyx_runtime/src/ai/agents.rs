//! Agents, tool registries, providers, workflows, retrieval and data tooling
//! for `nyx_ai`.

#![allow(dead_code)]

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use nyx_agents::agent::{Agent, AgentEvent, AgentLimits, AgentRun};
use nyx_agents::chunk::{self, Chunk, ChunkStrategy};
use nyx_agents::data::{self as adata, Document, DocumentStream};
use nyx_agents::embed::{Embedder, HashingEmbedder};
use nyx_agents::memory::MemoryStore;
use nyx_agents::message::ToolCall;
use nyx_agents::provider::{EchoProvider, MockProvider, OpenAiCompatibleProvider, Provider};
use nyx_agents::retriever::Retriever;
use nyx_agents::schema;
use nyx_agents::tools::{
    CalculatorTool, CallContext, Capability, JsonQueryTool, ListDirTool, ReadFileTool, RetryPolicy,
    SandboxPolicy, ToolPolicy, ToolRegistry, WriteFileTool,
};
use nyx_agents::vector::{Filter, Metric, SearchHit, VectorIndex};
use nyx_agents::workflow::{Checkpoint, StepLog, Workflow, WorkflowResult, WorkflowRunner};
use nyx_agents::AgentError;
use nyx_json::Json;

use super::{
    agerr, as_bool, as_f64, as_usize, dict_of, json_to_value, kwarg, method_value, native_rc,
    new_native, opt_arg, req_arg, value_to_json, value_to_string_list,
};
use crate::interp::Interp;
use crate::value::{NyxError, Value};

// ---------------------------------------------------------------------------
// Small shared helpers
// ---------------------------------------------------------------------------

fn seq_items(v: &Value) -> Option<Vec<Value>> {
    match v {
        Value::List(items) => Some(items.borrow().clone()),
        Value::Tuple(items) => Some(items.as_ref().clone()),
        _ => None,
    }
}

fn json_arg_or_empty(v: Option<&Value>, what: &str) -> Result<Json, NyxError> {
    match v {
        None | Some(Value::None) => Ok(Json::obj()),
        Some(x) => value_to_json(x)
            .map_err(|_| NyxError::type_error(format!("{} must be JSON-serialisable data", what))),
    }
}

fn json_of_str(s: &str) -> Json {
    Json::str(s.to_string())
}

fn arg_at<'a>(args: &'a [Value], i: usize, name: &str) -> Result<&'a Value, NyxError> {
    args.get(i).ok_or_else(|| {
        NyxError::type_error(format!("{}() missing required argument: '{}'", name, name))
    })
}

fn hash_map_json(pairs: Vec<(String, Json)>) -> Json {
    Json::Object(pairs)
}

fn now_ms_strings() -> f64 {
    0.0
}

// ---------------------------------------------------------------------------
// Providers
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub enum ProviderHandle {
    Mock(Arc<MockProvider>),
    Echo(Arc<EchoProvider>),
    OpenAi(Arc<OpenAiCompatibleProvider>),
}

impl ProviderHandle {
    fn into_boxed(&self) -> Box<dyn Provider> {
        match self {
            ProviderHandle::Mock(p) => Box::new(Arc::clone(p)),
            ProviderHandle::Echo(p) => Box::new(Arc::clone(p)),
            ProviderHandle::OpenAi(p) => Box::new(Arc::clone(p)),
        }
    }
    fn kind(&self) -> (&'static str, &'static str) {
        match self {
            ProviderHandle::Mock(_) => ("agents.MockProvider", "MockProvider"),
            ProviderHandle::Echo(_) => ("agents.EchoProvider", "EchoProvider"),
            ProviderHandle::OpenAi(_) => ("agents.OpenAIProvider", "OpenAIProvider"),
        }
    }
    fn describe(&self) -> String {
        match self {
            ProviderHandle::Mock(p) => format!("MockProvider(name='{}')", p.name()),
            ProviderHandle::Echo(p) => format!("EchoProvider(prefix='{}')", p.prefix),
            ProviderHandle::OpenAi(p) => format!("OpenAIProvider(model='{}')", p.model()),
        }
    }
}

pub struct ProviderObj {
    pub handle: ProviderHandle,
}

fn wrap_provider(handle: ProviderHandle) -> Value {
    let (key, name) = handle.kind();
    new_native(key, name, "nyx_ai.agents", Rc::new(ProviderObj { handle }))
}

fn provider_of(v: &Value) -> Option<ProviderHandle> {
    native_rc::<ProviderObj>(v).map(|p| p.handle.clone())
}

fn construct_provider(
    key: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<Value, NyxError> {
    match key {
        "agents.MockProvider" => {
            let name = match args.first() {
                Some(v) if !matches!(v, Value::None) => as_string_arg(v, "name")?,
                _ => "mock".to_string(),
            };
            let mut p = MockProvider::new(name);
            if let Some(v) = kwarg(kwargs, "delta_chars") {
                if !matches!(v, Value::None) {
                    p = p.with_delta_chars(as_usize(v, "delta_chars")?);
                }
            }
            Ok(wrap_provider(ProviderHandle::Mock(Arc::new(p))))
        }
        "agents.EchoProvider" => {
            let mut p = EchoProvider::new();
            if let Some(v) = kwarg(kwargs, "prefix").or_else(|| args.first()) {
                if !matches!(v, Value::None) {
                    p = p.with_prefix(as_string_arg(v, "prefix")?);
                }
            }
            Ok(wrap_provider(ProviderHandle::Echo(Arc::new(p))))
        }
        "agents.OpenAIProvider" | "agents.OpenAICompatibleProvider" => {
            if args.is_empty() && kwargs.is_empty() {
                return Ok(wrap_provider(ProviderHandle::OpenAi(Arc::new(
                    OpenAiCompatibleProvider::from_env(),
                ))));
            }
            let base_url = match opt_arg(args, kwargs, 0, "base_url") {
                Some(v) if !matches!(v, Value::None) => as_string_arg(v, "base_url")?,
                _ => {
                    if let Some(v) = kwarg(kwargs, "from_env") {
                        if as_bool(v, "from_env")? {
                            let mut p = OpenAiCompatibleProvider::from_env();
                            p = apply_openai_kwargs(p, kwargs)?;
                            return Ok(wrap_provider(ProviderHandle::OpenAi(Arc::new(p))));
                        }
                    }
                    return Err(NyxError::type_error(
                        "OpenAIProvider() requires base_url and model (or from_env=True)",
                    ));
                }
            };
            let model = as_string_arg(
                opt_arg(args, kwargs, 1, "model").ok_or_else(|| {
                    NyxError::type_error("OpenAIProvider() missing required argument: 'model'")
                })?,
                "model",
            )?;
            let p = apply_openai_kwargs(OpenAiCompatibleProvider::new(base_url, model), kwargs)?;
            Ok(wrap_provider(ProviderHandle::OpenAi(Arc::new(p))))
        }
        _ => Err(NyxError::type_error(format!(
            "cannot construct provider '{}'",
            key
        ))),
    }
}

fn apply_openai_kwargs(
    mut p: OpenAiCompatibleProvider,
    kwargs: &[(String, Value)],
) -> Result<OpenAiCompatibleProvider, NyxError> {
    if let Some(v) = kwarg(kwargs, "api_key_env") {
        if !matches!(v, Value::None) {
            p = p.with_api_key_env(as_string_arg(v, "api_key_env")?);
        }
    }
    if let Some(v) = kwarg(kwargs, "request_timeout_ms") {
        if !matches!(v, Value::None) {
            p = p.with_request_timeout(Duration::from_millis(
                as_usize(v, "request_timeout_ms")? as u64
            ));
        }
    }
    if let Some(v) = kwarg(kwargs, "header") {
        let items = seq_items(v)
            .ok_or_else(|| NyxError::type_error("header must be a [name, value] pair"))?;
        if items.len() != 2 {
            return Err(NyxError::value_error("header must be a [name, value] pair"));
        }
        p = p.with_header(
            as_string_arg(&items[0], "header")?,
            as_string_arg(&items[1], "header")?,
        );
    }
    if let Some(v) = kwarg(kwargs, "default_temperature") {
        if !matches!(v, Value::None) {
            p.default_temperature = Some(as_f64(v, "default_temperature")?);
        }
    }
    if let Some(v) = kwarg(kwargs, "default_max_tokens") {
        if !matches!(v, Value::None) {
            p.default_max_tokens = Some(as_usize(v, "default_max_tokens")? as u64);
        }
    }
    let mut retry = p.retry_policy().clone();
    let mut retry_changed = false;
    if let Some(v) = kwarg(kwargs, "retry_attempts") {
        if !matches!(v, Value::None) {
            retry.max_attempts = as_usize(v, "retry_attempts")?;
            retry_changed = true;
        }
    }
    if let Some(v) = kwarg(kwargs, "retry_base_backoff_ms") {
        if !matches!(v, Value::None) {
            retry.base_backoff_ms = as_usize(v, "retry_base_backoff_ms")? as u64;
            retry_changed = true;
        }
    }
    if let Some(v) = kwarg(kwargs, "retry_max_backoff_ms") {
        if !matches!(v, Value::None) {
            retry.max_backoff_ms = as_usize(v, "retry_max_backoff_ms")? as u64;
            retry_changed = true;
        }
    }
    if let Some(v) = kwarg(kwargs, "retry_max_retry_after_ms") {
        if !matches!(v, Value::None) {
            retry.max_retry_after_ms = as_usize(v, "retry_max_retry_after_ms")? as u64;
            retry_changed = true;
        }
    }
    if retry_changed {
        p = p.with_retry_policy(retry);
    }
    if let Some(v) = kwarg(kwargs, "rate_limit") {
        if !matches!(v, Value::None) {
            let items = seq_items(v).ok_or_else(|| {
                NyxError::type_error("rate_limit must be a [max_requests, window_ms] pair")
            })?;
            if items.len() != 2 {
                return Err(NyxError::value_error(
                    "rate_limit must be a [max_requests, window_ms] pair",
                ));
            }
            let max_requests = as_usize(&items[0], "rate_limit")?;
            let window_ms = as_usize(&items[1], "rate_limit")? as u64;
            if max_requests == 0 {
                return Err(NyxError::value_error(
                    "rate_limit max_requests must be positive",
                ));
            }
            p = p.with_rate_limit(max_requests, Duration::from_millis(window_ms));
        }
    }
    Ok(p)
}

fn as_string_arg(v: &Value, what: &str) -> Result<String, NyxError> {
    super::as_string(v, what)
}

fn tool_call_from_value(v: &Value) -> Result<ToolCall, NyxError> {
    let j = value_to_json(v)?;
    if let (Some(id), Some(name)) = (
        j.get("id").and_then(|x| x.as_str()),
        j.get("name").and_then(|x| x.as_str()),
    ) {
        let args = j.get("arguments").cloned().unwrap_or_else(Json::obj);
        return Ok(ToolCall::new(id, name, args));
    }
    // Function-call shape: {"id": ..., "function": {"name": ..., "arguments": {...}}}
    if let Some(f) = j.get("function") {
        let name = f
            .get("name")
            .and_then(|x| x.as_str())
            .ok_or_else(|| NyxError::value_error("tool call function missing 'name'"))?;
        let id = j.get("id").and_then(|x| x.as_str()).unwrap_or("call_0");
        let arguments = match f.get("arguments") {
            Some(Json::Str(s)) => Json::parse(s).unwrap_or_else(|_| Json::obj()),
            Some(other) => other.clone(),
            None => Json::obj(),
        };
        return Ok(ToolCall::new(id, name, arguments));
    }
    ToolCall::from_json(&j).map_err(agerr)
}

// ---------------------------------------------------------------------------
// Tool registry
// ---------------------------------------------------------------------------

pub struct ToolRegistryObj {
    local: RefCell<Option<ToolRegistry>>,
    shared: RefCell<Option<Arc<ToolRegistry>>>,
}

impl ToolRegistryObj {
    fn from_registry(r: ToolRegistry) -> Self {
        ToolRegistryObj {
            local: RefCell::new(Some(r)),
            shared: RefCell::new(None),
        }
    }
    fn ensure_local(&self) -> Result<(), NyxError> {
        if self.local.borrow().is_some() {
            return Ok(());
        }
        let taken = self.shared.borrow_mut().take();
        match taken {
            Some(arc) => match Arc::try_unwrap(arc) {
                Ok(r) => {
                    *self.local.borrow_mut() = Some(r);
                }
                Err(arc) => {
                    *self.shared.borrow_mut() = Some(arc);
                    return Err(NyxError::runtime_error(
                        "tool registry is shared with an active agent or runner and cannot be modified",
                    ));
                }
            },
            None => {
                *self.local.borrow_mut() = Some(ToolRegistry::new());
            }
        }
        Ok(())
    }
    fn shared(&self) -> Arc<ToolRegistry> {
        if let Some(a) = self.shared.borrow().as_ref() {
            return Arc::clone(a);
        }
        let local = self.local.borrow_mut().take().unwrap_or_default();
        let arc = Arc::new(local);
        *self.shared.borrow_mut() = Some(Arc::clone(&arc));
        arc
    }
    fn with_local<R>(
        &self,
        f: impl FnOnce(&mut ToolRegistry) -> Result<R, NyxError>,
    ) -> Result<R, NyxError> {
        self.ensure_local()?;
        let mut guard = self.local.borrow_mut();
        let reg = guard.as_mut().expect("registry materialised");
        f(reg)
    }
    fn with_shared_read<R>(&self, f: impl FnOnce(&ToolRegistry) -> R) -> R {
        if let Some(a) = self.shared.borrow().as_ref() {
            return f(a);
        }
        let guard = self.local.borrow();
        let reg = guard.as_ref().expect("registry present");
        f(reg)
    }
}

fn wrap_registry_obj(obj: ToolRegistryObj) -> Value {
    new_native(
        "agents.ToolRegistry",
        "ToolRegistry",
        "nyx_ai.agents",
        Rc::new(obj),
    )
}

fn wrap_registry(r: ToolRegistry) -> Value {
    wrap_registry_obj(ToolRegistryObj::from_registry(r))
}

fn registry_obj(v: &Value) -> Option<Rc<ToolRegistryObj>> {
    native_rc::<ToolRegistryObj>(v)
}

fn parse_capability(s: &str) -> Result<Capability, NyxError> {
    match s {
        "compute" => Ok(Capability::Compute),
        "read_files" | "read" => Ok(Capability::ReadFiles),
        "write_files" | "write" => Ok(Capability::WriteFiles),
        "network" => Ok(Capability::Network),
        other => Err(NyxError::value_error(format!(
            "unknown capability '{}' (expected compute, read_files, write_files or network)",
            other
        ))),
    }
}

fn parse_capabilities(v: &Value) -> Result<Vec<Capability>, NyxError> {
    let names: Vec<String> = match v {
        Value::Str(s) => vec![s.to_string()],
        _ => value_to_string_list(v, "capabilities")?,
    };
    names.iter().map(|s| parse_capability(s)).collect()
}

fn sandbox_from_json(j: &Json) -> Result<SandboxPolicy, NyxError> {
    let root = j
        .get("root")
        .and_then(|v| v.as_str())
        .ok_or_else(|| NyxError::value_error("sandbox policy requires a 'root' directory"))?;
    let mut sb = if j.get("writable").and_then(|v| v.as_bool()).unwrap_or(false) {
        SandboxPolicy::workspace(root)
    } else {
        SandboxPolicy::new(root)
    }
    .map_err(agerr)?;
    if let Some(n) = j.get("allow_network").and_then(|v| v.as_bool()) {
        sb = sb.with_network(n);
    }
    if let Some(n) = j.get("max_bytes").and_then(|v| v.as_i64()) {
        if n > 0 {
            sb = sb.with_max_bytes(n as usize);
        }
    }
    Ok(sb)
}

fn policy_from_json(j: &Json) -> Result<ToolPolicy, NyxError> {
    let mut p = ToolPolicy::default();
    if let Some(b) = j.get("enabled").and_then(|v| v.as_bool()) {
        p.enabled = b;
    }
    if let Some(c) = j.get("capabilities") {
        p.allowed_capabilities = if let Some(arr) = c.as_array() {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                if let Some(s) = item.as_str() {
                    out.push(parse_capability(s)?);
                }
            }
            out
        } else if let Some(s) = c.as_str() {
            vec![parse_capability(s)?]
        } else {
            return Err(NyxError::value_error(
                "capabilities must be a string or list of strings",
            ));
        };
    }
    if let Some(b) = j.get("requires_approval").and_then(|v| v.as_bool()) {
        p.requires_approval = b;
    }
    if let Some(v) = j.get("timeout_ms") {
        p.timeout_ms =
            match v {
                Json::Null => None,
                other => Some(other.as_i64().filter(|x| *x >= 0).ok_or_else(|| {
                    NyxError::value_error("timeout_ms must be a non-negative integer")
                })? as u64),
            };
    }
    if let Some(v) = j.get("max_calls") {
        p.max_calls =
            match v {
                Json::Null => None,
                other => Some(other.as_i64().filter(|x| *x >= 0).ok_or_else(|| {
                    NyxError::value_error("max_calls must be a non-negative integer")
                })? as usize),
            };
    }
    if let Some(r) = j.get("retry") {
        let attempts = r
            .get("max_attempts")
            .and_then(|v| v.as_i64())
            .unwrap_or(1)
            .max(1) as usize;
        let backoff = r
            .get("backoff_ms")
            .and_then(|v| v.as_i64())
            .unwrap_or(0)
            .max(0) as u64;
        p.retry = RetryPolicy::attempts(attempts).with_backoff(backoff);
    }
    if let Some(sb) = j.get("sandbox") {
        if !matches!(sb, Json::Null) {
            p.sandbox = Some(sandbox_from_json(sb)?);
        }
    }
    Ok(p)
}

fn policy_value_to_json(p: &ToolPolicy) -> Json {
    let cap = |c: Capability| json_of_str(c.as_str());
    let mut o = Json::obj();
    o.set("enabled", Json::Bool(p.enabled));
    o.set(
        "capabilities",
        Json::Array(p.allowed_capabilities.iter().map(|c| cap(*c)).collect()),
    );
    o.set("requires_approval", Json::Bool(p.requires_approval));
    o.set(
        "timeout_ms",
        match p.timeout_ms {
            Some(v) => Json::Int(v as i64),
            None => Json::Null,
        },
    );
    o.set(
        "max_calls",
        match p.max_calls {
            Some(v) => Json::Int(v as i64),
            None => Json::Null,
        },
    );
    let mut r = Json::obj();
    r.set("max_attempts", Json::Int(p.retry.max_attempts as i64));
    r.set("backoff_ms", Json::Int(p.retry.backoff_ms as i64));
    o.set("retry", r);
    o
}

fn register_builtin_tool(
    reg: &mut ToolRegistry,
    name: &str,
    policy: Option<ToolPolicy>,
    root: Option<&str>,
    writable: bool,
) -> Result<(), NyxError> {
    match name {
        "calculate" | "calculator" => {
            reg.register(Box::new(CalculatorTool), policy.unwrap_or_else(ToolPolicy::compute))
                .map_err(agerr)
        }
        "json_query" => {
            reg.register(Box::new(JsonQueryTool), policy.unwrap_or_else(ToolPolicy::compute))
                .map_err(agerr)
        }
        "read_file" | "list_dir" | "write_file" => {
            let sb = match policy.as_ref().and_then(|p| p.sandbox.clone()) {
                Some(sb) => sb,
                None => {
                    let r = root.ok_or_else(|| {
                        NyxError::value_error(format!(
                            "registering '{}' requires root='<dir>' (or a policy with a sandbox)",
                            name
                        ))
                    })?;
                    if name == "write_file" || writable {
                        SandboxPolicy::workspace(r).map_err(agerr)?
                    } else {
                        SandboxPolicy::new(r).map_err(agerr)?
                    }
                }
            };
            let pol = policy.unwrap_or_else(|| {
                if name == "write_file" {
                    ToolPolicy::read_write_files(sb.clone())
                } else {
                    ToolPolicy::read_files(sb.clone())
                }
            });
            match name {
                "read_file" => reg.register(Box::new(ReadFileTool::new(sb)), pol).map_err(agerr),
                "write_file" => reg.register(Box::new(WriteFileTool::new(sb)), pol).map_err(agerr),
                _ => reg.register(Box::new(ListDirTool::new(sb)), pol).map_err(agerr),
            }
        }
        other => Err(NyxError::value_error(format!(
            "unknown built-in tool '{}' (expected calculate, json_query, read_file, write_file or list_dir)",
            other
        ))),
    }
}

// ---------------------------------------------------------------------------
// Call context and agents
// ---------------------------------------------------------------------------

pub struct CallContextObj {
    pub ctx: CallContext,
}

pub struct AgentObj {
    pub agent: RefCell<Agent>,
    pub memory: RefCell<Option<Rc<RefCell<Option<MemoryStore>>>>>,
    /// Registry object the agent draws its tools from at run time.  The
    /// registry stays freely modifiable between runs because the agent only
    /// holds a shared `Arc` for the duration of each run.
    pub tools_src: RefCell<Option<Rc<ToolRegistryObj>>>,
}

impl AgentObj {
    fn with_memory_installed<R>(&self, f: impl FnOnce(&mut Agent) -> R) -> R {
        let mut a = self.agent.borrow_mut();
        let prev_mem = a.memory.take();
        let prev_tools = Arc::clone(&a.tools);
        let slot = self.memory.borrow().clone();
        if let Some(slot) = &slot {
            if let Some(m) = slot.borrow_mut().take() {
                a.memory = Some(m);
            }
        }
        let tools_src = self.tools_src.borrow().clone();
        if let Some(reg) = &tools_src {
            a.tools = reg.shared();
        }
        let r = f(&mut a);
        if let Some(slot) = &slot {
            if let Some(m) = a.memory.take() {
                *slot.borrow_mut() = Some(m);
            }
        }
        a.memory = prev_mem;
        a.tools = prev_tools;
        r
    }
}

fn wrap_agent_obj(obj: AgentObj) -> Value {
    new_native("agents.Agent", "Agent", "nyx_ai.agents", Rc::new(obj))
}

fn agent_of(v: &Value) -> Option<Rc<AgentObj>> {
    native_rc::<AgentObj>(v)
}

fn run_to_value(run: &AgentRun) -> Value {
    let calls: Vec<Value> = run
        .tool_calls
        .iter()
        .map(|c| json_to_value(&c.to_json()))
        .collect();
    let usage = json_to_value(&hash_map_json(vec![
        (
            "prompt_tokens".to_string(),
            Json::Int(run.usage.prompt_tokens as i64),
        ),
        (
            "completion_tokens".to_string(),
            Json::Int(run.usage.completion_tokens as i64),
        ),
        (
            "total_tokens".to_string(),
            Json::Int(run.usage.total_tokens as i64),
        ),
    ]));
    dict_of(vec![
        ("output", Value::str(&run.output)),
        ("steps", Value::Int(run.steps as i64)),
        ("tool_calls", Value::list(calls)),
        ("usage", usage),
        (
            "finish_reason",
            match &run.finish_reason {
                Some(s) => Value::str(s),
                None => Value::None,
            },
        ),
    ])
}

fn event_to_value(ev: &AgentEvent) -> Value {
    match ev {
        AgentEvent::RunStarted { agent } => dict_of(vec![
            ("type", Value::str("run_started")),
            ("agent", Value::str(agent)),
        ]),
        AgentEvent::StepStarted { step } => dict_of(vec![
            ("type", Value::str("step_started")),
            ("step", Value::Int(*step as i64)),
        ]),
        AgentEvent::TextDelta(t) => dict_of(vec![
            ("type", Value::str("text_delta")),
            ("text", Value::str(t)),
        ]),
        AgentEvent::ToolCallStarted {
            id,
            name,
            arguments,
        } => dict_of(vec![
            ("type", Value::str("tool_call_started")),
            ("id", Value::str(id)),
            ("name", Value::str(name)),
            ("arguments", json_to_value(arguments)),
        ]),
        AgentEvent::ToolCallFinished {
            id,
            name,
            ok,
            elapsed_ms,
            error,
        } => dict_of(vec![
            ("type", Value::str("tool_call_finished")),
            ("id", Value::str(id)),
            ("name", Value::str(name)),
            ("ok", Value::Bool(*ok)),
            ("elapsed_ms", Value::Float(*elapsed_ms)),
            (
                "error",
                match error {
                    Some(e) => Value::str(e),
                    None => Value::None,
                },
            ),
        ]),
        AgentEvent::Completed {
            output,
            steps,
            tool_calls,
        } => dict_of(vec![
            ("type", Value::str("completed")),
            ("output", Value::str(output)),
            ("steps", Value::Int(*steps as i64)),
            ("tool_calls", Value::Int(*tool_calls as i64)),
        ]),
    }
}

fn agent_limits_from_value(v: &Value, base: &AgentLimits) -> Result<AgentLimits, NyxError> {
    let mut l = base.clone();
    let j = value_to_json(v)?;
    if let Some(x) = j.get("max_steps").and_then(|x| x.as_i64()) {
        l.max_steps = x.max(0) as usize;
    }
    if let Some(x) = j.get("max_tool_calls").and_then(|x| x.as_i64()) {
        l.max_tool_calls = x.max(0) as usize;
    }
    if let Some(x) = j.get("max_history_messages").and_then(|x| x.as_i64()) {
        l.max_history_messages = x.max(0) as usize;
    }
    if let Some(x) = j.get("provider_retries").and_then(|x| x.as_i64()) {
        l.provider_retries = x.max(0) as usize;
    }
    if let Some(x) = j.get("provider_retry_backoff_ms").and_then(|x| x.as_i64()) {
        l.provider_retry_backoff_ms = x.max(0) as u64;
    }
    if let Some(x) = j.get("memory_recall").and_then(|x| x.as_i64()) {
        l.memory_recall = x.max(0) as usize;
    }
    if let Some(x) = j.get("max_parallel_tools").and_then(|x| x.as_i64()) {
        l.max_parallel_tools = x.max(1) as usize;
    }
    Ok(l)
}

fn limits_to_json(l: &AgentLimits) -> Json {
    hash_map_json(vec![
        ("max_steps".to_string(), Json::Int(l.max_steps as i64)),
        (
            "max_tool_calls".to_string(),
            Json::Int(l.max_tool_calls as i64),
        ),
        (
            "max_history_messages".to_string(),
            Json::Int(l.max_history_messages as i64),
        ),
        (
            "provider_retries".to_string(),
            Json::Int(l.provider_retries as i64),
        ),
        (
            "provider_retry_backoff_ms".to_string(),
            Json::Int(l.provider_retry_backoff_ms as i64),
        ),
        (
            "memory_recall".to_string(),
            Json::Int(l.memory_recall as i64),
        ),
        (
            "max_parallel_tools".to_string(),
            Json::Int(l.max_parallel_tools as i64),
        ),
    ])
}

// ---------------------------------------------------------------------------
// Agent / provider / registry methods
// ---------------------------------------------------------------------------

fn provider_method(name: &str, recv: &Value, args: &[Value]) -> Result<Value, NyxError> {
    let handle = provider_of(recv).ok_or_else(|| NyxError::type_error("expected a provider"))?;
    match name {
        "__repr__" | "__str__" => Ok(Value::str(&handle.describe())),
        "name" => Ok(Value::str(handle_name(&handle))),
        "model" => Ok(Value::str(&handle_model(&handle))),
        _ => match &handle {
            ProviderHandle::Mock(p) => match name {
                "push_text" => {
                    let text = as_string_arg(arg_at(args, 1, "push_text")?, "text")?;
                    p.push_text(text);
                    Ok(Value::None)
                }
                "push_tool_call" => {
                    let id = as_string_arg(arg_at(args, 1, "push_tool_call")?, "id")?;
                    let tname = as_string_arg(arg_at(args, 2, "push_tool_call")?, "name")?;
                    let a = json_arg_or_empty(args.get(3), "arguments")?;
                    p.push_tool_call(id, tname, a);
                    Ok(Value::None)
                }
                "push_tool_calls" => {
                    let items = seq_items(arg_at(args, 1, "push_tool_calls")?)
                        .ok_or_else(|| NyxError::type_error("push_tool_calls() expects a list"))?;
                    let mut calls = Vec::with_capacity(items.len());
                    for it in &items {
                        calls.push(tool_call_from_value(it)?);
                    }
                    p.push_tool_calls(calls);
                    Ok(Value::None)
                }
                "push_error" => {
                    let msg = as_string_arg(arg_at(args, 1, "push_error")?, "message")?;
                    p.push_error(AgentError::Provider(msg));
                    Ok(Value::None)
                }
                "pending_turns" => Ok(Value::Int(p.pending_turns() as i64)),
                "requests" => Ok(Value::list(
                    p.requests()
                        .iter()
                        .map(|r| {
                            json_to_value(&hash_map_json(vec![
                                ("model".to_string(), json_of_str(&r.model)),
                                (
                                    "messages".to_string(),
                                    Json::Array(r.messages.iter().map(|m| m.to_json()).collect()),
                                ),
                                ("tool_count".to_string(), Json::Int(r.tools.len() as i64)),
                            ]))
                        })
                        .collect(),
                )),
                "clear_requests" => {
                    p.clear_requests();
                    Ok(Value::None)
                }
                other => Err(NyxError::attribute_error(format!(
                    "MockProvider has no method '{}'",
                    other
                ))),
            },
            ProviderHandle::Echo(p) => match name {
                "call_count" => Ok(Value::Int(p.call_count() as i64)),
                other => Err(NyxError::attribute_error(format!(
                    "EchoProvider has no method '{}'",
                    other
                ))),
            },
            ProviderHandle::OpenAi(p) => match name {
                "endpoint" => Ok(Value::str(&p.endpoint())),
                other => Err(NyxError::attribute_error(format!(
                    "OpenAIProvider has no method '{}'",
                    other
                ))),
            },
        },
    }
}

fn handle_name(h: &ProviderHandle) -> &str {
    match h {
        ProviderHandle::Mock(p) => p.name(),
        ProviderHandle::Echo(p) => p.name(),
        ProviderHandle::OpenAi(p) => p.name(),
    }
}

fn handle_model(h: &ProviderHandle) -> String {
    match h {
        ProviderHandle::Mock(p) => p.model(),
        ProviderHandle::Echo(p) => p.model(),
        ProviderHandle::OpenAi(p) => p.model(),
    }
}

fn call_ctx_of(v: &Value) -> Result<CallContext, NyxError> {
    if let Some(rc) = native_rc::<CallContextObj>(v) {
        return Ok(rc.ctx.clone());
    }
    Err(NyxError::type_error(format!(
        "expected a CallContext, got '{}'",
        v.type_name()
    )))
}

fn registry_method(
    name: &str,
    recv: &Value,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<Value, NyxError> {
    let obj = registry_obj(recv).ok_or_else(|| NyxError::type_error("expected a ToolRegistry"))?;
    match name {
        "__repr__" | "__str__" => {
            let names =
                obj.with_shared_read(|r| r.specs().into_iter().map(|s| s.name).collect::<Vec<_>>());
            Ok(Value::str(&format!("ToolRegistry(tools={:?})", names)))
        }
        "specs" | "tools" => {
            let specs = obj.with_shared_read(|r| r.specs());
            Ok(Value::list(
                specs
                    .iter()
                    .map(|s| {
                        json_to_value(&hash_map_json(vec![
                            ("name".to_string(), json_of_str(&s.name)),
                            ("description".to_string(), json_of_str(&s.description)),
                            ("parameters".to_string(), s.parameters.clone()),
                            (
                                "capabilities".to_string(),
                                Json::Array(
                                    s.capabilities
                                        .iter()
                                        .map(|c| json_of_str(c.as_str()))
                                        .collect(),
                                ),
                            ),
                        ]))
                    })
                    .collect(),
            ))
        }
        "contains" => {
            let nm = as_string_arg(arg_at(args, 1, "contains")?, "name")?;
            Ok(Value::Bool(obj.with_shared_read(|r| r.contains(&nm))))
        }
        "register_tool" => {
            let tname = as_string_arg(arg_at(args, 1, "register_tool")?, "name")?;
            let root = match opt_arg(args, kwargs, 2, "root") {
                Some(v) if !matches!(v, Value::None) => Some(as_string_arg(v, "root")?),
                _ => None,
            };
            let writable = match kwarg(kwargs, "writable") {
                Some(v) if !matches!(v, Value::None) => as_bool(v, "writable")?,
                _ => false,
            };
            let pol = match kwarg(kwargs, "policy") {
                Some(v) if !matches!(v, Value::None) => Some(policy_from_json(&value_to_json(v)?)?),
                _ => None,
            };
            obj.with_local(|r| register_builtin_tool(r, &tname, pol, root.as_deref(), writable))?;
            Ok(Value::None)
        }
        "set_policy" => {
            let tname = as_string_arg(arg_at(args, 1, "set_policy")?, "name")?;
            let pol = policy_from_json(&value_to_json(arg_at(args, 2, "set_policy")?)?)?;
            obj.with_local(|r| r.set_policy(&tname, pol).map_err(agerr))?;
            Ok(Value::None)
        }
        "get_policy" | "policy" => {
            let tname = as_string_arg(arg_at(args, 1, "get_policy")?, "name")?;
            Ok(obj.with_shared_read(|r| match r.policy(&tname) {
                Some(p) => json_to_value(&policy_value_to_json(p)),
                None => Value::None,
            }))
        }
        "execute" | "call" => {
            let tname = as_string_arg(arg_at(args, 1, "execute")?, "name")?;
            let a = json_arg_or_empty(args.get(2).or_else(|| kwarg(kwargs, "args")), "args")?;
            let ctx = match kwarg(kwargs, "timeout_ms") {
                Some(v) if !matches!(v, Value::None) => CallContext::with_timeout(
                    Duration::from_millis(as_usize(v, "timeout_ms")? as u64),
                ),
                _ => CallContext::new(),
            };
            let out = obj
                .with_shared_read(|r| r.execute(&tname, &a, &ctx))
                .map_err(agerr)?;
            Ok(json_to_value(&out))
        }
        "audit" => {
            let j = obj.with_shared_read(|r| r.audit_json());
            Ok(json_to_value(&j))
        }
        "clear_audit" => {
            obj.with_shared_read(|r| r.clear_audit());
            Ok(Value::None)
        }
        "set_default_timeout_ms" => {
            let ms = match args.get(1) {
                None | Some(Value::None) => None,
                Some(v) => Some(as_usize(v, "ms")? as u64),
            };
            obj.with_local(|r| {
                r.set_default_timeout_ms(ms);
                Ok(())
            })?;
            Ok(Value::None)
        }
        "set_run_call_limit" => {
            let n = match args.get(1) {
                None | Some(Value::None) => None,
                Some(v) => Some(as_usize(v, "limit")?),
            };
            obj.with_local(|r| {
                r.set_run_call_limit(n);
                Ok(())
            })?;
            Ok(Value::None)
        }
        other => Err(NyxError::attribute_error(format!(
            "ToolRegistry has no method '{}'",
            other
        ))),
    }
}

fn callctx_method(name: &str, recv: &Value) -> Result<Value, NyxError> {
    let rc = native_rc::<CallContextObj>(recv)
        .ok_or_else(|| NyxError::type_error("expected a CallContext"))?;
    match name {
        "__repr__" | "__str__" => Ok(Value::str("CallContext")),
        "is_expired" => Ok(Value::Bool(rc.ctx.is_expired())),
        "check" => {
            rc.ctx.check().map_err(agerr)?;
            Ok(Value::None)
        }
        other => Err(NyxError::attribute_error(format!(
            "CallContext has no method '{}'",
            other
        ))),
    }
}

fn agent_method(
    name: &str,
    recv: &Value,
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Result<Value, NyxError> {
    let obj = agent_of(recv).ok_or_else(|| NyxError::type_error("expected an Agent"))?;
    match name {
        "__repr__" | "__str__" => {
            let a = obj.agent.borrow();
            Ok(Value::str(&format!(
                "Agent(name='{}', runs={}, tools={})",
                a.name,
                a.runs,
                a.tools.specs().len()
            )))
        }
        "run" => {
            let input = as_string_arg(arg_at(args, 1, "run")?, "user_input")?;
            let out = obj
                .with_memory_installed(|a| a.run(&input))
                .map_err(agerr)?;
            Ok(run_to_value(&out))
        }
        "run_with_options" => {
            let input = as_string_arg(arg_at(args, 1, "run_with_options")?, "user_input")?;
            let mut opts = nyx_agents::agent::RunOptions::new();
            if let Some(v) = kwarg(kwargs, "timeout_ms") {
                if !matches!(v, Value::None) {
                    opts =
                        opts.with_timeout(Duration::from_millis(as_usize(v, "timeout_ms")? as u64));
                }
            }
            let cb = kwarg(kwargs, "on_event")
                .filter(|v| !matches!(v, Value::None))
                .cloned();
            let mut first_err: Option<NyxError> = None;
            let res = {
                let mut handler = |ev: &AgentEvent| {
                    if let Some(cb) = &cb {
                        if first_err.is_none() {
                            if let Err(e) =
                                interp.call_value(cb, vec![event_to_value(ev)], Vec::new())
                            {
                                first_err = Some(e);
                            }
                        }
                    }
                };
                obj.with_memory_installed(|a| a.run_with_options(&input, &opts, &mut handler))
            };
            if let Some(e) = first_err {
                return Err(e);
            }
            Ok(run_to_value(&res.map_err(agerr)?))
        }
        "run_streaming" => {
            let input = as_string_arg(arg_at(args, 1, "run_streaming")?, "user_input")?;
            let cb = opt_arg(args, kwargs, 2, "on_event")
                .or_else(|| kwarg(kwargs, "on_event"))
                .filter(|v| !matches!(v, Value::None))
                .cloned();
            let mut first_err: Option<NyxError> = None;
            let res = {
                let mut handler = |ev: &AgentEvent| {
                    if let Some(cb) = &cb {
                        if first_err.is_none() {
                            if let Err(e) =
                                interp.call_value(cb, vec![event_to_value(ev)], Vec::new())
                            {
                                first_err = Some(e);
                            }
                        }
                    }
                };
                obj.with_memory_installed(|a| {
                    a.run_with_options(&input, &nyx_agents::agent::RunOptions::new(), &mut handler)
                })
            };
            if let Some(e) = first_err {
                return Err(e);
            }
            Ok(run_to_value(&res.map_err(agerr)?))
        }
        "reset_conversation" => {
            obj.agent.borrow_mut().reset_conversation();
            Ok(Value::None)
        }
        "messages" | "conversation" => {
            let a = obj.agent.borrow();
            Ok(Value::list(
                a.conversation
                    .iter()
                    .map(|m| json_to_value(&m.to_json()))
                    .collect(),
            ))
        }
        "state" | "to_state_json" => {
            let a = obj.agent.borrow();
            Ok(json_to_value(&a.to_state_json()))
        }
        "load_state_json" | "load_state" => {
            let mut a = obj.agent.borrow_mut();
            if name == "load_state" {
                let path = as_string_arg(arg_at(args, 1, "load_state")?, "path")?;
                let text = std::fs::read_to_string(&path).map_err(|e| {
                    NyxError::runtime_error(format!("cannot read '{}': {}", path, e))
                })?;
                let j = Json::parse(&text).map_err(super::jerr)?;
                a.load_state_json(&j).map_err(agerr)?;
            } else {
                let j = value_to_json(arg_at(args, 1, "load_state_json")?)?;
                a.load_state_json(&j).map_err(agerr)?;
            }
            Ok(Value::None)
        }
        "save_state" => {
            let path = as_string_arg(arg_at(args, 1, "save_state")?, "path")?;
            obj.agent.borrow().save_state(&path).map_err(agerr)?;
            Ok(Value::None)
        }
        "set_system_prompt" => {
            let v = arg_at(args, 1, "set_system_prompt")?;
            obj.agent.borrow_mut().system_prompt = if matches!(v, Value::None) {
                None
            } else {
                Some(as_string_arg(v, "prompt")?)
            };
            Ok(Value::None)
        }
        "limits" | "get_limits" => {
            let a = obj.agent.borrow();
            Ok(json_to_value(&limits_to_json(&a.limits)))
        }
        "set_limits" => {
            let v = arg_at(args, 1, "set_limits")?;
            let mut a = obj.agent.borrow_mut();
            let l = agent_limits_from_value(v, &a.limits)?;
            a.limits = l;
            Ok(Value::None)
        }
        "set_temperature" => {
            let v = arg_at(args, 1, "set_temperature")?;
            obj.agent.borrow_mut().temperature = if matches!(v, Value::None) {
                None
            } else {
                Some(as_f64(v, "temperature")?)
            };
            Ok(Value::None)
        }
        "set_max_tokens" => {
            let v = arg_at(args, 1, "set_max_tokens")?;
            obj.agent.borrow_mut().max_tokens = if matches!(v, Value::None) {
                None
            } else {
                Some(as_usize(v, "max_tokens")? as u64)
            };
            Ok(Value::None)
        }
        "set_tools" => {
            let v = arg_at(args, 1, "set_tools")?;
            if matches!(v, Value::None) {
                *obj.tools_src.borrow_mut() = None;
            } else {
                let reg = registry_obj(v)
                    .ok_or_else(|| NyxError::type_error("set_tools() expects a ToolRegistry"))?;
                *obj.tools_src.borrow_mut() = Some(reg);
            }
            Ok(Value::None)
        }
        "set_memory" => {
            let mem = native_rc::<MemoryObj>(arg_at(args, 1, "set_memory")?)
                .ok_or_else(|| NyxError::type_error("set_memory() expects a MemoryStore"))?;
            *obj.memory.borrow_mut() = Some(Rc::clone(&mem.slot));
            Ok(Value::None)
        }
        "build_request" => {
            let a = obj.agent.borrow();
            let req = a.build_request();
            Ok(json_to_value(&hash_map_json(vec![
                ("model".to_string(), json_of_str(&req.model)),
                (
                    "messages".to_string(),
                    Json::Array(req.messages.iter().map(|m| m.to_json()).collect()),
                ),
                (
                    "tools".to_string(),
                    Json::Array(req.tools.iter().map(|t| json_of_str(&t.name)).collect()),
                ),
                (
                    "temperature".to_string(),
                    match req.temperature {
                        Some(t) => Json::float(t),
                        None => Json::Null,
                    },
                ),
            ])))
        }
        other => Err(NyxError::attribute_error(format!(
            "Agent has no method '{}'",
            other
        ))),
    }
}

// ---------------------------------------------------------------------------
// Retrieval / data / workflow payloads
// ---------------------------------------------------------------------------

pub struct EmbedderObj {
    pub embedder: HashingEmbedder,
}

pub struct VectorIndexObj {
    pub inner: RefCell<VectorIndex>,
}

pub struct RetrieverObj {
    pub inner: RefCell<Retriever>,
}

pub struct MemoryObj {
    pub slot: Rc<RefCell<Option<MemoryStore>>>,
}

pub struct DocumentObj {
    pub doc: Document,
}

pub struct StreamObj {
    pub inner: RefCell<DocumentStream>,
}

pub struct WorkflowObj {
    pub wf: Workflow,
}

pub struct RunnerObj {
    pub runner: RefCell<WorkflowRunner>,
}

pub struct CheckpointObj {
    pub ckpt: Checkpoint,
}

fn wrap_embedder(e: HashingEmbedder) -> Value {
    new_native(
        "agents.HashingEmbedder",
        "HashingEmbedder",
        "nyx_ai.agents",
        Rc::new(EmbedderObj { embedder: e }),
    )
}

fn wrap_vector_index(v: VectorIndex) -> Value {
    new_native(
        "agents.VectorIndex",
        "VectorIndex",
        "nyx_ai.agents",
        Rc::new(VectorIndexObj {
            inner: RefCell::new(v),
        }),
    )
}

fn wrap_retriever(r: Retriever) -> Value {
    new_native(
        "agents.Retriever",
        "Retriever",
        "nyx_ai.agents",
        Rc::new(RetrieverObj {
            inner: RefCell::new(r),
        }),
    )
}

fn wrap_memory_obj(m: MemoryStore) -> Value {
    new_native(
        "agents.MemoryStore",
        "MemoryStore",
        "nyx_ai.agents",
        Rc::new(MemoryObj {
            slot: Rc::new(RefCell::new(Some(m))),
        }),
    )
}

fn wrap_document(doc: Document) -> Value {
    new_native(
        "agents.Document",
        "Document",
        "nyx_ai.agents",
        Rc::new(DocumentObj { doc }),
    )
}

fn wrap_stream(s: DocumentStream) -> Value {
    new_native(
        "agents.DocumentStream",
        "DocumentStream",
        "nyx_ai.agents",
        Rc::new(StreamObj {
            inner: RefCell::new(s),
        }),
    )
}

fn wrap_workflow(wf: Workflow) -> Value {
    new_native(
        "agents.Workflow",
        "Workflow",
        "nyx_ai.agents",
        Rc::new(WorkflowObj { wf }),
    )
}

fn wrap_checkpoint(ckpt: Checkpoint) -> Value {
    new_native(
        "agents.Checkpoint",
        "Checkpoint",
        "nyx_ai.agents",
        Rc::new(CheckpointObj { ckpt }),
    )
}

fn embedder_handle(v: &Value) -> Option<HashingEmbedder> {
    native_rc::<EmbedderObj>(v).map(|e| e.embedder.clone())
}

fn metric_from_value(v: Option<&Value>) -> Result<Metric, NyxError> {
    match v {
        None | Some(Value::None) => Ok(Metric::Cosine),
        Some(Value::Str(s)) => Metric::parse(s).map_err(agerr),
        Some(other) => Err(NyxError::type_error(format!(
            "metric must be a string, got '{}'",
            other.type_name()
        ))),
    }
}

fn filter_from_value(v: Option<&Value>) -> Result<Option<Filter>, NyxError> {
    match v {
        None | Some(Value::None) => Ok(None),
        Some(Value::Str(s)) => Ok(Some(Filter::from_json_str(s).map_err(agerr)?)),
        Some(other) => {
            let j = value_to_json(other)?;
            Ok(Some(Filter::parse(&j).map_err(agerr)?))
        }
    }
}

/// Embedding input: a float Tensor/Var, or a (nested) list of numbers.
fn vector_arg(v: &Value, what: &str) -> Result<Vec<f32>, NyxError> {
    if let Some(t) = super::tensor::as_tensor(v) {
        let t = t.cast(nyx_tensor::DType::F32);
        if t.ndim() != 1 {
            return Err(NyxError::value_error(format!(
                "{} must be a 1-D vector, got shape {:?}",
                what,
                t.shape()
            )));
        }
        return Ok(t.contiguous().to_vec_f32());
    }
    if let Value::List(_) | Value::Tuple(_) = v {
        let items = seq_items(v).unwrap_or_default();
        let mut out = Vec::with_capacity(items.len());
        for it in &items {
            out.push(as_f64(it, what)? as f32);
        }
        return Ok(out);
    }
    Err(NyxError::type_error(format!(
        "{} must be a Tensor or a list of numbers, got '{}'",
        what,
        v.type_name()
    )))
}

fn float_vec_value(xs: &[f32]) -> Value {
    Value::list(xs.iter().map(|&x| Value::Float(x as f64)).collect())
}

fn metric_string(m: Metric) -> &'static str {
    m.as_str()
}

fn document_of(v: &Value) -> Result<Document, NyxError> {
    if let Some(rc) = native_rc::<DocumentObj>(v) {
        return Ok(rc.doc.clone());
    }
    let j = value_to_json(v)?;
    Document::from_json(&j).map_err(agerr)
}

fn documents_of(v: &Value) -> Result<Vec<Document>, NyxError> {
    if let Some(rc) = native_rc::<DocumentObj>(v) {
        return Ok(vec![rc.doc.clone()]);
    }
    let items = seq_items(v).ok_or_else(|| {
        NyxError::type_error(format!(
            "expected a Document or list of Documents, got '{}'",
            v.type_name()
        ))
    })?;
    let mut out = Vec::with_capacity(items.len());
    for it in &items {
        out.push(document_of(it)?);
    }
    Ok(out)
}

fn doc_to_value(d: &Document) -> Value {
    json_to_value(&d.to_json())
}

fn chunk_to_json(c: &Chunk) -> Json {
    hash_map_json(vec![
        ("doc_id".to_string(), json_of_str(&c.doc_id)),
        ("index".to_string(), Json::Int(c.index as i64)),
        ("text".to_string(), json_of_str(&c.text)),
        ("metadata".to_string(), c.metadata.clone()),
    ])
}

fn chunk_to_value(c: &Chunk) -> Value {
    json_to_value(&chunk_to_json(c))
}

fn chunk_from_value(v: &Value) -> Result<Chunk, NyxError> {
    let j = value_to_json(v)?;
    let doc_id = j
        .get("doc_id")
        .and_then(|x| x.as_str())
        .or_else(|| j.get("document_id").and_then(|x| x.as_str()))
        .unwrap_or("")
        .to_string();
    let index = j.get("index").and_then(|x| x.as_i64()).unwrap_or(0).max(0) as usize;
    let text = j
        .get("text")
        .and_then(|x| x.as_str())
        .ok_or_else(|| NyxError::value_error("chunk requires a 'text' string"))?
        .to_string();
    let metadata = j.get("metadata").cloned().unwrap_or_else(Json::obj);
    let c = Chunk {
        doc_id,
        index,
        text,
        metadata,
    };
    Ok(c)
}

fn strategy_from_args(
    args: &[Value],
    kwargs: &[(String, Value)],
    offset: usize,
) -> Result<ChunkStrategy, NyxError> {
    enum Src {
        Str(String),
        Dict(Json),
        None,
    }
    let src = match args.get(offset) {
        Some(Value::Str(s)) => Src::Str(s.to_string()),
        Some(Value::Dict(_)) => Src::Dict(value_to_json(&args[offset])?),
        Some(Value::None) | None => match kwarg(kwargs, "strategy") {
            Some(Value::Str(s)) => Src::Str(s.to_string()),
            Some(Value::Dict(_)) => Src::Dict(value_to_json(kwarg(kwargs, "strategy").unwrap())?),
            _ => Src::None,
        },
        Some(other) => {
            return Err(NyxError::type_error(format!(
                "strategy must be a string or dict, got '{}'",
                other.type_name()
            )))
        }
    };
    let num = |name: &str, default: usize| -> Result<usize, NyxError> {
        match kwarg(kwargs, name) {
            Some(v) if !matches!(v, Value::None) => as_usize(v, name),
            _ => Ok(default),
        }
    };
    let (kind, dj): (String, Json) = match src {
        Src::Str(s) => (s.to_ascii_lowercase(), Json::obj()),
        Src::Dict(j) => (
            j.get("kind")
                .or_else(|| j.get("type"))
                .and_then(|x| x.as_str())
                .unwrap_or("fixed")
                .to_ascii_lowercase(),
            j,
        ),
        Src::None => ("fixed".to_string(), Json::obj()),
    };
    let dnum = |key: &str, default: usize| -> usize {
        dj.get(key)
            .and_then(|x| x.as_i64())
            .filter(|x| *x >= 0)
            .map(|x| x as usize)
            .unwrap_or(default)
    };
    let strat = match kind.as_str() {
        "fixed" | "chars" | "characters" => ChunkStrategy::Fixed {
            size_chars: num("size_chars", dnum("size_chars", 512))?,
            overlap_chars: num("overlap_chars", dnum("overlap_chars", 0))?,
        },
        "words" | "word" => ChunkStrategy::Words {
            max_words: num("max_words", dnum("max_words", 100))?,
            overlap_words: num("overlap_words", dnum("overlap_words", 0))?,
        },
        "paragraphs" | "paragraph" => ChunkStrategy::Paragraphs {
            max_chars: num("max_chars", dnum("max_chars", 512))?,
        },
        "markdown" | "md" => ChunkStrategy::Markdown {
            max_chars: num("max_chars", dnum("max_chars", 512))?,
        },
        other => {
            return Err(NyxError::value_error(format!(
                "unknown chunk strategy '{}' (expected fixed, words, paragraphs or markdown)",
                other
            )))
        }
    };
    strat.validate().map_err(agerr)?;
    Ok(strat)
}

fn check_hit(h: &SearchHit) -> Value {
    json_to_value(&hash_map_json(vec![
        ("id".to_string(), json_of_str(&h.id)),
        ("score".to_string(), Json::float(h.score as f64)),
        ("metadata".to_string(), h.metadata.clone()),
    ]))
}

fn memory_entries_to_value(entries: &[nyx_agents::memory::MemoryEntry]) -> Value {
    json_to_value(&Json::Array(
        entries
            .iter()
            .map(|e| {
                hash_map_json(vec![
                    ("id".to_string(), json_of_str(&e.id)),
                    ("content".to_string(), json_of_str(&e.content)),
                    ("metadata".to_string(), e.metadata.clone()),
                ])
            })
            .collect(),
    ))
}

fn memory_hits_to_value(hits: &[nyx_agents::memory::MemoryHit]) -> Value {
    Value::list(
        hits.iter()
            .map(|h| {
                json_to_value(&hash_map_json(vec![
                    (
                        "entry".to_string(),
                        hash_map_json(vec![
                            ("id".to_string(), json_of_str(&h.entry.id)),
                            ("content".to_string(), json_of_str(&h.entry.content)),
                            ("metadata".to_string(), h.entry.metadata.clone()),
                        ]),
                    ),
                    ("score".to_string(), Json::float(h.score as f64)),
                ]))
            })
            .collect(),
    )
}

fn bool_or(
    args: &[Value],
    kwargs: &[(String, Value)],
    idx: usize,
    name: &str,
    default: bool,
) -> Result<bool, NyxError> {
    match opt_arg(args, kwargs, idx, name) {
        Some(v) if !matches!(v, Value::None) => as_bool(v, name),
        _ => Ok(default),
    }
}

fn usize_or(
    args: &[Value],
    kwargs: &[(String, Value)],
    idx: usize,
    name: &str,
    default: usize,
) -> Result<usize, NyxError> {
    match opt_arg(args, kwargs, idx, name) {
        Some(v) if !matches!(v, Value::None) => as_usize(v, name),
        _ => Ok(default),
    }
}

fn retrieved_to_value(r: &nyx_agents::retriever::Retrieved) -> Value {
    json_to_value(&hash_map_json(vec![
        ("chunk".to_string(), chunk_to_json(&r.chunk)),
        ("score".to_string(), Json::float(r.score as f64)),
    ]))
}

fn context_to_value(c: &nyx_agents::retriever::RetrievalContext) -> Value {
    json_to_value(&hash_map_json(vec![
        ("text".to_string(), json_of_str(&c.text)),
        ("chars".to_string(), Json::Int(c.chars as i64)),
        ("truncated".to_string(), Json::Bool(c.truncated)),
        (
            "sources".to_string(),
            Json::Array(
                c.sources
                    .iter()
                    .map(|s| {
                        hash_map_json(vec![
                            ("marker".to_string(), Json::Int(s.marker as i64)),
                            ("doc_id".to_string(), json_of_str(&s.doc_id)),
                            ("chunk_index".to_string(), Json::Int(s.chunk_index as i64)),
                            ("score".to_string(), Json::float(s.score as f64)),
                        ])
                    })
                    .collect(),
            ),
        ),
    ]))
}

fn step_log_to_json(l: &StepLog) -> Json {
    l.to_json()
}

fn workflow_result_to_value(r: &WorkflowResult) -> Value {
    json_to_value(&hash_map_json(vec![
        ("vars".to_string(), r.vars.clone()),
        (
            "log".to_string(),
            Json::Array(r.log.iter().map(step_log_to_json).collect()),
        ),
        ("completed".to_string(), Json::Bool(r.completed)),
        (
            "steps_executed".to_string(),
            Json::Int(r.steps_executed as i64),
        ),
    ]))
}

fn embedder_method(name: &str, recv: &Value, args: &[Value]) -> Result<Value, NyxError> {
    let rc = native_rc::<EmbedderObj>(recv)
        .ok_or_else(|| NyxError::type_error("expected a HashingEmbedder"))?;
    match name {
        "__repr__" | "__str__" => Ok(Value::str(&format!(
            "HashingEmbedder(dim={})",
            rc.embedder.dim()
        ))),
        "dim" => Ok(Value::Int(rc.embedder.dim() as i64)),
        "name" => Ok(Value::str(rc.embedder.name())),
        "embed" => {
            let text = as_string_arg(arg_at(args, 1, "embed")?, "text")?;
            Ok(float_vec_value(&rc.embedder.embed(&text)))
        }
        "embed_batch" => {
            let items = seq_items(arg_at(args, 1, "embed_batch")?)
                .ok_or_else(|| NyxError::type_error("embed_batch() expects a list of strings"))?;
            let mut texts = Vec::with_capacity(items.len());
            for it in &items {
                texts.push(as_string_arg(it, "text")?);
            }
            let refs: Vec<&str> = texts.iter().map(|s| s.as_str()).collect();
            let out = rc.embedder.embed_batch(&refs);
            Ok(Value::list(
                out.iter().map(|v| float_vec_value(v)).collect(),
            ))
        }
        other => Err(NyxError::attribute_error(format!(
            "HashingEmbedder has no method '{}'",
            other
        ))),
    }
}

fn vector_method(
    name: &str,
    recv: &Value,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<Value, NyxError> {
    let rc = native_rc::<VectorIndexObj>(recv)
        .ok_or_else(|| NyxError::type_error("expected a VectorIndex"))?;
    match name {
        "__repr__" | "__str__" => {
            let v = rc.inner.borrow();
            Ok(Value::str(&format!(
                "VectorIndex(len={}, dim={}, metric='{}')",
                v.len(),
                v.dim(),
                metric_string(v.metric())
            )))
        }
        "len" | "__len__" => Ok(Value::Int(rc.inner.borrow().len() as i64)),
        "is_empty" => Ok(Value::Bool(rc.inner.borrow().is_empty())),
        "dim" => Ok(Value::Int(rc.inner.borrow().dim() as i64)),
        "metric" => Ok(Value::str(metric_string(rc.inner.borrow().metric()))),
        "clear" => {
            rc.inner.borrow_mut().clear();
            Ok(Value::None)
        }
        "contains" => {
            let id = as_string_arg(arg_at(args, 1, "contains")?, "id")?;
            Ok(Value::Bool(rc.inner.borrow().contains(&id)))
        }
        "get_vector" | "vector" => {
            let id = as_string_arg(arg_at(args, 1, "vector")?, "id")?;
            Ok(match rc.inner.borrow().vector(&id) {
                Some(v) => float_vec_value(v),
                None => Value::None,
            })
        }
        "get_metadata" | "metadata" => {
            let id = as_string_arg(arg_at(args, 1, "metadata")?, "id")?;
            Ok(match rc.inner.borrow().metadata(&id) {
                Some(m) => json_to_value(m),
                None => Value::None,
            })
        }
        "add" | "upsert" => {
            let id = as_string_arg(arg_at(args, 1, name)?, "id")?;
            let vec_v = arg_at(args, 2, name)?;
            let vec = vector_arg(vec_v, "vector")?;
            let metadata = json_arg_or_empty(opt_arg(args, kwargs, 3, "metadata"), "metadata")?;
            let mut v = rc.inner.borrow_mut();
            if name == "add" {
                v.add(id, &vec, metadata).map_err(agerr)?;
                Ok(Value::None)
            } else {
                Ok(Value::Bool(v.upsert(id, &vec, metadata).map_err(agerr)?))
            }
        }
        "remove" => {
            let id = as_string_arg(arg_at(args, 1, "remove")?, "id")?;
            Ok(Value::Bool(rc.inner.borrow_mut().remove(&id)))
        }
        "search" => {
            let q = vector_arg(arg_at(args, 1, "search")?, "query")?;
            let k = usize_or(args, kwargs, 2, "k", 5)?;
            let filter = filter_from_value(opt_arg(args, kwargs, 3, "filter"))?;
            let hits = rc
                .inner
                .borrow()
                .search(&q, k, filter.as_ref())
                .map_err(agerr)?;
            Ok(Value::list(hits.iter().map(check_hit).collect()))
        }
        "search_batch" => {
            let items = seq_items(arg_at(args, 1, "search_batch")?)
                .ok_or_else(|| NyxError::type_error("search_batch() expects a list of vectors"))?;
            let mut queries = Vec::with_capacity(items.len());
            for it in &items {
                queries.push(vector_arg(it, "query")?);
            }
            let k = usize_or(args, kwargs, 2, "k", 5)?;
            let filter = filter_from_value(opt_arg(args, kwargs, 3, "filter"))?;
            let out = rc
                .inner
                .borrow()
                .search_batch(&queries, k, filter.as_ref())
                .map_err(agerr)?;
            Ok(Value::list(
                out.iter()
                    .map(|hits| Value::list(hits.iter().map(check_hit).collect()))
                    .collect(),
            ))
        }
        other => Err(NyxError::attribute_error(format!(
            "VectorIndex has no method '{}'",
            other
        ))),
    }
}

fn retriever_method(
    name: &str,
    recv: &Value,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<Value, NyxError> {
    let rc = native_rc::<RetrieverObj>(recv)
        .ok_or_else(|| NyxError::type_error("expected a Retriever"))?;
    match name {
        "__repr__" | "__str__" => {
            let r = rc.inner.borrow();
            Ok(Value::str(&format!(
                "Retriever(chunks={}, dim={}, metric='{}')",
                r.len(),
                r.dim(),
                metric_string(r.metric())
            )))
        }
        "len" | "__len__" => Ok(Value::Int(rc.inner.borrow().len() as i64)),
        "is_empty" => Ok(Value::Bool(rc.inner.borrow().is_empty())),
        "dim" => Ok(Value::Int(rc.inner.borrow().dim() as i64)),
        "metric" => Ok(Value::str(metric_string(rc.inner.borrow().metric()))),
        "clear" => {
            rc.inner.borrow_mut().clear();
            Ok(Value::None)
        }
        "get_chunk" => {
            let doc_id = as_string_arg(arg_at(args, 1, "get_chunk")?, "doc_id")?;
            let idx = as_usize(arg_at(args, 2, "get_chunk")?, "index")?;
            Ok(match rc.inner.borrow().get_chunk(&doc_id, idx) {
                Some(c) => chunk_to_value(c),
                None => Value::None,
            })
        }
        "index_chunk" => {
            let chunk = chunk_from_value(arg_at(args, 1, "index_chunk")?)?;
            let id = rc.inner.borrow_mut().index_chunk(chunk).map_err(agerr)?;
            Ok(Value::str(&id))
        }
        "index_chunks" => {
            let items = seq_items(arg_at(args, 1, "index_chunks")?)
                .ok_or_else(|| NyxError::type_error("index_chunks() expects a list of chunks"))?;
            let mut chunks = Vec::with_capacity(items.len());
            for it in &items {
                chunks.push(chunk_from_value(it)?);
            }
            let n = rc.inner.borrow_mut().index_chunks(&chunks).map_err(agerr)?;
            Ok(Value::Int(n as i64))
        }
        "index_documents" => {
            let docs = documents_of(arg_at(args, 1, "index_documents")?)?;
            let strategy = strategy_from_args(args, kwargs, 2)?;
            let n = rc
                .inner
                .borrow_mut()
                .index_documents(&docs, &strategy)
                .map_err(agerr)?;
            Ok(Value::Int(n as i64))
        }
        "remove_document" => {
            let doc_id = as_string_arg(arg_at(args, 1, "remove_document")?, "doc_id")?;
            let n = rc.inner.borrow_mut().remove_document(&doc_id);
            Ok(Value::Int(n as i64))
        }
        "search" => {
            let query = as_string_arg(arg_at(args, 1, "search")?, "query")?;
            let k = usize_or(args, kwargs, 2, "k", 5)?;
            let filter = filter_from_value(opt_arg(args, kwargs, 3, "filter"))?;
            let hits = rc
                .inner
                .borrow()
                .search(&query, k, filter.as_ref())
                .map_err(agerr)?;
            Ok(Value::list(hits.iter().map(retrieved_to_value).collect()))
        }
        "build_context" | "retrieve" => {
            let query = as_string_arg(arg_at(args, 1, "build_context")?, "query")?;
            let k = usize_or(args, kwargs, 2, "k", 5)?;
            let max_chars = usize_or(args, kwargs, 3, "max_chars", 2000)?;
            let filter = filter_from_value(opt_arg(args, kwargs, 4, "filter"))?;
            let ctx = rc
                .inner
                .borrow()
                .build_context(&query, k, max_chars, filter.as_ref())
                .map_err(agerr)?;
            Ok(context_to_value(&ctx))
        }
        other => Err(NyxError::attribute_error(format!(
            "Retriever has no method '{}'",
            other
        ))),
    }
}

fn memory_method(
    name: &str,
    recv: &Value,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<Value, NyxError> {
    let rc = native_rc::<MemoryObj>(recv)
        .ok_or_else(|| NyxError::type_error("expected a MemoryStore"))?;
    match name {
        "__repr__" | "__str__" => {
            let s = rc.slot.borrow();
            match s.as_ref() {
                Some(m) => Ok(Value::str(&format!(
                    "MemoryStore(len={}, capacity={})",
                    m.len(),
                    m.capacity()
                ))),
                None => Ok(Value::str("MemoryStore(in use by agent run)")),
            }
        }
        "len" | "__len__" | "is_empty" | "capacity" | "clear" | "remember" | "recall"
        | "entries" => {
            let mut slot = rc.slot.borrow_mut();
            let m = slot.as_mut().ok_or_else(|| {
                NyxError::runtime_error("MemoryStore is currently in use by an agent run")
            })?;
            match name {
                "len" | "__len__" => Ok(Value::Int(m.len() as i64)),
                "is_empty" => Ok(Value::Bool(m.is_empty())),
                "capacity" => Ok(Value::Int(m.capacity() as i64)),
                "clear" => {
                    m.clear();
                    Ok(Value::None)
                }
                "remember" => {
                    let content = as_string_arg(arg_at(args, 1, "remember")?, "content")?;
                    let metadata =
                        json_arg_or_empty(opt_arg(args, kwargs, 2, "metadata"), "metadata")?;
                    Ok(Value::str(&m.remember(&content, metadata).map_err(agerr)?))
                }
                "recall" => {
                    let query = as_string_arg(arg_at(args, 1, "recall")?, "query")?;
                    let k = usize_or(args, kwargs, 2, "k", 5)?;
                    let hits = m.recall(&query, k).map_err(agerr)?;
                    Ok(memory_hits_to_value(&hits))
                }
                _ => Ok(memory_entries_to_value(&m.entries())),
            }
        }
        other => Err(NyxError::attribute_error(format!(
            "MemoryStore has no method '{}'",
            other
        ))),
    }
}

fn document_method(name: &str, recv: &Value, _args: &[Value]) -> Result<Value, NyxError> {
    let rc = native_rc::<DocumentObj>(recv)
        .ok_or_else(|| NyxError::type_error("expected a Document"))?;
    let d = &rc.doc;
    match name {
        "__repr__" | "__str__" => Ok(Value::str(&format!(
            "Document(id='{}', chars={})",
            d.id,
            d.text.chars().count()
        ))),
        "get_id" | "id" => Ok(Value::str(&d.id)),
        "get_text" | "text" => Ok(Value::str(&d.text)),
        "get_metadata" | "metadata" => Ok(json_to_value(&d.metadata)),
        "to_json" => Ok(json_to_value(&d.to_json())),
        "to_dict" => Ok(json_to_value(&d.to_json())),
        other => Err(NyxError::attribute_error(format!(
            "Document has no method '{}'",
            other
        ))),
    }
}

fn stream_method(name: &str, recv: &Value, args: &[Value]) -> Result<Value, NyxError> {
    let rc = native_rc::<StreamObj>(recv)
        .ok_or_else(|| NyxError::type_error("expected a DocumentStream"))?;
    match name {
        "__repr__" | "__str__" => Ok(Value::str(&format!(
            "DocumentStream(lines_read={})",
            rc.inner.borrow().lines_read()
        ))),
        "lines_read" => Ok(Value::Int(rc.inner.borrow().lines_read() as i64)),
        "next_batch" => {
            let bs = as_usize(arg_at(args, 1, "next_batch")?, "batch_size")?;
            let batch = rc.inner.borrow_mut().next_batch(bs).map_err(agerr)?;
            Ok(match batch {
                Some(docs) => Value::list(docs.iter().map(doc_to_value).collect()),
                None => Value::None,
            })
        }
        other => Err(NyxError::attribute_error(format!(
            "DocumentStream has no method '{}'",
            other
        ))),
    }
}

fn workflow_method(name: &str, recv: &Value, _args: &[Value]) -> Result<Value, NyxError> {
    let rc = native_rc::<WorkflowObj>(recv)
        .ok_or_else(|| NyxError::type_error("expected a Workflow"))?;
    let wf = &rc.wf;
    match name {
        "__repr__" | "__str__" => Ok(Value::str(&format!(
            "Workflow(name='{}', steps={})",
            wf.name,
            wf.steps.len()
        ))),
        "get_name" | "name" => Ok(Value::str(&wf.name)),
        "step_count" => Ok(Value::Int(wf.steps.len() as i64)),
        "step_names" => Ok(Value::list(
            wf.steps.iter().map(|s| Value::str(&s.name)).collect(),
        )),
        "to_json" | "to_dict" => Ok(json_to_value(&wf.to_json().map_err(agerr)?)),
        other => Err(NyxError::attribute_error(format!(
            "Workflow has no method '{}'",
            other
        ))),
    }
}

fn checkpoint_method(name: &str, recv: &Value, args: &[Value]) -> Result<Value, NyxError> {
    let rc = native_rc::<CheckpointObj>(recv)
        .ok_or_else(|| NyxError::type_error("expected a Checkpoint"))?;
    match name {
        "__repr__" | "__str__" => Ok(Value::str(&format!(
            "Checkpoint(workflow='{}', next_step={}, completed={})",
            rc.ckpt.workflow, rc.ckpt.next_step, rc.ckpt.completed
        ))),
        "to_json" | "to_dict" => Ok(json_to_value(&rc.ckpt.to_json())),
        "save" => {
            let path = as_string_arg(arg_at(args, 1, "save")?, "path")?;
            rc.ckpt.save(&path).map_err(agerr)?;
            Ok(Value::str(&path))
        }
        "workflow" => Ok(Value::str(&rc.ckpt.workflow)),
        "next_step" => Ok(Value::Int(rc.ckpt.next_step as i64)),
        "completed" => Ok(Value::Bool(rc.ckpt.completed)),
        "vars" => Ok(json_to_value(&rc.ckpt.vars)),
        other => Err(NyxError::attribute_error(format!(
            "Checkpoint has no method '{}'",
            other
        ))),
    }
}

fn runner_method(
    name: &str,
    recv: &Value,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Result<Value, NyxError> {
    let rc = native_rc::<RunnerObj>(recv)
        .ok_or_else(|| NyxError::type_error("expected a WorkflowRunner"))?;
    match name {
        "__repr__" | "__str__" => Ok(Value::str(&format!(
            "WorkflowRunner(workflow='{}', steps={})",
            rc.runner.borrow().workflow.name,
            rc.runner.borrow().workflow.steps.len()
        ))),
        "with_checkpoint" => {
            let path = as_string_arg(arg_at(args, 1, "with_checkpoint")?, "path")?;
            rc.runner.borrow_mut().checkpoint_path = Some(std::path::PathBuf::from(path));
            Ok(recv.clone())
        }
        "with_approval" => {
            let mode = match opt_arg(args, kwargs, 1, "handler") {
                Some(Value::Bool(b)) => *b,
                Some(Value::Str(s)) => match s.to_ascii_lowercase().as_str() {
                    "approve" | "allow" | "yes" | "true" | "always" => true,
                    "deny" | "reject" | "no" | "false" | "never" => false,
                    other => {
                        return Err(NyxError::value_error(format!(
                            "unknown approval mode '{}' (expected 'approve' or 'deny')",
                            other
                        )))
                    }
                },
                _ => true,
            };
            rc.runner.borrow_mut().approval = Some(Arc::new(move |_req| mode));
            Ok(recv.clone())
        }
        "run" => {
            let vars = json_arg_or_empty(opt_arg(args, kwargs, 1, "vars"), "vars")?;
            let res = rc.runner.borrow().run(vars).map_err(agerr)?;
            Ok(workflow_result_to_value(&res))
        }
        "resume" => {
            let res = rc.runner.borrow().resume().map_err(agerr)?;
            Ok(workflow_result_to_value(&res))
        }
        "resume_from" => {
            let v = arg_at(args, 1, "resume_from")?;
            let ckpt = if let Some(c) = native_rc::<CheckpointObj>(v) {
                c.ckpt.clone()
            } else {
                let j = value_to_json(v)?;
                match j.get("path").and_then(|p| p.as_str()) {
                    Some(path) => Checkpoint::load(path).map_err(agerr)?,
                    None => Checkpoint::from_json(&j).map_err(agerr)?,
                }
            };
            let res = rc.runner.borrow().resume_from(&ckpt).map_err(agerr)?;
            Ok(workflow_result_to_value(&res))
        }
        "cancelled" => Ok(Value::Bool(rc.runner.borrow().cancel.is_cancelled())),
        other => Err(NyxError::attribute_error(format!(
            "WorkflowRunner has no method '{}'",
            other
        ))),
    }
}

// ---------------------------------------------------------------------------
// Attribute lookup and method dispatch
// ---------------------------------------------------------------------------

pub fn get_attr(value: &Value, name: &str) -> Option<Result<Value, NyxError>> {
    if native_rc::<ProviderObj>(value).is_some()
        || native_rc::<ToolRegistryObj>(value).is_some()
        || native_rc::<CallContextObj>(value).is_some()
        || native_rc::<AgentObj>(value).is_some()
        || native_rc::<EmbedderObj>(value).is_some()
        || native_rc::<VectorIndexObj>(value).is_some()
        || native_rc::<RetrieverObj>(value).is_some()
        || native_rc::<MemoryObj>(value).is_some()
        || native_rc::<DocumentObj>(value).is_some()
        || native_rc::<StreamObj>(value).is_some()
        || native_rc::<WorkflowObj>(value).is_some()
        || native_rc::<RunnerObj>(value).is_some()
        || native_rc::<CheckpointObj>(value).is_some()
    {
        return Some(Ok(method_value(value, name)));
    }
    None
}

pub fn call_method(
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    let recv = args.first()?;
    if native_rc::<ProviderObj>(recv).is_some() {
        return Some(provider_method(name, recv, args));
    }
    if native_rc::<ToolRegistryObj>(recv).is_some() {
        return Some(registry_method(name, recv, args, kwargs));
    }
    if native_rc::<CallContextObj>(recv).is_some() {
        return Some(callctx_method(name, recv));
    }
    if native_rc::<AgentObj>(recv).is_some() {
        return Some(agent_method(name, recv, args, kwargs, interp));
    }
    if native_rc::<EmbedderObj>(recv).is_some() {
        return Some(embedder_method(name, recv, args));
    }
    if native_rc::<VectorIndexObj>(recv).is_some() {
        return Some(vector_method(name, recv, args, kwargs));
    }
    if native_rc::<RetrieverObj>(recv).is_some() {
        return Some(retriever_method(name, recv, args, kwargs));
    }
    if native_rc::<MemoryObj>(recv).is_some() {
        return Some(memory_method(name, recv, args, kwargs));
    }
    if native_rc::<DocumentObj>(recv).is_some() {
        return Some(document_method(name, recv, args));
    }
    if native_rc::<StreamObj>(recv).is_some() {
        return Some(stream_method(name, recv, args));
    }
    if native_rc::<WorkflowObj>(recv).is_some() {
        return Some(workflow_method(name, recv, args));
    }
    if native_rc::<RunnerObj>(recv).is_some() {
        return Some(runner_method(name, recv, args, kwargs));
    }
    if native_rc::<CheckpointObj>(recv).is_some() {
        return Some(checkpoint_method(name, recv, args));
    }
    None
}

// ---------------------------------------------------------------------------
// Constructors and static methods
// ---------------------------------------------------------------------------

fn embedder_from_arg(v: Option<&Value>, what: &str) -> Result<Option<HashingEmbedder>, NyxError> {
    match v {
        None | Some(Value::None) => Ok(None),
        Some(x) => {
            if let Some(e) = embedder_handle(x) {
                return Ok(Some(e));
            }
            if matches!(x, Value::Int(_)) {
                let dim = as_usize(x, "dim")?;
                return Ok(Some(HashingEmbedder::new(dim).map_err(agerr)?));
            }
            if let Value::Dict(_) = x {
                let j = value_to_json(x)?;
                let dim = j
                    .get("dim")
                    .and_then(|d| d.as_i64())
                    .filter(|d| *d > 0)
                    .ok_or_else(|| {
                        NyxError::value_error("embedder config requires a positive 'dim'")
                    })? as usize;
                let mut e = HashingEmbedder::new(dim).map_err(agerr)?;
                if let Some(lc) = j.get("lowercase").and_then(|b| b.as_bool()) {
                    e = e.with_lowercase(lc);
                }
                if let Some(n) = j.get("max_ngram").and_then(|n| n.as_i64()) {
                    e = e.with_max_ngram(n.max(0) as usize).map_err(agerr)?;
                }
                if let Some(w) = j.get("bigram_weight").and_then(|w| w.as_f64()) {
                    e = e.with_bigram_weight(w as f32).map_err(agerr)?;
                }
                return Ok(Some(e));
            }
            Err(NyxError::type_error(format!(
                "{} must be a HashingEmbedder, dimension or config dict, got '{}'",
                what,
                x.type_name()
            )))
        }
    }
}

fn construct_agent(args: &[Value], kwargs: &[(String, Value)]) -> Result<Value, NyxError> {
    let name = as_string_arg(
        opt_arg(args, kwargs, 0, "name")
            .ok_or_else(|| NyxError::type_error("Agent() missing required argument: 'name'"))?,
        "name",
    )?;
    let prov_v = opt_arg(args, kwargs, 1, "provider")
        .filter(|v| !matches!(v, Value::None))
        .ok_or_else(|| NyxError::type_error("Agent() missing required argument: 'provider'"))?;
    let handle = provider_of(prov_v)
        .ok_or_else(|| NyxError::type_error("Agent() 'provider' must be a provider instance"))?;
    let mut agent = Agent::new(name, handle.into_boxed());
    if let Some(v) = kwarg(kwargs, "system_prompt") {
        if !matches!(v, Value::None) {
            agent = agent.with_system_prompt(as_string_arg(v, "system_prompt")?);
        }
    }
    if let Some(v) = kwarg(kwargs, "temperature") {
        if !matches!(v, Value::None) {
            agent = agent.with_temperature(as_f64(v, "temperature")?);
        }
    }
    if let Some(v) = kwarg(kwargs, "max_tokens") {
        if !matches!(v, Value::None) {
            agent = agent.with_max_tokens(as_usize(v, "max_tokens")? as u64);
        }
    }
    if let Some(v) = kwarg(kwargs, "limits") {
        if !matches!(v, Value::None) {
            let l = agent_limits_from_value(v, &AgentLimits::default())?;
            agent = agent.with_limits(l);
        }
    }
    let memory = kwarg(kwargs, "memory")
        .filter(|v| !matches!(v, Value::None))
        .map(|v| {
            native_rc::<MemoryObj>(v)
                .map(|m| Rc::clone(&m.slot))
                .ok_or_else(|| NyxError::type_error("Agent() 'memory' must be a MemoryStore"))
        })
        .transpose()?;
    let tools_src = kwarg(kwargs, "tools")
        .filter(|v| !matches!(v, Value::None))
        .map(|v| {
            registry_obj(v)
                .ok_or_else(|| NyxError::type_error("Agent() 'tools' must be a ToolRegistry"))
        })
        .transpose()?;

    // An explicitly supplied registry starts out shared so `agent.tools`
    // sees the same tool set; run time swaps it in/out from `tools_src`.
    if let Some(reg) = &tools_src {
        agent = agent.with_shared_tools(reg.shared());
    }
    // A registry configured for an agent is no longer independently usable
    // while the agent sits idle only if the user gave a local registry; the
    // run-time swap releases it again.  Keep the local registry untouched.

    let obj = AgentObj {
        agent: RefCell::new(agent),
        memory: RefCell::new(memory),
        tools_src: RefCell::new(tools_src),
    };
    // Release the construction-time Arc so the registry can be extended
    // before the first run.
    {
        let mut a = obj.agent.borrow_mut();
        a.tools = Arc::new(ToolRegistry::new());
    }
    Ok(wrap_agent_obj(obj))
}

fn construct_workflow(args: &[Value], kwargs: &[(String, Value)]) -> Result<Value, NyxError> {
    if let Some(first) = args.first() {
        match first {
            Value::Str(s) => {
                let wf = Workflow::from_json_str(s).map_err(agerr)?;
                return Ok(wrap_workflow(wf));
            }
            Value::Dict(_) => {
                let j = value_to_json(first)?;
                let wf = Workflow::from_json(&j).map_err(agerr)?;
                return Ok(wrap_workflow(wf));
            }
            _ => {}
        }
    }
    if let Some(v) = kwarg(kwargs, "json").or_else(|| kwarg(kwargs, "definition")) {
        let wf = match v {
            Value::Str(s) => Workflow::from_json_str(s).map_err(agerr)?,
            other => {
                let j = value_to_json(other)?;
                Workflow::from_json(&j).map_err(agerr)?
            }
        };
        return Ok(wrap_workflow(wf));
    }
    let name = match opt_arg(args, kwargs, 0, "name") {
        Some(v) if !matches!(v, Value::None) => as_string_arg(v, "name")?,
        _ => String::new(),
    };
    let steps_v = opt_arg(args, kwargs, 1, "steps");
    let mut j = Json::obj();
    j.set("name", Json::str(&name));
    let steps_json = match steps_v {
        Some(v) if !matches!(v, Value::None) => value_to_json(v)?,
        _ => Json::Array(Vec::new()),
    };
    j.set("steps", steps_json);
    let wf = Workflow::from_json(&j).map_err(agerr)?;
    Ok(wrap_workflow(wf))
}

pub fn construct(
    key: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    _interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    construct_impl(key, args, kwargs)
}

fn construct_impl(
    key: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Option<Result<Value, NyxError>> {
    let res = match key {
        "agents.MockProvider"
        | "agents.EchoProvider"
        | "agents.OpenAIProvider"
        | "agents.OpenAICompatibleProvider" => construct_provider(key, args, kwargs),
        "agents.ToolRegistry" => (|| {
            let reg = ToolRegistry::new();
            Ok(wrap_registry(reg))
        })(),
        "agents.CallContext" => (|| {
            let ms = opt_arg(args, kwargs, 0, "timeout_ms")
                .filter(|v| !matches!(v, Value::None))
                .map(|v| as_usize(v, "timeout_ms"))
                .transpose()?;
            let ctx = match ms {
                Some(ms) => CallContext::with_timeout(Duration::from_millis(ms as u64)),
                None => CallContext::new(),
            };
            Ok(new_native(
                "agents.CallContext",
                "CallContext",
                "nyx_ai.agents",
                Rc::new(CallContextObj { ctx }),
            ))
        })(),
        "agents.Agent" => construct_agent(args, kwargs),
        "agents.HashingEmbedder" => (|| {
            let dim = as_usize(
                opt_arg(args, kwargs, 0, "dim")
                    .ok_or_else(|| NyxError::type_error("HashingEmbedder() missing 'dim'"))?,
                "dim",
            )?;
            let mut e = HashingEmbedder::new(dim).map_err(agerr)?;
            if let Some(v) = kwarg(kwargs, "lowercase") {
                if !matches!(v, Value::None) {
                    e = e.with_lowercase(as_bool(v, "lowercase")?);
                }
            }
            if let Some(v) = kwarg(kwargs, "max_ngram") {
                if !matches!(v, Value::None) {
                    e = e.with_max_ngram(as_usize(v, "max_ngram")?).map_err(agerr)?;
                }
            }
            if let Some(v) = kwarg(kwargs, "bigram_weight") {
                if !matches!(v, Value::None) {
                    e = e
                        .with_bigram_weight(as_f64(v, "bigram_weight")? as f32)
                        .map_err(agerr)?;
                }
            }
            Ok(wrap_embedder(e))
        })(),
        "agents.VectorIndex" => (|| {
            let dim = as_usize(
                opt_arg(args, kwargs, 0, "dim")
                    .ok_or_else(|| NyxError::type_error("VectorIndex() missing 'dim'"))?,
                "dim",
            )?;
            let metric = metric_from_value(opt_arg(args, kwargs, 1, "metric"))?;
            Ok(wrap_vector_index(
                VectorIndex::new(dim, metric).map_err(agerr)?,
            ))
        })(),
        "agents.Retriever" => (|| {
            let metric = metric_from_value(
                opt_arg(args, kwargs, 1, "metric").filter(|v| matches!(v, Value::Str(_))),
            )?;
            let embedded = embedder_from_arg(opt_arg(args, kwargs, 0, "embedder"), "embedder")?;
            let emb = embedded.unwrap_or(HashingEmbedder::new(256).map_err(agerr)?);
            let r = Retriever::with_metric(Box::new(emb), metric).map_err(agerr)?;
            Ok(wrap_retriever(r))
        })(),
        "agents.MemoryStore" => (|| {
            let max_entries = match opt_arg(args, kwargs, 1, "max_entries") {
                Some(v) if !matches!(v, Value::None) => as_usize(v, "max_entries")?,
                _ => 1024,
            };
            let m = match embedder_from_arg(opt_arg(args, kwargs, 0, "embedder"), "embedder")? {
                Some(e) => MemoryStore::with_embedder(Box::new(e), max_entries).map_err(agerr)?,
                None => MemoryStore::new(256, max_entries).map_err(agerr)?,
            };
            Ok(wrap_memory_obj(m))
        })(),
        "agents.Document" => (|| {
            if let Some(first) = args.first() {
                if let Value::Dict(_) = first {
                    let j = value_to_json(first)?;
                    let mut doc = Document::from_json(&j).map_err(agerr)?;
                    if let Some(m) = kwarg(kwargs, "metadata").filter(|v| !matches!(v, Value::None))
                    {
                        doc = doc.with_metadata(value_to_json(m)?);
                    }
                    return Ok(wrap_document(doc));
                }
            }
            let id = as_string_arg(
                opt_arg(args, kwargs, 0, "id")
                    .ok_or_else(|| NyxError::type_error("Document() missing 'id'"))?,
                "id",
            )?;
            let text = match opt_arg(args, kwargs, 1, "text") {
                Some(v) if !matches!(v, Value::None) => as_string_arg(v, "text")?,
                _ => String::new(),
            };
            let mut doc = Document::new(id, text);
            if let Some(m) = kwarg(kwargs, "metadata").filter(|v| !matches!(v, Value::None)) {
                doc = doc.with_metadata(value_to_json(m)?);
            }
            Ok(wrap_document(doc))
        })(),
        "agents.DocumentStream" => (|| {
            let path = as_string_arg(
                opt_arg(args, kwargs, 0, "path")
                    .ok_or_else(|| NyxError::type_error("DocumentStream() missing 'path'"))?,
                "path",
            )?;
            Ok(wrap_stream(DocumentStream::open(&path).map_err(agerr)?))
        })(),
        "agents.Workflow" => construct_workflow(args, kwargs),
        "agents.WorkflowRunner" => (|| {
            let wf_v = opt_arg(args, kwargs, 0, "workflow")
                .ok_or_else(|| NyxError::type_error("WorkflowRunner() missing 'workflow'"))?;
            let wf = if let Some(rc) = native_rc::<WorkflowObj>(wf_v) {
                rc.wf.clone()
            } else {
                match wf_v {
                    Value::Str(s) => Workflow::from_json_str(s).map_err(agerr)?,
                    other => Workflow::from_json(&value_to_json(other)?).map_err(agerr)?,
                }
            };
            let tools =
                match opt_arg(args, kwargs, 1, "tools").filter(|v| !matches!(v, Value::None)) {
                    Some(v) => registry_obj(v)
                        .ok_or_else(|| {
                            NyxError::type_error("WorkflowRunner() 'tools' must be a ToolRegistry")
                        })?
                        .shared(),
                    None => Arc::new(ToolRegistry::new()),
                };
            let mut runner = WorkflowRunner::new(wf, tools);
            if let Some(v) = kwarg(kwargs, "checkpoint_path").filter(|v| !matches!(v, Value::None))
            {
                runner = runner.with_checkpoint(as_string_arg(v, "checkpoint_path")?);
            }
            if let Some(v) = kwarg(kwargs, "approval").filter(|v| !matches!(v, Value::None)) {
                let mode = if let Value::Bool(b) = v {
                    *b
                } else {
                    match as_string_arg(v, "approval")?.to_ascii_lowercase().as_str() {
                        "approve" | "allow" | "always" | "yes" => true,
                        "deny" | "reject" | "never" | "no" => false,
                        other => {
                            return Err(NyxError::value_error(format!(
                                "unknown approval mode '{}' (expected 'approve' or 'deny')",
                                other
                            )))
                        }
                    }
                };
                runner = runner.with_approval(Arc::new(move |_req| mode));
            }
            if let Some(v) = kwarg(kwargs, "timeout_ms").filter(|v| !matches!(v, Value::None)) {
                let ms = as_usize(v, "timeout_ms")? as u64;
                runner = runner
                    .with_deadline(Some(std::time::Instant::now() + Duration::from_millis(ms)));
            }
            Ok(new_native(
                "agents.WorkflowRunner",
                "WorkflowRunner",
                "nyx_ai.agents",
                Rc::new(RunnerObj {
                    runner: RefCell::new(runner),
                }),
            ))
        })(),
        "agents.Checkpoint" => (|| {
            let v = arg_at(args, 0, "Checkpoint")?;
            let ckpt = match v {
                Value::Str(s) => {
                    if std::path::Path::new(&**s).exists() {
                        Checkpoint::load(&**s).map_err(agerr)?
                    } else {
                        Checkpoint::from_json(&Json::parse(&**s).map_err(super::jerr)?)
                            .map_err(agerr)?
                    }
                }
                other => Checkpoint::from_json(&value_to_json(other)?).map_err(agerr)?,
            };
            Ok(wrap_checkpoint(ckpt))
        })(),
        _ => return None,
    };
    Some(res)
}

pub fn static_call(
    key: &str,
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Option<Result<Value, NyxError>> {
    let res = match (key, name) {
        ("agents.ToolRegistry", "compute_tools" | "with_compute_tools") => {
            Ok(wrap_registry(ToolRegistry::with_compute_tools()))
        }
        ("agents.ToolRegistry", "file_tools" | "with_file_tools") => (|| {
            let root = as_string_arg(arg_at(args, 0, "file_tools")?, "root")?;
            let sb = if bool_or(args, kwargs, 1, "writable", false)? {
                SandboxPolicy::workspace(&root).map_err(agerr)?
            } else {
                SandboxPolicy::new(&root).map_err(agerr)?
            };
            Ok(wrap_registry(ToolRegistry::with_file_tools(sb)))
        })(),
        ("agents.Document", "from_json") => (|| {
            let j = value_to_json(arg_at(args, 0, "from_json")?)?;
            Ok(wrap_document(Document::from_json(&j).map_err(agerr)?))
        })(),
        ("agents.Document", "from_jsonl" | "parse_jsonl") => (|| {
            let text = as_string_arg(arg_at(args, 0, "parse_jsonl")?, "text")?;
            let docs = adata::parse_jsonl(&text).map_err(agerr)?;
            Ok(Value::list(docs.iter().map(doc_to_value).collect()))
        })(),
        ("agents.Document", "load_json" | "load_json_file") => (|| {
            let path = as_string_arg(arg_at(args, 0, "load_json")?, "path")?;
            let docs = adata::load_json_file(&path).map_err(agerr)?;
            Ok(Value::list(docs.iter().map(doc_to_value).collect()))
        })(),
        ("agents.Document", "load_jsonl" | "load_jsonl_file") => (|| {
            let path = as_string_arg(arg_at(args, 0, "load_jsonl")?, "path")?;
            let docs = adata::load_jsonl_file(&path).map_err(agerr)?;
            Ok(Value::list(docs.iter().map(doc_to_value).collect()))
        })(),
        ("agents.Document", "load_csv" | "load_csv_file") => (|| {
            let path = as_string_arg(arg_at(args, 0, "load_csv")?, "path")?;
            let docs = adata::load_csv_file(&path).map_err(agerr)?;
            Ok(Value::list(docs.iter().map(doc_to_value).collect()))
        })(),
        ("agents.DocumentStream", "open") => (|| {
            let path = as_string_arg(arg_at(args, 0, "open")?, "path")?;
            Ok(wrap_stream(DocumentStream::open(&path).map_err(agerr)?))
        })(),
        ("agents.Workflow", "from_json") => (|| {
            let j = value_to_json(arg_at(args, 0, "from_json")?)?;
            Ok(wrap_workflow(Workflow::from_json(&j).map_err(agerr)?))
        })(),
        ("agents.Workflow", "from_json_str") => (|| {
            let s = as_string_arg(arg_at(args, 0, "from_json_str")?, "text")?;
            Ok(wrap_workflow(Workflow::from_json_str(&s).map_err(agerr)?))
        })(),
        ("agents.Workflow", "load") => (|| {
            let path = as_string_arg(arg_at(args, 0, "load")?, "path")?;
            let text = std::fs::read_to_string(&path)
                .map_err(|e| NyxError::runtime_error(format!("cannot read '{}': {}", path, e)))?;
            Ok(wrap_workflow(
                Workflow::from_json_str(&text).map_err(agerr)?,
            ))
        })(),
        ("agents.Checkpoint", "load") => (|| {
            let path = as_string_arg(arg_at(args, 0, "load")?, "path")?;
            Ok(wrap_checkpoint(Checkpoint::load(&path).map_err(agerr)?))
        })(),
        ("agents.Checkpoint", "from_json") => (|| {
            let j = value_to_json(arg_at(args, 0, "from_json")?)?;
            Ok(wrap_checkpoint(Checkpoint::from_json(&j).map_err(agerr)?))
        })(),
        ("agents.Agent", "new") => construct_agent(args, kwargs),
        ("agents.HashingEmbedder", "new") => {
            match construct_impl("agents.HashingEmbedder", args, kwargs) {
                Some(r) => r,
                None => return None,
            }
        }
        ("agents.VectorIndex", "new") => match construct_impl("agents.VectorIndex", args, kwargs) {
            Some(r) => r,
            None => return None,
        },
        ("agents.Retriever", "new") => match construct_impl("agents.Retriever", args, kwargs) {
            Some(r) => r,
            None => return None,
        },
        ("agents.MemoryStore", "new") => match construct_impl("agents.MemoryStore", args, kwargs) {
            Some(r) => r,
            None => return None,
        },
        _ => return None,
    };
    Some(res)
}

// ---------------------------------------------------------------------------
// Module-level functions
// ---------------------------------------------------------------------------

fn json_from_arg(
    args: &[Value],
    kwargs: &[(String, Value)],
    idx: usize,
    name: &str,
    argname: &str,
) -> Result<Json, NyxError> {
    let v = req_arg(args, kwargs, idx, argname, name)?;
    match v {
        Value::Str(s) if argname.ends_with("_json") => Json::parse(&**s).map_err(super::jerr),
        other => value_to_json(other),
    }
}

pub fn call_fn(
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
    _interp: &mut Interp,
) -> Option<Result<Value, NyxError>> {
    let res = match name {
        // ---- schema / validation ----
        "validate_schema" | "validate_arguments" => (|| {
            let schema_j = json_from_arg(args, kwargs, 0, name, "schema")?;
            let value = value_to_json(req_arg(args, kwargs, 1, "value", name)?)?;
            let r = if name == "validate_schema" {
                schema::validate_schema(&schema_j, &value, "$")
            } else {
                schema::validate_arguments(&schema_j, &value)
            };
            r.map_err(agerr)?;
            Ok(Value::None)
        })(),
        "object_schema" => (|| {
            let props_v = req_arg(args, kwargs, 0, "properties", name)?;
            let mut props: Vec<(String, Json)> = Vec::new();
            match props_v {
                Value::Dict(_) => {
                    let j = value_to_json(props_v)?;
                    if let Json::Object(entries) = j {
                        for (k, v) in entries {
                            props.push((k, v));
                        }
                    }
                }
                _ => {
                    let items = seq_items(props_v).ok_or_else(|| {
                        NyxError::type_error(
                            "object_schema() 'properties' must be a dict or list of [name, schema] pairs",
                        )
                    })?;
                    for it in &items {
                        let pair = seq_items(it).unwrap_or_default();
                        if pair.len() != 2 {
                            return Err(NyxError::value_error(
                                "each property must be a [name, schema] pair",
                            ));
                        }
                        props.push((
                            as_string_arg(&pair[0], "property")?,
                            value_to_json(&pair[1])?,
                        ));
                    }
                }
            }
            let required: Vec<String> = match opt_arg(args, kwargs, 1, "required") {
                Some(v) if !matches!(v, Value::None) => value_to_string_list(v, "required")?,
                _ => Vec::new(),
            };
            let refs: Vec<(&str, Json)> =
                props.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
            let req_refs: Vec<&str> = required.iter().map(|s| s.as_str()).collect();
            Ok(json_to_value(&schema::object_schema(refs, &req_refs)))
        })(),
        "simple_schema" => (|| {
            let ty = as_string_arg(req_arg(args, kwargs, 0, "type", name)?, "type")?;
            Ok(json_to_value(&schema::simple_schema(&ty)))
        })(),
        "json_eq" => (|| {
            let a = value_to_json(req_arg(args, kwargs, 0, "a", name)?)?;
            let b = value_to_json(req_arg(args, kwargs, 1, "b", name)?)?;
            Ok(Value::Bool(schema::json_eq(&a, &b)))
        })(),
        "json_pointer" => (|| {
            let doc = value_to_json(req_arg(args, kwargs, 0, "doc", name)?)?;
            let ptr = as_string_arg(req_arg(args, kwargs, 1, "pointer", name)?, "pointer")?;
            let j = nyx_agents::tools::json_pointer(&doc, &ptr).map_err(agerr)?;
            Ok(json_to_value(j))
        })(),
        "redact_json" => (|| {
            let v = value_to_json(req_arg(args, kwargs, 0, "value", name)?)?;
            Ok(json_to_value(&nyx_agents::tools::redact_json(&v)))
        })(),

        // ---- workflow expression helpers ----
        "render_template" => (|| {
            let tpl = as_string_arg(req_arg(args, kwargs, 0, "template", name)?, "template")?;
            let vars = json_arg_or_empty(opt_arg(args, kwargs, 1, "vars"), "vars")?;
            Ok(Value::str(
                &nyx_agents::workflow::render_template(&tpl, &vars).map_err(agerr)?,
            ))
        })(),
        "render_json" => (|| {
            let v = value_to_json(req_arg(args, kwargs, 0, "value", name)?)?;
            let vars = json_arg_or_empty(opt_arg(args, kwargs, 1, "vars"), "vars")?;
            Ok(json_to_value(
                &nyx_agents::workflow::render_json(&v, &vars).map_err(agerr)?,
            ))
        })(),
        "lookup_path" => (|| {
            let root = value_to_json(req_arg(args, kwargs, 0, "root", name)?)?;
            let path = as_string_arg(req_arg(args, kwargs, 1, "path", name)?, "path")?;
            Ok(
                match nyx_agents::workflow::lookup_path(&root, &path).map_err(agerr)? {
                    Some(j) => json_to_value(j),
                    None => Value::None,
                },
            )
        })(),
        "is_truthy" => (|| {
            let v = value_to_json(req_arg(args, kwargs, 0, "value", name)?)?;
            Ok(Value::Bool(nyx_agents::workflow::is_truthy(&v)))
        })(),
        "evaluate_condition" => (|| {
            let cond = value_to_json(req_arg(args, kwargs, 0, "condition", name)?)?;
            let vars = json_arg_or_empty(opt_arg(args, kwargs, 1, "vars"), "vars")?;
            Ok(Value::Bool(
                nyx_agents::workflow::evaluate_condition(&cond, &vars).map_err(agerr)?,
            ))
        })(),

        // ---- documents & data loading ----
        "documents_from_json" => (|| {
            let j = json_from_arg(args, kwargs, 0, name, "json")?;
            let docs = adata::documents_from_json(&j).map_err(agerr)?;
            Ok(Value::list(docs.iter().map(doc_to_value).collect()))
        })(),
        "load_json_file" | "load_json" => (|| {
            let path = as_string_arg(req_arg(args, kwargs, 0, "path", name)?, "path")?;
            let docs = adata::load_json_file(&path).map_err(agerr)?;
            Ok(Value::list(docs.iter().map(doc_to_value).collect()))
        })(),
        "parse_jsonl" => (|| {
            let text = as_string_arg(req_arg(args, kwargs, 0, "text", name)?, "text")?;
            let docs = adata::parse_jsonl(&text).map_err(agerr)?;
            Ok(Value::list(docs.iter().map(doc_to_value).collect()))
        })(),
        "load_jsonl_file" | "load_jsonl" => (|| {
            let path = as_string_arg(req_arg(args, kwargs, 0, "path", name)?, "path")?;
            let docs = adata::load_jsonl_file(&path).map_err(agerr)?;
            Ok(Value::list(docs.iter().map(doc_to_value).collect()))
        })(),
        "load_jsonl_stream" | "open_document_stream" => (|| {
            let path = as_string_arg(req_arg(args, kwargs, 0, "path", name)?, "path")?;
            Ok(wrap_stream(DocumentStream::open(&path).map_err(agerr)?))
        })(),
        "parse_csv_records" => (|| {
            let text = as_string_arg(req_arg(args, kwargs, 0, "text", name)?, "text")?;
            let rows = adata::parse_csv_records(&text).map_err(agerr)?;
            Ok(Value::list(
                rows.iter()
                    .map(|r| Value::list(r.iter().map(|s| Value::str(s)).collect()))
                    .collect(),
            ))
        })(),
        "parse_csv" => (|| {
            let text = as_string_arg(req_arg(args, kwargs, 0, "text", name)?, "text")?;
            let docs = adata::parse_csv(&text).map_err(agerr)?;
            Ok(Value::list(docs.iter().map(doc_to_value).collect()))
        })(),
        "parse_csv_with" => (|| {
            let text = as_string_arg(req_arg(args, kwargs, 0, "text", name)?, "text")?;
            let tc = match opt_arg(args, kwargs, 1, "text_column") {
                Some(v) if !matches!(v, Value::None) => as_string_arg(v, "text_column")?,
                _ => "text".to_string(),
            };
            let ic = match opt_arg(args, kwargs, 2, "id_column") {
                Some(v) if !matches!(v, Value::None) => Some(as_string_arg(v, "id_column")?),
                _ => Some("id".to_string()),
            };
            let docs = adata::parse_csv_with(&text, &tc, ic.as_deref()).map_err(agerr)?;
            Ok(Value::list(docs.iter().map(doc_to_value).collect()))
        })(),
        "load_csv_file" | "load_csv" => (|| {
            let path = as_string_arg(req_arg(args, kwargs, 0, "path", name)?, "path")?;
            let docs = adata::load_csv_file(&path).map_err(agerr)?;
            Ok(Value::list(docs.iter().map(doc_to_value).collect()))
        })(),
        "load_csv_file_with" => (|| {
            let path = as_string_arg(req_arg(args, kwargs, 0, "path", name)?, "path")?;
            let tc = match opt_arg(args, kwargs, 1, "text_column") {
                Some(v) if !matches!(v, Value::None) => as_string_arg(v, "text_column")?,
                _ => "text".to_string(),
            };
            let ic = match opt_arg(args, kwargs, 2, "id_column") {
                Some(v) if !matches!(v, Value::None) => Some(as_string_arg(v, "id_column")?),
                _ => Some("id".to_string()),
            };
            let docs = adata::load_csv_file_with(&path, &tc, ic.as_deref()).map_err(agerr)?;
            Ok(Value::list(docs.iter().map(doc_to_value).collect()))
        })(),
        "batch_documents" => (|| {
            let docs = documents_of(req_arg(args, kwargs, 0, "documents", name)?)?;
            let bs = as_usize(req_arg(args, kwargs, 1, "batch_size", name)?, "batch_size")?;
            let batches = adata::batch_documents(&docs, bs).map_err(agerr)?;
            Ok(Value::list(
                batches
                    .iter()
                    .map(|b| Value::list(b.iter().map(doc_to_value).collect()))
                    .collect(),
            ))
        })(),
        "normalize_whitespace" => (|| {
            let text = as_string_arg(req_arg(args, kwargs, 0, "text", name)?, "text")?;
            Ok(Value::str(&adata::normalize_whitespace(&text)))
        })(),
        "preprocess_text" => (|| {
            let text = as_string_arg(req_arg(args, kwargs, 0, "text", name)?, "text")?;
            let lower = bool_or(args, kwargs, 1, "lowercase", true)?;
            Ok(Value::str(&adata::preprocess_text(&text, lower)))
        })(),
        "tokenize_words" => (|| {
            let text = as_string_arg(req_arg(args, kwargs, 0, "text", name)?, "text")?;
            let lower = bool_or(args, kwargs, 1, "lowercase", true)?;
            Ok(Value::list(
                nyx_agents::embed::tokenize_words(&text, lower)
                    .into_iter()
                    .map(|w| Value::str(&w))
                    .collect(),
            ))
        })(),

        // ---- chunking ----
        "chunk_text" => (|| {
            let doc = document_of(req_arg(args, kwargs, 0, "document", name)?)?;
            let strategy = strategy_from_args(args, kwargs, 1)?;
            let chunks = chunk::chunk_text(&doc, &strategy).map_err(agerr)?;
            Ok(Value::list(chunks.iter().map(chunk_to_value).collect()))
        })(),
        "chunk_documents" => (|| {
            let docs = documents_of(req_arg(args, kwargs, 0, "documents", name)?)?;
            let strategy = strategy_from_args(args, kwargs, 1)?;
            let chunks = chunk::chunk_documents(&docs, &strategy).map_err(agerr)?;
            Ok(Value::list(chunks.iter().map(chunk_to_value).collect()))
        })(),

        _ => return None,
    };
    Some(res)
}

// ---------------------------------------------------------------------------
// Module registration tables
// ---------------------------------------------------------------------------

pub fn api_items() -> Vec<(&'static str, &'static str)> {
    vec![
        ("MockProvider", "@agents.MockProvider"),
        ("EchoProvider", "@agents.EchoProvider"),
        ("OpenAIProvider", "@agents.OpenAIProvider"),
        (
            "OpenAICompatibleProvider",
            "@agents.OpenAICompatibleProvider",
        ),
        ("ToolRegistry", "@agents.ToolRegistry"),
        ("CallContext", "@agents.CallContext"),
        ("Agent", "@agents.Agent"),
        ("HashingEmbedder", "@agents.HashingEmbedder"),
        ("VectorIndex", "@agents.VectorIndex"),
        ("Retriever", "@agents.Retriever"),
        ("MemoryStore", "@agents.MemoryStore"),
        ("Document", "@agents.Document"),
        ("DocumentStream", "@agents.DocumentStream"),
        ("Workflow", "@agents.Workflow"),
        ("WorkflowRunner", "@agents.WorkflowRunner"),
        ("Checkpoint", "@agents.Checkpoint"),
        ("validate_schema", "validate_schema"),
        ("validate_arguments", "validate_arguments"),
        ("object_schema", "object_schema"),
        ("simple_schema", "simple_schema"),
        ("json_eq", "json_eq"),
        ("json_pointer", "json_pointer"),
        ("redact_json", "redact_json"),
        ("render_template", "render_template"),
        ("render_json", "render_json"),
        ("lookup_path", "lookup_path"),
        ("is_truthy", "is_truthy"),
        ("evaluate_condition", "evaluate_condition"),
        ("chunk_text", "chunk_text"),
        ("chunk_documents", "chunk_documents"),
        ("tokenize_words", "tokenize_words"),
        ("documents_from_json", "documents_from_json"),
        ("load_json_file", "load_json_file"),
        ("parse_jsonl", "parse_jsonl"),
        ("load_jsonl_file", "load_jsonl_file"),
        ("load_jsonl_stream", "load_jsonl_stream"),
        ("parse_csv", "parse_csv"),
        ("parse_csv_with", "parse_csv_with"),
        ("parse_csv_records", "parse_csv_records"),
        ("load_csv_file", "load_csv_file"),
        ("load_csv_file_with", "load_csv_file_with"),
        ("batch_documents", "batch_documents"),
        ("normalize_whitespace", "normalize_whitespace"),
        ("preprocess_text", "preprocess_text"),
    ]
}

pub fn data_items() -> Vec<(&'static str, &'static str)> {
    vec![
        ("Document", "@agents.Document"),
        ("DocumentStream", "@agents.DocumentStream"),
        ("documents_from_json", "documents_from_json"),
        ("load_json_file", "load_json_file"),
        ("parse_jsonl", "parse_jsonl"),
        ("load_jsonl_file", "load_jsonl_file"),
        ("load_jsonl_stream", "load_jsonl_stream"),
        ("parse_csv_records", "parse_csv_records"),
        ("parse_csv", "parse_csv"),
        ("parse_csv_with", "parse_csv_with"),
        ("load_csv_file", "load_csv_file"),
        ("load_csv_file_with", "load_csv_file_with"),
        ("batch_documents", "batch_documents"),
        ("normalize_whitespace", "normalize_whitespace"),
        ("preprocess_text", "preprocess_text"),
        ("tokenize_words", "tokenize_words"),
        ("chunk_text", "chunk_text"),
        ("chunk_documents", "chunk_documents"),
        ("validate_schema", "validate_schema"),
        ("validate_arguments", "validate_arguments"),
        ("object_schema", "object_schema"),
        ("simple_schema", "simple_schema"),
        ("json_eq", "json_eq"),
        ("json_pointer", "json_pointer"),
        ("redact_json", "redact_json"),
        ("render_template", "render_template"),
        ("render_json", "render_json"),
        ("lookup_path", "lookup_path"),
        ("is_truthy", "is_truthy"),
        ("evaluate_condition", "evaluate_condition"),
    ]
}
